"""Downstream impact of calibration quality on Replica sim data — TRUE-GT version.

Replication of tools/real_calib_impact.py on the wide200 render, where GT poses
and GT depth exist by construction: every calibration variant goes through the
same downstream pipeline (DS fisheye -> t60/f100 rig -> Pi3X -> aggregated
trajectory + fused cloud) and is scored against the REAL ground truth:

  - trajectory: Sim(3)-aligned ATE (meters and /extent) + rotation error vs the
    rendered GT trajectory,
  - point cloud: accuracy / completeness vs the GT cloud built from rendered
    depth (ray distance) + rays_cv.npy + GT poses, in metric cm.

Variant spec (--variants, "name=kind:...")
  gt                      DS ground-truth intrinsics
  ds:<fx_rel>:<dxi>:<da>  perturbed DS parameters (wrong calibrations)
  dsjson:<opt.json>       est from a rig_selfcalib_optimize.py run (our method)
  colmap:<result.json>    OPENCV_FISHEYE from replica_colmap_calib.py

Usage:
  python tools/replica_calib_impact.py --start 0 --num 40 --stride 25 \
      --variants gt colmap=colmap:outputs/fisheye_eval/colmap_wide200/colmap_result.json \
                 ours=dsjson:outputs/fisheye_eval/selfcalib_opt/run_fx115.json \
                 wrong_a=ds:1.15:0:0 \
      --out_dir outputs/fisheye_eval/calib_impact_wide200
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi3.utils.basic import write_ply  # noqa: E402
from tools.fisheye_camera import OpenCVFisheyeCamera  # noqa: E402
from tools.fisheye_pose_experiments import (  # noqa: E402
    load_clip, make_rig_views, rig_ownership_masks, rig_consistency,
    aggregate_rig_poses, to_tensor, run_model, load_pi3x)
from tools.rig_selfcalib_optimize import ds_unproject  # noqa: E402
from tools.pose_metrics import umeyama, align_sim3, ate_rmse, rot_angle_deg  # noqa: E402

CONF_THRE = 0.1
COLORS = ['#000000', '#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7',
          '#56B4E9', '#F0E442']


def ray_dirs_grid(cam_or_intr, size, step=8):
    """(dirs, valid) on a pixel grid for a DS dict or a camera object with unproject."""
    if isinstance(cam_or_intr, dict):
        return ds_unproject(cam_or_intr, size=size, step=step)
    u, v = np.meshgrid(np.arange(0, size, step, dtype=np.float64),
                       np.arange(0, size, step, dtype=np.float64))
    return cam_or_intr.unproject(u, v), np.ones(u.shape, bool)


def ang_diff_deg(a, b, size):
    da, va = ray_dirs_grid(a, size)
    db, vb = ray_dirs_grid(b, size)
    m = va & vb
    ang = np.degrees(np.arccos(np.clip((da[m] * db[m]).sum(-1), -1, 1)))
    return float(ang.mean()), float(ang.max())


def build_camera(spec, gt_intr):
    kind, _, rest = spec.partition(':')
    if kind == 'gt':
        return gt_intr, dict(kind='gt')
    if kind == 'ds':
        fx_rel, dxi, da = (float(x) for x in rest.split(':'))
        return dict(gt_intr, fx=gt_intr['fx'] * fx_rel, fy=gt_intr['fy'] * fx_rel,
                    xi=gt_intr['xi'] + dxi, alpha=gt_intr['alpha'] + da), \
            dict(kind='ds', fx_rel=fx_rel, dxi=dxi, dalpha=da)
    if kind == 'dsjson':
        e = json.load(open(rest))['est']
        return dict(gt_intr, fx=e['fx'], fy=e['fx'], xi=e['xi'], alpha=e['alpha']), \
            dict(kind='dsjson', src=rest)
    if kind == 'curve':
        from tools.real_selfcalib_curve import RThetaCurveCamera
        est = json.load(open(rest))['est']
        return RThetaCurveCamera(
            est['knots_deg'], est['r_est'], gt_intr['cx'], gt_intr['cy'],
            128.0, None, gt_intr['width'], gt_intr['height']), \
            dict(kind='curve', src=rest)
    if kind == 'colmap':
        c = json.load(open(rest))['camera']
        return OpenCVFisheyeCamera(
            fx=c['fx'], fy=c['fy'], cx=c['cx'], cy=c['cy'], k=c['k'],
            theta_max_deg=135, width=gt_intr['width'], height=gt_intr['height']), \
            dict(kind='colmap', src=rest)
    raise ValueError(f'unknown variant spec: {spec}')


def gt_cloud_from_depth(scene_dir, idxs, gt_poses, rays, step=2, cap=600_000):
    pts = []
    for i, T in zip(idxs, gt_poses):
        d = np.asarray(Image.open(
            os.path.join(scene_dir, 'results', f'depth{i:06d}.png'))).astype(np.float64) / 6553.5
        d = d[::step, ::step]
        r = rays[::step, ::step]
        m = d > 0
        cam_pts = r[m] * d[m][:, None]
        pts.append(cam_pts @ T[:3, :3].T + T[:3, 3])
    pts = np.concatenate(pts)
    if len(pts) > cap:
        pts = pts[np.random.default_rng(0).choice(len(pts), cap, replace=False)]
    return pts


def nn_metrics(src, ref):
    """NN distances src->ref in meters -> median cm + acc@5cm/@2cm."""
    d, _ = cKDTree(ref).query(src, workers=-1)
    return dict(med_cm=float(np.median(d) * 100), mean_cm=float(d.mean() * 100),
                acc_5cm=float((d < 0.05).mean()), acc_2cm=float((d < 0.02).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene_dir', default='data/replica_fisheye/room0_wide200')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num', type=int, default=40)
    ap.add_argument('--stride', type=int, default=25)
    ap.add_argument('--rig_tilt', type=float, default=60.0)
    ap.add_argument('--rig_fov', type=float, default=100.0)
    ap.add_argument('--rig_size', type=int, default=336)
    ap.add_argument('--variants', nargs='+', required=True)
    ap.add_argument('--cloud_pts', type=int, default=400_000)
    ap.add_argument('--save_ply', action='store_true')
    ap.add_argument('--out_dir', default='outputs/fisheye_eval/calib_impact_wide200')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pi3x_ckpt', default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    idxs, imgs_full, gt_poses, rays, gt_intr = load_clip(
        args.scene_dir, args.start, args.start + args.num * args.stride,
        args.stride, crop=512)
    N = len(idxs)
    size = gt_intr['width']
    print(f'clip: {N} frames [{idxs[0]}..{idxs[-1]}] stride {args.stride}, '
          f'rig t{args.rig_tilt:.0f}/f{args.rig_fov:.0f}@{args.rig_size}px')

    gt_cloud = gt_cloud_from_depth(args.scene_dir, idxs, gt_poses, rays)
    extent = np.linalg.norm(gt_poses[:, :3, 3] - gt_poses[:, :3, 3].mean(0), axis=-1).max()
    print(f'GT cloud: {len(gt_cloud)} pts, traj extent {extent:.2f} m')

    model = load_pi3x(args.device, args.pi3x_ckpt, multimodal=False)
    rng = np.random.default_rng(0)
    results, traj, clouds = {}, {}, {}

    for var in args.variants:
        name, _, spec = var.partition('=')
        spec = spec or name
        cam, info = build_camera(spec, gt_intr)
        ang_mean, ang_max = ang_diff_deg(cam, gt_intr, size)
        print(f'\n=== {name} ({info["kind"]}) — model ang err {ang_mean:.3f} deg ===',
              flush=True)
        t0 = time.time()

        views, E, _ = make_rig_views(imgs_full, cam, args.rig_size, args.rig_fov,
                                     args.rig_tilt)
        K = views.shape[1]
        res = run_model(model, to_tensor(
            views.reshape(N * K, args.rig_size, args.rig_size, 3), args.device),
            args.device, full=True)
        pred_views = res['camera_poses'].reshape(N, K, 4, 4)
        pred = aggregate_rig_poses(pred_views, E)
        rc_rot, rc_trans = rig_consistency(pred_views, E)

        own = rig_ownership_masks(cam, args.rig_size, args.rig_fov, args.rig_tilt,
                                  fisheye_size=size)
        lp = res['local_points'].reshape(N, K, args.rig_size, args.rig_size, 3)
        conf = 1 / (1 + np.exp(-res['conf'].reshape(N, K, args.rig_size, args.rig_size)))
        keep = own[None] & (conf > CONF_THRE)
        world = np.einsum('nkij,nkhwj->nkhwi', pred_views[..., :3, :3], lp) \
            + pred_views[:, :, None, None, :3, 3]
        pts, cols = world[keep], views[keep]
        if len(pts) > args.cloud_pts:
            sel = rng.choice(len(pts), args.cloud_pts, replace=False)
            pts, cols = pts[sel], cols[sel]

        # true-GT scores
        aligned, _ = align_sim3(pred.astype(np.float64), gt_poses)
        rel = np.transpose(aligned[:, :3, :3], (0, 2, 1)) @ gt_poses[:, :3, :3]
        ate_m = ate_rmse(aligned, gt_poses)
        s, R, t = umeyama(pred[:, :3, 3], gt_poses[:, :3, 3])
        pts_gtframe = (s * (R @ pts.T)).T + t
        acc = nn_metrics(pts_gtframe, gt_cloud)
        comp = nn_metrics(gt_cloud, pts_gtframe)

        traj[name], clouds[name] = pred, pts_gtframe
        np.savez(os.path.join(args.out_dir, f'poses_{name}.npz'),
                 pred=pred, idxs=np.array(idxs))
        if args.save_ply:
            write_ply(pts_gtframe, cols, path=os.path.join(args.out_dir, f'cloud_{name}.ply'))
        results[name] = dict(
            info=info, ang_mean_deg=ang_mean, ang_max_deg=ang_max,
            rig_rot_err_deg=rc_rot, rig_trans_ratio=rc_trans,
            ate_m=float(ate_m), ate_over_extent=float(ate_m / extent),
            rot_vs_gt_deg=float(rot_angle_deg(rel).mean()),
            cloud_acc=acc, cloud_comp=comp,
            n_cloud_pts=int(len(pts)), runtime_s=round(time.time() - t0, 1))
        print(f'ATE {ate_m * 100:.1f} cm ({ate_m / extent:.4f} ext), '
              f'rot {results[name]["rot_vs_gt_deg"]:.2f} deg | cloud acc med '
              f'{acc["med_cm"]:.1f} cm @5cm {acc["acc_5cm"]:.3f} | comp med '
              f'{comp["med_cm"]:.1f} cm ({results[name]["runtime_s"]}s)')

    del model
    out = dict(config=vars(args), frames=idxs, extent_m=float(extent), results=results)
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as fp:
        json.dump(out, fp, indent=2)

    print(f'\n{"variant":10s} {"ang(deg)":>9s} {"ATE(cm)":>8s} {"ATE/ext":>8s} '
          f'{"rot(deg)":>8s} {"acc med(cm)":>11s} {"acc@5cm":>8s} {"comp@5cm":>8s}')
    for name, r in results.items():
        print(f'{name:10s} {r["ang_mean_deg"]:9.3f} {100 * r["ate_m"]:8.1f} '
              f'{r["ate_over_extent"]:8.4f} {r["rot_vs_gt_deg"]:8.2f} '
              f'{r["cloud_acc"]["med_cm"]:11.1f} {r["cloud_acc"]["acc_5cm"]:8.3f} '
              f'{r["cloud_comp"]["acc_5cm"]:8.3f}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    order = list(traj)
    for i, name in enumerate(order):
        al, _ = align_sim3(traj[name].astype(np.float64), gt_poses)
        c = al[:, :3, 3]
        axes[0].plot(c[:, 0], c[:, 2], marker='.', ms=3, lw=1.5,
                     color=COLORS[(i + 1) % len(COLORS)], label=name)
    c = gt_poses[:, :3, 3]
    axes[0].plot(c[:, 0], c[:, 2], 'k--', lw=1.5, label='GT')
    axes[0].set(xlabel='x (m)', ylabel='z (m)', title='trajectories (Sim3-aligned to GT)')
    axes[0].axis('equal')
    axes[0].grid(alpha=.3)
    axes[0].legend(fontsize=8)
    xs = [max(results[n]['ang_mean_deg'], 1e-3) for n in order]
    for ax, key, get, ylab in [
            (axes[1], 'ate', lambda r: 100 * r['ate_m'], 'ATE vs GT (cm)'),
            (axes[2], 'cloud', lambda r: r['cloud_acc']['med_cm'],
             'cloud accuracy median (cm)')]:
        for i, name in enumerate(order):
            ax.plot(xs[i], get(results[name]), 'o', ms=8,
                    color=COLORS[(i + 1) % len(COLORS)])
            ax.annotate(name, (xs[i], get(results[name])),
                        textcoords='offset points', xytext=(6, 4), fontsize=8)
        ax.set(xscale='log', xlabel='calibration model error (deg)', ylabel=ylab)
        ax.grid(alpha=.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'calib_impact.png'), dpi=130)
    print(f'\nsaved -> {args.out_dir}/metrics.json, calib_impact.png')


if __name__ == '__main__':
    main()
