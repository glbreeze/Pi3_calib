"""Downstream impact of calibration quality on the real fisheye clip (ATE + cloud).

Compares calibration variants — factory GT, COLMAP self-calibration, our rig
self-calibration, and deliberately wrong intrinsics (the self-calib inits) — by
feeding each one into the same downstream pipeline (fisheye -> pinhole rig ->
Pi3X -> aggregated trajectory + fused point cloud) and measuring how far the
result drifts from references:

  - trajectory: Sim(3)-aligned ATE / extent + mean rotation error vs a COLMAP
    pseudo-GT trajectory (SIFT + BA with intrinsics FROZEN at factory values,
    fully independent of Pi3X; produced by real_colmap_baseline.py
    --fix_intrinsics), and vs the factory-GT variant of this same pipeline,
  - point cloud: nearest-neighbor distances vs the factory-GT variant's cloud
    (after the trajectory Sim3), and vs the COLMAP sparse 3D points,
  - GT-free: intra-rig consistency, as everywhere else.

Variant spec (--variants, each "name=kind:...")
  gt                      factory camera (reference variant)
  colmap:<result.json>    OPENCV_FISHEYE from a real_colmap_baseline.py run
  curve:<selfcalib.json>  r(theta) curve from a real_selfcalib_curve.py run (est)
  param:<f_rel>:<k1>      perturbed equidistant r = f*f_rel*theta*(1+k1 theta^2)

Usage:
  python tools/real_calib_impact.py --start 0 --num 40 --stride 20 \
      --colmap_ref outputs/real_fisheye/colmap_ref40_s20 \
      --variants gt colmap=colmap:outputs/real_fisheye/colmap_10f_f085k1p/colmap_result.json \
                 ours=curve:outputs/real_fisheye/selfcalib/ss_t30_f085k1p.json \
                 wrong=param:0.85:0.05 \
      --out_dir outputs/real_fisheye/calib_impact --save_ply
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi3.utils.basic import write_ply  # noqa: E402
from tools.fisheye_camera import OpenCVFisheyeCamera, load_insta360_camera  # noqa: E402
from tools.fisheye_pose_experiments import (  # noqa: E402
    make_rig_views, rig_ownership_masks, rig_consistency, aggregate_rig_poses,
    to_tensor, run_model, load_pi3x)
from tools.real_fisheye_run import (  # noqa: E402
    list_frames, load_images, rig_consistency_per_frame, agreement)
from tools.real_selfcalib import model_angular_diff_deg  # noqa: E402
from tools.real_selfcalib_curve import RThetaCurveCamera  # noqa: E402
from tools.pose_metrics import umeyama, align_sim3, ate_rmse, rot_angle_deg  # noqa: E402

CONF_THRE = 0.1
# Okabe-Ito, fixed assignment by variant order (CVD-safe)
COLORS = ['#000000', '#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9']


def build_camera(spec, cam_gt):
    kind, _, rest = spec.partition(':')
    if kind == 'gt':
        return cam_gt, dict(kind='gt')
    if kind == 'colmap':
        c = json.load(open(rest))['camera']
        return OpenCVFisheyeCamera(
            fx=c['fx'], fy=c['fy'], cx=c['cx'], cy=c['cy'], k=c['k'],
            theta_max_deg=np.degrees(cam_gt.theta_max), valid_radius=cam_gt.valid_radius,
            width=cam_gt.width, height=cam_gt.height), dict(kind='colmap', src=rest)
    if kind == 'curve':
        est = json.load(open(rest))['est']
        return RThetaCurveCamera(
            est['knots_deg'], est['r_est'], cam_gt.cx, cam_gt.cy,
            np.degrees(cam_gt.theta_max), cam_gt.valid_radius,
            cam_gt.width, cam_gt.height), dict(kind='curve', src=rest)
    if kind == 'param':
        f_rel, k1 = (float(x) for x in rest.split(':'))
        return OpenCVFisheyeCamera(
            fx=cam_gt.fx * f_rel, fy=cam_gt.fy * f_rel, cx=cam_gt.cx, cy=cam_gt.cy,
            k=(k1, 0, 0, 0), theta_max_deg=np.degrees(cam_gt.theta_max),
            valid_radius=cam_gt.valid_radius, width=cam_gt.width,
            height=cam_gt.height), dict(kind='param', f_rel=f_rel, k1=k1)
    raise ValueError(f'unknown variant spec: {spec}')


def sim3_from_traj(src_poses, dst_poses):
    s, R, t = umeyama(src_poses[:, :3, 3], dst_poses[:, :3, 3])
    return s, R, t


def apply_sim3(pts, s, R, t):
    return (s * (R @ pts.T)).T + t


def traj_error(pred, ref):
    """Sim3-aligned ATE / ref extent + mean rotation error (deg)."""
    aligned, _ = align_sim3(pred.astype(np.float64), ref.astype(np.float64))
    extent = np.linalg.norm(ref[:, :3, 3] - ref[:, :3, 3].mean(0), axis=-1).max()
    rel = np.transpose(aligned[:, :3, :3], (0, 2, 1)) @ ref[:, :3, :3]
    return dict(ate_over_extent=float(ate_rmse(aligned, ref) / max(extent, 1e-9)),
                rot_mean_deg=float(rot_angle_deg(rel).mean()))


def cloud_vs_cloud(pts_src, pts_ref, scale):
    """NN distances src->ref, normalized by a robust ref scene scale."""
    d, _ = cKDTree(pts_ref).query(pts_src, workers=-1)
    return dict(med_over_scale=float(np.median(d) / scale),
                mean_over_scale=float(d.mean() / scale),
                acc_1pct=float((d < 0.01 * scale).mean()),
                acc_2pct=float((d < 0.02 * scale).mean()))


def scene_scale(pts):
    return float(np.percentile(np.linalg.norm(pts - pts.mean(0), axis=-1), 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='/home/asus/datasets/'
                    'insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num', type=int, default=40)
    ap.add_argument('--stride', type=int, default=20)
    ap.add_argument('--rig_tilt', type=float, default=55.0)
    ap.add_argument('--rig_fov', type=float, default=100.0)
    ap.add_argument('--rig_size', type=int, default=336)
    ap.add_argument('--variants', nargs='+', required=True,
                    help='each "name=kind:args", kinds: gt | colmap:<json> | '
                         'curve:<json> | param:<f_rel>:<k1>')
    ap.add_argument('--colmap_ref', default=None,
                    help='dir of a real_colmap_baseline.py --fix_intrinsics run '
                         '(pseudo-GT trajectory + sparse points)')
    ap.add_argument('--cloud_pts', type=int, default=400_000,
                    help='per-variant cloud subsample for NN metrics')
    ap.add_argument('--save_ply', action='store_true')
    ap.add_argument('--out_dir', default='outputs/real_fisheye/calib_impact')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pi3x_ckpt', default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cam_gt, _ = load_insta360_camera(args.data_dir)
    idxs, paths = list_frames(args.data_dir, args.start, args.num, args.stride)
    imgs_full = load_images(paths)
    N = len(idxs)
    print(f'clip: {N} frames [{idxs[0]}..{idxs[-1]}] stride {args.stride}, '
          f'rig t{args.rig_tilt:.0f}/f{args.rig_fov:.0f}@{args.rig_size}px')

    ref_poses = ref_idx = ref_pts3d = None
    if args.colmap_ref:
        z = np.load(os.path.join(args.colmap_ref, 'poses.npz'))
        ref_poses, ref_idx, ref_pts3d = z['poses'], list(z['idxs']), z['points3d']
        print(f'colmap pseudo-GT: {len(ref_idx)}/{N} frames registered, '
              f'{len(ref_pts3d)} sparse pts')

    model = load_pi3x(args.device, args.pi3x_ckpt, multimodal=False)
    rng = np.random.default_rng(0)
    results, traj, clouds = {}, {}, {}

    for var in args.variants:
        name, _, spec = var.partition('=')
        spec = spec or name  # bare "gt" allowed
        cam, info = build_camera(spec, cam_gt)
        ang_mean, ang_max = model_angular_diff_deg(cam, cam_gt)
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
        pf_rot, pf_trans = rig_consistency_per_frame(pred_views, E)

        own = rig_ownership_masks(cam, args.rig_size, args.rig_fov, args.rig_tilt,
                                  fisheye_size=cam.width)
        lp = res['local_points'].reshape(N, K, args.rig_size, args.rig_size, 3)
        conf = 1 / (1 + np.exp(-res['conf'].reshape(N, K, args.rig_size, args.rig_size)))
        keep = own[None] & (conf > CONF_THRE)
        world = np.einsum('nkij,nkhwj->nkhwi', pred_views[..., :3, :3], lp) \
            + pred_views[:, :, None, None, :3, 3]
        pts, cols = world[keep], views[keep]
        if len(pts) > args.cloud_pts:
            sel = rng.choice(len(pts), args.cloud_pts, replace=False)
            pts, cols = pts[sel], cols[sel]

        traj[name], clouds[name] = pred, pts
        np.savez(os.path.join(args.out_dir, f'poses_{name}.npz'),
                 pred=pred, pred_views=pred_views, idxs=np.array(idxs))
        if args.save_ply:
            write_ply(pts, cols, path=os.path.join(args.out_dir, f'cloud_{name}.ply'))
        results[name] = dict(
            info=info, ang_mean_deg=ang_mean, ang_max_deg=ang_max,
            rig_rot_err_deg=rc_rot, rig_trans_ratio=rc_trans,
            rig_rot_err_per_frame_max=float(pf_rot.max()),
            n_cloud_pts=int(len(pts)), runtime_s=round(time.time() - t0, 1))
        print(f'rig consistency rot {rc_rot:.2f} deg, trans {rc_trans:.3f} '
              f'({results[name]["runtime_s"]}s)')

    del model

    # ---- trajectory errors
    for name in traj:
        r = results[name]
        if ref_poses is not None:
            sel = [i for i, fi in enumerate(idxs) if fi in ref_idx]
            rsel = [ref_idx.index(idxs[i]) for i in sel]
            r['ate_vs_colmap'] = traj_error(traj[name][sel], ref_poses[rsel])
        if 'gt' in traj and name != 'gt':
            r['ate_vs_gtvariant'] = agreement(traj[name], traj['gt'])

    # ---- cloud vs the factory-GT variant's cloud (Sim3 from trajectories)
    if 'gt' in clouds:
        ref_cloud = clouds['gt']
        sc = scene_scale(ref_cloud)
        for name in clouds:
            if name == 'gt':
                continue
            s, R, t = sim3_from_traj(traj[name], traj['gt'])
            al = apply_sim3(clouds[name], s, R, t)
            results[name]['cloud_vs_gtvariant'] = dict(
                acc=cloud_vs_cloud(al, ref_cloud, sc),       # pred -> ref
                comp=cloud_vs_cloud(ref_cloud, al, sc))      # ref -> pred

    # ---- cloud vs COLMAP sparse points (independent geometric reference)
    if ref_poses is not None and len(ref_pts3d):
        sp_scale = scene_scale(ref_pts3d)
        for name in clouds:
            sel = [i for i, fi in enumerate(idxs) if fi in ref_idx]
            rsel = [ref_idx.index(idxs[i]) for i in sel]
            s, R, t = sim3_from_traj(traj[name][sel], ref_poses[rsel])
            al = apply_sim3(clouds[name], s, R, t)
            d, _ = cKDTree(al).query(ref_pts3d, workers=-1)
            results[name]['colmap_sparse_dist'] = dict(
                med_over_scale=float(np.median(d) / sp_scale),
                frac_within_1pct=float((d < 0.01 * sp_scale).mean()))

    out = dict(config=vars(args), frames=idxs, results=results)
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as fp:
        json.dump(out, fp, indent=2)

    # ---- summary table
    print(f'\n{"variant":12s} {"ang(deg)":>9s} {"ATE/ext(colmap)":>15s} {"rot(colmap)":>11s} '
          f'{"ATE/ext(gtvar)":>14s} {"cloud med%":>10s} {"acc@1%":>7s} {"sparse med%":>11s}')
    for name, r in results.items():
        ac = r.get('ate_vs_colmap', {})
        ag = r.get('ate_vs_gtvariant', {})
        cv = r.get('cloud_vs_gtvariant', {}).get('acc', {})
        sp = r.get('colmap_sparse_dist', {})
        print(f'{name:12s} {r["ang_mean_deg"]:9.3f} '
              f'{ac.get("ate_over_extent", float("nan")):15.4f} '
              f'{ac.get("rot_mean_deg", float("nan")):11.2f} '
              f'{ag.get("ate_over_extent", float("nan")):14.4f} '
              f'{100 * cv.get("med_over_scale", float("nan")):10.2f} '
              f'{cv.get("acc_1pct", float("nan")):7.3f} '
              f'{100 * sp.get("med_over_scale", float("nan")):11.2f}')

    # ---- plots
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    order = list(traj)
    for i, name in enumerate(order):
        if ref_poses is not None:
            sel = [j for j, fi in enumerate(idxs) if fi in ref_idx]
            rsel = [ref_idx.index(idxs[j]) for j in sel]
            al, _ = align_sim3(traj[name][sel].astype(np.float64), ref_poses[rsel])
            c = al[:, :3, 3]
        else:
            c = traj[name][:, :3, 3]
        axes[0].plot(c[:, 0], c[:, 2], marker='.', ms=3, lw=1.5,
                     color=COLORS[(i + 1) % len(COLORS)], label=name)
    if ref_poses is not None:
        c = ref_poses[:, :3, 3]
        axes[0].plot(c[:, 0], c[:, 2], 'k--', lw=1.5, label='colmap pseudo-GT')
    axes[0].set(xlabel='x', ylabel='z', title='trajectories (Sim3-aligned to pseudo-GT)')
    axes[0].axis('equal')
    axes[0].grid(alpha=.3)
    axes[0].legend(fontsize=8)

    xs = [max(results[n]['ang_mean_deg'], 1e-3) for n in order]
    ys = [results[n].get('ate_vs_colmap', {}).get('ate_over_extent', np.nan) for n in order]
    for i, name in enumerate(order):
        axes[1].plot(xs[i], ys[i], 'o', ms=8, color=COLORS[(i + 1) % len(COLORS)])
        axes[1].annotate(name, (xs[i], ys[i]), textcoords='offset points',
                         xytext=(6, 4), fontsize=8)
    axes[1].set(xscale='log', xlabel='calibration model error (deg, mean ray angle)',
                ylabel='ATE / extent vs COLMAP pseudo-GT',
                title='calibration error -> trajectory error')
    axes[1].grid(alpha=.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'calib_impact.png'), dpi=130)
    print(f'\nsaved -> {args.out_dir}/metrics.json, calib_impact.png')


if __name__ == '__main__':
    main()
