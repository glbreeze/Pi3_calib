"""Pi3 / Pi3X on REAL fisheye video (Insta360 X5 front lens, OpenCV-fisheye bundle).

No GT poses/depth here, so evaluation leans on the GT-free signals validated in
simulation (see docs/fisheye_research_todo.md):
  - intra-rig consistency: predicted view-to-view rotation vs the known rig
    extrinsics E_v, and intra-rig |t| / inter-frame baseline (must be ~0),
  - cross-method agreement: Sim(3)-aligned trajectory distance between methods,
  - qualitative: fused point clouds + trajectory plots.

Experiments (`--exp`):
  pi3_rig / pi3x_rig / pi3x_rig_intr — fisheye -> K virtual pinholes (shared optical
      center, known pure-rotation extrinsics) -> model -> aggregate per-frame pose
  pi3_undist / pi3x_undist          — single center pinhole (undistort baseline)
  pi3_raw / pi3x_raw                — raw fisheye frames straight into the model

Usage:
  python tools/real_fisheye_run.py --data_dir /home/asus/datasets/insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1 \
      --exp pi3x_rig pi3_rig pi3_undist --start 0 --num 40 --stride 20 \
      --out_dir outputs/real_fisheye/clip0 --save_ply
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi3.utils.basic import write_ply  # noqa: E402
from tools.fisheye_camera import load_insta360_camera  # noqa: E402
from tools.fisheye_pose_experiments import (  # noqa: E402
    make_rig_views, rig_ownership_masks, rig_consistency, aggregate_rig_poses,
    undistort_images, to_tensor, run_model, load_pi3, load_pi3x, rig_rotations)
from tools.pose_metrics import align_sim3, ate_rmse, rot_angle_deg  # noqa: E402

CONF_THRE = 0.1


# ------------------------------------------------------------------ data loading

def list_frames(data_dir, start, num, stride, frames=None):
    files = sorted(f for f in os.listdir(os.path.join(data_dir, 'images')) if f.endswith('.png'))
    idxs = frames if frames else list(range(start, min(start + num * stride, len(files)), stride))
    return idxs, [os.path.join(data_dir, 'images', files[i]) for i in idxs]


def load_images(paths):
    return np.stack([np.asarray(Image.open(p).convert('RGB')) for p in paths])


def resize_square(imgs, size):
    return np.stack([cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in imgs])


# ------------------------------------------------------------- GT-free diagnostics

def rig_consistency_per_frame(pred_views, E):
    """Per-frame (rot err deg vs E_v, intra-rig |t| / mean inter-frame baseline)."""
    N = pred_views.shape[0]
    inv0 = np.linalg.inv(pred_views[:, 0])
    rel = np.einsum('nij,nkjl->nkil', inv0, pred_views)
    rot_err = rot_angle_deg(np.transpose(E[None, 1:, :3, :3], (0, 1, 3, 2)) @ rel[:, 1:, :3, :3])
    t_intra = np.linalg.norm(rel[:, 1:, :3, 3], axis=-1)
    base = np.linalg.norm(np.diff(pred_views[:, 0, :3, 3], axis=0), axis=-1).mean() if N > 1 else 1.0
    return rot_err.mean(axis=1), t_intra.mean(axis=1) / max(base, 1e-9)


def cross_frame_consistency(pred_views, E):
    """Adjacent-frame motion agreement across rig views (no zero anchor).

    Each view k measures the same camera motion up to a known conjugation:
    T_k(t->t+1) = E_k^-1 T_cam E_k. Deconjugating with the known rig rotation
    gives K estimates of T_cam per frame pair; their scatter around the mean is
    the residual. A static per-view bias D_k (constant over t) cancels to first
    order (leaks only through its commutator with T_cam, ~|motion|*|D_k|),
    unlike the intra-frame residual which sees D_k at full strength.

    Returns (rot_scatter_deg, trans_scatter/base, trans_scatter/pair,
             per-pair rot, per-pair trans/base):
      rot:        mean geodesic angle to the per-pair chordal-mean rotation (deg,
                  scale-free — usable on rotation-dominant clips),
      trans/base: mean |t_k - mean_t| over the trajectory-mean baseline
                  (comparable to the intra-frame trans_ratio),
      trans/pair: same scatter normalized per pair by that pair's |mean_t|.
    """
    N, K = pred_views.shape[:2]
    if N < 2:
        return 0.0, 0.0, 0.0, np.zeros(0), np.zeros(0)
    T = np.linalg.inv(pred_views[:-1]) @ pred_views[1:]          # (N-1, K, 4, 4)
    That = E[None] @ T @ np.linalg.inv(E)[None]                  # K estimates of T_cam
    R, t = That[..., :3, :3], That[..., :3, 3]
    U, _, Vt = np.linalg.svd(R.mean(axis=1))                     # per-pair chordal mean
    U[np.linalg.det(U @ Vt) < 0, :, -1] *= -1
    Rbar = U @ Vt
    rot_sc = rot_angle_deg(np.transpose(Rbar, (0, 2, 1))[:, None] @ R)   # (N-1, K)
    tbar = t.mean(axis=1, keepdims=True)
    t_sc = np.linalg.norm(t - tbar, axis=-1)                     # (N-1, K)
    base = np.linalg.norm(np.diff(pred_views[:, 0, :3, 3], axis=0), axis=-1).mean()
    pair_t = np.linalg.norm(tbar[:, 0], axis=-1)                 # (N-1,)
    return (float(rot_sc.mean()), float(t_sc.mean() / max(base, 1e-9)),
            float((t_sc.mean(axis=1) / np.maximum(pair_t, 1e-9)).mean()),
            rot_sc.mean(axis=1), t_sc.mean(axis=1) / max(base, 1e-9))


def motion_stats(poses):
    """Inter-frame rotation / translation of a trajectory (translation in pred units)."""
    rel = np.linalg.inv(poses[:-1]) @ poses[1:]
    rot = rot_angle_deg(rel[:, :3, :3])
    t = np.linalg.norm(rel[:, :3, 3], axis=-1)
    span = np.linalg.norm(poses[:, :3, 3] - poses[:, :3, 3].mean(0), axis=-1).max()
    return dict(interframe_rot_mean_deg=float(rot.mean()), interframe_rot_max_deg=float(rot.max()),
                interframe_trans_mean=float(t.mean()), path_len=float(t.sum()),
                extent=float(span), n_frames=int(len(poses)))


def agreement(pa, pb):
    """Sim(3)-aligned disagreement between two trajectories (scale-normalized ATE + rot)."""
    aligned, _ = align_sim3(np.asarray(pa, np.float64), np.asarray(pb, np.float64))
    scale = np.linalg.norm(pb[:, :3, 3] - pb[:, :3, 3].mean(0), axis=-1).max()
    rel = np.transpose(aligned[:, :3, :3], (0, 2, 1)) @ pb[:, :3, :3]
    return dict(ate_over_extent=float(ate_rmse(aligned, pb) / max(scale, 1e-9)),
                rot_mean_deg=float(rot_angle_deg(rel).mean()))


def rig_coverage(cam, view_size, view_fov_deg, tilt_deg, n=512):
    """Fraction of the fisheye's valid solid angle covered by the union of rig views,
    and per-view fraction of non-black pixels."""
    f = (view_size / 2) / np.tan(np.radians(view_fov_deg) / 2)
    c = (view_size - 1) / 2
    uu, vv = np.meshgrid(np.arange(view_size), np.arange(view_size))
    d_view = np.stack([(uu - c) / f, (vv - c) / f, np.ones_like(uu, dtype=np.float64)], -1)
    d_view /= np.linalg.norm(d_view, axis=-1, keepdims=True)
    per_view = []
    Rs = rig_rotations(tilt_deg)
    for R in Rs:
        _, _, valid = cam.project(d_view @ R.T)
        per_view.append(float(valid.mean()))

    # sample the camera's valid FOV cone uniformly on the sphere, ask if any view sees it
    th_max = cam.theta_max
    rng = np.random.default_rng(0)
    cz = rng.uniform(np.cos(th_max), 1.0, 200_000)
    phi = rng.uniform(0, 2 * np.pi, 200_000)
    st = np.sqrt(1 - cz ** 2)
    dirs = np.stack([st * np.cos(phi), st * np.sin(phi), cz], -1)
    seen = np.zeros(len(dirs), bool)
    lim = np.tan(np.radians(view_fov_deg) / 2)
    for R in Rs:
        d = dirs @ R  # cam dirs -> view frame (R maps view->cam)
        inside = (d[:, 2] > 1e-6) & (np.abs(d[:, 0] / np.maximum(d[:, 2], 1e-9)) <= lim) \
            & (np.abs(d[:, 1] / np.maximum(d[:, 2], 1e-9)) <= lim)
        seen |= inside
    return dict(per_view_valid=per_view, fov_covered=float(seen.mean()))


def save_traj_plot(traj_by_exp, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for name, P in traj_by_exp.items():
        c = P[:, :3, 3]
        c = c - c.mean(0)
        s = np.linalg.norm(c, axis=-1).max()
        c = c / max(s, 1e-9)
        axes[0].plot(c[:, 0], c[:, 2], marker='.', ms=3, label=name)
        axes[1].plot(c[:, 0], c[:, 1], marker='.', ms=3, label=name)
    axes[0].set(xlabel='x', ylabel='z', title='top view (normalized, each traj self-scaled)')
    axes[1].set(xlabel='x', ylabel='y', title='front view')
    for a in axes:
        a.axis('equal')
        a.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='/home/asus/datasets/'
                    'insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1')
    ap.add_argument('--exp', nargs='+', default=['pi3x_rig'],
                    choices=['pi3_rig', 'pi3x_rig', 'pi3x_rig_intr',
                             'pi3_undist', 'pi3x_undist', 'pi3_raw', 'pi3x_raw'])
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num', type=int, default=40, help='number of frames in the clip')
    ap.add_argument('--stride', type=int, default=20)
    ap.add_argument('--frames', type=str, default=None, help='explicit comma-separated indices')
    ap.add_argument('--rig_tilt', type=float, default=55.0)
    ap.add_argument('--rig_fov', type=float, default=100.0)
    ap.add_argument('--rig_size', type=int, default=336)
    ap.add_argument('--undist_fov', type=float, default=90.0)
    ap.add_argument('--undist_size', type=int, default=504)
    ap.add_argument('--raw_size', type=int, default=504)
    ap.add_argument('--save_ply', action='store_true')
    ap.add_argument('--ply_max_pts', type=int, default=2_000_000)
    ap.add_argument('--out_dir', default='outputs/real_fisheye/clip0')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pi3_ckpt', default=None)
    ap.add_argument('--pi3x_ckpt', default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cam, manifest = load_insta360_camera(args.data_dir)
    frames = [int(x) for x in args.frames.split(',')] if args.frames else None
    idxs, paths = list_frames(args.data_dir, args.start, args.num, args.stride, frames)
    imgs_full = load_images(paths)
    N = len(idxs)
    print(f'clip: {N} frames [{idxs[0]}..{idxs[-1]}] stride {args.stride}, '
          f'{imgs_full.shape[2]}x{imgs_full.shape[1]} fisheye, '
          f'f={cam.fx:.1f} theta_max={np.degrees(cam.theta_max):.0f} deg')

    metrics_path = os.path.join(args.out_dir, 'metrics.json')
    all_metrics, traj = {}, {}
    device = args.device

    for exp in args.exp:
        print(f'\n=== {exp} ===', flush=True)
        t0 = time.time()
        m = {}
        pts = colors = None

        if exp.endswith('rig') or exp.endswith('rig_intr'):
            views, E, pin = make_rig_views(imgs_full, cam, args.rig_size, args.rig_fov, args.rig_tilt)
            K = views.shape[1]
            cov = rig_coverage(cam, args.rig_size, args.rig_fov, args.rig_tilt)
            m['coverage'] = cov
            print(f'rig: {N}x{K} views @{args.rig_size}px, hfov {args.rig_fov} (f={pin["fx"]:.1f}), '
                  f'tilt {args.rig_tilt} | per-view valid {np.round(cov["per_view_valid"], 3)} '
                  f'| fisheye FOV covered {cov["fov_covered"]:.3f}')
            for k in range(K):
                Image.fromarray(views[0, k]).save(os.path.join(args.out_dir, f'rig_sample0_v{k}.jpg'))
            flat = views.reshape(N * K, args.rig_size, args.rig_size, 3)
            if exp == 'pi3_rig':
                model = load_pi3(device, args.pi3_ckpt)
                Kt = None
            else:
                with_intr = exp == 'pi3x_rig_intr'
                model = load_pi3x(device, args.pi3x_ckpt, multimodal=with_intr)
                Kt = None
                if with_intr:
                    Kt = torch.tensor([[pin['fx'], 0, pin['cx']], [0, pin['fy'], pin['cy']],
                                       [0, 0, 1.0]]).float()[None, None].repeat(1, N * K, 1, 1).to(device)
            res = run_model(model, to_tensor(flat, device), device, intrinsics=Kt, full=True)
            del model
            torch.cuda.empty_cache()

            pred_views = res['camera_poses'].reshape(N, K, 4, 4)
            pred = aggregate_rig_poses(pred_views, E)
            rc_rot, rc_trans = rig_consistency(pred_views, E)
            pf_rot, pf_trans = rig_consistency_per_frame(pred_views, E)
            m['rig_rot_err_deg'] = rc_rot
            m['rig_trans_ratio'] = rc_trans
            m['rig_rot_err_per_frame'] = [round(float(x), 3) for x in pf_rot]
            m['rig_trans_ratio_per_frame'] = [round(float(x), 4) for x in pf_trans]
            print(f'rig consistency: rot {rc_rot:.2f} deg (per-frame max {pf_rot.max():.2f}), '
                  f'intra-rig |t|/baseline {rc_trans:.3f} (max {pf_trans.max():.3f})')
            np.savez(os.path.join(args.out_dir, f'poses_views_{exp}.npz'),
                     pred_views=pred_views, E=E, idxs=np.array(idxs))
            if args.save_ply:
                own = rig_ownership_masks(cam, args.rig_size, args.rig_fov, args.rig_tilt,
                                          fisheye_size=cam.width)
                lp = res['local_points'].reshape(N, K, args.rig_size, args.rig_size, 3)
                conf = 1 / (1 + np.exp(-res['conf'].reshape(N, K, args.rig_size, args.rig_size)))
                keep = own[None] & (conf > CONF_THRE)
                world = np.einsum('nkij,nkhwj->nkhwi', pred_views[..., :3, :3], lp) \
                    + pred_views[:, :, None, None, :3, 3]
                pts, colors = world[keep], views[keep]

        elif exp.endswith('undist'):
            und, pin = undistort_images(imgs_full, cam, args.undist_size, args.undist_fov)
            Image.fromarray(und[0]).save(os.path.join(args.out_dir, 'undist_sample0.jpg'))
            print(f'undistort: {args.undist_size}px pinhole, hfov {args.undist_fov} '
                  f'(f={pin["fx"]:.1f})')
            model = load_pi3(device, args.pi3_ckpt) if exp == 'pi3_undist' \
                else load_pi3x(device, args.pi3x_ckpt, multimodal=False)
            res = run_model(model, to_tensor(und, device), device, full=True)
            del model
            torch.cuda.empty_cache()
            pred = res['camera_poses']
            if args.save_ply:
                conf = 1 / (1 + np.exp(-res['conf'][..., 0]))
                keep = conf > CONF_THRE
                pts, colors = res['points'][keep], und[keep]

        else:  # raw fisheye
            raw = resize_square(imgs_full, args.raw_size)
            Image.fromarray(raw[0]).save(os.path.join(args.out_dir, 'raw_sample0.jpg'))
            print(f'raw fisheye resized to {args.raw_size}px')
            model = load_pi3(device, args.pi3_ckpt) if exp == 'pi3_raw' \
                else load_pi3x(device, args.pi3x_ckpt, multimodal=False)
            res = run_model(model, to_tensor(raw, device), device, full=True)
            del model
            torch.cuda.empty_cache()
            pred = res['camera_poses']
            if args.save_ply:
                conf = 1 / (1 + np.exp(-res['conf'][..., 0]))
                keep = conf > CONF_THRE
                pts, colors = res['points'][keep], raw[keep]

        m['motion'] = motion_stats(pred)
        m['runtime_s'] = round(time.time() - t0, 1)
        traj[exp] = pred
        np.savez(os.path.join(args.out_dir, f'poses_{exp}.npz'), pred=pred, idxs=np.array(idxs))
        if pts is not None and len(pts):
            if len(pts) > args.ply_max_pts:
                sel = np.random.default_rng(0).choice(len(pts), args.ply_max_pts, replace=False)
                pts, colors = pts[sel], colors[sel]
            write_ply(pts, colors, path=os.path.join(args.out_dir, f'cloud_{exp}.ply'))
            print(f'ply: {len(pts)} pts')
        all_metrics[exp] = m
        print(f'motion: {json.dumps(m["motion"])}  ({m["runtime_s"]}s)')

        # incremental write so a later crash cannot lose finished experiments
        with open(metrics_path, 'w') as fp:
            json.dump(dict(config=vars(args), frames=idxs, metrics=all_metrics), fp, indent=2)

    # cross-method agreement (GT-free): is the geometry reproducible across pipelines?
    names = list(traj)
    agree = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            agree[f'{names[i]}|{names[j]}'] = agreement(traj[names[i]], traj[names[j]])
    if agree:
        print('\ncross-method agreement (Sim3-aligned ATE / trajectory extent, mean rot err):')
        for k, v in agree.items():
            print(f'  {k:32s} {v["ate_over_extent"]:.4f}  {v["rot_mean_deg"]:.2f} deg')
    with open(metrics_path, 'w') as fp:
        json.dump(dict(config=vars(args), frames=idxs, metrics=all_metrics,
                       agreement=agree), fp, indent=2)
    save_traj_plot(traj, os.path.join(args.out_dir, 'trajectories.png'))
    print(f'\nsaved -> {metrics_path}')


if __name__ == '__main__':
    main()
