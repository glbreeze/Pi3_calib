"""Mapping-side quantitative evaluation (fisheye stage-1, TODO item 1).

Evaluates the GEOMETRY (not just pose) predicted by each method against the
renderer's GT depth:
  - per-view depth: AbsRel / delta<1.25 after global median scale alignment
    (rig: reported overall + center vs ring views)
  - scene-level fused point cloud vs GT cloud: accuracy (pred->GT) and
    completeness (GT->pred) at tau thresholds, after Sim(3) alignment fitted
    on camera trajectories. Rig fusion dedups with the ownership mask
    (spherical Voronoi partition by view axes — each ray direction unprojects
    exactly once).

Methods: pi3x_rig / pi3_rig (full-FOV rig), pi3_undist (center 90 deg only),
pi3_raw (fisheye straight in; geometry expected distorted).

Usage:
  python tools/fisheye_mapping_eval.py --scene_dir data/replica_fisheye/room0_wide200 \
      --exp pi3x_rig pi3_undist pi3_raw --stride 25 --out_dir outputs/fisheye_eval/wide200_s25_mapping
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi3.utils.basic import write_ply  # noqa: E402
from tools.pose_metrics import umeyama  # noqa: E402
from tools.fisheye_pose_experiments import (  # noqa: E402
    load_clip, make_rig_views, rig_ownership_masks, remap_gt_depth, rig_rotations,
    undistort_maps, undistort_images, ds_project, to_tensor, run_model,
    load_pi3, load_pi3x, aggregate_rig_poses)

DEPTH_SCALE = 6553.5
CONF_THRE = 0.1


def load_gt_depths(scene_dir, idxs):
    out = []
    for i in idxs:
        d = np.asarray(Image.open(os.path.join(scene_dir, 'results', f'depth{i:06d}.png')),
                       dtype=np.float32) / DEPTH_SCALE
        out.append(d)  # euclidean ray distance, 0 = invalid
    return np.stack(out)


def depth_metrics(pred_z, gt_z, mask):
    """Global-median scale-aligned AbsRel and delta<1.25. pred_z/gt_z/mask: flat arrays."""
    m = mask & (gt_z > 1e-6) & (pred_z > 1e-6)
    if m.sum() == 0:
        return dict(absrel=float('nan'), delta125=float('nan'), n=0, scale=float('nan'))
    s = float(np.median(gt_z[m] / pred_z[m]))
    p, g = pred_z[m] * s, gt_z[m]
    absrel = float(np.mean(np.abs(p - g) / g))
    delta = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    return dict(absrel=absrel, delta125=delta, n=int(m.sum()), scale=s)


def sim3_from_poses(pred_poses, gt_poses):
    s, R, t = umeyama(pred_poses[:, :3, 3], gt_poses[:, :3, 3])
    return s, R, t


def apply_sim3(pts, s, R, t):
    return (s * (R @ pts.T)).T + t


def cloud_metrics(pred_pts, gt_pts, taus=(0.05, 0.10), max_pts=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    if len(pred_pts) > max_pts:
        pred_pts = pred_pts[rng.choice(len(pred_pts), max_pts, replace=False)]
    if len(gt_pts) > max_pts:
        gt_pts = gt_pts[rng.choice(len(gt_pts), max_pts, replace=False)]
    d_pred = cKDTree(gt_pts).query(pred_pts, workers=-1)[0]   # accuracy: pred -> GT
    d_gt = cKDTree(pred_pts).query(gt_pts, workers=-1)[0]     # completeness: GT -> pred
    out = {'acc_mean_m': float(d_pred.mean()), 'acc_med_m': float(np.median(d_pred)),
           'comp_mean_m': float(d_gt.mean()), 'comp_med_m': float(np.median(d_gt)),
           'n_pred': int(len(pred_pts)), 'n_gt': int(len(gt_pts))}
    for tau in taus:
        out[f'acc<{tau}'] = float((d_pred < tau).mean())
        out[f'comp<{tau}'] = float((d_gt < tau).mean())
    return out


def per_frame_completeness(pred_pts_per_frame, gt_pts, taus=(0.05, 0.10),
                           max_gt=200_000, seed=0):
    """Mean single-frame scene coverage: what fraction of the whole GT scene one
    frame's prediction covers. This is where full-FOV methods should dominate a
    narrow undistorted crop — clip-level completeness washes it out on rotating
    trajectories (many narrow views eventually cover everything)."""
    rng = np.random.default_rng(seed)
    if len(gt_pts) > max_gt:
        gt_pts = gt_pts[rng.choice(len(gt_pts), max_gt, replace=False)]
    fracs = {tau: [] for tau in taus}
    for pts in pred_pts_per_frame:
        if len(pts) == 0:
            for tau in taus:
                fracs[tau].append(0.0)
            continue
        d = cKDTree(pts).query(gt_pts, workers=-1)[0]
        for tau in taus:
            fracs[tau].append(float((d < tau).mean()))
    return {f'frame_comp<{tau}': float(np.mean(fracs[tau])) for tau in taus}


def gt_cloud(scene_dir, idxs, gt_traj, pix_stride=3):
    """GT world point cloud from fisheye ray-distance depth + unit rays + GT poses."""
    rays = np.load(os.path.join(scene_dir, 'rays_cv.npy'))[::pix_stride, ::pix_stride]
    depths = load_gt_depths(scene_dir, idxs)[:, ::pix_stride, ::pix_stride]
    pts = []
    for d, T in zip(depths, gt_traj):
        m = d > 1e-6
        p = rays[m] * d[m][:, None]
        pts.append(p @ T[:3, :3].T + T[:3, 3])
    return np.concatenate(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene_dir', default='data/replica_fisheye/room0_wide200')
    ap.add_argument('--exp', nargs='+', default=['pi3x_rig'],
                    choices=['pi3x_rig', 'pi3_rig', 'pi3_undist', 'pi3_raw'])
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=1000)
    ap.add_argument('--stride', type=int, default=25)
    ap.add_argument('--frames', type=str, default=None)
    ap.add_argument('--crop', type=int, default=504)
    ap.add_argument('--undist_fov', type=float, default=90.0)
    ap.add_argument('--rig_tilt', type=float, default=60.0)
    ap.add_argument('--rig_fov', type=float, default=100.0)
    ap.add_argument('--rig_size', type=int, default=336)
    ap.add_argument('--out_dir', default='outputs/fisheye_eval/wide200_s25_mapping')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--save_ply', action='store_true')
    ap.add_argument('--pi3_ckpt', default=None)
    ap.add_argument('--pi3x_ckpt', default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    frames = [int(x) for x in args.frames.split(',')] if args.frames else None
    idxs, imgs_crop, gt_traj, rays_crop, intr = load_clip(
        args.scene_dir, args.start, args.end, args.stride, args.crop, frames=frames)
    N = len(idxs)
    print(f'clip: {N} frames [{idxs[0]}..{idxs[-1]}]')
    device = args.device

    imgs_full = np.stack([
        np.asarray(Image.open(os.path.join(args.scene_dir, 'results', f'frame{i:06d}.jpg')))
        for i in idxs])
    gt_ray_full = load_gt_depths(args.scene_dir, idxs)  # (N, 512, 512) ray distance

    gt_pts = gt_cloud(args.scene_dir, idxs, gt_traj)
    print(f'GT cloud: {len(gt_pts)} pts')
    if args.save_ply:
        sub = gt_pts[np.random.default_rng(0).choice(len(gt_pts), min(len(gt_pts), 500_000), False)]
        write_ply(sub, path=os.path.join(args.out_dir, 'cloud_gt.ply'))

    all_metrics = {}
    for exp in args.exp:
        print(f'\n=== {exp} ===')
        m = {}

        if exp in ('pi3x_rig', 'pi3_rig'):
            views, E, pin = make_rig_views(imgs_full, intr, args.rig_size, args.rig_fov, args.rig_tilt)
            K = views.shape[1]
            own = rig_ownership_masks(intr, args.rig_size, args.rig_fov, args.rig_tilt)  # (K,s,s)
            print(f'ownership: per-view kept {own.mean(axis=(1, 2)).round(3)}, total {own.mean():.3f}')
            flat = views.reshape(N * K, args.rig_size, args.rig_size, 3)
            model = load_pi3x(device, args.pi3x_ckpt, False) if exp == 'pi3x_rig' else load_pi3(device, args.pi3_ckpt)
            res = run_model(model, to_tensor(flat, device), device, full=True)
            del model; torch.cuda.empty_cache()

            lp = res['local_points'].reshape(N, K, args.rig_size, args.rig_size, 3)
            conf = 1 / (1 + np.exp(-res['conf'].reshape(N, K, args.rig_size, args.rig_size)))
            pred_views = res['camera_poses'].reshape(N, K, 4, 4)

            # GT z-depth per rig view (exact via ray-distance remap, shared optical center)
            gt_z = np.stack([remap_gt_depth(d, intr, args.rig_size, args.rig_fov, args.rig_tilt)
                             for d in gt_ray_full])  # (N,K,s,s)

            valid = (gt_z > 1e-6) & (conf > CONF_THRE)
            m['depth_all'] = depth_metrics(lp[..., 2].ravel(), gt_z.ravel(), valid.ravel())
            m['depth_center'] = depth_metrics(lp[:, 0, ..., 2].ravel(), gt_z[:, 0].ravel(), valid[:, 0].ravel())
            m['depth_ring'] = depth_metrics(lp[:, 1:, ..., 2].ravel(), gt_z[:, 1:].ravel(), valid[:, 1:].ravel())

            # fused cloud: ownership dedup + conf mask; align by pose Sim(3)
            rig_poses = aggregate_rig_poses(pred_views, E)
            s, R, t = sim3_from_poses(rig_poses, gt_traj)
            keep = own[None] & (conf > CONF_THRE)
            world = np.einsum('nkij,nkhwj->nkhwi', pred_views[..., :3, :3], lp) + pred_views[:, :, None, None, :3, 3]
            pred_pts = apply_sim3(world[keep], s, R, t)
            pts_per_frame = [apply_sim3(world[i][keep[i]], s, R, t) for i in range(N)]

        elif exp == 'pi3_undist':
            und, pin = undistort_images(imgs_full, intr, args.crop, args.undist_fov)
            model = load_pi3(device, args.pi3_ckpt)
            res = run_model(model, to_tensor(und, device), device, full=True)
            del model; torch.cuda.empty_cache()
            lp, conf = res['local_points'], 1 / (1 + np.exp(-res['conf'][..., 0]))
            # GT z for the undistort view via the same maps trick (identity rotation)
            gt_z = np.stack([remap_gt_depth(d, intr, args.crop, args.undist_fov, 0.0)[0]
                             for d in gt_ray_full])
            valid = (gt_z > 1e-6) & (conf > CONF_THRE)
            m['depth_all'] = depth_metrics(lp[..., 2].ravel(), gt_z.ravel(), valid.ravel())
            s, R, t = sim3_from_poses(res['camera_poses'], gt_traj)
            world = np.einsum('nij,nhwj->nhwi', res['camera_poses'][:, :3, :3], lp) \
                + res['camera_poses'][:, None, None, :3, 3]
            pred_pts = apply_sim3(world[valid], s, R, t)
            pts_per_frame = [apply_sim3(world[i][valid[i]], s, R, t) for i in range(N)]

        elif exp == 'pi3_raw':
            model = load_pi3(device, args.pi3_ckpt)
            res = run_model(model, to_tensor(imgs_crop, device), device, full=True)
            del model; torch.cuda.empty_cache()
            conf = 1 / (1 + np.exp(-res['conf'][..., 0]))
            s, R, t = sim3_from_poses(res['camera_poses'], gt_traj)
            mask = conf > CONF_THRE
            pred_pts = apply_sim3(res['points'][mask], s, R, t)
            pts_per_frame = [apply_sim3(res['points'][i][mask[i]], s, R, t) for i in range(N)]
            m['depth_all'] = None  # pinhole z-depth undefined for fisheye input

        m['sim3_scale'] = float(s)
        m['cloud'] = cloud_metrics(pred_pts, gt_pts)
        m['cloud'].update(per_frame_completeness(pts_per_frame, gt_pts))
        all_metrics[exp] = m
        print(json.dumps(m, indent=2), flush=True)
        if args.save_ply:
            sub = pred_pts[np.random.default_rng(0).choice(len(pred_pts), min(len(pred_pts), 500_000), False)]
            write_ply(sub, path=os.path.join(args.out_dir, f'cloud_{exp}.ply'))
        # save incrementally so a crash on a later exp doesn't lose finished results
        with open(os.path.join(args.out_dir, 'mapping_metrics.json'), 'w') as fp:
            json.dump(dict(config=vars(args), metrics=all_metrics), fp, indent=2)

    print(f'\nsaved -> {args.out_dir}/mapping_metrics.json')

    keys = ['acc_med_m', 'acc<0.05', 'comp<0.05', 'frame_comp<0.05', 'frame_comp<0.1']
    print(f'\n{"exp":12s} ' + ' '.join(f'{k:>12s}' for k in keys) + f' {"AbsRel":>8s} {"d<1.25":>8s}')
    for exp, m in all_metrics.items():
        row = ' '.join(f'{m["cloud"][k]:12.4f}' for k in keys)
        d = m.get('depth_all')
        row += f' {d["absrel"]:8.4f} {d["delta125"]:8.4f}' if d else f' {"-":>8s} {"-":>8s}'
        print(f'{exp:12s} {row}')


if __name__ == '__main__':
    main()
