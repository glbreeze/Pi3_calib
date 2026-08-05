"""Fisheye pose-estimation experiments on Replica fisheye renders.

Three experiments, all evaluated against GT traj with Sim(3)-aligned ATE/RPE + RRA/RTA:
  pi3_raw    — raw fisheye frames -> Pi3 (original)
  pi3_undist — undistort DS fisheye -> pinhole -> Pi3 (original)
  pi3x_rays  — raw fisheye frames + per-pixel DS ray directions -> Pi3X (rays condition)

Frames are sampled [start:end:stride] and center-cropped 512->crop (default 504,
multiple of 14) with zero rescaling so rays_cv.npy stays pixel-aligned.

Usage:
  python tools/fisheye_pose_experiments.py --exp pi3_raw pi3_undist pi3x_rays \
      --scene_dir data/replica_fisheye/room0 --out_dir outputs/fisheye_eval/room0
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi3.utils.geometry import se3_inverse  # noqa: E402
from tools.pose_metrics import evaluate  # noqa: E402


# ---------------------------------------------------------------- data loading

def load_clip(scene_dir, start, end, stride, crop, frames=None):
    idxs = frames if frames else list(range(start, end, stride))
    imgs = []
    for i in idxs:
        im = np.asarray(Image.open(os.path.join(scene_dir, 'results', f'frame{i:06d}.jpg')))
        imgs.append(im)
    imgs = np.stack(imgs)  # (N, H, W, 3) uint8

    traj = np.loadtxt(os.path.join(scene_dir, 'traj.txt')).reshape(-1, 4, 4)
    gt = traj[idxs]

    rays = np.load(os.path.join(scene_dir, 'rays_cv.npy'))  # (H, W, 3) unit dirs, OpenCV cam frame
    intr = json.load(open(os.path.join(scene_dir, 'intrinsics_ds.json')))

    H = imgs.shape[1]
    off = (H - crop) // 2
    sl = slice(off, off + crop)
    imgs = imgs[:, sl, sl]
    rays = rays[sl, sl]
    return idxs, imgs, gt, rays, intr


# ---------------------------------------------------------- DS camera undistort

def ds_project(dirs, intr):
    """Double-Sphere projection of unit dirs (...,3) -> pixel (u,v) + validity."""
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    xi, alpha = intr['xi'], intr['alpha']
    d1 = np.sqrt(x * x + y * y + z * z)
    zz = xi * d1 + z
    d2 = np.sqrt(x * x + y * y + zz * zz)
    denom = alpha * d2 + (1 - alpha) * zz
    valid = denom > 1e-6
    denom = np.where(valid, denom, 1.0)
    u = intr['fx'] * x / denom + intr['cx']
    v = intr['fy'] * y / denom + intr['cy']
    return u, v, valid


def undistort_maps(intr, out_size, out_fov_deg):
    """Remap tables: target pinhole (out_size², horizontal FOV out_fov_deg) <- DS fisheye."""
    f = (out_size / 2) / np.tan(np.radians(out_fov_deg) / 2)
    c = (out_size - 1) / 2
    uu, vv = np.meshgrid(np.arange(out_size), np.arange(out_size))
    dirs = np.stack([(uu - c) / f, (vv - c) / f, np.ones_like(uu, dtype=np.float64)], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    u, v, valid = ds_project(dirs, intr)
    u = np.where(valid, u, -1.0)
    return u.astype(np.float32), v.astype(np.float32), f, c


def rig_rotations(tilt_deg):
    """Multi-pinhole rig sharing the fisheye optical center: center + 4 tilted views.
    Returns list of 3x3 R_v (view dirs -> camera dirs), OpenCV frame (x right, y down, z fwd)."""
    t = np.radians(tilt_deg)

    def rot(axis, a):
        c, s = np.cos(a), np.sin(a)
        if axis == 'y':
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    return [np.eye(3), rot('y', t), rot('y', -t), rot('x', t), rot('x', -t)]


def make_rig_views(imgs_full, intr, view_size, view_fov_deg, tilt_deg):
    """Split fisheye frames into K virtual pinhole views (pure rotations, known extrinsics).
    Returns views (N, K, s, s, 3) uint8, E (K, 4, 4) view->cam, pinhole intrinsics dict."""
    f = (view_size / 2) / np.tan(np.radians(view_fov_deg) / 2)
    c = (view_size - 1) / 2
    uu, vv = np.meshgrid(np.arange(view_size), np.arange(view_size))
    d_view = np.stack([(uu - c) / f, (vv - c) / f, np.ones_like(uu, dtype=np.float64)], axis=-1)
    d_view /= np.linalg.norm(d_view, axis=-1, keepdims=True)

    Rs = rig_rotations(tilt_deg)
    maps = []
    for R in Rs:
        d_cam = d_view @ R.T
        u, v, valid = ds_project(d_cam, intr)
        u = np.where(valid, u, -1.0)
        maps.append((u.astype(np.float32), v.astype(np.float32)))

    N, K = len(imgs_full), len(Rs)
    views = np.zeros((N, K, view_size, view_size, 3), dtype=np.uint8)
    for i, im in enumerate(imgs_full):
        for k, (mu, mv) in enumerate(maps):
            views[i, k] = cv2.remap(im, mu, mv, interpolation=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    E = np.tile(np.eye(4), (K, 1, 1))
    E[:, :3, :3] = np.stack(Rs)
    return views, E, dict(fx=f, fy=f, cx=c, cy=c)


def rig_ownership_masks(intr, view_size, view_fov_deg, tilt_deg, fisheye_size=512):
    """Per-view boolean masks assigning each ray direction to exactly one rig view
    (spherical Voronoi by view optical axes), intersected with fisheye-FOV validity.
    Frame-independent: compute once, reuse for the whole sequence. Returns (K, s, s) bool."""
    f = (view_size / 2) / np.tan(np.radians(view_fov_deg) / 2)
    c = (view_size - 1) / 2
    uu, vv = np.meshgrid(np.arange(view_size), np.arange(view_size))
    d_view = np.stack([(uu - c) / f, (vv - c) / f, np.ones_like(uu, dtype=np.float64)], axis=-1)
    d_view /= np.linalg.norm(d_view, axis=-1, keepdims=True)

    Rs = rig_rotations(tilt_deg)
    axes = np.stack([R[:, 2] for R in Rs])  # (K, 3) optical axes in cam frame
    masks = []
    for k, R in enumerate(Rs):
        d_cam = d_view @ R.T
        owner = (d_cam @ axes.T).argmax(-1)  # closest optical axis wins
        u, v, valid = ds_project(d_cam, intr)
        inb = valid & (u >= 0) & (u <= fisheye_size - 1) & (v >= 0) & (v <= fisheye_size - 1)
        masks.append((owner == k) & inb)
    return np.stack(masks)


def remap_gt_depth(depth_ray, intr, view_size, view_fov_deg, tilt_deg):
    """GT z-depth for each rig view, resampled from the fisheye ray-distance map.
    Ray distance is rotation-invariant and the rig shares the fisheye optical center,
    so a nearest-neighbor remap of ray distance is exact GT; z = ray_dist * dir_z.
    depth_ray: (H, W) float, 0 = invalid. Returns (K, s, s) z-depth, 0 = invalid."""
    f = (view_size / 2) / np.tan(np.radians(view_fov_deg) / 2)
    c = (view_size - 1) / 2
    uu, vv = np.meshgrid(np.arange(view_size), np.arange(view_size))
    d_view = np.stack([(uu - c) / f, (vv - c) / f, np.ones_like(uu, dtype=np.float64)], axis=-1)
    d_view /= np.linalg.norm(d_view, axis=-1, keepdims=True)
    out = []
    for R in rig_rotations(tilt_deg):
        d_cam = d_view @ R.T
        u, v, valid = ds_project(d_cam, intr)
        u = np.where(valid, u, -1.0)
        ray = cv2.remap(depth_ray.astype(np.float32), u.astype(np.float32), v.astype(np.float32),
                        interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out.append(ray * d_view[..., 2])
    return np.stack(out)


def avg_rotation(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return R


def aggregate_rig_poses(pred_views, E):
    """pred_views: (N, K, 4, 4) view poses in pred gauge -> (N, 4, 4) rig (camera) poses.
    T_cam(i) estimate from view v: T_pred(i,v) @ inv(E_v). Average over v."""
    N, K = pred_views.shape[:2]
    Einv = np.linalg.inv(E)
    cams = np.einsum('nkij,kjl->nkil', pred_views, Einv)
    out = np.tile(np.eye(4), (N, 1, 1))
    for i in range(N):
        out[i, :3, :3] = avg_rotation(cams[i, :, :3, :3])
        out[i, :3, 3] = cams[i, :, :3, 3].mean(axis=0)
    return out


def rig_consistency(pred_views, E):
    """How well predictions respect the known intra-rig extrinsics (GT-free diagnostic).
    Returns (mean rot err deg vs E_v, mean intra-rig translation norm / mean inter-frame baseline)."""
    from tools.pose_metrics import rot_angle_deg
    N, K = pred_views.shape[:2]
    inv0 = np.linalg.inv(pred_views[:, 0])
    rel = np.einsum('nij,nkjl->nkil', inv0, pred_views)  # view0 -> view v, per frame
    rot_err = rot_angle_deg(np.transpose(E[None, 1:, :3, :3], (0, 1, 3, 2)) @ rel[:, 1:, :3, :3])
    t_intra = np.linalg.norm(rel[:, 1:, :3, 3], axis=-1).mean()
    base = np.linalg.norm(np.diff(pred_views[:, 0, :3, 3], axis=0), axis=-1).mean() if N > 1 else 1.0
    return float(rot_err.mean()), float(t_intra / max(base, 1e-9))


def undistort_images(imgs_full, intr, out_size, out_fov_deg):
    map_u, map_v, f, c = undistort_maps(intr, out_size, out_fov_deg)
    out = np.stack([
        cv2.remap(im, map_u, map_v, interpolation=cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        for im in imgs_full
    ])
    return out, dict(fx=f, fy=f, cx=c, cy=c)


# -------------------------------------------------------------------- model IO

def to_tensor(imgs_uint8, device):
    t = torch.from_numpy(imgs_uint8).float().permute(0, 3, 1, 2) / 255.0
    return t[None].to(device)  # (1, N, 3, H, W)


def run_model(model, imgs, device, rays=None, intrinsics=None, full=False):
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    kwargs = {}
    if rays is not None:
        kwargs = dict(rays=rays, with_prior=True)
    elif intrinsics is not None:
        kwargs = dict(intrinsics=intrinsics, with_prior=True)
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=dtype):
            res = model(imgs, **kwargs)
    if full:
        return {k: res[k][0].float().cpu().numpy()
                for k in ('camera_poses', 'local_points', 'points', 'conf') if k in res}
    poses = res['camera_poses'][0].float().cpu().numpy()  # (N, 4, 4) cam->world
    return poses


def load_pi3(device, ckpt=None):
    from pi3.models.pi3 import Pi3
    if ckpt:
        from safetensors.torch import load_file
        model = Pi3()
        model.load_state_dict(load_file(ckpt))
    else:
        model = Pi3.from_pretrained('yyfz233/Pi3')
    return model.to(device).eval()


def load_pi3x(device, ckpt=None, multimodal=True):
    from pi3.models.pi3x import Pi3X
    if ckpt:
        from safetensors.torch import load_file
        model = Pi3X()
        model.load_state_dict(load_file(ckpt), strict=False)
    else:
        model = Pi3X.from_pretrained('yyfz233/Pi3X')
    if not multimodal:
        model.disable_multimodal()
    return model.to(device).eval()


# ------------------------------------------------------------------ experiments

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene_dir', default='data/replica_fisheye/room0')
    ap.add_argument('--exp', nargs='+', default=['pi3_raw'],
                    choices=['pi3_raw', 'pi3_undist', 'pi3x_rays', 'pi3x_norays', 'pi3x_rays_clamp',
                             'pi3x_undist', 'pi3x_undist_rays', 'pi3_rig', 'pi3x_rig', 'pi3x_rig_intr'])
    ap.add_argument('--rig_tilt', type=float, default=60.0, help='ring view tilt from optical axis (deg)')
    ap.add_argument('--rig_fov', type=float, default=100.0, help='per-view horizontal FOV (deg)')
    ap.add_argument('--rig_size', type=int, default=336, help='per-view resolution (multiple of 14)')
    ap.add_argument('--ray_clamp_deg', type=float, default=75.0,
                    help='pi3x_rays_clamp: clamp per-pixel ray angle to this max (deg)')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=1000)
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--crop', type=int, default=504, help='center crop (multiple of 14)')
    ap.add_argument('--frames', type=str, default=None,
                    help='comma-separated explicit frame indices (overrides start/end/stride)')
    ap.add_argument('--undist_fov', type=float, default=90.0,
                    help='horizontal FOV (deg) of the undistorted pinhole view')
    ap.add_argument('--out_dir', default='outputs/fisheye_eval/room0')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pi3_ckpt', default=None)
    ap.add_argument('--pi3x_ckpt', default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    frames = [int(x) for x in args.frames.split(',')] if args.frames else None
    idxs, imgs_crop, gt, rays_crop, intr = load_clip(
        args.scene_dir, args.start, args.end, args.stride, args.crop, frames=frames)
    print(f'clip: {len(idxs)} frames [{idxs[0]}..{idxs[-1]}] stride {args.stride}, '
          f'crop {imgs_crop.shape[1]}x{imgs_crop.shape[2]}')
    zmin = rays_crop[..., 2].min()
    print(f'ray z-range in crop: [{zmin:.4f}, {rays_crop[..., 2].max():.4f}] '
          f'(max angle {np.degrees(np.arccos(np.clip(zmin, -1, 1))):.1f} deg, '
          f'max |xy| {np.abs(rays_crop[..., :2] / np.maximum(rays_crop[..., 2:3], 1e-6)).max():.1f})')

    device = args.device
    all_metrics = {}

    for exp in args.exp:
        print(f'\n=== {exp} ===')
        if exp == 'pi3_raw':
            model = load_pi3(device, args.pi3_ckpt)
            pred = run_model(model, to_tensor(imgs_crop, device), device)
        elif exp == 'pi3_undist':
            # undistort from the FULL 512 source (reload without crop), output crop-sized pinhole
            imgs_full = np.stack([
                np.asarray(Image.open(os.path.join(args.scene_dir, 'results', f'frame{i:06d}.jpg')))
                for i in idxs])
            und, pin = undistort_images(imgs_full, intr, args.crop, args.undist_fov)
            Image.fromarray(und[0]).save(os.path.join(args.out_dir, 'undist_sample0.jpg'))
            print(f'undistorted to pinhole {args.crop}x{args.crop}, '
                  f'hfov {args.undist_fov} deg (f={pin["fx"]:.1f})')
            model = load_pi3(device, args.pi3_ckpt)
            pred = run_model(model, to_tensor(und, device), device)
        elif exp in ('pi3x_rays', 'pi3x_rays_clamp'):
            rays_in = rays_crop
            if exp == 'pi3x_rays_clamp':
                # clamp per-pixel ray angle: xy = r_xy/z blows up near 90 deg; cap |xy| at tan(max)
                xy = rays_in[..., :2] / np.maximum(rays_in[..., 2:3], 1e-6)
                max_norm = np.tan(np.radians(args.ray_clamp_deg))
                norm = np.linalg.norm(xy, axis=-1, keepdims=True)
                xy = xy * np.minimum(1.0, max_norm / np.maximum(norm, 1e-12))
                rays_in = np.concatenate([xy, np.ones_like(xy[..., :1])], axis=-1)
                rays_in /= np.linalg.norm(rays_in, axis=-1, keepdims=True)
                print(f'clamped ray angles to <= {args.ray_clamp_deg} deg '
                      f'({(norm[..., 0] > max_norm).mean() * 100:.1f}% of pixels affected)')
            model = load_pi3x(device, args.pi3x_ckpt, multimodal=True)
            N = len(idxs)
            rays_t = torch.from_numpy(rays_in).float()[None, None].repeat(1, N, 1, 1, 1).to(device)
            pred = run_model(model, to_tensor(imgs_crop, device), device, rays=rays_t)
        elif exp == 'pi3x_norays':
            model = load_pi3x(device, args.pi3x_ckpt, multimodal=False)
            pred = run_model(model, to_tensor(imgs_crop, device), device)
        elif exp in ('pi3_rig', 'pi3x_rig', 'pi3x_rig_intr'):
            imgs_full = np.stack([
                np.asarray(Image.open(os.path.join(args.scene_dir, 'results', f'frame{i:06d}.jpg')))
                for i in idxs])
            views, E, pin = make_rig_views(imgs_full, intr, args.rig_size, args.rig_fov, args.rig_tilt)
            N, K = views.shape[:2]
            print(f'rig: {N} frames x {K} views, {args.rig_size}px, per-view hfov {args.rig_fov} deg '
                  f'(f={pin["fx"]:.1f}), tilt {args.rig_tilt} deg')
            for k in range(K):
                Image.fromarray(views[0, k]).save(os.path.join(args.out_dir, f'rig_sample0_v{k}.jpg'))
            flat = views.reshape(N * K, args.rig_size, args.rig_size, 3)
            if exp == 'pi3_rig':
                model = load_pi3(device, args.pi3_ckpt)
                pv = run_model(model, to_tensor(flat, device), device)
            else:
                with_intr = exp == 'pi3x_rig_intr'
                model = load_pi3x(device, args.pi3x_ckpt, multimodal=with_intr)
                Kt = None
                if with_intr:
                    Kt = torch.tensor([[pin['fx'], 0, pin['cx']],
                                       [0, pin['fy'], pin['cy']],
                                       [0, 0, 1.0]]).float()[None, None].repeat(1, N * K, 1, 1).to(device)
                pv = run_model(model, to_tensor(flat, device), device, intrinsics=Kt)
            pred_views = pv.reshape(N, K, 4, 4)
            rc_rot, rc_trans = rig_consistency(pred_views, E)
            print(f'rig consistency: rot err vs known extrinsics {rc_rot:.2f} deg, '
                  f'intra-rig |t| / inter-frame baseline {rc_trans:.3f}')
            pred = aggregate_rig_poses(pred_views, E)
            np.savez(os.path.join(args.out_dir, f'poses_views_{exp}.npz'),
                     pred_views=pred_views, E=E, idxs=np.array(idxs))
        elif exp in ('pi3x_undist', 'pi3x_undist_rays'):
            imgs_full = np.stack([
                np.asarray(Image.open(os.path.join(args.scene_dir, 'results', f'frame{i:06d}.jpg')))
                for i in idxs])
            und, pin = undistort_images(imgs_full, intr, args.crop, args.undist_fov)
            with_rays = exp == 'pi3x_undist_rays'
            model = load_pi3x(device, args.pi3x_ckpt, multimodal=with_rays)
            K = None
            if with_rays:
                N = len(idxs)
                K = torch.tensor([[pin['fx'], 0, pin['cx']],
                                  [0, pin['fy'], pin['cy']],
                                  [0, 0, 1.0]]).float()[None, None].repeat(1, N, 1, 1).to(device)
                print(f'pinhole intrinsics condition: f={pin["fx"]:.1f}, c={pin["cx"]:.1f}')
            pred = run_model(model, to_tensor(und, device), device, intrinsics=K)
        del model
        torch.cuda.empty_cache()

        m = evaluate(pred, gt)
        all_metrics[exp] = m
        np.savez(os.path.join(args.out_dir, f'poses_{exp}.npz'),
                 pred=pred, gt=gt, idxs=np.array(idxs))
        print(json.dumps(m, indent=2))

    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as fp:
        json.dump(dict(config=vars(args), metrics=all_metrics), fp, indent=2)
    print(f'\nsaved -> {args.out_dir}/metrics.json')

    # summary table
    if len(all_metrics) > 1:
        keys = ['ATE_RMSE_m', 'RPE_trans_RMSE_m', 'RPE_rot_mean_deg', 'RRA@5', 'RTA@5', 'RRA@15', 'RTA@15']
        print(f'\n{"exp":12s} ' + ' '.join(f'{k:>16s}' for k in keys))
        for exp, m in all_metrics.items():
            print(f'{exp:12s} ' + ' '.join(f'{m[k]:16.4f}' for k in keys))


if __name__ == '__main__':
    main()
