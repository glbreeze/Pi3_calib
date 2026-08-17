"""Stage-2 OUTER-annulus calibration on wide200: outward-tilted small-FOV ring.

The safe rig (t30/f55, content <=66 deg) calibrates the inner field to ~0.1 deg
but leaves theta > 64 deg unconstrained (linear extrapolation, ~2 deg error).
Design rule from the bias-vs-extent study says a view's content must stay small
(corner angle ~<=66 deg span) — but nothing forbids POINTING small views outward.

Rig here: the 5 inner views (t30/f55) + 4 outer views tilted 75 deg with 40 deg
FOV (content theta in [48, 102] deg, far from the 128 deg frame corner limit).
Two-stage: inner knots (16/32/48/64) FROZEN at the stage-1 result; only two outer
knots (80/96) are optimized, so outer-field issues cannot contaminate the trusted
inner curve. Loss = intra-rig translation residual (pure trans, as always);
reported both over all 36 pairs and over the 26 outer-involving pairs.

Modes:
  --mode scan   1D sweep: outer segment = s * GT, s in [0.90, 1.10] — is the
                bowl centered at GT? (go/no-go for the outer residual)
  --mode opt    NM over the 2 outer knots from the extrapolated-curve init.

Usage:
  python tools/replica_outer_calib.py --mode scan --out outputs/fisheye_eval/selfcalib_opt/outer_scan.json
  python tools/replica_outer_calib.py --mode opt  --out outputs/fisheye_eval/selfcalib_opt/outer_opt.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_pose_experiments import (  # noqa: E402
    rig_rotations, to_tensor, run_model, load_pi3x)
from tools.pose_metrics import rot_angle_deg  # noqa: E402
from tools.real_selfcalib_curve import RThetaCurveCamera  # noqa: E402
from tools.replica_selfcalib_curve import gt_curve  # noqa: E402


def rot(axis, a_deg):
    a = np.radians(a_deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def make_rig_views_custom(imgs_full, cam, specs):
    """specs: list of (R 3x3, fov_deg, size). Returns views list len K of (N,s,s,3), E (K,4,4)."""
    maps = []
    for R, fov, size in specs:
        f = (size / 2) / np.tan(np.radians(fov) / 2)
        c = (size - 1) / 2
        uu, vv = np.meshgrid(np.arange(size), np.arange(size))
        d = np.stack([(uu - c) / f, (vv - c) / f, np.ones_like(uu, np.float64)], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        u, v, valid = cam.project(d @ R.T)
        u = np.where(valid, u, -1.0)
        maps.append((u.astype(np.float32), v.astype(np.float32)))
    N = len(imgs_full)
    size = specs[0][2]
    views = np.zeros((N, len(specs), size, size, 3), np.uint8)
    for i, im in enumerate(imgs_full):
        for k, (mu, mv) in enumerate(maps):
            views[i, k] = cv2.remap(im, mu, mv, interpolation=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    E = np.tile(np.eye(4), (len(specs), 1, 1))
    E[:, :3, :3] = np.stack([s[0] for s in specs])
    return views, E


def pair_consistency(pred_views, E, pair_mask=None):
    """trans_ratio + rot over selected C(K,2) pairs (mask over the pair list)."""
    N, K = pred_views.shape[:2]
    ii, jj = np.triu_indices(K, k=1)
    if pair_mask is not None:
        ii, jj = ii[pair_mask], jj[pair_mask]
    rel = np.linalg.inv(pred_views[:, ii]) @ pred_views[:, jj]
    E_rel = np.linalg.inv(E[ii]) @ E[jj]
    rot_err = rot_angle_deg(np.transpose(E_rel[None, :, :3, :3], (0, 1, 3, 2)) @ rel[..., :3, :3])
    t_intra = np.linalg.norm(rel[..., :3, 3], axis=-1).mean()
    base = np.linalg.norm(np.diff(pred_views[:, 0, :3, 3], axis=0), axis=-1).mean()
    return float(rot_err.mean()), float(t_intra / max(base, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene_dir', default='data/replica_fisheye/room0_wide200')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=1000)
    ap.add_argument('--stride', type=int, default=100)
    ap.add_argument('--inner_json',
                    default='outputs/fisheye_eval/selfcalib_opt/curve_ss_f085.json',
                    help='stage-1 result whose est curve freezes the inner knots')
    ap.add_argument('--outer_tilt', type=float, default=75.0)
    ap.add_argument('--outer_fov', type=float, default=40.0)
    ap.add_argument('--outer_axes', default='xy', choices=['xy', 'y', 'x'],
                    help='which outer view pairs to include (y = sideways/walls '
                         'only; drop views the scene cannot support, e.g. '
                         'textureless ceiling/floor)')
    ap.add_argument('--size', type=int, default=336)
    ap.add_argument('--outer_knots', type=str, default='80,96')
    ap.add_argument('--mode', choices=['scan', 'opt'], default='scan')
    ap.add_argument('--scan_lo', type=float, default=0.90)
    ap.add_argument('--scan_hi', type=float, default=1.10)
    ap.add_argument('--scan_n', type=int, default=11)
    ap.add_argument('--maxfev', type=int, default=50)
    ap.add_argument('--out', default='outputs/fisheye_eval/selfcalib_opt/outer_scan.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pi3x_ckpt', default=None)
    args = ap.parse_args()

    gt_intr = json.load(open(os.path.join(args.scene_dir, 'intrinsics_ds.json')))
    est = json.load(open(args.inner_json))['est']
    inner_knots, inner_r = list(est['knots_deg']), list(est['r_est'])
    outer_knots = [float(x) for x in args.outer_knots.split(',')]
    knots = inner_knots + outer_knots
    th_out = np.radians(outer_knots)
    r_gt_out = gt_curve(gt_intr, th_out)
    # extrapolated init = what the stage-1 curve implies beyond its last knot
    cam_stage1 = RThetaCurveCamera(inner_knots, inner_r, gt_intr['cx'], gt_intr['cy'],
                                   128.0, None, gt_intr['width'], gt_intr['height'])
    r_extrap = cam_stage1._fwd(th_out)

    idxs = list(range(args.start, args.end, args.stride))
    imgs_full = np.stack([np.asarray(Image.open(
        os.path.join(args.scene_dir, 'results', f'frame{i:06d}.jpg'))) for i in idxs])

    t = args.outer_tilt
    outer_specs = []
    if 'y' in args.outer_axes:
        outer_specs += [(rot('y', t), args.outer_fov, args.size),
                        (rot('y', -t), args.outer_fov, args.size)]
    if 'x' in args.outer_axes:
        outer_specs += [(rot('x', t), args.outer_fov, args.size),
                        (rot('x', -t), args.outer_fov, args.size)]
    specs = [(R, 55.0, args.size) for R in rig_rotations(30.0)] + outer_specs
    K = len(specs)
    ii, jj = np.triu_indices(K, k=1)
    outer_pairs = (ii >= 5) | (jj >= 5)
    print(f'{len(idxs)} frames, rig 5 inner (t30/f55) + 4 outer '
          f'(t{t:.0f}/f{args.outer_fov:.0f}), outer knots {outer_knots}, '
          f'GT r={np.round(r_gt_out, 1)}, extrap init r={np.round(r_extrap, 1)}',
          flush=True)

    model = load_pi3x(args.device, args.pi3x_ckpt, multimodal=False)
    history = []

    def evaluate(r_out, tag):
        cam = RThetaCurveCamera(knots, inner_r + list(r_out), gt_intr['cx'], gt_intr['cy'],
                                128.0, None, gt_intr['width'], gt_intr['height'])
        views, E = make_rig_views_custom(imgs_full, cam, specs)
        N = len(idxs)
        pv = run_model(model, to_tensor(views.reshape(N * K, args.size, args.size, 3),
                                        args.device), args.device).reshape(N, K, 4, 4)
        rot_a, trans_a = pair_consistency(pv, E)
        rot_o, trans_o = pair_consistency(pv, E, outer_pairs)
        rec = dict(tag=tag, r_out=list(map(float, r_out)),
                   err_px=list(map(float, r_out - r_gt_out)),
                   trans_all=trans_a, rot_all=rot_a, trans_outer=trans_o, rot_outer=rot_o)
        history.append(rec)
        print(f'[{len(history):3d}] {tag:14s} r={np.round(r_out, 1)} '
              f'(err {np.round(r_out - r_gt_out, 1)} px)  trans all/outer '
              f'{trans_a:.4f}/{trans_o:.4f}  rot {rot_a:.3f}/{rot_o:.3f}', flush=True)
        return rec

    if args.mode == 'scan':
        for s in np.linspace(args.scan_lo, args.scan_hi, args.scan_n):
            evaluate(s * r_gt_out, f's={s:.3f}')
        evaluate(r_extrap, 'extrap-init')
        for ch in ['trans_all', 'trans_outer', 'rot_all', 'rot_outer']:
            rows = [h for h in history if h['tag'].startswith('s=')]
            best = min(rows, key=lambda h: h[ch])
            print(f'bowl bottom {ch}: {best["tag"]}')
    else:
        x0 = np.log(np.diff(np.concatenate([[inner_r[-1]], r_extrap])))

        def objective(x):
            r_out = inner_r[-1] + np.cumsum(np.exp(x))
            return evaluate(r_out, 'opt')['trans_outer']

        simplex = [x0] + [x0 + np.eye(2)[i] * 0.15 for i in range(2)]
        res = minimize(objective, x0, method='Nelder-Mead',
                       options=dict(initial_simplex=np.array(simplex),
                                    maxfev=args.maxfev, xatol=0.01, fatol=3e-4,
                                    adaptive=True))
        r_fin = inner_r[-1] + np.cumsum(np.exp(res.x))
        evaluate(r_gt_out, 'GT-floor')
        print(f'\nconverged {res.nfev} evals: r={np.round(r_fin, 1)} vs GT '
              f'{np.round(r_gt_out, 1)} (err {np.round(r_fin - r_gt_out, 1)} px; '
              f'init err {np.round(r_extrap - r_gt_out, 1)})')

    json.dump(dict(config=vars(args), inner_r=inner_r, r_gt_out=list(map(float, r_gt_out)),
                   r_extrap=list(map(float, r_extrap)), history=history),
              open(args.out, 'w'), indent=2)
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
