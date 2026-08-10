"""Joint black-box self-calibration of DS fisheye intrinsics via rig self-consistency.

Objective (GT-free): generate rig views with candidate theta=(fx, xi, alpha), run Pi3X,
measure how much predictions violate the known rig structure over ALL C(K,2)=10 view
pairs (not just center-star):
    loss = trans_ratio + lambda * rot_err_deg
Optimized with Nelder-Mead (3 params, ~5 s/eval, derivative-free).

Reporting: converged params vs GT, plus the degeneracy-aware metric — mean angular
difference between the estimated and GT DS projection models over the image grid
(compensating (fx,xi,alpha) triplets give the same rays => same downstream geometry).

Usage:
  python tools/rig_selfcalib_optimize.py --init_fx_rel 1.15 \
      --out outputs/fisheye_eval/selfcalib_opt/run_fx115.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.pose_metrics import evaluate, rot_angle_deg  # noqa: E402
from tools.fisheye_pose_experiments import (  # noqa: E402
    make_rig_views, rig_rotations, aggregate_rig_poses, to_tensor, run_model, load_pi3x)


def allpairs_consistency(pred_views, E):
    """Consistency over all C(K,2) view pairs. Returns (rot_err_deg, trans_ratio)."""
    N, K = pred_views.shape[:2]
    ii, jj = np.triu_indices(K, k=1)
    inv_i = np.linalg.inv(pred_views[:, ii])            # (N, P, 4, 4)
    rel = inv_i @ pred_views[:, jj]
    E_rel = np.linalg.inv(E[ii]) @ E[jj]                # (P, 4, 4), pure rotations
    rot_err = rot_angle_deg(np.transpose(E_rel[None, :, :3, :3], (0, 1, 3, 2)) @ rel[..., :3, :3])
    t_intra = np.linalg.norm(rel[..., :3, 3], axis=-1).mean()
    base = np.linalg.norm(np.diff(pred_views[:, 0, :3, 3], axis=0), axis=-1).mean() if N > 1 else 1.0
    return float(rot_err.mean()), float(t_intra / max(base, 1e-9))


def ds_unproject(intr, size=512, step=8):
    """Unit ray dirs for a pixel grid under DS model (valid mask applied)."""
    u, v = np.meshgrid(np.arange(0, size, step, dtype=np.float64),
                       np.arange(0, size, step, dtype=np.float64))
    fx, fy, cx, cy = intr['fx'], intr['fy'], intr['cx'], intr['cy']
    xi, alpha = intr['xi'], intr['alpha']
    mx, my = (u - cx) / fx, (v - cy) / fy
    r2 = mx * mx + my * my
    valid = np.ones_like(r2, bool) if alpha <= 0.5 else r2 <= 1.0 / (2 * alpha - 1)
    r2c = np.clip(r2, 0, None if alpha <= 0.5 else 1.0 / (2 * alpha - 1))
    mz = (1 - alpha * alpha * r2c) / (alpha * np.sqrt(np.clip(1 - (2 * alpha - 1) * r2c, 0, None)) + 1 - alpha)
    coef = (mz * xi + np.sqrt(np.clip(mz * mz + (1 - xi * xi) * r2c, 0, None))) / (mz * mz + r2c + 1e-12)
    dirs = np.stack([coef * mx, coef * my, coef * mz - xi], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
    return dirs, valid


def model_angular_diff_deg(intr_a, intr_b):
    """Mean angle between ray dirs of two DS models over the shared-valid pixel grid."""
    da, va = ds_unproject(intr_a)
    db, vb = ds_unproject(intr_b)
    m = va & vb
    cos = np.clip((da[m] * db[m]).sum(-1), -1, 1)
    return float(np.degrees(np.arccos(cos)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene_dir', default='data/replica_fisheye/room0_wide200')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=1000)
    ap.add_argument('--stride', type=int, default=100)
    ap.add_argument('--rig_tilt', type=float, default=60.0)
    ap.add_argument('--rig_fov', type=float, default=100.0)
    ap.add_argument('--rig_size', type=int, default=336)
    ap.add_argument('--lam', type=float, default=0.05, help='weight of rot_err_deg in loss')
    ap.add_argument('--init_fx_rel', type=float, default=1.15, help='init fx = GT fx * this')
    ap.add_argument('--init_dxi', type=float, default=0.0)
    ap.add_argument('--init_dalpha', type=float, default=0.0)
    ap.add_argument('--maxfev', type=int, default=120)
    ap.add_argument('--out', default='outputs/fisheye_eval/selfcalib_opt/run.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pi3x_ckpt', default=None)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    idxs = list(range(args.start, args.end, args.stride))
    imgs_full = np.stack([
        np.asarray(Image.open(os.path.join(args.scene_dir, 'results', f'frame{i:06d}.jpg')))
        for i in idxs])
    gt_traj = np.loadtxt(os.path.join(args.scene_dir, 'traj.txt')).reshape(-1, 4, 4)[idxs]
    gt_intr = json.load(open(os.path.join(args.scene_dir, 'intrinsics_ds.json')))

    model = load_pi3x(args.device, args.pi3x_ckpt, multimodal=False)
    history = []

    def forward(intr):
        views, E, _ = make_rig_views(imgs_full, intr, args.rig_size, args.rig_fov, args.rig_tilt)
        N, K = views.shape[:2]
        pv = run_model(model, to_tensor(views.reshape(N * K, args.rig_size, args.rig_size, 3),
                                        args.device), args.device)
        return pv.reshape(N, K, 4, 4), E

    def objective(x):
        fx, xi, alpha = float(x[0]), float(x[1]), float(x[2])
        # keep DS parameters in a sane domain (NM is unconstrained)
        if not (50 < fx < 400 and -0.9 < xi < 0.9 and 0.05 < alpha < 0.95):
            return 10.0
        intr = dict(gt_intr, fx=fx, fy=fx, xi=xi, alpha=alpha)
        pred_views, E = forward(intr)
        rot, trans = allpairs_consistency(pred_views, E)
        loss = trans + args.lam * rot
        history.append(dict(fx=fx, xi=xi, alpha=alpha, rot=rot, trans=trans, loss=loss))
        print(f'[{len(history):3d}] fx={fx:7.2f} xi={xi:+.4f} a={alpha:.4f}  '
              f'trans={trans:.4f} rot={rot:.3f}  loss={loss:.5f}', flush=True)
        return loss

    x0 = np.array([gt_intr['fx'] * args.init_fx_rel,
                   gt_intr['xi'] + args.init_dxi,
                   gt_intr['alpha'] + args.init_dalpha])
    simplex = np.array([x0, x0 + [10, 0, 0], x0 + [0, 0.05, 0], x0 + [0, 0, 0.03]])
    print(f'GT: fx={gt_intr["fx"]} xi={gt_intr["xi"]} alpha={gt_intr["alpha"]} | init: {x0}')

    res = minimize(objective, x0, method='Nelder-Mead',
                   options=dict(initial_simplex=simplex, maxfev=args.maxfev,
                                xatol=0.3, fatol=3e-4, adaptive=True))
    xf = res.x
    est = dict(gt_intr, fx=float(xf[0]), fy=float(xf[0]), xi=float(xf[1]), alpha=float(xf[2]))

    # ---- report: params, projection-model angular diff, oracle pose quality ----
    ang_est = model_angular_diff_deg(est, gt_intr)
    init_intr = dict(gt_intr, fx=float(x0[0]), fy=float(x0[0]), xi=float(x0[1]), alpha=float(x0[2]))
    ang_init = model_angular_diff_deg(init_intr, gt_intr)

    def oracle(intr):
        pred_views, E = forward(intr)
        return evaluate(aggregate_rig_poses(pred_views, E), gt_traj)['ATE_RMSE_m']

    ate = {k: oracle(v) for k, v in [('gt', gt_intr), ('init', init_intr), ('est', est)]}
    summary = dict(config=vars(args), gt_intr=gt_intr, init=list(map(float, x0)),
                   est=dict(fx=est['fx'], xi=est['xi'], alpha=est['alpha']),
                   nfev=int(res.nfev), final_loss=float(res.fun),
                   model_angular_diff_deg=dict(init=ang_init, est=ang_est),
                   oracle_ate=ate, history=history)
    with open(args.out, 'w') as fp:
        json.dump(summary, fp, indent=2)

    print(f'\nconverged in {res.nfev} evals: fx={est["fx"]:.2f} (GT {gt_intr["fx"]}), '
          f'xi={est["xi"]:+.4f} (GT {gt_intr["xi"]}), alpha={est["alpha"]:.4f} (GT {gt_intr["alpha"]})')
    print(f'projection-model angular diff vs GT: init {ang_init:.3f} deg -> est {ang_est:.3f} deg')
    print(f'oracle ATE: gt-intr {ate["gt"]:.4f}  init {ate["init"]:.4f}  est {ate["est"]:.4f}')
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
