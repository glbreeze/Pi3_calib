"""r(theta)-curve self-calibration (scale+shape) on the Replica wide200 sim clip.

Port of tools/real_selfcalib_curve.py's winning recipe (border-free rig, pure
trans loss, log-scale + Gram-Schmidt-orthogonalized shape modes) to the DS
simulated lens. Unlike the real Insta360 data (exact equidistant GT), the DS
ground-truth curve carries NONTRIVIAL curvature, so starting from an equidistant
init this run also closes the stage-2 open item "can the recipe recover a truly
bent GT curve".

Usage:
  python tools/replica_selfcalib_curve.py --init_f_rel 1.15 \
      --out outputs/fisheye_eval/selfcalib_opt/curve_f115.json
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import make_camera  # noqa: E402
from tools.fisheye_pose_experiments import (  # noqa: E402
    make_rig_views, to_tensor, run_model, load_pi3x)
from tools.real_selfcalib_curve import RThetaCurveCamera  # noqa: E402
from tools.rig_selfcalib_optimize import allpairs_consistency  # noqa: E402


def gt_curve(gt_intr, th):
    cam = make_camera(gt_intr)
    dirs = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], -1)
    u, _, _ = cam.project(dirs)
    return np.abs(u - gt_intr['cx'])


def curve_report(cam, gt_intr, knots_deg):
    th = np.radians(np.asarray(knots_deg))
    r_est = cam._fwd(th)
    r_gt = gt_curve(gt_intr, th)
    td = np.linspace(1e-3, th[-1], 400)
    rd_gt = gt_curve(gt_intr, td)
    t_est = np.interp(rd_gt, cam._inv_r, cam._inv_t)
    ang = np.degrees(np.abs(t_est - td))
    return dict(knots_deg=list(map(float, np.degrees(th))),
                r_est=list(map(float, r_est)), r_gt=list(map(float, r_gt)),
                r_err_px=list(map(float, r_est - r_gt)),
                r_rmse_px=float(np.sqrt(((r_est - r_gt) ** 2).mean())),
                ang_mean_deg=float(ang.mean()), ang_max_deg=float(ang.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene_dir', default='data/replica_fisheye/room0_wide200')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=1000)
    ap.add_argument('--stride', type=int, default=100)
    ap.add_argument('--rig_tilt', type=float, default=30.0)
    ap.add_argument('--rig_fov', type=float, default=55.0)
    ap.add_argument('--rig_size', type=int, default=336)
    ap.add_argument('--knots_deg', type=str, default='16,32,48,64')
    ap.add_argument('--init_f_rel', type=float, default=1.15,
                    help='init curve = equidistant, f = small-angle GT focal * this')
    ap.add_argument('--init_k1', type=float, default=0.0)
    ap.add_argument('--loss', choices=['trans', 'rot'], default='trans',
                    help='trans: intra-rig translation residual (default recipe); rot: '
                         'intra-rig rotation residual in deg (the only live channel at '
                         'N=1, cf. real-data fewframe experiments 3)')
    ap.add_argument('--maxfev', type=int, default=80)
    ap.add_argument('--out', default='outputs/fisheye_eval/selfcalib_opt/curve_run.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pi3x_ckpt', default=None)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    gt_intr = json.load(open(os.path.join(args.scene_dir, 'intrinsics_ds.json')))
    knots_deg = [float(x) for x in args.knots_deg.split(',')]
    idxs = list(range(args.start, args.end, args.stride))
    imgs_full = np.stack([np.asarray(Image.open(
        os.path.join(args.scene_dir, 'results', f'frame{i:06d}.jpg'))) for i in idxs])
    f0 = gt_intr['fx'] / (1 + gt_intr['xi'])  # small-angle focal of the DS model
    print(f'{len(idxs)} frames, rig t{args.rig_tilt:.0f}/f{args.rig_fov:.0f}, '
          f'knots {knots_deg}, small-angle GT focal {f0:.1f}', flush=True)

    model = load_pi3x(args.device, args.pi3x_ckpt, multimodal=False)
    history = []

    th0 = np.radians(knots_deg)
    r_init = f0 * args.init_f_rel * th0 * (1 + args.init_k1 * th0 ** 2)

    t = th0 / th0[-1]
    basis = [np.ones_like(t)]
    for raw in (t, t ** 2):
        v = raw.copy()
        for b in basis:
            v -= (v @ b) / (b @ b) * b
        basis.append(v / np.linalg.norm(v))
    g0, g1, g2 = basis

    def cam_from_x(x):
        r_knots = r_init * np.exp(x[0] * g0 + x[1] * g1 + x[2] * g2)
        return RThetaCurveCamera(knots_deg, r_knots, gt_intr['cx'], gt_intr['cy'],
                                 128.0, None, gt_intr['width'], gt_intr['height'])

    guard = 90.0 if args.loss == 'rot' else 10.0

    def objective(x):
        cam = cam_from_x(x)
        if cam.r_knots[-1] > 400:
            return guard
        views, E, _ = make_rig_views(imgs_full, cam, args.rig_size, args.rig_fov,
                                     args.rig_tilt)
        N, K = views.shape[:2]
        pv = run_model(model, to_tensor(views.reshape(N * K, args.rig_size, args.rig_size, 3),
                                        args.device), args.device).reshape(N, K, 4, 4)
        rot, trans = allpairs_consistency(pv, E)
        history.append(dict(r_knots=list(map(float, cam.r_knots)), rot=rot, trans=trans))
        print(f'[{len(history):3d}] r={np.round(cam.r_knots, 1)}  '
              f'trans={trans:.4f} rot={rot:.3f}', flush=True)
        return rot if args.loss == 'rot' else trans

    x0 = np.zeros(3)
    rep0 = curve_report(cam_from_x(x0), gt_intr, knots_deg)
    print(f'init r={np.round(r_init, 1)} (GT {np.round(rep0["r_gt"], 1)}), '
          f'rmse {rep0["r_rmse_px"]:.1f} px, ang {rep0["ang_mean_deg"]:.2f} deg')

    simplex = [x0] + [x0 + np.eye(3)[i] * 0.08 for i in range(3)]
    fatol = 0.01 if args.loss == 'rot' else 3e-4
    res = minimize(objective, x0, method='Nelder-Mead',
                   options=dict(initial_simplex=np.array(simplex), maxfev=args.maxfev,
                                xatol=0.01, fatol=fatol, adaptive=True))
    cam_est = cam_from_x(res.x)
    rep = curve_report(cam_est, gt_intr, knots_deg)

    views, E, _ = make_rig_views(imgs_full, gt_intr, args.rig_size, args.rig_fov,
                                 args.rig_tilt)
    N, K = views.shape[:2]
    pv = run_model(model, to_tensor(views.reshape(N * K, args.rig_size, args.rig_size, 3),
                                    args.device), args.device).reshape(N, K, 4, 4)
    rot_gt, trans_gt = allpairs_consistency(pv, E)

    json.dump(dict(config=vars(args), init=rep0, est=rep, nfev=int(res.nfev),
                   final_trans=float(res.fun),
                   floor_at_gt=dict(rot=rot_gt, trans=trans_gt), history=history),
              open(args.out, 'w'), indent=2)
    print(f'\nconverged in {res.nfev} evals')
    print(f'r at {knots_deg}: est {np.round(rep["r_est"], 1)} vs GT {np.round(rep["r_gt"], 1)} '
          f'(err {np.round(rep["r_err_px"], 1)} px)')
    print(f'rmse {rep0["r_rmse_px"]:.1f} -> {rep["r_rmse_px"]:.1f} px; '
          f'ang {rep0["ang_mean_deg"]:.2f} -> {rep["ang_mean_deg"]:.2f} deg '
          f'(max {rep["ang_max_deg"]:.2f})')
    print(f'trans: converged {res.fun:.4f} vs GT floor {trans_gt:.4f}')
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
