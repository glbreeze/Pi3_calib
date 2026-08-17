"""Self-calibration on REAL fisheye data (Insta360 X5 bundle) via rig self-consistency.

The bundle's images are inverse-mapped to an exact equidistant camera
(r = f*theta, f = 514.3744, k = 0), so ground-truth intrinsics are known by
construction even though GT poses are not. We start from perturbed intrinsics,
optimize the GT-free rig-consistency loss (Nelder-Mead, same recipe as
tools/rig_selfcalib_optimize.py), and report the projection-model angular
difference vs the factory model — a true accuracy number on real data.

Parametrization: theta = (f, k1, k2) of the OpenCV fisheye model
(theta_d = theta (1 + k1 th^2 + k2 th^4)), cx/cy fixed at the disk center.

Usage:
  python tools/real_selfcalib.py --init_f_rel 1.15 --init_k1 0.05 \
      --out outputs/real_fisheye/selfcalib/run_f115.json
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import OpenCVFisheyeCamera, load_insta360_camera  # noqa: E402
from tools.fisheye_pose_experiments import (  # noqa: E402
    make_rig_views, to_tensor, run_model, load_pi3x)
from tools.real_fisheye_run import list_frames, load_images  # noqa: E402
from tools.rig_selfcalib_optimize import allpairs_consistency  # noqa: E402


def make_cam(f, k1, k2, ref):
    return OpenCVFisheyeCamera(fx=f, fy=f, cx=ref.cx, cy=ref.cy, k=(k1, k2, 0, 0),
                               theta_max_deg=np.degrees(ref.theta_max),
                               valid_radius=ref.valid_radius,
                               width=ref.width, height=ref.height)


def model_angular_diff_deg(cam_a, cam_b, step=16):
    """Mean/max angle between the two models' rays over the shared valid disk."""
    u, v = np.meshgrid(np.arange(0, cam_b.width, step, dtype=np.float64),
                       np.arange(0, cam_b.height, step, dtype=np.float64))
    rr = np.hypot(u - cam_b.cx, v - cam_b.cy)
    m = rr <= min(cam_a.valid_radius or 1e9, cam_b.valid_radius or 1e9)
    da, db = cam_a.unproject(u[m], v[m]), cam_b.unproject(u[m], v[m])
    ang = np.degrees(np.arccos(np.clip((da * db).sum(-1), -1, 1)))
    return float(ang.mean()), float(ang.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='/home/asus/datasets/'
                    'insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num', type=int, default=10)
    ap.add_argument('--stride', type=int, default=60)
    ap.add_argument('--rig_tilt', type=float, default=55.0)
    ap.add_argument('--rig_fov', type=float, default=100.0)
    ap.add_argument('--rig_size', type=int, default=336)
    ap.add_argument('--lam', type=float, default=0.05)
    ap.add_argument('--init_f_rel', type=float, default=1.15, help='init f = factory f * this')
    ap.add_argument('--init_k1', type=float, default=0.0)
    ap.add_argument('--init_k2', type=float, default=0.0)
    ap.add_argument('--maxfev', type=int, default=120)
    ap.add_argument('--out', default='outputs/real_fisheye/selfcalib/run.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pi3x_ckpt', default=None)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cam_gt, _ = load_insta360_camera(args.data_dir)
    idxs, paths = list_frames(args.data_dir, args.start, args.num, args.stride)
    imgs_full = load_images(paths)
    print(f'{len(idxs)} frames [{idxs[0]}..{idxs[-1]}], factory f={cam_gt.fx:.2f} k=0 (exact)')

    model = load_pi3x(args.device, args.pi3x_ckpt, multimodal=False)
    history = []

    def forward(cam):
        views, E, _ = make_rig_views(imgs_full, cam, args.rig_size, args.rig_fov, args.rig_tilt)
        N, K = views.shape[:2]
        pv = run_model(model, to_tensor(views.reshape(N * K, args.rig_size, args.rig_size, 3),
                                        args.device), args.device)
        return pv.reshape(N, K, 4, 4), E

    def objective(x):
        f, k1, k2 = float(x[0]), float(x[1]), float(x[2])
        if not (250 < f < 1000 and -0.5 < k1 < 0.5 and -0.5 < k2 < 0.5):
            return 10.0
        pred_views, E = forward(make_cam(f, k1, k2, cam_gt))
        rot, trans = allpairs_consistency(pred_views, E)
        loss = trans + args.lam * rot
        history.append(dict(f=f, k1=k1, k2=k2, rot=rot, trans=trans, loss=loss))
        print(f'[{len(history):3d}] f={f:7.2f} k1={k1:+.4f} k2={k2:+.4f}  '
              f'trans={trans:.4f} rot={rot:.3f}  loss={loss:.5f}', flush=True)
        return loss

    x0 = np.array([cam_gt.fx * args.init_f_rel, args.init_k1, args.init_k2])
    simplex = np.array([x0, x0 + [25, 0, 0], x0 + [0, 0.03, 0], x0 + [0, 0, 0.03]])
    cam_init = make_cam(*x0, cam_gt)
    ang_init = model_angular_diff_deg(cam_init, cam_gt)
    print(f'init: f={x0[0]:.2f} k1={x0[1]} k2={x0[2]} '
          f'(model err vs factory {ang_init[0]:.2f} deg mean / {ang_init[1]:.2f} max)')

    res = minimize(objective, x0, method='Nelder-Mead',
                   options=dict(initial_simplex=simplex, maxfev=args.maxfev,
                                xatol=0.3, fatol=3e-4, adaptive=True))
    est = make_cam(*res.x, cam_gt)
    ang_est = model_angular_diff_deg(est, cam_gt)

    # consistency at factory intrinsics = the achievable floor on this clip
    pv, E = forward(cam_gt)
    rot_gt, trans_gt = allpairs_consistency(pv, E)

    summary = dict(config=vars(args), factory=dict(f=cam_gt.fx, k=[0, 0, 0, 0]),
                   init=dict(f=float(x0[0]), k1=float(x0[1]), k2=float(x0[2]),
                             model_err_deg=ang_init),
                   est=dict(f=float(res.x[0]), k1=float(res.x[1]), k2=float(res.x[2]),
                            model_err_deg=ang_est),
                   nfev=int(res.nfev), final_loss=float(res.fun),
                   floor_at_factory=dict(rot=rot_gt, trans=trans_gt,
                                         loss=trans_gt + args.lam * rot_gt),
                   history=history)
    with open(args.out, 'w') as fp:
        json.dump(summary, fp, indent=2)

    print(f'\nconverged in {res.nfev} evals: f={res.x[0]:.2f} (factory {cam_gt.fx:.2f}), '
          f'k1={res.x[1]:+.4f} k2={res.x[2]:+.4f}')
    print(f'model angular err vs factory: init {ang_init[0]:.3f} -> est {ang_est[0]:.3f} deg mean '
          f'(max {ang_init[1]:.2f} -> {ang_est[1]:.2f})')
    print(f'consistency floor at factory intrinsics: trans {trans_gt:.4f} rot {rot_gt:.3f} '
          f'(loss {trans_gt + args.lam * rot_gt:.5f}) vs converged {res.fun:.5f}')
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
