"""Out-of-model-family test: STEREOGRAPHIC ground-truth curve on real imagery.

The real images are exact equidistant (r = 514.3744*theta). We remap them to a
stereographic target (r = 2 f_s tan(theta/2), f_s chosen so 89 deg lands on the
799 px disk edge) — real photometrics, exactly known out-of-family GT curve.
Claim under test: COLMAP's OPENCV_FISHEYE (KB, odd polynomial k1..k4) force-fits
an out-of-family curve, reporting low reprojection error while the curve is
wrong, with no warning; our non-parametric r(theta) representation does not
presuppose a family.

Stage 0 reports pure-math expressiveness ceilings of both representations
(LSQ fits, no networks involved) so measured errors can be attributed to
estimation vs representation.

Usage:
  python tools/real_family_test.py --out_dir outputs/real_fisheye/family_stereo
"""
import argparse
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import StereographicCamera, load_insta360_camera  # noqa: E402
from tools.fisheye_pose_experiments import (  # noqa: E402
    make_rig_views, to_tensor, run_model, load_pi3x)
from tools.real_fisheye_run import list_frames, load_images  # noqa: E402
from tools.real_selfcalib_curve import RThetaCurveCamera  # noqa: E402
from tools.rig_selfcalib_optimize import allpairs_consistency  # noqa: E402


def ang_diff_vs_gt(theta_of_r, gt, r_lo, r_hi, n=400):
    rs = np.linspace(r_lo, r_hi, n)
    d = np.degrees(np.abs(theta_of_r(rs) - gt.theta_of_r(rs)))
    return float(d.mean()), float(d.max())


def kb_lsq_ceiling(gt, th_max):
    """Best OPENCV_FISHEYE (f, k1..k4) LSQ fit of the GT curve over [0, th_max]."""
    th = np.linspace(1e-3, th_max, 2000)
    A = np.stack([th, th ** 3, th ** 5, th ** 7, th ** 9], axis=1)
    coef, *_ = np.linalg.lstsq(A, gt.r_of_theta(th), rcond=None)
    r_fit = A @ coef

    def theta_of_r(rs):
        return np.interp(rs, r_fit, th)
    return coef, theta_of_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='/home/asus/datasets/'
                    'insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num', type=int, default=10)
    ap.add_argument('--stride', type=int, default=60)
    ap.add_argument('--rig_tilt', type=float, default=30.0)
    ap.add_argument('--rig_fov', type=float, default=55.0)
    ap.add_argument('--rig_size', type=int, default=336)
    ap.add_argument('--knots_deg', type=str, default='16,32,48,64')
    ap.add_argument('--maxfev', type=int, default=80)
    ap.add_argument('--out_dir', default='outputs/real_fisheye/family_stereo')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cam_eq, _ = load_insta360_camera(args.data_dir)
    f_s = cam_eq.valid_radius / (2 * np.tan(np.radians(89.0) / 2))
    gt = StereographicCamera(f=f_s, cx=cam_eq.cx, cy=cam_eq.cy, theta_max_deg=89.0,
                             valid_radius=cam_eq.valid_radius,
                             width=cam_eq.width, height=cam_eq.height)
    knots_deg = [float(x) for x in args.knots_deg.split(',')]
    th_k = np.radians(knots_deg)
    print(f'stereographic GT: f_s={f_s:.2f} (r(89)={gt.r_of_theta(np.radians(89)):.1f} px); '
          f'r at knots {np.round(gt.r_of_theta(th_k), 1)} vs equidistant-514 '
          f'{np.round(514.3744 * th_k, 1)}')

    # ---- stage 0: expressiveness ceilings (pure math) -----------------------
    th_cov = np.radians(args.rig_tilt + np.degrees(np.arctan(
        np.sqrt(2) * np.tan(np.radians(args.rig_fov / 2)))))  # rig corner angle
    # ours: init = equidistant f_s; LSQ of log residual onto {1, g1, g2} at knots
    t = th_k / th_k[-1]
    basis = [np.ones_like(t)]
    for raw in (t, t ** 2):
        v = raw.copy()
        for b in basis:
            v -= (v @ b) / (b @ b) * b
        basis.append(v / np.linalg.norm(v))
    G = np.stack(basis, axis=1)
    r_init_k = f_s * th_k
    y = np.log(gt.r_of_theta(th_k) / r_init_k)
    coef, *_ = np.linalg.lstsq(G, y, rcond=None)
    r_best = r_init_k * np.exp(G @ coef)
    cam_best = RThetaCurveCamera(knots_deg, r_best, gt.cx, gt.cy, 89.0,
                                 gt.valid_radius, gt.width, gt.height)
    ours_ceiling = ang_diff_vs_gt(lambda rs: np.interp(rs, cam_best._inv_r, cam_best._inv_t),
                                  gt, 10, gt.r_of_theta(th_k[-1]))
    kb_coef, kb_theta_of_r = kb_lsq_ceiling(gt, np.radians(89.0))
    kb_ceiling_inner = ang_diff_vs_gt(kb_theta_of_r, gt, 10, gt.r_of_theta(th_k[-1]))
    kb_ceiling_full = ang_diff_vs_gt(kb_theta_of_r, gt, 10, gt.valid_radius - 1)
    print(f'\n[ceilings] ours (3 modes @4 knots, <=64deg): mean {ours_ceiling[0]:.4f} '
          f'max {ours_ceiling[1]:.4f} deg')
    print(f'[ceilings] KB k1..k4 LSQ: inner(<=64deg) mean {kb_ceiling_inner[0]:.4f} deg, '
          f'full(<=89deg) mean {kb_ceiling_full[0]:.4f} max {kb_ceiling_full[1]:.4f} deg '
          f'(f={kb_coef[0]:.2f})')

    # ---- stage 1: build the semi-synthetic stereographic clip ---------------
    img_cache = os.path.join(args.out_dir, 'images')
    idxs, paths = list_frames(args.data_dir, args.start, args.num, args.stride)
    if not (os.path.isdir(img_cache) and len(os.listdir(img_cache)) == len(idxs)):
        shutil.rmtree(img_cache, ignore_errors=True)
        os.makedirs(img_cache)
        uu, vv = np.meshgrid(np.arange(gt.width, dtype=np.float64),
                             np.arange(gt.height, dtype=np.float64))
        rr = np.hypot(uu - gt.cx, vv - gt.cy)
        th = gt.theta_of_r(rr)
        r_src = cam_eq.fx * th  # exact equidistant source radius for the same ray
        sc = np.where(rr > 1e-9, r_src / np.maximum(rr, 1e-9), 0.0)
        mu = ((uu - gt.cx) * sc + cam_eq.cx).astype(np.float32)
        mv = ((vv - gt.cy) * sc + cam_eq.cy).astype(np.float32)
        inval = (rr > gt.valid_radius) | (th > gt.theta_max)
        mu[inval] = -1
        for p in paths:
            im = np.asarray(Image.open(p).convert('RGB'))
            out = cv2.remap(im, mu, mv, interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            Image.fromarray(out).save(os.path.join(img_cache, os.path.basename(p)))
        print(f'remapped {len(paths)} frames -> {img_cache}')
    imgs_full = load_images([os.path.join(img_cache, os.path.basename(p)) for p in paths])

    results = dict(config=vars(args), f_s=f_s,
                   ceilings=dict(ours=ours_ceiling, kb_inner=kb_ceiling_inner,
                                 kb_full=kb_ceiling_full))

    # ---- stage 2: ours (scale+shape from equidistant inits) -----------------
    model = load_pi3x(args.device, None, multimodal=False)
    g0, g1, g2 = basis

    def run_ours(f_init_rel, tag):
        r_init = f_s * f_init_rel * th_k

        def cam_from_x(x):
            return RThetaCurveCamera(knots_deg, r_init * np.exp(x[0] * g0 + x[1] * g1 + x[2] * g2),
                                     gt.cx, gt.cy, 89.0, gt.valid_radius, gt.width, gt.height)

        hist = []

        def obj(x):
            cam = cam_from_x(x)
            if cam.r_knots[-1] > 1.6 * gt.valid_radius:
                return 10.0
            views, E, _ = make_rig_views(imgs_full, cam, args.rig_size, args.rig_fov, args.rig_tilt)
            N, K = views.shape[:2]
            pv = run_model(model, to_tensor(views.reshape(N * K, args.rig_size, args.rig_size, 3),
                                            args.device), args.device).reshape(N, K, 4, 4)
            rot, trans = allpairs_consistency(pv, E)
            hist.append(dict(r=list(map(float, cam.r_knots)), rot=rot, trans=trans))
            print(f'[{tag} {len(hist):3d}] r={np.round(cam.r_knots, 1)} trans={trans:.4f}', flush=True)
            return trans

        x0 = np.zeros(3)
        res = minimize(obj, x0, method='Nelder-Mead',
                       options=dict(initial_simplex=np.array([x0] + [x0 + np.eye(3)[i] * 0.08
                                                                     for i in range(3)]),
                                    maxfev=args.maxfev, xatol=0.01, fatol=3e-4, adaptive=True))
        cam = cam_from_x(res.x)
        inner = ang_diff_vs_gt(lambda rs: np.interp(rs, cam._inv_r, cam._inv_t),
                               gt, 10, gt.r_of_theta(th_k[-1]))
        init_cam = cam_from_x(x0)
        init_inner = ang_diff_vs_gt(lambda rs: np.interp(rs, init_cam._inv_r, init_cam._inv_t),
                                    gt, 10, gt.r_of_theta(th_k[-1]))
        r_err = cam.r_knots - gt.r_of_theta(th_k)
        print(f'[{tag}] init ang {init_inner[0]:.2f} -> est {inner[0]:.3f} deg (max {inner[1]:.3f}); '
              f'r err {np.round(r_err, 1)} px; trans {res.fun:.4f}')
        return dict(init_ang=init_inner, est_ang=inner, r_est=list(map(float, cam.r_knots)),
                    r_gt=list(map(float, gt.r_of_theta(th_k))), r_err=list(map(float, r_err)),
                    trans=float(res.fun), nfev=int(res.nfev), history=hist)

    results['ours_initA'] = run_ours(1.00, 'A: equidist f_s')
    results['ours_initB'] = run_ours(1.15, 'B: equidist 1.15f_s')
    del model
    import torch
    torch.cuda.empty_cache()

    # ---- stage 3: COLMAP on the same stereographic clip ---------------------
    import pycolmap
    ws = os.path.join(args.out_dir, 'colmap_ws')
    shutil.rmtree(ws, ignore_errors=True)
    os.makedirs(os.path.join(ws, 'images'))
    os.makedirs(os.path.join(ws, 'masks'))
    mask = np.asarray(Image.open(os.path.join(args.data_dir, 'masks', 'valid_disk.png')))
    if mask.ndim == 3:
        mask = mask[..., 0]
    yy, xx = np.mgrid[:gt.height, :gt.width]
    rr = np.hypot(xx - gt.cx, yy - gt.cy)
    mask = ((mask > 127) & (rr <= gt.valid_radius - 8)).astype(np.uint8) * 255
    for p in paths:
        name = os.path.basename(p)
        os.symlink(os.path.abspath(os.path.join(img_cache, name)), os.path.join(ws, 'images', name))
        Image.fromarray(mask).save(os.path.join(ws, 'masks', name + '.png'))
    db = os.path.join(ws, 'db.db')
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = 'OPENCV_FISHEYE'
    ro.mask_path = os.path.join(ws, 'masks')
    ro.camera_params = ','.join(map(str, [f_s, f_s, gt.cx, gt.cy, 0, 0, 0, 0]))
    t0 = time.time()
    pycolmap.extract_features(db, os.path.join(ws, 'images'),
                              camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro)
    pycolmap.match_exhaustive(db)
    maps = pycolmap.incremental_mapping(db, os.path.join(ws, 'images'), os.path.join(ws, 'sparse'))
    if maps:
        rec = max(maps.values(), key=lambda r: r.num_reg_images())
        prm = list(map(float, list(rec.cameras.values())[0].params))
        fx, fy = prm[0], prm[1]
        k = prm[4:8]
        th_d = np.linspace(1e-3, np.radians(89.0), 4000)
        thd = th_d * (1 + k[0] * th_d ** 2 + k[1] * th_d ** 4 + k[2] * th_d ** 6 + k[3] * th_d ** 8)
        r_cm = 0.5 * (fx + fy) * thd

        def cm_theta_of_r(rs):
            return np.interp(rs, r_cm, th_d)
        cm_inner = ang_diff_vs_gt(cm_theta_of_r, gt, 10, gt.r_of_theta(th_k[-1]))
        cm_full = ang_diff_vs_gt(cm_theta_of_r, gt, 10, gt.valid_radius - 1)
        reproj = rec.compute_mean_reprojection_error()
        print(f'\n[colmap] reg {rec.num_reg_images()}/{len(idxs)}, {rec.num_points3D()} pts, '
              f'{time.time() - t0:.0f}s; fx={fx:.2f} k={np.round(k, 5)}')
        print(f'[colmap] mean reprojection error: {reproj:.3f} px  <-- what COLMAP reports')
        print(f'[colmap] TRUE curve err vs stereographic GT: inner(<=64) {cm_inner[0]:.3f} deg, '
              f'full(<=89) {cm_full[0]:.3f} deg (max {cm_full[1]:.3f})')
        results['colmap'] = dict(fx=fx, fy=fy, k=k, reproj_px=float(reproj),
                                 ang_inner=cm_inner, ang_full=cm_full,
                                 n_reg=rec.num_reg_images(), n_pts=rec.num_points3D())
    else:
        print('\n[colmap] FAILED: no reconstruction')
        results['colmap'] = dict(status='failed')

    with open(os.path.join(args.out_dir, 'family_test.json'), 'w') as fp:
        json.dump(results, fp, indent=2)
    print(f'\nsaved -> {args.out_dir}/family_test.json')


if __name__ == '__main__':
    main()
