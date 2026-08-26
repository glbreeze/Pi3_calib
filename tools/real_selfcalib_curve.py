"""Self-calibration on real fisheye data, optimizing the r(theta) CURVE directly.

Stage-1 conclusion: raw intrinsic parameters (f, k1, k2 / DS fx, xi, alpha) are
effectively degenerate — compensating parameter sets produce near-identical
projections, so neither the optimization landscape nor the accuracy report
should live in parameter space. Here the camera is parametrized by the
projection curve itself: radial pixel distance r at fixed incidence angles
theta_k, monotone-PCHIP-interpolated, r(0)=0. Optimized knobs are log-increments
between knots (guarantees monotonicity); accuracy is reported as per-knot curve
error in pixels + mean model angular difference — degeneracy-free by
construction.

Loss: pure intra-rig translation residual (trans_ratio, lam=0), which the real
sensitivity scan showed is centered at GT for border-free rigs, while the rot
term carries a +5% focal bias (both in sim and real).

Usage:
  python tools/real_selfcalib_curve.py --init_f_rel 1.15 \
      --out outputs/real_fisheye/selfcalib/curve_f115.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import load_insta360_camera, OpenCVFisheyeCamera  # noqa: E402
from tools.fisheye_pose_experiments import (  # noqa: E402
    make_rig_views, make_rig_views_xy, to_tensor, run_model, load_pi3x)
from tools.real_fisheye_run import list_frames, load_images  # noqa: E402
from tools.rig_selfcalib_optimize import allpairs_consistency  # noqa: E402


class RThetaCurveCamera:
    """Fisheye camera defined by monotone r(theta) samples at fixed knots.

    knots_deg: (M,) increasing angles; r_knots: (M,) radii in px. The curve is
    PCHIP through (0,0) + knots, linearly extrapolated beyond the last knot.
    """
    model = 'rtheta_curve'

    def __init__(self, knots_deg, r_knots, cx, cy, theta_max_deg, valid_radius,
                 width, height):
        self.knots = np.radians(np.asarray(knots_deg, dtype=np.float64))
        self.r_knots = np.asarray(r_knots, dtype=np.float64)
        self.cx, self.cy = cx, cy
        self.theta_max = np.radians(theta_max_deg)
        self.valid_radius = valid_radius
        self.width, self.height = width, height
        th = np.concatenate([[0.0], self.knots])
        rr = np.concatenate([[0.0], self.r_knots])
        self._fwd = PchipInterpolator(th, rr, extrapolate=True)
        # dense monotone table for inversion
        td = np.linspace(0, self.theta_max, 2048)
        rd = self._fwd(td)
        self._inv_t, self._inv_r = td, rd

    def project(self, dirs):
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        r_xy = np.sqrt(x * x + y * y)
        th = np.arctan2(r_xy, z)
        r = self._fwd(th)
        scale = np.where(r_xy > 1e-12, r / np.maximum(r_xy, 1e-12), 0.0)
        u = x * scale + self.cx
        v = y * scale + self.cy
        valid = th <= self.theta_max
        if self.valid_radius is not None:
            rr = np.sqrt((u - self.cx) ** 2 + (v - self.cy) ** 2)
            valid = valid & (rr <= self.valid_radius)
        return u, v, valid

    def unproject(self, u, v):
        x, y = u - self.cx, v - self.cy
        r = np.hypot(x, y)
        th = np.interp(r, self._inv_r, self._inv_t)
        s = np.where(r > 1e-12, np.sin(th) / np.maximum(r, 1e-12), 1.0)
        return np.stack([x * s, y * s, np.cos(th)], axis=-1)


def gt_r_of_th(cam_gt, th):
    """GT radial curve r(theta): supports KB4 (OpenCVFisheyeCamera) and pure equidistant."""
    if hasattr(cam_gt, '_theta_d'):
        return cam_gt.fx * cam_gt._theta_d(th)
    return cam_gt.fx * th


def curve_report(cam, cam_gt, knots_deg):
    """Per-knot r error (px) + mean angular diff over the valid disk."""
    th = np.radians(np.asarray(knots_deg))
    r_est = cam._fwd(th)
    r_gt = gt_r_of_th(cam_gt, th)
    # angular diff over disk (sampled radially, uniform in r up to last-knot radius)
    rs = np.linspace(10, min(cam_gt.valid_radius, float(r_gt[-1])), 200)
    t_est = np.interp(rs, cam._inv_r, cam._inv_t)
    td = np.linspace(0, cam_gt.theta_max, 2048)
    t_gt = np.interp(rs, gt_r_of_th(cam_gt, td), td)
    return dict(knots_deg=list(map(float, np.degrees(th))),
                r_est=list(map(float, r_est)), r_gt=list(map(float, r_gt)),
                r_err_px=list(map(float, r_est - r_gt)),
                r_rmse_px=float(np.sqrt(((r_est - r_gt) ** 2).mean())),
                ang_mean_deg=float(np.degrees(np.abs(t_est - t_gt)).mean()),
                ang_max_deg=float(np.degrees(np.abs(t_est - t_gt)).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='/home/asus/datasets/'
                    'insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1')
    ap.add_argument('--gt_json', default=None,
                    help='reference calibration as OpenCVFisheyeCamera kwargs json '
                         '(e.g. Hilti Kalibr KB4); default = insta360 factory manifest')
    ap.add_argument('--img_dir', default=None,
                    help='direct frame directory (png/jpg), overrides data_dir/images')
    ap.add_argument('--supersample', type=int, default=1,
                    help='anti-aliasing supersample factor for rig rendering (4 recommended)')
    ap.add_argument('--per_frame', action='store_true',
                    help="forward each frame's rig views separately (no cross-frame "
                         'attention): rescues large-baseline / disjoint-frame clips where '
                         'joint context contaminates per-view poses; rot loss only')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num', type=int, default=10)
    ap.add_argument('--stride', type=int, default=60)
    ap.add_argument('--rig_tilt', type=float, default=40.0)
    ap.add_argument('--rig_tilt_y', type=float, default=None,
                     help='if set, horizontal (left/right) rig views use this tilt instead of '
                          '--rig_tilt, for rectangular sensors where the horizontal FOV is wider '
                          'than vertical (--rig_tilt stays the vertical/up-down tilt)')
    ap.add_argument('--rig_fov', type=float, default=70.0)
    ap.add_argument('--rigs', default=None,
                    help="comma list 'tilt:fov[:roll],...' — concatenate several rig "
                         'configs into one super-rig (all views share the optical center, '
                         'so absolute rotations stay known and allpairs_consistency covers '
                         'cross-rig pairs too); overrides --rig_tilt/--rig_fov/--rig_tilt_y')
    ap.add_argument('--rig_roll', type=float, default=0.0,
                    help='rotate the rig assembly about the optical axis (deg): same '
                         'coverage extent, different azimuthal sampling phase')
    ap.add_argument('--rig_size', type=int, default=336)
    ap.add_argument('--knots_deg', type=str, default='20,40,60,80')
    ap.add_argument('--init_f_rel', type=float, default=1.15,
                    help='init curve = equidistant with f = factory * this')
    ap.add_argument('--init_k1', type=float, default=0.0,
                    help='optional polynomial warp of the init curve')
    ap.add_argument('--init_r_knots', default=None,
                    help='comma list of base-curve radii at the knots (px), e.g. from an '
                         'AnyCalib prediction; replaces the factory-equidistant base. The '
                         'init curve is still scaled/warped by --init_f_rel/--init_k1, so '
                         'a symmetric init pair centers on THIS curve (echo-to-prior)')
    ap.add_argument('--opt_mode', choices=['knots', 'scale', 'scale_shape'], default='knots',
                    help='knots: free log-increments (M params); scale: single global '
                         'log-scale on the init curve shape (1 param, well-conditioned); '
                         'scale_shape: log-scale + 2 smooth shape modes orthogonalized '
                         'against scale (3 params, decoupled axes)')
    ap.add_argument('--loss', choices=['trans', 'rot'], default='trans',
                    help='trans: intra-rig translation residual (default; unbiased on '
                         'translation-rich clips); rot: intra-rig rotation residual in '
                         'deg (biased +3.5% on clip0 but the healthiest 1D channel on '
                         'rotation-dominant clips, see stage-2 report 4.2d)')
    ap.add_argument('--maxfev', type=int, default=150)
    ap.add_argument('--out', default='outputs/real_fisheye/selfcalib/curve_run.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pi3x_ckpt', default=None)
    ap.add_argument('--backbone', choices=['pi3x', 'da3'], default='pi3x',
                    help='pose network: pi3x (default) or Depth Anything 3 '
                         '(da3-large; backbone-generalization ablation). DA3 returns '
                         'world-to-camera 3x4 extrinsics — adapter homogenizes+inverts.')
    ap.add_argument('--da3_model', default='depth-anything/da3-large')
    ap.add_argument('--da3_res', type=int, default=None,
                    help='DA3 processing resolution (default: rig_size; 504 = DA3 native, '
                         'markedly better floors/bowls than 336 on the smoke scan)')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if args.gt_json:
        cam_gt = OpenCVFisheyeCamera(**json.load(open(args.gt_json)))
    else:
        cam_gt, _ = load_insta360_camera(args.data_dir)
    knots_deg = [float(x) for x in args.knots_deg.split(',')]
    if args.img_dir:
        files = sorted(f for f in os.listdir(args.img_dir)
                       if f.endswith(('.png', '.jpg')))
        idxs = list(range(args.start,
                          min(args.start + args.num * args.stride, len(files)), args.stride))
        paths = [os.path.join(args.img_dir, files[i]) for i in idxs]
    else:
        idxs, paths = list_frames(args.data_dir, args.start, args.num, args.stride)
    imgs_full = load_images(paths)
    print(f'{len(idxs)} frames, rig tilt {args.rig_tilt} fov {args.rig_fov}, '
          f'knots {knots_deg} deg, factory f={cam_gt.fx:.2f}', flush=True)

    if args.backbone == 'da3':
        import torch
        from depth_anything_3.api import DepthAnything3
        da3 = DepthAnything3.from_pretrained(args.da3_model).to(args.device).eval()
        da3.device = torch.device(args.device)

        def _poses(flat):  # (M, s, s, 3) uint8 -> (M, 4, 4) cam-to-world
            pred = da3.inference(list(flat), process_res=args.da3_res or args.rig_size,
                                 ref_view_strategy='first')
            ex = np.asarray(pred.extrinsics, np.float64)
            if ex.shape[-2] == 3:
                ex = np.concatenate(
                    [ex, np.tile([[[0.0, 0.0, 0.0, 1.0]]], (len(ex), 1, 1))], axis=1)
            return np.linalg.inv(ex)
    else:
        model = load_pi3x(args.device, args.pi3x_ckpt, multimodal=False)

        def _poses(flat):
            return run_model(model, to_tensor(flat, args.device), args.device)

    def predict_views(views):
        N, K = views.shape[:2]
        if args.per_frame:
            return np.stack([_poses(views[i]) for i in range(N)])
        return _poses(views.reshape(N * K, *views.shape[2:])).reshape(N, K, 4, 4)

    history = []

    # init curve: perturbed equidistant (+ optional polynomial warp), or a supplied
    # base curve (e.g. AnyCalib prediction) scaled/warped the same way
    th0 = np.radians(knots_deg)
    if args.init_r_knots:
        r_base = np.array([float(x) for x in args.init_r_knots.split(',')])
        assert len(r_base) == len(knots_deg)
        r_init = r_base * args.init_f_rel * (1 + args.init_k1 * th0 ** 2)
    else:
        r_init = cam_gt.fx * args.init_f_rel * th0 * (1 + args.init_k1 * th0 ** 2)

    # smooth log-space shape basis over the knots, Gram-Schmidt-orthogonalized
    # against the constant (=scale) direction and each other: moving a shape
    # coefficient does not change the average scale -> decoupled axes.
    t = th0 / th0[-1]
    basis = [np.ones_like(t)]
    for raw in (t, t ** 2):
        v = raw.copy()
        for b in basis:
            v -= (v @ b) / (b @ b) * b
        basis.append(v / np.linalg.norm(v))
    g0, g1, g2 = basis  # g0 = scale direction (unnormalized ones)

    def cam_from_x(x):
        if args.opt_mode == 'scale':
            r_knots = np.exp(x[0]) * r_init
        elif args.opt_mode == 'scale_shape':
            r_knots = r_init * np.exp(x[0] * g0 + x[1] * g1 + x[2] * g2)
        else:
            r_knots = np.cumsum(np.exp(x))  # positive increments -> monotone
        return RThetaCurveCamera(knots_deg, r_knots, cam_gt.cx, cam_gt.cy,
                                 np.degrees(cam_gt.theta_max), cam_gt.valid_radius,
                                 cam_gt.width, cam_gt.height)

    guard = 90.0 if args.loss == 'rot' else 10.0

    def build_views(cam):
        if args.rigs:
            vs, Es = [], []
            for spec in args.rigs.split(','):
                parts = [float(s) for s in spec.split(':')]
                tilt, fov = parts[0], parts[1]
                roll = parts[2] if len(parts) > 2 else 0.0
                v, E, _ = make_rig_views(imgs_full, cam, args.rig_size, fov, tilt,
                                         supersample=args.supersample, roll_deg=roll)
                vs.append(v)
                Es.append(E)
            return np.concatenate(vs, axis=1), np.concatenate(Es, axis=0)
        if args.rig_tilt_y is not None:
            v, E, _ = make_rig_views_xy(imgs_full, cam, args.rig_size, args.rig_fov,
                                        args.rig_tilt, args.rig_tilt_y,
                                        supersample=args.supersample)
        else:
            v, E, _ = make_rig_views(imgs_full, cam, args.rig_size, args.rig_fov,
                                     args.rig_tilt, supersample=args.supersample,
                                     roll_deg=args.rig_roll)
        return v, E

    def objective(x):
        cam = cam_from_x(x)
        if cam.r_knots[-1] > 1.6 * cam_gt.valid_radius:  # runaway guard
            return guard
        views, E = build_views(cam)
        pv = predict_views(views)
        rot, trans = allpairs_consistency(pv, E)
        history.append(dict(r_knots=list(map(float, cam.r_knots)), rot=rot, trans=trans))
        print(f'[{len(history):3d}] r={np.round(cam.r_knots, 1)}  '
              f'trans={trans:.4f} rot={rot:.3f}', flush=True)
        return rot if args.loss == 'rot' else trans

    if args.opt_mode == 'scale':
        x0 = np.zeros(1)
    elif args.opt_mode == 'scale_shape':
        x0 = np.zeros(3)
    else:
        x0 = np.log(np.diff(np.concatenate([[0.0], r_init])))
    cam0 = cam_from_x(x0)
    rep0 = curve_report(cam0, cam_gt, knots_deg)
    print(f'init r={np.round(r_init, 1)} (GT {np.round(gt_r_of_th(cam_gt, th0), 1)}), '
          f'curve rmse {rep0["r_rmse_px"]:.1f} px, ang {rep0["ang_mean_deg"]:.2f} deg')

    simplex = [x0] + [x0 + np.eye(len(x0))[i] * 0.08 for i in range(len(x0))]
    fatol = 0.01 if args.loss == 'rot' else 3e-4  # match each channel's value scale
    res = minimize(objective, x0, method='Nelder-Mead',
                   options=dict(initial_simplex=np.array(simplex), maxfev=args.maxfev,
                                xatol=0.01, fatol=fatol, adaptive=True))
    cam_est = cam_from_x(res.x)
    rep = curve_report(cam_est, cam_gt, knots_deg)

    # floor: trans residual at the factory camera under the same rig
    views, E = build_views(cam_gt)
    pv = predict_views(views)
    rot_gt, trans_gt = allpairs_consistency(pv, E)

    summary = dict(config=vars(args), init=rep0, est=rep, nfev=int(res.nfev),
                   final_trans=float(res.fun),
                   floor_at_factory=dict(rot=rot_gt, trans=trans_gt), history=history)
    with open(args.out, 'w') as fp:
        json.dump(summary, fp, indent=2)

    print(f'\nconverged in {res.nfev} evals')
    print(f'r(theta) at {knots_deg} deg: est {np.round(rep["r_est"], 1)} '
          f'vs GT {np.round(rep["r_gt"], 1)}  (err px {np.round(rep["r_err_px"], 1)})')
    print(f'curve rmse: init {rep0["r_rmse_px"]:.1f} -> est {rep["r_rmse_px"]:.1f} px; '
          f'ang diff: init {rep0["ang_mean_deg"]:.2f} -> est {rep["ang_mean_deg"]:.2f} deg '
          f'(max {rep["ang_max_deg"]:.2f})')
    floor = rot_gt if args.loss == 'rot' else trans_gt
    print(f'{args.loss} residual: converged {res.fun:.4f} vs factory floor {floor:.4f}')
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
