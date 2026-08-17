"""Evaluate a DroidCalib run (tools/droidcalib_run.py output) against GT.

Intrinsics: DroidCalib's mei/UCM estimate (fx, fy, cx, cy, xi) is compared to
the GT camera (DS for Replica renders, exact equidistant for the real Insta360
bundle) with our standard metric — mean angle between unprojected rays over
the pixel grid — reported for the inner field (theta_gt <= 64 deg) and the
full valid disk. The UCM *model-family floor* (best-fit UCM to the GT model)
is reported alongside, so estimation error can be separated from model
mismatch (cf. the COLMAP OPENCV_FISHEYE floor on DS sim).

Poses (Replica only): Sim3-aligned ATE vs traj.txt.

Runs in the pi3x env (needs scipy + tools/*), NOT the droidcalib env:
  python tools/droidcalib_eval.py --result outputs/droidcalib/replica_wide200_clip0 \
      --gt_json data/replica_fisheye/room0_wide200/intrinsics_ds.json \
      --traj_gt data/replica_fisheye/room0_wide200/traj.txt
  python tools/droidcalib_eval.py --result outputs/droidcalib/real_clip0 \
      --real_dir /home/asus/datasets/insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import make_camera, load_insta360_camera  # noqa: E402
from tools.pose_metrics import align_sim3, ate_rmse, rot_angle_deg  # noqa: E402


class MeiCamera:
    """Unified camera model (Mei): pi(X) = f * x / (z + xi * |X|) + c."""
    model = 'mei'

    def __init__(self, fx, fy, cx, cy, xi, width=None, height=None):
        self.fx, self.fy, self.cx, self.cy, self.xi = fx, fy, cx, cy, xi
        self.width, self.height = width, height

    def project(self, dirs):
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        d = np.sqrt(x * x + y * y + z * z)
        denom = z + self.xi * d
        valid = denom > 1e-9
        denom = np.where(valid, denom, 1.0)
        return self.fx * x / denom + self.cx, self.fy * y / denom + self.cy, valid

    def unproject(self, u, v):
        nx = (u - self.cx) / self.fx
        ny = (v - self.cy) / self.fy
        r2 = nx * nx + ny * ny
        disc = 1 + (1 - self.xi ** 2) * r2
        disc = np.where(disc >= 0, disc, np.nan)   # outside domain for xi > 1
        z = (self.xi + np.sqrt(disc)) / (1 + r2) - self.xi
        d = np.stack([nx * (z + self.xi), ny * (z + self.xi), z], axis=-1)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


def ray_angle_deg(cam_est, cam_gt, theta_limit_deg, step=8):
    """Mean/max ray angle over the GT valid disk restricted to theta_gt <= limit."""
    u, v = np.meshgrid(np.arange(0, cam_gt.width, step, dtype=np.float64),
                       np.arange(0, cam_gt.height, step, dtype=np.float64))
    d_gt = cam_gt.unproject(u, v)
    theta = np.degrees(np.arccos(np.clip(d_gt[..., 2], -1, 1)))
    m = np.isfinite(d_gt).all(-1) & (theta <= theta_limit_deg)
    if getattr(cam_gt, 'valid_radius', None):
        m &= np.hypot(u - cam_gt.cx, v - cam_gt.cy) <= cam_gt.valid_radius
    d_est = cam_est.unproject(u[m], v[m])
    good = np.isfinite(d_est).all(-1)
    ang = np.degrees(np.arccos(np.clip((d_est[good] * d_gt[m][good]).sum(-1), -1, 1)))
    if ang.size == 0:  # est model covers none of the GT disk
        return dict(mean=180.0, max=180.0, coverage=0.0, n=int(m.sum()))
    return dict(mean=float(ang.mean()), max=float(ang.max()),
                coverage=float(good.mean()), n=int(m.sum()))


def fit_ucm_floor(cam_gt, theta_limit_deg):
    """Best-fit UCM (fx=fy=f, cx/cy at GT center) to the GT model = family floor."""
    def loss(p):
        cam = MeiCamera(np.exp(p[0]), np.exp(p[0]), cam_gt.cx, cam_gt.cy, p[1],
                        cam_gt.width, cam_gt.height)
        r = ray_angle_deg(cam, cam_gt, theta_limit_deg, step=16)
        return r['mean'] + 10.0 * (1 - r['coverage'])
    best = None
    for xi0 in (0.8, 1.2, 2.0):
        f0 = cam_gt.fx * (1 + xi0)
        res = minimize(loss, [np.log(f0), xi0], method='Nelder-Mead',
                       options=dict(maxfev=300, xatol=1e-4, fatol=1e-6))
        if best is None or res.fun < best.fun:
            best = res
    cam = MeiCamera(np.exp(best.x[0]), np.exp(best.x[0]), cam_gt.cx, cam_gt.cy,
                    best.x[1], cam_gt.width, cam_gt.height)
    r = ray_angle_deg(cam, cam_gt, theta_limit_deg)
    return dict(f=float(np.exp(best.x[0])), xi=float(best.x[1]), mean=r['mean'],
                max=r['max'])


def r_theta_knots(cam_est, cam_gt, knots_deg, n_az=64):
    """Azimuth-averaged image radius (from each model's own center) per knot angle."""
    out = []
    for th_deg in knots_deg:
        th = np.radians(th_deg)
        phi = np.linspace(0, 2 * np.pi, n_az, endpoint=False)
        dirs = np.stack([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi),
                         np.full_like(phi, np.cos(th))], axis=-1)
        ue, ve, mve = cam_est.project(dirs)
        ug, vg, mvg = cam_gt.project(dirs)
        r_est = float(np.hypot(ue - cam_est.cx, ve - cam_est.cy)[mve].mean())
        r_gt = float(np.hypot(ug - cam_gt.cx, vg - cam_gt.cy)[mvg].mean())
        out.append(dict(theta_deg=th_deg, r_est=r_est, r_gt=r_gt,
                        err_px=r_est - r_gt))
    return out


def traj_to_mats(traj):
    """(N,7) [t, qx qy qz qw] cam->world -> (N,4,4)."""
    T = np.tile(np.eye(4), (len(traj), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(traj[:, 3:]).as_matrix()
    T[:, :3, 3] = traj[:, :3]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', required=True, help='dir with result.npz + summary.json')
    ap.add_argument('--gt_json', default=None, help='Replica intrinsics_ds.json')
    ap.add_argument('--traj_gt', default=None, help='Replica traj.txt (16 floats/line)')
    ap.add_argument('--real_dir', default=None, help='Insta360 bundle dir')
    ap.add_argument('--inner_deg', type=float, default=64.0)
    ap.add_argument('--gt_start', type=int, default=None,
                    help='override GT traj start index (for pre-strided crop dirs)')
    ap.add_argument('--gt_stride', type=int, default=None)
    args = ap.parse_args()

    res = np.load(os.path.join(args.result, 'result.npz'), allow_pickle=True)
    summary = json.load(open(os.path.join(args.result, 'summary.json')))
    intr = res['intr_orig']
    if summary['camera_model'] != 'mei':
        raise SystemExit('eval assumes mei model output')

    if args.gt_json:
        gt = json.load(open(args.gt_json))
        cam_gt = make_camera(gt)
        if cam_gt.width is None:
            cam_gt.width, cam_gt.height = gt.get('width', 512), gt.get('height', 512)
    elif args.real_dir:
        cam_gt, _ = load_insta360_camera(args.real_dir)
    else:
        raise SystemExit('need --gt_json or --real_dir')

    cam_est = MeiCamera(*[float(x) for x in intr], width=cam_gt.width,
                        height=cam_gt.height)
    # full-disk limit: GT theta_max if defined, else corner angle
    theta_max = getattr(cam_gt, 'theta_max', None)
    if theta_max is not None and np.isfinite(theta_max) and theta_max < np.pi:
        full_deg = np.degrees(theta_max)
    else:
        corner = cam_gt.unproject(np.array([0.0]), np.array([0.0]))[0]
        full_deg = float(np.degrees(np.arccos(np.clip(corner[2], -1, 1))))

    ev = dict(intr_est=[float(x) for x in intr], full_deg=full_deg,
              inner=ray_angle_deg(cam_est, cam_gt, args.inner_deg),
              full=ray_angle_deg(cam_est, cam_gt, full_deg),
              floor_inner=fit_ucm_floor(cam_gt, args.inner_deg),
              floor_full=fit_ucm_floor(cam_gt, full_deg),
              knots=r_theta_knots(cam_est, cam_gt,
                                  [k for k in (16, 32, 48, 64, 80, 96, 112)
                                   if k <= full_deg]))

    if args.traj_gt:
        gt_all = np.loadtxt(args.traj_gt).reshape(-1, 4, 4)
        start = args.gt_start if args.gt_start is not None else summary['start']
        stride = args.gt_stride if args.gt_stride is not None else summary['stride']
        idx = start + stride * np.arange(summary['num'])
        pred = traj_to_mats(res['traj_est'])
        ref = gt_all[idx]
        aligned, _ = align_sim3(pred.astype(np.float64), ref)
        extent = np.linalg.norm(ref[:, :3, 3] - ref[:, :3, 3].mean(0), axis=-1).max()
        rel = np.transpose(aligned[:, :3, :3], (0, 2, 1)) @ ref[:, :3, :3]
        ev['traj'] = dict(ate=float(ate_rmse(aligned, ref)),
                          ate_over_extent=float(ate_rmse(aligned, ref) / extent),
                          rot_mean_deg=float(rot_angle_deg(rel).mean()),
                          n=len(pred))

    out = os.path.join(args.result, 'eval.json')
    with open(out, 'w') as f:
        json.dump(ev, f, indent=2)
    print(json.dumps(ev, indent=2))
    print('saved', out)


if __name__ == '__main__':
    main()
