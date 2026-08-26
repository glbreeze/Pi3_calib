"""AnyCalib (single-image learned calibration, Tirado-Garin & Civera 2025) baseline.

Runs the pretrained AnyCalib model (installed editable from
/home/asus/Research/AnyCalib into the pi3x env; weights auto-download to the
torch hub cache) frame-by-frame on the same clips used for our
self-calibration / COLMAP / DroidCalib comparisons, and evaluates with the
standard ray-angle metric (tools/droidcalib_eval.ray_angle_deg): mean angle
between est/GT rays over the GT valid disk, inner field (theta_gt <= 64 deg)
and full disk.

AnyCalib is single-image, so we report per-frame errors (median/mean/min/max
over the clip) plus the error of the element-wise median intrinsics across
frames (a cheap multi-frame aggregate).

--masked_fit refits the chosen camera model to AnyCalib's dense ray field
using only pixels inside the GT valid disk (for images with black corners,
e.g. the real Insta360 1600^2 frames) — the off-the-shelf fit uses ALL pixels
including the black corners.

Usage (pi3x env), e.g. real Insta360 clip0:
  python tools/anycalib_baseline.py \
      --gt insta360:/home/asus/datasets/insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1 \
      --img_dir /home/asus/datasets/insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1/images \
      --num 10 --stride 60 --out outputs/anycalib/real_clip0_gen_kb4.json
Replica wide200 (DS GT):
  python tools/anycalib_baseline.py --gt json:data/replica_fisheye/room0_wide200/intrinsics_ds.json \
      --img_dir data/replica_fisheye/room0_wide200/results --pattern 'frame*.jpg' \
      --num 10 --stride 60 --floor --out outputs/anycalib/wide200_gen_kb4.json
Oxford Spires cam0 (Kalibr KB4 GT):
  python tools/anycalib_baseline.py --gt kalibr_cam0 \
      --img_dir /home/asus/datasets/oxford_spires/observatory_quarter_01/images/cam0 \
      --num 10 --stride 36 --out outputs/anycalib/spires_observatory_gen_kb4.json
"""
import argparse
import fnmatch
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import make_camera, load_insta360_camera  # noqa: E402
from tools.droidcalib_eval import ray_angle_deg, r_theta_knots  # noqa: E402

from anycalib import AnyCalib  # noqa: E402
from anycalib.cameras import CameraFactory  # noqa: E402

# Copy of tools/oxford_spires_run.py::KALIBR_CAM0 (avoid that module's heavy imports).
KALIBR_CAM0 = dict(
    model='opencv_fisheye',
    fx=698.1692094914263, fy=698.5147584873237,
    cx=712.7646767255006, cy=560.5751284820508,
    k=(-0.04114225009462773, -0.002421765984053725,
       0.003400355152679783, -0.0018518822347983275),
    width=1440, height=1080, theta_max_deg=88.0, valid_radius=900.0)


class AnyCalibCam:
    """Numpy adapter around an AnyCalib camera model.

    AnyCalib uses corner-origin coordinates (pixel centers at index+0.5); our
    tools use index-origin (center of first pixel = 0). The adapter converts at
    the interface and exposes index-convention fx/fy/cx/cy attributes.
    """

    def __init__(self, cam_id, params, width=None, height=None):
        self.cam_id = cam_id
        self.params = np.asarray(params, dtype=np.float64)
        self._cam = CameraFactory.create_from_id(cam_id)
        self._t = torch.tensor(self.params, dtype=torch.float64)
        if cam_id.startswith('simple_'):
            self.fx = self.fy = float(self.params[0])
            self.cx, self.cy = self.params[1] - 0.5, self.params[2] - 0.5
        else:
            self.fx, self.fy = float(self.params[0]), float(self.params[1])
            self.cx, self.cy = self.params[2] - 0.5, self.params[3] - 0.5
        self.width, self.height = width, height
        self.valid_radius = None

    def unproject(self, u, v):
        uv = np.stack([np.asarray(u, np.float64).ravel() + 0.5,
                       np.asarray(v, np.float64).ravel() + 0.5], axis=-1)
        d, valid = self._cam.unproject(self._t, torch.from_numpy(uv))
        d = d.numpy().copy()
        if valid is not None:
            d[~valid.numpy()] = np.nan
        return d.reshape(np.shape(u) + (3,))

    def project(self, dirs):
        d3 = torch.from_numpy(np.asarray(dirs, np.float64).reshape(-1, 3))
        uv, valid = self._cam.project(self._t, d3)
        uv = uv.numpy()
        val = np.ones(len(uv), bool) if valid is None else valid.numpy()
        sh = np.shape(dirs)[:-1]
        return (uv[:, 0].reshape(sh) - 0.5, uv[:, 1].reshape(sh) - 0.5,
                val.reshape(sh))


def load_gt(spec):
    if spec.startswith('insta360:'):
        cam, _ = load_insta360_camera(spec.split(':', 1)[1])
        return cam
    if spec.startswith('json:'):
        return make_camera(json.load(open(spec.split(':', 1)[1])))
    if spec == 'kalibr_cam0':
        return make_camera(KALIBR_CAM0)
    raise ValueError(f'unknown gt spec: {spec}')


def full_disk_deg(cam_gt, step=8):
    """Largest finite GT incidence angle over the (masked) pixel grid."""
    u, v = np.meshgrid(np.arange(0, cam_gt.width, step, dtype=np.float64),
                       np.arange(0, cam_gt.height, step, dtype=np.float64))
    if getattr(cam_gt, 'valid_radius', None):
        m = np.hypot(u - cam_gt.cx, v - cam_gt.cy) <= cam_gt.valid_radius
        u, v = u[m], v[m]
    d = cam_gt.unproject(u, v)
    th = np.degrees(np.arccos(np.clip(d[..., 2], -1, 1)))
    th = th[np.isfinite(th)]
    lim = float(th.max())
    tm = getattr(cam_gt, 'theta_max', None)
    if tm is not None and np.isfinite(tm) and tm < np.pi:
        lim = min(lim, float(np.degrees(tm)))
    return lim


def predict_offshelf(model, im, cam_id):
    out = model.predict(im, cam_id)
    return out['intrinsics'].double().cpu().numpy(), bool(out['success'].item())


def predict_masked(model, im, cam_id, cam_gt, erode=0.97):
    """AnyCalib forward + model fit restricted to the GT valid disk."""
    im_b = im.unsqueeze(0)
    ho, wo = im_b.shape[-2:]
    target_ar = max(model.AR_RANGE[0], min(ho / wo, model.AR_RANGE[1]))
    target_size = model.compute_target_size(model.RESOLUTION, target_ar)
    im_r, scale_xy, shift_xy = model.set_im_size(im_b, target_size)
    with torch.inference_mode():
        out = model.head(model.decoder(model.backbone(im_r)))
    _, _, h, w = im_r.shape
    rays = out['rays'].permute(0, 2, 3, 1).reshape(h * w, 3)
    cam = CameraFactory.create_from_id(cam_id)
    im_coords = cam.pixel_grid_coords(h, w, rays, 0.5).reshape(h * w, 2)
    # GT valid disk mapped into the resized image (corner-origin convention)
    cxr = (cam_gt.cx + 0.5) * scale_xy[0].item() + shift_xy[0].item()
    cyr = (cam_gt.cy + 0.5) * scale_xy[1].item() + shift_xy[1].item()
    rr = cam_gt.valid_radius * min(scale_xy[0].item(), scale_xy[1].item()) * erode
    m = ((im_coords[:, 0] - cxr) ** 2 + (im_coords[:, 1] - cyr) ** 2) <= rr ** 2
    intr0, info = cam.fit(im_coords[m], rays[m])
    ok = (info == 0) and bool(intr0.isfinite().all())
    opt = model.calibrator.optimizer
    obs = out['tangent_coords'].permute(0, 2, 3, 1).reshape(h * w, 2) \
        if opt.res_tangent == 'z1' else rays
    intr_opt, cost0, cost, _ = opt(cam, intr0, im_coords[m], obs[m], None, False)
    if cost < cost0:
        intr0 = intr_opt
    intr = cam.reverse_scale_and_shift(intr0, scale_xy, shift_xy)
    return intr.double().cpu().numpy(), ok


def family_floor(cam_id, cam_gt, theta_limit_deg, step=8):
    """Best fit of `cam_id` to the GT model (AnyCalib linear fit + GN refine)."""
    u, v = np.meshgrid(np.arange(0, cam_gt.width, step, dtype=np.float64),
                       np.arange(0, cam_gt.height, step, dtype=np.float64))
    d = cam_gt.unproject(u.ravel(), v.ravel())
    th = np.degrees(np.arccos(np.clip(d[..., 2], -1, 1)))
    m = np.isfinite(d).all(-1) & (th <= theta_limit_deg)
    if getattr(cam_gt, 'valid_radius', None):
        m &= (np.hypot(u.ravel() - cam_gt.cx, v.ravel() - cam_gt.cy)
              <= cam_gt.valid_radius)
    coords = torch.from_numpy(
        np.stack([u.ravel()[m] + 0.5, v.ravel()[m] + 0.5], -1))
    rays = torch.from_numpy(d[m])
    cam = CameraFactory.create_from_id(cam_id)
    intr0, info = cam.fit(coords, rays)
    from anycalib.optim import GaussNewtonCalib
    opt = GaussNewtonCalib({'max_iters': 20})
    intr_opt, cost0, cost, _ = opt(cam, intr0, coords, rays, None, False)
    if cost < cost0:
        intr0 = intr_opt
    est = AnyCalibCam(cam_id, intr0.numpy(), cam_gt.width, cam_gt.height)
    r = ray_angle_deg(est, cam_gt, theta_limit_deg)
    return dict(params=[float(x) for x in est.params], mean=r['mean'], max=r['max'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img_dir', required=True)
    ap.add_argument('--pattern', default='*', help='fnmatch filter on filenames')
    ap.add_argument('--gt', required=True,
                    help="'insta360:<dir>' | 'json:<path>' | 'kalibr_cam0'")
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num', type=int, default=10)
    ap.add_argument('--stride', type=int, default=60)
    ap.add_argument('--model_id', default='anycalib_gen')
    ap.add_argument('--cam_id', default='kb:4')
    ap.add_argument('--masked_fit', action='store_true',
                    help='fit only inside the GT valid disk (black-corner images)')
    ap.add_argument('--floor', action='store_true',
                    help='also report the cam_id family floor vs the GT model')
    ap.add_argument('--inner_deg', type=float, default=64.0)
    ap.add_argument('--knots_deg', default='16,32,48,64')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    cam_gt = load_gt(args.gt)
    full_deg = full_disk_deg(cam_gt)
    knots_deg = [float(x) for x in args.knots_deg.split(',')]

    files = sorted(f for f in os.listdir(args.img_dir)
                   if f.lower().endswith(('.jpg', '.png', '.jpeg'))
                   and fnmatch.fnmatch(f, args.pattern))
    files = files[args.start::args.stride][:args.num]
    if not files:
        sys.exit(f'no images matched in {args.img_dir}')
    print(f'{len(files)} frames [{files[0]} .. {files[-1]}], '
          f'GT {type(cam_gt).__name__} f={cam_gt.fx:.2f}, '
          f'inner<={args.inner_deg:.0f} deg, full<={full_deg:.1f} deg')

    dev = torch.device(args.device)
    model = AnyCalib(model_id=args.model_id).to(dev)
    if args.masked_fit and not getattr(cam_gt, 'valid_radius', None):
        sys.exit('--masked_fit needs a GT camera with valid_radius')

    frames = []
    for fn in files:
        im = np.asarray(Image.open(os.path.join(args.img_dir, fn)).convert('RGB'))
        im = torch.tensor(im, dtype=torch.float32, device=dev).permute(2, 0, 1) / 255
        t0 = time.time()
        if args.masked_fit:
            params, ok = predict_masked(model, im, args.cam_id, cam_gt)
        else:
            params, ok = predict_offshelf(model, im, args.cam_id)
        dt = time.time() - t0
        est = AnyCalibCam(args.cam_id, params, cam_gt.width, cam_gt.height)
        inner = ray_angle_deg(est, cam_gt, args.inner_deg)
        full = ray_angle_deg(est, cam_gt, full_deg)
        frames.append(dict(file=fn, params=[float(x) for x in params],
                           fit_ok=ok, time_s=dt, inner=inner, full=full))
        print(f'{fn}: inner {inner["mean"]:6.2f} deg  full {full["mean"]:6.2f} deg'
              f'  fx={est.fx:7.1f}  cx={est.cx:6.1f}  ok={ok}  {dt:.2f}s')

    inner_means = np.array([f['inner']['mean'] for f in frames])
    full_means = np.array([f['full']['mean'] for f in frames])
    med_params = np.median(np.stack([f['params'] for f in frames]), axis=0)
    med_cam = AnyCalibCam(args.cam_id, med_params, cam_gt.width, cam_gt.height)
    med_eval = dict(params=[float(x) for x in med_params],
                    inner=ray_angle_deg(med_cam, cam_gt, args.inner_deg),
                    full=ray_angle_deg(med_cam, cam_gt, full_deg),
                    knots=r_theta_knots(med_cam, cam_gt, knots_deg))

    summary = dict(
        config=vars(args), gt=dict(type=type(cam_gt).__name__, fx=cam_gt.fx,
                                   full_deg=full_deg),
        frames=frames,
        per_frame=dict(
            inner=dict(median=float(np.median(inner_means)),
                       mean=float(inner_means.mean()),
                       min=float(inner_means.min()), max=float(inner_means.max())),
            full=dict(median=float(np.median(full_means)),
                      mean=float(full_means.mean()),
                      min=float(full_means.min()), max=float(full_means.max()))),
        median_intrinsics=med_eval)
    if args.floor:
        summary['floor_inner'] = family_floor(args.cam_id, cam_gt, args.inner_deg)
        summary['floor_full'] = family_floor(args.cam_id, cam_gt, full_deg)
        print(f'family floor ({args.cam_id}): inner {summary["floor_inner"]["mean"]:.3f}'
              f' deg, full {summary["floor_full"]["mean"]:.3f} deg')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(summary, open(args.out, 'w'), indent=1)
    print(f'\nper-frame inner: median {np.median(inner_means):.2f} '
          f'mean {inner_means.mean():.2f} [{inner_means.min():.2f}..{inner_means.max():.2f}] deg')
    print(f'per-frame full:  median {np.median(full_means):.2f} '
          f'mean {full_means.mean():.2f} [{full_means.min():.2f}..{full_means.max():.2f}] deg')
    print(f'median-intrinsics: inner {med_eval["inner"]["mean"]:.2f} deg, '
          f'full {med_eval["full"]["mean"]:.2f} deg')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
