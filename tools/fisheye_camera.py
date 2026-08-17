"""Fisheye camera models (projection / unprojection) shared by the fisheye tools.

Two models are supported, both in the OpenCV camera frame (x right, y down, z forward):
  - Double-Sphere (`model: 'ds'`, keys fx, fy, cx, cy, xi, alpha) — used by the
    Replica renders (`tools/render_replica_fisheye.py`).
  - OpenCV fisheye / equidistant (`model: 'opencv_fisheye'`, keys fx, fy, cx, cy,
    k1..k4, optional theta_max_deg, valid_radius) — used by the real Insta360 X5
    bundle, whose images are already inverse-mapped to r = f*theta with D = 0.

`make_camera(dict)` dispatches on the 'model' key (default 'ds', so old DS
intrinsics json files keep working unchanged).
"""
import json
import os

import numpy as np


class DoubleSphereCamera:
    model = 'ds'

    def __init__(self, fx, fy, cx, cy, xi, alpha, width=None, height=None, **_):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.xi, self.alpha = xi, alpha
        self.width, self.height = width, height

    def project(self, dirs):
        """dirs (...,3) -> (u, v, valid). Directions need not be normalized."""
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        d1 = np.sqrt(x * x + y * y + z * z)
        zz = self.xi * d1 + z
        d2 = np.sqrt(x * x + y * y + zz * zz)
        denom = self.alpha * d2 + (1 - self.alpha) * zz
        valid = denom > 1e-6
        denom = np.where(valid, denom, 1.0)
        u = self.fx * x / denom + self.cx
        v = self.fy * y / denom + self.cy
        return u, v, valid

    def unproject(self, u, v):
        """Pixel grid -> unit directions (...,3). Closed form (Usenko et al.)."""
        mx = (u - self.cx) / self.fx
        my = (v - self.cy) / self.fy
        r2 = mx * mx + my * my
        if self.alpha > 0.5:  # outside model domain -> nan
            r2 = np.where(r2 <= 1.0 / (2 * self.alpha - 1), r2, np.nan)
        mz = (1 - self.alpha ** 2 * r2) / (
            self.alpha * np.sqrt(1 - (2 * self.alpha - 1) * r2) + 1 - self.alpha)
        scale = (mz * self.xi + np.sqrt(mz * mz + (1 - self.xi ** 2) * r2)) / (mz * mz + r2)
        d = np.stack([scale * mx, scale * my, scale * mz - self.xi], axis=-1)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


class OpenCVFisheyeCamera:
    """Equidistant model with the OpenCV odd-polynomial distortion: r = f * theta_d,
    theta_d = theta (1 + k1 th^2 + k2 th^4 + k3 th^6 + k4 th^8)."""
    model = 'opencv_fisheye'

    def __init__(self, fx, fy, cx, cy, k=(0.0, 0.0, 0.0, 0.0),
                 theta_max_deg=None, valid_radius=None, width=None, height=None, **_):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.k = np.asarray(k, dtype=np.float64)
        self.theta_max = np.radians(theta_max_deg) if theta_max_deg else np.pi
        self.valid_radius = valid_radius
        self.width, self.height = width, height

    def _theta_d(self, th):
        th2 = th * th
        return th * (1 + self.k[0] * th2 + self.k[1] * th2 ** 2
                     + self.k[2] * th2 ** 3 + self.k[3] * th2 ** 4)

    def project(self, dirs):
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        r_xy = np.sqrt(x * x + y * y)
        th = np.arctan2(r_xy, z)                      # handles theta > 90 deg
        scale = np.where(r_xy > 1e-12, self._theta_d(th) / np.maximum(r_xy, 1e-12), 0.0)
        u = self.fx * x * scale + self.cx
        v = self.fy * y * scale + self.cy
        valid = th <= self.theta_max
        if self.valid_radius is not None:
            rr = np.sqrt((u - self.cx) ** 2 + (v - self.cy) ** 2)
            valid = valid & (rr <= self.valid_radius)
        return u, v, valid

    def unproject(self, u, v):
        """Pixel grid -> unit directions (...,3). Exact for k = 0; Newton-refined otherwise."""
        x = (u - self.cx) / self.fx
        y = (v - self.cy) / self.fy
        r = np.sqrt(x * x + y * y)
        th = r.copy()
        if np.any(self.k != 0):
            for _ in range(10):
                th2 = th * th
                f = th * (1 + self.k[0] * th2 + self.k[1] * th2 ** 2
                          + self.k[2] * th2 ** 3 + self.k[3] * th2 ** 4) - r
                df = (1 + 3 * self.k[0] * th2 + 5 * self.k[1] * th2 ** 2
                      + 7 * self.k[2] * th2 ** 3 + 9 * self.k[3] * th2 ** 4)
                th = th - f / np.maximum(df, 1e-9)
        s = np.where(r > 1e-12, np.sin(th) / np.maximum(r, 1e-12), 1.0)
        return np.stack([x * s, y * s, np.cos(th)], axis=-1)


class StereographicCamera:
    """r = 2 f tan(theta/2), OpenCV camera frame."""
    model = 'stereographic'

    def __init__(self, f, cx, cy, theta_max_deg=None, valid_radius=None,
                 width=None, height=None, **_):
        self.fx = self.fy = self.f = f
        self.cx, self.cy = cx, cy
        self.theta_max = np.radians(theta_max_deg) if theta_max_deg else np.pi * 0.99
        self.valid_radius = valid_radius
        self.width, self.height = width, height

    def project(self, dirs):
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        r_xy = np.sqrt(x * x + y * y)
        th = np.arctan2(r_xy, z)
        r = 2 * self.f * np.tan(th / 2)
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
        th = 2 * np.arctan(r / (2 * self.f))
        s = np.where(r > 1e-12, np.sin(th) / np.maximum(r, 1e-12), 1.0)
        return np.stack([x * s, y * s, np.cos(th)], axis=-1)

    def r_of_theta(self, th):
        return 2 * self.f * np.tan(th / 2)

    def theta_of_r(self, r):
        return 2 * np.arctan(r / (2 * self.f))


def make_camera(intr):
    """intr: dict (or camera object, passed through). Dispatches on intr['model']."""
    if hasattr(intr, 'project'):
        return intr
    model = intr.get('model', 'ds')
    if model in ('ds', 'double_sphere'):
        return DoubleSphereCamera(**intr)
    if model in ('opencv_fisheye', 'OPENCV_FISHEYE', 'equidistant'):
        return OpenCVFisheyeCamera(**intr)
    raise ValueError(f'unknown camera model: {model}')


def load_insta360_camera(data_dir):
    """Camera for the Insta360 X5 inverse-mapped bundle (calibration_manifest.json)."""
    man = json.load(open(os.path.join(data_dir, 'calibration_manifest.json')))
    t = man['target_camera']
    cam = OpenCVFisheyeCamera(
        fx=t['fx'], fy=t['fy'], cx=t['cx'], cy=t['cy'], k=t.get('k', (0, 0, 0, 0)),
        theta_max_deg=t.get('theta_max_degrees'), valid_radius=t.get('valid_disk_radius'),
        width=t['width'], height=t['height'])
    return cam, man
