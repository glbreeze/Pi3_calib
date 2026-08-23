"""|det J| kill-test for the aliasing hypothesis behind the self-calib loss ripple.

The rig views are built by cv2.remap(INTER_LINEAR) with maps (u,v) = project(R_k d_view)
(see make_rig_views). J = d(u,v)/d(x_out,y_out) is the fisheye->view sampling Jacobian:
|det J| > 1 means one output pixel integrates >1 fisheye pixels (minification) and
bilinear undersamples -> aliasing -> phase-dependent ripple as intrinsics move the map.
If |det J| <= 1 everywhere, the aliasing theory is dead and prefiltering is pointless.

Computes finite-difference J over each rig view for the two configs the ripple was
observed on (real Insta360 equidistant, Replica double-sphere), reports stats and
saves heatmaps.

Usage: python tools/warp_jacobian_check.py [--out_dir outputs/warp_jacobian]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import make_camera, load_insta360_camera  # noqa: E402
from tools.fisheye_pose_experiments import rig_rotations  # noqa: E402


def rig_maps(cam, view_size, view_fov_deg, tilt_deg):
    """Same map construction as make_rig_views: list of (u, v, valid) per rig view."""
    f = (view_size / 2) / np.tan(np.radians(view_fov_deg) / 2)
    c = (view_size - 1) / 2
    uu, vv = np.meshgrid(np.arange(view_size), np.arange(view_size))
    d_view = np.stack([(uu - c) / f, (vv - c) / f, np.ones_like(uu, dtype=np.float64)], axis=-1)
    d_view /= np.linalg.norm(d_view, axis=-1, keepdims=True)
    out = []
    for R in rig_rotations(tilt_deg):
        u, v, valid = cam.project(d_view @ R.T)
        out.append((u, v, np.asarray(valid, bool) & np.isfinite(u) & np.isfinite(v)))
    return out


def jacobian_fields(u, v, valid):
    """Central-difference J per pixel -> (|det J|, sigma_max, sigma_min, valid)."""
    du_x, du_y = np.gradient(u, axis=1), np.gradient(u, axis=0)
    dv_x, dv_y = np.gradient(v, axis=1), np.gradient(v, axis=0)
    det = np.abs(du_x * dv_y - du_y * dv_x)
    # singular values of [[du_x, du_y], [dv_x, dv_y]] via closed form
    a = du_x * du_x + du_y * du_y + dv_x * dv_x + dv_y * dv_y
    b = np.sqrt(np.clip((du_x * du_x + du_y * du_y - dv_x * dv_x - dv_y * dv_y) ** 2
                        + 4 * (du_x * dv_x + du_y * dv_y) ** 2, 0, None))
    s_max = np.sqrt(np.clip((a + b) / 2, 0, None))
    s_min = np.sqrt(np.clip((a - b) / 2, 0, None))
    # gradient across the valid/invalid border is garbage: shrink mask by 1 px
    vs = valid.copy()
    vs[1:] &= valid[:-1]; vs[:-1] &= valid[1:]
    vs[:, 1:] &= valid[:, :-1]; vs[:, :-1] &= valid[:, 1:]
    return det, s_max, s_min, vs


def stats(x, m):
    x = x[m]
    return dict(min=float(x.min()), median=float(np.median(x)), max=float(x.max()),
                frac_gt1=float((x > 1).mean()), frac_gt2=float((x > 2).mean()),
                frac_gt4=float((x > 4).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--insta_dir', default='/home/asus/datasets/'
                    'insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1')
    ap.add_argument('--replica_intr', default='data/replica_fisheye/room0_wide200/intrinsics_ds.json')
    ap.add_argument('--rig_size', type=int, default=336)
    ap.add_argument('--rig_fov', type=float, default=100.0)
    ap.add_argument('--out_dir', default='outputs/warp_jacobian')
    args = ap.parse_args()

    configs = []
    if os.path.isdir(args.insta_dir):
        cam, _ = load_insta360_camera(args.insta_dir)
        configs.append(('insta360_equidistant', cam, 55.0))
    if os.path.isfile(args.replica_intr):
        configs.append(('replica_ds', make_camera(json.load(open(args.replica_intr))), 60.0))

    os.makedirs(args.out_dir, exist_ok=True)
    view_names = ['center', 'y+tilt', 'y-tilt', 'x+tilt', 'x-tilt']
    report = {}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for name, cam, tilt in configs:
        maps = rig_maps(cam, args.rig_size, args.rig_fov, tilt)
        fig, axes = plt.subplots(2, len(maps), figsize=(4 * len(maps), 7.5))
        rep = {}
        for k, (u, v, valid) in enumerate(maps):
            det, s_max, _, vs = jacobian_fields(u, v, valid)
            rep[view_names[k]] = dict(det=stats(det, vs), sigma_max=stats(s_max, vs))
            for row, (field, label) in enumerate([(det, '|det J|'), (s_max, 'sigma_max')]):
                ax = axes[row, k]
                shown = np.where(vs, field, np.nan)
                im = ax.imshow(shown, vmin=0, vmax=max(4, np.nanmax(shown)), cmap='magma')
                ax.contour(vs & (field > 1), levels=[0.5], colors='cyan', linewidths=0.8)
                ax.set_title(f'{view_names[k]} {label}\nmed={np.median(field[vs]):.2f} '
                             f'>1: {(field[vs] > 1).mean() * 100:.0f}%', fontsize=9)
                ax.axis('off')
                fig.colorbar(im, ax=ax, shrink=0.7)
        fig.suptitle(f'{name}: fisheye->rig-view sampling Jacobian '
                     f'(view {args.rig_size}px / {args.rig_fov:.0f}deg FOV, tilt {tilt:.0f}deg). '
                     'cyan contour = aliasing threshold (>1)', fontsize=11)
        fig.tight_layout()
        png = os.path.join(args.out_dir, f'{name}_jacobian.png')
        fig.savefig(png, dpi=110)
        plt.close(fig)
        report[name] = rep
        print(f'[{name}] -> {png}')
        for vn, r in rep.items():
            print(f"  {vn:8s} |detJ| med={r['det']['median']:.2f} max={r['det']['max']:.2f} "
                  f">1: {r['det']['frac_gt1']*100:5.1f}%  >4: {r['det']['frac_gt4']*100:5.1f}%   "
                  f"s_max med={r['sigma_max']['median']:.2f} >1: {r['sigma_max']['frac_gt1']*100:5.1f}%")

    with open(os.path.join(args.out_dir, 'report.json'), 'w') as fh:
        json.dump(dict(rig_size=args.rig_size, rig_fov=args.rig_fov, configs=report), fh, indent=2)
    print('report ->', os.path.join(args.out_dir, 'report.json'))


if __name__ == '__main__':
    main()
