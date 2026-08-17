"""COLMAP self-calibration baseline on a Replica DS-fisheye render (sim GT).

Mirror of tools/real_colmap_baseline.py for the simulated wide200 clip: pycolmap
SfM with OPENCV_FISHEYE on the same frames used by the sim rig self-calibration
(rig_selfcalib_optimize.py). Note the GT lens is Double-Sphere, which the
OPENCV_FISHEYE polynomial can only approximate (best-fit floor ~1.8 px over the
frame) — the reported angular error therefore includes COLMAP's model-mismatch
floor, unlike on the real (exactly equidistant) data.

Usage:
  python tools/replica_colmap_calib.py --out_dir outputs/fisheye_eval/colmap_wide200
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import OpenCVFisheyeCamera  # noqa: E402
from tools.rig_selfcalib_optimize import ds_unproject  # noqa: E402


def opencv_vs_ds_ang_deg(cam, gt_intr, size=512, step=8):
    """Mean/max ray angle between an OpenCV-fisheye camera and the DS GT model."""
    dg, vg = ds_unproject(gt_intr, size=size, step=step)
    u, v = np.meshgrid(np.arange(0, size, step, dtype=np.float64),
                       np.arange(0, size, step, dtype=np.float64))
    de = cam.unproject(u, v)
    cos = np.clip((de[vg] * dg[vg]).sum(-1), -1, 1)
    ang = np.degrees(np.arccos(cos))
    return float(ang.mean()), float(ang.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene_dir', default='data/replica_fisheye/room0_wide200')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=1000)
    ap.add_argument('--stride', type=int, default=100)
    ap.add_argument('--init_f', type=float, default=104.0,
                    help='default = best-fit equidistant f (122.5) * 0.85')
    ap.add_argument('--init_k1', type=float, default=0.05)
    ap.add_argument('--out_dir', default='outputs/fisheye_eval/colmap_wide200')
    args = ap.parse_args()

    import pycolmap

    os.makedirs(args.out_dir, exist_ok=True)
    ws = os.path.join(args.out_dir, 'ws')
    if os.path.exists(ws):
        shutil.rmtree(ws)
    img_dir = os.path.join(ws, 'images')
    os.makedirs(img_dir)

    gt_intr = json.load(open(os.path.join(args.scene_dir, 'intrinsics_ds.json')))
    idxs = list(range(args.start, args.end, args.stride))
    for i in idxs:
        name = f'frame{i:06d}.jpg'
        os.symlink(os.path.abspath(os.path.join(args.scene_dir, 'results', name)),
                   os.path.join(img_dir, name))
    print(f'{len(idxs)} frames [{idxs[0]}..{idxs[-1]}] stride {args.stride}')

    db = os.path.join(ws, 'database.db')
    t0 = time.time()
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = 'OPENCV_FISHEYE'
    reader_opts.camera_params = ','.join(map(str, [
        args.init_f, args.init_f, gt_intr['cx'], gt_intr['cy'], args.init_k1, 0, 0, 0]))
    pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader_opts)
    pycolmap.match_exhaustive(db)
    maps = pycolmap.incremental_mapping(db, img_dir, os.path.join(ws, 'sparse'))
    t_total = time.time() - t0
    if not maps:
        print('COLMAP FAILED: no reconstruction')
        json.dump(dict(config=vars(args), status='failed'),
                  open(os.path.join(args.out_dir, 'colmap_result.json'), 'w'), indent=2)
        return
    rec = max(maps.values(), key=lambda r: r.num_reg_images())
    params = list(map(float, list(rec.cameras.values())[0].params))
    fx, fy, cx, cy = params[:4]
    k = params[4:8]
    print(f'COLMAP: {rec.num_reg_images()}/{len(idxs)} registered, '
          f'{rec.num_points3D()} pts, {t_total:.0f}s')
    print(f'  fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f} k={np.round(k, 5)}')

    est = OpenCVFisheyeCamera(fx=fx, fy=fy, cx=cx, cy=cy, k=k, theta_max_deg=135,
                              width=gt_intr['width'], height=gt_intr['height'])
    ang_mean, ang_max = opencv_vs_ds_ang_deg(est, gt_intr)
    print(f'  model angular diff vs DS GT: {ang_mean:.3f} deg mean / {ang_max:.3f} max')

    json.dump(dict(config=vars(args), status='ok',
                   n_registered=rec.num_reg_images(), n_points=rec.num_points3D(),
                   runtime_s=round(t_total, 1),
                   camera=dict(model='OPENCV_FISHEYE', fx=fx, fy=fy, cx=cx, cy=cy, k=k),
                   ang_mean_deg=ang_mean, ang_max_deg=ang_max),
              open(os.path.join(args.out_dir, 'colmap_result.json'), 'w'), indent=2)
    print(f'saved -> {args.out_dir}/colmap_result.json')


if __name__ == '__main__':
    main()
