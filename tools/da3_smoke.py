"""Smoke test: does the rig-consistency calibration signal exist under Depth Anything 3?

Backbone-generalization check for the paper (is the signal Pi3X-specific?).
Loads DA3 (da3-large), renders the standard t30/f55 rig views of the X5 clip0
frames at GT and at scaled intrinsics (1D focal scan), and computes the same
allpairs rig-consistency channels (rot deg / trans ratio) used everywhere else.

Pass criteria: (1) rot/trans floor at GT within a small factor of Pi3X's;
(2) both channels form a bowl over the f-scan with the bottom near GT.

DA3's `extrinsics` are world-to-camera; the adapter inverts to cam-to-world and
verifies the choice by picking the convention with the lower rot floor at GT.

Usage (pi3x env):
  python tools/da3_smoke.py --out outputs/backbone_da3/smoke_x5.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import OpenCVFisheyeCamera, load_insta360_camera  # noqa: E402
from tools.fisheye_pose_experiments import make_rig_views  # noqa: E402
from tools.real_fisheye_run import list_frames, load_images  # noqa: E402
from tools.rig_selfcalib_optimize import allpairs_consistency  # noqa: E402


def scaled_cam(ref, f_rel):
    return OpenCVFisheyeCamera(fx=ref.fx * f_rel, fy=ref.fy * f_rel, cx=ref.cx,
                               cy=ref.cy, k=(0, 0, 0, 0),
                               theta_max_deg=np.degrees(ref.theta_max),
                               valid_radius=ref.valid_radius,
                               width=ref.width, height=ref.height)


def da3_poses(model, views, process_res, invert):
    """views: (N, K, s, s, 3) uint8 -> (N, K, 4, 4) cam-to-world poses."""
    N, K = views.shape[:2]
    imgs = [views.reshape(N * K, *views.shape[2:])[i] for i in range(N * K)]
    pred = model.inference(imgs, process_res=process_res,
                           ref_view_strategy='first')
    ex = np.asarray(pred.extrinsics, dtype=np.float64)  # (N*K, 3, 4) w2c affine
    if ex.shape[-2] == 3:  # homogenize (docstring says 4x4, reality is 3x4)
        bottom = np.tile(np.array([[0.0, 0.0, 0.0, 1.0]]), (ex.shape[0], 1, 1))
        ex = np.concatenate([ex, bottom], axis=1)
    if invert:
        ex = np.linalg.inv(ex)
    return ex.reshape(N, K, 4, 4)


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
    ap.add_argument('--supersample', type=int, default=4)
    ap.add_argument('--process_res', type=int, default=336,
                    help='DA3 processing resolution (336 = native rig view size)')
    ap.add_argument('--model_id', default='depth-anything/da3-large')
    ap.add_argument('--f_rels', default='0.85,0.90,0.95,1.0,1.05,1.10,1.15')
    ap.add_argument('--out', default='outputs/backbone_da3/smoke_x5.json')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cam_gt, _ = load_insta360_camera(args.data_dir)
    idxs, paths = list_frames(args.data_dir, args.start, args.num, args.stride)
    imgs_full = load_images(paths)
    print(f'{len(idxs)} frames, rig t{args.rig_tilt:.0f}/f{args.rig_fov:.0f} '
          f'ss{args.supersample}, DA3 {args.model_id} @ {args.process_res}px')

    from depth_anything_3.api import DepthAnything3
    t0 = time.time()
    model = DepthAnything3.from_pretrained(args.model_id).to('cuda').eval()
    model.device = torch.device('cuda')
    print(f'model loaded in {time.time() - t0:.0f}s')

    # convention check at GT: pick w2c-vs-c2w by the lower rot floor
    views, E, _ = make_rig_views(imgs_full, cam_gt, args.rig_size, args.rig_fov,
                                 args.rig_tilt, supersample=args.supersample)
    floors = {}
    for name, inv in [('raw', False), ('inverted', True)]:
        pv = da3_poses(model, views, args.process_res, inv)
        rot, trans = allpairs_consistency(pv, E)
        floors[name] = dict(rot=rot, trans=trans)
        print(f'GT floor [{name:8s}]: rot {rot:7.3f} deg  trans {trans:.4f}')
    invert = floors['inverted']['rot'] < floors['raw']['rot']
    print(f'-> using {"inverted (w2c->c2w)" if invert else "raw"} convention')

    scan = []
    for f_rel in [float(x) for x in args.f_rels.split(',')]:
        cam = scaled_cam(cam_gt, f_rel)
        views, E, _ = make_rig_views(imgs_full, cam, args.rig_size, args.rig_fov,
                                     args.rig_tilt, supersample=args.supersample)
        t0 = time.time()
        pv = da3_poses(model, views, args.process_res, invert)
        rot, trans = allpairs_consistency(pv, E)
        scan.append(dict(f_rel=f_rel, rot=rot, trans=trans, time_s=time.time() - t0))
        print(f'f_rel {f_rel:.2f}: rot {rot:7.3f}  trans {trans:.4f}  '
              f'({scan[-1]["time_s"]:.1f}s)')

    json.dump(dict(config=vars(args), gt_floor=floors, invert=bool(invert),
                   scan=scan), open(args.out, 'w'), indent=2)
    bot_r = min(scan, key=lambda s: s['rot'])['f_rel']
    bot_t = min(scan, key=lambda s: s['trans'])['f_rel']
    print(f'\nbowl bottoms: rot @ f_rel {bot_r}, trans @ f_rel {bot_t} (GT = 1.0)')
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
