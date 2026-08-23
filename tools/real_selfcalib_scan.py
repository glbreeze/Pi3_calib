"""1D focal-length sensitivity scan of the rig-consistency loss on REAL data.

Purpose: diagnose why joint self-calib converges to f ~ +15% off the (exactly
known) factory intrinsics. For each candidate f (k1=k2=0) we record the loss
components under several normalizations plus the suspected confounder — the
black-border fraction of the generated rig views, which shrinks as f grows.

Usage:
  python tools/real_selfcalib_scan.py --rig_tilt 55 --rig_fov 100 \
      --out outputs/real_fisheye/selfcalib_scan/scan_t55f100.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import load_insta360_camera  # noqa: E402
from tools.fisheye_pose_experiments import (  # noqa: E402
    make_rig_views, to_tensor, run_model, load_pi3x)
from tools.real_fisheye_run import (  # noqa: E402
    cross_frame_consistency, list_frames, load_images)
from tools.real_selfcalib import make_cam, model_angular_diff_deg  # noqa: E402
from tools.rig_selfcalib_optimize import allpairs_consistency  # noqa: E402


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
    ap.add_argument('--f_rels', type=str, default='0.85,0.90,0.95,1.00,1.05,1.10,1.15,1.20,1.25,1.30')
    ap.add_argument('--supersample', type=int, default=1,
                    help='anti-alias the rig-view remap: render at Nx then INTER_AREA down')
    ap.add_argument('--out', default='outputs/real_fisheye/selfcalib_scan/scan.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pi3x_ckpt', default=None)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cam_gt, _ = load_insta360_camera(args.data_dir)
    idxs, paths = list_frames(args.data_dir, args.start, args.num, args.stride)
    imgs_full = load_images(paths)
    model = load_pi3x(args.device, args.pi3x_ckpt, multimodal=False)
    print(f'{len(idxs)} frames, rig tilt {args.rig_tilt} fov {args.rig_fov}, '
          f'factory f={cam_gt.fx:.2f}', flush=True)

    rows = []
    for fr in [float(x) for x in args.f_rels.split(',')]:
        cam = make_cam(cam_gt.fx * fr, 0.0, 0.0, cam_gt)
        views, E, _ = make_rig_views(imgs_full, cam, args.rig_size, args.rig_fov, args.rig_tilt,
                                     supersample=args.supersample)
        N, K = views.shape[:2]
        black = [float((views[:, k].sum(-1) == 0).mean()) for k in range(K)]
        res = run_model(model, to_tensor(views.reshape(N * K, args.rig_size, args.rig_size, 3),
                                        args.device), args.device, full=True)
        pv = res['camera_poses'].reshape(N, K, 4, 4)
        # motion-free scene-scale normalizer: median predicted depth (conf-gated)
        z = res['local_points'][..., 2].ravel()
        conf = 1 / (1 + np.exp(-res['conf'].ravel()))
        med_depth = float(np.median(z[conf > 0.1]))
        rot, trans = allpairs_consistency(pv, E)
        xrot, xtrans, xtrans_pair, _, _ = cross_frame_consistency(pv, E)

        # alternative normalizations of the intra-rig translation residual
        ii, jj = np.triu_indices(K, k=1)
        rel = np.linalg.inv(pv[:, ii]) @ pv[:, jj]
        t_intra = float(np.linalg.norm(rel[..., :3, 3], axis=-1).mean())
        centers = pv[:, 0, :3, 3]
        extent = float(np.linalg.norm(centers - centers.mean(0), axis=-1).max())
        base = float(np.linalg.norm(np.diff(centers, axis=0), axis=-1).mean())
        ang = model_angular_diff_deg(cam, cam_gt)
        rows.append(dict(f_rel=fr, f=cam.fx, model_err_deg=ang[0],
                         rot=rot, trans_over_base=trans,
                         cross_rot=xrot, cross_trans_over_base=xtrans,
                         cross_trans_over_pair=xtrans_pair,
                         t_intra_raw=t_intra, trans_over_extent=t_intra / max(extent, 1e-9),
                         med_depth=med_depth,
                         t_intra_over_depth=t_intra / max(med_depth, 1e-9),
                         pred_base=base, pred_extent=extent,
                         black_frac=black,
                         loss=trans + 0.05 * rot))
        print(f'f_rel={fr:.4f} (err {ang[0]:5.2f} deg)  rot={rot:.3f}  '
              f't/base={trans:.4f}  xrot={xrot:.3f}  xt/base={xtrans:.4f}  '
              f'xt/pair={xtrans_pair:.4f}  t/depth={t_intra / max(med_depth, 1e-9):.5f}  '
              f'base={base:.3f}  depth={med_depth:.3f}', flush=True)
        with open(args.out, 'w') as fp:
            json.dump(dict(config=vars(args), rows=rows), fp, indent=2)

    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
