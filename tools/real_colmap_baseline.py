"""COLMAP self-calibration baseline on the real Insta360 fisheye clip.

Runs pycolmap SfM (SIFT + exhaustive matching + incremental mapping with
intrinsics refinement) on the same frames used by our rig self-calibration,
camera model OPENCV_FISHEYE (which CONTAINS the exact GT: r = f*theta, k = 0
— maximally favorable to COLMAP). The valid-disk mask suppresses features on
the black border/disk edge. Accuracy is reported in the same curve metrics as
ours: per-knot r(theta) error + mean model angular diff vs the factory camera.

Usage:
  python tools/real_colmap_baseline.py --start 0 --num 10 --stride 60 \
      --out_dir outputs/real_fisheye/colmap_10f
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_camera import OpenCVFisheyeCamera, load_insta360_camera  # noqa: E402
from tools.real_fisheye_run import list_frames  # noqa: E402
from tools.real_selfcalib import model_angular_diff_deg  # noqa: E402
from tools.real_selfcalib_curve import gt_r_of_th  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='/home/asus/datasets/'
                    'insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num', type=int, default=10)
    ap.add_argument('--stride', type=int, default=60)
    ap.add_argument('--init_f', type=float, default=None,
                    help='initial focal guess (default: COLMAP default ~1.2*width)')
    ap.add_argument('--init_k1', type=float, default=0.0)
    ap.add_argument('--init_k2', type=float, default=0.0)
    ap.add_argument('--preset', choices=['default', 'relaxed', 'relaxed_matcher'], default='default',
                    help='relaxed: loosen mapper init/gating thresholds for few-frame; '
                         'relaxed_matcher: + guided matching, affine SIFT, DSP')
    ap.add_argument('--fix_intrinsics', action='store_true',
                    help='freeze intrinsics at the init values (no BA refinement) — '
                         'pseudo-GT trajectory mode, init with --init_f = factory f')
    ap.add_argument('--knots_deg', type=str, default='16,32,48,64')
    ap.add_argument('--gt_json', default=None,
                    help='reference calibration as OpenCVFisheyeCamera kwargs json; '
                         'default = insta360 factory manifest')
    ap.add_argument('--img_dir', default=None,
                    help='direct frame directory (png/jpg), overrides data_dir/images; '
                         'mask synthesized from the valid disk (no masks/ dir needed)')
    ap.add_argument('--out_dir', default='outputs/real_fisheye/colmap_10f')
    args = ap.parse_args()

    import pycolmap

    os.makedirs(args.out_dir, exist_ok=True)
    ws = os.path.join(args.out_dir, 'ws')
    if os.path.exists(ws):
        shutil.rmtree(ws)
    img_dir = os.path.join(ws, 'images')
    os.makedirs(img_dir)
    mask_dir = os.path.join(ws, 'masks')
    os.makedirs(mask_dir)

    if args.gt_json:
        cam_gt = OpenCVFisheyeCamera(**json.load(open(args.gt_json)))
    else:
        cam_gt, _ = load_insta360_camera(args.data_dir)
    if args.img_dir:
        files = sorted(f for f in os.listdir(args.img_dir) if f.endswith(('.png', '.jpg')))
        idxs = list(range(args.start,
                          min(args.start + args.num * args.stride, len(files)), args.stride))
        paths = [os.path.join(args.img_dir, files[i]) for i in idxs]
    else:
        idxs, paths = list_frames(args.data_dir, args.start, args.num, args.stride)
    print(f'{len(idxs)} frames [{idxs[0]}..{idxs[-1]}] stride {args.stride}')

    # eroded valid-disk mask (kill features on the black border AND the disk edge circle)
    yy, xx = np.mgrid[:cam_gt.height, :cam_gt.width]
    rr = np.hypot(xx - cam_gt.cx, yy - cam_gt.cy)
    disk = rr <= cam_gt.valid_radius - 8
    mask_png = os.path.join(args.data_dir, 'masks', 'valid_disk.png')
    if os.path.exists(mask_png) and not args.img_dir:
        m = np.asarray(Image.open(mask_png))
        if m.ndim == 3:
            m = m[..., 0]
        disk &= m > 127
    mask = disk.astype(np.uint8) * 255
    for p in paths:
        name = os.path.basename(p)
        os.symlink(os.path.abspath(p), os.path.join(img_dir, name))
        Image.fromarray(mask).save(os.path.join(mask_dir, name + '.png'))

    db = os.path.join(ws, 'database.db')
    t0 = time.time()
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = 'OPENCV_FISHEYE'
    reader_opts.mask_path = mask_dir
    if args.init_f:
        reader_opts.camera_params = ','.join(map(str, [
            args.init_f, args.init_f, cam_gt.cx, cam_gt.cy,
            args.init_k1, args.init_k2, 0, 0]))
    ext_opts = pycolmap.FeatureExtractionOptions()
    match_opts = pycolmap.FeatureMatchingOptions()
    pipe_opts = pycolmap.IncrementalPipelineOptions()
    if args.fix_intrinsics:
        pipe_opts.ba_refine_focal_length = False
        pipe_opts.ba_refine_principal_point = False
        pipe_opts.ba_refine_extra_params = False
    if args.preset in ('relaxed', 'relaxed_matcher'):
        m = pipe_opts.mapper
        m.init_min_tri_angle = 4.0
        m.init_min_num_inliers = 50
        m.init_max_forward_motion = 0.99
        m.abs_pose_min_num_inliers = 15
        pipe_opts.min_model_size = 2
        pipe_opts.min_num_matches = 10
    if args.preset == 'relaxed_matcher':
        ext_opts.sift.estimate_affine_shape = True
        ext_opts.sift.domain_size_pooling = True
        match_opts.guided_matching = True
    pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader_opts, extraction_options=ext_opts)
    pycolmap.match_exhaustive(db, matching_options=match_opts)
    t_match = time.time() - t0

    maps = pycolmap.incremental_mapping(db, img_dir, os.path.join(ws, 'sparse'),
                                        options=pipe_opts)
    t_total = time.time() - t0
    if not maps:
        print('COLMAP FAILED: no reconstruction')
        json.dump(dict(config=vars(args), status='failed'),
                  open(os.path.join(args.out_dir, 'colmap_result.json'), 'w'), indent=2)
        return
    # largest model
    rec = max(maps.values(), key=lambda r: r.num_reg_images())
    cam = list(rec.cameras.values())[0]
    params = list(map(float, cam.params))
    fx, fy, cx, cy = params[:4]
    k = params[4:8]
    print(f'\nCOLMAP: registered {rec.num_reg_images()}/{len(idxs)} images, '
          f'{rec.num_points3D()} 3D pts, {t_total:.0f}s (match {t_match:.0f}s)')
    print(f'  fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f} k={np.round(k, 5)}')
    print(f'  GT:  f={cam_gt.fx:.2f} cx={cam_gt.cx} k={np.round(np.asarray(getattr(cam_gt, "k", [0.]*4)), 5)}')

    # export cam->world poses (matched back to frame indices) + sparse points,
    # so this reconstruction can serve as a pseudo-GT trajectory for downstream eval
    name2idx = {os.path.basename(p): i for p, i in zip(paths, idxs)}
    reg_idx, poses = [], []
    for img in rec.images.values():
        if img.name not in name2idx:
            continue
        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        M = np.eye(4)
        M[:3, :] = cfw.matrix()
        reg_idx.append(name2idx[img.name])
        poses.append(np.linalg.inv(M))
    order = np.argsort(reg_idx)
    pts3d = np.array([p.xyz for p in rec.points3D.values()]) if rec.num_points3D() \
        else np.zeros((0, 3))
    np.savez(os.path.join(args.out_dir, 'poses.npz'),
             poses=np.array(poses)[order], idxs=np.array(reg_idx)[order], points3d=pts3d)

    est = OpenCVFisheyeCamera(fx=fx, fy=fy, cx=cx, cy=cy, k=k,
                              theta_max_deg=np.degrees(cam_gt.theta_max),
                              valid_radius=cam_gt.valid_radius,
                              width=cam_gt.width, height=cam_gt.height)
    ang = model_angular_diff_deg(est, cam_gt)
    th = np.radians([float(x) for x in args.knots_deg.split(',')])
    thd = th * (1 + k[0] * th ** 2 + k[1] * th ** 4 + k[2] * th ** 6 + k[3] * th ** 8)
    r_est = 0.5 * (fx + fy) * thd
    r_gt = gt_r_of_th(cam_gt, th)
    print(f'  r(theta) at {args.knots_deg} deg: est {np.round(r_est, 1)} vs GT {np.round(r_gt, 1)} '
          f'(err {np.round(r_est - r_gt, 1)} px, rmse {np.sqrt(((r_est - r_gt) ** 2).mean()):.1f})')
    print(f'  model angular diff vs GT: {ang[0]:.3f} deg mean / {ang[1]:.3f} max')

    json.dump(dict(config=vars(args), status='ok',
                   n_registered=rec.num_reg_images(), n_points=rec.num_points3D(),
                   runtime_s=round(t_total, 1),
                   camera=dict(model='OPENCV_FISHEYE', fx=fx, fy=fy, cx=cx, cy=cy, k=k),
                   r_est=list(map(float, r_est)), r_gt=list(map(float, r_gt)),
                   r_rmse_px=float(np.sqrt(((r_est - r_gt) ** 2).mean())),
                   ang_mean_deg=ang[0], ang_max_deg=ang[1]),
              open(os.path.join(args.out_dir, 'colmap_result.json'), 'w'), indent=2)
    print(f'saved -> {args.out_dir}/colmap_result.json')


if __name__ == '__main__':
    main()
