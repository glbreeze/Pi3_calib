"""Run DroidCalib (Hagemann et al., ICCV 2023) on our fisheye sequences.

DroidCalib = DROID-SLAM + self-calibrating BA; competitor baseline for our
feature-free self-calibration. Camera models: pinhole / focal / mei (UCM:
fx, fy, cx, cy, xi — no radial polynomial).

Run inside the `droidcalib` conda env (torch 2.5.1+cu124 + compiled
droid_backends/lietorch extensions), from the repo root:

  conda run -n droidcalib python tools/droidcalib_run.py \
      --imagedir data/replica_fisheye/room0_wide200/results --pattern 'frame*.jpg' \
      --start 0 --stride 2 --num 300 --camera_model mei \
      --out outputs/droidcalib/replica_wide200_clip0

Outputs <out>/result.npz (trajectory for every fed frame, keyframe tstamps,
intrinsics at original resolution) + <out>/summary.json.
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DC = os.path.join(ROOT, 'DroidCalib')
sys.path.insert(0, os.path.join(DC, 'droid_slam'))


def list_paths(imagedir, pattern, start, stride, num):
    paths = sorted(glob.glob(os.path.join(imagedir, pattern)))
    paths = paths[start::stride]
    if num is not None:
        paths = paths[:num]
    if not paths:
        raise SystemExit(f'no images match {imagedir}/{pattern}')
    return paths


def image_stream(paths, target_size, camera_model, init_intr=None):
    """Yield (t, image[1,3,h,w], intrinsics, size_factor) like DroidCalib's demo.

    init_intr: [fx, fy, cx, cy, xi] at ORIGINAL resolution, or None for the
    uninformed default fx=fy=(w+h)/2, pp = image center, xi = 0.
    """
    wd, ht = target_size
    for t, imfile in enumerate(paths):
        image = cv2.imread(imfile)
        h0, w0, _ = image.shape
        if init_intr is None:
            fx = fy = (w0 + h0) / 2.0
            cx, cy = w0 / 2.0, h0 / 2.0
            xi = 0.0
        else:
            fx, fy, cx, cy, xi = init_intr

        h1 = int(h0 * np.sqrt((ht * wd) / (h0 * w0)))
        w1 = int(w0 * np.sqrt((ht * wd) / (h0 * w0)))
        image = cv2.resize(image, (w1, h1))
        image = image[:h1 - h1 % 8, :w1 - w1 % 8]
        image = torch.as_tensor(image).permute(2, 0, 1)

        if camera_model in ('pinhole', 'focal'):
            intrinsics = torch.as_tensor([fx, fy, cx, cy], dtype=torch.float32)
        elif camera_model == 'mei':
            intrinsics = torch.as_tensor([fx, fy, cx, cy, xi], dtype=torch.float32)
        else:
            raise ValueError(camera_model)

        size_factor = [(image.shape[2] / w0), (image.shape[1] / h0)]
        # scale fx,cx / fy,cy only — xi (index 4) is dimensionless
        intrinsics[0:4:2] *= size_factor[0]
        intrinsics[1:4:2] *= size_factor[1]

        yield t, image[None], intrinsics, size_factor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--imagedir', required=True)
    ap.add_argument('--pattern', default='*.png')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--num', type=int, default=300)
    ap.add_argument('--camera_model', default='mei')
    ap.add_argument('--init_f', type=float, default=None,
                    help='informed init focal at original resolution (else uninformed)')
    ap.add_argument('--init_cx', type=float, default=None)
    ap.add_argument('--init_cy', type=float, default=None)
    ap.add_argument('--init_xi', type=float, default=0.0)
    ap.add_argument('--no_opt_intr', action='store_true')
    ap.add_argument('--out', required=True)
    ap.add_argument('--weights', default=os.path.join(DC, 'droidcalib.pth'))
    ap.add_argument('--image_size_target', type=int, nargs=2, default=[517, 384])
    ap.add_argument('--buffer', type=int, default=1024)
    ap.add_argument('--beta', type=float, default=0.3)
    ap.add_argument('--filter_thresh', type=float, default=2.4)
    ap.add_argument('--warmup', type=int, default=8)
    ap.add_argument('--keyframe_thresh', type=float, default=4.0)
    ap.add_argument('--frontend_thresh', type=float, default=16.0)
    ap.add_argument('--frontend_window', type=int, default=25)
    ap.add_argument('--frontend_radius', type=int, default=2)
    ap.add_argument('--frontend_nms', type=int, default=1)
    ap.add_argument('--backend_thresh', type=float, default=22.0)
    ap.add_argument('--backend_radius', type=int, default=2)
    ap.add_argument('--backend_nms', type=int, default=3)
    args = ap.parse_args()
    args.opt_intr = not args.no_opt_intr
    args.stereo = False
    args.upsample = False
    args.disable_vis = True

    try:
        torch.multiprocessing.set_start_method('spawn')
    except RuntimeError:
        pass

    from droid import Droid  # noqa: E402  (needs droid_backends compiled)

    paths = list_paths(args.imagedir, args.pattern, args.start, args.stride, args.num)
    init_intr = None
    if args.init_f is not None:
        im0 = cv2.imread(paths[0])
        h0, w0 = im0.shape[:2]
        init_intr = [args.init_f, args.init_f,
                     args.init_cx if args.init_cx is not None else w0 / 2.0,
                     args.init_cy if args.init_cy is not None else h0 / 2.0,
                     args.init_xi]
    print(f'{len(paths)} frames [{os.path.basename(paths[0])} .. '
          f'{os.path.basename(paths[-1])}], model={args.camera_model}, '
          f'opt_intr={args.opt_intr}, init={init_intr or "uninformed"}')

    droid = None
    t_start = time.time()
    sf = None
    for (t, image, intrinsics, sf) in image_stream(
            paths, args.image_size_target, args.camera_model, init_intr):
        if droid is None:
            args.image_size = [image.shape[2], image.shape[3]]
            droid = Droid(args)
        droid.track(t, image, intrinsics=intrinsics)

    n_key = droid.video.counter.value
    key_tstamps = droid.video.tstamp[:n_key].cpu().numpy().copy()

    traj_est, intr_est = droid.terminate(image_stream(
        paths, args.image_size_target, args.camera_model, init_intr))
    runtime = time.time() - t_start

    # back to original resolution (xi is dimensionless, untouched)
    intr_orig = intr_est.copy()
    intr_orig[0:4:2] /= sf[0]
    intr_orig[1:4:2] /= sf[1]

    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, 'result.npz'),
             traj_est=traj_est,               # (n_frames, 7) tx ty tz qx qy qz qw, cam->world
             intr_proc=intr_est,              # at processed resolution
             intr_orig=intr_orig,             # at original resolution
             key_tstamps=key_tstamps,
             frame_paths=np.array(paths),
             size_factor=np.array(sf))
    summary = dict(
        imagedir=args.imagedir, pattern=args.pattern, start=args.start,
        stride=args.stride, num=len(paths), camera_model=args.camera_model,
        opt_intr=args.opt_intr, init_intr=init_intr,
        intr_orig=[float(x) for x in intr_orig],
        n_keyframes=int(n_key), runtime_s=round(runtime, 1))
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
