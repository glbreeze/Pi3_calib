"""Generate the center-cropped datasets used by the DroidCalib baseline runs.

DroidCalib's mei/UCM implementation folds rays with theta > 90 deg and has no
invalid-region mask, so it needs (a) the black corners of the real fisheye
removed and (b) content restricted to theta < 90 deg. This script produces:

  outputs/droidcalib/crops/real_clip0_c1130   1130^2, no black pixels, content -> 89 deg
  outputs/droidcalib/crops/real_clip0_c810     810^2, content <= 64 deg (inner field)
  outputs/droidcalib/crops/real_purerot_c1130 pure-rotation clip, 1130^2
  outputs/droidcalib/crops/wide200_c312        312^2, content <= 90 deg (r(90)=221 px)

plus a `*_gt.json` GT camera per crop for tools/droidcalib_eval.py.
See docs/droidcalib_baseline.md.
"""
import glob
import json
import os

import cv2

REAL = '/home/asus/datasets/insta360-x5-front-all6534-opencv-fisheye-inverse-map-v1'
BASE = 'outputs/droidcalib/crops'


def crop_set(paths, out_dir, x0, side):
    os.makedirs(out_dir, exist_ok=True)
    for p in paths:
        im = cv2.imread(p)
        cv2.imwrite(os.path.join(out_dir, os.path.basename(p)),
                    im[x0:x0 + side, x0:x0 + side])
    return len(paths)


def main():
    man = json.load(open(os.path.join(REAL, 'calibration_manifest.json')))['target_camera']
    real_paths = sorted(glob.glob(os.path.join(REAL, 'images', '*.png')))
    clip0 = real_paths[0:600:2]          # our standard clip0 region, 300 frames
    purerot = real_paths[5395:5516]      # near-pure-rotation segment

    for side, tag in ((1130, 'c1130'), (810, 'c810')):
        x0 = int(round(man['cx'] - side / 2))
        n = crop_set(clip0, f'{BASE}/real_clip0_{tag}', x0, side)
        json.dump(dict(model='opencv_fisheye', fx=man['fx'], fy=man['fy'],
                       cx=man['cx'] - x0, cy=man['cy'] - x0, k=[0, 0, 0, 0],
                       width=side, height=side),
                  open(f'{BASE}/real_{tag}_gt.json', 'w'), indent=2)
        print(tag, n, 'frames, x0', x0)

    x0 = int(round(man['cx'] - 1130 / 2))
    print('purerot', crop_set(purerot, f'{BASE}/real_purerot_c1130', x0, 1130))

    w200 = sorted(glob.glob('data/replica_fisheye/room0_wide200/results/frame*.jpg'))[0:600:2]
    side, x0 = 312, 100  # inscribed square of the theta<=90 disk (r(90 deg)=221 px)
    crop_set(w200, f'{BASE}/wide200_c312', x0, side)
    json.dump(dict(model='double_sphere', fx=160.0, fy=160.0, cx=256.0 - x0,
                   cy=256.0 - x0, xi=0.3, alpha=0.57, width=side, height=side),
              open(f'{BASE}/wide200_c312_gt.json', 'w'), indent=2)
    print('wide200_c312 done')


if __name__ == '__main__':
    main()
