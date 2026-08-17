"""Replica version of the parallax-gate study (cross-domain check of the 0.08 rad gate).

Same protocol as the real-data study (`gate_s*.json` / real_selfcalib_scan.py):
rig t30/f55, candidate camera = DS intrinsics with fx,fy scaled by f_rel
(GT at f_rel = 1), channels = intra-rig trans residual (/pred median depth and
/pred baseline) + rot residual. Replica bonus: GT trajectory + GT depth give a
ground-truth parallax angle to validate the GT-free predicted one.

Modes:
  --survey            one forward per (start, stride) cell, writes parallax table
  --start S --stride T --f_rels ...   fine f-scan for one window
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.fisheye_pose_experiments import (  # noqa: E402
    load_clip, make_rig_views, to_tensor, run_model, load_pi3x)
from tools.real_fisheye_run import cross_frame_consistency  # noqa: E402
from tools.rig_selfcalib_optimize import allpairs_consistency  # noqa: E402


def load_window(scene_dir, start, num, stride):
    idxs = list(range(start, start + num * stride, stride))
    imgs = np.stack([np.asarray(Image.open(os.path.join(scene_dir, 'results', f'frame{i:06d}.jpg')))
                     for i in idxs])
    traj = np.loadtxt(os.path.join(scene_dir, 'traj.txt')).reshape(-1, 4, 4)[idxs]
    intr = json.load(open(os.path.join(scene_dir, 'intrinsics_ds.json')))
    return idxs, imgs, traj, intr


def gt_parallax(scene_dir, idxs, traj):
    base = float(np.linalg.norm(np.diff(traj[:, :3, 3], axis=0), axis=-1).mean())
    d = np.asarray(Image.open(os.path.join(scene_dir, 'results', f'depth{idxs[0]:06d}.png')),
                   dtype=np.float64) / 6553.5
    med = float(np.median(d[d > 1e-3]))
    return base / max(med, 1e-9), base, med


def forward_stats(model, imgs, intr, device, rig_size=336, rig_fov=55.0, rig_tilt=30.0):
    views, E, _ = make_rig_views(imgs, intr, rig_size, rig_fov, rig_tilt)
    N, K = views.shape[:2]
    res = run_model(model, to_tensor(views.reshape(N * K, rig_size, rig_size, 3), device),
                    device, full=True)
    pv = res['camera_poses'].reshape(N, K, 4, 4)
    z = res['local_points'][..., 2].ravel()
    conf = 1 / (1 + np.exp(-res['conf'].ravel()))
    med = float(np.median(z[conf > 0.1]))
    base = float(np.linalg.norm(np.diff(pv[:, 0, :3, 3], axis=0), axis=-1).mean())
    rot, trans = allpairs_consistency(pv, E)
    ii, jj = np.triu_indices(K, k=1)
    rel = np.linalg.inv(pv[:, ii]) @ pv[:, jj]
    t_intra = float(np.linalg.norm(rel[..., :3, 3], axis=-1).mean())
    return dict(pred_base=base, med_depth=med, parallax=base / max(med, 1e-9),
                rot=rot, trans_over_base=trans,
                t_intra_over_depth=t_intra / max(med, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene_dir', default='data/replica_fisheye/room0')
    ap.add_argument('--num', type=int, default=10)
    ap.add_argument('--survey', action='store_true')
    ap.add_argument('--survey_starts', type=str, default='0,300,600,900,1200,1500,1800')
    ap.add_argument('--survey_strides', type=str, default='2,5,10,20')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--f_rels', type=str, default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model = load_pi3x(args.device, None, multimodal=False)

    if args.survey:
        rows = []
        for start in [int(x) for x in args.survey_starts.split(',')]:
            for stride in [int(x) for x in args.survey_strides.split(',')]:
                if start + args.num * stride > 2000:
                    continue
                idxs, imgs, traj, intr = load_window(args.scene_dir, start, args.num, stride)
                st = forward_stats(model, imgs, intr, args.device)
                gp, gb, gm = gt_parallax(args.scene_dir, idxs, traj)
                rows.append(dict(start=start, stride=stride, **st,
                                 gt_parallax=gp, gt_base=gb, gt_med_depth=gm))
                print(f'start {start:5d} stride {stride:3d}: pred_par {st["parallax"]:.4f} '
                      f'gt_par {gp:.4f}  trans {st["trans_over_base"]:.4f} rot {st["rot"]:.2f}',
                      flush=True)
                json.dump(rows, open(args.out, 'w'), indent=2)
        return

    idxs, imgs, traj, intr = load_window(args.scene_dir, args.start, args.num, args.stride)
    gp, gb, gm = gt_parallax(args.scene_dir, idxs, traj)
    rows = []
    for fr in [float(x) for x in args.f_rels.split(',')]:
        cand = dict(intr, fx=intr['fx'] * fr, fy=intr['fy'] * fr)
        st = forward_stats(model, imgs, cand, args.device)
        rows.append(dict(f_rel=fr, **st))
        print(f'f_rel={fr:.4f}  trans={st["trans_over_base"]:.4f}  '
              f't/depth={st["t_intra_over_depth"]:.5f}  rot={st["rot"]:.3f}', flush=True)
        json.dump(dict(config=vars(args), gt_parallax=gp, rows=rows),
                  open(args.out, 'w'), indent=2)
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
