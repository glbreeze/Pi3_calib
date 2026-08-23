"""Pi3X VO on Oxford Spires sequences, evaluated against the TLS-registered GT
trajectory (processed/trajectory/hba-tum.txt, composed through cam-lidar-imu
extrinsics into a cam0->world TUM file, see tools/oxford_spires_prep.py).

Pipeline: cam0 fisheye JPEGs (processed/colmap/images.zip, flat dir, filename =
timestamp) -> undistort to a center pinhole using the official Kalibr equidistant
calibration (or a supplied intrinsics json, e.g. from self-calibration) ->
Pi3XVO sliding-window -> time-interpolated GT association -> Sim(3)-aligned
ATE / RPE / RRA / RTA.

Usage:
  python tools/oxford_spires_run.py \
      --img_dir /home/asus/datasets/oxford_spires/observatory_quarter_01/images/cam0 \
      --gt /home/asus/datasets/oxford_spires/observatory_quarter_01/trajectory/hba-tum_cam0.txt \
      --out_dir outputs/oxford_spires/observatory_quarter_01/vo_kalibr
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi3.pipe.pi3x_vo import Pi3XVO  # noqa: E402
from tools.fisheye_camera import OpenCVFisheyeCamera  # noqa: E402
from tools.fisheye_pose_experiments import undistort_images, load_pi3x  # noqa: E402
from tools.pose_metrics import evaluate, align_sim3  # noqa: E402
from tools.hilti_run import load_gt_tum, gt_at, save_plot  # noqa: E402
from tools.real_selfcalib_curve import RThetaCurveCamera  # noqa: E402

# Official Kalibr calibration (calibration/cam0.yaml, cam0). Kalibr "equidistant"
# == OpenCV fisheye: r = f * theta_d(theta). Corner incidence ~79-84 deg (< 90).
KALIBR_CAM0 = dict(
    fx=698.1692094914263, fy=698.5147584873237,
    cx=712.7646767255006, cy=560.5751284820508,
    k=(-0.04114225009462773, -0.002421765984053725,
       0.003400355152679783, -0.0018518822347983275),
    width=1440, height=1080, theta_max_deg=88.0, valid_radius=900.0)


def load_seq(img_dir, stride, max_frames):
    files = sorted(f for f in os.listdir(img_dir) if f.endswith('.jpg'))
    files = files[::stride]
    if max_frames:
        files = files[:max_frames]
    stamps = np.array([float(f[:-4]) for f in files])
    imgs = np.stack([np.asarray(Image.open(os.path.join(img_dir, f)).convert('RGB')) for f in files])
    return imgs, stamps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img_dir', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--max_frames', type=int, default=0)
    ap.add_argument('--intrinsics_json', default=None,
                    help='override calibration (OpenCVFisheyeCamera kwargs json); default Kalibr cam0')
    ap.add_argument('--curve_json', default=None,
                    help='real_selfcalib_curve.py output json; uses its est r(theta) curve directly '
                         '(RThetaCurveCamera), overrides --intrinsics_json')
    ap.add_argument('--undist_fov', type=float, default=68.0)
    ap.add_argument('--undist_size', type=int, default=504)
    ap.add_argument('--chunk_size', type=int, default=64)
    ap.add_argument('--overlap', type=int, default=16)
    ap.add_argument('--conf_thre', type=float, default=0.05)
    ap.add_argument('--inject', nargs='*', default=[], help="e.g. pose depth")
    ap.add_argument('--single_forward', action='store_true')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.curve_json:
        est = json.load(open(args.curve_json))['est']
        cam = RThetaCurveCamera(est['knots_deg'], est['r_est'],
                                 KALIBR_CAM0['cx'], KALIBR_CAM0['cy'],
                                 KALIBR_CAM0['theta_max_deg'], KALIBR_CAM0['valid_radius'],
                                 KALIBR_CAM0['width'], KALIBR_CAM0['height'])
    else:
        intr = json.load(open(args.intrinsics_json)) if args.intrinsics_json else KALIBR_CAM0
        cam = OpenCVFisheyeCamera(**intr)

    imgs, stamps = load_seq(args.img_dir, args.stride, args.max_frames)
    if args.start:
        imgs, stamps = imgs[args.start:], stamps[args.start:]
    if args.max_frames:
        imgs, stamps = imgs[:args.max_frames], stamps[:args.max_frames]
    print(f'{len(imgs)} frames @ {1.0 / np.diff(stamps).mean():.2f} Hz, '
          f'span {stamps[-1] - stamps[0]:.1f}s')

    und, pin = undistort_images(imgs, cam, args.undist_size, args.undist_fov)
    del imgs
    Image.fromarray(und[0]).save(os.path.join(args.out_dir, 'undist_sample0.jpg'))
    print(f'undistorted to {args.undist_size}px pinhole, hfov {args.undist_fov} (f={pin["fx"]:.1f})')

    model = load_pi3x(args.device, multimodal=bool(args.inject) or not args.single_forward)
    t = torch.from_numpy(und).float().permute(0, 3, 1, 2)[None].to(args.device) / 255.0
    if args.single_forward:
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=dtype):
            res = model(t, with_prior=False)
    else:
        vo = Pi3XVO(model)
        res = vo(t, chunk_size=args.chunk_size, overlap=args.overlap,
                 conf_thre=args.conf_thre, inject_condition=args.inject)
    pred = res['camera_poses'][0].float().cpu().numpy().astype(np.float64)
    del model, res, t
    torch.cuda.empty_cache()

    gt_t, gt_xyz, gt_q = load_gt_tum(args.gt)
    ok, gt_P = gt_at(stamps, gt_t, gt_xyz, gt_q)
    print(f'GT association: {ok.sum()}/{len(stamps)} frames inside GT time range')
    pred_ok = pred[ok]

    metrics = evaluate(pred_ok, gt_P)
    metrics['gt_path_len_m'] = float(np.linalg.norm(np.diff(gt_P[:, :3, 3], axis=0), axis=1).sum())
    print(json.dumps(metrics, indent=2))

    aligned, _ = align_sim3(pred_ok, gt_P)
    seq = os.path.basename(args.img_dir.rstrip('/'))
    save_plot(aligned, gt_P, os.path.join(args.out_dir, 'traj_vs_gt.png'),
              f'{seq} | ATE {metrics["ATE_RMSE_m"]:.3f} m / {metrics["gt_path_len_m"]:.0f} m path')
    np.savez(os.path.join(args.out_dir, 'poses.npz'), pred=pred, stamps=stamps,
             gt=gt_P, gt_mask=ok)
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as fp:
        json.dump(dict(config=vars(args), metrics=metrics), fp, indent=2)
    print(f'saved -> {args.out_dir}')


if __name__ == '__main__':
    main()
