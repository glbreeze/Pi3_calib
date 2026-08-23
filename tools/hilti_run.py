"""Pi3X VO on Hilti-Trimble 2026 sequences, evaluated against the LiDAR GT trajectory.

Pipeline: cam0 fisheye JPEGs (tools/hilti_extract_bag.py output) -> undistort to a
center pinhole using the official Kalibr KB4 calibration (or a supplied intrinsics
json, e.g. from self-calibration) -> Pi3XVO sliding-window -> time-interpolated GT
association -> Sim(3)-aligned ATE / RPE / RRA / RTA.

Usage:
  python tools/hilti_run.py \
      --seq_dir /home/asus/datasets/hilti_trimble_2026/extracted/floor_6_2025-07-07_run_1 \
      --gt /home/asus/datasets/hilti_trimble_2026/groundtruth/floor_6_2025-07-07_run_1.txt \
      --stride 3 --out_dir outputs/hilti/floor6_run1_kalibr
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

# Official Kalibr calibration (camera_calibration/kalibr_imucam_chain.yaml, cam0).
# Kalibr "equidistant" == OpenCV fisheye: r = f * theta_d(theta).
KALIBR_CAM0 = dict(
    fx=465.3015482593691, fy=465.32303798346413,
    cx=730.0455886686005, cy=720.1427007671206,
    k=(0.025800718903376804, -0.010909240777406872,
       -0.0016899537986031076, 0.00014766801645260894),
    width=1472, height=1440,
    # image circle measured on the data (intensity falls off at r ~ 760-800 px)
    theta_max_deg=100.0, valid_radius=780.0)


def load_seq(seq_dir, cam_name, stride, max_frames):
    ts_path = os.path.join(seq_dir, f'{cam_name}_timestamps.txt')
    entries = [line.split() for line in open(ts_path)]
    entries = entries[::stride]
    if max_frames:
        entries = entries[:max_frames]
    stamps = np.array([float(t) for _, t in entries])
    imgs = np.stack([np.asarray(Image.open(os.path.join(seq_dir, cam_name, n)).convert('RGB'))
                     for n, _ in entries])
    return imgs, stamps


def load_gt_tum(path):
    d = np.loadtxt(path)
    return d[:, 0], d[:, 1:4], d[:, 4:8]  # t, xyz, qxyzw


def slerp(q0, q1, u):
    dot = (q0 * q1).sum(-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.abs(dot).clip(-1, 1)
    th = np.arccos(dot)
    s = np.sin(th)
    w0 = np.where(s > 1e-6, np.sin((1 - u) * th) / np.maximum(s, 1e-9), 1 - u)
    w1 = np.where(s > 1e-6, np.sin(u * th) / np.maximum(s, 1e-9), u)
    q = w0 * q0 + w1 * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_to_R(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def gt_at(stamps, gt_t, gt_xyz, gt_q):
    """Interpolate GT (cam0->map) at the given stamps. Returns (mask, poses(4,4))."""
    ok = (stamps >= gt_t[0]) & (stamps <= gt_t[-1])
    s = stamps[ok]
    i = np.searchsorted(gt_t, s).clip(1, len(gt_t) - 1)
    u = ((s - gt_t[i - 1]) / (gt_t[i] - gt_t[i - 1]))[:, None]
    xyz = gt_xyz[i - 1] + u * (gt_xyz[i] - gt_xyz[i - 1])
    q = slerp(gt_q[i - 1], gt_q[i], u)
    P = np.tile(np.eye(4), (len(s), 1, 1))
    P[:, :3, :3] = quat_to_R(q)
    P[:, :3, 3] = xyz
    return ok, P


def save_plot(pred_aligned, gt, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(gt[:, 0, 3], gt[:, 1, 3], 'k-', lw=1.5, label='GT (LiDAR)')
    ax.plot(pred_aligned[:, 0, 3], pred_aligned[:, 1, 3], 'r-', lw=1, label='Pi3X VO (Sim3-aligned)')
    ax.plot(gt[0, 0, 3], gt[0, 1, 3], 'go', ms=8, label='start')
    ax.set(xlabel='x [m]', ylabel='y [m]', title=title)
    ax.axis('equal')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq_dir', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--cam', default='cam0')
    ap.add_argument('--stride', type=int, default=3, help='30Hz frames -> keep every k-th')
    ap.add_argument('--max_frames', type=int, default=0)
    ap.add_argument('--intrinsics_json', default=None,
                    help='override calibration (OpenCVFisheyeCamera kwargs json); default Kalibr cam0')
    ap.add_argument('--undist_fov', type=float, default=90.0)
    ap.add_argument('--undist_size', type=int, default=504)
    ap.add_argument('--chunk_size', type=int, default=64)
    ap.add_argument('--overlap', type=int, default=16)
    ap.add_argument('--conf_thre', type=float, default=0.05)
    ap.add_argument('--inject', nargs='*', default=[], help="e.g. pose depth")
    ap.add_argument('--single_forward', action='store_true',
                    help='one global forward over all frames instead of sliding-window VO')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    intr = json.load(open(args.intrinsics_json)) if args.intrinsics_json else KALIBR_CAM0
    cam = OpenCVFisheyeCamera(**intr)

    imgs, stamps = load_seq(args.seq_dir, args.cam, args.stride, args.max_frames)
    print(f'{len(imgs)} frames @ {1.0 / np.diff(stamps).mean():.1f} Hz, '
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
    seq = os.path.basename(args.seq_dir.rstrip('/'))
    save_plot(aligned, gt_P, os.path.join(args.out_dir, 'traj_vs_gt.png'),
              f'{seq} | ATE {metrics["ATE_RMSE_m"]:.3f} m / {metrics["gt_path_len_m"]:.0f} m path')
    np.savez(os.path.join(args.out_dir, 'poses.npz'), pred=pred, stamps=stamps,
             gt=gt_P, gt_mask=ok)
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as fp:
        json.dump(dict(config=vars(args), metrics=metrics), fp, indent=2)
    print(f'saved -> {args.out_dir}')


if __name__ == '__main__':
    main()
