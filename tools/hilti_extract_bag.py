"""Extract compressed camera frames from Hilti-Trimble 2026 ROS2 bags (sqlite3 .db3).

No ROS dependency: reads the sqlite `messages`/`topics` tables directly and
parses the CDR-encoded sensor_msgs/msg/CompressedImage just enough to recover
the header timestamp and the JPEG payload.

Usage:
  python tools/hilti_extract_bag.py \
      --bag /home/asus/datasets/hilti_trimble_2026/data/floor_6/2025-07-07/run_1/rosbag/rosbag.db3 \
      --out /home/asus/datasets/hilti_trimble_2026/extracted/floor_6_2025-07-07_run_1 \
      --cams cam0 --stride 1

Outputs <out>/<cam>/<index:06d>.jpg and <out>/<cam>_timestamps.txt with lines
"<index:06d>.jpg <header_stamp_sec>" (header stamp, i.e. the 10000s-offset
convention used by the groundtruth files).
"""

import argparse
import os
import sqlite3
import struct


def parse_compressed_image(blob):
    """Return (stamp_seconds, jpeg_bytes) from a CDR CompressedImage blob."""
    # 4-byte CDR encapsulation header, then int32 sec / uint32 nanosec (aligned).
    sec, nsec = struct.unpack_from('<iI', blob, 4)
    stamp = sec + nsec * 1e-9
    soi = blob.find(b'\xff\xd8\xff', 12)
    if soi < 0:
        raise ValueError('no JPEG SOI marker found in message blob')
    return stamp, blob[soi:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True, help='path to rosbag.db3')
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--cams', nargs='+', default=['cam0'], choices=['cam0', 'cam1'])
    ap.add_argument('--stride', type=int, default=1, help='keep every k-th frame')
    ap.add_argument('--max_frames', type=int, default=0, help='0 = all')
    args = ap.parse_args()

    con = sqlite3.connect(f'file:{args.bag}?mode=ro', uri=True)
    topics = {name: tid for tid, name in con.execute('SELECT id, name FROM topics')}

    for cam in args.cams:
        topic = f'/{cam}/image_raw/compressed'
        if topic not in topics:
            print(f'{topic} not in bag (topics: {list(topics)})')
            continue
        cam_dir = os.path.join(args.out, cam)
        os.makedirs(cam_dir, exist_ok=True)
        rows = con.execute(
            'SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp',
            (topics[topic],))
        kept = 0
        with open(os.path.join(args.out, f'{cam}_timestamps.txt'), 'w') as ts_file:
            for i, (blob,) in enumerate(rows):
                if i % args.stride:
                    continue
                stamp, jpeg = parse_compressed_image(blob)
                name = f'{kept:06d}.jpg'
                with open(os.path.join(cam_dir, name), 'wb') as f:
                    f.write(jpeg)
                ts_file.write(f'{name} {stamp:.9f}\n')
                kept += 1
                if args.max_frames and kept >= args.max_frames:
                    break
        print(f'{cam}: wrote {kept} frames to {cam_dir}')

    con.close()


if __name__ == '__main__':
    main()
