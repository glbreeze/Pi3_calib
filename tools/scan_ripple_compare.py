"""Compare ripple amplitude of the rig-consistency loss scan: bilinear vs supersampled.

For each metric, fit a quadratic trend over f_rel and report residual std (= ripple
amplitude); plot the paired curves. Usage:
  python tools/scan_ripple_compare.py outputs/real_fisheye/selfcalib_scan/fine_ss1.json \
      outputs/real_fisheye/selfcalib_scan/fine_ss4.json --out outputs/real_fisheye/selfcalib_scan/ripple_compare.png
"""
import argparse
import json

import numpy as np


def ripple(x, y):
    r = y - np.polyval(np.polyfit(x, y, 2), x)
    return float(r.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scans', nargs='+')
    ap.add_argument('--out', default='outputs/real_fisheye/selfcalib_scan/ripple_compare.png')
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    metrics = ['loss', 'trans_over_base', 'rot', 't_intra_over_depth']
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4))
    for path in args.scans:
        d = json.load(open(path))
        ss = d['config'].get('supersample', 1)
        rows = sorted(d['rows'], key=lambda r: r['f_rel'])
        x = np.array([r['f_rel'] for r in rows])
        for ax, m in zip(axes, metrics):
            y = np.array([r[m] for r in rows])
            amp = ripple(x, y)
            ax.plot(x, y, 'o-', ms=3, label=f'ss={ss}: ripple std {amp:.2e}')
            ax.set_title(m, fontsize=10)
            ax.set_xlabel('f_rel')
            ax.axvline(1.0, color='gray', lw=0.6, ls='--')
            ax.legend(fontsize=8)
            print(f'{path} ss={ss} {m:22s} ripple_std={amp:.3e} range={y.max()-y.min():.3e}')
    fig.suptitle('rig-consistency scan: bilinear vs supersampled remap (quadratic-detrended ripple)')
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print('->', args.out)


if __name__ == '__main__':
    main()
