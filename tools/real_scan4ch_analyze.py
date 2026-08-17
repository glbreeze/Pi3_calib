"""Analyze a 4-channel fine scan (intra vs cross-frame rig consistency).

For each channel: 5-point smoothed bowl bottom (bias vs GT), roughness rms
(residual after smoothing), and bowl depth over the scanned range — the
discrimination/roughness ratio decides whether a channel is usable.

Usage:
  python tools/real_scan4ch_analyze.py \
      outputs/real_fisheye/selfcalib_scan/finescan4ch_t30f55.json --plot
"""
import argparse
import json

import numpy as np

CHANNELS = [
    ('trans_over_base', 'intra trans (current loss)'),
    ('rot', 'intra rot'),
    ('cross_trans_over_base', 'cross trans /base'),
    ('cross_trans_over_pair', 'cross trans /pair'),
    ('cross_rot', 'cross rot'),
]


def smooth(y, k=5):
    pad = k // 2
    yp = np.pad(y, pad, mode='edge')
    return np.convolve(yp, np.ones(k) / k, mode='valid')


def analyze(rows):
    # de-duplicate repeated grid points (keep first), sort by f_rel
    seen, uniq = set(), []
    for r in rows:
        if r['f_rel'] not in seen:
            seen.add(r['f_rel'])
            uniq.append(r)
    uniq.sort(key=lambda r: r['f_rel'])
    f = np.array([r['f_rel'] for r in uniq])
    out = {}
    for key, label in CHANNELS:
        y = np.array([r[key] for r in uniq], dtype=float)
        ys = smooth(y)
        i = int(np.argmin(ys))
        edge = i == 0 or i == len(f) - 1
        rough = float(np.sqrt(np.mean((y - ys) ** 2)))
        depth = float(ys.max() - ys.min())
        out[key] = dict(label=label, bottom_frel=float(f[i]),
                        bias_pct=float((f[i] - 1.0) * 100), at_edge=edge,
                        rough_rms=rough, bowl_depth=depth,
                        depth_over_rough=depth / max(rough, 1e-12),
                        f=f, y=y, ys=ys)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scan_json', nargs='+')
    ap.add_argument('--plot', action='store_true')
    args = ap.parse_args()

    for path in args.scan_json:
        with open(path) as fp:
            d = json.load(fp)
        res = analyze(d['rows'])
        cfg = d['config']
        print(f"\n=== {path}  (start={cfg['start']} num={cfg['num']} stride={cfg['stride']} "
              f"t{cfg['rig_tilt']:g}/f{cfg['rig_fov']:g}) ===")
        print(f"{'channel':<28} {'bottom':>8} {'bias%':>7} {'rough':>9} {'depth':>9} {'D/R':>6}")
        for key, _ in CHANNELS:
            r = res[key]
            tag = ' (EDGE)' if r['at_edge'] else ''
            print(f"{r['label']:<28} {r['bottom_frel']:>8.4f} {r['bias_pct']:>+7.2f} "
                  f"{r['rough_rms']:>9.5f} {r['bowl_depth']:>9.5f} {r['depth_over_rough']:>6.1f}{tag}")

        if args.plot:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, len(CHANNELS), figsize=(4 * len(CHANNELS), 3.2))
            for ax, (key, _) in zip(axes, CHANNELS):
                r = res[key]
                ax.plot(r['f'], r['y'], '.', ms=3, alpha=0.5)
                ax.plot(r['f'], r['ys'], '-', lw=1.5)
                ax.axvline(1.0, color='g', ls='--', lw=0.8)
                ax.axvline(r['bottom_frel'], color='r', ls=':', lw=0.8)
                ax.set_title(f"{r['label']}\nbottom {r['bias_pct']:+.2f}%", fontsize=9)
                ax.set_xlabel('f_rel')
            fig.tight_layout()
            png = path.rsplit('.', 1)[0] + '.png'
            fig.savefig(png, dpi=130)
            print(f'plot -> {png}')


if __name__ == '__main__':
    main()
