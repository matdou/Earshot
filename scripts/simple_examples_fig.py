"""Figure: the simple detector on the synthetic flyby and on one real NYC pass. Each panel: spectrogram, predicted
curves (harmonics) at the listening point, 300 m and 1 km away (across the track), placed at the ADS-B moment; the
real row adds the moment the free search chose. Output: results/simple_nyc/examples.png"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from earshot import contrast as CT, datasets as DS, simple  # noqa: E402
import test_simple_detection as T  # noqa: E402

warnings.simplefilter("ignore")
COL = {"listening point": "#1f77b4", "300 m": "#ff7f0e", "1 km": "#d62728"}


def panel(ax, sp, K, seg, pts, start, cls, t0, t1, fmax, title, shift=0.0, label_shift=None):
    m = (sp.t >= t0) & (sp.t <= t1)
    fm = sp.f <= fmax
    ax.pcolormesh(sp.t[m], sp.f[fm], np.clip(sp.P[np.ix_(m, fm)].T, -1, 4), cmap="gray_r", shading="auto")
    lines = []
    for name, P in pts.items():
        mt = simple.find(sp, seg, P, start, cls, K=K)
        tw, r, _ = simple.template(sp, seg, P, start)
        f0 = mt.f0
        for h in range(1, (6 if cls != "jet" else 1) + 1):
            ax.plot(tw + shift, f0 * h * r, color=COL[name], lw=1.2, alpha=0.9, label=name if h == 1 else None)
        lines.append(f"{name}: at ADS-B {mt.score_expected:.2f}, best {mt.score:.2f} (dt {mt.dt:+.0f} s)")
    ax.set_xlim(t0, t1); ax.set_ylim(0, fmax)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("recording time (s)"); ax.set_ylabel("Hz")
    ax.text(0.01, 0.02, "\n".join(lines), transform=ax.transAxes, fontsize=7.5, va="bottom",
            bbox=dict(fc="white", alpha=0.85, lw=0))
    ax.legend(fontsize=7.5, loc="upper right")


fig, axs = plt.subplots(4, 2, figsize=(14, 18), constrained_layout=True)
# 1. synthetic
seg = T._plane(); sp, start = T._record(seg); K = simple.contrast_map(sp)
pts = {"listening point": T.O, "300 m": T._at(300, 0), "1 km": T._at(1000, 0)}
panel(axs[0, 0], sp, K, seg, pts, start, "prop", 200, 300, 600, "Synthetic: C172 flyby at the NYC point, curves at the ADS-B moment")
pts_along = {"listening point": T.O, "300 m": T._at(300, 90), "1 km": T._at(1000, 90)}
panel(axs[0, 1], sp, K, seg, pts_along, start, "prop", 200, 300, 600, "Synthetic: points ALONG the track (same curve, shifted in time)")# 2. real: one pass of each class (the best-scoring at the ADS-B moment in results/simple_nyc/81zxtE82Eik_h2.csv)
sp, segs, O, start = DS.nyc("81zxtE82Eik", 2); K = simple.contrast_map(sp)
north = np.array([0, 1.0, 0])
PASSES = {}
for s_, sl, _ in CT.passes(segs, O, start, float(sp.t[-1])):
    PASSES[s_.hex] = (s_, sl)
for row, (hx, cls, fmax) in enumerate((("a4e800", "rotor", 800), ("a50247", "prop", 800), ("c07e33", "jet", 3000)), 1):
    seg, sl = PASSES[hx]
    pts = {"listening point": O, "300 m": O + 300 * north, "1 km": O + 1000 * north}
    m0 = simple.find(sp, seg, O, start, cls, K=K)
    tc = m0.t_expected
    panel(axs[row, 0], sp, K, seg, pts, start, cls, tc - 60, tc + 60, fmax,
          f"Real NYC: {seg.type} ({cls}), {sl:.0f} m, at the ADS-B moment")
    panel(axs[row, 1], sp, K, seg, {"listening point": O}, start, cls, m0.t_found - 60, m0.t_found + 60, fmax,
          f"Real: {seg.type}, where the free search put it ({m0.dt:+.0f} s)", shift=m0.dt)
fig.savefig(ROOT / "results/simple_nyc/examples.png", dpi=100)
print("ok")
