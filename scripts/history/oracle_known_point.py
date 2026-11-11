"""Oracle diagnostic (plan: 'true location supplied'): do real ADS-B tracks, modelled at a given
microphone position and start time, predict curves that sit on bright ridges in the recording?

For each propeller/rotor flight passing within R of the point during the recording:
  score = best brightness over f0 along the predicted curve
  null  = same curve with random time offsets (+-60..600 s), giving a z-score per flight.

Usage: python scripts/history/oracle_known_point.py SPEC.npz DAY.parquet LAT LON ELEV_M START_UNIX OUTDIR
"""
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.score import brightness, predict_curve  # noqa: E402

R_MAX = 8000.0


def main():
    spec, day, lat, lon, elev, start, outdir = sys.argv[1:8]
    lat, lon, elev, start = float(lat), float(lon), float(elev), float(start)
    os.makedirs(outdir, exist_ok=True)
    sp = Spectrogram.load(spec)
    df = load_day(day)
    dur = sp.t[-1]
    segs = flights(df, lat, lon, 15.0, start - 120, start + dur + 60, ground_m=elev, keep=("prop", "rotor", "unknown", "jet"))
    O = np.array([0.0, 0.0, 1.5])
    logpow = np.log(np.maximum(sp.W, 1e-3))
    t_rec = sp.t
    f0_grid = np.arange(45.0, 450.0, 0.25)
    rng = np.random.default_rng(0)
    rows, curves = [], []
    for s in segs:
        lr, r = predict_curve(s, O, start, t_rec)
        if not np.isfinite(r).any() or np.nanmin(r) > R_MAX:
            continue
        sc, f0 = brightness(sp, lr, t_rec, f0_grid, logpow=logpow, r=r, r_max=R_MAX)
        nulls = []
        for _ in range(12):
            off = rng.choice([-1, 1]) * rng.uniform(60, 600)
            lr2, r2 = predict_curve(s, O, start + off, t_rec)
            nulls.append(brightness(sp, lr2, t_rec, f0_grid[::2], logpow=logpow, r=r2, r_max=R_MAX)[0])
        nulls = np.array([v for v in nulls if np.isfinite(v)])
        z = (sc - nulls.mean()) / (nulls.std() + 1e-9) if len(nulls) > 3 else np.nan
        i = int(np.nanargmin(r))
        rows.append(dict(hex=s.hex, type=s.type, cls=engine_class(s.type), cpa_m=float(np.nanmin(r)), cpa_t_rec=float(t_rec[i]),
                         score=float(sc), f0=float(f0), z=float(z)))
        curves.append((s.hex, s.type, lr, r, f0, z))
    rows.sort(key=lambda d: d["cpa_t_rec"])
    json.dump(rows, open(f"{outdir}/oracle_flights.json", "w"), indent=1)
    for d in rows:
        print(f"{d['hex']} {d['type']:5s} {d['cls']:7s} cpa {d['cpa_m']:6.0f} m at {d['cpa_t_rec']/60:6.2f} min  f0 {d['f0']:6.2f}  score {d['score']:6.3f}  z {d['z']:5.1f}")
    # overlay figure
    L = np.clip(10 * np.log10(sp.W + 1e-6), 0, 12)
    fig, ax = plt.subplots(figsize=(24, 7))
    ax.imshow(L[:, ::4], aspect="auto", origin="lower", extent=[sp.t[0] / 60, sp.t[-1] / 60, sp.f[0], sp.f[-1]], cmap="gray_r")
    for hx, ty, lr, r, f0, z in curves:
        m = np.isfinite(lr) & (r < R_MAX)
        if np.isfinite(f0):
            col = "tab:red" if z > 4 else "tab:blue"
            ax.plot(t_rec[m] / 60, f0 * np.exp(lr[m]), color=col, lw=1.2, alpha=0.8)
            k = np.where(m)[0][len(np.where(m)[0]) // 2]
            ax.text(t_rec[k] / 60, f0 * np.exp(lr[k]) + 6, f"{ty} z={z:.0f}", color=col, fontsize=8)
    ax.set_xlabel("minutes since first sample")
    ax.set_ylabel("Hz")
    ax.set_title("Curves predicted from real ADS-B tracks at the given point (red: z > 4 vs time-shifted nulls)")
    fig.tight_layout()
    fig.savefig(f"{outdir}/oracle_overlay.png", dpi=80)


if __name__ == "__main__":
    main()
