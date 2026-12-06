"""Step 5: Run a small, clean time-shift experiment on a few close NYC passes.

For a handful of close passes on NYC stream 81zxtE82Eik (hour 0, 2025-10-21T14:00:27Z):
  1. Decode 1 hour of audio -> spectrogram.
  2. Load archived ADS-B tracks around the Spuyten Duyvil camera.
  3. Predict each pass's Doppler curve r(t).
  4. Scan time offsets dt in [-30, +30] s and check whether the match score peaks at dt = 0 s.
  5. Save two clean figures in out/: time_scan.png and passes_overlay.png.

Usage:
  uv run python -m experiments.run_nyc [--n-passes 6] [--max-slant 1200] [--n-harm 4] [--window 35]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from earshot.core.audio import decode_audio, make_spectrogram
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan
from earshot.core.tracks import load_tracks

# NYC Spuyten Duyvil camera (stream 81zxtE82Eik, hour 0: frozen clock = 2025-10-21T14:00:22.5Z)
CAM_LAT = 40.876903
CAM_LON = -73.917781
MIC_XYZ = np.array([0.0, 0.0, 1.5])
STREAM_ID = "81zxtE82Eik"
START_ISO = "2025-10-21T14:00:22.5Z"
AUDIO_PATH = Path("data/youtube/audio") / f"{STREAM_ID}.opus"
ADSB_DIR = Path("data/youtube/adsb")
OUT_DIR = Path("out")


def _adsb_paths(t_lo: float, t_hi: float) -> list[Path]:
    """Return daily NYC ADS-B parquet paths covering [t_lo, t_hi] UTC (handles midnight overflow)."""
    days = sorted({datetime.fromtimestamp(t, timezone.utc).strftime("%Y%m%d")
                   for t in np.arange(t_lo, t_hi + 3600.0, 3600.0)})
    return [ADSB_DIR / f"adsb_{d}_nyc.parquet" for d in days]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hour", type=int, default=0, help="Hour index of the stream (default: 0)")
    ap.add_argument("--n-passes", type=int, default=6, help="Number of closest passes to test")
    ap.add_argument("--max-slant", type=float, default=1400.0, help="Max CPA slant distance (m)")
    ap.add_argument("--window", type=float, default=35.0, help="Half-window around CPA (s)")
    ap.add_argument("--n-harm", type=int, default=4, help="Number of harmonics to overlay")
    ap.add_argument("--f-lo", type=float, default=60.0, help="Min candidate source tone f0 (Hz)")
    ap.add_argument("--f-hi", type=float, default=800.0, help="Max candidate source tone f0 (Hz)")
    args = ap.parse_args()

    rec_start = datetime.fromisoformat(START_ISO.replace("Z", "+00:00")).timestamp() + args.hour * 3600.0

    print(f"[1/4] Decoding {AUDIO_PATH} (hour {args.hour})...")
    audio = decode_audio(AUDIO_PATH, offset_s=args.hour * 3600.0, duration_s=3600.0)
    spec = make_spectrogram(audio)
    print(f"      Spectrogram: {spec.logpow.shape[0]} frames x {spec.logpow.shape[1]} bins (dt={spec.dt:.3f}s, df={spec.df:.2f}Hz)")

    adsb_paths = _adsb_paths(rec_start - 120.0, rec_start + 3720.0)
    print(f"[2/4] Loading ADS-B tracks from {[p.name for p in adsb_paths]}...")
    tracks = load_tracks(adsb_paths, CAM_LAT, CAM_LON, rec_start - 120.0, rec_start + 3720.0, radius_km=6.0)

    # Pick the closest passes well inside the hour
    candidates = []
    for tr in tracks:
        slant_m, alt_m, t_cpa = tr.cpa(MIC_XYZ)
        t_rec_cpa = t_cpa + slant_m / 343.0 - rec_start
        if slant_m <= args.max_slant and 60.0 <= t_rec_cpa <= 3540.0:
            candidates.append((slant_m, alt_m, t_rec_cpa, tr))
    candidates.sort(key=lambda x: x[0])
    chosen = candidates[: args.n_passes]
    print(f"      Found {len(candidates)} close passes <= {args.max_slant:.0f} m; testing closest {len(chosen)}.")

    shifts_s = np.arange(-30.0, 30.01, 0.5)
    zero_idx = int(np.argmin(np.abs(shifts_s)))

    print(f"\n[3/4] Running time-offset scan (dt in [-30, +30] s, step 0.5 s)...")
    print(f"{'Hex':>7} {'Type':>5} {'Slant':>7} {'Alt':>6} {'t_CPA':>7} | {'z(dt=0)':>8} {'max_z':>8} {'best_dt':>8} {'best_f0':>8}")
    print("-" * 78)

    results = []
    for slant_m, alt_m, t_rec_cpa, tr in chosen:
        fidx, ratio, _ = predict_doppler(tr, MIC_XYZ, rec_start, spec.t, window_half_s=args.window)
        if len(fidx) == 0:
            continue
        zs, f0s = time_scan(spec, fidx, ratio, shifts_s, f_lo=args.f_lo, f_hi=args.f_hi, n_harm=args.n_harm)
        k_best = int(np.argmax(zs))
        z0 = float(zs[zero_idx])
        z_max = float(zs[k_best])
        dt_best = float(shifts_s[k_best])
        f0_at_0 = float(f0s[zero_idx])
        print(f"{tr.hex:>7} {tr.aircraft_type:>5} {slant_m:6.0f}m {alt_m:5.0f}m {t_rec_cpa:6.1f}s | "
              f"{z0:8.2f} {z_max:8.2f} {dt_best:+7.1f}s {f0_at_0:7.1f}Hz")
        results.append(dict(
            track=tr, slant_m=slant_m, alt_m=alt_m, t_cpa=t_rec_cpa,
            fidx=fidx, ratio=ratio, zs=zs, f0_at_0=f0_at_0, dt_best=dt_best, z0=z0, z_max=z_max,
        ))

    if not results:
        print("No valid passes scored.")
        return

    summed = np.sum([np.where(np.isfinite(r["zs"]), r["zs"], 0.0) for r in results], axis=0)
    k_sum = int(np.argmax(summed))
    print("-" * 78)
    print(f"SUMMED across {len(results)} passes: z(dt=0) = {summed[zero_idx]:.2f}, "
          f"max = {summed[k_sum]:.2f} at dt = {shifts_s[k_sum]:+.1f} s")

    # [4/4] Save clean diagnostic plots
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Plot A: Time-offset scan (individual passes + summed)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True, dpi=180)
    for r in results:
        label = f"{r['track'].aircraft_type} ({r['track'].hex}, {r['slant_m']:.0f} m, best {r['dt_best']:+.1f} s)"
        ax1.plot(shifts_s, r["zs"], lw=1.4, alpha=0.85, label=label)
    ax1.axvline(0.0, color="#d62728", ls="--", lw=1.5, label="dt = 0 s (true clock)")
    ax1.set_ylabel("Contrast z-score")
    ax1.set_title(f"NYC {STREAM_ID} (hour {args.hour}): Per-pass time-offset scan")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.0, ncol=2)

    ax2.plot(shifts_s, summed, color="#1f4e79", lw=2.3)
    ax2.axvline(0.0, color="#d62728", ls="--", lw=1.5)
    ax2.scatter([shifts_s[k_sum]], [summed[k_sum]], color="#e66101", s=65, zorder=5,
                label=f"Peak at dt = {shifts_s[k_sum]:+.1f} s")
    ax2.set_xlabel("Time shift dt relative to stream clock (s)")
    ax2.set_ylabel("Summed z-score")
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9.0)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "time_scan.png", dpi=180)
    plt.close(fig)

    # Plot B: Spectrogram overlays at dt = 0 s
    n_show = len(results)
    ncols = min(3, n_show)
    nrows = int(np.ceil(n_show / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.6 * nrows), dpi=180, squeeze=False)
    for ax, r in zip(axes.flat, results):
        t_sub = spec.t[r["fidx"]]
        f_hi_plot = min(1500.0, max(500.0, r["f0_at_0"] * (args.n_harm + 0.5)))
        fmask = (spec.f >= 40.0) & (spec.f <= f_hi_plot)
        sub = spec.logpow[r["fidx"]][:, fmask].T
        ax.imshow(
            sub, origin="lower", aspect="auto", cmap="Greys",
            extent=[t_sub[0], t_sub[-1], spec.f[fmask][0], spec.f[fmask][-1]],
            vmin=np.percentile(sub, 15), vmax=np.percentile(sub, 99.2),
        )
        for h in range(1, args.n_harm + 1):
            ax.plot(t_sub, h * r["f0_at_0"] * r["ratio"], "--", color="#d62728", lw=1.1, alpha=0.85)
        ax.axvline(r["t_cpa"], color="#e66101", ls=":", lw=1.1)
        ax.set_title(f"{r['track'].aircraft_type} {r['track'].hex} ({r['slant_m']:.0f} m)\n"
                     f"z(0)={r['z0']:.1f}, peak at {r['dt_best']:+.1f}s, f0={r['f0_at_0']:.0f}Hz", fontsize=9.5)
        ax.set_xlabel("Time (s)", fontsize=8.5)
        ax.set_ylabel("Freq (Hz)", fontsize=8.5)
    for ax in axes.flat[n_show:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "passes_overlay.png", dpi=180)
    plt.close(fig)
    print(f"\n[4/4] Saved plots to {OUT_DIR / 'time_scan.png'} and {OUT_DIR / 'passes_overlay.png'}")


if __name__ == "__main__":
    main()
