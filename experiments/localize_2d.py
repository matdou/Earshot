"""2D spatial localization test: scan a 7x7 grid (±1.5 km, 500 m step) around Spuyten Duyvil.

Evaluates both:
  1. Blind-clock localization: max_{dt in [-45, +45]s} Z_comb(x, y, dt)
  2. Known-clock localization: Z_comb(x, y, dt = 0)

Uses the fast 50%-overlap per-class STFT config (~1.8 s per grid point).

Usage:
  uv run python -m experiments.localize_2d [--hour 0] [--half-km 1.5] [--grid 7]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from earshot.core.audio import FS, Spectrogram, decode_audio, make_spectrogram
from .bench import OUT_DIR
from .dataset import AUDIO_PATH, CLOCKS_CSV, MIC_XYZ, STREAM_ID, build_or_load_bench
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan

FAST_CFG = {
    "prop":  dict(nperseg=4096, hop=2048, nfft=4096, window=25.0, n_harm=8, f_lo=50.0,  f_hi=300.0),
    "rotor": dict(nperseg=4096, hop=2048, nfft=4096, window=25.0, n_harm=6, f_lo=60.0,  f_hi=400.0),
    "jet":   dict(nperseg=512,  hop=256,  nfft=512,  window=12.0, n_harm=1, f_lo=300.0, f_hi=3000.0),
}


def _medsub_spec(audio: np.ndarray, cfg: dict) -> Spectrogram:
    s = make_spectrogram(audio, fs=FS, nperseg=cfg["nperseg"], hop=cfg["hop"], nfft=cfg["nfft"])
    lp = np.ascontiguousarray(s.logpow - np.median(s.logpow, axis=0, keepdims=True), dtype=np.float32)
    return Spectrogram(s.t, s.f, lp)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hour", type=int, default=0)
    ap.add_argument("--half-km", type=float, default=1.5, help="Half-width of square search box (km)")
    ap.add_argument("--grid", type=int, default=7, help="Grid points per axis (e.g. 7 -> 7x7 = 49 points)")
    ap.add_argument("--shift-half", type=float, default=45.0, help="Half-width of time shift search (s)")
    ap.add_argument("--shift-step", type=float, default=1.0, help="Time shift step (s)")
    ap.add_argument("--out", type=str, default="", help="Optional output PNG path")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clocks = pd.read_csv(CLOCKS_CSV).set_index(["id", "hour"])
    hour_start_utc = float(clocks.loc[(STREAM_ID, args.hour), "start_unix"])

    t_all0 = time.perf_counter()
    audio = decode_audio(AUDIO_PATH, offset_s=args.hour * 3600.0, duration_s=3600.0, fs=FS)
    specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in FAST_CFG.items()}
    t_prep = time.perf_counter() - t_all0

    # Keep all passes in Hour H safely away from [0, 3600s] edges (t_cpa in [90s, 3510s])
    all_clips = build_or_load_bench(n_per_class=None)
    teeth = []
    for c in all_clips:
        if c.hour != args.hour:
            continue
        cfg = FAST_CFG.get(c.cls, FAST_CFG["rotor"])
        spec = specs.get(c.cls, specs["rotor"])
        fidx, _, slant = predict_doppler(c.track, MIC_XYZ, hour_start_utc, spec.t, window_half_s=cfg["window"])
        if len(fidx) >= 10 and 90.0 <= float(spec.t[fidx[int(np.argmin(slant))]]) <= 3510.0:
            teeth.append(c)

    # Precompute each pass's baseline median at true mic (so all grid points share a consistent zero)
    shifts_s = np.arange(-args.shift_half, args.shift_half + 1e-6, args.shift_step)
    zero_i = int(np.argmin(np.abs(shifts_s)))
    xs = np.linspace(-args.half_km * 1000.0, args.half_km * 1000.0, args.grid)
    ys = np.linspace(-args.half_km * 1000.0, args.half_km * 1000.0, args.grid)

    Z_blind = np.zeros((args.grid, args.grid), dtype=np.float64)
    Z_zero = np.zeros((args.grid, args.grid), dtype=np.float64)
    dt_best = np.zeros((args.grid, args.grid), dtype=np.float64)

    print(f"Prepared Hour {args.hour} ({len(teeth)} teeth, {args.grid}x{args.grid} grid in ±{args.half_km} km, {len(shifts_s)} shifts) in {t_prep:.2f} s.")
    t_grid0 = time.perf_counter()
    for iy, y_m in enumerate(ys):
        for ix, x_m in enumerate(xs):
            mic = np.array([x_m, y_m, MIC_XYZ[2]])
            z_sum = np.zeros(len(shifts_s), dtype=np.float64)
            for c in teeth:
                cfg = FAST_CFG.get(c.cls, FAST_CFG["rotor"])
                spec = specs.get(c.cls, specs["rotor"])
                fidx, ratio, _ = predict_doppler(c.track, mic, hour_start_utc, spec.t, window_half_s=cfg["window"])
                if len(fidx) < 10:
                    continue
                zs, _ = time_scan(spec, fidx, ratio, shifts_s, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                z_sum += zs - float(np.nanmedian(zs))
            k = int(np.argmax(z_sum))
            Z_blind[iy, ix] = float(z_sum[k])
            Z_zero[iy, ix] = float(z_sum[zero_i])
            dt_best[iy, ix] = float(shifts_s[k])
        print(f"  Row {iy + 1}/{args.grid} (y={y_m:+6.0f} m) done | elapsed {time.perf_counter() - t_grid0:.1f} s", flush=True)

    wall_grid = time.perf_counter() - t_grid0
    total_wall = time.perf_counter() - t_all0

    # Localization errors
    by, bx = np.unravel_index(int(np.argmax(Z_blind)), Z_blind.shape)
    zy, zx = np.unravel_index(int(np.argmax(Z_zero)), Z_zero.shape)
    err_blind = float(np.hypot(xs[bx], ys[by]))
    err_zero = float(np.hypot(xs[zx], ys[zy]))

    print(f"\n=== 2D SPATIAL LOCALIZATION (Hour {args.hour}, {len(teeth)} teeth, {args.grid}x{args.grid} = {args.grid**2} pts) ===")
    print(f"  Timing      : {total_wall:.1f} s total (prep {t_prep:.1f} s, grid {wall_grid:.1f} s = {wall_grid/(args.grid**2):.2f} s/point)")
    print(f"  Blind clock : peak at (x={xs[bx]:+.0f} m, y={ys[by]:+.0f} m), dt={dt_best[by, bx]:+.0f} s, Z={Z_blind[by, bx]:.1f} -> error = {err_blind:.0f} m")
    print(f"  Known clock : peak at (x={xs[zx]:+.0f} m, y={ys[zy]:+.0f} m), dt=0 s, Z={Z_zero[zy, zx]:.1f} -> error = {err_zero:.0f} m")

    # Plot 2-panel 2D spatial heatmap + faint aircraft flight paths
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=160, sharey=True)
    ext = [xs[0] / 1000.0, xs[-1] / 1000.0, ys[0] / 1000.0, ys[-1] / 1000.0]

    for ax, Z, px, py, err_m, ttl in [
        (ax1, Z_blind, xs[bx], ys[by], err_blind, f"A. Blind Clock (free dt ∈ ±{args.shift_half:.0f} s, step {args.shift_step}s)\nPeak ({xs[bx]:+.0f}m, {ys[by]:+.0f}m) — error = {err_blind:.0f} m"),
        (ax2, Z_zero,  xs[zx], ys[zy], err_zero,  f"B. Known Clock (dt = 0 s)\nPeak ({xs[zx]:+.0f}m, {ys[zy]:+.0f}m) — error = {err_zero:.0f} m"),
    ]:
        im = ax.imshow(Z, origin="lower", extent=ext, cmap="magma", interpolation="bilinear")
        ax.contour(xs / 1000.0, ys / 1000.0, Z, levels=6, colors="white", linewidths=0.6, alpha=0.45)
        # Overlay faint aircraft ground tracks
        for c in teeth:
            ax.plot(c.track.xyz[:, 0] / 1000.0, c.track.xyz[:, 1] / 1000.0, color="#00f5ff", lw=0.45, alpha=0.22)
        ax.scatter([0.0], [0.0], marker="*", s=220, color="#ffffff", edgecolors="#000", lw=0.9, zorder=6, label="True camera (0, 0)")
        ax.scatter([px / 1000.0], [py / 1000.0], marker="X", s=120, color="#76ff03", edgecolors="#000", lw=0.9, zorder=7,
                   label=f"Estimated ({px:+.0f}m, {py:+.0f}m)")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel("East offset x (km)")
        ax.set_title(ttl, fontweight="bold", fontsize=10.5)
        ax.legend(loc="upper right", fontsize=8.3, facecolor="#111", edgecolor="#888", framealpha=0.8, labelcolor="white")
        fig.colorbar(im, ax=ax, label="Comb score Σ (z_i − med_i)", fraction=0.046, pad=0.03)

    ax1.set_ylabel("North offset y (km)")
    step_m = int(round((xs[1] - xs[0]))) if args.grid > 1 else 0
    fig.suptitle(f"2D Spatial Localization — NYC 81zxtE82Eik Hour {args.hour} ({len(teeth)} aircraft, {step_m} m grid)",
                 fontsize=12.6, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = OUT_DIR / f"localize_2d_hour{args.hour}.png" if not args.out else Path(args.out)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
