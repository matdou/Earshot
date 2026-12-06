"""Spatial sensitivity test of the rigid comb on Hour 0 of 81zxtE82Eik.

Moves the assumed microphone position away from the true camera by 0 m, 300 m, 1 km, and 2 km
(both East and North) and plots how the rigid-comb spike Z_comb(dt) collapses.

Usage:
  uv run python -m experiments.spatial_comb [--hour 0]
"""
from __future__ import annotations

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from earshot.core.audio import FS, decode_audio
from .bench import OUT_DIR, log_timing
from .dataset import AUDIO_PATH, CLOCKS_CSV, MIC_XYZ, STREAM_ID, build_or_load_bench
from earshot.core.doppler import predict_doppler
from .scan_hour import BEST_CFG, _medsub_spec
from earshot.core.score import time_scan

OFFSETS = [
    ("0 m (True)",     np.array([0.0, 0.0, 0.0])),
    ("300 m East",     np.array([300.0, 0.0, 0.0])),
    ("1 km East",      np.array([1000.0, 0.0, 0.0])),
    ("2 km East",      np.array([2000.0, 0.0, 0.0])),
    ("300 m North",    np.array([0.0, 300.0, 0.0])),
    ("1 km North",     np.array([0.0, 1000.0, 0.0])),
    ("2 km North",     np.array([0.0, 2000.0, 0.0])),
]


def eval_position(
    clips, specs, hour_start_utc: float, mic_xyz: np.ndarray, shifts_s: np.ndarray
) -> tuple[np.ndarray, dict]:
    off_mask = np.abs(shifts_s) > 15.0
    zero_i = int(np.argmin(np.abs(shifts_s)))
    z_list = []
    t0 = time.perf_counter()
    for c in clips:
        cfg = BEST_CFG.get(c.cls, BEST_CFG["rotor"])
        spec = specs.get(c.cls, specs["rotor"])
        fidx, ratio, slant = predict_doppler(c.track, mic_xyz, hour_start_utc, spec.t, window_half_s=cfg["window"])
        if len(fidx) < 10:
            continue
        zs, _ = time_scan(spec, fidx, ratio, shifts_s, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
        z_list.append(zs - float(np.nanmedian(zs)))
    wall = time.perf_counter() - t0
    Z_comb = np.sum(z_list, axis=0)
    k_best = int(np.argmax(Z_comb))
    bg_mean = float(np.mean(Z_comb[off_mask]))
    bg_std = float(np.std(Z_comb[off_mask]))
    bg_max = float(np.max(Z_comb[off_mask]))
    info = dict(
        n_teeth=len(z_list),
        z0=float(Z_comb[zero_i]),
        z_max=float(Z_comb[k_best]),
        best_dt=float(shifts_s[k_best]),
        bg_max=bg_max,
        snr_sigma=(float(Z_comb[k_best]) - bg_mean) / max(bg_std, 1e-9),
        wall_s=wall,
    )
    return Z_comb, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hour", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clocks = pd.read_csv(CLOCKS_CSV).set_index(["id", "hour"])
    hour_start_utc = float(clocks.loc[(STREAM_ID, args.hour), "start_unix"])

    t_all0 = time.perf_counter()
    audio = decode_audio(AUDIO_PATH, offset_s=args.hour * 3600.0, duration_s=3600.0, fs=FS)
    specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in BEST_CFG.items()}
    t_prep = time.perf_counter() - t_all0

    # Same middle-30-min teeth as comb_hour.py
    all_clips = build_or_load_bench(n_per_class=None)
    teeth = []
    for c in all_clips:
        if c.hour != args.hour:
            continue
        cfg = BEST_CFG.get(c.cls, BEST_CFG["rotor"])
        spec = specs.get(c.cls, specs["rotor"])
        fidx, _, slant = predict_doppler(c.track, MIC_XYZ, hour_start_utc, spec.t, window_half_s=cfg["window"])
        if len(fidx) >= 10 and 900.0 <= float(spec.t[fidx[int(np.argmin(slant))]]) <= 2700.0:
            teeth.append(c)

    shifts_s = np.arange(-180.0, 180.01, 1.0)  # ±3 min at 1 s step (361 shifts)
    print(f"Prepared Hour {args.hour} ({len(teeth)} teeth, {len(shifts_s)} shifts) in {t_prep:.2f} s.")

    curves: dict[str, np.ndarray] = {}
    stats: dict[str, dict] = {}
    for label, dxyz in OFFSETS:
        Z_comb, info = eval_position(teeth, specs, hour_start_utc, MIC_XYZ + dxyz, shifts_s)
        curves[label] = Z_comb
        stats[label] = info
        print(f"  {label:14s}: Z(0)={info['z0']:6.1f} | peak={info['z_max']:6.1f} at dt={info['best_dt']:+5.1f}s "
              f"| SNR={info['snr_sigma']:5.1f}σ (bg_max={info['bg_max']:.1f}) | {info['wall_s']:.2f}s")

    total_wall = time.perf_counter() - t_all0
    print(f"\nTotal spatial_comb runtime: {total_wall:.2f} s for {len(OFFSETS)} positions × {len(teeth)} teeth × {len(shifts_s)} shifts.")

    # Plot 3 panels: East curves, North curves, Peak height vs distance
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=160)
    zm = np.abs(shifts_s) <= 35.0
    palette = ["#d62728", "#ff7f0e", "#1f77b4", "#7f7f7f"]

    for ax, keys, ttl in [
        (ax1, ["0 m (True)", "300 m East", "1 km East", "2 km East"], "Moving Microphone EAST"),
        (ax2, ["0 m (True)", "300 m North", "1 km North", "2 km North"], "Moving Microphone NORTH"),
    ]:
        for k, col in zip(keys, palette):
            lw = 2.4 if k.startswith("0 m") else 1.6
            s = stats[k]
            ax.plot(shifts_s[zm], curves[k][zm], lw=lw, color=col,
                    label=f"{k}: peak {s['z_max']:.0f} ({s['snr_sigma']:.1f}σ, dt={s['best_dt']:+.0f}s)")
        ax.axvline(0.0, color="#222", ls="--", lw=1.0, alpha=0.6)
        ax.set_xlim(-35, 35)
        ax.set_ylim(-15, max(s["z_max"] for s in stats.values()) * 1.12)
        ax.set_xlabel("Comb time shift dt (s)")
        ax.set_ylabel("Comb score Σ (z_i − med_i)")
        ax.set_title(ttl, fontweight="bold")
        ax.grid(True, ls=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=8.0)

    dists = ["0 m", "300 m", "1 km", "2 km"]
    x = np.arange(len(dists))
    w = 0.35
    east_vals = [stats[k]["z_max"] for k in ["0 m (True)", "300 m East", "1 km East", "2 km East"]]
    north_vals = [stats[k]["z_max"] for k in ["0 m (True)", "300 m North", "1 km North", "2 km North"]]
    b1 = ax3.bar(x - w / 2, east_vals, width=w, color="#1f77b4", edgecolor="#222", lw=0.6, label="East offset")
    b2 = ax3.bar(x + w / 2, north_vals, width=w, color="#2ca02c", edgecolor="#222", lw=0.6, label="North offset")
    for bars in (b1, b2):
        for b in bars:
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.0f}",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    bg_ceil = float(np.mean([s["bg_max"] for s in stats.values()]))
    ax3.axhline(bg_ceil, color="#d62728", ls="--", lw=1.3, label=f"Avg noise ceiling (~{bg_ceil:.0f})")
    ax3.set_xticks(x)
    ax3.set_xticklabels(dists, fontsize=9.5)
    ax3.set_ylim(0, max(east_vals) * 1.16)
    ax3.set_ylabel("Peak Comb Score Z_max")
    ax3.set_title("Comb Spike Collapse vs Distance Offset", fontweight="bold")
    ax3.grid(axis="y", ls=":", alpha=0.6)
    ax3.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(f"Spatial Sensitivity of Rigid Comb — 81zxtE82Eik Hour {args.hour} ({len(teeth)} teeth)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = OUT_DIR / f"spatial_comb_hour{args.hour}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
