"""Rigid-comb test: slide the middle 30 min of ADS-B passes across the full 60-min audio.

Every tooth stays 100% inside [0, 3600 s] for all dt in [-14.5, +14.5] min (zero edge bias).

Usage:
  uv run python -m experiments.comb_hour [--hour 0] [--step 1.0]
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hour", type=int, default=0, help="Hour index in 81zxtE82Eik (0..9)")
    ap.add_argument("--step", type=float, default=1.0, help="Comb scan step (s)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clocks = pd.read_csv(CLOCKS_CSV).set_index(["id", "hour"])
    hour_start_utc = float(clocks.loc[(STREAM_ID, args.hour), "start_unix"])

    # 1. Decode 1h audio & build 3 per-class spectrograms once
    t_dec0 = time.perf_counter()
    audio = decode_audio(AUDIO_PATH, offset_s=args.hour * 3600.0, duration_s=3600.0, fs=FS)
    t_dec = time.perf_counter() - t_dec0

    t_stft0 = time.perf_counter()
    specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in BEST_CFG.items()}
    t_stft = time.perf_counter() - t_stft0

    # 2. Keep all passes whose true CPA lies in the middle 30 min [900s, 2700s]
    all_clips = build_or_load_bench(n_per_class=None)
    hour_clips = [c for c in all_clips if c.hour == args.hour]
    shifts_s = np.arange(-870.0, 870.01, args.step)  # ±14.5 min -> every tooth stays inside [0, 3600s]
    zero_i = int(np.argmin(np.abs(shifts_s)))
    off_mask = np.abs(shifts_s) > 15.0

    teeth = []
    t_scan0 = time.perf_counter()
    for c in hour_clips:
        cfg = BEST_CFG.get(c.cls, BEST_CFG["rotor"])
        spec = specs.get(c.cls, specs["rotor"])
        t_d0 = time.perf_counter()
        fidx, ratio, slant = predict_doppler(c.track, MIC_XYZ, hour_start_utc, spec.t, window_half_s=cfg["window"])
        dopp_s = time.perf_counter() - t_d0
        if len(fidx) < 10:
            continue
        t_cpa = float(spec.t[fidx[int(np.argmin(slant))]])
        if not (900.0 <= t_cpa <= 2700.0):
            continue
        t_s0 = time.perf_counter()
        zs, _ = time_scan(spec, fidx, ratio, shifts_s, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
        scan_s = time.perf_counter() - t_s0
        med = float(np.nanmedian(zs))
        z_cent = zs - med
        teeth.append(dict(
            clip=c, t_cpa=t_cpa, zs=zs, z_cent=z_cent,
            z0=float(zs[zero_i]), dz0=float(z_cent[zero_i]),
            hit=abs(float(shifts_s[int(np.argmax(zs))])) <= 3.0,
            margin=float(zs[zero_i] - np.nanmax(zs[off_mask])),
            stft_s=t_stft / max(1, len(hour_clips)), doppler_s=dopp_s, scan_s=scan_s,
        ))

    wall_scan = time.perf_counter() - t_scan0
    total_wall = t_dec + t_stft + wall_scan

    # 3. Rigid comb = sum of centered z_i(dt) across all teeth
    Z_comb = np.sum([t["z_cent"] for t in teeth], axis=0)
    k_best = int(np.argmax(Z_comb))
    best_dt = float(shifts_s[k_best])
    comb_peak = float(Z_comb[k_best])
    bg_mean = float(np.mean(Z_comb[off_mask]))
    bg_std = float(np.std(Z_comb[off_mask]))
    bg_max = float(np.max(Z_comb[off_mask]))
    snr_sigma = (comb_peak - bg_mean) / max(bg_std, 1e-9)

    print(f"\n=== RIGID COMB TEST (Hour {args.hour}, {len(teeth)} teeth in [15, 45] min, {len(shifts_s)} shifts in ±14.5 min) ===")
    log_timing(f"comb_1h_h{args.hour}_n{len(teeth)}", teeth, total_wall)
    print(f"  Global peak: dt = {best_dt:+.1f} s  |  Z_comb = {comb_peak:.1f} vs next-highest wrong peak = {bg_max:.1f}")
    print(f"  Comb SNR   : {snr_sigma:.1f} sigma above ±14.5 min background (mean={bg_mean:.1f}, std={bg_std:.1f})")
    for t in sorted(teeth, key=lambda x: -x["dz0"]):
        c = t["clip"]
        print(f"    {c.cls:5s} {c.aircraft_type:4s} {c.slant_m:5.0f}m (t={t['t_cpa']/60:4.1f}m): z0={t['z0']:5.1f} (dz0={t['dz0']:+5.1f})")

    # 4. Plot: (1) Full ±14.5 min comb, (2) Zoom ±30 s, (3) Teeth heatmap ±30 s
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13.0, 9.2), dpi=160, gridspec_kw={"height_ratios": [1.1, 1.0, 1.35]})

    ax1.plot(shifts_s / 60.0, Z_comb, color="#1f4e79", lw=1.1)
    ax1.axvline(0.0, color="#d62728", ls="--", lw=1.2, alpha=0.8, label="Expected dt = 0")
    ax1.scatter([best_dt / 60.0], [comb_peak], color="#d62728", s=60, zorder=5,
                label=f"Global peak: dt = {best_dt:+.1f} s (Z = {comb_peak:.1f}, {snr_sigma:.1f}σ)")
    ax1.axhline(bg_max, color="#888", ls=":", lw=1.1, label=f"Highest wrong peak = {bg_max:.1f}")
    ax1.set_xlim(-14.5, 14.5)
    ax1.set_xlabel("Rigid comb time shift dt (minutes)")
    ax1.set_ylabel("Comb score Σ (z_i − med_i)")
    ax1.set_title(f"Full ±14.5 min Rigid-Comb Scan ({len(teeth)} aircraft moved together as one comb)", fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.8)

    zm = np.abs(shifts_s) <= 30.0
    ax2.plot(shifts_s[zm], Z_comb[zm], "o-", ms=3.5, lw=1.8, color="#1f4e79")
    ax2.axvline(0.0, color="#d62728", ls="--", lw=1.4, label="dt = 0 s")
    ax2.scatter([best_dt], [comb_peak], color="#d62728", s=65, zorder=5, label=f"Peak dt = {best_dt:+.1f} s")
    ax2.set_xlim(-30, 30)
    ax2.set_xlabel("Rigid comb time shift dt (seconds)")
    ax2.set_ylabel("Comb score")
    ax2.set_title("Zoomed ±30 s Around True Clock", fontweight="bold")
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.8)

    ordered = sorted(teeth, key=lambda x: -x["dz0"])
    mat = np.vstack([t["z_cent"][zm] for t in ordered])
    im = ax3.imshow(
        mat, aspect="auto", cmap="magma", interpolation="nearest",
        extent=[shifts_s[zm][0], shifts_s[zm][-1], len(ordered) - 0.5, -0.5],
        vmin=0.0, vmax=np.percentile(mat, 99.0),
    )
    ax3.axvline(0.0, color="#00f5ff", ls="--", lw=1.4)
    ax3.set_yticks(range(len(ordered)))
    ax3.set_yticklabels([f"{t['clip'].cls[:3]} {t['clip'].aircraft_type} ({t['clip'].slant_m:.0f}m)" for t in ordered], fontsize=7.8)
    ax3.set_xlabel("Rigid comb time shift dt (seconds)")
    ax3.set_title("Individual Comb Teeth (each row = 1 aircraft, sorted by contribution at dt=0)", fontweight="bold")
    fig.colorbar(im, ax=ax3, label="z_i(dt) − median_i", pad=0.01)

    fig.suptitle(f"Rigid-Comb 1-Hour Localization — 81zxtE82Eik Hour {args.hour}: Peak at dt = {best_dt:+.1f} s ({snr_sigma:.1f}σ)",
                 fontsize=12.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path = OUT_DIR / f"comb_hour{args.hour}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
