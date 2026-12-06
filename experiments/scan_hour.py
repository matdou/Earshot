"""Blind 1-hour localization test on NYC stream 81zxtE82Eik.

For every aircraft pass in a given hour, scan its predicted Doppler curve across
EVERY 1-second timestamp in the full 3,600 s audio (no prior timestamp given)
and check whether the global maximum lands at dt = 0.

Usage:
  uv run python -m experiments.scan_hour [--hour 0] [--step 1.0]
"""
from __future__ import annotations

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from earshot.core.audio import FS, Spectrogram, decode_audio, make_spectrogram
from .bench import OUT_DIR, log_timing
from .dataset import AUDIO_PATH, CLOCKS_CSV, MIC_XYZ, STREAM_ID, build_or_load_bench
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan

BEST_CFG = {
    "prop":  dict(nperseg=4096, hop=2048, nfft=4096, window=25.0, n_harm=8, f_lo=50.0,  f_hi=300.0),
    "rotor": dict(nperseg=4096, hop=1024, nfft=8192, window=25.0, n_harm=6, f_lo=60.0,  f_hi=400.0),
    "jet":   dict(nperseg=512,  hop=128,  nfft=512,  window=12.0, n_harm=1, f_lo=300.0, f_hi=3000.0),
}
COLORS = {"prop": "#ff7f0e", "rotor": "#2ca02c", "jet": "#d62728", "other": "#7f7f7f"}


def _medsub_spec(audio: np.ndarray, cfg: dict) -> Spectrogram:
    s = make_spectrogram(audio, fs=FS, nperseg=cfg["nperseg"], hop=cfg["hop"], nfft=cfg["nfft"])
    lp = np.ascontiguousarray(s.logpow - np.median(s.logpow, axis=0, keepdims=True), dtype=np.float32)
    return Spectrogram(s.t, s.f, lp)


def plot_hour_summary(results: list[dict], hour: int, out_path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)

    # Panel 1: z(true) vs max z(wrong moment in the entire 1-hour audio)
    lim = max(max(r["z0"] for r in results), max(r["z_wrong_max"] for r in results)) * 1.08
    ax1.plot([0, lim], [0, lim], "--", color="#555", lw=1.2, label="Global 1h win threshold (y = x)")
    for cls in ("prop", "rotor", "jet", "other"):
        sub = [r for r in results if r["clip"].cls == cls]
        if not sub:
            continue
        ax1.scatter(
            [r["z_wrong_max"] for r in sub], [r["z0"] for r in sub],
            c=COLORS[cls], s=58, edgecolors="#111", lw=0.6, alpha=0.9,
            label=f"{cls.capitalize()} ({sum(r['hit'] for r in sub)}/{len(sub)} hits)",
        )
    ax1.set_xlim(0, lim)
    ax1.set_ylim(0, lim)
    ax1.set_xlabel("Best WRONG-moment contrast z in full 1-hour audio (|dt| > 10 s)")
    ax1.set_ylabel("True-moment contrast z (at dt = 0)")
    ax1.set_title(f"Hour {hour}: True Moment vs Best False Alarm in 3,600 s", fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Timing error distribution for hits / near-hits (|dt| <= 10 s) -> exposes any clock error!
    near = [r["best_dt"] for r in results if abs(r["best_dt"]) <= 10.0]
    bins = np.arange(-10.5, 10.6, 1.0)
    ax2.hist(near, bins=bins, color="#1f77b4", edgecolor="#111", lw=0.7, alpha=0.85)
    ax2.axvline(0.0, color="#d62728", ls="--", lw=1.6, label="dt = 0 s (expected)")
    if near:
        med = float(np.median(near))
        ax2.axvline(med, color="#2ca02c", ls="-.", lw=1.6, label=f"median dt = {med:+.1f} s (n={len(near)})")
    ax2.set_xlabel("Global 1-hour argmax timing error dt (s)")
    ax2.set_ylabel("Number of passes")
    ax2.set_title(f"Hour {hour}: Timing Error of Near-Zero Peaks (|dt| ≤ 10 s)", fontweight="bold")
    ax2.grid(axis="y", ls=":", alpha=0.6)
    ax2.legend(fontsize=8.5)

    hits = sum(r["hit"] for r in results)
    fig.suptitle(f"Blind 1-Hour Scan — 81zxtE82Eik Hour {hour}: {hits}/{len(results)} ({100*hits/len(results):.1f}%) Global Hits (|dt| ≤ 3 s)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_hour_misses(results: list[dict], hour: int, out_path, max_show: int = 8) -> None:
    """Show closest 1-hour misses: color spectrogram at true time + full 3,600 s scan curve."""
    misses = sorted([r for r in results if not r["hit"]], key=lambda r: r["clip"].slant_m)
    if not misses:
        print("0 misses in this hour!")
        return
    shown = misses[:max_show]
    fig, axes = plt.subplots(
        len(shown), 2, figsize=(14.0, 2.9 * len(shown)),
        gridspec_kw={"width_ratios": [1.45, 1.25]}, dpi=160, squeeze=False,
    )
    for row, r in enumerate(shown):
        ax_s, ax_z = axes[row]
        c = r["clip"]
        spec, fidx, ratio = r["spec"], r["fidx"], r["ratio"]
        nh = BEST_CFG.get(c.cls, BEST_CFG["rotor"])["n_harm"]
        t_sub = spec.t[fidx]
        f_top = 1500.0 if c.cls == "jet" else 600.0
        fmask = (spec.f >= 40.0) & (spec.f <= f_top)
        sub = spec.logpow[fidx][:, fmask].T
        ax_s.imshow(
            sub, origin="lower", aspect="auto", cmap="magma",
            extent=[t_sub[0], t_sub[-1], spec.f[fmask][0], spec.f[fmask][-1]],
            vmin=np.percentile(sub, 10), vmax=np.percentile(sub, 99.5),
        )
        ax_s.axvline(r["t_cpa_true"], color="#ffffff", ls="-.", lw=1.3, alpha=0.9, label="Closest pass (CPA)")
        for h in range(1, nh + 1):
            ax_s.plot(t_sub, h * r["f0_at_0"] * ratio, "--", color="#00f5ff", lw=1.3, alpha=0.95,
                      label="Predicted at dt=0" if h == 1 else None)
        ax_s.set_xlim(t_sub[0], t_sub[-1])
        ax_s.set_ylim(40.0, f_top)
        ax_s.set_ylabel("Freq (Hz)")
        ax_s.set_title(
            f"[{c.cls.upper()}] {c.aircraft_type} ({c.hex}, {c.slant_m:.0f}m) — "
            f"true t={r['t_cpa_true']:.0f}s (z={r['z0']:.1f}, rank {r['pct_rank']:.1f}%)",
            fontweight="bold", fontsize=9.5, color="#b3261e",
        )
        leg = ax_s.legend(loc="upper right", fontsize=7.8, facecolor="#111", edgecolor="#888", framealpha=0.78)
        for txt in leg.get_texts():
            txt.set_color("white")

        t_cand = r["t_cpa_true"] + r["shifts_s"]
        ax_z.plot(t_cand / 60.0, r["zs"], color="#1f4e79", lw=1.0, alpha=0.85)
        ax_z.axvline(r["t_cpa_true"] / 60.0, color="#d62728", ls="--", lw=1.4,
                     label=f"True t={r['t_cpa_true']/60:.1f}m (z={r['z0']:.1f})")
        t_best = r["t_cpa_true"] + r["best_dt"]
        ax_z.scatter([t_best / 60.0], [r["z_max"]], color="#00aa44", s=50, zorder=5,
                     label=f"Global max t={t_best/60:.1f}m (dt={r['best_dt']:+.0f}s, z={r['z_max']:.1f})")
        ax_z.set_xlim(0, 60)
        ax_z.set_ylabel("Contrast z")
        ax_z.grid(True, ls=":", alpha=0.6)
        ax_z.legend(loc="upper right", fontsize=7.8)
        if row == len(shown) - 1:
            ax_s.set_xlabel("Audio time in hour (s)")
            ax_z.set_xlabel("Candidate time in 1-hour audio (minutes)")

    fig.suptitle(f"Blind 1-Hour Scan — CLOSEST misses in Hour {hour} ({len(misses)} misses / {len(results)} passes)",
                 fontsize=12.2, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hour", type=int, default=0, help="Hour index in 81zxtE82Eik (0..9)")
    ap.add_argument("--step", type=float, default=1.0, help="Time scan step across the 1-hour audio (s)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clocks = pd.read_csv(CLOCKS_CSV).set_index(["id", "hour"])
    hour_start_utc = float(clocks.loc[(STREAM_ID, args.hour), "start_unix"])

    all_clips = build_or_load_bench(n_per_class=None)
    clips = [c for c in all_clips if c.hour == args.hour]
    print(f"Hour {args.hour}: {len(clips)} passes (" +
          ", ".join(f"{k}={sum(c.cls == k for c in clips)}" for k in ("prop", "rotor", "jet", "other")) + ")")

    # 1. Decode 1-hour audio once & compute 3 per-class spectrograms once
    t_dec0 = time.perf_counter()
    audio = decode_audio(AUDIO_PATH, offset_s=args.hour * 3600.0, duration_s=3600.0, fs=FS)
    t_dec = time.perf_counter() - t_dec0

    t_stft0 = time.perf_counter()
    specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in BEST_CFG.items()}
    t_stft = time.perf_counter() - t_stft0
    print(f"Decoded 1h audio in {t_dec:.2f} s; built 3 per-class 1h spectrograms in {t_stft:.2f} s.")

    # 2. Blind 1-hour scan for every pass in this hour
    results: list[dict] = []
    t_scan_all0 = time.perf_counter()
    for c in clips:
        cfg = BEST_CFG.get(c.cls, BEST_CFG["rotor"])
        spec = specs.get(c.cls, specs["rotor"])
        t_d0 = time.perf_counter()
        fidx, ratio, slant = predict_doppler(c.track, MIC_XYZ, hour_start_utc, spec.t, window_half_s=cfg["window"])
        dopp_s = time.perf_counter() - t_d0
        if len(fidx) < 10:
            continue
        t_cpa_true = float(spec.t[fidx[int(np.argmin(slant))]])
        margin_edge = cfg["window"] + 2.0
        t_cands = np.arange(margin_edge, 3600.0 - margin_edge, args.step)
        shifts_s = t_cands - t_cpa_true
        # Ensure exact dt=0 is included
        shifts_s = np.sort(np.unique(np.append(shifts_s, 0.0)))
        zero_i = int(np.argmin(np.abs(shifts_s)))

        t_s0 = time.perf_counter()
        zs, f0s = time_scan(spec, fidx, ratio, shifts_s, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
        scan_s = time.perf_counter() - t_s0

        k_best = int(np.argmax(zs))
        best_dt = float(shifts_s[k_best])
        z0 = float(zs[zero_i])
        z_max = float(zs[k_best])
        wrong_mask = np.abs(shifts_s) > 10.0
        z_wrong_max = float(np.nanmax(zs[wrong_mask]))
        pct_rank = float(100.0 * np.mean(zs[wrong_mask] < z0))
        hit = abs(best_dt) <= 3.0
        results.append(dict(
            clip=c, spec=spec, fidx=fidx, ratio=ratio, t_cpa_true=t_cpa_true,
            shifts_s=shifts_s, zs=zs, z0=z0, z_max=z_max, z_wrong_max=z_wrong_max,
            best_dt=best_dt, f0_at_0=float(f0s[zero_i]), f0_at_best=float(f0s[k_best]),
            margin=z0 - z_wrong_max, pct_rank=pct_rank, hit=hit,
            stft_s=t_stft / max(1, len(clips)), doppler_s=dopp_s, scan_s=scan_s,
        ))
        status = "HIT " if hit else "MISS"
        print(f"  [{status}] {c.cls:5s} {c.aircraft_type:4s} {c.slant_m:5.0f}m | "
              f"dt={best_dt:+6.1f}s | z0={z0:5.1f} vs wrong_max={z_wrong_max:5.1f} (rank {pct_rank:5.1f}%) | {scan_s:.2f}s")

    wall_scan = time.perf_counter() - t_scan_all0
    total_wall = t_dec + t_stft + wall_scan
    print(f"\n=== BLIND 1-HOUR SCAN SUMMARY (Hour {args.hour}, {len(results)} passes, ~{len(results[0]['shifts_s'])} shifts/pass) ===")
    log_timing(f"blind_1h_h{args.hour}_step{args.step}", results, total_wall)
    hits = sum(r["hit"] for r in results)
    print(f"  TOTAL: {hits}/{len(results)} ({100*hits/len(results):.1f}%) global 1-hour hits (|dt| <= 3 s)")
    for cls in ("prop", "rotor", "jet", "other"):
        sub = [r for r in results if r["clip"].cls == cls]
        if sub:
            h = sum(r["hit"] for r in sub)
            print(f"    {cls:5s}: {h:2d}/{len(sub):2d} ({100*h/len(sub):5.1f}%), median rank={np.median([r['pct_rank'] for r in sub]):.1f}%")
    near = [r["best_dt"] for r in results if abs(r["best_dt"]) <= 10.0]
    if near:
        print(f"  Clock check (|dt| <= 10 s, n={len(near)}): median dt = {np.median(near):+.2f} s, mean dt = {np.mean(near):+.2f} s")

    out_sum = OUT_DIR / f"hour{args.hour}_summary.png"
    out_miss = OUT_DIR / f"hour{args.hour}_misses.png"
    plot_hour_summary(results, args.hour, out_sum)
    plot_hour_misses(results, args.hour, out_miss, max_show=8)
    print(f"Saved -> {out_sum}")
    print(f"Saved -> {out_miss}")


if __name__ == "__main__":
    main()
