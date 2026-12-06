"""Fast visual error diagnostic, stage timing logger, and binning ablation on the 45-pass NYC benchmark.

Usage:
  uv run python -m experiments.bench [--n-per-class 15]
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from earshot.core.audio import Spectrogram, make_spectrogram
from .dataset import MIC_XYZ, PassClip, build_or_load_bench
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan

OUT_DIR = Path("out")
TIMINGS_CSV = OUT_DIR / "timings.csv"
SHIFTS_S = np.arange(-25.0, 25.01, 0.5)
ZERO_IDX = int(np.argmin(np.abs(SHIFTS_S)))
OFF_MASK = np.abs(SHIFTS_S) >= 10.0

PER_CLASS_CFG = {
    "prop":  dict(nperseg=4096, window=25.0, n_harm=8, f_lo=50.0,  f_hi=300.0),
    "rotor": dict(nperseg=2048, window=25.0, n_harm=6, f_lo=60.0,  f_hi=400.0),
    "jet":   dict(nperseg=512,  window=12.0, n_harm=1, f_lo=300.0, f_hi=3000.0),
}


def eval_clip(
    clip: PassClip,
    nperseg: int = 2048,
    hop: int | None = None,
    nfft: int | None = None,
    window: float = 25.0,
    n_harm: int = 4,
    f_lo: float = 60.0,
    f_hi: float = 800.0,
    subtract_median: bool = False,
) -> dict:
    """Evaluate one cached clip and record exact stage timings (stft_s, doppler_s, scan_s)."""
    hop = nperseg // 2 if hop is None else hop
    t0 = time.perf_counter()
    spec = make_spectrogram(clip.audio, nperseg=nperseg, hop=hop, nfft=nfft)
    if subtract_median:
        lp = np.ascontiguousarray(spec.logpow - np.median(spec.logpow, axis=0, keepdims=True), dtype=np.float32)
        spec = Spectrogram(spec.t, spec.f, lp)
    t1 = time.perf_counter()
    fidx, ratio, slant = predict_doppler(clip.track, MIC_XYZ, clip.clip_start_utc, spec.t, window_half_s=window)
    t2 = time.perf_counter()
    if len(fidx) < 10:
        return dict(
            clip=clip, spec=spec, fidx=fidx, ratio=ratio, slant=slant, t_cpa_heard=50.0,
            zs=np.zeros_like(SHIFTS_S), z0=0.0, z_max=0.0, best_dt=0.0, f0_at_0=np.nan,
            f0_at_best=np.nan, bg_p95=0.0, margin=0.0, hit=False,
            stft_s=t1 - t0, doppler_s=t2 - t1, scan_s=0.0,
        )
    zs, f0s = time_scan(spec, fidx, ratio, SHIFTS_S, f_lo=f_lo, f_hi=f_hi, n_harm=n_harm)
    t3 = time.perf_counter()

    k_best = int(np.argmax(zs))
    z0 = float(zs[ZERO_IDX])
    z_max = float(zs[k_best])
    best_dt = float(SHIFTS_S[k_best])
    bg_p95 = float(np.nanpercentile(zs[OFF_MASK], 95))
    margin = z0 - bg_p95
    hit = abs(best_dt) <= 2.0
    t_cpa_heard = float(spec.t[fidx[int(np.argmin(slant))]])
    return dict(
        clip=clip, spec=spec, fidx=fidx, ratio=ratio, slant=slant, t_cpa_heard=t_cpa_heard, zs=zs,
        z0=z0, z_max=z_max, best_dt=best_dt, f0_at_0=float(f0s[ZERO_IDX]),
        f0_at_best=float(f0s[k_best]), bg_p95=bg_p95, margin=margin, hit=hit,
        stft_s=t1 - t0, doppler_s=t2 - t1, scan_s=t3 - t2,
    )


def log_timing(label: str, results: list[dict], wall_s: float) -> None:
    """Append timing & accuracy metrics to out/timings.csv and print a concise breakdown."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n = len(results)
    stft_s = sum(r["stft_s"] for r in results)
    dopp_s = sum(r["doppler_s"] for r in results)
    scan_s = sum(r["scan_s"] for r in results)
    hits = sum(r["hit"] for r in results)
    mean_m = float(np.mean([r["margin"] for r in results])) if n else 0.0

    write_header = not TIMINGS_CSV.exists()
    with open(TIMINGS_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["utc", "label", "n_passes", "wall_s", "ms_per_pass", "stft_s", "doppler_s", "scan_s", "hits", "hit_pct", "mean_margin"])
        w.writerow([
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            label, n, round(wall_s, 3), round(1000 * wall_s / max(1, n), 1),
            round(stft_s, 3), round(dopp_s, 3), round(scan_s, 3),
            hits, round(100 * hits / max(1, n), 1), round(mean_m, 2),
        ])
    print(f"  [Timing] {label}: {wall_s:.2f}s total ({1000*wall_s/max(1,n):.1f} ms/pass) "
          f"| STFT={stft_s:.2f}s, Doppler={dopp_s:.2f}s, Scan={scan_s:.2f}s")


def plot_misses(
    results: list[dict],
    out_path: Path,
    title: str,
    n_harm_by_cls: dict[str, int] | None = None,
    max_show: int = 8,
    sort_by: str = "distance",
) -> None:
    """Plot zoomed-in color spectrogram + CPA line + z(dt) for MISSES (closest or highest z0 first)."""
    key_fn = (lambda r: r["clip"].slant_m) if sort_by == "distance" else (lambda r: -r["z0"])
    misses = sorted([r for r in results if not r["hit"]], key=key_fn)
    if not misses:
        print("0 misses — nothing to plot!")
        return
    shown = misses[:max_show]
    fig, axes = plt.subplots(
        len(shown), 2, figsize=(13.5, 2.9 * len(shown)),
        gridspec_kw={"width_ratios": [1.65, 1.0]}, dpi=160, squeeze=False,
    )
    for row, r in enumerate(shown):
        ax_s, ax_z = axes[row]
        c = r["clip"]
        spec, fidx, ratio = r["spec"], r["fidx"], r["ratio"]
        nh = (n_harm_by_cls or {}).get(c.cls, 4)
        t_sub = spec.t[fidx]
        f_top = 1500.0 if c.cls == "jet" else 600.0
        fmask = (spec.f >= 40.0) & (spec.f <= f_top)
        sub = spec.logpow[fidx][:, fmask].T
        ax_s.imshow(
            sub, origin="lower", aspect="auto", cmap="magma",
            extent=[t_sub[0], t_sub[-1], spec.f[fmask][0], spec.f[fmask][-1]],
            vmin=np.percentile(sub, 10), vmax=np.percentile(sub, 99.5),
        )
        ax_s.axvline(r["t_cpa_heard"], color="#ffffff", ls="-.", lw=1.3, alpha=0.9, label="Closest pass (CPA)")
        for h in range(1, nh + 1):
            ax_s.plot(t_sub, h * r["f0_at_0"] * ratio, "--", color="#00f5ff", lw=1.4, alpha=0.95,
                      label="Predicted at dt=0" if h == 1 else None)
            ax_s.plot(t_sub + r["best_dt"], h * r["f0_at_best"] * ratio, ":", color="#76ff03", lw=1.6, alpha=0.95,
                      label=f"Wrong peak (dt={r['best_dt']:+.1f}s)" if h == 1 else None)
        ax_s.set_xlim(t_sub[0], t_sub[-1])
        ax_s.set_ylim(40.0, f_top)
        ax_s.set_ylabel("Freq (Hz)")
        ax_s.set_title(
            f"[{c.cls.upper()}] {c.aircraft_type} ({c.hex}, {c.slant_m:.0f}m, h{c.hour}) — "
            f"f0@0={r['f0_at_0']:.0f}Hz, f0@peak={r['f0_at_best']:.0f}Hz",
            fontweight="bold", fontsize=9.8, color="#b3261e",
        )
        leg = ax_s.legend(loc="upper right", fontsize=8.0, facecolor="#111111", edgecolor="#888888", framealpha=0.78)
        for txt in leg.get_texts():
            txt.set_color("white")

        ax_z.plot(SHIFTS_S, r["zs"], color="#1f4e79", lw=1.8)
        ax_z.axvline(0.0, color="#d62728", ls="--", lw=1.4, label=f"dt=0 (z={r['z0']:.1f}, m={r['margin']:+.1f})")
        ax_z.scatter([r["best_dt"]], [r["z_max"]], color="#0088cc", s=55, zorder=5,
                     label=f"peak dt={r['best_dt']:+.1f}s (z={r['z_max']:.1f})")
        ax_z.set_ylabel("Contrast z")
        ax_z.grid(True, ls=":", alpha=0.6)
        ax_z.legend(loc="upper right", fontsize=8.0)
        if row == len(shown) - 1:
            ax_s.set_xlabel("Clip time (s)")
            ax_z.set_xlabel("Time shift dt (s)")

    fig.suptitle(f"{title} (showing top {len(shown)} of {len(misses)} misses / {len(results)} passes)",
                 fontsize=12.2, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


DIST_BINS = [
    ("< 900 m", 0.0, 900.0),
    ("900–1100 m", 900.0, 1100.0),
    ("1100–1250 m", 1100.0, 1250.0),
    ("1250–1400 m", 1250.0, 1400.0),
    ("≥ 1400 m", 1400.0, 1e9),
]


def print_distance_breakdown(results: list[dict]) -> None:
    print("\n  Slant-distance breakdown (|dt| <= 2s):")
    for label, lo, hi in DIST_BINS:
        sub = [r for r in results if lo <= r["clip"].slant_m < hi]
        if not sub:
            continue
        hits = sum(r["hit"] for r in sub)
        parts = []
        for cls in ("prop", "rotor", "jet"):
            csub = [r for r in sub if r["clip"].cls == cls]
            if csub:
                parts.append(f"{cls}:{sum(r['hit'] for r in csub)}/{len(csub)}")
        print(f"    {label:12s}: {hits:3d}/{len(sub):3d} ({100*hits/len(sub):5.1f}%)  |  {', '.join(parts)}")


def plot_hits_by_distance(
    res_a: list[dict],
    res_b: list[dict],
    out_path: Path,
    name_a: str = "Uniform harm (prop:8h, rotor:6h)",
    name_b: str = "Per-harm L2 (prop:8h, rotor:8h)",
) -> None:
    """Two-panel bar plot: (1) Overall hit rate by slant distance (A vs B), (2) Per-class hit rate for B."""
    labels = [b[0] for b in DIST_BINS]
    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160, sharey=True)

    # Panel 1: A vs B
    w = 0.36
    for offset, res, name, color in [
        (-w / 2, res_a, name_a, "#8c9ba5"),
        (+w / 2, res_b, name_b, "#1f77b4"),
    ]:
        rates, texts = [], []
        for _, lo, hi in DIST_BINS:
            sub = [r for r in res if lo <= r["clip"].slant_m < hi]
            h = sum(r["hit"] for r in sub)
            rates.append(100.0 * h / len(sub) if sub else 0.0)
            texts.append(f"{h}/{len(sub)}")
        bars = ax1.bar(x + offset, rates, width=w, label=name, color=color, edgecolor="#222222", lw=0.6)
        for bar, txt in zip(bars, texts):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, txt,
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Timing Hit Rate (|dt| ≤ 2 s, %)")
    ax1.set_title("Overall Hit Rate by Slant Distance", fontweight="bold")
    ax1.grid(axis="y", ls=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Per-class breakdown for res_b
    w2 = 0.25
    for offset, cls, color in [
        (-w2, "prop", "#ff7f0e"),
        (0.0, "rotor", "#2ca02c"),
        (+w2, "jet", "#d62728"),
    ]:
        rates, texts = [], []
        for _, lo, hi in DIST_BINS:
            sub = [r for r in res_b if r["clip"].cls == cls and lo <= r["clip"].slant_m < hi]
            h = sum(r["hit"] for r in sub)
            rates.append(100.0 * h / len(sub) if sub else 0.0)
            texts.append(f"{h}/{len(sub)}" if sub else "")
        bars = ax2.bar(x + offset, rates, width=w2, label=cls.capitalize(), color=color, edgecolor="#222222", lw=0.6)
        for bar, txt in zip(bars, texts):
            if txt:
                ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, txt,
                         ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_title(f"Per-Class Hit Rate ({name_b})", fontweight="bold")
    ax2.grid(axis="y", ls=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.8)

    fig.suptitle(f"NYC 81zxtE82Eik ({len(res_b)} passes) — Timing Hit Rate vs Slant Distance",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _print_breakdown(results: list[dict]) -> None:
    for cls in ("prop", "rotor", "jet", "other"):
        sub = [r for r in results if r["clip"].cls == cls]
        if not sub:
            continue
        hits = sum(r["hit"] for r in sub)
        print(f"  {cls:5s}: {hits:3d}/{len(sub):3d} ({100*hits/len(sub):4.1f}%) hits (|dt|<=2s), "
              f"mean margin = {np.mean([r['margin'] for r in sub]):+.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-per-class", type=int, default=0, help="Passes per class (0 = ALL passes)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_load0 = time.perf_counter()
    clips = build_or_load_bench(n_per_class=args.n_per_class or None)
    print(f"Loaded {len(clips)} cached passes in {time.perf_counter() - t_load0:.2f} s.")

    # 1. Per-class + median subtraction (updated harmonics: prop:8h, rotor:6h, jet:1h)
    t0 = time.perf_counter()
    v2_res = [eval_clip(c, subtract_median=True, **PER_CLASS_CFG.get(c.cls, PER_CLASS_CFG["rotor"])) for c in clips]
    wall_v2 = time.perf_counter() - t0
    print("\n=== PER-CLASS + MEDSUB v2 (prop:8h, rotor:6h, jet:1h — uniform mean) ===")
    log_timing(f"per_class_medsub_v2_n{len(clips)}", v2_res, wall_v2)
    _print_breakdown(v2_res)
    print_distance_breakdown(v2_res)

    # 2. Per-class + median subtraction + per-harmonic L2 GLRT (prop:8h, rotor:8h, jet:1h)
    l2_cfg = {**PER_CLASS_CFG, "rotor": {**PER_CLASS_CFG["rotor"], "n_harm": 8}}
    t0 = time.perf_counter()
    l2_res = [eval_clip(c, subtract_median=True, per_harm_l2=True, **l2_cfg.get(c.cls, l2_cfg["rotor"])) for c in clips]
    wall_l2 = time.perf_counter() - t0
    print("\n=== PER-CLASS + MEDSUB + PER-HARM L2 (prop:8h, rotor:8h, jet:1h) ===")
    log_timing(f"per_class_medsub_l2_n{len(clips)}", l2_res, wall_l2)
    _print_breakdown(l2_res)
    print_distance_breakdown(l2_res)

    # Pick winner for closest-misses plot
    best_res, best_name, nh_map = (
        (l2_res, "Per-harm L2 (prop:8h, rotor:8h, jet:1h)", {"prop": 8, "rotor": 8, "jet": 1})
        if sum(r["hit"] for r in l2_res) >= sum(r["hit"] for r in v2_res)
        else (v2_res, "Uniform harm (prop:8h, rotor:6h, jet:1h)", {"prop": 8, "rotor": 6, "jet": 1})
    )

    out_bar = OUT_DIR / "hits_by_distance.png"
    plot_hits_by_distance(v2_res, l2_res, out_bar)
    out_miss = OUT_DIR / "misses_closest.png"
    plot_misses(best_res, out_miss, f"CLOSEST misses on ALL {len(clips)} NYC passes ({best_name})",
                n_harm_by_cls=nh_map, max_show=8, sort_by="distance")
    print(f"\nTimings logged -> {TIMINGS_CSV}")
    print(f"Distance plot  -> {out_bar}")
    print(f"Closest misses -> {out_miss}")


if __name__ == "__main__":
    main()
