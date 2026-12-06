"""2D STFT bin-size ablation on all NYC passes:
  A) Bigger & smaller window sizes: nperseg in [256 .. 16384] (df = 31.3 Hz down to 0.49 Hz)
  B) Smaller bins in frequency (nfft=2x, 4x), in time (hop=nperseg//4), and in BOTH directions.

Usage:
  uv run python -m experiments.ablate_bins
"""
from __future__ import annotations

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from earshot.core.audio import FS
from .bench import OUT_DIR, PER_CLASS_CFG, eval_clip, log_timing, plot_misses
from .dataset import build_or_load_bench

NPERSEG_GRID = [256, 512, 1024, 2048, 4096, 8192, 16384]
CLASSES = ("prop", "rotor", "jet")
COLORS = {"prop": "#ff7f0e", "rotor": "#2ca02c", "jet": "#d62728"}


def _eval_cls(clips, cls: str, nperseg: int, hop_div: int = 2, nfft_mul: int = 1) -> tuple[list[dict], float]:
    cfg = {**PER_CLASS_CFG[cls], "nperseg": nperseg, "hop": nperseg // hop_div, "nfft": nperseg * nfft_mul}
    t0 = time.perf_counter()
    res = [eval_clip(c, subtract_median=True, **cfg) for c in clips]
    return res, time.perf_counter() - t0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips = build_or_load_bench(n_per_class=None)
    by_cls = {cls: [c for c in clips if c.cls == cls] for cls in CLASSES}
    print(f"Loaded {len(clips)} passes (" + ", ".join(f"{k}={len(v)}" for k, v in by_cls.items()) + ").")

    # --- Sweep A: nperseg from 256 (31.3 Hz) to 16384 (0.49 Hz) ---
    sweep_a: dict[str, list[dict]] = {cls: [] for cls in CLASSES}
    best_nperseg: dict[str, int] = {}
    print("\n=== SWEEP A: Window / Frequency Bin Size (50% overlap) ===")
    for cls in CLASSES:
        print(f"\n[{cls.upper()} n={len(by_cls[cls])}]")
        best_key = (-1, -1e9)
        for nps in NPERSEG_GRID:
            res, wall = _eval_cls(by_cls[cls], cls, nps, hop_div=2, nfft_mul=1)
            hits = sum(r["hit"] for r in res)
            pct = 100.0 * hits / len(res)
            mm = float(np.mean([r["margin"] for r in res]))
            df = FS / nps
            dt_ms = 1000.0 * (nps // 2) / FS
            log_timing(f"binsA_{cls}_n{nps}", res, wall)
            print(f"    nperseg={nps:5d} (df={df:5.2f} Hz, dt={dt_ms:5.0f} ms): {hits:3d}/{len(res):3d} ({pct:5.1f}%), margin={mm:+.2f}")
            sweep_a[cls].append(dict(nps=nps, df=df, hits=hits, n=len(res), pct=pct, margin=mm, wall=wall))
            if (hits, mm) > best_key:
                best_key = (hits, mm)
                best_nperseg[cls] = nps

    # --- Sweep B: Smaller bins in freq (nfft=2x,4x), time (hop=1/4), and BOTH ---
    variants = [
        ("base\n(1x f, 1/2 t)", 2, 1),
        ("2x finer freq\n(nfft=2x)", 2, 2),
        ("4x finer freq\n(nfft=4x)", 2, 4),
        ("2x finer time\n(hop=1/4)", 4, 1),
        ("BOTH finer\n(2x f, 1/4 t)", 4, 2),
    ]
    sweep_b: dict[str, list[dict]] = {cls: [] for cls in CLASSES}
    best_res_all: list[dict] = []
    print("\n=== SWEEP B: Smaller Bins in Freq, Time, and BOTH (at each class's best nperseg) ===")
    for cls in CLASSES:
        nps = best_nperseg[cls]
        print(f"\n[{cls.upper()} best nperseg={nps} (df={FS/nps:.2f} Hz)]")
        best_v_key = (-1, -1e9)
        best_v_res: list[dict] = []
        for label, hdiv, fmul in variants:
            res, wall = _eval_cls(by_cls[cls], cls, nps, hop_div=hdiv, nfft_mul=fmul)
            hits = sum(r["hit"] for r in res)
            pct = 100.0 * hits / len(res)
            mm = float(np.mean([r["margin"] for r in res]))
            tag = label.replace("\n", " ")
            log_timing(f"binsB_{cls}_n{nps}_h{hdiv}_f{fmul}", res, wall)
            print(f"    {tag:26s} (df={FS/(nps*fmul):5.2f} Hz, dt={1000*(nps//hdiv)/FS:5.0f} ms): "
                  f"{hits:3d}/{len(res):3d} ({pct:5.1f}%), margin={mm:+.2f}")
            sweep_b[cls].append(dict(label=label, hits=hits, n=len(res), pct=pct, margin=mm, wall=wall))
            if (hits, mm) > best_v_key:
                best_v_key = (hits, mm)
                best_v_res = res
        best_res_all.extend(best_v_res)

    # --- Plot Sweep A + Sweep B ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)
    dfs = [FS / n for n in NPERSEG_GRID]
    for cls in CLASSES:
        ax1.plot(dfs, [d["pct"] for d in sweep_a[cls]], "o-", lw=2.0, color=COLORS[cls], label=f"{cls.capitalize()} (n={len(by_cls[cls])})")
        ax2.plot(dfs, [d["margin"] for d in sweep_a[cls]], "o-", lw=2.0, color=COLORS[cls], label=cls.capitalize())
    for ax, ylab, ttl in [
        (ax1, "Timing Hit Rate (|dt| ≤ 2 s, %)", "A1. Hit Rate vs Freq Bin Size df"),
        (ax2, "Mean Contrast Margin (z0 - p95)", "A2. Contrast Margin vs Freq Bin Size df"),
    ]:
        ax.set_xscale("log", base=2)
        ax.invert_xaxis()  # bigger bins on left -> smaller freq bins on right
        ax.set_xticks(dfs)
        ax.set_xticklabels([f"{d:.1f}" if d < 2 else f"{d:.0f}" for d in dfs], fontsize=8.5)
        ax.set_xlabel("Frequency bin size df (Hz)  [smaller →]")
        ax.set_ylabel(ylab)
        ax.set_title(ttl, fontweight="bold")
        ax.grid(True, ls=":", alpha=0.6)
        ax.legend(fontsize=8.5)

    x = np.arange(len(variants))
    w = 0.25
    for i, cls in enumerate(CLASSES):
        vals = [d["pct"] for d in sweep_b[cls]]
        bars = ax3.bar(x + (i - 1) * w, vals, width=w, color=COLORS[cls], edgecolor="#222", lw=0.6,
                       label=f"{cls.capitalize()} (nps={best_nperseg[cls]})")
        for b, d in zip(bars, sweep_b[cls]):
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{d['pct']:.0f}%",
                     ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels([v[0] for v in variants], fontsize=7.8)
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("Timing Hit Rate (%)")
    ax3.set_title("B. Finer Freq (nfft) & Time (hop) Bins", fontweight="bold")
    ax3.grid(axis="y", ls=":", alpha=0.6)
    ax3.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(f"2D STFT Bin-Size Ablation on ALL {len(best_res_all)} NYC Passes (81zxtE82Eik)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_ab = OUT_DIR / "ablation_bins_285.png"
    fig.savefig(out_ab, dpi=160)
    plt.close(fig)

    out_miss = OUT_DIR / "misses_best_bins.png"
    plot_misses(best_res_all, out_miss, f"CLOSEST misses after 2D bin ablation ({sum(r['hit'] for r in best_res_all)}/{len(best_res_all)} hits)",
                n_harm_by_cls={"prop": 8, "rotor": 6, "jet": 1}, max_show=8, sort_by="distance")
    print(f"\nSaved ablation plot -> {out_ab}")
    print(f"Saved misses plot   -> {out_miss}")


if __name__ == "__main__":
    main()
