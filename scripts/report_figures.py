"""Figures of the progress report (detector v2.1 only), from committed results; written to drafts/figures/ (untracked).
1. fig_detection.png: share of passes heard vs slant distance, NYC and A2O, in equal-count distance bins (each point
   at the bin's median distance, so points sit where the passes are), with the per-class logit in log distance.
   Only passes within 5 km are tested (contrast.FAR), so the data stop at 5 km.
2. fig_sharpness.png: of the passes heard at the true point, share still heard 250 m / 500 m / 1 km away (NYC ring test).
3. fig_cliplength.png: share of true claims supported by clip length, NYC and A2O.
4. fig_eclipse.png: hours confirmed per Eclipse site (leave one hour out), with the 4-hour clock and with the
   held-out clock (strict), and the distance of the chosen point from the volunteers' point.
Usage: python -I scripts/report_figures.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import progress_figures as PF  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = ROOT / "drafts/figures"
COL = {"nyc": "#1f6feb", "a2o": "#d97706"}


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def wilson(k, n, zq=1.96):
    p = k / n
    c = (p + zq * zq / (2 * n)) / (1 + zq * zq / n)
    h = zq * np.sqrt(p * (1 - p) / n + zq * zq / (4 * n * n)) / (1 + zq * zq / n)
    return p, c - h, c + h


def detection():
    P, _ = PF.load("v2.1")
    det = PF.detection(P)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, c in zip(axs, ("prop", "rotor", "jet")):
        for ds in ("nyc", "a2o"):
            g = P[(P.cls == c) & (P.dataset == ds) & (P.slant_m > 0)]
            nb = int(np.clip(len(g) // 40, 2, 8))
            if len(g) < 40:
                continue
            q = pd.qcut(g.slant_m, nb, duplicates="drop")
            s = g.groupby(q, observed=True).agg(n=("heard", "size"), k=("heard", "sum"), d=("slant_m", "median"))
            p, lo, hi = wilson(s.k.values, s.n.values)
            ax.errorbar(s.d / 1000, p, yerr=[p - lo, hi - p], fmt="o", color=COL[ds], capsize=3, ms=4,
                        label=f"{ds.upper()} ({len(g)} passes)")
        b = det["models"][c]["log distance"]["coef"]
        d = np.linspace(0.1, 5, 100)
        ax.plot(d, expit(b[0] + b[1] * np.log(d)), color="0.3", lw=1.5, label="logit in log distance (both)")
        ax.axhline(0.05, color="0.6", ls="--", lw=1)
        ax.text(0.1, 0.065, "chance 5 %", fontsize=7, color="0.4")
        ax.set_xlim(0, 5.3); ax.axvline(5, color="0.8", lw=1)
        ax.text(5.05, 0.97, "not tested\nbeyond 5 km", fontsize=6.5, color="0.4", va="top")
        ax.set_title(PF.NAMES[c], fontsize=10, loc="left"); ax.set_xlabel("slant distance at closest approach (km)")
        ax.legend(fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(0.93, 1)); ax.set_ylim(0, 1); clean(ax)
    axs[0].set_ylabel("share heard (true place and clock)")
    fig.tight_layout(); fig.savefig(FIG / "fig_detection.png", dpi=150); plt.close(fig)


def sharpness():
    R = [r for r in json.load(open(ROOT / "results/bench/ring_test_nyc.json"))["results"] if r["version"] == "v2.1"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for r, col in zip(R, ("#7c3aed", "#1f6feb", "#6b7280")):
        ax.plot([0, 0.25, 0.5, 1.0], [1, r["leak_250m"], r["leak_500m"], r["leak_1000m"]], "o-", color=col, lw=2,
                label=f"{PF.NAMES[r['cls']]} ({r['passes']} heard passes)")
    ax.axhline(0.05, color="0.6", ls="--", lw=1); ax.text(1.0, 0.07, "chance 5 %", ha="right", fontsize=7, color="0.4")
    ax.set_xlabel("distance of the tested point from the true point (km)")
    ax.set_ylabel("share of heard passes still heard"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, frameon=False)
    clean(ax); fig.tight_layout(); fig.savefig(FIG / "fig_sharpness.png", dpi=150); plt.close(fig)


def cliplength():
    J = json.load(open(ROOT / "results/progress/summary_v2.1.json"))["verify_by_clip_minutes"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for ds in ("nyc", "a2o"):
        ax.plot(PF.CLIPS, [J[str(L)][ds]["supported"] for L in PF.CLIPS], "o-", color=COL[ds], lw=2, label=ds.upper())
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(PF.CLIPS); ax.set_xticklabels(PF.CLIPS)
    ax.set_xlabel("clip length (min)"); ax.set_ylabel("true claims supported (p <= 0.05)"); ax.set_ylim(0, 1)
    ax.grid(alpha=0.3); ax.legend(frameon=False); clean(ax)
    fig.tight_layout(); fig.savefig(FIG / "fig_cliplength.png", dpi=150); plt.close(fig)


def eclipse():
    S = pd.read_csv(ROOT / "results/eclipse_v2/place_v2.1_summary.csv")
    strict = {int(re.search(r"_(\d+)\.json$", f.name).group(1)): json.load(open(f))["hours_confirmed"]
              for f in (ROOT / "results/eclipse_v2").glob("place_v2.1_strict_*.json")}
    S = S.sort_values(["hours", "esid"], ascending=[False, True]).reset_index(drop=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[3, 1]))
    x = np.arange(len(S))
    a.bar(x, S.hours, color=["#1f6feb" if p else "#9ca3af" for p in S.placed], width=0.75, label="clock from all 4 hours")
    xs = [i for i, e in enumerate(S.esid) if e in strict]
    a.plot(xs, [strict[S.esid[i]] for i in xs], "D", color="#d97706", ms=5, label="clock from the 3 other hours (strict)")
    a.axhline(2.5, color="0.5", ls="--", lw=1); a.text(len(S) - 0.5, 2.6, "placed: 3 or 4 hours", ha="right", fontsize=7)
    a.set_xticks(x); a.set_xticklabels(S.esid, rotation=90, fontsize=7); a.set_xlabel("Eclipse site")
    a.set_ylabel("hours confirmed (of 4)"); a.set_ylim(0, 4.4); a.legend(fontsize=7, frameon=False, loc="upper center"); clean(a)
    pl = S[S.placed]
    b.hist(pl.best_m, bins=np.arange(0, 1001, 125), color="#1f6feb")
    b.set_xlabel("chosen point to volunteers' point (m)"); b.set_ylabel("placed sites"); clean(b)
    fig.tight_layout(); fig.savefig(FIG / "fig_eclipse.png", dpi=150); plt.close(fig)
    print("placed", int(S.placed.sum()), "strict placed", sum(v >= 3 for v in strict.values()),
          "max best_m placed", pl.best_m.max(), "hours", int(S.hours.sum()))


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    detection(); sharpness(); cliplength(); eclipse()
