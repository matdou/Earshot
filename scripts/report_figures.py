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
RNG = np.random.default_rng(0)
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
    ax.set_xlabel("distance of the tested point from the true point (km)")
    ax.set_ylabel("share of heard passes still heard"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, frameon=False)
    clean(ax); fig.tight_layout(); fig.savefig(FIG / "fig_sharpness.png", dpi=150); plt.close(fig)


def cliplength():
    """Share of true claims supported by clip length, symmetric thresholds (results/progress/verify_symmetric.json),
    with 95 % bootstrap intervals over recordings."""
    J = json.load(open(ROOT / "results/progress/verify_symmetric.json"))
    Ls = [int(k.split()[0]) for k in J]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for ds in ("nyc", "a2o"):
        for n, ls, off in (("sum_z", "-", 0.0),):
            v = np.array([J[f"{L} min"][ds][n] for L in Ls])
            x = np.array(Ls) * np.exp(off)
            ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o" + ls, color=COL[ds], lw=1.5,
                        capsize=2, ms=4, label={"nyc": "New York", "a2o": "Australia"}[ds])
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(Ls); ax.set_xticklabels(Ls)
    ax.set_xlabel("clip length (min)"); ax.set_ylabel("right-time claims accepted"); ax.set_ylim(0, 1)
    ax.set_title("Rank-rule support (score S)", fontsize=10, loc="left")
    ax.grid(alpha=0.3); ax.legend(fontsize=7, frameon=False); clean(ax)
    fig.tight_layout(); fig.savefig(FIG / "fig_cliplength.png", dpi=150); plt.close(fig)


def cliplength_lr():
    """v2: share of true claims supported by the held-out likelihood ratio, by clip length
    (results/progress/clip_likelihood_clips.csv; clips with no pass = not supported), 95 % bootstrap over recordings."""
    D = pd.read_csv(ROOT / "results/progress/clip_likelihood_clips.csv")
    units = D[["ds", "grp", "unit"]].drop_duplicates()
    Ls = [5, 10, 30, 60]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for ds in ("nyc", "a2o"):
        v = []
        for L in Ls:
            nu = units[units.ds == ds].groupby("grp").size() * (60 // L)
            hit = D[(D.ds == ds) & (D.L == L)].groupby("grp").sup.sum().reindex(nu.index, fill_value=0)
            g = nu.index.values
            bs = [hit[k].sum() / nu[k].sum() for k in (RNG.choice(g, len(g)) for _ in range(2000))]
            v.append([hit.sum() / nu.sum(), *np.percentile(bs, [2.5, 97.5])])
        v = np.array(v)
        ax.errorbar(Ls, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o-", color=COL[ds], lw=1.5,
                    capsize=2, ms=4, label={"nyc": "New York", "a2o": "Australia"}[ds])
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(Ls); ax.set_xticklabels(Ls)
    ax.set_xlabel("clip length (min)"); ax.set_ylabel("right-time claims accepted"); ax.set_ylim(0, 1)
    ax.set_title("Right-time claims accepted (wrong times accepted 5 %)", fontsize=10, loc="left")
    ax.grid(alpha=0.3); ax.legend(fontsize=7, frameon=False); clean(ax)
    fig.tight_layout(); fig.savefig(FIG / "fig_cliplength_lr.png", dpi=150); plt.close(fig)


def decision(lr=False, suffix=""):
    """Share of clips supported vs hits expected from the archive (results/progress/clip_model[_lr][suffix].json)."""
    J = json.load(open(ROOT / f"results/progress/clip_model{'_lr' if lr else ''}{suffix}.json"))
    b = J["coef_expected_hits"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for r in J["support_by_expected_hits"]:
        x = r["mean_H"]
        p, (lo, hi) = r["supported"], r["boot95"] if lr else wilson(r["supported"] * r["clips"], r["clips"])[1:]
        ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt="o", color="0.3", capsize=3)
        ax.annotate(f"{r['clips']} clips", (x, p), textcoords="offset points", xytext=(5, -12), fontsize=6.5, color="0.4")
    h = np.linspace(0, 20, 200)
    ax.plot(h, expit(b[0] + b[1] * np.log1p(h)), color="#1f6feb", lw=2, label="logit on log(1 + expected hits)")
    ax.set_xlabel("expected detector hits in the clip (from the archive)"); ax.set_ylabel("true claims supported")
    ax.set_title(("Likelihood-ratio" if lr else "Rank-rule") + " support vs. expected hits", fontsize=10, loc="left")
    ax.set_ylim(0, 1); ax.legend(fontsize=7, frameon=False, loc="lower right"); ax.grid(alpha=0.3); clean(ax)
    fig.tight_layout(); fig.savefig(FIG / f"fig_decision{'_lr' if lr else ''}{suffix}.png", dpi=150); plt.close(fig)


def counts():
    """Close propeller flybys per 30 min (200 places x 60 windows): distribution, places, hours."""
    J = json.load(open(ROOT / "results/count_models/count_models.json"))
    M = {m["model"]: m for m in J["models"]}
    D = pd.read_csv(ROOT / "results/exposure/dispersion_counts.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
    a = axs[0]
    k = np.arange(11)
    a.bar(k, J["observed"], color="0.75", label="observed")
    for name, lab, col in (("Poisson", "Poisson", "#dc2626"), ("NBD", "NBD", "#d97706"),
                           ("gamma over places, NBD windows, regression: hour + region + day", "best (AIC, BIC)", "#1f6feb")):
        a.plot(k, M[name]["expected"], "o-", ms=3, color=col, lw=1.5, label=lab)
    a.set_yscale("log"); a.set_xticks(k); a.set_xticklabels([str(i) for i in range(10)] + ["10+"])
    a.set_xlabel("flybys in a 30-min window"); a.set_ylabel("windows (log scale)"); a.legend(fontsize=7, frameon=False)
    a.set_title("A. count distribution", fontsize=10, loc="left"); clean(a)
    a = axs[1]
    pm = D.groupby("cell")["count"].mean()
    g = M["gamma over places, NBD windows"]["params"]
    lam = RNG.gamma(g["r"], 1 / g["alpha"], 20000)
    sim = RNG.negative_binomial(g["r_w"], g["r_w"] / (g["r_w"] + lam[:, None]), (20000, 60)).mean(1)
    poi = RNG.poisson(J["mean_per_30min"], (20000, 60)).mean(1)
    bins = np.linspace(0, max(pm.max(), 4) + 0.25, 30)
    a.hist(pm, bins=bins, density=True, color="0.75", label="observed (200 places)")
    a.hist(poi, bins=bins, density=True, histtype="step", color="#dc2626", lw=1.5, label="Poisson, one rate")
    a.hist(sim, bins=bins, density=True, histtype="step", color="#1f6feb", lw=1.5, label="gamma over places")
    a.set_xlabel("mean flybys per 30 min at a place (60 windows)"); a.set_ylabel("density"); a.legend(fontsize=7, frameon=False)
    a.set_title("B. places differ", fontsize=10, loc="left"); clean(a)
    a = axs[2]
    D["hour"] = D.local_start.str[:2].astype(int)
    obs = D.groupby("hour")["count"].mean()
    b = M["gamma over places, NBD windows, regression: hour + region + day"]["params"]
    mult = pd.Series({h: b.get(f"exp(beta) hour {h:02d}", 1.0) for h in obs.index})
    a.plot(obs.index, obs / obs.iloc[0], "o", color="0.4", label="observed mean (vs 08:00)")
    a.plot(mult.index, mult, "-", color="#1f6feb", lw=2, label="fitted multiplier")
    a.axhline(1, color="0.8", lw=1); a.set_xlabel("local hour"); a.set_ylabel("relative traffic")
    a.legend(fontsize=7, frameon=False); a.set_title("C. time of day", fontsize=10, loc="left"); clean(a)
    fig.tight_layout(); fig.savefig(FIG / "fig_counts3.png", dpi=150); plt.close(fig)
    print("place means: observed sd", round(pm.std(), 3), "poisson sd", round(poi.std(), 3), "gamma sd", round(sim.std(), 3))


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
    detection(); sharpness(); cliplength(); counts(); decision()
    from PIL import Image  # clip length and precision side by side
    a, b = Image.open(FIG / "fig_cliplength.png"), Image.open(FIG / "fig_decision.png")
    o = Image.new("RGB", (a.width + b.width, max(a.height, b.height)), "white")
    o.paste(a, (0, 0)); o.paste(b, (a.width, 0)); o.save(FIG / "fig_clip_precision.png")
    decision(lr=True, suffix="_nyc_speed")  # v3 report: NYC, distance + speed hit model
    cliplength_lr(); decision(lr=True)  # v2 report: likelihood-ratio decision
    a, b = Image.open(FIG / "fig_cliplength_lr.png"), Image.open(FIG / "fig_decision_lr.png")
    o = Image.new("RGB", (a.width + b.width, max(a.height, b.height)), "white")
    o.paste(a, (0, 0)); o.paste(b, (a.width, 0)); o.save(FIG / "fig_clip_precision_lr.png")
