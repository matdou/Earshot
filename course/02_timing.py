"""Timing model (course topic: exponential, Weibull, Weibull-gamma).

Question: if you start recording at 08:00 at a place, how long until the first close propeller flyby?
Data: the same 200 places x 3 days as 01_counts.py (600 place-days). In each place-day, the wait is the start of the
first 30-min window with at least one flyby. We only know which window it falls in (interval censored), and a
place-day with no flyby before 18:00 is right censored at 10 h.

Models (t in hours), survival S(t) = P(wait > t):
  exponential         S(t) = exp(-lambda t)
  Weibull             S(t) = exp(-lambda t^c)
  exponential-gamma   S(t) = (alpha / (alpha + t))^r          (exponential with gamma heterogeneity: Pareto II)
  Weibull-gamma       S(t) = (alpha / (alpha + t^c))^r
Likelihood of a wait in window (a, b]: S(a) - S(b); of a censored place-day: S(10).
Compared by log-likelihood, AIC, BIC and likelihood-ratio tests; decision number: recording time needed for a 50 %
and 80 % chance of at least one close flyby.

Usage: python course/02_timing.py      (writes course/results/timing.json and course/figures/timing.png)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "course"
W, T_END = 0.5, 10.0   # window length and observation length (hours)

# each model: survival function of t and its parameters (on the log scale, so they stay positive)
MODELS = {
    "exponential": (lambda t, p: np.exp(-p[0] * t), ["lambda"]),
    "Weibull": (lambda t, p: np.exp(-p[0] * t ** p[1]), ["lambda", "c"]),
    "exponential-gamma": (lambda t, p: (p[1] / (p[1] + t)) ** p[0], ["r", "alpha"]),
    "Weibull-gamma": (lambda t, p: (p[1] / (p[1] + t ** p[2])) ** p[0], ["r", "alpha", "c"]),
}


def waits():
    """Window (a, b] of the first flyby for each place-day; censored place-days get (10, inf)."""
    D = pd.read_csv(ROOT / "results/exposure/dispersion_counts.csv").sort_values(["cell", "day", "local_start"])
    a, b = [], []
    for _, g in D.groupby(["cell", "day"]):
        hit = np.flatnonzero(g["count"].values > 0)
        if len(hit):
            a.append(hit[0] * W)
            b.append((hit[0] + 1) * W)
        else:
            a.append(T_END)
            b.append(np.inf)
    return np.array(a), np.array(b)


def fit(S, k, a, b):
    def nll(logp):
        p = np.exp(logp)
        sa = S(a, p)
        sb = np.where(np.isinf(b), 0.0, S(np.where(np.isinf(b), 1.0, b), p))
        return -np.sum(np.log(np.clip(sa - sb, 1e-300, None)))
    best = min((optimize.minimize(nll, np.log(x0), method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-8, fatol=1e-10))
                for x0 in ([1.0] * k, [0.5] * k, [2.0] * k)), key=lambda r: r.fun)
    return np.exp(best.x), -best.fun


def main():
    a, b = waits()
    n = len(a)
    res = dict(place_days=n, censored=int(np.isinf(b).sum()), models={})
    fitted = {}
    for name, (S, names) in MODELS.items():
        p, ll = fit(S, len(names), a, b)
        k = len(names)
        t50 = optimize.brentq(lambda t: S(t, p) - 0.5, 1e-6, 1e3) * 60
        t80 = optimize.brentq(lambda t: S(t, p) - 0.2, 1e-6, 1e4) * 60
        fitted[name] = (S, p)
        res["models"][name] = dict(params={nm: round(float(v), 3) for nm, v in zip(names, p)}, loglik=round(ll, 2),
                                   aic=round(2 * k - 2 * ll, 2), bic=round(k * np.log(n) - 2 * ll, 2),
                                   minutes_for_50pct=round(t50, 1), minutes_for_80pct=round(t80, 1))
    ll = {m: res["models"][m]["loglik"] for m in MODELS}
    pairs = [("exponential", "Weibull", "regular"), ("exponential", "exponential-gamma", "boundary"),
             ("Weibull", "Weibull-gamma", "boundary"), ("exponential-gamma", "Weibull-gamma", "regular")]
    res["lrt"] = []
    for small, big, kind in pairs:
        lr = max(0.0, 2 * (ll[big] - ll[small]))
        p = stats.chi2.sf(lr, 1) * (0.5 if kind == "boundary" else 1.0)
        res["lrt"].append(dict(restricted=small, general=big, lr=round(lr, 2), p=float(p)))
    res["best_aic"] = min(MODELS, key=lambda m: res["models"][m]["aic"])
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "results/timing.json", "w"), indent=1)

    # figure: empirical share still waiting at each window end vs the fitted survival curves
    ends = np.arange(1, 21) * W
    emp = [(a >= t).mean() for t in ends]           # wait > t  <=>  first window starts at or after t
    tt = np.linspace(0.01, T_END, 300)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(np.r_[0, ends] * 60, np.r_[1, emp], "o", color="#191919", ms=4, label="observed (window ends)")
    for (name, (S, p)), col in zip(fitted.items(), ["#d1495b", "#edae49", "#2e4a7d", "#66a182"]):
        ax.plot(tt * 60, S(tt, p), color=col, lw=1.5, label=name)
    ax.set_xlabel("minutes since 08:00")
    ax.set_ylabel("share of place-days with no flyby yet")
    ax.set_xlim(0, 600)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures/timing.png", dpi=170)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
