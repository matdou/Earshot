"""Quantity model (course topic: Poisson regression, NBD regression).

Question: how many propeller aircraft pass close (< 2.5 km) to a place in 30 minutes?
Data: results/exposure/dispersion_counts.csv, 200 places (10 km cells in the US) x 60 daytime windows of 30 min
(08:00-18:00 local time, 3 days) = 12,000 counts, built from public ADS-B flight tracks.

Models, all fitted by maximum likelihood with statsmodels:
  1. Poisson                      N ~ Poisson(lambda)
  2. NBD                          N ~ Poisson(lambda), lambda ~ Gamma(r, alpha)  (heterogeneity across windows)
  3. Poisson regression           log lambda = b0 + hour + region + day
  4. NBD regression               the same covariates, with gamma heterogeneity
Compared by log-likelihood, AIC, BIC and a likelihood-ratio test (Poisson vs NBD).

Usage: python course/01_counts.py      (writes course/results/counts.json and course/figures/counts.png)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "course"


def nbd_pmf(k, r, alpha):
    """NBD in the course's notation: P(N = k) for a Poisson rate drawn from Gamma(shape r, rate alpha)."""
    p = alpha / (alpha + 1.0)
    return stats.nbinom.pmf(k, r, p)


def main():
    D = pd.read_csv(ROOT / "results/exposure/dispersion_counts.csv")
    D["hour"] = D.local_start.str[:2]
    y = D["count"].values
    n = len(D)

    fits = {}
    # 1-2: no covariates
    pois = smf.glm("count ~ 1", D, family=sm.families.Poisson()).fit()
    nbd = smf.negativebinomial("count ~ 1", D).fit(disp=0)      # NB2: Var = mu + a mu^2, so r = 1/a
    # 3-4: hour, region and day as covariates
    f = "count ~ C(hour) + C(region) + C(day)"
    pois_reg = smf.glm(f, D, family=sm.families.Poisson()).fit()
    nbd_reg = smf.negativebinomial(f, D).fit(disp=0, maxiter=200)

    for name, m in [("Poisson", pois), ("NBD", nbd), ("Poisson regression", pois_reg), ("NBD regression", nbd_reg)]:
        k = len(m.params)
        fits[name] = dict(params=k, loglik=round(float(m.llf), 1), aic=round(float(2 * k - 2 * m.llf), 1),
                          bic=round(float(k * np.log(n) - 2 * m.llf), 1))

    lam = float(np.exp(pois.params["Intercept"]))
    mu = float(np.exp(nbd.params["Intercept"]))
    r = 1.0 / float(nbd.params["alpha"])
    alpha = r / mu                                              # course notation: mean = r / alpha
    lr = 2 * (nbd.llf - pois.llf)
    fits["Poisson"]["lambda"] = round(lam, 3)
    fits["NBD"].update(r=round(r, 3), alpha=round(alpha, 3), mean=round(mu, 3))
    hour_effects = {h: round(float(np.exp(v)), 3) for h, v in nbd_reg.params.items() if h.startswith("C(hour)")}

    res = dict(
        windows=n, places=int(D.cell.nunique()), mean_per_30min=round(float(y.mean()), 3),
        variance_per_30min=round(float(y.var()), 3),
        models=fits,
        lrt_poisson_vs_nbd=dict(lr=round(float(lr), 1),
                                p=float(0.5 * stats.chi2.sf(lr, 1))),   # boundary: a = 0 under H0
        nbd_regression_hour_multipliers_vs_08h=hour_effects,
        decision_numbers=dict(
            p_at_least_1_in_30min_nbd=round(float(1 - nbd_pmf(0, r, alpha)), 3),
            p_at_least_3_in_30min_nbd=round(float(1 - nbd_pmf(np.arange(3), r, alpha).sum()), 3),
            p_at_least_1_in_30min_observed=round(float((y >= 1).mean()), 3)),
    )
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "results/counts.json", "w"), indent=1)

    # figure: observed vs expected frequency of 0, 1, ..., 9, 10+
    ks = np.arange(11)
    obs = np.array([(y == k).sum() for k in ks[:-1]] + [(y >= 10).sum()])
    e_p = n * np.r_[stats.poisson.pmf(ks[:-1], lam), stats.poisson.sf(9, lam)]
    e_n = n * np.r_[nbd_pmf(ks[:-1], r, alpha), 1 - nbd_pmf(ks[:-1], r, alpha).sum()]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.bar(ks, obs, color="#c9d6e8", label="observed")
    ax.plot(ks, e_p, "o-", color="#d1495b", label="Poisson")
    ax.plot(ks, e_n, "s-", color="#2e4a7d", label="NBD")
    ax.set_yscale("log")
    ax.set_xticks(ks, [str(k) for k in ks[:-1]] + ["10+"])
    ax.set_xlabel("close propeller flybys in a 30-min window")
    ax.set_ylabel("number of windows (log scale)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures/counts.png", dpi=170)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
