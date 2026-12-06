"""Day effect as a random effect in the detection model (5 km table, results/detect_v2/passes_v2.1.parquet).

detection_model.py fits the day effect (M4) as one ridge-penalised dummy per NYC stream / A2O sensor-day. In the
grouped cross-validation a held-out stream gets effect 0, so M4 cannot beat M2 there by construction, and the
fixed dummies say nothing about how much days vary. Here the day effect is a random intercept (course Topic 2:
unobserved heterogeneity, continuous mixing; the binary-outcome form is a normal intercept on the log-odds):
  R0  detection_model M2: intercept and log-distance slope per dataset x class, height and speed per class
  R1  R0 + day effect v ~ N(0, tau_ds^2), one tau per dataset (NYC stream, A2O sensor-day), integrated out with
      30-point Gauss-Hermite quadrature; maximum likelihood (statsmodels GenericLikelihoodModel, as in the course)
heard = z > the class threshold of its dataset (5 % false alarm at the 24 wrong offsets), as detection_model.py.
Reported:
  - tau per dataset, LR R0 vs R1 (tau = 0 on the boundary: p = 0.5 P(chi2 > LR) per tau), AIC, intra-day correlation
    tau^2 / (tau^2 + pi^2 / 3), odds of detection on a day at the 10th and 90th percentile, coefficients and
    standard errors of R0 (naive) and R1 (the random effect carries the within-day correlation)
  - leave one NYC stream out, held-out passes taken jointly (log-likelihood of the stream, integrated over v)
  - learning the day: for each held-out NYC stream, the posterior of v from its first k hours (k = 0, 1, 2), then
    per-pass log-loss and Brier on its later hours (k = 0 is R0 / detection_model's M4 at a new stream)
  - posterior day effects (empirical Bayes, the course's posterior analysis)
A2O sensor-days are grouped by sensor and date (no site file needed). Output: results/detection_mixed/summary.json,
day_effects.csv; drafts/figures/fig_detection_mixed.png. Usage: python -I scripts/detection_mixed.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special, stats
from statsmodels.base.model import GenericLikelihoodModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/detection_mixed"
CLASSES = ("jet", "prop", "rotor")
DATASETS = ("nyc", "a2o")
GH_X, GH_W = np.polynomial.hermite.hermgauss(30)
LOG_GHW = np.log(GH_W / np.sqrt(np.pi))
Z90 = stats.norm.ppf(0.9)


def load():
    """Same passes, thresholds and heard flag as detection_model.load; day = NYC stream or A2O sensor-date."""
    D = pd.read_parquet(ROOT / "results/detect_v2/passes_v2.1.parquet")
    D = D[D.cls.isin(CLASSES) & (D.slant_m > 0)].copy()
    W = np.vstack(D.z_wrong.values).astype(float)
    D["thr"] = np.nan
    for _, i in D.groupby(["dataset", "cls"]).groups.items():
        w = W[D.index.get_indexer(i)]
        D.loc[i, "thr"] = np.percentile(w[~np.isnan(w)], 95)
    D["y"] = (D.z > D.thr).astype(float)
    D["day"] = np.where(D.dataset == "nyc", D.unit.str.rsplit("_h", n=1).str[0],
                        D.unit.str.rsplit("_", n=1).str[0])
    D["hour"] = np.where(D.dataset == "nyc", D.unit.str.rsplit("_h", n=1).str[1], D.unit.str.rsplit("_", n=1).str[1])
    D["hour"] = pd.to_numeric(D.hour, errors="coerce").fillna(0).astype(int)
    D["logd"] = np.log(D.slant_m / 1000.0)
    D["height"] = D.alt_m / 1000.0
    D["speed"] = D.speed_ms / 100.0
    return D.reset_index(drop=True)


def design(D):
    """detection_model's level 2 (its M2), without penalties: 6 intercepts, 6 slopes, 3 + 3 height / speed."""
    cols, names = [], []
    for ds in DATASETS:
        for c in CLASSES:
            cols.append(((D.dataset == ds) & (D.cls == c)).astype(float).values)
            names.append(f"{ds}:{c}")
    for ds in DATASETS:
        for c in CLASSES:
            cols.append(np.where((D.cls == c) & (D.dataset == ds), D.logd, 0.0))
            names.append(f"logd:{ds}:{c}")
    for v in ("height", "speed"):
        for c in CLASSES:
            cols.append(np.where(D.cls == c, D[v], 0.0))
            names.append(f"{v}:{c}")
    return np.column_stack(cols), names


def bern(y, eta):
    return y * eta - np.logaddexp(0, eta)


class DayLogit(GenericLikelihoodModel):
    """logit P(heard) = X b + v_day, v_day ~ N(0, tau_ds^2); params = b, log tau_nyc, log tau_a2o."""

    def __init__(self, endog, exog, day, ds, **kw):
        super().__init__(endog, exog, **kw)
        self.gi, days = pd.factorize(np.asarray(day))
        self.G = len(days)
        dsd = pd.Series(np.asarray(ds)).groupby(self.gi).first()
        self.gds = np.array([DATASETS.index(s) for s in dsd.sort_index().values])

    def split(self, params):
        k = self.exog.shape[1]
        return params[:k], np.exp(params[k:k + 2])

    def day_ll(self, params):
        """Per day: log-likelihood at each quadrature node (G x Q) and its node values."""
        b, tau = self.split(params)
        eta = self.exog @ b
        v = np.sqrt(2.0) * tau[self.gds][:, None] * GH_X[None, :]  # G x Q
        L = np.stack([np.bincount(self.gi, weights=bern(self.endog, eta + v[self.gi, q]), minlength=self.G)
                      for q in range(len(GH_X))], 1)
        return L, v

    def loglike(self, params):
        L, _ = self.day_ll(params)
        return float(np.sum(special.logsumexp(L + LOG_GHW[None, :], axis=1)))


def fit_r0(X, y):
    """Plain logit by Newton's method (detection_model.fit without ridge); returns b and the naive covariance."""
    b = np.zeros(X.shape[1])
    for _ in range(100):
        p = special.expit(X @ b)
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b, np.linalg.inv(H)


def fit_r1(D, X, start):
    m = DayLogit(D.y.values, X, D.day.values, D.dataset.values)
    return m.fit(start_params=np.r_[start, np.log(0.5), np.log(0.5)], method="bfgs", maxiter=3000, disp=0)


def posterior_v(y, eta, tau, grid=401):
    """Posterior mean of v given one day's passes (normal prior, grid)."""
    v = np.linspace(-5 * tau, 5 * tau, grid)
    lp = stats.norm.logpdf(v, 0, tau) + np.array([np.sum(bern(y, eta + x)) for x in v])
    w = np.exp(lp - lp.max())
    w /= w.sum()
    return v, w


def scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), float(np.mean((y - p) ** 2))


def leave_stream_out(D, X):
    """NYC streams one at a time: joint held-out log-likelihood (R0 vs R1), and later-hours log-loss after learning
    v from the first k hours."""
    rows, later = [], {k: ([], []) for k in (0, 1, 2)}
    for s in sorted(D.loc[D.dataset == "nyc", "day"].unique()):
        te = (D.day == s).values
        b0, _ = fit_r0(X[~te], D.y.values[~te])
        r1 = fit_r1(D[~te].reset_index(drop=True), X[~te], b0)
        b1, tau = r1.model.split(r1.params)
        y, h = D.y.values[te], D.hour.values[te]
        e0, e1 = X[te] @ b0, X[te] @ b1
        ll0 = float(np.sum(bern(y, e0)))
        v = np.sqrt(2.0) * tau[0] * GH_X
        ll1 = float(special.logsumexp([np.sum(bern(y, e1 + x)) for x in v], b=GH_W / np.sqrt(np.pi)))
        rows.append(dict(stream=s, passes=int(te.sum()), heard=int(y.sum()), ll_r0=ll0, ll_r1=ll1))
        hours = np.sort(np.unique(h))
        for k in (0, 1, 2):
            if len(hours) <= 2:
                continue
            seen, rest = np.isin(h, hours[:k]), h >= hours[2]  # always score the same later hours (from the 3rd)
            if k == 0:
                p = special.expit(e0[rest])
            else:
                vg, w = posterior_v(y[seen], e1[seen], tau[0])
                p = special.expit(e1[rest][:, None] + vg[None, :]) @ w
            later[k][0].append(y[rest])
            later[k][1].append(p)
    T = pd.DataFrame(rows)
    learn = {f"k={k}": dict(zip(("logloss", "brier"), scores(np.concatenate(a), np.concatenate(b))))
             for k, (a, b) in later.items()}
    learn["note"] = "k = hours of the held-out stream used to learn its day effect; scored on its hours from the 3rd on; k=0 is R0"
    return T, learn


def figure(D, post, learn, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    P = post[post.dataset == "nyc"].sort_values("mean").reset_index(drop=True)
    y = np.arange(len(P))
    a.hlines(y, np.exp(P.lo), np.exp(P.hi), color="#257de0", lw=2)
    a.scatter(np.exp(P["mean"]), y, color="#191919", s=16, zorder=3)
    a.axvline(1, color="#9c9c9c", lw=1, ls="--")
    a.set_xscale("log")
    a.set_yticks(y, [f"{s[:4]} ({n})" for s, n in zip(P.day, P.passes)], fontsize=6)
    a.set_xlabel("odds of detection relative to an average day, 90 % posterior interval")
    a.set_title(f"NYC streams: day effects (tau = {res['R1']['tau']['nyc']:.2f})", loc="left", fontsize=9)
    ks = [0, 1, 2]
    ll = [learn[f"k={k}"]["logloss"] for k in ks]
    b.plot(ks, ll, marker="o", color="#257de0", lw=2)
    for k, v in zip(ks, ll):
        b.annotate(f"{v:.3f}", (k, v), textcoords="offset points", xytext=(6, 4), fontsize=8)
    b.set_xticks(ks, ["0 h (new stream,\nas M4 in CV)", "1 h", "2 h"])
    b.set_ylabel("log-loss on its later hours")
    b.set_title("Held-out stream: learning its day from its first hours", loc="left", fontsize=9)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (ROOT / "drafts/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "drafts/figures/fig_detection_mixed.png", dpi=180)


def main():
    D = load()
    X, names = design(D)
    n = len(D)
    b0, cov0 = fit_r0(X, D.y.values)
    ll0 = float(np.sum(bern(D.y.values, X @ b0)))
    r1 = fit_r1(D, X, b0)
    b1, tau = r1.model.split(r1.params)
    k0, k1 = X.shape[1], X.shape[1] + 2
    lr = 2 * (r1.llf - ll0)
    res = dict(passes={ds: int((D.dataset == ds).sum()) for ds in DATASETS},
               days={ds: int(D.loc[D.dataset == ds, "day"].nunique()) for ds in DATASETS})
    res["R0"] = dict(loglik=ll0, aic=2 * k0 - 2 * ll0, bic=k0 * np.log(n) - 2 * ll0)
    res["R1"] = dict(loglik=float(r1.llf), aic=float(2 * k1 - 2 * r1.llf), bic=float(k1 * np.log(n) - 2 * r1.llf),
                     tau=dict(zip(DATASETS, tau.round(4).tolist())),
                     tau_se_log=dict(zip(DATASETS, r1.bse[-2:].round(4).tolist())),
                     lr_vs_r0=float(lr), p_vs_r0=float(0.5 * stats.chi2.sf(lr, 1) + 0.25 * stats.chi2.sf(lr, 2)),
                     icc_latent={ds: float(t ** 2 / (t ** 2 + np.pi ** 2 / 3)) for ds, t in zip(DATASETS, tau)},
                     odds_day_10_90={ds: [float(np.exp(-Z90 * t)), float(np.exp(Z90 * t))] for ds, t in zip(DATASETS, tau)})
    C = pd.DataFrame(dict(term=names, coef_r0=b0, se_r0_naive=np.sqrt(np.diag(cov0)),
                          coef_r1=b1, se_r1=r1.bse[:k0]))
    # posterior day effects
    L, v = r1.model.day_ll(r1.params)
    post = []
    days = pd.Series(D.day.values).groupby(r1.model.gi).first().sort_index()
    for g, day in days.items():
        m = (D.day == day).values
        ds = D.dataset.values[m][0]
        vg, w = posterior_v(D.y.values[m], X[m] @ b1, tau[DATASETS.index(ds)])
        c = np.cumsum(w)
        post.append(dict(day=day, dataset=ds, passes=int(m.sum()), heard=int(D.y.values[m].sum()),
                         mean=float(w @ vg), lo=float(vg[np.argmax(c >= 0.05)]), hi=float(vg[np.argmax(c >= 0.95)])))
    post = pd.DataFrame(post)
    T, learn = leave_stream_out(D, X)
    res["leave_stream_out_nyc"] = dict(ll_r0=float(T.ll_r0.sum()), ll_r1=float(T.ll_r1.sum()),
                                       streams_r1_better=int((T.ll_r1 > T.ll_r0).sum()), streams=len(T))
    res["learning_the_day_nyc"] = learn
    OUT.mkdir(parents=True, exist_ok=True)
    C.to_csv(OUT / "coefficients.csv", index=False)
    post.to_csv(OUT / "day_effects.csv", index=False)
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)
    figure(D, post, learn, res)
    print(json.dumps(res, indent=1))
    print(C.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
