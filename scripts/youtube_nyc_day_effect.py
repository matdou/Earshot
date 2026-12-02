"""Day (stream) heterogeneity in the detection model (nyc20, true position and clock; issue: day effects, report 2a).

The detection model of the report treats every close low pass as independent:
  logit p_i = b_class + b_dist log d_i                                                           (M0, pooled logit)
but the share of passes detected moves a lot from one stream (one day) to the next, beyond what class and distance
explain (report v2: up to +-25 % predicted vs observed detections per stream). Passes of one day share weather, wind
and city noise, so they are not independent and the standard errors of M0 are too small. Models compared (course
Topic 2 / Topic 4: unobserved heterogeneity as a finite mixture, then continuous; maximum likelihood with
statsmodels GenericLikelihoodModel as in the course notebooks):

  M1  latent classes of days: with probability pi a stream is a "segment 2" day, whose intercept moves by delta
      (all passes of a stream share the segment; stream likelihood = pi L_s(b + delta) + (1 - pi) L_s(b))
  M2  continuous day effect: logit p_i = b_class + b_dist log d_i + v_s, v_s ~ N(0, tau^2) (random intercept,
      the binary-outcome analogue of the course's gamma mixing; integrated with 40-point Gauss-Hermite quadrature)
  M3  M2 plus observed day covariates (background level of the stream, rms dB, standardised): does city noise
      explain the day effect? (observed vs unobserved heterogeneity)

Reported: estimates and standard errors (M0 naive, M0 cluster-robust by stream, M2), LRT M0 vs M2 (tau = 0 on the
boundary: p = 0.5 P(chi2_1 > LR)), AIC / BIC, intra-day correlation on the latent scale tau^2 / (tau^2 + pi^2 / 3),
posterior day effects (empirical Bayes, as the course's posterior analysis), leave-one-stream-out predictive
log-likelihood of a held-out stream (M0 vs M2, the stream's passes taken jointly), 90 % predictive intervals of
each stream's number of detections (coverage, M0 vs M2), and what the day effect does to the evidence rate and the
recording length (KL per hour against the chance rate a, as youtube_nyc_llr_check; hours to reach the 1-8 h
thresholds of llr_check.json on a bad, median and good day).

Data: results/youtube_nyc20/passes_identified.csv (2,733 close low passes at the true position and clock, heard =
contrast test above the stream's 5 % threshold), per_video.csv (rms_db), streams.csv (dates), llr_check.json
(thresholds). No audio or ADS-B needed.
Output: results/youtube_nyc20/day_effect.json; drafts/figures/fig_day_effect.png, fig_day_duration.png (not in git).
Usage: python -I scripts/youtube_nyc_day_effect.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import special, stats
from statsmodels.base.model import GenericLikelihoodModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "results/youtube_nyc20", ROOT / "drafts/figures"
CLS = ("jet", "prop", "rotor")
NAMES = ["intercept (jet)", "prop", "rotor", "log slant (km)"]
GH_X, GH_W = np.polynomial.hermite.hermgauss(40)
CHANCE = 0.05  # detections at wrong clocks (report: about 5 %, by construction of the threshold)
INK, MUTED = "#191919", "#9c9c9c"
C_M0, C_M2 = "#f47230", "#257de0"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def load():
    """Passes (true position and clock) with design matrix columns, stream index and stream covariates."""
    D = pd.read_csv(R / "passes_identified.csv")
    D = D[D.cls.isin(CLS)].reset_index(drop=True)
    V = pd.read_csv(R / "per_video.csv")[["id", "hours", "rms_db"]]
    S = pd.read_csv(R / "streams.csv")[["id", "start_utc", "clock_correction_s"]]
    W = V.merge(S, on="id")
    D = D.merge(W, on="id", how="left")
    D["y"] = D.heard_contrast.astype(float)
    D["logd"] = np.log(D.slant_m / 1000.0)
    ids = sorted(D.id.unique())
    D["g"] = D.id.map({v: k for k, v in enumerate(ids)})
    return D, W.set_index("id").loc[ids].reset_index()


def design(D):
    return np.c_[np.ones(len(D)), D.cls == "prop", D.cls == "rotor", D.logd].astype(float)


def bern_ll(y, eta):
    """log P(y | eta) for a logit, stable."""
    return y * eta - np.logaddexp(0, eta)


def group_sum(x, g, n):
    return np.bincount(g, weights=x, minlength=n)


class LatentDayLogit(GenericLikelihoodModel):
    """M1: two segments of days; params = b (4), delta, logit pi."""

    def __init__(self, endog, exog, groups, **kw):
        super().__init__(endog, exog, **kw)
        self.g, self.G = np.asarray(groups), int(np.max(groups)) + 1

    def loglike(self, params):
        X, y = self.exog, self.endog
        b, delta, pi = params[:4], params[4], special.expit(params[5])
        l1 = group_sum(bern_ll(y, X @ b), self.g, self.G)
        l2 = group_sum(bern_ll(y, X @ b + delta), self.g, self.G)
        return np.sum(np.logaddexp(np.log1p(-pi) + l1, np.log(pi) + l2))


class DayHourLogit(GenericLikelihoodModel):
    """M4: nested day and hour effects, logit p = X b + v_s + u_sh, v_s ~ N(0, tau^2), u_sh ~ N(0, sigma^2);
    params = b, log tau, log sigma (Gauss-Hermite in both levels). Is the extra variation a day or an hour effect?"""

    def __init__(self, endog, exog, groups, hours, **kw):
        super().__init__(endog, exog, **kw)
        self.g, self.G = np.asarray(groups), int(np.max(groups)) + 1
        self.h = pd.factorize(pd.Series(list(zip(groups, hours))))[0]
        self.H = int(self.h.max()) + 1
        self.hg = np.zeros(self.H, int)
        self.hg[self.h] = self.g

    def loglike(self, params):
        X, y = self.exog, self.endog
        b, tau, sig = params[:-2], np.exp(params[-2]), np.exp(params[-1])
        eta = X @ b
        xo, wo = np.polynomial.hermite.hermgauss(20)
        xi, wi = np.polynomial.hermite.hermgauss(12)
        lwi, lwo = np.log(wi / np.sqrt(np.pi)), np.log(wo / np.sqrt(np.pi))
        out = np.zeros((self.G, len(xo)))
        for q, vq in enumerate(np.sqrt(2.0) * tau * xo):
            Lh = np.stack([group_sum(bern_ll(y, eta + vq + uq), self.h, self.H)
                           for uq in np.sqrt(2.0) * sig * xi], 1)
            lh = special.logsumexp(Lh + lwi[None, :], axis=1)
            out[:, q] = group_sum(lh, self.hg, self.G)
        return np.sum(special.logsumexp(out + lwo[None, :], axis=1))


class RandomDayLogit(GenericLikelihoodModel):
    """M2 / M3: logit p = X b + Z g + v_s, v_s ~ N(0, tau^2); params = b, g, log tau (Gauss-Hermite)."""

    def __init__(self, endog, exog, groups, Z=None, **kw):
        super().__init__(endog, exog, **kw)
        self.g, self.G = np.asarray(groups), int(np.max(groups)) + 1
        self.Z = np.zeros((self.G, 0)) if Z is None else np.asarray(Z, float).reshape(self.G, -1)

    def split(self, params):
        k, m = self.exog.shape[1], self.Z.shape[1]
        return params[:k], params[k:k + m], np.exp(params[k + m])

    def stream_ll(self, params, nodes=GH_X, weights=GH_W):
        """log L_s for each stream, integrated over v."""
        b, gz, tau = self.split(params)
        eta = self.exog @ b + (self.Z @ gz)[self.g]
        v = np.sqrt(2.0) * tau * nodes
        L = np.stack([group_sum(bern_ll(self.endog, eta + vq), self.g, self.G) for vq in v], 1)
        return special.logsumexp(L + np.log(weights / np.sqrt(np.pi))[None, :], axis=1)

    def loglike(self, params):
        return np.sum(self.stream_ll(params))

    def posterior(self, params, grid=801):
        """Posterior mean and 5/95 % quantiles of v_s for each stream (empirical Bayes)."""
        b, gz, tau = self.split(params)
        eta = self.exog @ b + (self.Z @ gz)[self.g]
        v = np.linspace(-5 * tau, 5 * tau, grid)
        L = np.stack([group_sum(bern_ll(self.endog, eta + vq), self.g, self.G) for vq in v], 1)
        L = L + stats.norm.logpdf(v, 0, tau)[None, :]
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        C = np.cumsum(P, 1)
        q = lambda a: v[np.argmax(C >= a, 1)]  # noqa: E731
        return P @ v, q(0.05), q(0.95)


def fit(model, start):
    r = model.fit(start_params=start, method="bfgs", maxiter=2000, disp=0)
    return r


def pooled(D, X):
    m = sm.Logit(D.y.values, X).fit(disp=0)
    mc = sm.Logit(D.y.values, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": D.g.values})
    return m, mc


def info(ll, k, n):
    return dict(loglik=float(ll), k=int(k), aic=float(2 * k - 2 * ll), bic=float(k * np.log(n) - 2 * ll))


def loso(D, X):
    """Leave one stream out: predictive log-likelihood of the held-out stream's passes, jointly, under M0 and M2,
    and 90 % predictive interval of its number of detections (simulation)."""
    rng = np.random.default_rng(0)
    rows = []
    for s in range(D.g.max() + 1):
        tr, te = D.g.values != s, D.g.values == s
        m0 = sm.Logit(D.y.values[tr], X[tr]).fit(disp=0)
        g_tr = pd.factorize(D.g.values[tr])[0]
        m2 = fit(RandomDayLogit(D.y.values[tr], X[tr], g_tr), np.r_[m0.params, np.log(0.5)])
        b2, _, tau = m2.model.split(m2.params)
        y, e0, e2 = D.y.values[te], X[te] @ m0.params, X[te] @ b2
        ll0 = float(np.sum(bern_ll(y, e0)))
        v = np.sqrt(2.0) * tau * GH_X
        ll2 = float(special.logsumexp([np.sum(bern_ll(y, e2 + vq)) for vq in v], b=GH_W / np.sqrt(np.pi)))
        n0 = (rng.random((4000, te.sum())) < special.expit(e0)[None, :]).sum(1)
        vs = rng.normal(0, tau, 4000)[:, None]
        n2 = (rng.random((4000, te.sum())) < special.expit(e2[None, :] + vs)).sum(1)
        rows.append(dict(id=D.id[te].iloc[0], passes=int(te.sum()), observed=int(y.sum()),
                         expected_m0=float(special.expit(e0).sum()), lo_m0=int(np.quantile(n0, 0.05)),
                         hi_m0=int(np.quantile(n0, 0.95)), lo_m2=int(np.quantile(n2, 0.05)),
                         hi_m2=int(np.quantile(n2, 0.95)), ll_m0=ll0, ll_m2=ll2, tau=float(tau)))
    T = pd.DataFrame(rows)
    T["in_m0"] = (T.observed >= T.lo_m0) & (T.observed <= T.hi_m0)
    T["in_m2"] = (T.observed >= T.lo_m2) & (T.observed <= T.hi_m2)
    return T


def kl(p, a=CHANCE):
    """Expected contribution of one pass to Lambda under H1 (nats): KL(Bernoulli(p) || Bernoulli(a))."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return p * np.log(p / a) + (1 - p) * np.log((1 - p) / (1 - a))


def duration(D, X, b, tau, W):
    """Evidence rate (nats per hour) of each stream's own passes on a day with effect v, and the hours needed to
    pass the 1-8 h thresholds of the clock search (llr_check.json), for v at the 10/50/90 % quantiles of N(0, tau^2)."""
    thr = {int(k): v["p95_max_wrong"] for k, v in json.load(open(R / "llr_check.json"))["threshold"].items()}
    hours = W.set_index("id").hours
    out = {}
    for name, z in (("bad day (10 %)", -1.2816), ("median day", 0.0), ("good day (90 %)", 1.2816)):
        eta = X @ b + z * tau
        rate = (pd.Series(kl(special.expit(eta)), index=D.id).groupby(level=0).sum() / hours).dropna()
        need = []
        for r in rate.values:
            d = next((d for d in range(1, 9) if r * d >= thr[d]), np.nan)
            need.append(d)
        need = np.array(need, float)
        out[name] = dict(v=float(z * tau), median_nats_per_hour=float(np.median(rate)),
                         median_hours_needed=float(np.nanmedian(need)) if np.isfinite(need).any() else None,
                         share_within_1h=float(np.mean(need <= 1)), share_within_4h=float(np.mean(need <= 4)),
                         share_over_8h=float(np.mean(~np.isfinite(need))), rate_by_stream=rate.round(3).to_dict())
    return out


def fig_effect(T, post, W, res):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    T = T.assign(ratio=T.observed / T.expected_m0).sort_values("ratio").reset_index(drop=True)
    x = np.arange(len(T))
    a.vlines(x - 0.15, T.lo_m0 / T.expected_m0, T.hi_m0 / T.expected_m0, color=C_M0, lw=3,
             label=f"M0, independent passes ({int(T.in_m0.sum())}/{len(T)} inside)")
    a.vlines(x + 0.15, T.lo_m2 / T.expected_m0, T.hi_m2 / T.expected_m0, color=C_M2, lw=3,
             label=f"M2, day effect ({int(T.in_m2.sum())}/{len(T)} inside)")
    a.scatter(x, T.ratio, color=INK, s=18, zorder=3, label="observed")
    a.axhline(1, color=MUTED, lw=1, ls="--")
    a.set_xticks(x, [f"{i[:4]} ({n})" for i, n in zip(T.id, T.passes)], fontsize=6, rotation=90)
    a.set_ylabel("detections / expected (M0)")
    a.set_title("a. Held-out stream: 90 % predictive interval of its detections", loc="left", fontsize=9)
    a.legend(fontsize=7, loc="upper left")
    m, lo, hi = post
    order = np.argsort(m)
    ids = np.array(res["streams"])[order]
    rms = W.set_index("id").loc[ids].rms_db.values
    y = np.arange(len(ids))
    b.hlines(y, np.exp(lo[order]), np.exp(hi[order]), color=C_M2, lw=2)
    sc = b.scatter(np.exp(m[order]), y, c=rms, cmap="Greys", vmin=-55, vmax=-30, edgecolor=INK, s=28, zorder=3)
    b.axvline(1, color=MUTED, lw=1, ls="--")
    b.set_xscale("log")
    b.set_yticks(y, [i[:4] for i in ids], fontsize=6)
    b.set_xlabel("day effect on the odds of detection, exp(v), 90 % posterior interval")
    b.set_title(f"b. Posterior day effects (tau = {res['M2']['tau']:.2f})", loc="left", fontsize=9)
    cb = fig.colorbar(sc, ax=b, fraction=0.04, pad=0.02)
    cb.set_label("background level (rms dB)", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_day_effect.png", dpi=200)
    plt.close(fig)


def fig_duration(dur, tau):
    """Share of streams whose expected evidence passes the clock-search threshold within d hours, on a bad, median
    and good day (one line per day type)."""
    thr = {int(k): v["p95_max_wrong"] for k, v in json.load(open(R / "llr_check.json"))["threshold"].items()}
    d = np.arange(1, 9)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for (k, v), c in zip(dur.items(), ["#f47230", MUTED, "#257de0"]):
        r = np.array(list(v["rate_by_stream"].values()))
        share = [np.mean(r * h >= thr[h]) for h in d]
        ax.plot(d, share, color=c, lw=2, marker="o", ms=4, label=f"{k}: {v['median_nats_per_hour']:.1f} nats/h (median)")
    ax.set_xlabel("recording length (h)")
    ax.set_ylabel("share of streams expected\nto reach the threshold")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Same place, same traffic: the day decides the length (tau = {tau:.2f})", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_day_duration.png", dpi=200)
    plt.close(fig)


def main():
    D, W = load()
    X = design(D)
    n, G = len(D), D.g.max() + 1
    m0, m0c = pooled(D, X)
    m1 = fit(LatentDayLogit(D.y.values, X, D.g.values), np.r_[m0.params, -0.5, 0.0])
    m2 = fit(RandomDayLogit(D.y.values, X, D.g.values), np.r_[m0.params, np.log(0.5)])
    rms = W.rms_db.values
    z = ((rms - rms.mean()) / rms.std())[:, None]
    m3 = fit(RandomDayLogit(D.y.values, X, D.g.values, Z=z), np.r_[m2.params[:4], 0.0, m2.params[4]])
    b2, _, tau = m2.model.split(m2.params)
    lr = 2 * (m2.llf - m0.llf)
    res = dict(passes=n, streams=list(W.id), streams_n=int(G), detected=int(D.y.sum()),
               detected_by_stream=D.groupby("id").y.agg(["size", "sum"]).astype(int).to_dict("index"))
    res["M0"] = dict(**info(m0.llf, 4, n), params=dict(zip(NAMES, m0.params.round(4))),
                     se_naive=dict(zip(NAMES, m0.bse.round(4))), se_cluster_stream=dict(zip(NAMES, m0c.bse.round(4))))
    res["M1"] = dict(**info(m1.llf, 6, n), params=dict(zip(NAMES, m1.params[:4].round(4))),
                     delta=float(m1.params[4]), pi=float(special.expit(m1.params[5])),
                     se=dict(zip(NAMES + ["delta", "logit pi"], m1.bse.round(4))))
    res["M2"] = dict(**info(m2.llf, 5, n), params=dict(zip(NAMES, b2.round(4))),
                     se=dict(zip(NAMES + ["log tau"], m2.bse.round(4))), tau=float(tau),
                     tau_95ci=[float(np.exp(m2.params[4] - 1.96 * m2.bse[4])), float(np.exp(m2.params[4] + 1.96 * m2.bse[4]))],
                     icc_latent=float(tau ** 2 / (tau ** 2 + np.pi ** 2 / 3)),
                     odds_range_10_90=[float(np.exp(-1.2816 * tau)), float(np.exp(1.2816 * tau))],
                     lr_vs_m0=float(lr), p_vs_m0=float(0.5 * stats.chi2.sf(lr, 1)))
    b3, g3, tau3 = m3.model.split(m3.params)
    res["M3"] = dict(**info(m3.llf, 6, n), params=dict(zip(NAMES, b3.round(4))), rms_db_per_sd=float(g3[0]),
                     rms_db_per_sd_se=float(m3.bse[4]), tau=float(tau3), lr_vs_m2=float(2 * (m3.llf - m2.llf)),
                     p_vs_m2=float(stats.chi2.sf(2 * (m3.llf - m2.llf), 1)),
                     tau_explained=float(1 - tau3 ** 2 / tau ** 2))
    ck = np.log1p(np.abs(W.clock_correction_s.values))
    zc = ((ck - ck.mean()) / ck.std())[:, None]
    m3c = fit(RandomDayLogit(D.y.values, X, D.g.values, Z=zc), np.r_[m2.params[:4], 0.0, m2.params[4]])
    _, gc, tauc = m3c.model.split(m3c.params)
    res["M3_clock"] = dict(**info(m3c.llf, 6, n), log_abs_clock_per_sd=float(gc[0]), se=float(m3c.bse[4]),
                           tau=float(tauc), lr_vs_m2=float(2 * (m3c.llf - m2.llf)),
                           p_vs_m2=float(stats.chi2.sf(2 * (m3c.llf - m2.llf), 1)),
                           tau_explained=float(1 - tauc ** 2 / tau ** 2))
    m4 = fit(DayHourLogit(D.y.values, X, D.g.values, D.hour.values), np.r_[m2.params, np.log(0.3)])
    res["M4"] = dict(**info(m4.llf, 6, n), params=dict(zip(NAMES, m4.params[:4].round(4))),
                     tau_day=float(np.exp(m4.params[4])), sigma_hour=float(np.exp(m4.params[5])),
                     lr_vs_m2=float(2 * (m4.llf - m2.llf)), p_vs_m2=float(0.5 * stats.chi2.sf(2 * (m4.llf - m2.llf), 1)),
                     hours=int(m4.model.H))
    # sensitivity: the stream with the largest clock correction (WXXW, 108 s) and the loudest background left out
    keep = (D.id != "WXXWgqXGh80").values
    D2 = D[keep].reset_index(drop=True)
    g2 = pd.factorize(D2.g)[0]
    m0b = sm.Logit(D2.y.values, X[keep]).fit(disp=0)
    m2b = fit(RandomDayLogit(D2.y.values, X[keep], g2), np.r_[m0b.params, np.log(0.5)])
    b2b, _, taub = m2b.model.split(m2b.params)
    lrb = 2 * (m2b.llf - m0b.llf)
    res["M2_without_WXXW"] = dict(params=dict(zip(NAMES, b2b.round(4))), tau=float(taub), lr_vs_m0=float(lrb),
                                  p_vs_m0=float(0.5 * stats.chi2.sf(lrb, 1)),
                                  odds_range_10_90=[float(np.exp(-1.2816 * taub)), float(np.exp(1.2816 * taub))])
    post = m2.model.posterior(m2.params)
    res["posterior_day_effect"] = {v: dict(mean=float(a), lo=float(b), hi=float(c), rms_db=float(r))
                                   for v, a, b, c, r in zip(W.id, *post, W.rms_db)}
    T = loso(D, X)
    res["loso"] = dict(ll_m0=float(T.ll_m0.sum()), ll_m2=float(T.ll_m2.sum()), coverage90_m0=float(T.in_m0.mean()),
                       coverage90_m2=float(T.in_m2.mean()), streams_m2_better=int((T.ll_m2 > T.ll_m0).sum()),
                       by_stream=T.round(3).to_dict("records"))
    res["duration"] = duration(D, X, b2, tau, W)
    res["duration_without_WXXW_tau"] = duration(D, X, b2b, taub, W)
    (R / "day_effect.json").write_text(json.dumps(res, indent=1))
    fig_effect(T, post, W, res)
    fig_duration(res["duration_without_WXXW_tau"], taub)
    print(json.dumps({k: res[k] for k in ("M3_clock", "M4", "M2_without_WXXW")}, indent=1))
    print("LOSO", {k: v for k, v in res["loso"].items() if k != "by_stream"})
    for key in ("duration", "duration_without_WXXW_tau"):
        print(key, {k: {kk: vv for kk, vv in v.items() if kk != "rate_by_stream"} for k, v in res[key].items()})


if __name__ == "__main__":
    main()
