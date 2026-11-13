"""Count models (ORCS E4200 topic 2): how many propeller aircraft pass within 2.5 km of a place in 30 min?
Fits by maximum likelihood, on the 200 cells x 60 daytime windows of results/exposure/dispersion_counts.csv
(scripts/flyby_dispersion.py: 10 km cells with a daytime mean >= 0.5, 50 per region; 08:00-18:00 local, 3 days):
  window level (each 30-min count one draw): Poisson (lambda); Poisson regression (hour; hour + region + day);
  latent-class Poisson (2, 3 classes: lambda_c, pi_c); NBD (gamma mixing: r, alpha, mean r/alpha); zero-inflated
  Poisson and NBD (pi_0); NBD regression (lambda_0 ~ gamma(r, alpha) times exp(x beta));
  place level (the 60 windows of a cell share one rate): latent classes (2, 3) and NBD across places, and NBD
  across places with hour, region and day multipliers.
Compares them by log-likelihood, AIC, BIC (n = number of windows) and likelihood-ratio tests for nested pairs,
gives observed against expected counts 0..9, 10+ and the decision numbers: P(>= 1), P(>= 3) per 30 min at a random
place and the share of places whose rate is >= 3 per 30 min. Cells within 7 km of a 5-degree latitude band edge
of the counting are left out (their counts are doubled there, see BAND_EDGES).
Usage: python scripts/count_models.py [--counts results/exposure/dispersion_counts.csv] [--out results/count_models]"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, expit
from scipy.stats import chi2, gamma as gamma_d

# scripts/flyby_dispersion.py counts in 5-degree latitude bands that overlap by 0.05 deg and sums them: an aircraft
# point in an overlap is counted twice. Cells whose 2.5 km circle reaches an overlap are dropped.
BAND_EDGES, BAND_REACH = np.array([29.5, 34.5, 39.5, 44.5]), 0.05 + 0.0225
XS = np.arange(11)  # histogram bins 0..9 and 10+


def load_counts(path):
    """Counts sorted by cell, day, window; the cells dropped for the band overlap."""
    d = pd.read_csv(path).sort_values(["cell", "day", "local_start"]).reset_index(drop=True)
    lat = d.groupby("cell").lat.first()
    bad = lat.index[np.min(np.abs(lat.values[:, None] - BAND_EDGES), 1) < BAND_REACH]
    return d[~d.cell.isin(bad)].reset_index(drop=True), [int(c) for c in bad]


def pois_lp(x, lam):
    return x * np.log(lam) - lam - gammaln(x + 1)


def nbd_lp(x, r, a, t=1.0):
    """log P(X = x), X ~ Poisson(lambda t), lambda ~ gamma(shape r, rate alpha)."""
    return gammaln(r + x) - gammaln(r) - gammaln(x + 1) + r * np.log(a / (a + t)) + x * np.log(t / (a + t))


def dummies(s):
    lv = sorted(s.unique())
    return np.stack([(s == v).values.astype(float) for v in lv[1:]], 1), [str(v) for v in lv[1:]], str(lv[0])


def fit(nll, starts):
    """Best of several L-BFGS-B starts: (result, log-likelihood of each start)."""
    res = [minimize(nll, np.asarray(s, float), method="L-BFGS-B") for s in starts]
    return min(res, key=lambda r: r.fun), [round(-r.fun, 3) for r in res]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--counts", default="results/exposure/dispersion_counts.csv")
    ap.add_argument("--out", default="results/count_models"); ap.add_argument("--grid", type=int, default=200, help="place-rate grid points")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d, dropped = load_counts(a.counts)
    x = d["count"].values.astype(float); N = len(x)
    cell = pd.factorize(d.cell)[0]; G = cell.max() + 1
    S = np.bincount(cell, x); T = np.bincount(cell).astype(float); lfx = np.bincount(cell, gammaln(x + 1))
    Hh, hl, h0 = dummies(d.local_start.str[:2]); Rg, rl, r0 = dummies(d.region); Dy, dl, d0 = dummies(d.day)
    Xh, Xf = Hh, np.c_[Hh, Rg, Dy]; names_f = [f"hour {h}" for h in hl] + [f"region {r}" for r in rl] + [f"day {v}" for v in dl]
    xb = x[:, None]; m0 = x.mean()
    def tail(P):  # last column becomes P(X >= 10)
        P = np.broadcast_to(P, (N, len(XS))).copy(); P[:, -1] = 1 - P[:, :-1].sum(1); return P
    classes = lambda lam, pi: dict(lam=lam[np.argsort(lam)], pi=pi[np.argsort(lam)])
    sm = lambda z: np.exp(np.r_[0.0, z] - logsumexp(np.r_[0.0, z]))  # class sizes from K-1 logits

    def lc_window(th, K):
        lam, pi = np.exp(th[:K]), sm(th[K:])
        return logsumexp(np.log(pi) + pois_lp(xb, lam), 1)
    def lc_panel(th, K):
        lam, pi = np.exp(th[:K]), sm(th[K:])
        return logsumexp(np.log(pi) + S[:, None] * np.log(lam) - T[:, None] * lam, 1) - lfx
    def zi(th, lp):  # zero inflation of a log pmf lp(x) with pi_0 = expit(th[0])
        p0 = expit(th[0]); return np.where(x == 0, np.log(p0 + (1 - p0) * np.exp(lp(np.zeros_like(x)))), np.log(1 - p0) + lp(x))
    def nb_panel(th, X):
        r, al = np.exp(th[:2]); eta = X @ th[2:] if X is not None else np.zeros(N); M = np.bincount(cell, np.exp(eta), G)
        return np.bincount(cell, x * eta, G) - lfx + gammaln(r + S) - gammaln(r) + r * np.log(al) - (r + S) * np.log(al + M)

    LG, first = np.log(np.geomspace(0.003, 40.0, a.grid)), np.r_[0, np.cumsum(T)[:-1]].astype(int)
    def mix_place(th, K, X):
        """Place rate from K classes, or from gamma(r, alpha) on a grid (K = 0); log rates and weights, beta."""
        if K:
            return th[1:K + 1], np.log(sm(th[K + 1:2 * K])), th[2 * K:]
        lw = gamma_d.logpdf(np.exp(LG), np.exp(th[1]), scale=np.exp(-th[2])) + LG
        return LG, lw - logsumexp(lw), th[3:]
    def mix_nb(th, K, X, per_cell=True):
        """Place rate lambda_i mixed over places; its windows NBD with shape r_w and mean lambda_i exp(x beta)."""
        rw = np.exp(th[0]); lg, lw, b = mix_place(th, K, X)
        lm = lg[None, :] + (X @ b if X is not None else np.zeros(N))[:, None]
        A = np.add.reduceat(rw * (np.log(rw) - np.logaddexp(np.log(rw), lm)) + xb * (lm - np.logaddexp(np.log(rw), lm)), first, 0)
        return (lw + A) if not per_cell else logsumexp(lw + A, 1) + np.bincount(cell, gammaln(rw + x) - gammaln(rw) - gammaln(x + 1))
    def mix_pmf(th, K, X):
        rw = np.exp(th[0]); lg, lw, b = mix_place(th, K, X); mu = np.exp(lg[None, :] + (X @ b if X is not None else np.zeros(N))[:, None])
        return tail(np.stack([np.exp(logsumexp(lw + nbd_lp(k, rw, rw, mu), 1)) for k in XS], 1))
    def mix_par(th, K, X, names=()):
        lg, lw, b = mix_place(th, K, X)
        p = dict(r_w=np.exp(th[0])) | (classes(np.exp(lg), np.exp(lw)) if K else dict(r=np.exp(th[1]), alpha=np.exp(th[2]), mean=np.exp(th[1] - th[2])))
        return p | {f"exp(beta) {n}": np.exp(v) for n, v in zip(names, b)}

    lam_st = lambda K: [np.log(m0) + np.linspace(-s, s, K) for s in (0.5, 1.0, 2.0)]
    models = {  # name: (log-lik per unit, starts, parameters, pmf (N or 1, 11), place-rate shares)
        "Poisson": (lambda t: pois_lp(x, np.exp(t[0])), [[np.log(m0)]],
                    lambda t: dict(lam=np.exp(t[0])), lambda t: tail(np.exp(pois_lp(XS, np.exp(t[0]))))),
        "Poisson regression: hour": (lambda t: pois_lp(x, np.exp(t[0] + Xh @ t[1:])), [np.r_[np.log(m0), np.zeros(Xh.shape[1])]],
                    lambda t: dict(lam_ref=np.exp(t[0]), **{f"exp(beta) hour {h}": np.exp(b) for h, b in zip(hl, t[1:])}),
                    lambda t: tail(np.exp(pois_lp(XS, np.exp(t[0] + Xh @ t[1:])[:, None])))),
        "Poisson regression: hour + region + day": (lambda t: pois_lp(x, np.exp(t[0] + Xf @ t[1:])), [np.r_[np.log(m0), np.zeros(Xf.shape[1])]],
                    lambda t: dict(lam_ref=np.exp(t[0]), **{f"exp(beta) {n}": np.exp(b) for n, b in zip(names_f, t[1:])}),
                    lambda t: tail(np.exp(pois_lp(XS, np.exp(t[0] + Xf @ t[1:])[:, None])))),
    }
    for K in (2, 3):
        models[f"latent classes, window: {K}"] = (lambda t, K=K: lc_window(t, K), [np.r_[s, np.zeros(K - 1)] for s in lam_st(K)],
            lambda t, K=K: classes(np.exp(t[:K]), sm(t[K:])),
            lambda t, K=K: tail(sm(t[K:]) @ np.exp(pois_lp(XS[None, :], np.exp(t[:K])[:, None]))))
    models.update({
        "NBD": (lambda t: nbd_lp(x, *np.exp(t)), [[0.0, -np.log(m0)], [2.0, 2 - np.log(m0)]],
                lambda t: dict(r=np.exp(t[0]), alpha=np.exp(t[1]), mean=np.exp(t[0] - t[1])), lambda t: tail(np.exp(nbd_lp(XS, *np.exp(t))))),
        "zero-inflated Poisson": (lambda t: zi(t, lambda y: pois_lp(y, np.exp(t[1]))), [[-2.0, np.log(m0)], [0.0, np.log(2 * m0)]],
                lambda t: dict(pi0=expit(t[0]), lam=np.exp(t[1])),
                lambda t: tail((1 - expit(t[0])) * np.exp(pois_lp(XS, np.exp(t[1]))) + expit(t[0]) * (XS == 0))),
        "zero-inflated NBD": (lambda t: zi(t, lambda y: nbd_lp(y, *np.exp(t[1:]))), [[-3.0, 0.0, -np.log(m0)], [-1.0, 1.0, 1 - np.log(m0)]],
                lambda t: dict(pi0=expit(t[0]), r=np.exp(t[1]), alpha=np.exp(t[2]), mean_nonzero_class=np.exp(t[1] - t[2])),
                lambda t: tail((1 - expit(t[0])) * np.exp(nbd_lp(XS, *np.exp(t[1:]))) + expit(t[0]) * (XS == 0))),
        "NBD regression: hour + region + day": (lambda t: nbd_lp(x, np.exp(t[0]), np.exp(t[1]), np.exp(Xf @ t[2:])), [np.r_[0.0, -np.log(m0), np.zeros(Xf.shape[1])]],
                lambda t: dict(r=np.exp(t[0]), alpha=np.exp(t[1]), mean_ref=np.exp(t[0] - t[1]), **{f"exp(beta) {n}": np.exp(b) for n, b in zip(names_f, t[2:])}),
                lambda t: tail(np.exp(nbd_lp(XS, np.exp(t[0]), np.exp(t[1]), np.exp(Xf @ t[2:])[:, None])))),
    })
    for K in (2, 3):
        models[f"latent classes, place: {K}"] = (lambda t, K=K: lc_panel(t, K), [np.r_[s, np.zeros(K - 1)] for s in lam_st(K)],
            lambda t, K=K: classes(np.exp(t[:K]), sm(t[K:])),
            lambda t, K=K: tail(sm(t[K:]) @ np.exp(pois_lp(XS[None, :], np.exp(t[:K])[:, None]))))
    models.update({
        "NBD, place": (lambda t: nb_panel(t, None), [[0.0, -np.log(m0)], [2.0, 2 - np.log(m0)]],
                lambda t: dict(r=np.exp(t[0]), alpha=np.exp(t[1]), mean=np.exp(t[0] - t[1])), lambda t: tail(np.exp(nbd_lp(XS, *np.exp(t))))),
        "NBD, place, regression: hour + region + day": (lambda t: nb_panel(t, Xf), [np.r_[0.0, -np.log(m0), np.zeros(Xf.shape[1])]],
                lambda t: dict(r=np.exp(t[0]), alpha=np.exp(t[1]), mean_ref=np.exp(t[0] - t[1]), **{f"exp(beta) {n}": np.exp(b) for n, b in zip(names_f, t[2:])}),
                lambda t: tail(np.exp(nbd_lp(XS, np.exp(t[0]), np.exp(t[1]), np.exp(Xf @ t[2:])[:, None])))),
    })
    for K in (2, 3):
        models[f"latent classes of places, NBD windows: {K}"] = (lambda t, K=K: mix_nb(t, K, None), [np.r_[np.log(3.0), s, np.zeros(K - 1)] for s in lam_st(K)],
            lambda t, K=K: mix_par(t, K, None), lambda t, K=K: mix_pmf(t, K, None))
    models["gamma over places, NBD windows"] = (lambda t: mix_nb(t, 0, None), [[np.log(3.0), 1.0, 1.0], [np.log(10.0), 0.0, 0.0]],
        lambda t: mix_par(t, 0, None), lambda t: mix_pmf(t, 0, None))
    models["gamma over places, NBD windows, regression: hour + region + day"] = (lambda t: mix_nb(t, 0, Xf), lambda: [np.r_[fits["gamma over places, NBD windows"], np.zeros(Xf.shape[1])]],
        lambda t: mix_par(t, 0, Xf, names_f), lambda t: mix_pmf(t, 0, Xf))

    obs = np.bincount(np.minimum(x, 10).astype(int), minlength=11).astype(float)
    rows, fits = [], {}
    for name, (ll, starts, par, pm) in models.items():
        r, lls = fit(lambda t: -np.sum(ll(t)), starts() if callable(starts) else starts); k = len(r.x); L = -r.fun
        E = pm(r.x).sum(0); fits[name] = r.x
        P = pm(r.x); p_ge1, p_ge3 = float(1 - P[:, 0].mean()), float(1 - P[:, :3].sum(1).mean())
        pr = {q: (np.asarray(v).round(5).tolist() if np.ndim(v) else round(float(v), 5)) for q, v in par(r.x).items()}
        rows.append(dict(model=name, k=k, loglik=round(L, 3), aic=round(2 * k - 2 * L, 2), bic=round(k * np.log(N) - 2 * L, 2),
                         converged=bool(r.success), max_abs_grad=float(np.max(np.abs(r.jac))), loglik_by_start=lls,
                         params=pr, expected=E.round(2).tolist(), expected_sum=round(float(E.sum()), 3),
                         chi2_0_to_10plus=round(float(np.sum((obs - E) ** 2 / E)), 1), p_ge1=round(p_ge1, 4), p_ge3=round(p_ge3, 4)))
    by = {m["model"]: m for m in rows}

    # share of places whose rate is >= 3 per 30 min: mixing distribution, and per-cell posterior means (place models)
    gsf = lambda thr, t: float(gamma_d.sf(thr, np.exp(t[0]), scale=np.exp(-t[1])))
    sh = {"observed: cells with a 60-window mean >= 3": float(np.mean(S / T >= 3)), "Poisson": float(np.exp(fits["Poisson"][0]) >= 3)}
    for K in (2, 3):
        for lvl in ("window", "place"):
            t = fits[f"latent classes, {lvl}: {K}"]; sh[f"latent classes, {lvl}: {K}"] = float(np.sum(sm(t[K:])[np.exp(t[:K]) >= 3]))
    sh["NBD (mixing over windows)"] = gsf(3, fits["NBD"]); sh["NBD, place (gamma over places)"] = gsf(3, fits["NBD, place"])
    t = fits["NBD, place"]; r_, a_ = np.exp(t[:2]); post = (r_ + S) / (a_ + T)
    sh["NBD, place: cells with posterior mean (r + S_i) / (alpha + n_i) >= 3"] = float(np.mean(post >= 3))
    t = fits["NBD, place, regression: hour + region + day"]; r2, a2 = np.exp(t[:2]); mu = np.exp(Xf @ t[2:])
    mbar = np.bincount(cell, mu) / T  # each cell's mean multiplier over its 60 windows (region and day mix)
    sh["NBD, place, regression (gamma over places, at each cell's mean multiplier)"] = float(np.mean(gamma_d.sf(3 / mbar, r2, scale=1 / a2)))
    post2 = (r2 + S) / (a2 + np.bincount(cell, mu)) * mbar
    sh["NBD, place, regression: cells with posterior mean >= 3"] = float(np.mean(post2 >= 3))
    for nm, K, X in [("latent classes of places, NBD windows: 2", 2, None), ("latent classes of places, NBD windows: 3", 3, None),
                     ("gamma over places, NBD windows", 0, None), ("gamma over places, NBD windows, regression: hour + region + day", 0, Xf)]:
        t = fits[nm]; lg, lw, b = mix_place(t, K, X); mb = np.bincount(cell, np.exp(X @ b)) / T if X is not None else np.ones(G)
        sh[nm] = float(np.mean((np.exp(lw)[None, :] * (np.exp(lg)[None, :] * mb[:, None] >= 3)).sum(1)) if K else
                       np.mean(gamma_d.sf(3 / mb, np.exp(t[1]), scale=np.exp(-t[2]))))
        w = mix_nb(t, K, X, per_cell=False); w = np.exp(w - logsumexp(w, 1, keepdims=True))
        sh[nm + ": cells with posterior mean >= 3"] = float(np.mean((w @ np.exp(lg)) * mb >= 3))
        if nm.startswith("gamma") and X is None:
            post = w @ np.exp(lg)

    lrt_pairs = [("Poisson", "Poisson regression: hour", "regular"), ("Poisson regression: hour", "Poisson regression: hour + region + day", "regular"),
                 ("Poisson", "NBD", "boundary"), ("Poisson", "zero-inflated Poisson", "boundary"), ("NBD", "zero-inflated NBD", "boundary"),
                 ("zero-inflated Poisson", "zero-inflated NBD", "boundary"), ("NBD", "NBD regression: hour + region + day", "regular"),
                 ("Poisson regression: hour + region + day", "NBD regression: hour + region + day", "boundary"),
                 ("Poisson", "latent classes, window: 2", "non-regular"), ("latent classes, window: 2", "latent classes, window: 3", "non-regular"),
                 ("Poisson", "latent classes, place: 2", "non-regular"), ("latent classes, place: 2", "latent classes, place: 3", "non-regular"),
                 ("Poisson", "NBD, place", "boundary"), ("NBD, place", "NBD, place, regression: hour + region + day", "regular"),
                 ("NBD", "latent classes of places, NBD windows: 2", "non-regular"),
                 ("latent classes of places, NBD windows: 2", "latent classes of places, NBD windows: 3", "non-regular"),
                 ("NBD, place", "gamma over places, NBD windows", "boundary"), ("NBD", "gamma over places, NBD windows", "boundary"),
                 ("gamma over places, NBD windows", "gamma over places, NBD windows, regression: hour + region + day", "regular")]
    lrt = []
    for m0_, m1_, kind in lrt_pairs:
        lr = 2 * (by[m1_]["loglik"] - by[m0_]["loglik"]); df = by[m1_]["k"] - by[m0_]["k"]
        p = chi2.sf(lr, df) * (0.5 if kind == "boundary" and df == 1 else 1.0)
        lrt.append(dict(restricted=m0_, general=m1_, lr=round(lr, 2), df=df, p=float(p), kind=kind))
    checks = dict(nesting_ok=all(l["lr"] >= -1e-3 for l in lrt), expected_sums_ok=all(abs(m["expected_sum"] - N) < 1e-6 * N for m in rows),
                  all_converged=all(m["converged"] for m in rows))
    dev = x - np.repeat(S / T, T.astype(int)); same = (np.r_[d.day.values[1:] == d.day.values[:-1]] & (cell[1:] == cell[:-1]))
    lag1 = float(np.corrcoef(dev[:-1][same], dev[1:][same])[0, 1])
    best = min(rows, key=lambda m: m["bic"])
    out = dict(n_windows=N, n_cells=int(G), dropped_cells_band_overlap=dropped, mean_per_30min=round(float(m0), 4),
               bins="0..9, 10+", observed=obs.tolist(), observed_p_ge1=round(float(np.mean(x >= 1)), 4), observed_p_ge3=round(float(np.mean(x >= 3)), 4),
               models=rows, lrt=lrt, share_of_places_rate_ge3_per_30min={q: round(v, 4) for q, v in sh.items()},
               best_aic=min(rows, key=lambda m: m["aic"])["model"], best_bic=best["model"], checks=checks,
               lag1_autocorrelation_within_cell_day=round(lag1, 3),
               note="BIC uses n = number of windows; window-level models treat the 60 windows of a cell as independent draws.")
    json.dump(out, open(f"{a.out}/count_models.json", "w"), indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(XS, obs, color="0.8", label="observed")
    for nm, st in [("Poisson", "o-"), ("Poisson regression: hour + region + day", "s--"), ("latent classes, window: 3", "^-"),
                   ("NBD", "d-"), ("NBD, place, regression: hour + region + day", "x-"),
                   ("gamma over places, NBD windows, regression: hour + region + day", "v-")]:
        ax[0].plot(XS, by[nm]["expected"], st, ms=4, label=nm)
    ax[0].set_yscale("log"); ax[0].set_ylim(0.5, 2e4); ax[0].set_xticks(XS, [str(i) for i in XS[:-1]] + ["10+"])
    ax[0].set_xlabel("close propeller aircraft in 30 min"); ax[0].set_ylabel("windows"); ax[0].legend(fontsize=7, loc="upper right")
    lg = np.linspace(0.01, 8, 400); t = fits["gamma over places, NBD windows"][1:]
    ax[1].hist(np.minimum(S / T, 8), bins=40, range=(0, 8), density=True, color="0.8", label="cells: observed mean")
    ax[1].hist(np.minimum(post, 8), bins=40, range=(0, 8), density=True, histtype="step", color="k", label="cells: posterior mean")
    ax[1].plot(lg, gamma_d.pdf(lg, np.exp(t[0]), scale=np.exp(-t[1])), "r-", label=f"gamma mixing r={np.exp(t[0]):.2f}, alpha={np.exp(t[1]):.2f}")
    ax[1].axvline(3, color="0.4", ls=":"); ax[1].set_xlabel("place rate lambda (aircraft per 30 min, clipped at 8)")
    ax[1].set_ylabel("density"); ax[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{a.out}/count_models.png", dpi=120)

    print(f"{N} windows, {G} cells (dropped {dropped}), mean {m0:.3f} per 30 min, observed P(>=1) {out['observed_p_ge1']}, P(>=3) {out['observed_p_ge3']}")
    print(f"{'model':46s} {'k':>3s} {'loglik':>10s} {'AIC':>9s} {'BIC':>9s} {'chi2':>8s} {'P>=1':>6s} {'P>=3':>6s} conv")
    for m in rows:
        print(f"{m['model']:46s} {m['k']:3d} {m['loglik']:10.1f} {m['aic']:9.1f} {m['bic']:9.1f} {m['chi2_0_to_10plus']:8.1f} {m['p_ge1']:6.3f} {m['p_ge3']:6.3f} {m['converged']}")
    for l in lrt:
        print(f"LRT {l['restricted']} < {l['general']}: LR {l['lr']:.1f} df {l['df']} p {l['p']:.2g} ({l['kind']})")
    print("observed", obs.astype(int).tolist()); print("share of places with rate >= 3 / 30 min:", out["share_of_places_rate_ge3_per_30min"])
    print(f"lag-1 autocorrelation of window counts within a cell and day (around the cell mean): {lag1:.3f}")
    print("checks", checks, "| best AIC:", out["best_aic"], "| best BIC:", out["best_bic"])


if __name__ == "__main__":
    main()
