"""NYC only: count and waiting-time models (as scripts/count_models.py and scripts/timing_models.py) fitted on the
aircraft actually DETECTED in the 20 NYC streams (detector hits, as scripts/nyc_usable_flybys.py part 1), not on
ADS-B traffic. Time of a hit = hour index * 3600 + time of closest approach within the hour.
Counts: hits per 30-min window (two per stream hour), models
  Poisson (one rate); NBD (gamma rate per window); zero-inflated Poisson; Poisson with a gamma rate per stream
  (one rate per recording day); gamma rate per stream x NBD within stream (stream and window heterogeneity).
Waits: from every 30-min window start in each stream to the k-th hit (k = 1, 2, 3), exact times, right-censored at
  the stream end; exponential, Weibull, exponential-gamma (Pareto II), Weibull-gamma; Kaplan-Meier comparison;
  recording length for P(k-th hit) = 50 / 80 / 95 %, 95 % intervals by bootstrap over streams.
Outputs: results/nyc_detected/nyc_detected.json, report/progress_2a/figures/fig_nyc_detected_wait.png
Usage: python -I scripts/nyc_detected_timing.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import gammaincc, gammaln
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
OUT = ROOT / "results/nyc_detected"
FIG = ROOT / "report/progress_2a/figures"
W = 0.5  # window length, hours
RNG = np.random.default_rng(2026)


def load():
    import nyc_usable_flybys as N
    P = N.nyc_passes()
    P["h"] = P.unit.str.rsplit("_h", n=1).str[1].astype(int)
    S = {}
    for s, g in P.groupby("stream"):
        H = int(g.h.max()) + 1
        t = np.sort((g.h.values * 3600 + g.th_s.values)[g.hit.values > 0]) / 3600.0
        S[s] = dict(T=H, t=t)
    return S


# ---------------- counts ----------------
def counts(S):
    X, G = [], []
    for gi, (s, d) in enumerate(S.items()):
        c = np.histogram(d["t"], bins=np.arange(0, d["T"] + 1e-9, W))[0]
        X += list(c); G += [gi] * len(c)
    return np.array(X), np.array(G)


def nb_lp(x, r, m):  # NB with shape r, mean m
    return gammaln(x + r) - gammaln(r) - gammaln(x + 1) + r * np.log(r / (r + m)) + x * np.log(m / (r + m))


def fit_counts(X, G):
    ng = G.max() + 1
    lx = gammaln(X + 1)
    xs = np.bincount(G, X, ng); ns = np.bincount(G, minlength=ng).astype(float)
    lxs = np.bincount(G, lx, ng)
    # log-lambda grid for the stream-level integral
    u, wq = np.polynomial.hermite_e.hermegauss(60)

    def m_pois(th):
        m = np.exp(th[0]); return np.sum(X * np.log(m) - m - lx)

    def m_nbd(th):
        return np.sum(nb_lp(X, np.exp(th[0]), np.exp(th[1])))

    def m_zip(th):
        m, pi = np.exp(th[0]), 1 / (1 + np.exp(-th[1]))
        p0 = np.log(pi + (1 - pi) * np.exp(-m))
        return np.sum(np.where(X == 0, p0, np.log(1 - pi) + X * np.log(m) - m - lx))

    def m_stream(th):  # gamma rate per stream: lambda_s ~ Gamma(r, rate a); per-window mean lambda_s
        r, a = np.exp(th[0]), np.exp(th[1])
        return np.sum(gammaln(r + xs) - gammaln(r) + r * np.log(a) - (r + xs) * np.log(a + ns) - lxs)

    def m_stream_nbd(th):  # lambda_s ~ Gamma(r, mean mu), windows NB(k, lambda_s); integral by quadrature on log scale
        r, mu, k = np.exp(th[0]), np.exp(th[1]), np.exp(th[2])
        # Gamma(r, mean mu) density integrated with a log-normal-shaped proposal around mu
        sd = np.sqrt(np.log1p(1 / r)) + 0.3
        lam = mu * np.exp(sd * u - 0.5 * sd ** 2)
        lg = (r * np.log(r / mu) - gammaln(r) + (r - 1) * np.log(lam) - r * lam / mu)  # gamma log pdf
        lprop = -0.5 * ((np.log(lam / mu) + 0.5 * sd ** 2) / sd) ** 2 - np.log(lam * sd * np.sqrt(2 * np.pi))
        lw = np.log(wq / np.sqrt(2 * np.pi)) + lg - lprop
        tot = 0.0
        for g in range(ng):
            x = X[G == g]
            ll = np.array([np.sum(nb_lp(x, k, L)) for L in lam]) + lw
            tot += np.logaddexp.reduce(ll)
        return tot

    mean = X.mean()
    M = {"Poisson (one rate)": (m_pois, [np.log(mean)]),
         "NBD (gamma rate per window)": (m_nbd, [0.0, np.log(mean)]),
         "zero-inflated Poisson": (m_zip, [np.log(mean), -1.0]),
         "Poisson, gamma rate per stream (day)": (m_stream, [0.0, -np.log(mean)]),
         "gamma rate per stream x NBD within stream": (m_stream_nbd, [0.0, np.log(mean), 1.0])}
    res = {}
    for name, (f, x0) in M.items():
        o = minimize(lambda th: -f(np.array(th)), x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-6))
        k = len(x0); ll = -o.fun
        res[name] = dict(params=k, loglik=round(ll, 1), aic=round(2 * k - 2 * ll, 1), bic=round(k * np.log(len(X)) - 2 * ll, 1),
                         theta=[round(float(v), 4) for v in np.exp(o.x)])
    ll = {k: v["loglik"] for k, v in res.items()}
    tests = {"NBD vs Poisson (boundary)": 2 * (ll["NBD (gamma rate per window)"] - ll["Poisson (one rate)"]),
             "stream gamma vs Poisson (boundary)": 2 * (ll["Poisson, gamma rate per stream (day)"] - ll["Poisson (one rate)"]),
             "stream gamma x NBD vs stream gamma (boundary)": 2 * (ll["gamma rate per stream x NBD within stream"] - ll["Poisson, gamma rate per stream (day)"])}
    tests = {k: dict(LR=round(v, 1), p_half_chi2_1=float(0.5 * chi2.sf(v, 1))) for k, v in tests.items()}
    r_s, a_s = res["Poisson, gamma rate per stream (day)"]["theta"]
    per_hour = np.bincount(G, X) / (np.bincount(G) * W)
    return dict(windows=len(X), hits=int(X.sum()), mean_per_30min=round(float(mean), 3), var_per_30min=round(float(X.var()), 3),
                share_zero=round(float(np.mean(X == 0)), 3), models=res, tests=tests,
                stream_rate_per_hour=dict(min=round(float(per_hour.min()), 2), median=round(float(np.median(per_hour)), 2),
                                          max=round(float(per_hour.max()), 2)),
                stream_gamma_cv=round(float(1 / np.sqrt(r_s)), 3))


# ---------------- waits ----------------
def waits(S, k, streams=None):
    T, E, gid = [], [], []
    for gi, s in enumerate(streams or list(S)):
        d = S[s]
        for st in np.arange(0, d["T"] - 1e-9, W):
            after = d["t"][d["t"] >= st] - st
            if len(after) >= k:
                T.append(after[k - 1]); E.append(1)
            else:
                T.append(d["T"] - st); E.append(0)
            gid.append(gi)
    return np.array(T), np.array(E), np.array(gid)


def surv(t, th, kind, weib, k):
    L = np.clip(t, 1e-9, None) ** (np.exp(th[-1]) if weib else 1.0)
    if kind == "pois":
        return gammaincc(k, np.exp(th[0]) * L)
    r, a = np.exp(th[0]), np.exp(th[1])
    return sum(np.exp(gammaln(x + r) - gammaln(r) - gammaln(x + 1) + r * np.log(a / (a + L)) + x * np.log(L / (a + L))) for x in range(k))


MODELS = {"exponential": ("pois", False), "Weibull": ("pois", True),
          "exponential-gamma (Pareto II)": ("gam", False), "Weibull-gamma": ("gam", True)}


def nll(th, T, E, kind, weib, k):
    s = surv(T, th, kind, weib, k)
    h = 1e-4
    f = (surv(np.clip(T - h, 1e-9, None), th, kind, weib, k) - surv(T + h, th, kind, weib, k)) / (2 * h)
    return -np.sum(np.where(E > 0, np.log(np.clip(f, 1e-300, None)), np.log(np.clip(s, 1e-300, None))))


def fit_wait(T, E, k):
    out = {}
    for name, (kind, weib) in MODELS.items():
        x0 = ([np.log(1.0)] if kind == "pois" else [0.0, 0.0]) + ([0.0] if weib else [])
        best = None
        for jit in (0.0, 0.5, -0.5):
            o = minimize(nll, np.array(x0) + jit, args=(T, E, kind, weib, k), method="Nelder-Mead",
                         options=dict(maxiter=6000, xatol=1e-7, fatol=1e-7))
            if best is None or o.fun < best.fun:
                best = o
        out[name] = best
    return out


def length_for(p, th, kind, weib, k):
    return brentq(lambda t: 1 - surv(np.array([t]), th, kind, weib, k)[0] - p, 1e-6, 500)


def km(T, E, grid):
    s, out = 1.0, []
    ev = np.sort(np.unique(T[E > 0])); j = 0; res = []
    S_at = {}
    for t in ev:
        n = np.sum(T >= t); d = np.sum((T == t) & (E > 0)); s *= 1 - d / n; S_at[t] = s
    for g in grid:
        prev = [v for t, v in S_at.items() if t <= g]
        out.append(prev[-1] if prev else 1.0)
    return np.array(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = load()
    X, G = counts(S)
    res = dict(streams=len(S), hours=int(sum(d["T"] for d in S.values())), counts=fit_counts(X, G), waits={})
    names = list(S)
    fits1 = None
    for k in (1, 2, 3):
        T, E, _ = waits(S, k)
        F = fit_wait(T, E, k)
        if k == 1:
            fits1 = (T, E, F)
        tab = {}
        for name, o in F.items():
            kind, weib = MODELS[name]; npar = len(o.x)
            tab[name] = dict(params=npar, loglik=round(-o.fun, 1), aic=round(2 * npar + 2 * o.fun, 1),
                             theta=[round(float(v), 4) for v in np.exp(o.x)],
                             minutes=dict({f"p{int(p*100)}": round(60 * length_for(p, o.x, kind, weib, k), 1) for p in (0.5, 0.8, 0.95)}))
        ll = {n: -o.fun for n, o in F.items()}
        tests = {"exponential vs Weibull": 2 * (ll["Weibull"] - ll["exponential"]),
                 "exponential vs Pareto II (boundary)": 2 * (ll["exponential-gamma (Pareto II)"] - ll["exponential"]),
                 "Pareto II vs Weibull-gamma": 2 * (ll["Weibull-gamma"] - ll["exponential-gamma (Pareto II)"])}
        tab["tests"] = {n: dict(LR=round(v, 1), p=float(chi2.sf(v, 1))) for n, v in tests.items()}
        tab["starts"] = int(len(T)); tab["censored"] = int(np.sum(E == 0))
        # bootstrap over streams: recording length, Pareto II and exponential
        B = {"exponential": [], "exponential-gamma (Pareto II)": []}
        for _ in range(200):
            pick = list(RNG.choice(names, len(names)))
            Sb = {f"{i}_{s}": S[s] for i, s in enumerate(pick)}
            Tb, Eb, _ = waits(Sb, k)
            for nm in B:
                kind, weib = MODELS[nm]
                o = minimize(nll, F[nm].x, args=(Tb, Eb, kind, weib, k), method="Nelder-Mead", options=dict(maxiter=3000))
                B[nm].append(60 * length_for(0.8, o.x, kind, weib, k))
        tab["p80_minutes_boot95"] = {nm: [round(float(v), 1) for v in np.percentile(b, [2.5, 97.5])] for nm, b in B.items()}
        res["waits"][f"k={k}"] = tab
        print(k, {n: v["minutes"] for n, v in tab.items() if isinstance(v, dict) and "minutes" in v}, tab["tests"], flush=True)
    (OUT / "nyc_detected.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["counts"], indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, E, F = fits1
    grid = np.linspace(0, 1.5, 151)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.step(grid * 60, km(T, E, grid), where="post", color="k", lw=1.6, label="observed (Kaplan-Meier)")
    for nm, col, lab in (("exponential", "#d1495b", "exponential"), ("exponential-gamma (Pareto II)", "#1f6feb", "Pareto II")):
        kind, weib = MODELS[nm]
        ax.plot(grid * 60, surv(grid, F[nm].x, kind, weib, 1), color=col, lw=1.6, label=lab)
    ax.set_xlabel("minutes recorded"); ax.set_ylabel("share still waiting for a first detection")
    ax.set_ylim(0, 1); ax.set_xlim(0, 90); ax.grid(alpha=0.3); ax.legend(frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_nyc_detected_wait.png", dpi=200)


if __name__ == "__main__":
    main()
