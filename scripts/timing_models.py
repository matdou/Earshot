"""Timing models (ORCS E4200 topic 3): how long must one record before the first (and the third) close propeller
aircraft passes? Waiting times come from the consecutive 30-min windows of results/exposure/dispersion_counts.csv:
in each cell and day (20 windows, 08:00-18:00 local) a start window
is drawn at random; the time to the k-th aircraft is known to 30 min (interval censored), and right-censored at
18:00 if fewer than k pass. Fitted by maximum likelihood with that censoring, S_k(t) = P(N(t) <= k - 1) with
  exponential:          N(t) ~ Poisson(lambda t)              (S_1 = exp(-lambda t))
  Weibull:              N(t) ~ Poisson(lambda t^c)            (S_1 = exp(-lambda t^c); a Poisson process in t^c)
  exponential-gamma:    lambda ~ gamma(r, alpha) over places  (S_1 = (alpha / (alpha + t))^r, Pareto II)
  Weibull-gamma:        the same with t^c                     (S_1 = (alpha / (alpha + t^c))^r)
(t in hours), compared by log-likelihood, AIC, BIC and likelihood-ratio tests, against a Kaplan-Meier estimate at
the window ends; decision output: recording length for P(k-th pass seen) = 50, 80, 95 % at a random place and at a
good place (the cells in the top quartile of the 60-window mean, each model refitted on them; for the gamma models
also the top quartile of the fitted mixing distribution, which mixes places, days and bursts and so is optimistic).
Usage: python scripts/timing_models.py [--counts results/exposure/dispersion_counts.csv] [--out results/timing_models]"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize, brentq
from scipy.special import gammaincc
from scipy.stats import chi2, gamma as gamma_d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from count_models import load_counts, nbd_lp  # noqa: E402

W, NW, SEED, PS = 0.5, 20, 2026, (0.5, 0.8, 0.95)  # window length (h), windows per day, seed, target probabilities
MODELS = {"exponential": ("pois", False), "Weibull": ("pois", True), "exponential-gamma (Pareto II)": ("gam", False), "Weibull-gamma": ("gam", True)}


def surv(t, th, kind, weib, k, q=None):
    """S_k(t) = P(N(t) <= k - 1); with q, the same over places whose rate is above the gamma quantile q (top 25 %)."""
    t = np.asarray(t, float); fin = np.isfinite(t); L = np.clip(np.where(fin, t, 1.0), 1e-12, 1e9) ** (np.exp(th[-1]) if weib else 1.0)
    if kind == "pois":
        s = gammaincc(k, np.exp(th[0]) * L)
    else:
        r, a = np.exp(th[0]), np.exp(th[1])
        s = sum(np.exp(nbd_lp(x, r, a, L)) * (1.0 if q is None else gamma_d.sf(q, r + x, scale=1 / (a + L)) / 0.25) for x in range(k))
    return np.where(fin, np.where(t > 0, s, 1.0), 0.0)


def waits(C, j, k):
    """Interval (lo, hi] in hours of the k-th pass after start window j; hi = inf when censored at the day's end."""
    after = np.where(np.arange(NW)[None, :] >= j[:, None], C, 0).cumsum(1) >= k
    hit = after.any(1); m = np.argmax(after, 1) - j
    return np.where(hit, m * W, (NW - j) * W), np.where(hit, (m + 1) * W, np.inf)


def km(lo, hi, grid):
    """Kaplan-Meier at the window ends: events at hi, censoring at lo (still at risk at lo)."""
    ev, tt = np.isfinite(hi), np.where(np.isfinite(hi), hi, lo); s, out = 1.0, []
    for g in grid:
        n, dd = np.sum(tt >= g - 1e-9), np.sum(ev & (np.abs(tt - g) < 1e-9))
        s *= 1 - dd / n if n else 1.0; out.append(s)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--counts", default="results/exposure/dispersion_counts.csv")
    ap.add_argument("--out", default="results/timing_models"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = load_counts(a.counts)
    C = d["count"].values.reshape(-1, NW); cells = d.cell.values[::NW]; n = len(C)
    cm = d.groupby("cell")["count"].mean(); good_cells = cm.index[cm >= cm.quantile(0.75)]; good = np.isin(cells, good_cells)
    j = np.random.default_rng(SEED).integers(0, NW, n); grid = np.arange(1, NW + 1) * W; tt = np.linspace(0, 10, 601)
    out = dict(n_cell_days=n, n_cells=len(cm), good_place_cells=int(len(good_cells)),
               good_place_threshold_per_30min=round(float(cm.quantile(0.75)), 3), units="t in hours; lengths in minutes", by_k={})
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    first = {}  # k = 1 fits, for the single-panel report figure
    for k, ax in zip((1, 3), axs):
        lo, hi = waits(C, j, k)
        res, rows = {}, []
        for name, (kind, weib) in MODELS.items():
            nll = lambda th, lo_=lo, hi_=hi: -np.sum(np.log(np.maximum(surv(lo_, th, kind, weib, k) - surv(hi_, th, kind, weib, k), 1e-300)))
            st = [[np.log(2.0)], [0.0]] if kind == "pois" else [[0.0, np.log(0.5)], [1.0, 0.0], [2.0, 1.0]]
            fits = [minimize(nll, np.r_[s, 0.0] if weib else np.asarray(s, float), method="L-BFGS-B") for s in st]
            r = min(fits, key=lambda f: f.fun); res[name] = r.x; npar = len(r.x); L = -r.fun
            par = dict(lam=np.exp(r.x[0])) if kind == "pois" else dict(r=np.exp(r.x[0]), alpha=np.exp(r.x[1]))
            if weib: par["c"] = np.exp(r.x[-1])
            q = gamma_d.ppf(0.75, np.exp(r.x[0]), scale=np.exp(-r.x[1])) if kind == "gam" else None
            def length(p, qq=None):
                f = lambda t: 1 - surv(t, r.x, kind, weib, k, qq) - p
                return round(60 * brentq(f, 1e-6, 1e5), 1) if f(1e5) > 0 else None
            row = dict(model=name, k=npar, loglik=round(L, 3), aic=round(2 * npar - 2 * L, 2), bic=round(npar * np.log(n) - 2 * L, 2),
                       converged=bool(r.success), loglik_by_start=[round(-f.fun, 3) for f in fits],
                       params={p_: round(float(v), 5) for p_, v in par.items()},
                       minutes_random_place={f"{int(100 * p)}%": length(p) for p in PS},
                       p_seen_in_30min=round(float(1 - surv(0.5, r.x, kind, weib, k)), 4))
            if kind == "gam":
                row["top_quartile_of_mixing_rate"] = round(float(q), 4)
                row["minutes_top_quartile_of_mixing"] = {f"{int(100 * p)}%": length(p, q) for p in PS}
            lo_g, hi_g = lo[good], hi[good]  # the same model fitted on the top-quartile cells only
            rg = minimize(lambda th: -np.sum(np.log(np.maximum(surv(lo_g, th, kind, weib, k) - surv(hi_g, th, kind, weib, k), 1e-300))), r.x, method="L-BFGS-B")
            gp = dict(lam=np.exp(rg.x[0])) if kind == "pois" else dict(r=np.exp(rg.x[0]), alpha=np.exp(rg.x[1]))
            if weib: gp["c"] = np.exp(rg.x[-1])
            row["good_place_fit_params"] = {p_: round(float(v), 5) for p_, v in gp.items()}
            row["minutes_good_place"] = {f"{int(100 * p)}%": round(60 * brentq(lambda t: 1 - surv(t, rg.x, kind, weib, k) - p, 1e-6, 1e5), 1) for p in PS}
            if k == 1:
                first[name] = (r.x, rg.x, kind, weib)
            rows.append(row); ax.plot(60 * tt, surv(tt, r.x, kind, weib, k), label=name)
            if name == "Weibull-gamma":
                ax.plot(60 * tt, surv(tt, rg.x, kind, weib, k), "--", color=ax.lines[-1].get_color(), label="Weibull-gamma fitted on top-quartile places")
        by = {m["model"]: m for m in rows}
        lrt = []
        for m0, m1, kind_ in [("exponential", "Weibull", "regular"), ("exponential", "exponential-gamma (Pareto II)", "boundary"),
                              ("Weibull", "Weibull-gamma", "boundary"), ("exponential-gamma (Pareto II)", "Weibull-gamma", "regular")]:
            lr = 2 * (by[m1]["loglik"] - by[m0]["loglik"])
            lrt.append(dict(restricted=m0, general=m1, lr=round(lr, 2), df=1, p=float(chi2.sf(lr, 1) * (0.5 if kind_ == "boundary" else 1)), kind=kind_))
        S_all, S_good = km(lo, hi, grid), km(lo[good], hi[good], grid)
        emp = lambda S: {f"{int(100 * p)}%": (round(60 * float(grid[np.argmax(S <= 1 - p)]), 0) if (S <= 1 - p).any() else None) for p in PS}
        fit_at = {m: surv(grid, res[m], *MODELS[m], k).round(4).tolist() for m in MODELS}
        out["by_k"][f"k={k}"] = dict(censored=int(np.sum(~np.isfinite(hi))), models=rows, lrt=lrt, best_aic=min(rows, key=lambda m: m["aic"])["model"],
                                     best_bic=min(rows, key=lambda m: m["bic"])["model"], km_minutes=(60 * grid).tolist(), km_all=S_all.round(4).tolist(),
                                     km_good_places=S_good.round(4).tolist(), fitted_survival_at_km_times=fit_at,
                                     km_minutes_to_reach={"random place": emp(S_all), "good place": emp(S_good)},
                                     nesting_ok=all(l["lr"] >= -1e-3 for l in lrt))
        if k == 1:
            KM1 = (S_all, S_good)
        ax.step(np.r_[0, 60 * grid], np.r_[1, S_all], where="post", color="k", label="Kaplan-Meier, all places")
        ax.step(np.r_[0, 60 * grid], np.r_[1, S_good], where="post", color="0.55", label="Kaplan-Meier, top-quartile places")
        ax.set_xlabel(f"recording length (min) before aircraft no. {k}" if k > 1 else "recording length (min) before the first aircraft")
        ax.set_ylabel(f"P(fewer than {k} close aircraft)" if k > 1 else "P(no close aircraft yet)"); ax.set_ylim(0, 1); ax.set_xlim(0, 600)
        ax.legend(fontsize=7)
        print(f"k = {k}: {n} cell-days, {out['by_k'][f'k={k}']['censored']} censored at 18:00")
        print(f"  {'model':31s} {'k':>2s} {'loglik':>9s} {'AIC':>8s} {'BIC':>8s}  params; minutes to 50/80/95 % random | good place")
        for m in rows:
            print(f"  {m['model']:31s} {m['k']:2d} {m['loglik']:9.2f} {m['aic']:8.2f} {m['bic']:8.2f}  {m['params']}; "
                  f"{list(m['minutes_random_place'].values())} | {list(m['minutes_good_place'].values())}")
        for l in lrt:
            print(f"  LRT {l['restricted']} < {l['general']}: LR {l['lr']:.2f} p {l['p']:.2g} ({l['kind']})")
        print("  Kaplan-Meier minutes to 50/80/95 %:", out["by_k"][f"k={k}"]["km_minutes_to_reach"])
    fig.tight_layout(); fig.savefig(f"{a.out}/timing_models.png", dpi=120)
    # report figure: first close flyby only; Kaplan-Meier, exponential and Pareto II, all places and busiest quarter
    f1, ax = plt.subplots(figsize=(6.4, 3.8))
    for S, col, lab in ((KM1[0], "k", "all places"), (KM1[1], "0.55", "busiest quarter")):
        ax.step(np.r_[0, 60 * grid], np.r_[1, S], where="post", color=col, lw=1.6, label=f"Kaplan-Meier, {lab}")
    for name, col in (("exponential", "#d1495b"), ("exponential-gamma (Pareto II)", "#1f6feb")):
        th, thg, kind, weib = first[name]
        short = "Pareto II" if "Pareto" in name else "exponential"
        ax.plot(60 * tt, surv(tt, th, kind, weib, 1), color=col, lw=1.6, label=f"{short}, all places")
        ax.plot(60 * tt, surv(tt, thg, kind, weib, 1), "--", color=col, lw=1.6, label=f"{short}, busiest quarter")
    ax.set_xlabel("recording length (min) before the first close flyby"); ax.set_ylabel("P(no close flyby yet)")
    ax.set_ylim(0, 1); ax.set_xlim(0, 600); ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.3)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    f1.tight_layout(); f1.savefig(f"{a.out}/timing_first.png", dpi=150)
    json.dump(out, open(f"{a.out}/timing_models.json", "w"), indent=1)


if __name__ == "__main__":
    main()
