"""NYC only (one fixed camera): from audible passes to recording time. No audio decoding.
Part 1. Which passes are heard? Logit of a detector hit (pass score above the 95th percentile of all pass scores at
   the 25 clocks in its hour and class, as scripts/verify_symmetric.py) on aircraft class, log slant distance, ground
   speed and height, on the stored NYC pass scores. Models compared by leave-one-stream-out log-likelihood;
   coefficient intervals by bootstrap over the 20 streams.
Part 2. How many usable flybys per window, and how long to record? Every low pass (closest approach within 5 km,
   below 3 km, as the verification) at the camera, from the ADS-B days of the NYC streams. Each pass gets its
   chance of being usable from part 1, so the usable rate in a window is the sum of these chances (a thinned
   Poisson process). Models for usable flybys per 30 min, 07:00-21:00 local time:
     (a) constant-rate Poisson; (b) Poisson with a rate by local hour and weekday/weekend (time-varying);
     (c) (b) times a hidden gamma multiplier shared within a day (negative binomial).
   Recording time: M(d) = expected usable flybys in [s, s + d]; P(>= 1) = 1 - e^-M, P(>= 2) = 1 - e^-M (1 + M) under
   Poisson; under (c), P(0) = (1 + M / r)^-r and P(1) = M (1 + M / r)^(-r - 1).
   Weibull benchmark: wait from a random start in the day to the first pass that is usable (each pass drawn usable
   with its chance), right-censored at 21:00.
   Validation: hold out whole days; for clip lengths 10 / 30 / 60 min starting at random times, compare predicted
   P(0), P(>= 1), P(>= 2) usable flybys with the observed ones (the exact Poisson-binomial over the held-out passes).
Outputs (no coordinates): results/nyc_usable/nyc_usable.json, results/nyc_usable/passes_day.csv,
   report/progress_2a/figures/fig_nyc_hit_logit.png, fig_nyc_rate.png, fig_nyc_duration.png.
Usage: python -I scripts/nyc_usable_flybys.py [--procs 4]
"""
import argparse
import json
import multiprocessing as mp
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit, gammaln

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
OUT = ROOT / "results/nyc_usable"
FIG = ROOT / "report/progress_2a/figures"
TZ = ZoneInfo("America/New_York")
H0, H1 = 7, 21
RNG = np.random.default_rng(0)


# ---------------- part 1: hit logit ----------------
def nyc_passes():
    import progress_figures as PF
    PF.SYMMETRIC = True
    P, _ = PF.load("v2.1")
    P = P[(P.dataset == "nyc") & (P.slant_m > 0)].reset_index(drop=True)
    W = np.stack(P.z_wrong.values).astype(float); W[np.isnan(W)] = -np.inf
    Z = np.c_[P.z.values, W]
    y = np.zeros(len(P))
    for _, i in P.groupby(["unit", "cls"]).groups.items():
        v = Z[i].ravel(); v = v[np.isfinite(v)]
        if len(v):
            y[i] = P.z.values[i] > np.percentile(v, 95)
    P["hit"] = y
    P["stream"] = P.unit.str.rsplit("_h", n=1).str[0]
    return P


def X_of(D, form):
    one = np.ones(len(D))
    cols = [one]
    if form == 5:  # chosen model: log distance + speed, no class
        return np.column_stack([one, np.log(np.clip(D.slant_m.values, 50, None) / 1000.0), D.speed_ms.values / 100.0])
    if form >= 1:
        cols += [(D.cls == "rotor").astype(float).values, (D.cls == "jet").astype(float).values]
    if form >= 2:
        cols.append(np.log(np.clip(D.slant_m.values, 50, None) / 1000.0))
    if form >= 3:
        cols.append(D.speed_ms.values / 100.0)
    if form >= 4:
        cols.append(D.alt_m.values / 1000.0)
    return np.column_stack(cols)


NAMES = ["intercept (propeller, 1 km, speed 0)", "helicopter vs propeller", "jet vs propeller",
         "log distance (per e-fold)", "speed (per 100 m/s)", "height (per km)"]
FORMS = {0: "constant", 1: "+ aircraft class", 2: "+ log distance", 3: "+ speed", 4: "+ height",
         5: "log distance + speed (no class)"}


def logit(X, y, w=None):
    w = np.ones(len(y)) if w is None else w
    f = lambda b: -np.sum(w * (y * (X @ b) - np.logaddexp(0, X @ b)))  # noqa: E731
    g = lambda b: -X.T @ (w * (y - expit(X @ b)))  # noqa: E731
    return optimize.minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS").x


def part1(P):
    cv = {}
    for k, name in FORMS.items():
        X = X_of(P, k); ll = 0.0
        for s in P.stream.unique():
            te = (P.stream == s).values
            b = logit(X[~te], P.hit.values[~te])
            q = np.clip(expit(X[te] @ b), 1e-9, 1 - 1e-9)
            ll += float(np.sum(P.hit.values[te] * np.log(q) + (1 - P.hit.values[te]) * np.log(1 - q)))
        cv[name] = round(ll, 1)
    best = 5  # distance + speed, no class (class adds little once speed is known); used in part 2
    X = X_of(P, best); b = logit(X, P.hit.values)
    names = ["intercept (1 km, speed 0)", "log distance (per e-fold)", "speed (per 100 m/s)"]
    gs = P.stream.unique(); idx = {s: np.where(P.stream == s)[0] for s in gs}
    B = []
    for _ in range(500):
        i = np.concatenate([idx[s] for s in RNG.choice(gs, len(gs))])
        B.append(logit(X[i], P.hit.values[i]))
    B = np.array(B)
    X4 = X_of(P, 4); b4 = logit(X4, P.hit.values)
    coef = [dict(term=names[j], estimate=round(float(b[j]), 3), odds_ratio=round(float(np.exp(b[j])), 3),
                 boot95=[round(float(v), 3) for v in np.percentile(B[:, j], [2.5, 97.5])]) for j in range(len(b))]
    # predicted hit chance: class x distance at the median NYC speed of the class
    grid = {}
    for c in ("prop", "rotor", "jet"):
        v = float(P.speed_ms[P.cls == c].median())
        D = pd.DataFrame(dict(cls=c, slant_m=[500, 1000, 2000, 4000], speed_ms=v, alt_m=0))
        grid[c] = dict(median_speed_ms=round(v, 1), p=[round(float(x), 3) for x in expit(X_of(D, best) @ b)])
    return dict(passes=len(P), hits=int(P.hit.sum()), streams=len(gs), cv_loglik=cv, coef=coef,
                height_coef=round(float(b4[-1]), 3), p_at_km_0p5_1_2_4=grid,
                by_class={c: dict(passes=int((P.cls == c).sum()), hit_rate=round(float(P.hit[P.cls == c].mean()), 3))
                          for c in ("prop", "rotor", "jet")}), b


# ---------------- part 2: passes at the camera over the ADS-B days ----------------
def day_passes(day):
    import warnings
    warnings.simplefilter("ignore")
    from earshot import contrast as CT
    from earshot import datasets as DS
    from earshot.adsb import flights, load_box
    from earshot.terrain import elevation
    cams = json.load(open(DS.NYC / "cams.json")); c, ct = cams[DS.NYC_CAM], cams[DS.NYC_CAM + "_truth"]
    O = np.array([(ct["lon"] - c["lon"]) * 111320.0 * np.cos(np.radians(c["lat"])), (ct["lat"] - c["lat"]) * 111320.0, 1.5])
    d = datetime.strptime(day, "%Y%m%d").replace(tzinfo=TZ)
    lo, hi = d.replace(hour=H0).timestamp(), d.replace(hour=H1).timestamp()
    half = max(1000.0, 1000.0 * c["radius_km"]) / 1000.0 + 9.0
    try:
        ground = float(elevation(c["lat"], c["lon"]))
    except Exception:
        ground = 0.0
    files = sorted({datetime.fromtimestamp(t, timezone.utc).strftime("%Y%m%d") for t in (lo - 3600, hi + 3600)})
    fs = [DS.NYC / "adsb" / f"adsb_{f}_{DS.NYC_CAM}.parquet" for f in files]
    if not all(f.exists() for f in fs):
        return []
    df = pd.concat([load_box(str(f), c["lat"], c["lon"], half, lo - 1800, hi + 1800) for f in fs], ignore_index=True)
    segs = flights(df, c["lat"], c["lon"], half, lo - 1800, hi + 1800, ground_m=ground, keep=DS.KEEP) if len(df) else []
    rows = []
    for seg, sl, th in CT.passes(segs, O, lo, hi - lo, **CT.FAR):
        cls = CT.detector_class(seg.type)
        if cls not in ("prop", "rotor", "jet"):
            continue
        i = int(np.argmin(np.linalg.norm(seg.xyz - O, axis=1)))
        j0, j1 = max(i - 3, 0), min(i + 3, len(seg.t) - 1)
        spd = float(np.linalg.norm(seg.xyz[j1, :2] - seg.xyz[j0, :2]) / max(seg.t[j1] - seg.t[j0], 1e-3))
        rows.append(dict(day=day, t_h=H0 + th / 3600.0, cls=cls, slant_m=round(sl), speed_ms=round(spd, 1),
                         alt_m=round(float(seg.xyz[i, 2] - O[2]))))
    print(day, len(rows), flush=True)
    return rows


def nb_ll(y, mu, r):
    return gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))


def part2(b, procs):
    from earshot import datasets as DS
    days = sorted({f.stem.split("_")[1] for f in (DS.NYC / "adsb").glob(f"adsb_*_{DS.NYC_CAM}.parquet")})
    with mp.get_context("fork").Pool(procs) as pool:
        rows = [r for rr in pool.map(day_passes, days, chunksize=1) for r in rr]
    A = pd.DataFrame(rows)
    A["p"] = expit(X_of(A, 5) @ b)
    days = sorted(A.day.unique())
    # usable flybys per 30-min window: expected count E = sum of p (the thinned process), integer draw for the fits
    nw = 2 * (H1 - H0)
    A["w"] = ((A.t_h - H0) * 2).astype(int).clip(0, nw - 1)
    E = A.groupby(["day", "w"]).p.sum().unstack(fill_value=0.0).reindex(index=days, columns=range(nw), fill_value=0.0)
    N = A.groupby(["day", "w"]).size().unstack(fill_value=0).reindex(index=days, columns=range(nw), fill_value=0)
    A["use"] = RNG.random(len(A)) < A.p.values  # one usable / not-usable draw per pass (thinning), for the count fits
    Y = A[A.use].groupby(["day", "w"]).size().unstack(fill_value=0).reindex(index=days, columns=range(nw), fill_value=0).values
    A.to_csv(OUT / "passes_day.csv", index=False)
    wkend = np.array([datetime.strptime(d, "%Y%m%d").weekday() >= 5 for d in days])
    hour = np.tile(np.arange(nw) // 2, (len(days), 1)); we = np.repeat(wkend[:, None], nw, 1)

    def design(form):
        cols = [np.ones(Y.size)]
        if form >= 1:
            cols += [(hour.ravel() == h).astype(float) for h in range(1, H1 - H0)] + [we.ravel().astype(float)]
        return np.column_stack(cols)

    def fit(form, nb, tr, Y=None):
        Y = Ycur[0] if Y is None else Y
        X = design(form); y = Y.ravel(); m = np.repeat(tr, nw)
        k = X.shape[1]

        def nll(th):
            mu = np.exp(X @ th[:k])
            if not nb:
                return -np.sum((y * np.log(mu) - mu - gammaln(y + 1))[m])
            r = np.exp(th[k]); ll = 0.0  # gamma multiplier shared within a day
            mud = (mu.reshape(-1, nw)); yd = y.reshape(-1, nw)
            for i in np.where(tr)[0]:
                M, S = mud[i].sum(), yd[i].sum()
                ll += gammaln(S + r) - gammaln(r) + r * np.log(r / (r + M)) - S * np.log(r + M) + np.sum(yd[i] * np.log(mud[i]) - gammaln(yd[i] + 1))
            return -ll
        x0 = np.r_[np.log(max(y.mean(), 1e-3)), np.zeros(k - 1)] if True else None
        x0 = np.r_[x0, 1.0] if nb else x0
        r = optimize.minimize(nll, x0, method="L-BFGS-B")
        return r.x, -r.fun, len(r.x)

    models = {"constant Poisson": (0, False), "time-varying Poisson (hour, weekend)": (1, False),
              "time-varying Poisson x gamma day multiplier (NB)": (1, True)}
    allm = np.ones(len(days), bool)
    # average over 20 usable / not-usable draws (one draw alone makes the fits noisy); draw 0 also feeds the
    # Weibull benchmark and the leave-one-day-out check
    Ycur = [Y]
    draws = [Y] + [A.assign(u=RNG.random(len(A)) < A.p.values)[lambda x: x.u].groupby(["day", "w"]).size().unstack(fill_value=0)
                   .reindex(index=days, columns=range(nw), fill_value=0).values for _ in range(19)]
    per = {n: [fit(f, nb, allm, Yd) for Yd in draws] for n, (f, nb) in models.items()}
    fits = {n: (np.mean([x[0] for x in v], 0), float(np.mean([x[1] for x in v])), v[0][2]) for n, v in per.items()}
    aic = {n: dict(loglik=round(ll, 1), params=k, aic=round(2 * k - 2 * ll, 1),
                   aic_sd_over_draws=round(float(np.std([2 * k - 2 * x[1] for x in per[n]])), 1)) for n, (_, ll, k) in fits.items()}
    r_draws = [float(np.exp(x[0][-1])) for x in per["time-varying Poisson x gamma day multiplier (NB)"]]
    th_nb = fits["time-varying Poisson x gamma day multiplier (NB)"][0]
    r_day = float(np.exp(th_nb[-1]))
    th_tv = fits["time-varying Poisson (hour, weekend)"][0]
    Xwd = np.column_stack([np.ones(nw)] + [(np.arange(nw) // 2 == h).astype(float) for h in range(1, H1 - H0)] + [np.zeros(nw)])
    lam = np.exp(Xwd @ th_tv)  # weekday rate per 30-min window
    lam_we = np.exp(Xwd @ th_tv + th_tv[-1])

    # recording time from a start time: P(>= 1), P(>= 2) usable flybys, Poisson and NB (weekday)
    def M_of(start_h, d_min, lamw):
        t = np.arange(start_h, start_h + d_min / 60.0, 1 / 60.0)
        w = ((t - H0) * 2).astype(int).clip(0, nw - 1)
        return float(np.sum(lamw[w]) / 30.0)  # per-minute rate = window rate / 30

    def probs(M, nb):
        if not nb:
            p0, p1 = np.exp(-M), M * np.exp(-M)
        else:
            p0 = (1 + M / r_day) ** -r_day; p1 = M * (1 + M / r_day) ** (-r_day - 1)
        return p0, 1 - p0, 1 - p0 - p1

    durs = np.arange(1, 241)
    curves = {}
    for st in (8, 12, 17):
        for nb in (False, True):
            P = np.array([probs(M_of(st, d, lam), nb) for d in durs])
            curves[f"{st}:00 {'NB' if nb else 'Poisson'}"] = dict(p1=P[:, 1].round(4).tolist(), p2=P[:, 2].round(4).tolist())
    need = {k: {f"P(>=1) 80%": int(durs[np.argmax(np.array(v["p1"]) >= 0.8)]) if max(v["p1"]) >= 0.8 else None,
                f"P(>=2) 80%": int(durs[np.argmax(np.array(v["p2"]) >= 0.8)]) if max(v["p2"]) >= 0.8 else None}
            for k, v in curves.items()}

    # Weibull benchmark vs exponential on waits from random starts (one usable draw per pass)
    waits_lo, waits_hi = [], []
    for d in days:
        a = A[A.day == d]
        use = a.t_h.values[a.use.values]
        for s in RNG.uniform(H0, H1 - 1, 10):
            nxt = use[use >= s]
            if len(nxt):
                waits_hi.append((nxt.min() - s) * 60); waits_lo.append(np.nan)
            else:
                waits_hi.append(np.nan); waits_lo.append((H1 - s) * 60)
    wt = np.array(waits_hi); cen = np.array(waits_lo)
    ev = np.isfinite(wt)

    def wll(th, weib):
        lam_, k = np.exp(th[0]), (np.exp(th[1]) if weib else 1.0)
        ll_ev = np.log(k * lam_) + (k - 1) * np.log(lam_ * np.maximum(wt[ev], 1e-3)) - (lam_ * wt[ev]) ** k
        ll_c = -(lam_ * cen[~ev]) ** k
        return -(ll_ev.sum() + ll_c.sum())
    e = optimize.minimize(wll, [np.log(1 / 30.0)], args=(False,))
    wb = optimize.minimize(wll, [np.log(1 / 30.0), 0.0], args=(True,))
    weib = dict(waits=int(len(wt)), censored=int((~ev).sum()), exp_rate_per_min=round(float(np.exp(e.x[0])), 4),
                weibull_shape=round(float(np.exp(wb.x[1])), 3), lr=round(float(2 * (e.fun - wb.fun)), 2),
                p=float(stats.chi2.sf(2 * (e.fun - wb.fun), 1)), median_wait_min=round(float(np.nanmedian(wt)), 1))

    # validation: leave one day out, clips of 10/30/60 min from random starts
    val = {L: {"pred_poisson": np.zeros(3), "pred_nb": np.zeros(3), "obs": np.zeros(3), "n": 0} for L in (10, 30, 60)}
    for i, d in enumerate(days):
        tr = allm.copy(); tr[i] = False
        thp = fit(1, False, tr)[0]; thn = fit(1, True, tr)[0]
        Xd = design(1).reshape(len(days), nw, -1)[i]
        lp = np.exp(Xd @ thp[:Xd.shape[1]]); ln = np.exp(Xd @ thn[:Xd.shape[1]]); rr = float(np.exp(thn[-1]))
        a = A[A.day == d]
        for L in (10, 30, 60):
            for s in RNG.uniform(H0, H1 - L / 60.0, 30):
                q = a.p.values[(a.t_h >= s) & (a.t_h < s + L / 60.0)]
                pb = np.zeros(len(q) + 1); pb[0] = 1.0  # exact Poisson-binomial
                for x in q:
                    pb[1:] = pb[1:] * (1 - x) + pb[:-1] * x; pb[0] *= 1 - x
                obs = np.r_[pb[0], 1 - pb[0], 1 - pb[0] - (pb[1] if len(pb) > 1 else 0)]
                Mp, Mn = M_of(s, L, lp), M_of(s, L, ln)
                p0n = (1 + Mn / rr) ** -rr; p1n = Mn * (1 + Mn / rr) ** (-rr - 1)
                val[L]["pred_poisson"] += np.r_[np.exp(-Mp), 1 - np.exp(-Mp), 1 - np.exp(-Mp) * (1 + Mp)]
                val[L]["pred_nb"] += np.r_[p0n, 1 - p0n, 1 - p0n - p1n]
                val[L]["obs"] += obs; val[L]["n"] += 1
    validation = {f"{L} min": {k: [round(float(x / v["n"]), 3) for x in v[k]] for k in ("obs", "pred_poisson", "pred_nb")}
                  for L, v in val.items()}
    res = dict(days=len(days), weekend_days=int(wkend.sum()), hours_per_day=H1 - H0, passes=int(len(A)),
               passes_by_class=A.cls.value_counts().to_dict(), expected_usable=round(float(A.p.sum()), 1),
               usable_per_hour=round(float(A.p.sum() / (len(days) * (H1 - H0))), 2),
               passes_per_hour=round(float(len(A) / (len(days) * (H1 - H0))), 2),
               usable_share_by_class={c: round(float(A.p[A.cls == c].mean()), 3) for c in ("prop", "rotor", "jet")},
               window_mean=round(float(Y.mean()), 3), window_var=round(float(Y.var()), 3),
               day_totals_cv=round(float(E.values.sum(1).std() / E.values.sum(1).mean()), 3),
               count_models=aic, gamma_day_shape_r=round(r_day, 2),
               gamma_day_shape_r_draws_2p5_97p5=[round(float(v), 1) for v in np.percentile(r_draws, [2.5, 97.5])],
               weekday_rate_per_hour=[round(float(2 * v), 2) for v in lam[::2]],
               weekend_multiplier=round(float(np.exp(th_tv[-1])), 3),
               minutes_needed=need, weibull_benchmark=weib, validation_P0_Pge1_Pge2=validation)
    return res, curves, lam, A, durs


def figures(P, b, res2, curves, lam, durs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"prop": "#1f6feb", "rotor": "#d1495b", "jet": "#6b7280"}
    lab = {"prop": "propeller", "rotor": "helicopter", "jet": "jet"}
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    d = np.linspace(0.5, 5, 100)
    for c in ("prop", "rotor", "jet"):
        k = P.cls == c
        v = float(P.speed_ms[k].median())
        D = pd.DataFrame(dict(cls=c, slant_m=d * 1000, speed_ms=v, alt_m=0))
        ax.plot(d, expit(X_of(D, 5) @ b), color=col[c], lw=2, label=f"{lab[c]} (median speed {v:.0f} m/s)")
        q = pd.qcut(P.slant_m[k], 6, duplicates="drop")
        g = P[k].groupby(q, observed=True).agg(x=("slant_m", "median"), y=("hit", "mean"))
        ax.plot(g.x / 1000, g.y, "o", color=col[c], ms=4)
    ax.set_xlabel("slant distance at closest approach (km)"); ax.set_ylabel("chance of a detector hit")
    ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=7, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_nyc_hit_logit.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    A = pd.read_csv(OUT / "passes_day.csv")
    A["we"] = [datetime.strptime(str(d), "%Y%m%d").weekday() >= 5 for d in A.day]
    mult = res2["weekend_multiplier"]
    for we, c, off, nm in ((False, "#1f6feb", -0.2, "weekdays"), (True, "#d1495b", 0.2, "weekends")):
        a_ = A[A.we == we]; nd = a_.day.nunique()
        obs = a_.assign(h=a_.t_h.astype(int)).groupby("h").p.sum() / nd
        ax.bar(obs.index + 0.5 + off, obs.values, width=0.4, color=c, alpha=0.3, label=f"observed, {nm} ({nd} days)")
        l_ = 2 * lam * (mult if we else 1.0)
        ax.step(np.r_[np.arange(H0, H1, 0.5), H1], np.r_[l_, l_[-1]], where="post", color=c, lw=2,
                label=f"time-varying Poisson, {nm}")
    ax.set_xlabel("local hour"); ax.set_ylabel("usable flybys per hour"); ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_nyc_rate.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for st, c in ((8, "#1f6feb"), (17, "#d1495b")):
        for nb, ls in ((False, "-"), (True, "--")):
            v = curves[f"{st}:00 {'NB' if nb else 'Poisson'}"]
            ax.plot(durs, v["p2"], ls, color=c, lw=1.8, label=f"start {st}:00, {'NB (hidden day rate)' if nb else 'Poisson'}")
    ax.axhline(0.8, color="0.5", lw=0.8)
    ax.set_xlabel("recording length (min)"); ax.set_ylabel("P(at least 2 usable flybys)")
    ax.set_xlim(0, 120); ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=7, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_nyc_duration.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=4); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    P = nyc_passes()
    r1, b = part1(P)
    print(json.dumps(r1, indent=1), flush=True)
    r2, curves, lam, A, durs = part2(b, a.procs)
    json.dump(dict(part1=r1, part2=r2), open(OUT / "nyc_usable.json", "w"), indent=1)
    print(json.dumps(r2, indent=1))
    figures(P, b, r2, curves, lam, durs)


if __name__ == "__main__":
    main()
