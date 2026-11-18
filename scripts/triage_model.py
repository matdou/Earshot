"""Triage: given a place and an hour, how likely is it that Earshot confirms it, before running the costly search?
And why do hours fail: too little aircraft traffic, or aircraft passed but were not found?

Unit: one site-hour of the 34 public sites (Eclipse Soundscapes, 4 hours each, 136 hours). Outcome: the hour is
confirmed when the place chosen without it ranks in the best 5 % of its map (`ab_detection_law.py`'s rule, p <= 0.05),
arm A of `results/ab_law_alt292/summary.json` (the rendered law, the one the score uses).
Covariates from ADS-B only (and the audio's background level), at the reported coordinates, per hour:
  n1/n2/n3     propeller aircraft and helicopters (every non-jet) whose closest slant approach in the hour is within
               1/2/3 km; jets2 the same for jets within 2 km;
  r_min_km     closest approach of any non-jet (capped at 10 km), alt_min_m its height above ground then;
  exp_found    expected finds under the real-flyby altitude law (`results/ab_law_alt292/law_all.json`), summed over
               non-jets within its range: what physics says should be heard;
  bg           background level of the hour (`real_flybys.background`: median log power, 50-600 Hz).
Where `results/real_flybys/flybys.csv` covers the site (13 placed sites): aircraft tested, found, and expected
found under the same law (from the place chosen without the hour).

Models: logit of confirmed on the covariates, fitted by ML; SEs clustered by site (sandwich, G/(G-1)); leave-one-site-
out log-loss and AUC against a constant. Chosen: the fewest parameters whose CV log-loss is within one SE of the best
(SE over sites of the paired per-site difference). Since the hour is judged from the place its 3 other hours choose,
their traffic (`others`) is a covariate too. Failure decomposition and decision curve use the held-out predictions
of the best traffic model (the chosen one may be the constant), and a physical split: exp_found < 1.

Covariates per site are cached in data/triage/ (resumable; one line printed per site). Coordinates never leave it.
Writes results/triage/{site_hours.csv, summary.json, fig_calibration.png, fig_decision.png}.
Usage: python scripts/triage_model.py [--procs 4]
"""
import argparse, json, multiprocessing as mp, os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
AB = ROOT / "results/ab_law_alt292"
CACHE = ROOT / "data/triage"
OUT = ROOT / "results/triage"
LAW = json.load(open(AB / "law_all.json"))
CONFIRM_P = 0.05  # scripts/ab_detection_law.py: sum(p <= 0.05 for p in ranks)


def p_law(r_m, alt_m):
    """The altitude law fitted on the 292 real flybys (as earshot.evidence.p_prop with key c)."""
    x = LAW["a"] + LAW["b"] * np.log(np.maximum(r_m, 50.0) / 1000.0) + LAW["c"] * np.log(np.maximum(alt_m, 50.0) / 1000.0)
    return np.minimum(expit(x), LAW["p_max"]) * (np.asarray(r_m) <= LAW["r_max"])


# ---------------------------------------------------------------- covariates (ADS-B + background)
def site_covariates(site):
    f = CACHE / f"{site}.json"
    if f.exists():
        return json.load(open(f))
    import eclipse_joint as J
    import real_flybys as RF
    from earshot.adsb import engine_class
    clock = json.load(open(ROOT / f"results/eclipse_joint/ESID_{site:04d}.json"))["clock_s"]
    J.P.clear()
    J.load_pieces(site)
    O = np.array([0.0, 0.0, 1.5])
    rows = []
    for k in sorted(J.P):
        p = J.P[k]
        t0 = p["t0"] + clock
        t1 = t0 + float(p["sp"].t[-1])
        best = {}
        for kind, segs in (("prop", p["props"]), ("jet", p["jets"])):
            for s in segs:
                r = np.linalg.norm(s.xyz - O, axis=1)
                inw = (s.t >= t0) & (s.t <= t1)
                if not inw.any():
                    continue
                i = int(np.flatnonzero(inw)[np.argmin(r[inw])])
                key = (kind, s.hex)
                if key not in best or r[i] < best[key][0]:
                    best[key] = (float(r[i]), float(s.xyz[i, 2]))
        pr = np.array([v for (kd, _), v in best.items() if kd == "prop"]).reshape(-1, 2)
        jr = np.array([v[0] for (kd, _), v in best.items() if kd == "jet"])
        j = int(np.argmin(pr[:, 0])) if len(pr) else -1
        rows.append(dict(site=site, hour="ABCD"[k], n1=int((pr[:, 0] <= 1000).sum()), n2=int((pr[:, 0] <= 2000).sum()),
                         n3=int((pr[:, 0] <= 3000).sum()), jets2=int((jr <= 2000).sum()),
                         r_min_km=round(min(10.0, pr[j, 0] / 1000) if j >= 0 else 10.0, 3),
                         alt_min_m=round(pr[j, 1]) if j >= 0 else np.nan,
                         exp_found=round(float(p_law(pr[:, 0], pr[:, 1]).sum()) if len(pr) else 0.0, 3),
                         bg=RF.background(k)))
    CACHE.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(f, "w"))
    return rows


def one(site):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):  # load_pieces prints per piece; keep one line per site
        rows = site_covariates(site)
    return site, rows


# ---------------------------------------------------------------- logit
def logit_fit(X, y, iters=50):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ b)
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def clustered_se(X, y, b, g):
    p = expit(X @ b)
    Hi = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    S = np.zeros_like(Hi)
    G = np.unique(g)
    for c in G:
        s = X[g == c].T @ (y[g == c] - p[g == c])
        S += np.outer(s, s)
    V = Hi @ S @ Hi * len(G) / (len(G) - 1)
    return np.sqrt(np.diag(V)), np.sqrt(np.diag(Hi))


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


MODELS = {  # name: covariate columns (after transformation below); constant always included
    "constant": [],
    "log1p n1": ["l_n1"],
    "log1p n2": ["l_n2"],
    "log1p n3": ["l_n3"],
    "log r_min": ["l_rmin"],
    "log1p n2 + log r_min": ["l_n2", "l_rmin"],
    "log1p n2 + bg": ["l_n2", "bg"],
    "log1p n2 + log r_min + bg": ["l_n2", "l_rmin", "bg"],
    "log1p n2 + log1p jets2": ["l_n2", "l_jets2"],
    "log1p exp_found": ["l_exp"],
    "log1p exp_found + bg": ["l_exp", "bg"],
    "log1p others n2": ["o_n2"],
    "log1p others exp_found": ["o_exp"],
    "log1p n2 + log1p others n2": ["l_n2", "o_n2"],
    "log1p exp_found + log1p others exp_found": ["l_exp", "o_exp"],
    "log1p exp + others exp + jets": ["l_exp", "o_exp", "l_jets2", "o_jets2"],
}


def design(d, cols):
    return np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=4); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summ = json.load(open(AB / "summary.json"))
    y_of = {(s["site"], "ABCD"[k]): int(p <= CONFIRM_P) for s in summ["sites"] for k, p in enumerate(s["ranks_a"])}
    rank_of = {(s["site"], "ABCD"[k]): p for s in summ["sites"] for k, p in enumerate(s["ranks_a"])}
    sites = [s["site"] for s in summ["sites"]]
    rows = []
    with mp.get_context("fork").Pool(min(a.procs, 4)) as pool:
        for site, r in pool.imap_unordered(one, sites):
            rows += r
            print(f"{site}: " + "  ".join(f"{q['hour']} n2={q['n2']} rmin={q['r_min_km']:.1f} km exp={q['exp_found']:.1f} "
                                          f"{'Y' if y_of[(site, q['hour'])] else 'n'}" for q in r) + f"   [{len(rows) // 4} of {len(sites)}]", flush=True)
    d = pd.DataFrame(rows).sort_values(["site", "hour"]).reset_index(drop=True)
    d["confirmed"] = [y_of[(s, h)] for s, h in zip(d.site, d.hour)]
    d["rank"] = [round(rank_of[(s, h)], 4) for s, h in zip(d.site, d.hour)]
    # real flybys, where the site was placed (13 sites): tested from the place chosen without the hour
    fb = pd.read_csv(ROOT / "results/real_flybys/flybys.csv")
    fb["p_law"] = p_law(fb.range_m.values, fb.alt_m.values)
    g = fb.groupby(["site", "hour"]).agg(fb_tested=("found", "size"), fb_found=("found", "sum"), fb_expected=("p_law", "sum")).reset_index()
    d = d.merge(g, on=["site", "hour"], how="left")
    covered = d.site.isin(fb.site.unique())
    for c in ("fb_tested", "fb_found"):
        d.loc[covered, c] = d.loc[covered, c].fillna(0)
    d.loc[covered, "fb_expected"] = d.loc[covered, "fb_expected"].fillna(0.0)
    d["fb_expected"] = d.fb_expected.round(3)
    for c in ("n1", "n2", "n3", "jets2"):
        d[f"l_{c}"] = np.log1p(d[c])
    d["l_rmin"] = np.log(np.maximum(d.r_min_km, 0.05))
    d["l_exp"] = np.log1p(d.exp_found)
    # the hour is judged from the place the other 3 hours choose: their traffic matters too
    for c, o in (("n2", "o_n2"), ("exp_found", "o_exp"), ("jets2", "o_jets2")):
        d[o] = np.log1p(d.groupby("site")[c].transform("sum") - d[c])
    y, grp = d.confirmed.values.astype(float), d.site.values

    # ---- fits and leave-one-site-out CV
    res, cvp = {}, {}
    for name, cols in MODELS.items():
        X = design(d, cols)
        b = logit_fit(X, y)
        se_cl, se_ml = clustered_se(X, y, b, grp)
        pr = np.zeros(len(d))
        for s in np.unique(grp):
            m = grp == s
            pr[m] = expit(X[m] @ logit_fit(X[~m], y[~m]))
        cvp[name] = pr
        ll = logloss(y, pr)
        res[name] = dict(k=X.shape[1], coef=dict(zip(["const"] + cols, b.round(3).tolist())),
                         se_clustered=dict(zip(["const"] + cols, se_cl.round(3).tolist())),
                         se_ml=dict(zip(["const"] + cols, se_ml.round(3).tolist())),
                         loglik=round(float(-logloss(y, expit(X @ b)).sum()), 2),
                         cv_logloss=round(float(ll.mean()), 4), cv_auc=round(auc(y, pr), 3), in_auc=round(auc(y, X @ b), 3),
                         cv_brier=round(float(((pr - y) ** 2).mean()), 4))
    best = min(res, key=lambda n: res[n]["cv_logloss"])
    per_site = lambda n: pd.Series(logloss(y, cvp[n])).groupby(grp).sum()
    for n in res:
        diff = per_site(n) - per_site(best)
        res[n]["cv_diff_vs_best"] = round(float(diff.sum() / len(d)), 4)
        res[n]["cv_diff_se"] = round(float(diff.std(ddof=1) * np.sqrt(len(diff)) / len(d)), 4)
    ok = [n for n in res if res[n]["cv_diff_vs_best"] <= res[n]["cv_diff_se"]]
    chosen = min(ok, key=lambda n: (res[n]["k"], res[n]["cv_logloss"]))
    print(f"\n{'model':28s} k  CV logloss  diff (se)       AUC   coefficients (clustered se)")
    for n, r in sorted(res.items(), key=lambda kv: kv[1]["cv_logloss"]):
        cs = ", ".join(f"{c} {v:+.2f} ({r['se_clustered'][c]:.2f})" for c, v in r["coef"].items())
        print(f"{n:28s} {r['k']}  {r['cv_logloss']:.4f}   {r['cv_diff_vs_best']:+.4f} ({r['cv_diff_se']:.4f})  {r['cv_auc']:.3f}  {cs}"
              + ("   <- chosen" if n == chosen else ""))
    d["p_cv"] = cvp[chosen].round(4)
    X = design(d, MODELS[chosen]); d["p_fit"] = expit(X @ logit_fit(X, y)).round(4)

    # ---- failure decomposition (held-out predictions of the chosen model)
    LOW = 0.2
    traffic = best if best != "constant" else min((n for n in res if n != "constant"), key=lambda n: res[n]["cv_logloss"])
    d["p_cv_traffic"] = cvp[traffic].round(4)
    fail = d[d.confirmed == 0]
    phys = dict(rule="exp_found < 1 (fewer than one find expected under the real-flyby law)",
                **{g: dict(hours=int(m.sum()), confirmed=int(d.confirmed[m].sum()), unconfirmed=int((m & (d.confirmed == 0)).sum()))
                   for g, m in (("too_little", d.exp_found < 1), ("enough", d.exp_found >= 1))})
    print(f"physical split: {phys}")
    low = fail[fail.p_cv_traffic < LOW]
    rich = fail[fail.p_cv_traffic >= LOW]
    rc = rich[rich.fb_tested.notna()]
    conf_c = d[(d.confirmed == 1) & d.fb_tested.notna()]
    deco = dict(model=traffic, threshold_p=LOW, physical=phys, hours=len(d), confirmed=int(y.sum()), unconfirmed=len(fail),
                too_little_traffic=len(low), enough_traffic=len(rich),
                share_too_little=round(len(low) / len(fail), 3),
                too_little_had_n2_zero=int((low.n2 == 0).sum()),
                confirmed_with_p_below=int(((d.confirmed == 1) & (d.p_cv_traffic < LOW)).sum()),
                enough_traffic_at_flyby_sites=dict(hours=len(rc), tested=int(rc.fb_tested.sum()), found=int(rc.fb_found.sum()),
                                                   expected=round(float(rc.fb_expected.sum()), 1),
                                                   hours_found_lt_expected=int((rc.fb_found < rc.fb_expected).sum())),
                confirmed_at_flyby_sites=dict(hours=len(conf_c), tested=int(conf_c.fb_tested.sum()), found=int(conf_c.fb_found.sum()),
                                              expected=round(float(conf_c.fb_expected.sum()), 1)),
                enough_traffic_no_flyby_data=int(rich.fb_tested.isna().sum()),
                enough_traffic_exp_found_sum=round(float(rich.exp_found.sum()), 1))
    print(f"\nunconfirmed {len(fail)} of {len(d)}: too little traffic (held-out P < {LOW}) {len(low)} ({deco['share_too_little']:.0%}), "
          f"enough traffic {len(rich)}; of these at flyby sites {len(rc)} hours: {deco['enough_traffic_at_flyby_sites']}; "
          f"confirmed hours at flyby sites: {deco['confirmed_at_flyby_sites']}")

    # ---- decision curve: analyse only hours with held-out P >= t
    pc = d.p_cv_traffic  # the chosen model may be the constant, whose curve is the diagonal
    ts = np.unique(np.r_[0.0, pc.values])
    curve = [dict(t=float(t), analysed=float((pc >= t).mean()), caught=float(((pc >= t) & (d.confirmed == 1)).sum() / y.sum())) for t in ts]
    keep90 = max((c for c in curve if c["caught"] >= 0.9), key=lambda c: c["t"])
    print(f"keep 90 % of confirmations: analyse hours with P >= {keep90['t']:.3f}: {keep90['analysed']:.0%} of hours analysed, "
          f"{keep90['caught']:.0%} of confirmations caught")

    # ---- calibration (held-out), deciles-ish bins
    bins = np.quantile(pc, np.linspace(0, 1, 6)); bins[-1] += 1e-9
    cal = [dict(lo=round(float(lo), 3), hi=round(float(hi), 3), n=int(m.sum()), mean_p=round(float(pc[m].mean()), 3),
                observed=round(float(d.confirmed[m].mean()), 3))
           for lo, hi in zip(bins[:-1], bins[1:]) for m in [(pc >= lo) & (pc < hi)] if m.sum()]

    # the outcome is a site property: hours confirmed per site against independent hours at the overall rate
    from scipy.stats import binom
    hs = d.groupby("site").confirmed.sum()
    site_level = dict(hours_per_site={int(k): int(v) for k, v in hs.value_counts().sort_index().items()},
                      expected_if_independent={k: round(float(len(hs) * binom.pmf(k, 4, y.mean())), 1) for k in range(5)},
                      placed_sites=int((hs >= 3).sum()),
                      auc_site_exp_found_for_placed=round(auc((hs >= 3).astype(int).values, d.groupby("site").exp_found.sum().values), 3))
    print(f"site level: {site_level}")
    cols = ["site", "hour", "confirmed", "rank", "n1", "n2", "n3", "jets2", "r_min_km", "alt_min_m", "exp_found", "bg",
            "fb_tested", "fb_found", "fb_expected", "p_fit", "p_cv", "p_cv_traffic"]
    d[cols].to_csv(OUT / "site_hours.csv", index=False)
    json.dump(dict(rule=f"hour confirmed when ranks_a <= {CONFIRM_P} (results/ab_law_alt292/summary.json, arm A)",
                   n_hours=len(d), n_sites=len(sites), confirmed=int(y.sum()), chosen=chosen, best_cv=best, traffic_model=traffic,
                   note="constant model's leave-one-site-out AUC is an artefact (held-out rate is lower where the site confirms more); read it as 0.5", models=res,
                   site_level=site_level, failures=deco, keep_90=keep90, calibration=cal, decision_curve=curve), open(OUT / "summary.json", "w"), indent=1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color="0.7", lw=1)
    ax.plot([c["mean_p"] for c in cal], [c["observed"] for c in cal], "o-", color="#2b6cb0")
    for c in cal:
        ax.annotate(str(c["n"]), (c["mean_p"], c["observed"]), textcoords="offset points", xytext=(5, -10), fontsize=7, color="0.4")
    ax.set_xlabel("predicted P(confirmed), held-out site"); ax.set_ylabel("observed share confirmed")
    ax.set_title(f"Calibration (held-out site): {traffic}", fontsize=9); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(OUT / "fig_calibration.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color="0.7", lw=1, label="random order")
    ax.step([c["analysed"] for c in curve], [c["caught"] for c in curve], where="post", color="#2b6cb0", label=traffic)
    ax.plot([keep90["analysed"]], [keep90["caught"]], "o", color="#c05621")
    ax.annotate(f"P >= {keep90['t']:.2f}: {keep90['analysed']:.0%} analysed,\n{keep90['caught']:.0%} caught",
                (keep90["analysed"], keep90["caught"]), textcoords="offset points", xytext=(-150, -30), fontsize=8)
    ax.set_xlabel("share of hours analysed"); ax.set_ylabel("share of confirmable hours caught")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig_decision.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
