"""Triage with the contrast detector (current earshot.contrast.VERSION; rewrite of scripts/archive/triage_model.py): given a place and an hour, how likely is it that
the audio confirms it, judged from ADS-B alone? And do hours fail for lack of traffic or because aircraft were not heard?

Unit: one site-hour of the Eclipse Soundscapes sites run by scripts/eclipse_place.py (4 h each).
Outcome: the hour is confirmed when the place chosen without it ranks in the best 5 % of its own map (p_mid <= 0.05).
Covariates (ADS-B only, at the volunteers' point, from results/detect_v2/passes_<version>_eclipse.parquet):
  n1/n2/n3   propeller aircraft and helicopters with slant range at closest approach <= 1/2/3 km; jets2 jets <= 2 km
  r_min_km   closest non-jet (capped at 10 km)
  exp_heard  passes v2 should hear: sum over every pass of the v2 detection rate of its class and distance band,
             measured on the nyc20 streams (results/detect_v2/passes_<version>.parquet; thresholds 5 % false alarm per class)
  others     the same summed over the site's 3 other hours (they choose the place the hour is judged from)
Heard (not a covariate, the audio's side): passes above threshold at the volunteers' point and the file's clock.
Models: logit of confirmed, ML; SEs clustered by site; leave-one-site-out log-loss and AUC; chosen = fewest parameters
within one SE of the best CV log-loss (as the old triage).
Output: results/eclipse_triage/site_hours.csv, summary.json (no coordinates).
Usage: python -I scripts/eclipse_triage.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from earshot import contrast as CT  # noqa: E402

PLACE = ROOT / "results/eclipse_v2"
PASSES = ROOT / "results/detect_v2"
OUT = ROOT / "results/eclipse_triage"
CONFIRM_P = 0.05
BANDS = [0, 1000, 2000, 3000, 5001]


def thresholds(P):
    """Per class: 95th percentile of z at the wrong clock offsets (5 % false alarm)."""
    return {c: float(np.nanpercentile(np.concatenate(P[P.cls == c].z_wrong.values), 95)) for c in P.cls.unique()}


def heard(P, thr):
    return np.array([np.isfinite(z) and z > thr[c] for z, c in zip(P.z, P.cls)])


def detection_rates():
    """v2 detection rate per class and slant band on the nyc20 streams (true place and clock)."""
    N = pd.read_parquet(PASSES / f"passes_{CT.VERSION}.parquet").query("dataset == 'nyc'")
    N["heard"] = heard(N, thresholds(N))
    N["band"] = pd.cut(N.slant_m, BANDS, right=False)
    return N.groupby(["cls", "band"], observed=True).heard.mean().to_dict()


def logit_fit(X, y, iters=50):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ b)
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-8 * np.eye(X.shape[1]), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def clustered_se(X, y, b, g):
    p = expit(X @ b)
    Hi = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + 1e-8 * np.eye(X.shape[1]))
    S = sum(np.outer(s, s) for s in (X[g == c].T @ (y[g == c] - p[g == c]) for c in np.unique(g)))
    G = len(np.unique(g))
    return np.sqrt(np.diag(Hi @ S @ Hi * G / (G - 1)))


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean()) if len(pos) and len(neg) else np.nan


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


MODELS = {"constant": [], "log1p n2": ["l_n2"], "log r_min": ["l_rmin"], "log1p jets2": ["l_jets2"],
          "log1p exp_heard": ["l_exp"], "log1p exp_heard + others": ["l_exp", "o_exp"],
          "log1p n2 + log1p jets2": ["l_n2", "l_jets2"]}


def main():
    P = pd.read_parquet(PASSES / f"passes_{CT.VERSION}_eclipse.parquet")
    P["site"] = P.unit.astype(int)
    P["hour"] = (P.th_s // 3600).astype(int)
    P = P[(P.hour >= 0) & (P.hour < 4)]
    P["heard"] = heard(P, thresholds(P))
    rate = detection_rates()
    P["p_det"] = [rate.get((c, b), 0.0) for c, b in zip(P.cls, pd.cut(P.slant_m, BANDS, right=False))]
    rows = []
    for f in sorted(PLACE.glob(f"place_{CT.VERSION}_*.json")):
        j = json.load(open(f))
        j = {"esid": j["esid"], **j["margin"]}
        for h in j["leave_one_hour_out"]:
            q = P[(P.site == j["esid"]) & (P.hour == h["hour"])]
            nj, jt = q[q.cls != "jet"], q[q.cls == "jet"]
            rows.append(dict(site=j["esid"], hour=h["hour"], confirmed=int(h["p_mid"] <= CONFIRM_P), p_mid=round(h["p_mid"], 4),
                             site_placed=int(j["placed"]), n1=int((nj.slant_m <= 1000).sum()), n2=int((nj.slant_m <= 2000).sum()),
                             n3=int((nj.slant_m <= 3000).sum()), jets2=int((jt.slant_m <= 2000).sum()),
                             r_min_km=round(min(10.0, nj.slant_m.min() / 1000) if len(nj) else 10.0, 3),
                             exp_heard=round(float(q.p_det.sum()), 2), heard=int(q.heard.sum()), passes=len(q)))
    d = pd.DataFrame(rows).sort_values(["site", "hour"]).reset_index(drop=True)
    for c in ("n2", "jets2"):
        d[f"l_{c}"] = np.log1p(d[c])
    d["l_rmin"] = np.log(np.maximum(d.r_min_km, 0.05))
    d["l_exp"] = np.log1p(d.exp_heard)
    d["o_exp"] = np.log1p(d.groupby("site").exp_heard.transform("sum") - d.exp_heard)
    y, grp = d.confirmed.values.astype(float), d.site.values
    res, cvp = {}, {}
    for name, cols in MODELS.items():
        X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
        b = logit_fit(X, y)
        pr = np.zeros(len(d))
        for s in np.unique(grp):
            m = grp == s
            pr[m] = expit(X[m] @ logit_fit(X[~m], y[~m]))
        cvp[name] = pr
        res[name] = dict(k=X.shape[1], coef=dict(zip(["const"] + cols, b.round(3).tolist())),
                         se_clustered=dict(zip(["const"] + cols, clustered_se(X, y, b, grp).round(3).tolist())),
                         cv_logloss=round(float(logloss(y, pr).mean()), 4), cv_auc=round(auc(y, pr), 3))
    best = min(res, key=lambda n: res[n]["cv_logloss"])
    per_site = lambda n: pd.Series(logloss(y, cvp[n])).groupby(grp).sum()
    for n in res:
        diff = per_site(n) - per_site(best)
        res[n]["cv_diff_vs_best"] = round(float(diff.sum() / len(d)), 4)
        res[n]["cv_diff_se"] = round(float(diff.std(ddof=1) * np.sqrt(len(diff)) / len(d)), 4)
    chosen = min((n for n in res if res[n]["cv_diff_vs_best"] <= res[n]["cv_diff_se"]), key=lambda n: (res[n]["k"], res[n]["cv_logloss"]))
    d["p_cv"] = cvp[chosen].round(4)
    fail = d[d.confirmed == 0]
    split = {g: dict(hours=int(m.sum()), confirmed=int(d.confirmed[m].sum()), heard=int(d.heard[m].sum()),
                     expected=round(float(d.exp_heard[m].sum()), 1))
             for g, m in (("exp_heard < 1", d.exp_heard < 1), ("exp_heard >= 1", d.exp_heard >= 1))}
    summ = dict(rule=f"hour confirmed when p_mid <= {CONFIRM_P} (place_<version>_<esid>.json, margin score, leave one hour out)", hours=len(d),
                sites=int(d.site.nunique()), confirmed=int(y.sum()), sites_placed=int(d.groupby("site").site_placed.first().sum()),
                unconfirmed=len(fail), chosen=chosen, best_cv=best, models=res, traffic_split=split,
                detection_rates_nyc={f"{c} {b.left}-{b.right} m": round(v, 3) for (c, b), v in rate.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    d.drop(columns=[c for c in d.columns if c.startswith(("l_", "o_"))]).to_csv(OUT / "site_hours.csv", index=False)
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "models"}, indent=1))
    for n, r in sorted(res.items(), key=lambda kv: kv[1]["cv_logloss"]):
        print(f"{n:28s} k={r['k']} CV logloss {r['cv_logloss']:.4f} ({r['cv_diff_vs_best']:+.4f} se {r['cv_diff_se']:.4f}) "
              f"AUC {r['cv_auc']:.3f} {r['coef']}" + ("  <- chosen" if n == chosen else ""))


if __name__ == "__main__":
    main()
