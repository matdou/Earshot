"""From the class models to the decision: does the number of detector hits we EXPECT in a clip predict whether the
clip will be supported? Symmetric thresholds throughout (pooled over all 25 clocks, as scripts/verify_symmetric.py).
1. Per pass: logit of a detector hit on log slant distance + dataset, per class (course topic 4).
2. Per clip (consecutive, non-overlapping 5/10/30/60-min slices of each hour; clips with no pass included):
   H = sum over its passes of the predicted hit probability (expected hits, from the archive alone).
3. Logit of "supported" (rank rule on score S = sum of standardised z, strictly above all 24 shifted clocks) on log(1 + H) (+ dataset), against a
   constant and against clip length alone, by leave-one-stream/site-out log-likelihood (the pass logit is also refit
   without the held-out stream/site).
Reported: coefficients, CV log-likelihoods, the expected hits needed for 50 % and 80 % support.
Output: results/progress/clip_model.json. Usage: python -I scripts/clip_model.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import progress_figures as PF  # noqa: E402

LS = [5, 10, 30, 60]


def clips(P, M):
    rows = []
    P = P[(P.th_s >= 0) & (P.th_s < 3600)]
    units = P[["dataset", "unit", "grp"]].drop_duplicates()
    for L in LS:
        Q = P.assign(clip=(P.th_s // (60 * L)).astype(int))
        got = {}
        for (ds, u, k), g in Q.groupby(["dataset", "unit", "clip"]):
            i = g.index.values
            S = M[i].sum(0)
            got[(u, k)] = dict(idx=i, sup=float((S[1:] < S[0]).all()))
        for ds, u, grp in units.itertuples(index=False):
            for k in range(60 // L):
                r = got.get((u, k), dict(idx=np.array([], int), sup=0.0))
                rows.append(dict(ds=ds, grp=grp, unit=u, k=k, L=L, idx=r["idx"], sup=r["sup"]))
    return pd.DataFrame(rows)


def fit(X, y):
    b, _ = PF.logit_fit(X, y)
    return b


def main():
    PF.SYMMETRIC = True
    NYCS = "--nyc-speed" in sys.argv  # NYC only, hit chance from distance + speed (scripts/nyc_usable_flybys.py)
    P, _ = PF.load("v2.1")
    P = P.reset_index(drop=True)
    W = np.stack(P.z_wrong.values).astype(float)
    W[np.isnan(W)] = -np.inf
    Z = np.c_[P.z.values, W]
    M = np.full(Z.shape, -3.0)  # score S: z standardised by its hour x class pool over all 25 clocks, floored at -3
    for _, idx in P.groupby(["dataset", "unit", "cls"]).groups.items():
        i = idx.values
        v = Z[i].ravel(); v = v[np.isfinite(v)]
        if len(v) > 2:
            M[i] = np.maximum((Z[i] - v.mean()) / max(v.std(), 1e-6), -3.0)
    P["grp"] = np.where(P.dataset == "nyc", P.unit.astype(str).str.rsplit("_h", n=1).str[0],
                        P.unit.astype(str).str.split("_").str[0])
    P["ls"] = np.log(np.clip(P.slant_m, 50, None) / 1000)
    P["a2o"] = (P.dataset == "a2o").astype(float)
    C = clips(P, M)
    LR = "--target-lr" in sys.argv  # target = held-out likelihood decision (scripts/clip_likelihood.py)
    if LR:
        D = pd.read_csv(ROOT / "results/progress/clip_likelihood_clips.csv").set_index(["unit", "L", "k"]).sup
        C["sup"] = [float(D.get((u, L, k), 0)) for u, L, k in zip(C.unit, C.L, C.k)]
    if NYCS:
        C = C[C.ds == "nyc"].reset_index(drop=True)
    y = C.sup.values

    def pass_p(train):
        if NYCS:
            X = np.c_[np.ones(len(P)), P.ls, P.speed_ms.values / 100.0]
            tr = train & (P.dataset == "nyc").values
            return expit(X @ fit(X[tr], P.heard.values[tr].astype(float)))
        p = np.zeros(len(P))
        for c in ("prop", "rotor", "jet"):
            k = (P.cls == c).values
            X = np.c_[np.ones(k.sum()), P.ls[k], P.a2o[k]]
            b = fit(X[train[k]], P.heard.values[k][train[k]].astype(float))
            p[k] = expit(X @ b)
        return p

    def design(H, form):
        one = np.ones(len(C))
        if form == "constant":
            return one[:, None]
        if form == "clip length":
            return np.c_[one, np.log(C.L.values)]
        if form == "expected hits":
            return np.c_[one, np.log1p(H)]
        return np.c_[one, np.log1p(H), (C.ds == "a2o").astype(float)]

    forms = ["constant", "clip length", "expected hits", "expected hits + dataset"]
    cv = {f: 0.0 for f in forms}
    for g in C.grp.unique():
        test = (C.grp == g).values
        p = pass_p((P.grp != g).values)
        H = np.array([p[i].sum() for i in C.idx])
        for f in forms:
            X = design(H, f)
            b = fit(X[~test], y[~test])
            q = np.clip(expit(X[test] @ b), 1e-9, 1 - 1e-9)
            cv[f] += float(np.sum(y[test] * np.log(q) + (1 - y[test]) * np.log(1 - q)))
    p = pass_p(np.ones(len(P), bool))
    H = np.array([p[i].sum() for i in C.idx])
    b = fit(design(H, "expected hits"), y)
    need = {f"{int(t * 100)} %": round(float(np.expm1((np.log(t / (1 - t)) - b[0]) / b[1])), 1) for t in (0.5, 0.8)}
    res = dict(clips=len(C), cv_loglik={k: round(v, 1) for k, v in cv.items()}, coef_expected_hits=[round(float(v), 3) for v in b],
               expected_hits_needed=need,
               support_by_expected_hits=[dict(H=f"{lo}-{hi}", clips=int(((H >= lo) & (H < hi)).sum()),
                                              mean_H=round(float(H[(H >= lo) & (H < hi)].mean()), 2),
                                              supported=round(float(y[(H >= lo) & (H < hi)].mean()), 3),
                                              predicted=round(float(expit(design(H, "expected hits") @ b)[(H >= lo) & (H < hi)].mean()), 3))
                                         for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 1e9)) if ((H >= lo) & (H < hi)).any()])
    rng = np.random.default_rng(0)  # 95 % bootstrap over recordings (NYC streams, A2O sites), as the Q1 figure
    gs = C.grp.unique()
    for r, (lo, hi) in zip(res["support_by_expected_hits"], ((0, 1), (1, 3), (3, 6), (6, 12), (12, 1e9))):
        k = (H >= lo) & (H < hi)
        T = pd.DataFrame(dict(g=C.grp[k].values, y=y[k])).groupby("g").y.agg(["sum", "count"]).reindex(gs, fill_value=0)
        bs = []
        for _ in range(2000):
            b = T.loc[rng.choice(gs, len(gs))]
            if b["count"].sum():
                bs.append(b["sum"].sum() / b["count"].sum())
        r["boot95"] = [round(float(v), 3) for v in np.percentile(bs, [2.5, 97.5])]
    json.dump(res, open(ROOT / f"results/progress/clip_model{'_lr' if LR else ''}{'_nyc_speed' if NYCS else ''}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
