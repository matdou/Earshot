"""Clip-level likelihood: one observation per clip, so dependence between passes inside a clip is absorbed.
S = standardised sum of z over the clip's passes (pooled thresholds, as scripts/verify_symmetric.py), computed at
the claimed clock (a TRUE claim) and at each of the 24 shifted clocks (24 WRONG claims, time off by 2.5-15 min).
Model: logistic regression of true vs wrong on S / sqrt(n) and log(1 + n) (n = passes in the clip), with wrong
claims weighted 1/24, so the fitted log-odds is the log-likelihood ratio log P(S | true) / P(S | wrong).
Decision: support when the log LR exceeds a cut-off set on the TRAINING streams so that 5 % of wrong claims pass.
Evaluated leaving one stream (NYC) / site (A2O) out: share of true claims supported and of wrong claims supported
on the held-out recordings. Clip lengths 5 and 60 min; clips with no pass are not supported.
Caveat: the wrong claims are the same kind as the shifted clocks (time errors of minutes, same audio).
Output: results/progress/clip_likelihood.json. Usage: python -I scripts/clip_likelihood.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import progress_figures as PF  # noqa: E402
from scipy.special import expit  # noqa: E402


def main():
    PF.SYMMETRIC = True
    P, _ = PF.load("v2.1")
    mid = "--middle" in sys.argv  # edge check: passes 15-45 min into the hour, clips of 5 and 30 min
    lo, hi = (900, 2700) if mid else (0, 3600)
    P = P[(P.th_s >= lo) & (P.th_s < hi)].reset_index(drop=True)
    W = np.stack(P.z_wrong.values).astype(float)
    W[np.isnan(W)] = -np.inf
    Z = np.c_[P.z.values, W]
    U = np.full(Z.shape, -3.0)
    for _, idx in P.groupby(["dataset", "unit", "cls"]).groups.items():
        i = idx.values
        v = Z[i].ravel(); v = v[np.isfinite(v)]
        if len(v) > 2:
            U[i] = np.maximum((Z[i] - v.mean()) / max(v.std(), 1e-6), -3.0)
    P["grp"] = np.where(P.dataset == "nyc", P.unit.astype(str).str.rsplit("_h", n=1).str[0],
                        P.unit.astype(str).str.split("_").str[0])
    out = {}
    clips_out = []  # held-out decision per clip (clips with no pass are absent = not supported)
    for L in ((5, 30) if mid else (5, 10, 30, 60)):
        rows = []  # per clip: ds, grp, n, S at 25 clocks
        Q = P.assign(clip=((P.th_s - lo) // (60 * L)).astype(int))
        for (ds, u, k), g in Q.groupby(["dataset", "unit", "clip"]):
            rows.append((ds, g.grp.iloc[0], len(g), U[g.index.values].sum(0), u, k))
        units = P[["dataset", "unit", "grp"]].drop_duplicates()
        empty = {}
        for ds, u, grp in units.itertuples(index=False):
            empty[(ds, grp)] = empty.get((ds, grp), 0) + (hi - lo) // 60 // L
        for r in rows:
            empty[(r[0], r[1])] -= 1
        for ds in ("nyc", "a2o"):
            R = [r for r in rows if r[0] == ds]
            grp = np.array([r[1] for r in R]); n = np.array([r[2] for r in R], float)
            S = np.stack([r[3] for r in R])  # clips x 25
            x = lambda s, n: np.c_[np.ones(len(s)), s / np.sqrt(n), np.log1p(n)]  # noqa: E731
            tp = fp = 0
            for g in np.unique(grp):
                tr = grp != g
                Xt = np.r_[x(S[tr, 0], n[tr]), np.concatenate([x(S[tr, j], n[tr]) for j in range(1, 25)])]
                y = np.r_[np.ones(tr.sum()), np.zeros(24 * tr.sum())]
                w = np.r_[np.ones(tr.sum()), np.full(24 * tr.sum(), 1 / 24)]
                b = fit_weighted(Xt, y, w)
                cut = np.percentile(np.concatenate([x(S[tr, j], n[tr]) @ b for j in range(1, 25)]), 95)
                te = ~tr
                dec = x(S[te, 0], n[te]) @ b > cut
                tp += int(dec.sum())
                for r, d in zip([R[i] for i in np.where(te)[0]], dec):
                    clips_out.append(dict(ds=ds, grp=r[1], unit=r[4], L=L, k=int(r[5]), sup=int(d)))
                fp += int(sum((x(S[te, j], n[te]) @ b > cut).sum() for j in range(1, 25)))
            n_true = len(R) + sum(v for (d, _), v in empty.items() if d == ds)
            b = fit_weighted(np.r_[x(S[:, 0], n), np.concatenate([x(S[:, j], n) for j in range(1, 25)])],
                             np.r_[np.ones(len(R)), np.zeros(24 * len(R))],
                             np.r_[np.ones(len(R)), np.full(24 * len(R), 1 / 24)])
            out.setdefault(f"{L} min", {})[ds] = dict(
                clips=n_true, true_supported=round(tp / n_true, 3),
                wrong_supported=round(fp / (24 * len(R)), 3), coef_all=[round(float(v), 3) for v in b])
    json.dump(out, open(ROOT / f"results/progress/clip_likelihood{'_middle' if mid else ''}.json", "w"), indent=1)
    if not mid:
        import pandas as pd
        pd.DataFrame(clips_out).to_csv(ROOT / "results/progress/clip_likelihood_clips.csv", index=False)
    print(json.dumps(out, indent=1))


def fit_weighted(X, y, w):
    from scipy import optimize

    def nll(b):
        q = expit(X @ b)
        return -np.sum(w * (y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12)))
    return optimize.minimize(nll, np.zeros(X.shape[1]), method="BFGS").x


if __name__ == "__main__":
    main()
