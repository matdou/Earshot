"""Verify with every clock treated alike. In scripts/progress_figures.py and verify_statistics.py the per-class
threshold (and the standardisation) come from the 24 wrong clocks only, so the claimed clock is not processed like
the controls. Here they come from all 25 clocks pooled (claimed + 24 wrong), the same for every clock, so the rank
test is invariant to which clock is the claim.
Statistics summed over the passes of a clip: count (z > thr), hinge max(z - thr, 0), sum of standardised z (floored
at -3). p = (1 + #{wrong S >= claimed S}) / 25, supported if p <= 0.05 (beats all 24).
Clips: non-overlapping consecutive slices of each hour (passes by time of closest approach); a clip with no pass
within 5 km counts as not supported. n clips per length.
Uncertainty: bootstrap over recordings (streams for NYC, sites for A2O), 2000 draws, 95 % percentile intervals, and
the paired difference sum_z - hinge.
Output: results/progress/verify_symmetric.json. Usage: python -I scripts/verify_symmetric.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import progress_figures as PF  # noqa: E402

RNG = np.random.default_rng(0)
CLIPS = [5, 10, 30, 60]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--middle", action="store_true", help="edge check: only the middle 30 min of each hour (passes 15-45 min"
                    " in), so every shifted curve (<= 15 min) stays inside the hour's audio; clips of 5, 10, 30 min")
    a = ap.parse_args()
    lo, hi, Ls = (900, 2700, [5, 10, 30]) if a.middle else (0, 3600, CLIPS)
    P, _ = PF.load("v2.1")
    P = P[(P.th_s >= lo) & (P.th_s < hi)].reset_index(drop=True)
    W = np.stack(P.z_wrong.values).astype(float)
    W[np.isnan(W)] = -np.inf
    Z = np.c_[P.z.values, W]  # column 0 = claimed clock
    T = np.zeros(len(P)); U = np.full(Z.shape, -3.0)
    for _, idx in P.groupby(["dataset", "unit", "cls"]).groups.items():
        i = P.index.get_indexer(idx)
        v = Z[i].ravel(); v = v[np.isfinite(v)]
        T[i] = np.percentile(v, 95) if len(v) else np.inf
        if len(v) > 2:
            U[i] = np.maximum((Z[i] - v.mean()) / max(v.std(), 1e-6), -3.0)
    sc = {"count": (Z > T[:, None]).astype(float), "hinge": np.clip(Z - T[:, None], 0, None), "sum_z": U}
    # recording group for the bootstrap: NYC stream (video id), A2O site
    P["grp"] = np.where(P.dataset == "nyc", P.unit.astype(str).str.rsplit("_h", n=1).str[0],
                        P.unit.astype(str).str.split("_").str[0])
    out = {}
    inside = np.ones(len(P), bool)
    span = (hi - lo) // 60
    for L in Ls:
        Q = P[inside].assign(clip=((P.th_s[inside] - lo) // (60 * L)).astype(int))
        rows = []
        for (ds, u, k), g in Q.groupby(["dataset", "unit", "clip"]):
            i = P.index.get_indexer(g.index)
            r = dict(ds=ds, grp=g.grp.iloc[0])
            for n, M in sc.items():
                S = M[i].sum(0)
                r[n] = float((1 + (S[1:] >= S[0]).sum()) / 25 <= 0.05)
            rows.append(r)
        units = P[["dataset", "unit", "grp"]].drop_duplicates()
        for (ds, grp), g in units.groupby(["dataset", "grp"]):  # clips with no pass: not supported
            have = sum(1 for r in rows if r["ds"] == ds and r["grp"] == grp)
            rows += [dict(ds=ds, grp=grp, **{n: 0.0 for n in sc})] * (len(g) * (span // L) - have)
        R = pd.DataFrame(rows)
        for ds, g in R.groupby("ds"):
            G = g.groupby("grp")[list(sc)].agg(["sum", "count"])
            gs = G.index.values
            boots = []
            for _ in range(2000):
                b = G.loc[RNG.choice(gs, len(gs))]
                boots.append({n: b[(n, "sum")].sum() / b[(n, "count")].sum() for n in sc})
            B = pd.DataFrame(boots)
            res = dict(clips=len(g), recordings=len(gs))
            for n in sc:
                res[n] = [round(g[n].mean(), 3)] + [round(float(x), 3) for x in B[n].quantile([0.025, 0.975])]
            d = B.sum_z - B.hinge
            res["sum_z_minus_hinge"] = [round(g.sum_z.mean() - g.hinge.mean(), 3)] + [round(float(x), 3) for x in d.quantile([0.025, 0.975])]
            out.setdefault(f"{L} min", {})[ds] = res
    json.dump(out, open(ROOT / f"results/progress/verify_symmetric{'_middle' if a.middle else ''}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
