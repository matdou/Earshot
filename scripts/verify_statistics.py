"""Which statistic should verify use? From the detection table (results/detect_v2/passes_v2.1.parquet: z of every pass
within 5 km at the true clock and at 24 wrong clock offsets, NYC and A2O hours, true place and clock known).

Per recording and class, z is standardised by the mean and s.d. of its wrong-offset values: u = (z - m) / s (a pass
whose rules fail has u = -inf). Candidate statistics, summed over the passes of a clip:
  count     1[z > thr]                               (thr = 95th percentile of the wrong-offset z, as the report)
  hinge     max(z - thr, 0)                          (the report's S)
  sum_z     u, floored at -3
  mixture   log LR of a two-group model: u ~ N(0,1) if not heard, N(mu, sigma) with prob. pi if heard;
            per pass log(1 - pi + pi * N(u; mu, sigma) / N(u; 0, 1)), u floored at 0 (a pass below its null mean
            is evidence of nothing); pi, mu, sigma fitted per class by maximum likelihood, leaving the recording out.
Each statistic is turned into a p-value the same way (rank of the true clock among the 25 clocks). Reported: share of
true claims supported (p <= 0.05) for 60-min and 10-min clips.
Calibration of the mixture likelihood if passes were independent: its 95th percentile under the null is simulated
by drawing every pass's u from N(0,1) independently; the share of wrong clocks beyond it is the real false-support
rate of that "textbook" test (should be 5 %).
Output: results/progress/verify_statistics.json. Usage: python -I scripts/verify_statistics.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import progress_figures as PF  # noqa: E402

FLOOR = -3.0
RNG = np.random.default_rng(0)


def standardise(P, W):
    U, UW = np.full(len(P), -np.inf), np.full(W.shape, -np.inf)
    for _, idx in P.groupby(["dataset", "unit", "cls"]).groups.items():
        i = P.index.get_indexer(idx)
        w = W[i][np.isfinite(W[i])]
        m, s = (w.mean(), max(w.std(), 1e-6)) if len(w) > 2 else (0.0, 1.0)
        U[i] = (P.z.values[i] - m) / s
        UW[i] = (W[i] - m) / s
    return U, UW


def mix_fit(u):
    u = np.maximum(u, 0.0)
    def nll(t):
        pi, mu, sg = 1 / (1 + np.exp(-t[0])), t[1], np.exp(t[2])
        return -np.sum(np.log((1 - pi) * stats.norm.pdf(u) + pi * stats.norm.pdf(u, mu, sg) + 1e-300))
    t = optimize.minimize(nll, [0.0, 2.0, 0.0], method="Nelder-Mead", options=dict(maxiter=4000)).x
    return 1 / (1 + np.exp(-t[0])), t[1], np.exp(t[2])


def mix_llr(u, pi, mu, sg):
    u = np.maximum(np.nan_to_num(u, neginf=0.0), 0.0)
    return np.log(1 - pi + pi * stats.norm.pdf(u, mu, sg) / stats.norm.pdf(u))


def main():
    P, _ = PF.load("v2.1")
    W = np.stack(P.z_wrong.values).astype(float)
    W[np.isnan(W)] = -np.inf  # (np.nan_to_num would also turn -inf into a finite -1.8e308)
    thr = P.thr.values[:, None]
    U, UW = standardise(P, W)
    P["rec"] = P.dataset + ":" + P.unit.astype(str)
    # per-pass score at the true clock (column 0) and the 24 wrong clocks
    Z = np.c_[P.z.values, W]
    UU = np.c_[U, UW]
    scores = {"count": (Z > thr).astype(float), "hinge": np.clip(Z - thr, 0, None), "sum_z": np.maximum(UU, FLOOR)}
    mix = np.zeros_like(UU)
    fits = {}
    for c in ("prop", "rotor", "jet"):
        k = (P.cls == c).values
        fits[c] = dict(zip(("pi", "mu", "sigma"), [round(float(v), 3) for v in mix_fit(U[k & np.isfinite(U)])]))
        for r in P.rec[k].unique():  # leave the recording out
            kr = k & (P.rec == r).values
            tr = k & ~kr & np.isfinite(U)
            mix[kr] = mix_llr(UU[kr], *mix_fit(U[tr]))
    scores["mixture"] = mix
    out = {"mixture_fit_all": fits, "power": {}}
    for L in (60, 10):
        clip = (P.th_s // (60 * L)).astype(int)
        keep = ((P.th_s >= 0) & (P.th_s < 3600)).values
        G = P[keep].assign(clip=clip[keep]).groupby(["dataset", "unit", "clip"]).groups
        for name, M in scores.items():
            res = {}
            for ds in ("nyc", "a2o"):
                ps = []
                for (d, _, _), idx in G.items():
                    if d != ds:
                        continue
                    S = M[P.index.get_indexer(idx)].sum(0)
                    ps.append((1 + (S[1:] >= S[0]).sum()) / 25)
                res[ds] = round(float(np.mean(np.array(ps) <= 0.05)), 3)
            out["power"].setdefault(f"{L} min", {})[name] = res
    # calibration of the textbook (independent-passes) likelihood test, 60-min clips
    fa = {}
    for ds in ("nyc", "a2o"):
        hits, n = 0, 0
        for (d, u), g in P[(P.th_s >= 0) & (P.th_s < 3600)].groupby(["dataset", "unit"]):
            if d != ds:
                continue
            i = P.index.get_indexer(g.index)
            sim = []
            for _ in range(400):
                us = RNG.standard_normal(len(i))
                sim.append(sum(mix_llr(us[P.cls.values[i] == c], *[fits[c][k] for k in ("pi", "mu", "sigma")]).sum()
                               for c in fits))
            q95 = np.percentile(sim, 95)
            Sw = mix[i, 1:].sum(0)
            hits += int((Sw > q95).sum()); n += len(Sw)
        fa[ds] = round(hits / n, 3)
    out["textbook_false_support_wrong_clock"] = fa
    json.dump(out, open(ROOT / "results/progress/verify_statistics.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
