"""Decision: support a claim, and predict whether a clip can be conclusive (preliminary).

Claim: "this clip was recorded here, starting at this time". Data and "heard" rule as in 03_detection.py
(NYC railcam, true place and clock known; z at the true clock and at 24 wrong clocks, 150-900 s off).

1. Test (decision 1). Statistic: number of aircraft heard in the clip. The claim is supported if the claimed clock
   hears strictly more aircraft than every one of the 24 wrong clocks: p = 1/25 = 0.04 <= 0.05. If the claim were
   false, the claimed clock would be just one more wrong clock, and it would beat the other 24 at most 1 time in 25.
2. Power (decision 2). Before running the test, from the ADS-B list of aircraft in the clip only:
     q_i = P(aircraft i heard | claim true)        from the logit (M1 of 03_detection.py), fitted without this stream
     T   = number heard at the true clock          Poisson-binomial(q_1..q_n)
     W_j = number heard at wrong clock j           Binomial(n, 0.05), taken as independent (an approximation)
     P(supported) = sum_k P(T = k) P(W < k)^24
   A clip with low predicted power cannot contradict the claim: if it is not supported, the right answer is
   "too short: escalate", not "false". Checked by comparing predicted and observed support rates (calibration).

Clips: each hour cut into consecutive clips of L minutes (aircraft assigned by their time of closest approach);
a clip with no aircraft within 5 km has power 0 and is not supported.
Usage: python course/04_decision.py   (writes course/results/decision.json and course/figures/decision.png)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "course"
CHANCE, N_WRONG = 0.05, 24
LENGTHS = [5, 10, 20, 30, 60]


def load():
    import importlib
    det = importlib.import_module("03_detection")
    D = det.load()
    W = np.vstack(D.z_wrong.values).astype(float)
    D["heard_wrong"] = list(W > D.thr.values[:, None])         # -inf (rejected) counts as not heard
    return D


def held_out_q(D):
    """P(heard) of each pass from the logit M1 fitted on the other 19 streams."""
    q = np.zeros(len(D))
    for s in D.stream.unique():
        te = (D.stream == s).values
        m = smf.logit("heard ~ C(cls) + C(cls):log_km - 1", D[~te]).fit(disp=0)
        q[te] = m.predict(D[te])
    return q


def poisson_binomial(q):
    pmf = np.array([1.0])
    for x in q:
        pmf = np.convolve(pmf, [1 - x, x])
    return pmf


def power(q):
    n = len(q)
    if n == 0:
        return 0.0
    t = poisson_binomial(q)                                    # P(T = k), k = 0..n
    w_below = np.r_[0.0, stats.binom.cdf(np.arange(n), n, CHANCE)]  # P(W < k) = P(W <= k-1)
    return float(np.sum(t * w_below ** N_WRONG))


def clips(D, L):
    rows = []
    for unit, g in D.groupby("unit"):
        k = (g.th_s // (L * 60)).astype(int)
        for c in range(int(np.ceil(3600 / (L * 60)))):
            G = g[k == c]
            hw = np.vstack(G.heard_wrong.values).sum(0) if len(G) else np.zeros(N_WRONG)
            t = int(G.heard.sum())
            rows.append(dict(unit=unit, stream=unit.rsplit("_h", 1)[0], L=L, aircraft=len(G), heard_true=t,
                             heard_wrong_max=int(hw.max()), supported=bool(len(G) and t > hw.max()),
                             power=power(G.q.values)))
    return rows


def main():
    D = load()
    D["q"] = held_out_q(D)
    C = pd.DataFrame([r for L in LENGTHS for r in clips(D, L)])
    res = dict(note="NYC railcam, true claims only; q from a logit fitted without the clip's stream", by_length={})
    for L, g in C.groupby("L"):
        base = g.supported.mean()                              # baseline: same prediction for every clip of length L
        res["by_length"][f"{L} min"] = dict(
            clips=len(g), median_aircraft=float(g.aircraft.median()),
            supported=round(float(g.supported.mean()), 3), mean_predicted_power=round(float(g.power.mean()), 3),
            brier_power=round(float(np.mean((g.supported - g.power) ** 2)), 4),
            brier_length_only=round(float(np.mean((g.supported - base) ** 2)), 4),
            high_power_clips=int((g.power >= 0.8).sum()),
            supported_if_high_power=round(float(g.supported[g.power >= 0.8].mean()), 3) if (g.power >= 0.8).any() else None,
            low_power_clips=int((g.power < 0.2).sum()),
            supported_if_low_power=round(float(g.supported[g.power < 0.2].mean()), 3) if (g.power < 0.2).any() else None)
    bins = np.array([0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0001])
    C["bin"] = pd.cut(C.power, bins, right=False)
    cal = C.groupby("bin", observed=True).agg(clips=("supported", "size"), predicted=("power", "mean"),
                                              observed=("supported", "mean")).reset_index()
    res["calibration_all_lengths"] = [dict(bin=str(b), clips=int(n), predicted=round(float(p), 3), observed=round(float(o), 3))
                                      for b, n, p, o in cal.itertuples(index=False)]
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "results/decision.json", "w"), indent=1)

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    Ls = sorted(C.L.unique())
    a.plot(Ls, [C.supported[C.L == L].mean() for L in Ls], "o-", color="#2e4a7d", label="observed")
    a.plot(Ls, [C.power[C.L == L].mean() for L in Ls], "s--", color="#d1495b", label="predicted (mean power)")
    a.set_xlabel("clip length (min)")
    a.set_ylabel("true claims supported")
    a.set_ylim(0, 1)
    a.legend(frameon=False)
    a.set_title("Support rate by clip length", loc="left", fontsize=9)
    se = np.sqrt(cal.observed * (1 - cal.observed) / cal.clips)
    b.plot([0, 1], [0, 1], color="#9c9c9c", ls="--", lw=1)
    b.errorbar(cal.predicted, cal.observed, yerr=1.96 * se, fmt="o", color="#2e4a7d", capsize=2)
    b.set_xlabel("predicted P(supported), before the test")
    b.set_ylabel("observed share supported")
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    b.set_title("Calibration of the power prediction (all lengths)", loc="left", fontsize=9)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures/decision.png", dpi=170)
    # progress report: observed support rate by clip length only (no power prediction)
    f2, ax = plt.subplots(figsize=(4.8, 3.2))
    sup = [C.supported[C.L == L].mean() for L in Ls]
    n = [int((C.L == L).sum()) for L in Ls]
    ax.plot(Ls, sup, "o-", color="#2e4a7d")
    for L, v, k in zip(Ls, sup, n):
        ax.annotate(f"{v:.0%}", (L, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xlabel("clip length (min)")
    ax.set_ylabel("true claims supported")
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    f2.tight_layout()
    f2.savefig(OUT / "figures/support_by_length.png", dpi=170)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
