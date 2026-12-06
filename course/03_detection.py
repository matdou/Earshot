"""Choice model (course topic: logistic regression).

Question: when an aircraft passes near the microphone, what is the probability that we hear it in the recording?
Data: results/detect_v2/passes_v2.1.parquet, NYC railcam only (20 YouTube streams, 183 hours, camera position
known): one row per aircraft pass within 5 km, with its class (jet, propeller, helicopter), slant distance,
altitude, speed, and the detector's score z at the true clock and at 24 wrong clocks.

Outcome: heard = 1 if z is above the class threshold. The threshold is the 95th percentile of z at the 24 wrong
clocks (where no aircraft can be heard), so by construction an aircraft is "heard" by chance 5 % of the time.
We treat the detector as a black box that outputs z; this script models only the outcome.

Models (statsmodels Logit), compared by log-likelihood, AIC, BIC and likelihood-ratio tests:
  M0  class only
  M1  class + log distance (one slope per class)
  M2  M1 + altitude
Standard errors are clustered by stream (passes in the same stream are not independent).

Usage: python course/03_detection.py   (writes course/results/detection.json and course/figures/detection.png)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "course"
NAMES = {"jet": "jet", "prop": "propeller", "rotor": "helicopter"}


def load():
    D = pd.read_parquet(ROOT / "results/detect_v2/passes_v2.1.parquet")
    D = D[(D.dataset == "nyc") & D.cls.isin(NAMES)].copy()
    W = np.vstack(D.z_wrong.values).astype(float)              # z at the 24 wrong clocks
    D["thr"] = np.nan
    for c in NAMES:
        m = (D.cls == c).values
        w = W[m]
        D.loc[m, "thr"] = np.percentile(w[np.isfinite(w)], 95)
    D["heard"] = (D.z > D.thr).astype(int)
    D["log_km"] = np.log(D.slant_m / 1000.0)
    D["alt_km"] = D.alt_m / 1000.0
    D["stream"] = D.unit.str.rsplit("_h", n=1).str[0]
    return D.reset_index(drop=True)


def main():
    D = load()
    groups = pd.factorize(D.stream)[0]
    forms = {"M0": "heard ~ C(cls) - 1",
             "M1": "heard ~ C(cls) + C(cls):log_km - 1",
             "M2": "heard ~ C(cls) + C(cls):log_km + alt_km - 1"}
    fits = {k: smf.logit(f, D).fit(disp=0, cov_type="cluster", cov_kwds=dict(groups=groups)) for k, f in forms.items()}
    n = len(D)
    res = dict(passes=n, streams=int(D.stream.nunique()), hours=int(D.unit.nunique()),
               passes_by_class={NAMES[c]: int((D.cls == c).sum()) for c in NAMES},
               heard_share_by_class={NAMES[c]: round(float(D.heard[D.cls == c].mean()), 3) for c in NAMES},
               models={}, lrt=[])
    for k, m in fits.items():
        kk = len(m.params)
        res["models"][k] = dict(formula=forms[k], params=kk, loglik=round(float(m.llf), 1),
                                aic=round(float(2 * kk - 2 * m.llf), 1), bic=round(float(kk * np.log(n) - 2 * m.llf), 1),
                                coef={p: [round(float(v), 3), round(float(s), 3)] for p, v, s in zip(m.params.index, m.params, m.bse)})
    for small, big in [("M0", "M1"), ("M1", "M2")]:
        lr = 2 * (fits[big].llf - fits[small].llf)
        df = len(fits[big].params) - len(fits[small].params)
        res["lrt"].append(dict(restricted=small, general=big, lr=round(float(lr), 1), df=df, p=float(stats.chi2.sf(lr, df))))

    # predicted P(heard) at a typical altitude (the median), by class and distance, from M2
    alt = float(D.alt_km.median())
    km = [0.5, 1, 2, 3, 5]
    grid = pd.DataFrame([(c, np.log(d), alt) for c in NAMES for d in km], columns=["cls", "log_km", "alt_km"])
    grid["p"] = fits["M2"].predict(grid)
    res["p_heard_M2_at_median_altitude"] = {NAMES[c]: {f"{d} km": round(float(p), 3)
                                                      for d, p in zip(km, grid.p[grid.cls == c])} for c in NAMES}
    res["median_altitude_m"] = round(alt * 1000)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "results/detection.json", "w"), indent=1)

    # figure: share heard in distance bins (with 95 % intervals) and the fitted curve
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    bins = [0, 1000, 1500, 2000, 3000, 5000]
    dd = np.linspace(0.2, 5, 200)
    for (c, col) in zip(NAMES, ["#2e4a7d", "#d1495b", "#66a182"]):
        S = D[D.cls == c]
        g = S.groupby(pd.cut(S.slant_m, bins), observed=True).heard.agg(["mean", "count"])
        mid = np.array([(i.left + i.right) / 2000 for i in g.index])
        se = np.sqrt(g["mean"] * (1 - g["mean"]) / g["count"])
        ax.errorbar(mid, g["mean"], yerr=1.96 * se, fmt="o", color=col, ms=4, capsize=2)
        pr = fits["M2"].predict(pd.DataFrame(dict(cls=c, log_km=np.log(dd), alt_km=alt)))
        ax.plot(dd, pr, color=col, label=NAMES[c])
    ax.axhline(0.05, color="#9c9c9c", ls="--", lw=1)
    ax.text(4.95, 0.065, "chance (5 %)", ha="right", fontsize=7, color="#6c6c6c")
    ax.set_xlabel("slant distance to the microphone (km)")
    ax.set_ylabel("P(heard)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures/detection.png", dpi=170)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
