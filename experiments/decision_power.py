"""Decision 2: is a clip conclusive? Predict, before listening, the chance that a true clip is supported.

Steps (NYC railcam, tables/nyc_passes.csv, 5,682 passes in 183 hours of 20 streams):
  1. Hearing model (course topic: logit). Same covariates as the progress report, log distance and speed, on all
     NYC passes, with standard errors clustered by day. Likelihood-ratio test: does aircraft class add anything
     once speed is known?
  2. Day effect (course topic: unobserved heterogeneity). A random intercept per day, integrated by Gauss-Hermite
     (DayLogit). LR test of tau = 0 (boundary: p-value halved).
  3. Expected audible aircraft in a clip, E = sum of P(heard) over the aircraft the ADS-B list puts within 5 km,
     with P(heard) averaged over the day effect and the model fitted WITHOUT the clip's stream.
  4. Power curve: logit of "supported" on log(1 + E), fitted leave-one-stream-out, checked by calibration and Brier
     score against a baseline that only knows the clip length.
  5. False support of the whole-clip rule, measured: each wrong clock taken as the claim (24 per clip).

Usage: python -m experiments.decision_power   (writes out/decision_power.json, out/decision_clips.csv and
out/decision_power.png; about a minute)
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.special import expit

from .decision_common import OUT_DIR, DayLogit, clip_scores, load_passes, marginal_q

CLIP_MINUTES = (5, 10, 15, 30)


def fit_hearing(df: pd.DataFrame) -> dict:
    """Fixed-effect logit (as in the report), the class test, and the day effect."""
    cl = {"groups": df["day"]}
    m1 = smf.logit("heard ~ log_d + v100", df).fit(disp=0, cov_type="cluster", cov_kwds=cl)
    m2 = smf.logit("heard ~ log_d + v100 + C(cls)", df).fit(disp=0, cov_type="cluster", cov_kwds=cl)
    lr_cls = 2 * (m2.llf - m1.llf)
    X = np.column_stack([np.ones(len(df)), df.log_d, df.v100])
    rd = DayLogit(df.heard.to_numpy(float), X, df.day.to_numpy()).fit(start_params=np.r_[m1.params.values, np.log(0.5)])
    tau = float(np.exp(rd.params[-1]))
    lr_tau = 2 * (rd.llf - m1.llf)
    lo, hi = np.exp(stats.norm.ppf([0.1, 0.9]) * tau)
    return dict(
        n_passes=int(len(df)), n_days=int(df.day.nunique()), heard_rate=float(df.heard.mean()),
        logit=dict(params=m1.params.round(3).to_dict(), se_clustered=m1.bse.round(3).to_dict(),
                   odds_ratio=np.exp(m1.params).round(3).to_dict(), llf=float(m1.llf), aic=float(m1.aic)),
        class_test=dict(lr=float(lr_cls), df=int(m2.df_model - m1.df_model),
                        p=float(stats.chi2.sf(lr_cls, m2.df_model - m1.df_model))),
        day_effect=dict(params=dict(zip(["Intercept", "log_d", "v100"], np.round(rd.params[:-1], 3).tolist())),
                        tau=round(tau, 3), llf=float(rd.llf), aic=float(2 * len(rd.params) - 2 * rd.llf),
                        lr_vs_logit=float(lr_tau), p_boundary=float(0.5 * stats.chi2.sf(lr_tau, 1)),
                        odds_10th_90th_day=[round(float(lo), 2), round(float(hi), 2)]),
        _rd_params=rd.params,
    )


def expected_audible(df: pd.DataFrame) -> pd.Series:
    """P(heard) for every pass from a day-effect logit fitted without the pass's stream (no peeking)."""
    q = pd.Series(np.nan, index=df.index)
    for s in df.stream.unique():
        tr, te = df[df.stream != s], df[df.stream == s]
        Xtr = np.column_stack([np.ones(len(tr)), tr.log_d, tr.v100])
        day = pd.factorize(tr.stream)[0]
        fit = DayLogit(tr.heard.to_numpy(float), Xtr, day).fit()
        b, tau = fit.params[:-1], float(np.exp(fit.params[-1]))
        q[te.index] = marginal_q(np.column_stack([np.ones(len(te)), te.log_d, te.v100]) @ b, tau)
    return q


def power_curve(clips: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Logit of supported on log(1 + E), fitted leave-one-stream-out; one curve for all clip lengths."""
    clips = clips.assign(logE=np.log1p(clips.E), y=clips.supported.astype(int))
    pred = pd.Series(np.nan, index=clips.index)
    base = pd.Series(np.nan, index=clips.index)
    for s in clips.stream.unique():
        tr, te = clips[clips.stream != s], clips[clips.stream == s]
        m = smf.logit("y ~ logE", tr).fit(disp=0)
        pred[te.index] = m.predict(te)
        base[te.index] = te.minutes.map(tr.groupby("minutes").y.mean())
    full = smf.logit("y ~ logE", clips).fit(disp=0)
    return pred, dict(params=full.params.round(4).to_dict(), se=full.bse.round(4).to_dict())


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = load_passes()
    hear = fit_hearing(df)
    print(f"hearing logit on {hear['n_passes']} passes, {hear['n_days']} days: {hear['logit']['params']}")
    print(f"  class adds nothing once speed is known? LR {hear['class_test']['lr']:.1f}, p {hear['class_test']['p']:.3g}")
    print(f"  day effect tau {hear['day_effect']['tau']}, LR {hear['day_effect']['lr_vs_logit']:.0f}, "
          f"odds x{hear['day_effect']['odds_10th_90th_day']}")

    df["q"] = expected_audible(df)
    clips = []
    for L in CLIP_MINUTES:
        c = clip_scores(df, L)
        mid = df[(df.th_s >= 900) & (df.th_s < 2700)].copy()
        mid["clip"] = ((mid.th_s - 900) // (L * 60)).astype(int)
        E = mid.groupby(["hour", "clip"]).q.sum()
        c["E"] = c.set_index(["hour", "clip"]).index.map(E).fillna(0.0).to_numpy()
        clips.append(c)
    clips = pd.concat(clips, ignore_index=True)
    clips["power"], curve = power_curve(clips)
    clips.loc[clips.n == 0, "power"] = 0.0   # no aircraft within 5 km: the clip can never be supported
    base = clips.groupby("minutes").supported.transform("mean")

    by_len = {}
    for L, g in clips.groupby("minutes"):
        by_len[f"{L:g} min"] = dict(
            clips=int(len(g)), median_aircraft=float(g.n.median()), mean_E=round(float(g.E.mean()), 2),
            supported_true=round(float(g.supported.mean()), 3),
            false_support=round(float(g.false_supported.sum() / (24 * len(g))), 4),
            mean_power=round(float(g.power.mean()), 3),
            brier_power=round(float(np.mean((g.power - g.supported) ** 2)), 4),
            brier_length_only=round(float(np.mean((base[g.index] - g.supported) ** 2)), 4))
    bins = pd.cut(clips.power, [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    calib = clips.groupby(bins, observed=True).agg(n=("supported", "size"), predicted=("power", "mean"),
                                                   observed=("supported", "mean")).round(3)
    e80 = float(np.expm1((np.log(0.8 / 0.2) - curve["params"]["Intercept"]) / curve["params"]["logE"]))

    res = dict(hearing={k: v for k, v in hear.items() if not k.startswith("_")}, power_curve=curve,
               E_for_80pct_power=round(e80, 2), by_clip_length=by_len,
               calibration=calib.reset_index().astype({"power": str}).to_dict("records"),
               false_support_all=round(float(clips.false_supported.sum() / (24 * len(clips))), 4))
    (OUT_DIR / "decision_power.json").write_text(json.dumps(res, indent=1))
    keep = ["minutes", "stream", "hour", "clip", "n", "E", "power", "supported", "false_supported", "rank_true"]
    keep += [f"rank_w{k:02d}" for k in range(24)]
    clips[keep].to_csv(OUT_DIR / "decision_clips.csv", index=False)

    for k, v in by_len.items():
        print(f"{k:>7}: true supported {v['supported_true']:.0%}, false supported {v['false_support']:.1%}, "
              f"mean power {v['mean_power']:.2f}, Brier {v['brier_power']} vs {v['brier_length_only']} (length only)")
    print(f"about {e80:.1f} expected audible aircraft give 80 % power")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    xs = np.linspace(0, max(30, clips.E.max()), 300)
    ax[0].plot(xs, expit(curve["params"]["Intercept"] + curve["params"]["logE"] * np.log1p(xs)), color="#1f4e79",
               label="fitted power curve")
    eb = pd.cut(clips.E, [0, 0.5, 1, 2, 3, 5, 8, 12, 20, 40, 200], include_lowest=True)
    gb = clips.groupby(eb, observed=True).agg(E=("E", "mean"), y=("supported", "mean"), n=("E", "size"))
    ax[0].scatter(gb.E, gb.y, s=12 + gb.n / 8, color="#e07b39", zorder=3, label="observed (binned clips)")
    ax[0].axhline(0.8, color="grey", lw=0.8, ls=":")
    ax[0].set_xlabel("expected audible aircraft in the clip (E)")
    ax[0].set_ylabel("share of true clips supported")
    ax[0].set_title("A. Power: is the clip conclusive?")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax[1].plot(calib.predicted, calib.observed, "o-", color="#1f4e79")
    for p, o, n in zip(calib.predicted, calib.observed, calib.n):
        ax[1].annotate(f"n={n}", (p, o), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax[1].set_xlabel("predicted power (held-out stream)")
    ax[1].set_ylabel("observed share supported")
    ax[1].set_title("B. Calibration on held-out streams")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "decision_power.png", dpi=160)


if __name__ == "__main__":
    main()
