"""Decision 2: is a clip conclusive? Predict, before listening, the chance that a true clip is supported.

Steps (supports both tables/nyc_passes.csv and multi-site tables/passes_v2.csv):
  1. Hearing model (course topic: logit). Compares log distance + speed vs log distance + aircraft class (C(cls)),
     with standard errors clustered by recording hour. Aircraft class decisively beats speed on both v1 and v2.
  2. Cluster effect (course topic: unobserved heterogeneity). Fits both day/stream-level and hour-level Gaussian
     random intercepts via Gauss-Hermite quadrature (DayLogit). LR test of tau = 0 (boundary: p-value halved).
  3. Expected audible aircraft in a clip, E = sum of P(heard) over the aircraft ADS-B puts within 5 km,
     using the hour-level random-intercept model fitted out-of-fold (leave-one-stream-out when >= 10 streams,
     leave-one-hour-out on smaller multi-site tables).
  4. Power curve: logit of "supported" on log(1 + E), checked out-of-fold by calibration and Brier score.
  5. Uncontaminated false support: each wrong clock is ranked strictly against the 23 other wrong clocks (no S_true).

Usage:
  python -m experiments.decision_power                                     # nyc_passes.csv -> out/decision_power.json
  python -m experiments.decision_power --table tables/passes_v2.csv --tag v2  # passes_v2.csv -> out/decision_power_v2.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.special import expit

from .decision_common import (
    N_WRONG,
    OUT_DIR,
    TABLE,
    DayLogit,
    clip_scores,
    hearing_design_matrix,
    load_passes,
    marginal_q,
)

CLIP_MINUTES = (5, 10, 15, 30)


def fit_hearing(df: pd.DataFrame) -> dict:
    """Compare speed vs aircraft-class logits, then fit stream-level and hour-level random intercepts."""
    cl_hr = {"groups": df["hour_id"]}
    m_spd = smf.logit("heard ~ log_d + v100", df).fit(disp=0, cov_type="cluster", cov_kwds=cl_hr)
    m_cls = smf.logit("heard ~ log_d + is_rotor + is_jet", df).fit(disp=0, cov_type="cluster", cov_kwds=cl_hr)
    m_both = smf.logit("heard ~ log_d + v100 + is_rotor + is_jet", df).fit(disp=0, cov_type="cluster", cov_kwds=cl_hr)
    lr_cls = 2.0 * (m_both.llf - m_spd.llf)
    lr_spd = 2.0 * (m_both.llf - m_cls.llf)

    X = hearing_design_matrix(df)
    start_b = m_cls.params.values
    rd_day = DayLogit(df.heard.to_numpy(float), X, df.day.to_numpy()).fit(start_params=np.r_[start_b, np.log(0.4)])
    rd_hr = DayLogit(df.heard.to_numpy(float), X, df.hour_id.to_numpy()).fit(start_params=np.r_[start_b, np.log(0.4)])

    tau_day = float(np.exp(rd_day.params[-1]))
    tau_hr = float(np.exp(rd_hr.params[-1]))
    lr_day = max(0.0, 2.0 * (rd_day.llf - m_cls.llf))
    lr_hr = max(0.0, 2.0 * (rd_hr.llf - m_cls.llf))
    lo_hr, hi_hr = np.exp(stats.norm.ppf([0.1, 0.9]) * tau_hr)
    names = ["Intercept", "log_d", "is_rotor", "is_jet"]
    return dict(
        n_passes=int(len(df)),
        n_days=int(df.day.nunique()),
        n_hours=int(df.hour_id.nunique()),
        heard_rate=round(float(df.heard.mean()), 4),
        logit_speed=dict(params=m_spd.params.round(3).to_dict(), llf=round(float(m_spd.llf), 2), aic=round(float(m_spd.aic), 2)),
        logit=dict(
            params=m_cls.params.round(3).to_dict(),
            se_clustered=m_cls.bse.round(3).to_dict(),
            odds_ratio=np.exp(m_cls.params).round(3).to_dict(),
            llf=round(float(m_cls.llf), 2),
            aic=round(float(m_cls.aic), 2),
        ),
        class_test=dict(
            lr_class_over_speed=round(float(lr_cls), 2),
            df=int(m_both.df_model - m_spd.df_model),
            p=float(stats.chi2.sf(lr_cls, m_both.df_model - m_spd.df_model)),
            lr_speed_over_class=round(float(lr_spd), 2),
            p_speed_over_class=float(stats.chi2.sf(lr_spd, 1)),
        ),
        day_effect=dict(
            params=dict(zip(names, np.round(rd_day.params[:-1], 3).tolist())),
            tau=round(tau_day, 3),
            llf=round(float(rd_day.llf), 2),
            aic=round(float(2 * len(rd_day.params) - 2 * rd_day.llf), 2),
            lr_vs_logit=round(float(lr_day), 2),
            p_boundary=float(0.5 * stats.chi2.sf(lr_day, 1)),
        ),
        hour_effect=dict(
            params=dict(zip(names, np.round(rd_hr.params[:-1], 3).tolist())),
            tau=round(tau_hr, 3),
            llf=round(float(rd_hr.llf), 2),
            aic=round(float(2 * len(rd_hr.params) - 2 * rd_hr.llf), 2),
            lr_vs_logit=round(float(lr_hr), 2),
            p_boundary=float(0.5 * stats.chi2.sf(lr_hr, 1)),
            odds_10th_90th_hour=[round(float(lo_hr), 2), round(float(hi_hr), 2)],
        ),
        _rd_params=rd_hr.params,
    )


def expected_audible(df: pd.DataFrame, cv_col: str = "stream") -> pd.Series:
    """Out-of-fold P(heard) from the hour-random-intercept logit (log_d + class) fitted without the fold."""
    q = pd.Series(np.nan, index=df.index)
    for g_id in df[cv_col].unique():
        tr, te = df[df[cv_col] != g_id], df[df[cv_col] == g_id]
        Xtr = hearing_design_matrix(tr)
        hr_tr = pd.factorize(tr.hour)[0]
        fit = DayLogit(tr.heard.to_numpy(float), Xtr, hr_tr).fit()
        b, tau = fit.params[:-1], float(np.exp(fit.params[-1]))
        q[te.index] = marginal_q(hearing_design_matrix(te) @ b, tau)
    return q


def power_curve(clips: pd.DataFrame, cv_col: str = "stream") -> tuple[pd.Series, dict]:
    """Logit of supported on log(1 + E), fitted out-of-fold; one curve across all clip lengths."""
    clips = clips.assign(logE=np.log1p(clips.E), y=clips.supported.astype(int))
    pred = pd.Series(np.nan, index=clips.index)
    for g_id in clips[cv_col].unique():
        tr, te = clips[clips[cv_col] != g_id], clips[clips[cv_col] == g_id]
        m = smf.logit("y ~ logE", tr).fit(disp=0)
        pred[te.index] = m.predict(te)
    full = smf.logit("y ~ logE", clips).fit(disp=0)
    return pred, dict(params=full.params.round(4).to_dict(), se=full.bse.round(4).to_dict())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, default=TABLE, help="Pass table CSV (default: tables/nyc_passes.csv)")
    ap.add_argument("--tag", type=str, default="", help="Optional suffix for output files (e.g. 'v2')")
    args = ap.parse_args()

    suf = f"_{args.tag}" if args.tag else ""
    OUT_DIR.mkdir(exist_ok=True)
    df = load_passes(args.table)
    cv_col = "stream" if df.stream.nunique() >= 10 else "hour"

    hear = fit_hearing(df)
    print(f"[{args.table.name} | cv={cv_col}] hearing logit ({hear['n_passes']} passes, {hear['n_hours']} hours, {hear['n_days']} streams):")
    print(f"  log_d + class params: {hear['logit']['params']} (AIC {hear['logit']['aic']} vs speed-only {hear['logit_speed']['aic']})")
    print(f"  class over speed LR {hear['class_test']['lr_class_over_speed']:.1f} (p={hear['class_test']['p']:.3g}) | "
          f"speed over class LR {hear['class_test']['lr_speed_over_class']:.2f} (p={hear['class_test']['p_speed_over_class']:.3g})")
    print(f"  hour random intercept tau={hear['hour_effect']['tau']}, LR={hear['hour_effect']['lr_vs_logit']:.1f} "
          f"(p={hear['hour_effect']['p_boundary']:.3g}), 10th-90th odds x{hear['hour_effect']['odds_10th_90th_hour']}")

    df["q"] = expected_audible(df, cv_col=cv_col)
    clips = []
    for L in CLIP_MINUTES:
        c = clip_scores(df, L)
        mid = df[(df.th_s >= 900) & (df.th_s < 2700)].copy()
        mid["clip"] = ((mid.th_s - 900) // (L * 60)).astype(int)
        E = mid.groupby(["hour", "clip"]).q.sum()
        c["E"] = c.set_index(["hour", "clip"]).index.map(E).fillna(0.0).to_numpy()
        clips.append(c)
    clips = pd.concat(clips, ignore_index=True)
    clips["power"], curve = power_curve(clips, cv_col=cv_col)
    clips.loc[clips.n == 0, "power"] = 0.0   # no aircraft within 5 km: the clip can never be supported
    base = clips.groupby("minutes").supported.transform("mean")

    by_len = {}
    for L, g in clips.groupby("minutes"):
        by_len[f"{L:g} min"] = dict(
            clips=int(len(g)),
            median_aircraft=float(g.n.median()),
            mean_E=round(float(g.E.mean()), 2),
            supported_true=round(float(g.supported.mean()), 3),
            false_support=round(float(g.false_supported.sum() / (N_WRONG * len(g))), 4),
            mean_power=round(float(g.power.mean()), 3),
            brier_power=round(float(np.mean((g.power - g.supported) ** 2)), 4),
            brier_length_only=round(float(np.mean((base[g.index] - g.supported) ** 2)), 4),
        )
    bins = pd.cut(clips.power, [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    calib = clips.groupby(bins, observed=True).agg(
        n=("supported", "size"), predicted=("power", "mean"), observed=("supported", "mean")
    ).round(3)
    e80 = float(np.expm1((np.log(0.8 / 0.2) - curve["params"]["Intercept"]) / curve["params"]["logE"]))

    res = dict(
        table=str(args.table),
        cv_unit=cv_col,
        hearing={k: v for k, v in hear.items() if not k.startswith("_")},
        power_curve=curve,
        E_for_80pct_power=round(e80, 2),
        by_clip_length=by_len,
        calibration=calib.reset_index().astype({"power": str}).to_dict("records"),
        false_support_all=round(float(clips.false_supported.sum() / (N_WRONG * len(clips))), 4),
    )
    (OUT_DIR / f"decision_power{suf}.json").write_text(json.dumps(res, indent=1))
    keep = ["minutes", "stream", "hour", "clip", "n", "E", "power", "supported", "false_supported", "rank_true", "zgap_true"]
    keep += [f"rank_w{k:02d}" for k in range(N_WRONG)]
    keep += [f"zgap_w{k:02d}" for k in range(N_WRONG)]
    clips[keep].to_csv(OUT_DIR / f"decision_clips{suf}.csv", index=False)

    for k, v in by_len.items():
        print(f"{k:>7}: true supported {v['supported_true']:.0%}, clean false supported {v['false_support']:.1%}, "
              f"mean power {v['mean_power']:.2f}, Brier {v['brier_power']} vs {v['brier_length_only']} (length only)")
    print(f"about {e80:.1f} expected audible aircraft give 80 % power")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    xs = np.linspace(0, max(15, clips.E.max()), 300)
    ax[0].plot(xs, expit(curve["params"]["Intercept"] + curve["params"]["logE"] * np.log1p(xs)), color="#1f4e79",
               label="fitted power curve")
    eb = pd.cut(clips.E, [0, 0.5, 1, 2, 3, 5, 8, 12, 20, 40, 200], include_lowest=True)
    gb = clips.groupby(eb, observed=True).agg(E=("E", "mean"), y=("supported", "mean"), n=("E", "size"))
    ax[0].scatter(gb.E, gb.y, s=16 + gb.n / 6, color="#e07b39", zorder=3, label="observed (binned clips)")
    ax[0].axhline(0.8, color="grey", lw=0.8, ls=":")
    ax[0].set_xlabel("expected audible aircraft in the clip (E)")
    ax[0].set_ylabel("share of true clips supported")
    ax[0].set_title(f"A. Power: is the clip conclusive? ({args.table.stem})")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax[1].plot(calib.predicted, calib.observed, "o-", color="#1f4e79")
    for p, o, n in zip(calib.predicted, calib.observed, calib.n):
        ax[1].annotate(f"n={n}", (p, o), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax[1].set_xlabel(f"predicted power (held-out {cv_col})")
    ax[1].set_ylabel("observed share supported")
    ax[1].set_title(f"B. Out-of-fold calibration ({cv_col})")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"decision_power{suf}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
