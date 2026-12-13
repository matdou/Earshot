"""Decision 1: support, contradict or escalate a claim, with a confidence score (course: likelihood, Bayes, decisions).

Every clip gets a Bayesian posterior confidence score, P(claim true | evidence), computed out-of-fold from an ordered
logit over 6 evidence tiers combining clock rank and z-score separation above the 24 controls:
  1st (Z >= 4) | 1st (Z < 4) | 2nd | 3rd-5th | 6th-12th | 13th+

  P(tier | true claim, E): ordered logit on log(1 + E), fitted on true clocks;
  P(tier | false claim, E): ordered logit on log(1 + E), fitted on UNCONTAMINATED wrong clocks (no S_true leakage);
  likelihood ratio LR = P(tier | true, E) / P(tier | false, E)
  confidence = P(true | tier, E) = prior LR / (prior LR + 1 - prior)

Symmetric Bayes-optimal cost rule (under COST_FALSE_SUPPORT = 20, COST_FALSE_CONTRADICT = 10, COST_ESCALATE = 1):
  - Support    if COST_FALSE_SUPPORT * (1 - confidence) < COST_ESCALATE   (confidence > 0.95)
  - Contradict if COST_FALSE_CONTRADICT * confidence    < COST_ESCALATE   (confidence < 0.10)
  - Escalate   otherwise (including all empty clips with n = 0).

For comparison we also report: (a) raw rank-1 support (showing why unguarded 4% false support loses money at C_FS=20),
and (b) the simpler power-only rule.

Usage:
  python -m experiments.decision_rule             # uses out/decision_clips.csv -> out/decision_rule.json
  python -m experiments.decision_rule --tag v2    # uses out/decision_clips_v2.csv -> out/decision_rule_v2.json
"""
from __future__ import annotations

import argparse
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel

from .decision_common import N_WRONG, OUT_DIR, posterior_true

# Cost assumptions (in units of one analyst review).
PRIOR_TRUE = 0.5               # share of claims that are true before looking at the clip
COST_FALSE_SUPPORT = 20.0      # publishing a fake: the worst error
COST_FALSE_CONTRADICT = 10.0   # calling a true clip fake
COST_ESCALATE = 1.0            # an analyst checks the clip by hand

RANK_BINS = [0, 1, 2, 5, 12, 25]          # -> 1 | 2 | 3-5 | 6-12 | 13-25 (legacy 5-bin rank helper)
Z_CLEAR_THR = 4.0                          # separates clear 1st-place winners from marginal 1st-place flukes
BIN_LABELS = ["1st (Z>=4)", "1st (Z<4)", "2nd", "3rd-5th", "6th-12th", "13th+"]


def rank_bin(rank) -> np.ndarray:
    """5-tier rank binning: 1 | 2 | 3-5 | 6-12 | 13-25."""
    return np.digitize(np.asarray(rank), RANK_BINS[1:-1], right=True)


def evidence_bin(rank, zgap, z_thr: float = Z_CLEAR_THR) -> np.ndarray:
    """6-tier evidence binning combining rank and z-score margin over the 24 controls."""
    r = np.asarray(rank)
    z = np.asarray(zgap)
    b = np.full(r.shape, 5, dtype=int)
    b[r <= 12] = 4
    b[r <= 5] = 3
    b[r == 2] = 2
    b[(r == 1) & (z < z_thr)] = 1
    b[(r == 1) & (z >= z_thr)] = 0
    return b


def _ordered_probs(train_x, train_bin, test_x) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = OrderedModel(pd.Series(train_bin), pd.DataFrame({"logE": train_x}), distr="logit")
        res = m.fit(method="bfgs", disp=0, maxiter=500)
        return res.model.predict(res.params, exog=pd.DataFrame({"logE": test_x}))


def confidence_scores(clips: pd.DataFrame, prior: float, cv_col: str = "stream") -> tuple[np.ndarray, np.ndarray]:
    """P(true | evidence tier, E) for the true clock (n_clips,) and each uncontaminated wrong clock (n_clips, 24)."""
    logE = np.log1p(clips.E.to_numpy())
    b_true = evidence_bin(clips.rank_true, clips.zgap_true)
    b_false = evidence_bin(
        clips[[f"rank_w{k:02d}" for k in range(N_WRONG)]].to_numpy(),
        clips[[f"zgap_w{k:02d}" for k in range(N_WRONG)]].to_numpy(),
    )
    conf_true = np.full(len(clips), np.nan)
    conf_false = np.full((len(clips), N_WRONG), np.nan)
    for g_id in clips[cv_col].unique():
        tr, te = (clips[cv_col] != g_id).to_numpy(), (clips[cv_col] == g_id).to_numpy()
        p_t = _ordered_probs(logE[tr], b_true[tr], logE[te])                               # clip x bin
        p_f = _ordered_probs(np.repeat(logE[tr], N_WRONG), b_false[tr].ravel(), logE[te])
        lr_true = p_t[np.arange(te.sum()), b_true[te]] / np.maximum(p_f[np.arange(te.sum()), b_true[te]], 1e-9)
        conf_true[te] = prior * lr_true / (prior * lr_true + 1 - prior)
        bf = b_false[te]
        rows = np.arange(te.sum())[:, None]
        lr_f = p_t[rows, bf] / np.maximum(p_f[rows, bf], 1e-9)
        conf_false[te] = prior * lr_f / (prior * lr_f + 1 - prior)
    # Empty clips (n == 0) carry zero evidence -> posterior equals prior (always escalate).
    empty = clips.n.to_numpy() == 0
    conf_true[empty] = prior
    conf_false[empty] = prior
    return conf_true, conf_false


def verdicts(supported, conf, c_fc=COST_FALSE_CONTRADICT, c_e=COST_ESCALATE) -> np.ndarray:
    """Legacy asymmetric verdict rule: 0 = support (forced by rank==1), 1 = contradict, 2 = escalate."""
    return np.where(supported, 0, np.where(c_fc * conf < c_e, 1, 2))


def bayes_verdicts(conf, c_fs=COST_FALSE_SUPPORT, c_fc=COST_FALSE_CONTRADICT, c_e=COST_ESCALATE) -> np.ndarray:
    """Symmetric Bayes-optimal rule: 0 = support (c_fs*(1-conf) < c_e), 1 = contradict (c_fc*conf < c_e), 2 = escalate."""
    return np.where(c_fs * (1.0 - conf) < c_e, 0, np.where(c_fc * conf < c_e, 1, 2))


def shares(v_true: np.ndarray, v_false: np.ndarray) -> dict:
    names = ["support", "contradict", "escalate"]
    return {
        "true claim": {n: round(float(np.mean(v_true == i)), 3) for i, n in enumerate(names)},
        "false claim": {n: round(float(np.mean(v_false == i)), 3) for i, n in enumerate(names)},
    }


def expected_cost(o: dict, prior: float) -> float:
    t, f = o["true claim"], o["false claim"]
    return round(
        prior * (COST_FALSE_CONTRADICT * t["contradict"] + COST_ESCALATE * t["escalate"])
        + (1 - prior) * (COST_FALSE_SUPPORT * f["support"] + COST_ESCALATE * f["escalate"]),
        3,
    )


def power_only_threshold(prior, false_support, c_fc, c_e) -> float:
    grid = np.linspace(0, 1, 100001)
    ok = c_fc * posterior_true(grid, prior, false_support) < c_e
    return float(grid[ok][0]) if ok.any() else 1.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", type=str, default="", help="Optional suffix matching decision_power.py (e.g. 'v2')")
    args = ap.parse_args()

    suf = f"_{args.tag}" if args.tag else ""
    clips = pd.read_csv(OUT_DIR / f"decision_clips{suf}.csv")
    cv_col = "stream" if clips.stream.nunique() >= 10 else "hour"
    ranks_w = clips[[f"rank_w{k:02d}" for k in range(N_WRONG)]].to_numpy()
    nonempty = clips.n.to_numpy() > 0
    sup_true_raw = nonempty & (clips.rank_true.to_numpy() == 1)
    sup_false_raw = nonempty[:, None] & (ranks_w == 1)
    fs_raw = float(sup_false_raw.mean())

    conf_true, conf_false = confidence_scores(clips, PRIOR_TRUE, cv_col=cv_col)
    # 1. Symmetric Bayes-optimal rule (applies cost ratio to BOTH Support and Contradict)
    v_true = bayes_verdicts(conf_true)
    v_false = bayes_verdicts(conf_false)
    # 2. Unguarded rank-1 support + confidence contradict (shows why 4% false support loses money at C_FS=20)
    r_true = verdicts(sup_true_raw, conf_true)
    r_false = verdicts(sup_false_raw, conf_false)
    # 3. Baseline: power only
    thr = power_only_threshold(PRIOR_TRUE, fs_raw, COST_FALSE_CONTRADICT, COST_ESCALATE)
    hi = clips.power.to_numpy() >= thr
    b_true = np.where(sup_true_raw, 0, np.where(hi, 1, 2))
    b_false = np.where(sup_false_raw, 0, np.where(hi[:, None], 1, 2))

    by_len = {}
    for L in sorted(clips.minutes.unique()):
        m = (clips.minutes == L).to_numpy()
        sym = shares(v_true[m], v_false[m])
        raw = shares(r_true[m], r_false[m])
        old = shares(b_true[m], b_false[m])
        for o in (sym, raw, old):
            o["expected_cost_per_claim"] = expected_cost(o, PRIOR_TRUE)
        by_len[f"{L:g} min"] = {"bayes_symmetric": sym, "rank1_unguarded": raw, "power_only": old}
        for name, o in [("bayes (sym)", sym), ("rank1 raw", raw), ("power only", old)]:
            t, f = o["true claim"], o["false claim"]
            print(f"{L:>4g} min {name:>11} | true: sup {t['support']:.0%}, con {t['contradict']:.1%}, "
                  f"esc {t['escalate']:.0%} | false: sup {f['support']:.1%}, con {f['contradict']:.0%}, "
                  f"esc {f['escalate']:.0%} | cost {o['expected_cost_per_claim']:.3f}")

    # Mean confidence by evidence tier (30-min clips)
    m30 = (clips.minutes == clips.minutes.max()).to_numpy()
    bt = evidence_bin(clips.rank_true, clips.zgap_true)
    by_rank = {
        BIN_LABELS[b]: round(float(np.mean(conf_true[m30 & (bt == b)])), 3)
        for b in range(len(BIN_LABELS)) if np.any(m30 & (bt == b))
    }

    scores = clips[["minutes", "stream", "hour", "clip", "n", "E", "power", "rank_true", "zgap_true"]].copy()
    scores["confidence"] = conf_true.round(4)
    scores["verdict"] = pd.Series(v_true).map({0: "support", 1: "contradict", 2: "escalate"}).to_numpy()
    scores.to_csv(OUT_DIR / f"decision_scores{suf}.csv", index=False)
    res = dict(
        cv_unit=cv_col,
        assumptions=dict(
            prior_true=PRIOR_TRUE,
            cost_false_support=COST_FALSE_SUPPORT,
            cost_false_contradict=COST_FALSE_CONTRADICT,
            cost_escalate=COST_ESCALATE,
            z_clear_threshold=Z_CLEAR_THR,
        ),
        false_support_raw_rank1=round(fs_raw, 4),
        support_if_confidence_above=round(1.0 - COST_ESCALATE / COST_FALSE_SUPPORT, 3),
        contradict_if_confidence_below=round(COST_ESCALATE / COST_FALSE_CONTRADICT, 3),
        power_only_threshold=round(thr, 3),
        by_clip_length=by_len,
        mean_confidence_by_tier_30min=by_rank,
    )
    (OUT_DIR / f"decision_rule{suf}.json").write_text(json.dumps(res, indent=1))
    print("mean confidence of true clips by tier (30 min):", by_rank)

    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.2))
    lens = list(by_len)
    for i, (who, col) in enumerate([("true claim", "#1f4e79"), ("false claim", "#b23b3b")]):
        bottom = np.zeros(len(lens))
        for verdict, alpha in [("support", 1.0), ("contradict", 0.55), ("escalate", 0.2)]:
            vals = np.array([by_len[L]["bayes_symmetric"][who][verdict] for L in lens])
            ax[0].bar(np.arange(len(lens)) + (i - 0.5) * 0.38, vals, 0.36, bottom=bottom, color=col, alpha=alpha,
                      label=f"{who}: {verdict}")
            bottom += vals
    ax[0].set_xticks(range(len(lens)), lens)
    ax[0].set_ylabel("share of claims")
    ax[0].set_title("A. Verdicts (symmetric Bayes rule)")
    ax[0].legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))

    x = np.arange(len(lens))
    ax[1].axhline(1.0, color="grey", ls=":", lw=1.0, label="escalate everything (1.00)")
    for name, key, col in [
        ("power only (raw rank-1)", "power_only", "#9e9e9e"),
        ("rank-1 unguarded", "rank1_unguarded", "#e07b39"),
        ("symmetric Bayes (Z>=4)", "bayes_symmetric", "#1f4e79"),
    ]:
        ax[1].plot(x, [by_len[L][key]["expected_cost_per_claim"] for L in lens], "o-", color=col, lw=2.0, label=name)
    ax[1].set_xticks(x, lens)
    ax[1].set_ylabel("expected cost per claim")
    ax[1].set_title("B. Expected cost (uncontaminated null)")
    ax[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"decision_rule{suf}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
