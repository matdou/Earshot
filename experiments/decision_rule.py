"""Decision 1: support, contradict or escalate a claim, with a confidence score (course: likelihood, Bayes, decisions).

Support is unchanged from the progress report: the claimed clock must beat all 24 wrong clocks (false support
<= 4 %). New: every clip also gets a confidence score, P(claim true | evidence), used to choose between contradict
and escalate when it is not supported.

The evidence is the RANK of the claimed clock among the 25 clocks (1 = best) together with E, the expected number of
audible aircraft in the clip (decision_power.py). A claimed clock that comes 2nd almost won; one that comes 15th
with many aircraft expected is suspicious. Ranks are grouped in bins 1 | 2 | 3-5 | 6-12 | 13-25.

  P(rank bin | true claim, E): ordered logit on log(1 + E), fitted on true clocks;
  P(rank bin | false claim, E): ordered logit on log(1 + E), fitted on wrong clocks taken as claims;
  both fitted leave-one-stream-out, so no clip is scored with a model that saw it.

  likelihood ratio LR = P(bin | true, E) / P(bin | false, E)
  confidence = P(true | bin, E) = prior LR / (prior LR + 1 - prior)

Decision for a clip that is not supported: contradict if COST_FALSE_CONTRADICT * confidence < COST_ESCALATE,
otherwise escalate. The prior and the costs are assumptions, set below; change them and rerun. For comparison we
also report the simpler rule that only uses the power (contradict if power >= a cost-based threshold).

Usage: python -m experiments.decision_rule   (after decision_power.py; writes out/decision_rule.json,
out/decision_scores.csv and out/decision_rule.png)
"""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel

from .decision_common import N_WRONG, OUT_DIR, posterior_true

# Assumptions, to discuss as a team (in units of one analyst review).
PRIOR_TRUE = 0.5               # share of claims that are true before looking at the clip
COST_FALSE_SUPPORT = 20.0      # publishing a fake: the worst error (kept below 4 % by the support test)
COST_FALSE_CONTRADICT = 10.0   # calling a true clip fake
COST_ESCALATE = 1.0            # an analyst checks the clip by hand

RANK_BINS = [0, 1, 2, 5, 12, 25]          # -> 1 | 2 | 3-5 | 6-12 | 13-25
BIN_LABELS = ["1st", "2nd", "3rd-5th", "6th-12th", "13th-25th"]


def rank_bin(rank) -> np.ndarray:
    return np.digitize(np.asarray(rank), RANK_BINS[1:-1], right=True)


def _ordered_probs(train_x, train_bin, test_x) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = OrderedModel(pd.Series(train_bin), pd.DataFrame({"logE": train_x}), distr="logit")
        res = m.fit(method="bfgs", disp=0, maxiter=500)
        return res.model.predict(res.params, exog=pd.DataFrame({"logE": test_x}))


def confidence_scores(clips: pd.DataFrame, prior: float) -> tuple[np.ndarray, np.ndarray]:
    """P(true | rank bin, E) for the true clock (n_clips,) and for each wrong clock taken as a claim (n_clips, 24)."""
    logE = np.log1p(clips.E.to_numpy())
    b_true = rank_bin(clips.rank_true)
    b_false = rank_bin(clips[[f"rank_w{k:02d}" for k in range(N_WRONG)]].to_numpy())
    conf_true = np.full(len(clips), np.nan)
    conf_false = np.full((len(clips), N_WRONG), np.nan)
    for s in clips.stream.unique():
        tr, te = (clips.stream != s).to_numpy(), (clips.stream == s).to_numpy()
        p_t = _ordered_probs(logE[tr], b_true[tr], logE[te])                               # clip x bin
        p_f = _ordered_probs(np.repeat(logE[tr], N_WRONG), b_false[tr].ravel(), logE[te])
        lr_true = p_t[np.arange(te.sum()), b_true[te]] / p_f[np.arange(te.sum()), b_true[te]]
        conf_true[te] = prior * lr_true / (prior * lr_true + 1 - prior)
        bf = b_false[te]
        rows = np.arange(te.sum())[:, None]
        lr_f = p_t[rows, bf] / p_f[rows, bf]
        conf_false[te] = prior * lr_f / (prior * lr_f + 1 - prior)
    return conf_true, conf_false


def verdicts(supported, conf, c_fc=COST_FALSE_CONTRADICT, c_e=COST_ESCALATE) -> np.ndarray:
    """0 = support, 1 = contradict, 2 = escalate."""
    return np.where(supported, 0, np.where(c_fc * conf < c_e, 1, 2))


def shares(v_true: np.ndarray, v_false: np.ndarray) -> dict:
    names = ["support", "contradict", "escalate"]
    return {"true claim": {n: round(float(np.mean(v_true == i)), 3) for i, n in enumerate(names)},
            "false claim": {n: round(float(np.mean(v_false == i)), 3) for i, n in enumerate(names)}}


def expected_cost(o: dict, prior: float) -> float:
    t, f = o["true claim"], o["false claim"]
    return round(prior * (COST_FALSE_CONTRADICT * t["contradict"] + COST_ESCALATE * t["escalate"])
                 + (1 - prior) * (COST_FALSE_SUPPORT * f["support"] + COST_ESCALATE * f["escalate"]), 3)


def power_only_threshold(prior, false_support, c_fc, c_e) -> float:
    grid = np.linspace(0, 1, 100001)
    ok = c_fc * posterior_true(grid, prior, false_support) < c_e
    return float(grid[ok][0]) if ok.any() else 1.0


def main() -> None:
    clips = pd.read_csv(OUT_DIR / "decision_clips.csv")
    ranks_w = clips[[f"rank_w{k:02d}" for k in range(N_WRONG)]].to_numpy()
    sup_true = clips.rank_true.to_numpy() == 1
    sup_false = ranks_w == 1
    fs = float(sup_false.mean())

    conf_true, conf_false = confidence_scores(clips, PRIOR_TRUE)
    v_true = verdicts(sup_true, conf_true)
    v_false = verdicts(sup_false, conf_false)
    # Baseline: power only.
    thr = power_only_threshold(PRIOR_TRUE, fs, COST_FALSE_CONTRADICT, COST_ESCALATE)
    hi = clips.power.to_numpy() >= thr
    b_true = np.where(sup_true, 0, np.where(hi, 1, 2))
    b_false = np.where(sup_false, 0, np.where(hi[:, None], 1, 2))

    by_len, rows = {}, []
    for L in sorted(clips.minutes.unique()):
        m = (clips.minutes == L).to_numpy()
        new, old = shares(v_true[m], v_false[m]), shares(b_true[m], b_false[m])
        new["expected_cost_per_claim"], old["expected_cost_per_claim"] = expected_cost(new, PRIOR_TRUE), expected_cost(old, PRIOR_TRUE)
        by_len[f"{L:g} min"] = {"rank_and_power": new, "power_only": old}
        for name, o in [("rank + power", new), ("power only", old)]:
            t, f = o["true claim"], o["false claim"]
            print(f"{L:>4g} min {name:>12} | true: support {t['support']:.0%}, contradict {t['contradict']:.1%}, "
                  f"escalate {t['escalate']:.0%} | false: support {f['support']:.1%}, contradict {f['contradict']:.0%}, "
                  f"escalate {f['escalate']:.0%} | cost {o['expected_cost_per_claim']}")

    # What the confidence score says, rank by rank (30-minute clips, average over clips).
    m30 = (clips.minutes == clips.minutes.max()).to_numpy()
    bt = rank_bin(clips.rank_true)
    by_rank = {BIN_LABELS[b]: round(float(np.mean(conf_true[m30 & (bt == b)])), 3)
               for b in range(len(BIN_LABELS)) if np.any(m30 & (bt == b))}

    scores = clips[["minutes", "stream", "hour", "clip", "n", "E", "power", "rank_true"]].copy()
    scores["confidence"] = conf_true.round(4)
    scores["verdict"] = pd.Series(v_true).map({0: "support", 1: "contradict", 2: "escalate"}).to_numpy()
    scores.to_csv(OUT_DIR / "decision_scores.csv", index=False)
    res = dict(assumptions=dict(prior_true=PRIOR_TRUE, cost_false_support=COST_FALSE_SUPPORT,
                                cost_false_contradict=COST_FALSE_CONTRADICT, cost_escalate=COST_ESCALATE),
               false_support=round(fs, 4), contradict_if_confidence_below=round(COST_ESCALATE / COST_FALSE_CONTRADICT, 3),
               power_only_threshold=round(thr, 3), by_clip_length=by_len,
               mean_confidence_by_rank_30min=by_rank)
    (OUT_DIR / "decision_rule.json").write_text(json.dumps(res, indent=1))
    print("mean confidence of true clips by rank (30 min):", by_rank)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    lens = list(by_len)
    for i, (who, col) in enumerate([("true claim", "#1f4e79"), ("false claim", "#b23b3b")]):
        bottom = np.zeros(len(lens))
        for verdict, alpha in [("support", 1.0), ("contradict", 0.55), ("escalate", 0.2)]:
            vals = np.array([by_len[L]["rank_and_power"][who][verdict] for L in lens])
            ax[0].bar(np.arange(len(lens)) + (i - 0.5) * 0.38, vals, 0.36, bottom=bottom, color=col, alpha=alpha,
                      label=f"{who}: {verdict}")
            bottom += vals
    ax[0].set_xticks(range(len(lens)), lens)
    ax[0].set_ylabel("share of claims")
    ax[0].set_title("A. Verdicts with the confidence score")
    ax[0].legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    x = np.arange(len(lens))
    for name, key, col in [("power only", "power_only", "#9e9e9e"), ("rank + power", "rank_and_power", "#1f4e79")]:
        ax[1].plot(x, [by_len[L][key]["false claim"]["contradict"] for L in lens], "o-", color=col,
                   label=f"{name}: fakes contradicted")
        ax[1].plot(x, [by_len[L][key]["true claim"]["contradict"] for L in lens], "s--", color=col,
                   label=f"{name}: true clips wrongly contradicted")
    ax[1].set_xticks(x, lens)
    ax[1].set_ylabel("share of claims")
    ax[1].set_title("B. Using the rank, not just supported / not")
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "decision_rule.png", dpi=160)


if __name__ == "__main__":
    main()
