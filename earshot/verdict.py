"""Calibrated verdict for a search: is the winner's lead larger than wrong answers produce by chance?

All candidates except the winner (and its neighbours) are treated as wrong. The upper tail of their
scores is modelled as exponential with rate lam (fitted from the excesses of the top `n_tail` scores
over the n_tail-th). For an exponential tail, the gap between the two largest values is itself
exponential with rate lam, so the chance that a wrong winner leads the runner-up by at least `gap`
is p = exp(-lam * gap). Same idea as dopplertrack's verdict.
"""
from __future__ import annotations

import numpy as np


def tail_rate(null_scores, n_tail=20):
    s = np.sort(np.asarray(null_scores, float))[::-1]
    s = s[np.isfinite(s)]
    n = min(n_tail, len(s))
    if n < 5:
        return np.nan
    excess = s[: n - 1] - s[n - 1]
    m = excess.mean()
    return 1.0 / m if m > 0 else np.inf


def verdict(winner_score, null_scores, n_tail=20, located_p=0.05, ambiguous_p=0.5):
    """Return (label, p, gap, lam). null_scores must exclude the winner and its neighbours."""
    null = np.asarray(null_scores, float)
    null = null[np.isfinite(null)]
    if len(null) < 5:
        return "undetermined", np.nan, np.nan, np.nan
    gap = winner_score - null.max()
    lam = tail_rate(null, n_tail)
    p = float(np.exp(-lam * gap)) if gap > 0 else 1.0
    label = "located" if p < located_p else ("ambiguous" if p < ambiguous_p else "no match")
    return label, p, float(gap), float(lam)


# Width of the score peak around the truth (data_science 2.2: Seattle, mean over 8 directions): the score halves
# within ~250 m and ~5 s, so hypotheses further apart than that are counted as separate tries.
PEAK_R_M = 250.0
PEAK_T_S = 5.0


def n_hypotheses(half_km, window_s, peak_r_m=PEAK_R_M, peak_t_s=PEAK_T_S):
    """Effective number of distinct (place, start) hypotheses a search over a (2 half_km)^2 box and a start
    window of `window_s` seconds tries: box area / peak area x window / peak duration."""
    area = (2 * half_km * 1000.0) ** 2
    return max(area / (np.pi * peak_r_m ** 2), 1.0) * max(window_s / peak_t_s, 1.0)


def bound_verdict(winner_score, runner_up_score, n_hyp, located_p=0.05):
    """Verdict from the union bound on honest likelihood ratios.

    If each hypothesis' score is log LR with E[LR | wrong] = 1, Markov gives P(LR >= t | wrong) <= 1 / t, and
    over n_hyp hypotheses P(best wrong LR >= t) <= n_hyp / t, whatever their correlation. So
        p = min(1, n_hyp * exp(-score))
    bounds the chance that a wrong answer scores this high anywhere in the search. With a uniform prior over the
    hypotheses, the posterior that the winner is right is 1 / (1 + n_hyp exp(-score)) (approximately).
    located: p <= located_p and no distinct runner-up also passes (two places that both fit cannot be told apart);
    ambiguous: p < 1 (posterior above ~0.5) but not located; no match otherwise.
    Returns (label, p, posterior, threshold) with threshold = ln n_hyp + ln(1 / located_p)."""
    p = float(min(1.0, n_hyp * np.exp(-winner_score)))
    post = float(1.0 / (1.0 + n_hyp * np.exp(-winner_score)))
    p2 = float(min(1.0, n_hyp * np.exp(-runner_up_score))) if np.isfinite(runner_up_score) else 1.0
    thr = float(np.log(n_hyp) + np.log(1.0 / located_p))
    if p <= located_p and p2 > located_p:
        label = "located"
    elif p < 1.0:
        label = "ambiguous"
    else:
        label = "no match"
    return label, p, post, thr
