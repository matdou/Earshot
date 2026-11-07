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
