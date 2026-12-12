"""Checks for the decision scripts on simulated data (run: python -m pytest -q tests/test_decision.py)."""
import numpy as np
import pandas as pd

from experiments.decision_common import N_WRONG, DayLogit, clip_scores, posterior_true
from experiments.decision_rule import power_only_threshold, rank_bin


def _simulate(tau: float, n_days: int = 40, n_per_day: int = 150, seed: int = 0):
    rng = np.random.default_rng(seed)
    day = np.repeat(np.arange(n_days), n_per_day)
    x = rng.normal(size=day.size)
    u = rng.normal(scale=tau, size=n_days)[day]
    y = (rng.random(day.size) < 1 / (1 + np.exp(-(-0.5 + 1.0 * x + u)))).astype(float)
    return y, np.column_stack([np.ones(day.size), x]), day


def test_day_logit_recovers_tau():
    y, X, day = _simulate(tau=1.0)
    tau = float(np.exp(DayLogit(y, X, day).fit().params[-1]))
    assert 0.7 < tau < 1.4


def test_day_logit_finds_no_effect():
    y, X, day = _simulate(tau=0.0, seed=1)
    assert float(np.exp(DayLogit(y, X, day).fit().params[-1])) < 0.3


def test_posterior_and_threshold():
    p = posterior_true(np.array([0.0, 0.5, 0.95]), prior=0.5, false_support=0.04)
    assert p[0] > p[1] > p[2]                      # more power, less likely true when not supported
    assert np.isclose(p[0], 0.5 / (0.5 + 0.5 * 0.96))
    assert power_only_threshold(0.5, 0.04, 10, 1) > power_only_threshold(0.5, 0.04, 2, 1)   # dearer mistakes, higher bar


def test_clip_rule_supports_only_a_clear_winner():
    rows = []
    for h, z_true in [("a_h0", 9.0), ("b_h0", 0.5)]:
        r = dict(stream=h[0], hour=h, hex="x", th_s=1000.0, z=z_true)
        r.update({f"z_w{j:02d}": 1.0 for j in range(N_WRONG)})
        rows.append(r)
    c = clip_scores(pd.DataFrame(rows), 30)
    assert c.set_index("hour").supported.to_dict() == {"a_h0": True, "b_h0": False}
    assert (c.false_supported == 0).all()


def test_rank_bins():
    assert rank_bin([1, 2, 3, 5, 6, 12, 13, 25]).tolist() == [0, 1, 2, 2, 3, 3, 4, 4]
