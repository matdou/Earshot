import numpy as np

from earshot.verdict import tail_rate, verdict


def test_tail_rate_recovers_exponential_rate():
    rng = np.random.default_rng(0)
    x = rng.exponential(scale=4.0, size=5000)  # rate 0.25
    assert abs(tail_rate(x, n_tail=200) - 0.25) < 0.05


def test_clear_winner_is_located_and_tie_is_not():
    rng = np.random.default_rng(1)
    null = 100 + rng.exponential(scale=3.0, size=200)
    assert verdict(null.max() + 30.0, null)[0] == "located"
    assert verdict(null.max() + 0.1, null)[0] != "located"
    assert verdict(null.max() - 5.0, null)[0] == "no match"
