"""The activity similarity ignores frequency and background noise."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import simulate_compare as sc  # noqa: E402


def test_same_times_other_frequencies_match_and_other_times_do_not():
    rng = np.random.default_rng(0)
    nf, nt = 200, 600
    base = lambda: rng.uniform(0, 8, (nf, nt))  # noqa: E731  background below LINE_DB
    a, b, c = base(), base(), base()
    a[50:60, 100:160] = 20  # a line at 100-160 s
    b[120:130, 100:160] = 20  # same time, another frequency
    c[50:60, 400:460] = 20  # same frequency, other time
    assert sc.similarity(a, b, 1.0)[0] > 0.8
    assert sc.similarity(a, c, 1.0)[0] < 0.2
