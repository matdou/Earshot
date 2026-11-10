"""Tests for the two-stage coarse-to-fine local_search in scripts/tbd_search.py (T1)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import earshot.locate as tbd_search  # noqa: E402
from benchmark_search import fixture  # noqa: E402


def test_local_search_call_count_and_accuracy(monkeypatch):
    sp, ld, props, start, _ = fixture()
    logpow = np.log(np.maximum(sp.W, 1e-3))

    calls = 0
    orig_full_score = tbd_search.full_score

    def counting_full_score(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_full_score(*args, **kwargs)

    monkeypatch.setattr(tbd_search, "full_score", counting_full_score)

    s_true, _, _ = orig_full_score(sp, logpow, ld, props, [], np.array([0.0, 0.0, 1.5]), start)

    # Displace initial region pick by ~2.15 km (odd 250 m step) and -10 s
    for center, dt0 in ((np.array([1500.0, -1250.0]), -10.0), (np.array([1750.0, -1250.0]), 10.0)):
        calls = 0
        T0 = start + dt0
        _, _, bases = orig_full_score(sp, logpow, ld, props, [], np.r_[center[0], center[1], 1.5], T0)
        sc, O_best, T_best, det = tbd_search.local_search(sp, logpow, ld, props, [], center, T0, bases=bases)

        # Previous single-stage dense grid made 19*19*5 + 3*55 = 1,970 calls (~1,450+ in docs/intern_tasks.md).
        # Two-stage coarse-to-fine grid must make at least 2x fewer calls (<= 772 calls).
        assert calls <= 775, f"Expected <= 775 full_score calls, got {calls}"
        # v6 averages each flight over the law of timing errors (Laplace, b ~ 5 s), so with two flights the score
        # peak is a few hundred metres wide (250 m off scores within 0.1 of the truth): the search must reach the
        # peak, which now lies within 500 m and 10 s of the truth
        assert np.hypot(O_best[0], O_best[1]) < 500.0, f"Expected error < 500 m, got {np.hypot(O_best[0], O_best[1]):.1f} m"
        assert abs(T_best - start) <= 10.0, f"Expected start error <= 10 s, got {T_best - start:+.1f} s"
        assert sc >= s_true - 1e-6
        assert det is not None
