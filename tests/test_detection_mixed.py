"""Random day effect in the detection model (scripts/detection_mixed.py): the Gauss-Hermite likelihood recovers tau
on simulated days, and finds about 0 when days do not differ."""
import sys
from pathlib import Path

import numpy as np
from scipy import special

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import detection_mixed as dm  # noqa: E402


def _fit(tau, seed):
    rng = np.random.default_rng(seed)
    day = np.repeat([f"d{i}" for i in range(40)], 60)
    X = np.c_[np.ones(len(day)), rng.normal(0, 0.5, len(day))]
    v = rng.normal(0, tau, 40)[np.repeat(np.arange(40), 60)]
    y = (rng.random(len(day)) < special.expit(X @ np.array([-0.8, -0.6]) + v)).astype(float)
    m = dm.DayLogit(y, X, day, np.repeat("nyc", len(day)))
    # the a2o variance has no data here: hold it fixed by fitting the nyc one only
    f = lambda p: -m.loglike(np.r_[p, 0.0])  # noqa: E731
    from scipy.optimize import minimize
    r = minimize(f, np.array([0.0, 0.0, np.log(0.5)]), method="BFGS")
    return np.exp(r.x[2])


def test_recovers_tau():
    assert 0.7 < _fit(1.0, 0) < 1.4


def test_no_day_effect():
    assert _fit(0.0, 1) < 0.3
