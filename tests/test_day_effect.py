"""Day-effect detection models (scripts/youtube_nyc_day_effect.py): the Gauss-Hermite likelihood matches a Monte Carlo
integral, and the random-intercept fit recovers tau on simulated nested passes (and finds ~0 without a day effect)."""
import sys
from pathlib import Path

import numpy as np
from scipy import special

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import youtube_nyc_day_effect as de  # noqa: E402


def _simulate(tau, days=40, per_day=60, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(days), per_day)
    X = np.c_[np.ones(len(g)), rng.normal(0, 0.5, len(g))]
    v = rng.normal(0, tau, days)[g]
    y = (rng.random(len(g)) < special.expit(X @ np.array([-0.8, -0.6]) + v)).astype(float)
    return y, X, g


def test_quadrature_matches_monte_carlo():
    y, X, g = _simulate(0.8, days=3, per_day=15, seed=1)
    m = de.RandomDayLogit(y, X, g)
    params = np.array([-0.8, -0.6, np.log(0.8)])
    rng = np.random.default_rng(2)
    v = rng.normal(0, 0.8, 200_000)
    eta = X @ params[:2]
    mc = []
    for s in range(3):
        k = g == s
        ll = de.bern_ll(y[k][None, :], eta[k][None, :] + v[:, None]).sum(1)
        mc.append(special.logsumexp(ll) - np.log(len(v)))
    assert np.allclose(m.stream_ll(params), mc, atol=0.02)


def test_recovers_tau():
    y, X, g = _simulate(1.0)
    r = de.fit(de.RandomDayLogit(y, X, g), np.array([0.0, 0.0, np.log(0.5)]))
    _, _, tau = r.model.split(r.params)
    assert 0.7 < tau < 1.4
    y0, X0, g0 = _simulate(0.0, seed=3)
    r0 = de.fit(de.RandomDayLogit(y0, X0, g0), np.array([0.0, 0.0, np.log(0.5)]))
    assert r0.model.split(r0.params)[2] < 0.3
