"""Likelihood ratios of the search score, with every probability measured (v6).

The score of a hypothesis H = (place O, start T) is log P(audio evidence | H) / P(audio evidence | H0), where H0
says the audio is unrelated to the traffic. For the union bound in earshot.verdict to hold, each term must be an
honest likelihood ratio: E[LR | H0] = 1, so nothing here is a hand-set reward or penalty.

Props (tonal evidence): each aircraft within 9 km is tested once (spatial contrast z > Z_FOUND = found).
  found:     log(p_prop(r) / p_chance)        not found:  log((1 - p_prop(r)) / (1 - p_chance))
  p_prop(r) = P(found | right place, slant range r), fitted (scripts/fit_likelihoods.py); p_chance =
  P(found | wrong place) at random wrong places (T8, upper 95 % limit).

Jets (loudness peaks): the recording's peak times are a point process. H0: homogeneous Poisson at the rate the
recording itself shows (n / dur). H: background Poisson (rate fitted, profile likelihood) plus, for each jet,
one peak with probability p_jet(r) at its heard closest approach, timing error Normal(0, sigma_t). The log
likelihood ratio of the two point processes counts both missing peaks (a predicted jet with no peak costs about
p_jet) and unexplained peaks (they force a background rate, each costs log(lambda_b / lambda_0)), in one formula.
"""
from __future__ import annotations

import json
import os

import numpy as np

_FIT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "likelihood_fit",
                    "params.json")
# fallback until scripts/fit_likelihoods.py has run (values of the first fit are written to params.json)
DEFAULT = dict(jet=dict(sigma_t_s=5.0, a=1.0, b=-3.0), prop=dict(a=1.0, b=-2.0, p_chance=0.00211))


def load_params(path=_FIT):
    if os.path.exists(path):
        return json.load(open(path))
    return DEFAULT


P = load_params()
SIGMA_T = float(P["jet"]["sigma_t_s"])
P_CHANCE_PROP = float(P["prop"]["p_chance"])


def _logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def p_jet(r):
    """P(a jet at slant range r makes a loudness peak at its heard closest approach)."""
    p = _logistic(P["jet"]["a"] + P["jet"]["b"] * np.log(np.maximum(r, 50.0) / 1000.0))
    return np.minimum(p, P["jet"].get("p_max", 0.95))


def p_prop(r):
    """P(spatial contrast z > Z_FOUND | right place, slant range r)."""
    p = _logistic(P["prop"]["a"] + P["prop"]["b"] * np.log(np.maximum(r, 50.0) / 1000.0))
    return np.minimum(p, P["prop"].get("p_max", 0.95))


def jet_range(p_min=0.05):
    """Slant range beyond which p_jet < p_min (jets farther away are left out of the score)."""
    a, b = P["jet"]["a"], P["jet"]["b"]
    if b >= 0:
        return 10000.0
    return float(1000.0 * np.exp((np.log(p_min / (1 - p_min)) - a) / b))


JET_R = min(jet_range(), 10000.0)


def _phi(x):
    from scipy.special import ndtr
    return ndtr(x)


def jet_llr(peaks, dur, h, p, sigma=None):
    """Point-process log likelihood ratio of the peak times `peaks` (s, in [0, dur]) for predicted jet arrivals
    at times h with detection probabilities p, against a homogeneous Poisson process. Returns (llr, explained)
    with `explained` = expected number of peaks attributed to the jets."""
    sigma = SIGMA_T if sigma is None else sigma
    peaks = np.asarray(peaks, float)
    h, p = np.asarray(h, float), np.asarray(p, float)
    n = len(peaks)
    mass = p * (_phi((dur - h) / sigma) - _phi(-h / sigma)) if len(h) else np.zeros(0)  # expected jet peaks inside
    if n == 0:
        return -float(mass.sum()), 0.0
    lam0 = n / dur
    if len(h):
        g = np.exp(-0.5 * ((peaks[:, None] - h[None, :]) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
        a = (g * p[None, :]).sum(1)  # jet intensity at each peak
    else:
        a = np.zeros(n)
    # profile the background rate: maximise sum log(lb + a_i) - lb * dur over lb >= 0
    if np.all(a > 1e-12) and np.sum(1.0 / a) <= dur:
        lb = 0.0
    else:
        lo, hi = 0.0, n / dur + 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if np.sum(1.0 / (mid + a)) > dur:
                lo = mid
            else:
                hi = mid
        lb = 0.5 * (lo + hi)
    ll1 = float(np.sum(np.log(np.maximum(lb + a, 1e-300)))) - lb * dur - float(mass.sum())
    ll0 = n * np.log(lam0) - n
    explained = float(np.sum(a / np.maximum(lb + a, 1e-300)))
    return ll1 - ll0, explained


def prop_llr(found, r, p_chance=None):
    """Sum over tested aircraft of the found / not-found log likelihood ratio."""
    pc = P_CHANCE_PROP if p_chance is None else p_chance
    ph = np.clip(p_prop(np.asarray(r, float)), 1e-6, 1 - 1e-6)
    f = np.asarray(found, bool)
    return float(np.sum(np.where(f, np.log(ph / pc), np.log((1 - ph) / (1 - pc)))))
