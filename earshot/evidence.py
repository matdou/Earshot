"""Likelihood ratios of the search score, with every probability measured (v6).

The score of a hypothesis H = (place O, start T) is log P(audio evidence | H) / P(audio evidence | H0), where H0
says the audio is unrelated to the traffic. For the union bound in earshot.verdict to hold, each term must be an
honest likelihood ratio: E[LR | H0] = 1, so nothing here is a hand-set reward or penalty.

Props (tonal evidence): each aircraft within 9 km is tested at time shifts within +-TIME_SLACK of its predicted
curve (spatial contrast z > Z_FOUND = found at that shift), and its likelihood ratio is averaged over the
measured law of timing errors (prop_llr_each).
  found:     log(p_prop(r) / p_chance)        not found:  log((1 - p_prop(r)) / (1 - p_chance))
  p_prop(r) = P(found | right place, slant range r), fitted (scripts/fit_likelihoods.py); p_chance =
  P(found | wrong place) at random wrong places (T8, upper 95 % limit).

Jets (loudness peaks): the recording's peak times are a point process. H0: homogeneous Poisson at the rate the
recording itself shows (n / dur). H: background Poisson (rate fitted, profile likelihood) plus, for each jet,
one peak with probability p_jet(r) at its heard closest approach, timing error Laplace(0, b) (the law of timing
errors measured on real recordings, scripts/timing_error_law.py). The log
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
P_CHANCE_PROP = float(P["prop"]["p_chance"])


def _timing_law(path=os.path.join(os.path.dirname(_FIT), "timing_law.json")):
    """Laplace scale (s) of the timing error of a heard flyby vs its ADS-B prediction, measured on real recordings
    (scripts/timing_error_law.py: Eclipse passes, Laplace preferred over Normal and Student-t by AIC)."""
    if os.path.exists(path):
        law = json.load(open(path))["real"]["laws"]["laplace"]
        return float(law["scale"])
    return 5.0


TIME_B = _timing_law()
# the tonal test looks for each flight's curve at shifts within +-TIME_SLACK of its predicted time (the central
# ~85 % of the Laplace law); the step is under half the 5 s width of a flight's z peak (synthetic, timing_law.json)
TIME_SLACK = 2.0 * TIME_B
SLACK_STEP = 2.0
SLACK_SHIFTS = np.arange(-np.floor(TIME_SLACK / SLACK_STEP), np.floor(TIME_SLACK / SLACK_STEP) + 1) * SLACK_STEP
SIGMA_T = TIME_B  # kept for callers: the jet kernel scale (Laplace b)


def _shift_weights(shifts=SLACK_SHIFTS, b=TIME_B, step=SLACK_STEP):
    """Prior probability of each timing shift (Laplace(0, b) mass of its +-step/2 bin) and of the rest (|error|
    beyond the window, where the curve is not looked for)."""
    lo, hi = shifts - step / 2, shifts + step / 2
    w = _cdf(hi, b) - _cdf(lo, b)
    return w, float(1.0 - w.sum())


def _cdf(x, b):
    """Laplace(0, b) cumulative distribution."""
    x = np.asarray(x, float)
    return np.where(x < 0, 0.5 * np.exp(x / b), 1 - 0.5 * np.exp(-x / b))


SHIFT_W, SHIFT_W_OUT = _shift_weights()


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


def jet_llr(peaks, dur, h, p, b=None):
    """Point-process log likelihood ratio of the peak times `peaks` (s, in [0, dur]) for predicted jet arrivals
    at times h with detection probabilities p, against a homogeneous Poisson process. A caused peak lies at
    h + e, e ~ Laplace(0, b) (the measured law of timing errors). Returns (llr, explained) with `explained` =
    expected number of peaks attributed to the jets."""
    b = TIME_B if b is None else b
    peaks = np.asarray(peaks, float)
    h, p = np.asarray(h, float), np.asarray(p, float)
    n = len(peaks)
    mass = p * (_cdf(dur - h, b) - _cdf(-h, b)) if len(h) else np.zeros(0)  # expected jet peaks inside
    if n == 0:
        return -float(mass.sum()), 0.0
    lam0 = n / dur
    if len(h):
        g = np.exp(-np.abs(peaks[:, None] - h[None, :]) / b) / (2 * b)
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


def p_chance(r):
    """P(found | wrong place) of one test (one timing shift) by slant range: the measured upper limit of its range
    bin (results/likelihood_fit/params.json p_chance_by_range; close passes are more often matched by chance)."""
    bins = P["prop"].get("p_chance_by_range")
    r = np.asarray(r, float)
    if not bins:
        return np.full(r.shape, P_CHANCE_PROP)
    edges = np.array([b["r_hi"] for b in bins[:-1]])
    vals = np.array([b["upper95"] for b in bins])
    return vals[np.searchsorted(edges, r, side="right")]


def prop_llr(found, r, p_chance=None):
    """Sum over tested aircraft of the found / not-found log likelihood ratio, at the predicted time only."""
    pc = globals()["p_chance"](r) if p_chance is None else p_chance
    ph = np.clip(p_prop(np.asarray(r, float)), 1e-6, 1 - 1e-6)
    f = np.asarray(found, bool)
    return float(np.sum(np.where(f, np.log(ph / pc), np.log((1 - ph) / (1 - pc)))))


def prop_llr_each(found, r, p_chance=None):
    """Per-aircraft log likelihood ratio, averaged over the law of timing errors.

    found[i, s]: aircraft i's curve found (z > Z_FOUND) at timing shift SLACK_SHIFTS[s]. If the true timing error
    is the shift s, the test at s is the right-place test (found with p_prop(r)) and the other shifts behave as at
    a wrong place; if the error is beyond the window, every tested shift behaves as at a wrong place, so the
    likelihood ratio of that case is 1. The mixture over the Laplace prior pi:
        LR_i = sum_s pi_s LR(found[i, s]) + pi_out
    E[LR_i | wrong place] = 1 by linearity, whatever the correlation between nearby shifts, so the union bound
    stays valid; large shifts get small weight, so timing still pins the place. (Until v6.1 the out-of-window
    mass was scored as a miss, (1 - p) / (1 - p_chance): still honest, but a missed close aircraft cost 2.5
    instead of 1.5.)"""
    if len(r) == 0:
        return np.zeros(0)
    pc = (globals()["p_chance"](r) if p_chance is None else np.full(len(r), p_chance))[:, None]
    f = np.asarray(found, bool).reshape(len(r), -1)
    ph = np.clip(p_prop(np.asarray(r, float)), 1e-6, 1 - 1e-6)[:, None]
    lr_s = np.where(f, ph / pc, (1 - ph) / (1 - pc))
    return np.log((lr_s * SHIFT_W[None, :]).sum(1) + SHIFT_W_OUT)


def prop_llr_marginal(found, r, p_chance=None):
    """Sum over aircraft of prop_llr_each."""
    return float(prop_llr_each(found, r, p_chance).sum())
