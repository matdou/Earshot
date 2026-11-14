"""The likelihoods of the score (earshot.evidence)."""
import numpy as np

from earshot import evidence as ev
from earshot.evidence import jet_llr, p_jet, p_prop, prop_llr, prop_llr_each


def test_jet_llr_rewards_explained_peaks_and_charges_misses():
    peaks = [100.0, 500.0, 900.0]
    good, _ = jet_llr(peaks, 1800.0, peaks, [0.8] * 3)
    miss, _ = jet_llr(peaks, 1800.0, [300.0], [0.8])
    assert good > 5.0
    assert -1.0 < miss < 0.0  # one predicted jet without a peak costs about p_jet
    assert jet_llr([], 1800.0, [300.0], [0.8])[0] == -0.8
    assert jet_llr(peaks, 1800.0, [], [])[0] == 0.0


def test_jet_llr_unexplained_peaks_cost():
    one = jet_llr([500.0], 1800.0, [500.0], [0.8])[0]
    plus = jet_llr([500.0] + list(np.linspace(100, 1700, 8)), 1800.0, [500.0], [0.8])[0]
    assert plus < one


def test_jet_llr_is_honest_under_the_null():
    """Peaks unrelated to the jets: P(LR >= e^3) must stay under the Markov bound e^-3."""
    rng = np.random.default_rng(0)
    llr = []
    for _ in range(3000):
        pk = np.sort(rng.uniform(0, 1800, rng.poisson(12)))
        llr.append(jet_llr(pk, 1800.0, rng.uniform(0, 1800, 15), np.full(15, 0.8))[0])
    llr = np.array(llr)
    assert np.mean(llr >= 3.0) < np.exp(-3.0)
    assert np.mean(np.exp(llr)) < 1.5


def test_prop_llr_signs():
    assert prop_llr([True], [500.0]) > 3.0
    assert prop_llr([False], [500.0]) < 0.0
    assert 0.0 <= p_prop(20000.0) < p_prop(500.0) <= 1.0
    assert 0.0 <= p_jet(20000.0) < p_jet(500.0) <= 1.0


def test_prop_llr_each_is_an_exact_likelihood_ratio_under_the_null():
    """At a wrong place each shift is found with the chance rate: E[LR] = 1 exactly (by linearity, so also when
    nearby shifts are correlated), and a timing error beyond the window is neutral, not a miss."""
    S = len(ev.SLACK_SHIFTS)
    for r in (300.0, 800.0, 1500.0, 3000.0, 5500.0):
        pc = float(ev.p_chance(np.array([r]))[0])
        none = float(np.exp(prop_llr_each(np.zeros((1, S), bool), [r]))[0])
        one = [float(np.exp(prop_llr_each(np.eye(S, dtype=bool)[k][None, :], [r]))[0]) for k in range(S)]
        # first order in pc (independent or not, the mean is linear in the single-shift rates)
        mean = none + sum(pc * (one[k] - none) for k in range(S))
        assert abs(mean - 1.0) < 0.02
        assert none >= ev.SHIFT_W_OUT  # a miss can never cost more than the out-of-window mass allows
        assert max(one) > 1.0
    # fully correlated shifts (all found together with the chance rate): still mean 1
    r = 1500.0
    pc = float(ev.p_chance(np.array([r]))[0])
    allf = float(np.exp(prop_llr_each(np.ones((1, S), bool), [r]))[0])
    none = float(np.exp(prop_llr_each(np.zeros((1, S), bool), [r]))[0])
    assert abs(pc * allf + (1 - pc) * none - 1.0) < 1e-9


def test_recording_table_replaces_the_pooled_chance_rate():
    """A recording's own chance table: a higher rate makes a find worth less; where the test has no power
    (p_prop <= chance rate) the aircraft counts 0 whatever the outcome; a bin without tests counts 0."""
    S = len(ev.SLACK_SHIFTS)
    hit = np.zeros((1, S), bool)
    hit[0, S // 2] = True
    nb = len(ev.CHANCE_EDGES) + 1
    low, high = np.full(nb, 0.002), np.full(nb, 0.05)
    assert prop_llr_each(hit, [1500.0], low)[0] > prop_llr_each(hit, [1500.0], high)[0] > 0
    assert prop_llr_each(hit, [1500.0], np.full(nb, 0.999))[0] == 0.0
    assert prop_llr_each(~hit, [1500.0], np.full(nb, 0.999))[0] == 0.0
    up = ev.chance_upper([0, 1000, 1000], [0, 0, 20])
    assert up[0] == 1.0 and 0.0 < up[1] < 0.02 < up[2] < 0.05
    assert np.array_equal(ev.chance_bin([100.0, 700.0, 8000.0]), [0, 1, nb - 1])


def test_p_prop_altitude_term_only_with_c(monkeypatch):
    """An override law with c adds c log(max(alt, 50 m) / 1 km) to the logit; without c, alt changes nothing."""
    base = float(p_prop(2000.0))
    assert float(p_prop(2000.0, 300.0)) == base
    monkeypatch.setitem(ev.P, "prop", {**ev.P["prop"], "a": -0.5, "b": -1.0, "c": 1.5, "p_max": 0.95})
    x = -0.5 - np.log(2.0) + 1.5 * np.log(0.3)
    assert abs(float(p_prop(2000.0, 300.0)) - 1 / (1 + np.exp(-x))) < 1e-12
    assert float(p_prop(2000.0, 10.0)) == float(p_prop(2000.0, 50.0)) < float(p_prop(2000.0, 1000.0))
