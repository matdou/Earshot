"""Each track piece gets its own spatial baseline; scripts/explain.py sums the same terms as full_score."""
import copy
import os
import sys
from types import SimpleNamespace

import numpy as np

from earshot.loudness import Loudness
from helpers import straight_segment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import explain  # noqa: E402
import earshot.locate as ts  # noqa: E402


def fixture():
    rng = np.random.default_rng(1)
    sp = SimpleNamespace(f=np.arange(40.0, 450.0, 0.5), t=np.arange(0.0, 600.0, 0.5))
    logpow = rng.normal(size=(len(sp.f), len(sp.t)))
    ld = Loudness(np.arange(0.0, 600.0, 0.5), np.zeros(1200), np.array([100.0, 300.0]))
    t0 = 1e9
    # one aircraft, two pieces on different paths (a circuit), plus another aircraft
    a1 = straight_segment("a", "C172", t0 + 150, 0.0, 800, 400, 60.0)
    a2 = straight_segment("a", "C172", t0 + 350, 0.0, -2500, 400, -60.0)  # closest approach heard at 557 s (inside)
    b = straight_segment("b", "P28A", t0 + 300, 0.0, 1500, 600, 55.0)
    jets = [straight_segment("j", "B738", t0 + 250, 0.0, 1000, 800, 120.0)]
    return sp, logpow, ld, [a1, a2, b], jets, t0


def test_pieces_get_their_own_baseline():
    sp, logpow, ld, props, jets, t0 = fixture()
    O = np.array([0.0, 0.0, 1.5])
    _, _, bases = ts.full_score(sp, logpow, ld, props, jets, O, t0)
    assert len(bases) == 3  # one per piece, not one per aircraft
    # same as scoring each piece under its own name (same sound source, so still one evidence per aircraft)
    named = []
    for i, s in enumerate(props):
        s2 = copy.copy(s)
        s2.source, s2.hex = s.hex, f"{s.hex}#{i}"
        named.append(s2)
    assert ts.full_score(sp, logpow, ld, props, jets, O, t0)[0] == ts.full_score(sp, logpow, ld, named, jets, O, t0)[0]


def test_explain_terms_sum_to_full_score():
    sp, logpow, ld, props, jets, t0 = fixture()
    for O in ([0.0, 0.0], [500.0, -700.0], [-2000.0, 300.0]):
        O = np.array([O[0], O[1], 1.5])
        total = sum(e["points"] for e in explain.terms(sp, logpow, ld, props, jets, O, t0))
        assert np.isclose(total, ts.full_score(sp, logpow, ld, props, jets, O, t0)[0])


def test_probe_is_at_least_the_centre_score_and_reaches_an_offset_peak():
    sp, logpow, ld, props, jets, t0 = fixture()
    centre = np.array([750.0, 750.0])
    sc0, _, bases = ts.full_score(sp, logpow, ld, props, jets, np.r_[centre, 1.5], t0)
    pr = ts.probe(sp, logpow, ld, props, jets, centre, t0, bases)
    assert pr >= sc0
    # the probe grid contains the point 750 m away on each axis, i.e. the origin
    at_origin = ts.full_score(sp, logpow, ld, props, jets, np.array([0.0, 0.0, 1.5]), t0, bases=bases)[0]
    assert pr >= at_origin


def test_edge_and_shadowed_aircraft_are_left_out():
    sp, logpow, ld, props, jets, t0 = fixture()
    O = np.array([0.0, 0.0, 1.5])
    base = ts.full_score(sp, logpow, ld, props, jets, O, t0)[0]
    # an aircraft whose closest approach is heard after the end of the recording is not tested
    late = straight_segment("c", "C172", t0 + 420, 0.0, -2500, 400, -60.0)  # heard at 627 s of 600
    assert ts.full_score(sp, logpow, ld, props + [late], jets, O, t0)[0] == base
    # two found aircraft heard within 20 s: the weaker one is left out (0), never rewarded, never below its own ratio
    zs = np.full(9, 6.0)
    tested = [(100.0, 9.0, 1500.0, zs + 3.0), (110.0, 6.0, 1500.0, zs), (300.0, 1.0, 1500.0, zs - 5.0)]
    llr, credited, shadowed = ts.prop_evidence(tested)
    assert credited == {0} and shadowed == {1}
    assert llr[0] > 3.0 and llr[1] == 0.0 and llr[2] < 0.0


def test_calibrate_chance_measures_this_recording(monkeypatch):
    """Noise only: the chance table is a small upper limit in the bins that got tests, and repeatable; scoring
    with it changes the score only through the chance rate."""
    sp, logpow, ld, props, jets, t0 = fixture()
    monkeypatch.setattr(ts, "CAL_N", 150)
    monkeypatch.setattr(ts, "CAL_MAX_N", 200)
    cal = ts.calibrate_chance(sp, logpow, props, t0 - 600, t0 + 600)
    assert cal["n"] >= ts.CAL_N and sum(cal["tests"]) > 0
    assert cal == ts.calibrate_chance(sp, logpow, props, t0 - 600, t0 + 600)
    tab = np.array(cal["table"])
    assert np.all((tab > 0) & (tab <= 1.0)) and tab[np.array(cal["tests"]) > 500].max() < 0.1
    O = np.array([0.0, 0.0, 1.5])
    a = ts.full_score(sp, logpow, ld, props, jets, O, t0, p_chance=tab)[0]
    b = sum(e["points"] for e in explain.terms(sp, logpow, ld, props, jets, O, t0, p_chance=tab))
    assert np.isclose(a, b)
