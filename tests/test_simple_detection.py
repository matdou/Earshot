"""Simple detector (earshot.simple), synthetic: one recording made at the listening point O with a propeller flyby.
The curve predicted at O must be found at the right moment with a high score; the curves predicted 300 m and 1 km
away must score less and stand out less; a different aircraft and plain noise must not stand out."""
import numpy as np
import pytest

from earshot import contrast as ct
from earshot import simple
from earshot.score import predict_curve
from helpers import straight_segment

O = np.array([0.0, 0.0, 1.5])
DUR = 600.0
T0 = 1000.0


def _plane(offset=150.0, heading=90.0, alt=250.0, v=55.0, hex_="abc123"):
    return straight_segment(hex_, "C172", T0, heading, offset, alt, v, duration=900.0)


def _record(seg, f0=80.0, nh=6, snr=0.4, seed=0, noise_only=False):
    """DUR s of noise at 8 kHz with the flight's harmonics as heard at O (amplitude ~ 1 / range); closest approach at
    about 250 s into the recording."""
    start = T0 + 450.0 - 250.0
    rng = np.random.default_rng(seed)
    t = np.arange(int(DUR * ct.FS)) / ct.FS
    x = rng.normal(0, 1.0, len(t))
    if not noise_only:
        tt = t[::80]
        lr, r = predict_curve(seg, O, start, tt, c=ct.C)
        ratio = np.interp(t, tt, np.exp(np.nan_to_num(lr)))
        amp = np.interp(t, tt, 300.0 / np.nan_to_num(r, nan=1e9))
        ph = 2 * np.pi * np.cumsum(f0 * ratio) / ct.FS
        x += snr * amp * sum(np.sin(h * ph) / h ** 0.5 for h in range(1, nh + 1))
    return ct.Spec(x), start


@pytest.fixture(scope="module")
def rec():
    seg = _plane()
    sp, start = _record(seg)
    return sp, seg, start, simple.contrast_map(sp)


def test_true_point_found(rec):
    sp, seg, start, K = rec
    m = simple.find(sp, seg, O, start, "prop", K=K)
    assert abs(m.dt) < 1.0
    assert abs(m.f0 / 80.0 - 1) < 0.05
    assert m.peak > 8


def _at(dist, deg):
    """O moved dist m toward compass direction deg. The flight goes east 150 m south of O: north/south are across the
    track, east/west along it."""
    return O + dist * np.array([np.sin(np.radians(deg)), np.cos(np.radians(deg)), 0.0])


@pytest.mark.parametrize("dist", [300.0, 1000.0])
def test_other_points_score_less_at_adsb_moment(rec, dist):
    """With the ADS-B clock, every wrong point scores less (except the mirror point, see below)."""
    sp, seg, start, K = rec
    m0 = simple.find(sp, seg, O, start, "prop", K=K)
    for deg in (0, 90, 270) + ((180,) if dist == 1000.0 else ()):
        m = simple.find(sp, seg, _at(dist, deg), start, "prop", K=K)
        assert m.score_expected < 0.5 * m0.score_expected, (dist, deg)


@pytest.mark.parametrize("dist", [300.0, 1000.0])
def test_along_track_is_a_time_shift(rec, dist):
    """Along the track the curve is the same curve, later or earlier: free search finds it as well as at O, but at the
    wrong moment (about dist / speed / 2 for a pass this close)."""
    sp, seg, start, K = rec
    m0 = simple.find(sp, seg, O, start, "prop", K=K)
    for deg in (90, 270):
        m = simple.find(sp, seg, _at(dist, deg), start, "prop", K=K)
        assert m.score > 0.9 * m0.score
        assert abs(m.dt) > 0.25 * dist / 55.0


def test_mirror_point_cannot_be_told_apart(rec):
    """300 m south of O is 150 m on the other side of the track: same distance, same curve. One flight cannot
    separate the two sides; it takes another flight on another track."""
    sp, seg, start, K = rec
    m0 = simple.find(sp, seg, O, start, "prop", K=K)
    m = simple.find(sp, seg, _at(300.0, 180), start, "prop", K=K)
    assert abs(m.score_expected - m0.score_expected) < 0.05 * m0.score_expected


def test_score_falls_with_distance_across_track(rec):
    sp, seg, start, K = rec
    s = [simple.find(sp, seg, _at(d, 0), start, "prop", K=K) for d in (0.0, 300.0, 1000.0)]
    assert s[0].score > s[1].score > s[2].score
    assert s[2].score < 0.5 * s[0].score
    assert s[0].score_expected > 2 * s[1].score_expected > 2 * s[2].score_expected


def test_other_aircraft_and_noise_do_not_stand_out(rec):
    sp, seg, start, K = rec
    other = _plane(offset=-400.0, heading=200.0, alt=400.0, v=70.0, hex_="def456")
    m_other = simple.find(sp, other, O, start, "prop", K=K)
    sp_n, _ = _record(seg, noise_only=True, seed=3)
    m_noise = simple.find(sp_n, seg, O, start, "prop")
    m0 = simple.find(sp, seg, O, start, "prop", K=K)
    assert m_noise.peak < 6
    assert m_other.score < m0.score


def test_runs_fast(rec):
    sp, seg, start, K = rec
    simple.find(sp, seg, O, start, "prop", K=K)  # compile
    m = simple.find(sp, seg, O, start, "prop", K=K)
    assert m.seconds < 5.0
