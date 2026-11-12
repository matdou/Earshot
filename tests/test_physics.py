import numpy as np

from earshot.physics import C0, predict_log_freq, straight_track, travel_time


def flyby_logf(t, a, v, d, t0, c=343.0):
    """Constant-velocity straight flyby, ignoring retarded-time shift of t0 (the textbook formula)."""
    s = v * (t - t0)
    return a - np.log1p(-(v / c) * (-s) / np.sqrt(d * d + s * s))


def test_travel_time_no_wind_and_wind():
    D = np.array([[1000.0, 0, 0]])
    assert np.isclose(travel_time(D, C0)[0], 1000 / C0)
    # downwind propagation is faster
    assert travel_time(D, C0, np.array([10.0, 0, 0]))[0] < 1000 / C0


def test_exact_model_matches_straight_flyby_formula():
    v, h = 60.0, 500.0
    te, S = straight_track(v, h, 0.0, 400.0, dt=0.1)
    t = np.linspace(-60, 60, 121)
    lr = predict_log_freq(S, te, np.zeros(3), t + h / C0)[0]  # shift by CPA propagation delay
    ref = flyby_logf(t, 0.0, v, h, 0.0)
    # the simple formula ignores retarded time, so agreement is approximate away from CPA
    assert np.nanmax(np.abs(lr - ref)) < 0.03
    assert np.isclose(lr[60], 0.0, atol=2e-3)  # no shift at closest approach


def test_doppler_sign():
    te, S = straight_track(60.0, 300.0, 200.0, 200.0)
    lr = predict_log_freq(S, te, np.zeros(3), np.array([-30.0, 30.0]))[0]
    assert lr[0] > 0 > lr[1]
