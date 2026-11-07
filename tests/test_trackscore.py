import numpy as np
import pytest

from earshot.audio import Spectrogram
from earshot.physics import predict_log_freq, straight_track
from earshot.trackscore import flight_evidence
from earshot.traffic import Segment


def scalar_brightness(logpow, sp, times, lr, frequencies, harmonics):
    """Original scorer, retained as an independent scalar regression reference."""
    ti = np.clip(np.round((times - sp.t[0]) / (sp.t[1] - sp.t[0])).astype(int), 0, len(sp.t) - 1)
    best = -np.inf
    for f0 in frequencies:
        values = []
        for h in harmonics:
            bins = np.round((f0 * h * np.exp(lr) - sp.f[0]) / (sp.f[1] - sp.f[0])).astype(int)
            v = np.full(len(times), -np.inf)
            for offset in (-1, 0, 1):
                indices = bins + offset
                ok = (indices >= 0) & (indices < len(sp.f))
                candidate = np.full(len(times), -np.inf)
                candidate[ok] = logpow[indices[ok], ti[ok]]
                v = np.maximum(v, candidate)
            values.append(v)
        value = np.mean(values, 0)
        value = value[np.isfinite(value)]
        if len(value) >= 10:
            best = max(best, float(value.mean()))
    return best


@pytest.mark.parametrize("n_times", [9, 10, 137, 4200])
@pytest.mark.parametrize("harmonics", [(1,), (1, 2), (1, 2, 3)])
def test_batched_brightness_matches_scalar_at_edges(n_times, harmonics):
    from earshot.trackscore import _brightness_fixed

    rng = np.random.default_rng(17)
    f = np.arange(40., 450., .5)
    t = np.arange(n_times) * .5
    W = rng.normal(size=(len(f), len(t)))
    W[50:60, ::7] = -np.inf
    sp = Spectrogram(f, t, W, W)
    frequencies = np.r_[0., 39.25, 40., np.linspace(50, 300, 70), 449.75, 700.]
    lr = rng.uniform(-.15, .15, n_times)
    expected = scalar_brightness(W, sp, t, lr, frequencies, harmonics)
    actual = _brightness_fixed(W, sp, t, lr, frequencies, harmonics)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_faint_flyby_lights_up_and_wrong_time_does_not():
    # synthetic whitened spectrogram: noise plus a faint tone following a real flyby's Doppler curve
    rng = np.random.default_rng(0)
    f = np.arange(40.0, 450.0, 0.5)
    t = np.arange(0.0, 600.0, 0.5)
    W = rng.exponential(1.0, size=(len(f), len(t)))
    te, S = straight_track(60.0, 600.0, 1500.0, 900.0, dt=1.0)
    start = 1e9
    seg = Segment("x", "C172", start + 300 + te, S, "adsb_icao")
    O = np.array([0.0, 0.0, 0.0])
    lr = predict_log_freq(S, start + 300 + te, O, start + t)[0]
    for j, v in enumerate(lr):
        if np.isfinite(v):
            i = int(round((80.0 * np.exp(v) - f[0]) / 0.5))
            W[i, j] += 4.0  # about 6 dB above the noise median
    sp = Spectrogram(f, t, W, W)
    logpow = np.log(np.maximum(W, 1e-3))
    z, _ = flight_evidence(sp, logpow, seg, O, start)
    assert z > 4
    z_wrong, _ = flight_evidence(sp, logpow, seg, O, start + 200)
    assert z_wrong < z - 2
