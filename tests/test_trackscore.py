import numpy as np

from earshot.audio import Spectrogram
from earshot.physics import predict_log_freq, straight_track
from earshot.trackscore import flight_evidence
from earshot.traffic import Segment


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
