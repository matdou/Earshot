import numpy as np

from earshot.audio import spectrogram
from earshot.config import AudioConfig, DetectConfig
from earshot.events import detect
from earshot.physics import predict_log_freq, straight_track


def test_spectrogram_puts_tone_in_right_bin():
    cfg = AudioConfig()
    fs = cfg.target_fs
    t = np.arange(int(20 * fs)) / fs
    x = np.sin(2 * np.pi * 123.0 * t) + 0.1 * np.random.default_rng(0).normal(size=len(t))
    sp = spectrogram(x.astype(np.float32), cfg)
    peak = sp.f[np.argmax(sp.P.mean(1))]
    assert abs(peak - 123.0) < 1.0


def _flyby_audio(fs=2000, dur=180.0, f0=110.0, v=60.0, h=500.0, off=600.0, seed=0):
    te, S = straight_track(v, h, off, dur + 120)
    t = np.arange(int(dur * fs)) / fs - dur / 2
    lr = np.nan_to_num(predict_log_freq(S, te, np.zeros(3), t)[0])
    phase = 2 * np.pi * np.cumsum(f0 * np.exp(lr)) / fs
    x = np.sin(phase) + 0.5 * np.sin(2 * phase)
    x += 0.3 * np.random.default_rng(seed).normal(size=len(x))
    return x.astype(np.float32), dur / 2 + h / 343.0  # audio, heard CPA (s from start), approx.


def test_detector_finds_synthetic_flyby():
    x, t_cpa = _flyby_audio()
    sp = spectrogram(x, AudioConfig())
    ev = detect(sp, DetectConfig(step_s=30.0))
    assert ev, "no event found"
    best = max(ev, key=lambda e: e.strength * len(e.t))
    assert abs(best.t_cpa - t_cpa) < 8.0
    assert abs(best.f0 / 110.0 - 1) < 0.05 or abs(best.f0 / 220.0 - 1) < 0.05
