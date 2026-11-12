import numpy as np

from earshot.audio import spectrogram
from earshot.config import AudioConfig


def test_spectrogram_puts_tone_in_right_bin():
    cfg = AudioConfig()
    fs = cfg.target_fs
    t = np.arange(int(20 * fs)) / fs
    x = np.sin(2 * np.pi * 123.0 * t) + 0.1 * np.random.default_rng(0).normal(size=len(t))
    sp = spectrogram(x.astype(np.float32), cfg)
    peak = sp.f[np.argmax(sp.P.mean(1))]
    assert abs(peak - 123.0) < 1.0

