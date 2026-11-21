"""earshot.rotor: blade-passage modulation and broadband excess on synthetic audio."""
import numpy as np

from earshot import rotor


def _noise(seconds, fs=8000, seed=0):
    return np.random.default_rng(seed).standard_normal(int(seconds * fs))


def test_modulation_finds_blade_passage_rate():
    fs = 8000
    x = _noise(120)
    t = np.arange(len(x)) / fs
    m = (t > 50) & (t < 70)
    x[m] *= 1 + 0.8 * np.sin(2 * np.pi * 19.5 * t[m])  # main rotor, 3 blades x 390 rpm
    md, mf = rotor.modulation(x, fs)
    frames = (np.arange(len(md)) + 0.5) * rotor.HOP
    inside, outside = (frames > 55) & (frames < 65), frames < 40
    assert np.median(md[outside]) < 9
    assert np.median(md[inside]) > 25
    assert np.allclose(mf[inside], 19.5, atol=0.3)


def test_excess_of_a_broadband_burst():
    fs = 8000
    x = _noise(900)
    t = np.arange(len(x)) / fs
    x[(t > 450) & (t < 470)] *= 4  # +12 dB for 20 s
    f = rotor.features(x, fs)
    e = rotor.excess(f["band_db"][1], [460.0, 200.0])
    assert e[0] > 9
    assert abs(e[1]) < 2
    assert np.isnan(rotor.excess(f["band_db"][1], [5000.0])[0])
