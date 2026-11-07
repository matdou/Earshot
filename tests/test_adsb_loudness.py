import numpy as np

from earshot.adsb import blade_pass_range, engine_class
from earshot.loudness import Loudness, score
from helpers import straight_segment


def test_engine_class_regressions():
    # cases that were misclassified before
    assert engine_class("B350") == "prop"  # King Air 350, caught by a B737 pattern once
    assert engine_class("C172") == "prop"  # caught by the C-17 pattern once
    assert engine_class("A35K") == "jet"
    for t in ("B38M", "A320", "E75L", "C56X", "CRJ9"):
        assert engine_class(t) == "jet"
    for t in ("PC12", "C208", "P28A", "DH8D"):
        assert engine_class(t) == "prop"
    assert engine_class("R44") == "rotor"
    assert engine_class("") == "unknown"


def test_blade_pass_ranges_contain_measured_tones():
    lo, hi = blade_pass_range("PC12")
    assert lo <= 113.1 <= hi  # tone measured on the Oyster Bay recording
    assert blade_pass_range("A320") is None


def test_loudness_rewards_jets_on_peaks():
    start = 1e9
    jet = straight_segment("j1", "A320", start + 300, 90, 800, 700, 100.0)
    O = np.zeros(3) + [0, 0, 1.5]
    heard = 300 + 200 + np.hypot(800, 700) / 343.0  # seconds after start
    t = np.arange(0, 1200, 0.5)
    on = Loudness(t, np.zeros_like(t), np.array([heard]))
    off = Loudness(t, np.zeros_like(t), np.array([heard + 200]))
    s_on, h_on, _ = score(on, [jet], O, start)
    s_off, h_off, _ = score(off, [jet], O, start)
    assert h_on == 1 and s_on > 0
    assert h_off == 0 and s_off < 0
