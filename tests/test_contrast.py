"""Local-contrast tonal test (earshot.contrast): a Doppler line in noise is found, broadband noise is not, and the
Numba kernel agrees with the numpy reference."""
import numpy as np

from earshot import contrast as ct
from earshot.score import predict_curve
from helpers import straight_segment

O = np.array([0.0, 0.0, 1.5])
DUR = 160.0


def _audio(line, seed=0, f0=600.0):
    seg = straight_segment("abc123", "B738", 1000.0, 90.0, 300.0, 300.0, 80.0, duration=400.0)
    start = 1000.0 + 200.0 - DUR / 2  # closest approach mid-recording
    rng = np.random.default_rng(seed)
    t = np.arange(int(DUR * ct.FS)) / ct.FS
    x = rng.normal(0, 1.0, len(t))
    if line:
        lr, r = predict_curve(seg, O, start, t[::80], c=ct.C)
        ratio = np.interp(t, t[::80], np.exp(np.nan_to_num(lr)))
        amp = np.interp(t, t[::80], 300.0 / np.nan_to_num(r, nan=1e9))
        x += 0.5 * amp * np.sin(2 * np.pi * np.cumsum(f0 * ratio) / ct.FS)
    return ct.Spec(x), seg, start


def test_doppler_line_detected():
    sp, seg, start = _audio(True)
    z, f0, s = ct.contrast(sp, seg, O, start, "jet")
    assert z > 10
    assert abs(f0 / 600.0 - 1) < 0.03
    assert abs(s) <= 1.0


def test_broadband_noise_not_detected():
    zs = []
    for k in range(3):
        sp, seg, start = _audio(False, seed=k)
        zs.append(ct.contrast(sp, seg, O, start, "jet")[0])
    assert max(zs) < 5


def test_numba_matches_numpy():
    sp, seg, start = _audio(True, seed=1)
    for cls, window in (("jet", "distance"), ("rotor", "fixed")):
        tw, r = ct._window(sp, seg, O, start, window)
        F0, nh = ct.f0_grid(cls, seg.type)
        a = ct.contrast_z_numpy(sp, tw, r, F0, nh, ct.SLACK)
        b = ct.contrast_z_numba(sp, tw, r, F0, nh, ct.SLACK)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        assert np.allclose(a[np.isfinite(a)], b[np.isfinite(b)], rtol=1e-4, atol=1e-4)


def test_numba_matches_numpy_frames_outside():
    """Frames that fall before the spectrogram at some shifts are dropped with their own Doppler ratio."""
    sp, seg, start = _audio(True, seed=2)
    tw, r = ct._window(sp, seg, O, start, "distance")
    tw = tw - tw[0] - 3.0  # first frames before the recording
    r = np.linspace(1.2, 0.8, len(tw))
    F0, nh = ct.f0_grid("rotor", "R44")
    sl = np.arange(-10.0, 10.01, 0.5)
    a = ct.contrast_z_numpy(sp, tw, r, F0, nh, sl)
    b = ct.contrast_z_numba(sp, tw, r, F0, nh, sl)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.allclose(a[np.isfinite(a)], b[np.isfinite(b)], rtol=1e-4, atol=1e-4)


def test_llr_and_threshold():
    assert ct.llr(True, "prop") > 0 > ct.llr(False, "prop")
    assert abs(ct.threshold(np.arange(101.0)) - 95.0) < 1e-9
