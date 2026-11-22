"""earshot.kernel against a plain-Python reference: same points counted, same means, same best f0."""
from types import SimpleNamespace

import numpy as np
import pytest

from earshot import kernel


def naive_scan(logpow, ti, ratio, f0_grid, f_first, df, shifts, n_harm):
    """kernel.scan written out: a point counts if its shifted frame is in the recording and every harmonic has a
    finite value (max over +-1 bin, bins outside the band ignored); mean over counted points of the
    harmonic-averaged value; best over f0; an f0 with under 10 counted points gives -inf."""
    n_f, n_t = logpow.shape
    out = []
    for s in shifts:
        best = -np.inf
        for f0 in f0_grid:
            vals = []
            for n in range(len(ti)):
                t = ti[n] - s
                if not 0 <= t < n_t:
                    continue
                hv = []
                for h in range(1, n_harm + 1):
                    c = int(np.rint((f0 * h * ratio[n] - f_first) / df))
                    cand = [logpow[b, t] for b in (c - 1, c, c + 1) if 0 <= b < n_f]
                    hv.append(max(cand) if cand else -np.inf)
                v = sum(hv) / n_harm
                if np.isfinite(v):
                    vals.append(v)
            if len(vals) >= 10:
                best = max(best, sum(vals) / len(vals))
        out.append(best)
    return np.array(out)


def spec(seed=3, n_f=200, n_t=80):  # 40-139.5 Hz
    rng = np.random.default_rng(seed)
    f, t = 40.0 + 0.5 * np.arange(n_f), 0.5 * np.arange(n_t)
    logpow = rng.normal(size=(n_f, n_t))
    logpow[rng.uniform(size=logpow.shape) < 0.05] = -np.inf  # dead samples (log of zero power)
    logpow[:, rng.uniform(size=n_t) < 0.1] = -np.inf  # dead frames: their points are not counted
    return SimpleNamespace(f=f, t=t), logpow


def run_both(logpow, sp, ti, ratio, f0, shifts, n_harm):
    got = kernel.scan(kernel.max3(logpow), np.asarray(ti, np.int64), np.asarray(ratio, float), np.asarray(f0, float),
                      float(sp.f[0]), float(sp.f[1] - sp.f[0]), np.asarray(shifts, np.int64), n_harm)
    return got, naive_scan(logpow, ti, ratio, f0, sp.f[0], sp.f[1] - sp.f[0], shifts, n_harm)


@pytest.mark.parametrize("n_harm", [1, 2, 3])
def test_scan_matches_naive_on_random_curves(n_harm):
    sp, logpow = spec()
    rng = np.random.default_rng(11)
    shifts = [-30, -5, 0, 7, 60]  # some push part or all of the curve outside the recording
    n_finite = 0
    for _ in range(8):
        n = int(rng.integers(8, 40))
        ti = int(rng.integers(-5, 70)) + np.arange(n)
        ratio = np.exp(np.linspace(0.1, -0.1, n) * rng.uniform(0, 2))
        f0 = np.arange(rng.uniform(15.0, 45.0), rng.uniform(55.0, 150.0), 0.5)
        got, want = run_both(logpow, sp, ti, ratio, f0, shifts, n_harm)
        assert np.array_equal(np.isfinite(got), np.isfinite(want))
        assert np.allclose(got[np.isfinite(got)], want[np.isfinite(want)], rtol=0, atol=1e-12)
        n_finite += int(np.isfinite(got).sum())
    assert 5 < n_finite < 8 * len(shifts)  # both outcomes occur


def test_second_harmonic_out_of_band_drops_the_point():
    sp, logpow = spec()
    ti, ratio, f0 = np.arange(10, 40), np.ones(30), np.array([75.0, 80.0])  # 2 x f0 = 150-160 Hz > 139.5 Hz
    got, want = run_both(logpow, sp, ti, ratio, f0, [0], 2)
    assert got[0] == want[0] == -np.inf
    got, want = run_both(logpow, sp, ti, ratio, f0, [0], 1)  # the fundamental alone is in band
    assert np.isfinite(got[0]) and got[0] == pytest.approx(want[0], abs=1e-12)


def test_ten_points_rule():
    sp, logpow = spec()
    logpow = np.where(np.isfinite(logpow), logpow, 0.0)  # every sample counts
    ratio, f0 = np.ones(12), np.array([50.0])
    ti = 68 + np.arange(12)  # last frames 68-79: all 12 inside
    got = run_both(logpow, sp, ti, ratio, f0, [0, -2, -3], 1)[0]
    # shift -2: frames 70-81, 10 inside -> finite; shift -3: 9 inside -> -inf
    assert np.isfinite(got[0]) and np.isfinite(got[1]) and got[2] == -np.inf
    got = run_both(logpow, sp, np.arange(9), np.ones(9), f0, [0], 1)[0]
    assert got[0] == -np.inf


def test_brightness_and_shifts_agree():
    sp, logpow = spec()
    rng = np.random.default_rng(5)
    for _ in range(10):
        n = int(rng.integers(20, 50))
        t_rec = sp.t[int(rng.integers(0, len(sp.t) - n))] + 0.5 * np.arange(n)  # every point inside the recording
        lr = np.linspace(0.08, -0.08, n)
        f0 = np.arange(40.0, 70.0, 0.5)
        b = kernel.brightness(logpow, sp, t_rec, lr, f0)
        bs = kernel.brightness_shifts(logpow, sp, t_rec, lr, f0, [0.0, 2.0, -3.0])
        assert bs[0] == b and np.isfinite(b)
        want = naive_scan(logpow, np.round(t_rec / 0.5).astype(int), np.exp(lr), f0, sp.f[0], 0.5, [0, 4, -6], 2)
        assert np.array_equal(np.isfinite(bs), np.isfinite(want))
        assert np.allclose(bs[np.isfinite(bs)], want[np.isfinite(want)], rtol=0, atol=1e-12)


def test_brightness_clips_frames_shifts_do_not():
    sp, logpow = spec()
    logpow = np.where(np.isfinite(logpow), logpow, 0.0)
    t_rec = sp.t[-1] + 0.5 * np.arange(-5, 10)  # 10 of 15 points after the end of the recording
    lr, f0 = np.zeros(15), np.array([50.0])  # both harmonics in band
    assert np.isfinite(kernel.brightness(logpow, sp, t_rec, lr, f0))  # clipped onto the last frame
    assert kernel.brightness_shifts(logpow, sp, t_rec, lr, f0, [0.0])[0] == -np.inf  # 5 points inside


def test_m3_cache_per_spectrogram():
    """_m3 keeps one max3 per spectrogram: alternating between recordings computes each once."""
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(20, 30)), rng.normal(size=(25, 30))
    kernel._M3.clear()
    ma, mb = kernel._m3(a), kernel._m3(b)
    assert kernel._m3(a) is ma and kernel._m3(b) is mb
    np.testing.assert_array_equal(ma, kernel.max3(a))
    np.testing.assert_array_equal(mb, kernel.max3(b))
    for i in range(kernel._M3_MAX + 2):
        kernel._m3(np.zeros((3, 4)) + i)
    assert len(kernel._M3) <= kernel._M3_MAX
