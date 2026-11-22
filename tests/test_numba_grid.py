"""Parity of the Numba kernels (locate.flight_zs, numba_grid.parallel_grid_flight_zs) against a pure-Python
reference: the ring_base / _curve / _bright / brightness_shifts path that earshot/locate.py used before the
kernels were fused (copied verbatim below, so the oracle cannot drift with the code under test)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from earshot import evidence as ev
from earshot.adsb import blade_pass_range
from earshot.kernel import brightness, brightness_shifts
from earshot.locate import C, SD_FLOOR, Z_FOUND, flight_zs
from earshot.numba_grid import parallel_grid_flight_zs
from earshot.score import predict_curve
from earshot.traffic import Segment


# ---- reference oracle: pre-numba earshot/locate.py ----------------------------------------------------------

def _ref_curve(sp, seg, O, start):
    dt = sp.t[1] - sp.t[0]
    late = float(np.linalg.norm(seg.xyz - O, axis=1).max()) / C
    i0 = max(0, int((seg.t[0] - start - sp.t[0]) / dt) - 2)
    i1 = min(len(sp.t), int((seg.t[-1] + late - start - sp.t[0]) / dt) + 3)
    t = sp.t[i0:max(i0, i1)]
    if len(t) == 0:
        return t, t, t
    lr, r = predict_curve(seg, O, start, t, c=C)
    return t, lr, r


def _ref_bright(sp, logpow, seg, O, start, f0, r_max=9000.0):
    t, lr, r = _ref_curve(sp, seg, O, start)
    if not np.isfinite(r).any():
        return np.nan, np.inf
    rmin = float(np.nanmin(r))
    m = np.isfinite(lr) & (r < min(r_max, max(1500.0, 2.0 * rmin)))
    return (brightness(logpow, sp, t[m], lr[m], f0) if m.sum() >= 20 else np.nan), rmin


def _ref_ring_base(sp, logpow, seg, O, start, ring=1500.0):
    rng = blade_pass_range(seg.type)
    f0 = np.arange(rng[0] * 0.85, rng[1] * 1.15, 0.5) if rng else np.arange(50.0, 300.0, 0.5)
    vals = [_ref_bright(sp, logpow, seg, O + [ring * np.cos(a), ring * np.sin(a), 0.0], start, f0)[0]
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    vals = [v for v in vals if np.isfinite(v)]
    return (np.mean(vals), max(np.std(vals), SD_FLOOR), f0) if len(vals) >= 6 else (np.nan, np.nan, f0)


def ref_flight_zs(sp, logpow, seg, O, start, base=None, shifts=None):
    shifts = ev.SLACK_SHIFTS if shifts is None else np.asarray(shifts, float)
    if base is None:
        base = _ref_ring_base(sp, logpow, seg, O, start)
    zs = np.full(len(shifts), np.nan)
    t, lr, r = _ref_curve(sp, seg, O, start)
    if not np.isfinite(r).any():
        return zs, np.inf, base
    rmin = float(np.nanmin(r))
    if not np.isfinite(base[0]):
        return zs, rmin, base
    m = np.isfinite(lr) & (r < min(9000.0, max(1500.0, 2.0 * rmin)))
    if m.sum() < 20:
        return zs, rmin, base
    b = brightness_shifts(logpow, sp, t[m], lr[m], base[2], shifts)
    zs = np.where(np.isfinite(b), (b - base[0]) / base[1], np.nan)
    return zs, rmin, base


# ---- synthetic recording with real Doppler tones -------------------------------------------------------------

START = 1_700_000_000.0
DUR = 300.0


def _track(hexid, t0, x0, vx, y, alt, n=90, dt=2.0):
    t = START + t0 + dt * np.arange(n)
    xyz = np.stack([x0 + vx * (t - t[0]), np.full(n, y), np.full(n, alt)], 1)
    return Segment(hexid, "C172", t, xyz, "adsb", hexid)


def make_case(seed=0):
    """5 min spectrogram (0.5 s frames, 0.5 Hz bins) and three C172 passes over the true spot O*: one mid
    recording, one whose closest approach falls at the first frame, one near the last frame, and one that only
    grazes the start (ring mostly unheard). The tones of the first three passes (blade pass f0 and 2 f0, Doppler shifted as heard from O*) are written into noise."""
    rng = np.random.default_rng(seed)
    sp_t = np.arange(0.0, DUR, 0.5)
    sp_f = 40.0 + 0.5 * np.arange(400)
    logpow = rng.normal(size=(len(sp_f), len(sp_t)))
    O_true = np.array([0.0, 0.0, 1.5])
    segs = [
        _track("mid", 60.0, -9000.0, 60.0, 400.0, 600.0),     # CPA ~ 210 s into the recording
        _track("early", -150.0, -9000.0, 60.0, 600.0, 700.0), # CPA ~ 0 s: at the start edge
        _track("late", 140.0, -9000.0, 60.0, 300.0, 500.0),   # CPA ~ 290 s: at the end edge
    ]
    for seg, f0 in zip(segs, (75.0, 82.0, 70.0)):
        lr, r = predict_curve(seg, O_true, START, sp_t, c=C)
        for h in (1, 2):
            f = h * f0 * np.exp(lr)
            ok = np.isfinite(f) & (r < 4000.0)
            fi = np.round((f[ok] - sp_f[0]) / 0.5).astype(int)
            inb = (fi >= 0) & (fi < len(sp_f))
            logpow[fi[inb], np.nonzero(ok)[0][inb]] += 3.0
    # a pass that only grazes the start of the recording: most ring views get < 20 frames, so the ring has
    # < 6 finite views and z is NaN, but O's closest range is still defined
    segs.append(_track("graze", -175.0, -9000.0, 60.0, 300.0, 500.0))
    sp = SimpleNamespace(f=sp_f, t=sp_t)
    return sp, logpow, segs, O_true


def _grid(n=5, half=1500.0):
    xs = np.linspace(-half, half, n)
    return np.array([[x, y, 1.5] for y in xs for x in xs])


def _assert_same(z_new, z_ref):
    fin = np.isfinite(z_ref)
    assert np.array_equal(np.isfinite(z_new), fin)
    np.testing.assert_allclose(z_new[fin], z_ref[fin], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("which", [0, 1, 2, 3])
def test_flight_zs_matches_reference(which):
    sp, logpow, segs, _ = make_case()
    seg = segs[which]
    n_finite = n_ring_nan = 0
    for O in _grid():
        z_ref, r_ref, base_ref = ref_flight_zs(sp, logpow, seg, O, START)
        z_new, r_new, base_new = flight_zs(sp, logpow, seg, O, START)
        assert r_new == pytest.approx(r_ref, rel=1e-9)  # also when the ring has < 6 finite views
        _assert_same(z_new, z_ref)
        if np.isfinite(base_ref[0]):
            assert base_new[0] == pytest.approx(base_ref[0], rel=1e-9)
            assert base_new[1] == pytest.approx(base_ref[1], rel=1e-9)
        # with a given base (the path prop_tests takes on later calls)
        z_b, r_b, _ = flight_zs(sp, logpow, seg, O, START, base=base_ref)
        _assert_same(z_b, z_ref)
        n_finite += int(np.isfinite(z_ref).sum())
        n_ring_nan += int(not np.isfinite(base_ref[0]))
        if not np.isfinite(base_ref[0]):
            assert np.isfinite(r_new)  # O's true closest range, not inf
    if which == 3:
        assert n_ring_nan > 0
    else:
        assert n_finite > 0


def test_true_spot_is_found():
    sp, logpow, segs, O_true = make_case()
    z, _, _ = flight_zs(sp, logpow, segs[0], O_true, START)
    assert np.nanmax(z) > Z_FOUND


@pytest.mark.parametrize("which", [0, 1, 2, 3])
def test_parallel_grid_matches_reference(which):
    sp, logpow, segs, _ = make_case()
    seg = segs[which]
    grid = _grid()
    zs, rmins = parallel_grid_flight_zs(sp, logpow, seg, grid, START)  # default shifts = ev.SLACK_SHIFTS
    assert zs.shape == (len(grid), len(ev.SLACK_SHIFTS))
    for m, O in enumerate(grid):
        z_ref, r_ref, _ = ref_flight_zs(sp, logpow, seg, O, START)
        assert rmins[m] == pytest.approx(r_ref, rel=1e-9)
        _assert_same(zs[m], z_ref)


def test_parallel_grid_accepts_2d_list():
    sp, logpow, segs, _ = make_case()
    grid = _grid(3)
    z3, r3 = parallel_grid_flight_zs(sp, logpow, segs[0], grid, START)
    z2, r2 = parallel_grid_flight_zs(sp, logpow, segs[0], grid[:, :2].tolist(), START)
    np.testing.assert_array_equal(r2, r3)
    np.testing.assert_array_equal(np.isfinite(z2), np.isfinite(z3))
    np.testing.assert_array_equal(z2[np.isfinite(z2)], z3[np.isfinite(z3)])


def test_parallel_grid_441_cells_finite():
    sp, logpow, segs, _ = make_case()
    zs, rmins = parallel_grid_flight_zs(sp, logpow, segs[0], _grid(21, 2000.0), START, shifts_s=[0.0])
    assert zs.shape == (441, 1)
    assert np.isfinite(zs).any()
    assert np.isfinite(rmins).all()
