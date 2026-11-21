"""Tests and numerical parity validation for earshot.numba_grid against earshot.locate."""
from __future__ import annotations

import time
from types import SimpleNamespace
import numpy as np
import pytest

from earshot import evidence as ev
from earshot.locate import flight_zs, ring_base, _bright
from earshot.numba_grid import (
    numba_flight_zs_single,
    numba_flight_zs_grid_parallel,
    parallel_grid_flight_zs,
)
from earshot.traffic import Segment


def make_test_case(seed=42):
    rng = np.random.default_rng(seed)
    K = 180
    te = np.arange(0, 90, 0.5)
    S = np.stack(
        [
            np.linspace(-3500, 3500, len(te)),
            np.full(len(te), 1400.0) + rng.normal(0, 10, len(te)),
            np.full(len(te), 750.0),
        ],
        axis=1,
    )
    seg = Segment("a123", "C172", te, S, "adsb", "test_c172")

    n_f, n_t = 220, 500
    logpow = rng.normal(size=(n_f, n_t)).astype(np.float32)

    f_first = 45.0
    df = 0.5
    sp_t = np.arange(0, 250, 0.5)
    sp_f = f_first + df * np.arange(n_f)
    sp = SimpleNamespace(f=sp_f, t=sp_t, W=np.exp(logpow))
    return sp, logpow, seg


def test_numba_grid_single_parity():
    sp, logpow, seg = make_test_case(seed=101)
    O = np.array([150.0, 250.0, 1.5])
    start = 12.0
    shifts = ev.SLACK_SHIFTS

    # Original locate.flight_zs
    zs_orig, rmin_orig, base_orig = flight_zs(sp, logpow, seg, O, start, shifts=shifts)

    # Numba parallel_grid_flight_zs (single observer)
    grid_coords = np.array([O])
    zs_nb, rmins_nb = parallel_grid_flight_zs(
        sp, logpow, seg, grid_coords, start, shifts_s=shifts
    )

    # Validate slant range
    assert abs(rmin_orig - rmins_nb[0]) < 1e-6

    # Validate finite mask
    finite_orig = np.isfinite(zs_orig)
    finite_nb = np.isfinite(zs_nb[0])
    assert np.array_equal(finite_orig, finite_nb)

    # Validate numerical values
    if finite_orig.any():
        np.testing.assert_allclose(
            zs_orig[finite_orig], zs_nb[0][finite_nb], rtol=1e-7, atol=1e-7
        )


def test_numba_grid_multi_cell_parity():
    sp, logpow, seg = make_test_case(seed=202)
    start = 10.0
    shifts = [0.0]

    xs = np.linspace(-1500, 1500, 7)
    ys = np.linspace(-1500, 1500, 7)
    grid = np.array([[x, y, 1.5] for y in ys for x in xs])

    # Run original sequentially
    orig_zs = []
    orig_rmins = []
    for O in grid:
        zs, rmin, _ = flight_zs(sp, logpow, seg, O, start, shifts=shifts)
        orig_zs.append(zs[0])
        orig_rmins.append(rmin)
    orig_zs = np.array(orig_zs)
    orig_rmins = np.array(orig_rmins)

    # Run numba parallel
    nb_zs, nb_rmins = parallel_grid_flight_zs(
        sp, logpow, seg, grid, start, shifts_s=shifts
    )
    nb_zs = nb_zs[:, 0]

    np.testing.assert_allclose(orig_rmins, nb_rmins, rtol=1e-6, atol=1e-6)

    finite_orig = np.isfinite(orig_zs)
    finite_nb = np.isfinite(nb_zs)
    assert np.array_equal(finite_orig, finite_nb)

    if finite_orig.any():
        np.testing.assert_allclose(
            orig_zs[finite_orig], nb_zs[finite_nb], rtol=1e-7, atol=1e-7
        )


def test_numba_grid_benchmark_speedup():
    sp, logpow, seg = make_test_case(seed=303)
    start = 15.0
    shifts = [0.0]

    # 441 cells (21 x 21 grid)
    xs = np.linspace(-2000, 2000, 21)
    grid = np.array([[x, y, 1.5] for y in xs for x in xs])

    # Warmup numba
    _ = parallel_grid_flight_zs(sp, logpow, seg, grid[:5], start, shifts_s=shifts)

    t0 = time.perf_counter()
    zs_nb, _ = parallel_grid_flight_zs(sp, logpow, seg, grid, start, shifts_s=shifts)
    t1 = time.perf_counter()
    time_nb_ms = (t1 - t0) * 1000.0

    print(f"\n[Benchmark] Numba parallel 441-cell grid: {time_nb_ms:.2f} ms")
    assert time_nb_ms < 500.0  # Must be under 500 ms (typically ~20-50 ms)
    assert np.isfinite(zs_nb).any()
