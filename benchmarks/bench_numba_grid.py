"""Benchmark: per-cell locate.flight_zs loop (single-threaded numba kernel) vs parallel_grid_flight_zs.

The parity check here is against flight_zs (same kernel); parity with the pure-Python pre-numba path is
checked in tests/test_numba_grid.py."""
from __future__ import annotations

import time
from types import SimpleNamespace
import numpy as np

from earshot import evidence as ev
from earshot.locate import flight_zs
from earshot.numba_grid import parallel_grid_flight_zs
from earshot.traffic import Segment


def run_benchmark():
    print("=" * 76)
    print("EARSHOT SPATIAL GRID SEARCH: PER-CELL flight_zs LOOP (1 THREAD) VS NUMBA PARALLEL")
    print("=" * 76)

    # Realistic scenario: 1 aircraft passing over a 20 km box
    rng = np.random.default_rng(42)
    K = 250
    te = np.arange(0, 125, 0.5)
    S = np.stack(
        [
            np.linspace(-6000, 6000, len(te)),
            np.full(len(te), 1800.0) + rng.normal(0, 8, len(te)),
            np.full(len(te), 900.0),
        ],
        axis=1,
    )
    seg = Segment("a456", "C172", te, S, "adsb", "c172_pass")

    n_f, n_t = 250, 1200  # 10 min spectrogram
    logpow = rng.normal(size=(n_f, n_t)).astype(np.float32)

    f_first = 40.0
    df = 0.5
    sp_t = np.arange(0, 600, 0.5)
    sp_f = f_first + df * np.arange(n_f)
    sp = SimpleNamespace(f=sp_f, t=sp_t, W=np.exp(logpow))

    start = 10.0
    shifts = ev.SLACK_SHIFTS

    grid_sizes = [49, 169, 441, 1089, 1681]

    # Global warmup
    w_grid = np.array([[0.0, 0.0, 1.5], [500.0, 500.0, 1.5]])
    _ = parallel_grid_flight_zs(sp, logpow, seg, w_grid, start, shifts_s=shifts)
    _ = flight_zs(sp, logpow, seg, w_grid[0], start, shifts=shifts)

    # Per-cell baseline, measured once (used to extrapolate the grids too large to loop over)
    xs0 = np.linspace(-3000, 3000, 7)
    g0 = np.array([[x, y, 1.5] for y in xs0 for x in xs0])
    t0 = time.perf_counter()
    for O in g0:
        flight_zs(sp, logpow, seg, O, start, shifts=shifts)
    per_cell_ms = (time.perf_counter() - t0) * 1000.0 / len(g0)
    print(f"per-cell flight_zs baseline: {per_cell_ms:.3f} ms/cell (49 cells)")

    print(f"{'Cells':>8} | {'Per-cell loop (ms)':>17} | {'Numba Parallel (ms)':>21} | {'Speedup':>10} | {'Status':>10}")
    print("-" * 76)

    for M in grid_sizes:
        side = int(np.round(np.sqrt(M)))
        xs = np.linspace(-3000, 3000, side)
        grid = np.array([[x, y, 1.5] for y in xs for x in xs])

        # Benchmark Numba Parallel
        t0 = time.perf_counter()
        zs_nb, r_nb = parallel_grid_flight_zs(sp, logpow, seg, grid, start, shifts_s=shifts)
        t1 = time.perf_counter()
        t_nb_ms = (t1 - t0) * 1000.0

        # Benchmark Sequential Python (for M <= 441 to avoid waiting minutes)
        if M <= 441:
            t0 = time.perf_counter()
            orig_zs = [flight_zs(sp, logpow, seg, O, start, shifts=shifts)[0] for O in grid]
            t1 = time.perf_counter()
            t_py_ms = (t1 - t0) * 1000.0
            orig_zs = np.array(orig_zs)

            # Parity check
            finite = np.isfinite(orig_zs)
            max_diff = np.max(np.abs(orig_zs[finite] - zs_nb[finite])) if finite.any() else 0.0
            status = "MATCH" if max_diff < 1e-5 else f"err={max_diff:.1e}"
            speedup = t_py_ms / t_nb_ms
            print(f"{M:>8} | {t_py_ms:>17.2f} | {t_nb_ms:>21.2f} | {speedup:>9.1f}x | {status:>10}")
        else:
            # Extrapolate from the per-cell baseline measured above
            est_py_ms = M * per_cell_ms
            speedup = est_py_ms / t_nb_ms
            print(f"{M:>8} | {est_py_ms:>16.2f}* | {t_nb_ms:>21.2f} | {speedup:>9.1f}x | {'no check':>10}")

    print("=" * 76)
    print("* Extrapolated: cells x measured per-cell baseline; no parity check at these sizes.")
    print("Parity tolerance: max |dz| < 1e-5 on finite cells.")


if __name__ == "__main__":
    run_benchmark()
