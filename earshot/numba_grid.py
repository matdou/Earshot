"""Numba-accelerated parallel kinematics and spatial grid scoring for Earshot.

Fuses retarded-time raytracing, log-Doppler ratio interpolation, ring-base calculation,
and matched filter scanning into a multi-threaded OpenMP kernel via Numba parallel=True.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .adsb import blade_pass_range
from .kernel import _m3, scan
from .score import _upsampled


# Physical constants (speed of sound, ring spread floor) are not defined here: they come from earshot.locate
# (C, SD_FLOOR) and are passed into the kernels, so there is one source of truth.
ANGLES_8 = np.array([
    0.0,
    0.7853981633974483,
    1.5707963267948966,
    2.356194490192345,
    3.141592653589793,
    3.9269908169872414,
    4.71238898038469,
    5.497787143782138,
], dtype=np.float64)
COS_8 = np.cos(ANGLES_8)
SIN_8 = np.sin(ANGLES_8)
ZERO_SHIFT = np.zeros(1, dtype=np.int64)


@njit(nogil=True, cache=True)
def numba_closest_point(xyz: np.ndarray, ox: float, oy: float, oz: float) -> tuple[int, float]:
    """Return (index, distance_m) of the closest point in xyz (K, 3) to (ox, oy, oz) with zero allocations."""
    K = xyz.shape[0]
    best_k = 0
    best_d2 = 1e30
    for k in range(K):
        dx = xyz[k, 0] - ox
        dy = xyz[k, 1] - oy
        dz = xyz[k, 2] - oz
        d2 = dx * dx + dy * dy + dz * dz
        if d2 < best_d2:
            best_d2 = d2
            best_k = k
    return best_k, np.sqrt(best_d2)


@njit(nogil=True, cache=True)
def numba_min_horiz_dist(xyz: np.ndarray, cx: float, cy: float) -> float:
    """Return minimum horizontal distance from xyz (K, 3) to (cx, cy) with zero allocations."""
    K = xyz.shape[0]
    best_d2 = 1e30
    for k in range(K):
        dx = xyz[k, 0] - cx
        dy = xyz[k, 1] - cy
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
    return np.sqrt(best_d2)


@njit(nogil=True, cache=True)
def numba_upsample_track(t: np.ndarray, xyz: np.ndarray, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Upsample track (t, xyz) onto a uniform emission grid every `step` seconds."""
    t0 = t[0]
    t1 = t[t.shape[0] - 1]
    n = int(np.ceil((t1 - t0) / step))
    if n <= 0:
        return np.empty(0, dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    te = np.empty(n, dtype=np.float64)
    S = np.empty((n, 3), dtype=np.float64)
    M = t.shape[0]
    idx = 0
    for i in range(n):
        ti = t0 + i * step
        te[i] = ti
        while idx < M - 2 and t[idx + 1] < ti:
            idx += 1
        dt = t[idx + 1] - t[idx]
        w1 = (ti - t[idx]) / dt if dt > 0.0 else 0.0
        w0 = 1.0 - w1
        S[i, 0] = w0 * xyz[idx, 0] + w1 * xyz[idx + 1, 0]
        S[i, 1] = w0 * xyz[idx, 1] + w1 * xyz[idx + 1, 1]
        S[i, 2] = w0 * xyz[idx, 2] + w1 * xyz[idx + 1, 2]
    return te, S


@njit(nogil=True, cache=True)
def numba_bright_curve(
    S: np.ndarray,
    te: np.ndarray,
    O: np.ndarray,
    start_utc: float,
    sp_t0: float,
    sp_t_last: float,
    sp_dt: float,
    sp_nt: int,
    m3: np.ndarray,
    f0_grid: np.ndarray,
    f_first: float,
    df: float,
    shifts: np.ndarray,
    c: float,
    r_max: float = 9000.0,
    n_harm: int = 2,
) -> tuple[np.ndarray, float]:
    """Evaluate brightness along the audible part of a predicted flight curve.

    Returns:
        (b_shifts, rmin): best log-power per shift (shape n_shifts), and minimum slant range.
    """
    K = S.shape[0]
    n_shifts = shifts.shape[0]
    if K < 2:
        return np.full(n_shifts, np.nan), np.inf

    # 1. Kinematics (distances and retarded times)
    tr = np.empty(K, dtype=np.float64)
    rng = np.empty(K, dtype=np.float64)
    rmin = 1e9

    for k in range(K):
        dx = S[k, 0] - O[0]
        dy = S[k, 1] - O[1]
        dz = S[k, 2] - O[2]
        d = np.sqrt(dx * dx + dy * dy + dz * dz)
        rng[k] = d
        tr[k] = te[k] + d / c
        if d < rmin:
            rmin = d

    if rmin > r_max:
        return np.full(n_shifts, np.nan), rmin

    # 2. Derivative of retarded time (central differences)
    lr = np.empty(K, dtype=np.float64)
    lr[0] = -np.log((tr[1] - tr[0]) / (te[1] - te[0]))
    lr[K - 1] = -np.log((tr[K - 1] - tr[K - 2]) / (te[K - 1] - te[K - 2]))
    for k in range(1, K - 1):
        lr[k] = -np.log((tr[k + 1] - tr[k - 1]) / (te[k + 1] - te[k - 1]))

    # 3. Audible frame limits
    late = 0.0
    for k in range(K):
        t_prop = rng[k] / c
        if t_prop > late:
            late = t_prop

    i0 = max(0, int((te[0] - start_utc - sp_t0) / sp_dt) - 2)
    i1 = min(sp_nt, int((te[K - 1] + late - start_utc - sp_t0) / sp_dt) + 3)

    if i1 <= i0:
        return np.full(n_shifts, np.nan), np.inf

    # First pass: find rmin over the interpolated query times
    n_candidates = i1 - i0
    r_interp = np.full(n_candidates, np.nan, dtype=np.float64)
    lr_interp = np.full(n_candidates, np.nan, dtype=np.float64)
    ti_interp = np.empty(n_candidates, dtype=np.int64)

    idx = 0
    rmin = 1e9
    has_finite_r = False

    for i in range(n_candidates):
        n = i0 + i
        t = start_utc + sp_t0 + n * sp_dt
        ti_interp[i] = n
        if t < tr[0] or t > tr[K - 1]:
            continue
        while idx < K - 2 and tr[idx + 1] < t:
            idx += 1
        t0, t1 = tr[idx], tr[idx + 1]
        w1 = (t - t0) / (t1 - t0)
        w0 = 1.0 - w1
        rn = w0 * rng[idx] + w1 * rng[idx + 1]
        r_interp[i] = rn
        lr_interp[i] = w0 * lr[idx] + w1 * lr[idx + 1]
        if rn < rmin:
            rmin = rn
            has_finite_r = True

    if not has_finite_r:
        return np.full(n_shifts, np.nan), np.inf

    r_cut = min(r_max, max(1500.0, 2.0 * rmin))

    # Second pass: gather points within audible radius
    ti_buf = np.empty(n_candidates, dtype=np.int64)
    ratio_buf = np.empty(n_candidates, dtype=np.float64)
    n_pts = 0

    for i in range(n_candidates):
        rn = r_interp[i]
        lrn = lr_interp[i]
        if np.isfinite(lrn) and rn < r_cut:
            ti_buf[n_pts] = ti_interp[i]
            ratio_buf[n_pts] = np.exp(lrn)
            n_pts += 1

    if n_pts < 20:
        return np.full(n_shifts, np.nan), rmin

    best_scores = scan(m3, ti_buf[:n_pts], ratio_buf[:n_pts], f0_grid, f_first, df, shifts, n_harm)
    return best_scores, rmin


@njit(nogil=True, cache=True)
def numba_flight_zs_single(
    S: np.ndarray,
    te: np.ndarray,
    O: np.ndarray,
    start_utc: float,
    sp_t0: float,
    sp_t_last: float,
    sp_dt: float,
    sp_nt: int,
    m3: np.ndarray,
    f0_grid: np.ndarray,
    f_first: float,
    df: float,
    shifts: np.ndarray,
    c: float,
    ring_radius: float,
    sd_floor: float,
    n_harm: int = 2,
) -> tuple[np.ndarray, float, float, float]:
    """Compute spatial contrast z for one observer position O across shifts.

    Returns:
        (zs, rmin, mean_ring, std_ring)
    """
    n_shifts = shifts.shape[0]

    # 0. Candidate observer O across all shifts (also gives O's true closest range, returned even when the
    #    ring has too few finite views)
    b_O, rmin = numba_bright_curve(
        S, te, O, start_utc, sp_t0, sp_t_last, sp_dt, sp_nt,
        m3, f0_grid, f_first, df, shifts, c, 9000.0, n_harm,
    )

    # 1. 8 Ring points evaluated at zero shift
    ring_vals = np.empty(8, dtype=np.float64)
    n_finite = 0
    for i in range(8):
        O_ring = np.array([
            O[0] + ring_radius * COS_8[i],
            O[1] + ring_radius * SIN_8[i],
            O[2],
        ])
        b_ring, _ = numba_bright_curve(
            S, te, O_ring, start_utc, sp_t0, sp_t_last, sp_dt, sp_nt,
            m3, f0_grid, f_first, df, ZERO_SHIFT, c, 9000.0, n_harm,
        )
        val = b_ring[0]
        if np.isfinite(val):
            ring_vals[n_finite] = val
            n_finite += 1

    if n_finite < 6:
        return np.full(n_shifts, np.nan), rmin, np.nan, np.nan

    sum_r = 0.0
    for i in range(n_finite):
        sum_r += ring_vals[i]
    mean_ring = sum_r / n_finite

    var_r = 0.0
    for i in range(n_finite):
        diff = ring_vals[i] - mean_ring
        var_r += diff * diff
    std_ring = max(np.sqrt(var_r / n_finite), sd_floor)

    zs = np.empty(n_shifts, dtype=np.float64)
    for s in range(n_shifts):
        if np.isfinite(b_O[s]):
            zs[s] = (b_O[s] - mean_ring) / std_ring
        else:
            zs[s] = np.nan

    return zs, rmin, mean_ring, std_ring


@njit(parallel=True, nogil=True, cache=True)
def numba_flight_zs_grid_parallel(
    S: np.ndarray,
    te: np.ndarray,
    grid: np.ndarray,
    start_utc: float,
    sp_t0: float,
    sp_t_last: float,
    sp_dt: float,
    sp_nt: int,
    m3: np.ndarray,
    f0_grid: np.ndarray,
    f_first: float,
    df: float,
    shifts: np.ndarray,
    c: float,
    ring_radius: float,
    sd_floor: float,
    n_harm: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel evaluation of flight_zs across an entire M-cell spatial grid.

    Args:
        grid: (M, 3) array of [x, y, z] coordinates.

    Returns:
        (zs_grid, rmins):
            zs_grid of shape (M, n_shifts)
            rmins of shape (M,)
    """
    M = grid.shape[0]
    n_shifts = shifts.shape[0]
    zs_grid = np.empty((M, n_shifts), dtype=np.float64)
    rmins = np.empty(M, dtype=np.float64)

    for m in prange(M):
        O = np.array([grid[m, 0], grid[m, 1], grid[m, 2]])
        zs, rmin, _, _ = numba_flight_zs_single(
            S, te, O, start_utc, sp_t0, sp_t_last, sp_dt, sp_nt,
            m3, f0_grid, f_first, df, shifts, c, ring_radius, sd_floor, n_harm,
        )
        rmins[m] = rmin
        for s in range(n_shifts):
            zs_grid[m, s] = zs[s]

    return zs_grid, rmins


def parallel_grid_flight_zs(
    sp,
    logpow: np.ndarray,
    seg,
    grid_coords: np.ndarray,
    start_utc: float,
    shifts_s: list[float] | np.ndarray | None = None,
    ring_radius: float = 1500.0,
    c: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """High-level Python API: score one aircraft track across all grid points in parallel.

    Args:
        sp: Spectrogram object with f and t arrays.
        logpow: Log-power spectrogram (n_f, n_t).
        seg: Flight segment.
        grid_coords: (M, 2) or (M, 3) candidate observer positions in meters.
        start_utc: Unix timestamp of the recording start.
        shifts_s: Slack timing shifts in seconds (default ev.SLACK_SHIFTS, as locate.flight_zs).
        c: speed of sound (default earshot.locate.C).

    Returns:
        (zs, rmins):
            zs: (M, n_shifts) standardized contrast scores.
            rmins: (M,) closest approach slant range in meters.
    """
    from . import evidence as ev
    from . import locate as L
    c = L.C if c is None else c
    m3 = _m3(logpow)
    te, S = _upsampled(seg)

    sp_dt = float(sp.t[1] - sp.t[0])
    shifts_s = ev.SLACK_SHIFTS if shifts_s is None else shifts_s
    shifts_frames = np.round(np.asarray(shifts_s, float) / sp_dt).astype(np.int64)

    rng = blade_pass_range(seg.type)
    f0_grid = (
        np.arange(rng[0] * 0.85, rng[1] * 1.15, 0.5)
        if rng
        else np.arange(50.0, 300.0, 0.5)
    )

    grid_coords = np.atleast_2d(np.asarray(grid_coords, dtype=np.float64))
    M = len(grid_coords)
    if grid_coords.shape[1] == 2:
        grid_3d = np.column_stack([grid_coords, np.full(M, 1.5)])
    else:
        grid_3d = np.asarray(grid_coords, dtype=np.float64)

    zs, rmins = numba_flight_zs_grid_parallel(
        S=S,
        te=te,
        grid=grid_3d,
        start_utc=float(start_utc),
        sp_t0=float(sp.t[0]),
        sp_t_last=float(sp.t[-1]),
        sp_dt=sp_dt,
        sp_nt=len(sp.t),
        m3=m3,
        f0_grid=f0_grid,
        f_first=float(sp.f[0]),
        df=float(sp.f[1] - sp.f[0]),
        shifts=shifts_frames,
        c=float(c),
        ring_radius=float(ring_radius),
        sd_floor=float(L.SD_FLOOR),
        n_harm=2,
    )
    return zs, rmins
