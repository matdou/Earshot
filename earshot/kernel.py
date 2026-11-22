"""Compiled inner loop: how bright is the spectrogram along a predicted Doppler curve?

For a curve (frame index and Doppler ratio per point) and each candidate source frequency f0, the mean whitened
log power along the curve, harmonics 1 and 2 averaged, each sample the max over +-1 frequency bin. A point counts
only if every harmonic falls inside the band; an f0 needs at least 10 points. The best f0 is returned, for the
curve as predicted and for the same curve read `shift` frames earlier (timing error of the track).
"""
import numpy as np
from numba import njit


def max3(logpow):
    """logpow[f, t] -> array [t, f + 2]: max over +-1 frequency bin, one -inf column each side, time-major so
    that the samples of one curve point are neighbours in memory."""
    p = np.full((logpow.shape[0] + 4, logpow.shape[1]), -np.inf)
    p[2:-2] = logpow
    return np.ascontiguousarray(np.maximum(np.maximum(p[:-2], p[1:-1]), p[2:]).T)


@njit(cache=True, nogil=True)
def scan(m3, ti, ratio, f0_grid, f_first, df, shifts, n_harm):
    """Best mean power along the curve over f0, for each shift (frames). m3 from max3; ti = frame of each curve
    point (may lie outside the recording once shifted); ratio = observed / emitted frequency at each point."""
    n_t, n_f = m3.shape
    n_s, n_a = len(shifts), len(f0_grid)
    tot = np.zeros((n_s, n_a))
    cnt = np.zeros((n_s, n_a), np.int64)
    fi = np.empty(n_harm, np.int64)
    for n in range(len(ti)):
        for a in range(n_a):
            ok = True
            for h in range(n_harm):
                j = int(np.rint((f0_grid[a] * (h + 1) * ratio[n] - f_first) / df)) + 1
                if j < 0 or j >= n_f:
                    ok = False
                    break
                fi[h] = j
            if not ok:
                continue
            for s in range(n_s):
                t = ti[n] - shifts[s]
                if t < 0 or t >= n_t:
                    continue
                v = 0.0
                for h in range(n_harm):
                    v += m3[t, fi[h]]
                if v > -np.inf:
                    tot[s, a] += v
                    cnt[s, a] += 1
    best = np.full(n_s, -np.inf)
    for s in range(n_s):
        for a in range(n_a):
            if cnt[s, a] >= 10:
                b = tot[s, a] / (n_harm * cnt[s, a])
                if b > best[s]:
                    best[s] = b
    return best


import threading

_M3 = {}  # id(logpow) -> (logpow, max3(logpow)), most recent last; several recordings (run_one alternates hours)
_M3_MAX = 12  # a stream is <= 10 hours; ~30 MB each for a 40-450 Hz hour
_M3_LOCK = threading.Lock()
_ZERO = np.zeros(1, np.int64)


def _m3(logpow):
    """max3(logpow), cached per spectrogram (identity checked, so a reused id never returns a stale array); keeps
    the _M3_MAX most recently used."""
    hit = _M3.get(id(logpow))
    if hit is not None and hit[0] is logpow:
        return hit[1]
    with _M3_LOCK:
        hit = _M3.get(id(logpow))
        if hit is None or hit[0] is not logpow:
            hit = (logpow, max3(logpow))
            _M3.pop(id(logpow), None)
            while len(_M3) >= _M3_MAX:
                _M3.pop(next(iter(_M3)))
            _M3[id(logpow)] = hit
        return hit[1]


def brightness(logpow, sp, t_rec, lr, f0_grid, harmonics=(1, 2)):
    """Best mean log power over f0 along the curve (recording times t_rec, log Doppler ratio lr)."""
    dt = sp.t[1] - sp.t[0]
    ti = np.clip(np.round((t_rec - sp.t[0]) / dt).astype(np.int64), 0, len(sp.t) - 1)
    return float(scan(_m3(logpow), ti, np.exp(lr), np.asarray(f0_grid, float), float(sp.f[0]), float(sp.f[1] - sp.f[0]), _ZERO,
                      len(harmonics))[0])


def brightness_shifts(logpow, sp, t_rec, lr, f0_grid, shifts_s, harmonics=(1, 2)):
    """`brightness` of the same curve read each of `shifts_s` seconds earlier in the recording (the curve of
    start + d is the curve of start read d seconds earlier). One value per shift; -inf if under 10 points."""
    dt = sp.t[1] - sp.t[0]
    ti = np.round((t_rec - sp.t[0]) / dt).astype(np.int64)
    k = np.round(np.asarray(shifts_s, float) / dt).astype(np.int64)
    return scan(_m3(logpow), ti, np.exp(lr), np.asarray(f0_grid, float), float(sp.f[0]), float(sp.f[1] - sp.f[0]), k, len(harmonics))
