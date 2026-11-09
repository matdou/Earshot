"""Track-before-detect evidence: is there energy along a flight's predicted Doppler curve?

For one flight at a candidate (microphone, start): the predicted log-frequency curve is scanned over
f0 (within the flight's blade-pass range when known), and the brightness (mean whitened log power,
max over +-1 bin, harmonics 1 and 2 averaged) is compared with the same curve shifted in time by
`shifts` seconds, which gives a per-flight null. Returns a z-score. No detection threshold is
applied to the audio, so faint flybys still count.
"""
from __future__ import annotations

import numpy as np

from .adsb import blade_pass_range
from .score import predict_curve


def _brightness(logpow, sp, t_rec, lr, f0_grid, harmonics=(1, 2), drifts=(0.0,)):
    """Best mean log power along the curve over f0 and linear tone drifts (fraction over the pass)."""
    best = -np.inf
    tn = (t_rec - t_rec.mean()) / max(1.0, np.ptp(t_rec) / 2)
    for d in drifts:
        b = _brightness_fixed(logpow, sp, t_rec, lr + d * tn, f0_grid, harmonics)
        best = max(best, b)
    return best


_MAX3 = {}  # id(logpow) -> (logpow, max over +-1 frequency bin, padded by one -inf row each side)


def _max3(logpow):
    hit = _MAX3.get(id(logpow))
    if hit is None or hit[0] is not logpow:
        p = np.full((logpow.shape[0] + 4, logpow.shape[1]), -np.inf)
        p[2:-2] = logpow
        hit = (logpow, np.maximum(np.maximum(p[:-2], p[1:-1]), p[2:]))  # row j <-> bin j - 1
        _MAX3.clear()
        _MAX3[id(logpow)] = hit
    return hit[1]


def _brightness_fixed(logpow, sp, t_rec, lr, f0_grid, harmonics=(1, 2)):
    """Vectorised over f0: for each f0, mean over the curve of the harmonic-averaged power (max over
    +-1 bin); points where a harmonic falls outside the band are dropped; needs >= 10 points."""
    df = sp.f[1] - sp.f[0]
    ti = np.clip(np.round((t_rec - sp.t[0]) / (sp.t[1] - sp.t[0])).astype(int), 0, len(sp.t) - 1)
    ratio = np.exp(lr)
    m3 = _max3(logpow)
    best = -np.inf
    # Batch frequencies to remove the Python loop without building an unbounded
    # frequency x time matrix for long recordings. Preserve the original rule:
    # a frame counts only if every harmonic has a finite neighbourhood sample.
    f0_grid = np.asarray(f0_grid)
    batch = max(1, min(64, 262144 // max(1, len(t_rec))))
    for first in range(0, len(f0_grid), batch):
        f0 = f0_grid[first:first + batch, None]
        vals = []
        for h in harmonics:
            fc = np.round((f0 * h * ratio[None, :] - sp.f[0]) / df).astype(int)
            fi = fc + 1
            ok = (fi >= 0) & (fi < m3.shape[0])
            v = np.where(ok, m3[np.clip(fi, 0, m3.shape[0] - 1), ti[None, :]], -np.inf)
            vals.append(v)
        v = np.mean(vals, 0)
        finite = np.isfinite(v)
        count = finite.sum(axis=1)
        scores = np.where(finite, v, 0.0).sum(axis=1) / np.maximum(1, count)
        if np.any(count >= 10):
            best = max(best, float(scores[count >= 10].max()))
    return best


def brightness_shifts(logpow, sp, t_rec, lr, f0_grid, shifts_s, harmonics=(1, 2)):
    """_brightness_fixed of the same curve moved earlier in the recording by each of `shifts_s` seconds (the
    curve of start + d is the curve of start read d seconds earlier), all shifts in one vectorised pass.
    Points that leave the recording are dropped; a shift needs >= 10 valid points. Returns one value per shift."""
    dt = sp.t[1] - sp.t[0]
    df = sp.f[1] - sp.f[0]
    nT = len(sp.t)
    k = np.round(np.asarray(shifts_s, float) / dt).astype(int)
    ti0 = np.round((t_rec - sp.t[0]) / dt).astype(int)
    ti = ti0[None, :] - k[:, None]                                    # S x N
    inside = (ti >= 0) & (ti < nT)
    tic = np.clip(ti, 0, nT - 1)
    ratio = np.exp(lr)
    m3 = _max3(logpow)
    f0_grid = np.asarray(f0_grid)
    S, N = ti.shape
    best = np.full(S, -np.inf)
    batch = max(1, min(64, 262144 // max(1, S * N)))
    for first in range(0, len(f0_grid), batch):
        f0 = f0_grid[first:first + batch, None]
        tot = None
        okall = None
        for h in harmonics:
            fi = np.round((f0 * h * ratio[None, :] - sp.f[0]) / df).astype(int) + 1     # F x N
            ok = (fi >= 0) & (fi < m3.shape[0])
            v = m3[np.clip(fi, 0, m3.shape[0] - 1)[None, :, :], tic[:, None, :]]        # S x F x N
            okh = ok[None, :, :] & inside[:, None, :] & np.isfinite(v)
            tot = v if tot is None else tot + v
            okall = okh if okall is None else okall & okh
        count = okall.sum(axis=2)
        scores = np.where(okall, tot, 0.0).sum(axis=2) / (len(harmonics) * np.maximum(1, count))
        scores = np.where(count >= 10, scores, -np.inf)
        best = np.maximum(best, scores.max(axis=1))
    return best


def flight_evidence(sp, logpow, seg, O, start, c=343.0, r_max=9000.0, shifts=(-120, -90, -60, -40, 40, 60, 90, 120),
                    drifts=(0.0,)):
    """z-score of the brightness along the predicted curve against time-shifted copies, and its range."""
    lr, r = predict_curve(seg, O, start, sp.t, c=c)
    if not np.isfinite(r).any():
        return np.nan, np.nan
    r_win = min(r_max, max(1500.0, 2.0 * float(np.nanmin(r))))  # the audible part around closest approach
    m = np.isfinite(lr) & (r < r_win)
    if m.sum() < 20:
        return np.nan, np.nan
    rng = blade_pass_range(seg.type)
    f0_grid = np.arange(rng[0] * 0.85, rng[1] * 1.15, 0.5) if rng else np.arange(50.0, 300.0, 0.5)
    b = _brightness(logpow, sp, sp.t[m], lr[m], f0_grid, drifts=drifts)
    null = []
    for s in shifts:
        lr_s, r_s = predict_curve(seg, O, start + s, sp.t, c=c)
        ms = np.isfinite(lr_s) & (r_s < r_win)
        if ms.sum() >= 20:
            null.append(_brightness(logpow, sp, sp.t[ms], lr_s[ms], f0_grid, drifts=drifts))
    null = np.array([v for v in null if np.isfinite(v)])
    if len(null) < 4:
        return np.nan, float(np.nanmin(r))
    return float((b - null.mean()) / (null.std() + 1e-6)), float(np.nanmin(r))


def extra_flyby_llr(sp, logpow, segs, O, start, event_times, c=343.0, r_max=9000.0, z_thr=4.0,
                    p_hit=0.3, p_chance=0.06, trim=None):
    """Log-likelihood ratio from prop/rotor flights other than the detected events.

    Each flight passing within r_max (and not heard within 60 s of a detected event) is tested with
    flight_evidence. Found (z > z_thr): log(p_hit / p_chance); not found: log((1-p_hit)/(1-p_chance)).
    Defaults: p_chance = 0.06 measured over 1,090 flight tests at 68 wrong candidates on the Oyster
    Bay recording; p_hit = 0.3 is a rough rate for non-event props within 9 km at the truth (1 of 4).
    `trim(seg, O)` optionally shortens a track to its closest-approach window (for speed).
    Returns (llr, found, n_tested).
    """
    llr, found, n = 0.0, [], 0
    for s in segs:
        if np.linalg.norm(s.xyz[:, :2] - O[:2], axis=1).min() > r_max:
            continue
        seg = trim(s, O) if trim else s
        z, rmin = flight_evidence(sp, logpow, seg, O, start, c=c, r_max=r_max)
        if not np.isfinite(z):
            continue
        k = int(np.argmin(np.linalg.norm(seg.xyz - O, axis=1)))
        heard = seg.t[k] + rmin / c - start
        if any(abs(heard - t) < 60 for t in event_times):
            continue
        n += 1
        if z > z_thr:
            llr += np.log(p_hit / p_chance)
            found.append(f"{s.type}@{rmin:.0f}m z{z:.1f}")
        else:
            llr += np.log((1 - p_hit) / (1 - p_chance))
    return float(llr), found, n
