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


def _brightness(logpow, sp, t_rec, lr, f0_grid, harmonics=(1, 2)):
    df = sp.f[1] - sp.f[0]
    ti = np.clip(np.round((t_rec - sp.t[0]) / (sp.t[1] - sp.t[0])).astype(int), 0, len(sp.t) - 1)
    ratio = np.exp(lr)
    best = -np.inf
    for f0 in f0_grid:
        vals = []
        for h in harmonics:
            fc = np.round((f0 * h * ratio - sp.f[0]) / df).astype(int)
            v = np.full(len(fc), -np.inf)
            for o in (-1, 0, 1):
                fi = fc + o
                ok = (fi >= 0) & (fi < len(sp.f))
                cand = np.full(len(fc), -np.inf)
                cand[ok] = logpow[fi[ok], ti[ok]]
                v = np.maximum(v, cand)
            vals.append(v)
        v = np.mean(vals, 0)
        v = v[np.isfinite(v)]
        if len(v) >= 10:
            best = max(best, float(v.mean()))
    return best


def flight_evidence(sp, logpow, seg, O, start, c=343.0, r_max=9000.0, shifts=(-120, -90, -60, -40, 40, 60, 90, 120)):
    """z-score of the brightness along the predicted curve against time-shifted copies, and its range."""
    lr, r = predict_curve(seg, O, start, sp.t, c=c)
    m = np.isfinite(lr) & (r < r_max)
    if m.sum() < 20:
        return np.nan, np.nan
    rng = blade_pass_range(seg.type)
    f0_grid = np.arange(rng[0] * 0.85, rng[1] * 1.15, 0.5) if rng else np.arange(50.0, 300.0, 0.5)
    b = _brightness(logpow, sp, sp.t[m], lr[m], f0_grid)
    null = []
    for s in shifts:
        lr_s, r_s = predict_curve(seg, O, start + s, sp.t, c=c)
        ms = np.isfinite(lr_s) & (r_s < r_max)
        if ms.sum() >= 20:
            null.append(_brightness(logpow, sp, sp.t[ms], lr_s[ms], f0_grid))
    null = np.array([v for v in null if np.isfinite(v)])
    if len(null) < 4:
        return np.nan, float(np.nanmin(r))
    return float((b - null.mean()) / (null.std() + 1e-6)), float(np.nanmin(r))
