"""Stage 4: score a predicted Doppler curve against the whitened spectrogram.

`predict_curve` gives log(f_obs/f0) vs recording time for one flight at one microphone position
(exact retarded time on the real trajectory). `brightness` scores it as the mean whitened log-power
under the curve, maximised over f0 (and harmonic), small time shifts and f0 scale.
"""
from __future__ import annotations

import numpy as np

from .audio import Spectrogram
from .config import ScoreConfig
from .physics import C0, received_log_ratio


def predict_curve(seg, O, start_utc, t_rec, c=C0, W=None):
    """log Doppler ratio at recording times t_rec (s since first sample), NaN where undefined."""
    te = np.arange(seg.t[0], seg.t[-1], 0.5)
    S = np.stack([np.interp(te, seg.t, seg.xyz[:, k]) for k in range(3)], 1)
    tr, lr = received_log_ratio(S, te, np.asarray(O, float), c, W)
    rng = np.linalg.norm(S - O, axis=1)
    t = start_utc + t_rec
    out = np.interp(t, tr[0], lr[0], left=np.nan, right=np.nan)
    r = np.interp(t, tr[0], rng, left=np.nan, right=np.nan)
    return out, r


def _sample(sp: Spectrogram, t_rec, freqs, logpow, halfwidth_bins=1):
    """Max log-power within +-halfwidth_bins of each curve point (tolerates sub-bin f0 error)."""
    ti = np.clip(np.round((t_rec - sp.t[0]) / (sp.t[1] - sp.t[0])).astype(int), 0, len(sp.t) - 1)
    df = sp.f[1] - sp.f[0]
    fc = np.round((freqs - sp.f[0]) / df).astype(int)
    v = np.full(freqs.shape, -np.inf)
    for o in range(-halfwidth_bins, halfwidth_bins + 1):
        fi = fc + o
        ok = (fi >= 0) & (fi < len(sp.f))
        cand = np.full(freqs.shape, -np.inf)
        cand[ok] = logpow[fi[ok], ti[ok]]
        v = np.maximum(v, cand)
    v[~np.isfinite(v)] = np.nan
    return v


def brightness(sp: Spectrogram, lr, t_rec, f0_grid, harmonics=(1,), logpow=None, r=None, r_max=8000.0, halfwidth_bins=1):
    """Best mean whitened log-power along the curve over a grid of fundamental frequencies.
    Returns (score, best_f0, best_harmonic_set_index)."""
    if logpow is None:
        logpow = np.log(np.maximum(sp.W, 1e-3))
    m = np.isfinite(lr)
    if r is not None:
        m &= r < r_max
    if m.sum() < 10:
        return -np.inf, np.nan
    tt, ratio = t_rec[m], np.exp(lr[m])
    best, bf = -np.inf, np.nan
    for f0 in f0_grid:
        vals = []
        for h in harmonics:
            v = _sample(sp, tt, f0 * h * ratio, logpow, halfwidth_bins)
            vals.append(v)
        v = np.nanmean(np.stack(vals), 0)
        if np.isfinite(v).sum() < 10:
            continue
        s = float(np.nanmean(v))
        if s > best:
            best, bf = s, f0
    return best, bf
