"""The Doppler curve a flight draws in a recording made at a given place.

`predict_curve` gives log(f_observed / f_emitted) and the slant range at each recording time, with the sound's
travel time on the real trajectory (earshot.physics.received_log_ratio).
"""
from __future__ import annotations

import numpy as np

from .physics import C0, received_log_ratio


_TRACK = {}  # id(seg) -> (seg, te, S): the last flight asked for (one flight is scored from many places in a row)


def _upsampled(seg):
    """The track every 0.5 s: (emission times, positions)."""
    hit = _TRACK.get(id(seg))
    if hit is None or hit[0] is not seg:
        te = np.arange(seg.t[0], seg.t[-1], 0.5)
        S = np.stack([np.interp(te, seg.t, seg.xyz[:, k]) for k in range(3)], 1)
        _TRACK.clear()
        hit = _TRACK[id(seg)] = (seg, te, S)
    return hit[1], hit[2]


def predict_curve(seg, O, start_utc, t_rec, c=C0, W=None):
    """log Doppler ratio at recording times t_rec (s since first sample), NaN where undefined."""
    te, S = _upsampled(seg)
    tr, lr = received_log_ratio(S, te, np.asarray(O, float), c, W)
    rng = np.linalg.norm(S - O, axis=1)
    t = start_utc + t_rec
    out = np.interp(t, tr[0], lr[0], left=np.nan, right=np.nan)
    r = np.interp(t, tr[0], rng, left=np.nan, right=np.nan)
    return out, r
