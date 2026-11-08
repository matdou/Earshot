"""Broadband loudness evidence (jets are rarely tonal but are loud at closest approach).

`Loudness` holds the recording's smoothed broadband level and its peaks. `score` returns a
log-likelihood ratio for a candidate (place, start): each jet passing within r_near scores
log(p_hit / p_chance) if a loudness peak lies within tol of its predicted heard closest approach,
and log((1 - p_hit) / (1 - p_chance)) if not. Defaults come from the Oyster Bay audit
(11 of 14 jets within 3 km on a peak; a random time lands on a peak 15 % of the time) and are to be
re-estimated on other recordings.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from .adsb import engine_class
from .physics import C0


@dataclass
class Loudness:
    t: np.ndarray
    db: np.ndarray
    peaks: np.ndarray

    @classmethod
    def from_audio(cls, x, fs, band=(300.0, 3000.0), hop=0.5, smooth_s=6.0, min_prom_db=3.0):
        sos = butter(4, band, btype="band", fs=fs, output="sos")
        y = sosfiltfilt(sos, x)
        n = int(hop * fs)
        frames = len(y) // n
        db = 10 * np.log10((y[: frames * n].reshape(frames, n) ** 2).mean(1) + 1e-12)
        db = uniform_filter1d(db, int(smooth_s / hop))
        w = int(60 / hop)
        win = np.lib.stride_tricks.sliding_window_view(np.pad(db, w, mode="edge"), 2 * w + 1)
        base = np.median(win, axis=1)
        t = (np.arange(frames) + 0.5) * hop
        pk, _ = find_peaks(db - base, height=min_prom_db, distance=int(20 / hop))
        return cls(t, db, t[pk])

    def save(self, path):
        np.savez(path, t=self.t, db=self.db, peaks=self.peaks)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["t"], d["db"], d["peaks"])


def heard_cpa(seg, O, c=C0):
    """Heard closest-approach time (unix) and slant range of a flight at microphone O."""
    d = np.linalg.norm(seg.xyz - O, axis=1)
    k = int(np.argmin(d))
    return seg.t[k] + d[k] / c, float(d[k])


def score(ld: Loudness, segs, O, start, r_near=3000.0, tol=10.0, p_hit=0.8, p_chance=0.15, c=C0,
          classes=("jet",)):
    """Log-likelihood ratio of the loudness peaks given (place O, start) vs. peaks unrelated to traffic.
    classes=None: segs are already filtered (skips the per-call engine-class lookup)."""
    s = 0.0
    hits = misses = 0
    dur = ld.t[-1]
    for seg in segs:
        if classes is not None and engine_class(seg.type) not in classes:
            continue
        h, r = heard_cpa(seg, O, c)
        h -= start
        if r > r_near or not (tol <= h <= dur - tol):
            continue
        if np.any(np.abs(ld.peaks - h) < tol):
            s += np.log(p_hit / p_chance)
            hits += 1
        else:
            s += np.log((1 - p_hit) / (1 - p_chance))
            misses += 1
    return s, hits, misses
