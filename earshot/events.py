"""Stage 3: find flyby events (Doppler sweeps) in a whitened spectrogram.

Per sliding window: log-frequency map -> up to N Viterbi ridges (each suppressed after it is
taken) -> straight-pass flyby fit (f0, v, d, t_cpa) on the ridge points -> plausibility gates
-> de-duplication across windows. The fitted parameters only seed later stages; localization
uses the ridge points and real trajectories, not these parameters.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit

from . import ridges as R
from .audio import Spectrogram
from .config import DetectConfig

BPO = 96


@dataclass
class Event:
    t_cpa: float  # s since first sample (heard closest approach)
    f0: float  # Hz at the measured harmonic (rest-frame estimate)
    v: float
    d: float
    strength: float
    rms: float
    t: np.ndarray  # ridge sample times (s since first sample)
    y: np.ndarray  # ridge log-frequency

    def to_dict(self):
        d = asdict(self)
        d["t"], d["y"] = self.t.tolist(), self.y.tolist()
        return d


def _fit(t, y):
    best = None
    for t0 in np.linspace(t.min() + 5, t.max() - 5, 6):
        for v in (50.0, 90.0):
            for d in (700.0, 2500.0, 6000.0):
                try:
                    p, _ = curve_fit(R.flyby_logf, t, y, p0=[np.median(y), v, d, t0],
                                     bounds=([np.log(30), 20, 100, t.min() - 30], [np.log(600), 180, 12000, t.max() + 30]),
                                     maxfev=3000)
                except Exception:
                    continue
                rms = float(np.sqrt(np.mean((y - R.flyby_logf(t, *p)) ** 2)))
                if best is None or rms < best[1]:
                    best = (p, rms)
    return best


def detect(sp: Spectrogram, cfg: DetectConfig = DetectConfig(), n_ridges=8, min_strength=0.8, max_rms=0.006,
           min_swing=0.02, stationary_s=20.0, v_min=30.0, d_min=300.0, on_thr=2.0):
    lo, hi = cfg.band
    out = []
    starts = np.arange(sp.t[0], sp.t[-1] - cfg.window_s / 2, cfg.step_s)
    for a in starts:
        f, t, W = sp.window(a, a + cfg.window_s, lo * 0.9, hi * 1.1)
        if len(t) < 40:
            continue
        lf, L = R.to_logf(f, W, lo, hi, BPO)
        G = np.log(np.maximum(L, 1e-3))
        # remove tones that stay put for ~stationary_s (machinery, hum): a Doppler sweep crosses a
        # log-frequency bin in a few frames, so a running temporal median does not contain it
        k = int(stationary_s / (t[1] - t[0])) | 1
        G = G - median_filter(G, size=(1, k), mode="nearest")
        G0 = G.copy()
        for _ in range(n_ridges):
            path, _ = R.viterbi_ridge(G, max_jump=3)
            val = G[path, np.arange(len(path))]
            # suppress this ridge for the next pass
            for o in range(-3, 4):
                G[np.clip(path + o, 0, len(lf) - 1), np.arange(len(path))] = np.log(1e-3)
            on = val > on_thr  # frames where the ridge stands out above the local median
            if on.sum() < 30:
                continue
            tt = t[on]
            yy = R.refine_peak(lf, L, path)[on]
            # Doppler sweeps go down: approach above, recede below
            swing = np.percentile(yy, 95) - np.percentile(yy, 5)
            if swing < min_swing:
                continue
            fit = _fit(tt, yy)
            if fit is None:
                continue
            # robust refit: drop frames where the path jumped to another source
            for _ in range(2):
                keep = np.abs(yy - R.flyby_logf(tt, *fit[0])) < max(3 * fit[1], 0.006)
                if keep.sum() < 30:
                    break
                tt, yy = tt[keep], yy[keep]
                fit = _fit(tt, yy) or fit
            if len(tt) < 30:
                continue
            p, rms = fit
            strength = float(np.mean(G0[np.clip(np.searchsorted(lf, np.exp(yy)), 0, len(lf) - 1), np.searchsorted(t, tt)]))
            if (rms > max_rms or strength < min_strength or not (tt.min() <= p[3] <= tt.max())
                    or p[1] < v_min or p[2] < d_min):
                continue
            out.append(Event(float(p[3]), float(np.exp(p[0])), float(p[1]), float(p[2]), strength, rms, tt, yy))
    # de-duplicate: same sweep seen from overlapping windows
    out.sort(key=lambda e: -e.strength * len(e.t))
    kept = []
    for e in out:
        if any(abs(e.t_cpa - k.t_cpa) < 25 and abs(np.log(e.f0 / k.f0)) < 0.04 for k in kept):
            continue
        kept.append(e)
    kept.sort(key=lambda e: e.t_cpa)
    return kept
