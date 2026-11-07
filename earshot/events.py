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
from scipy.optimize import least_squares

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
    t_cpa_sd: float  # 1-sigma uncertainty of t_cpa from the fit (s); large for short fragments
    t: np.ndarray  # ridge sample times (s since first sample)
    y: np.ndarray  # ridge log-frequency

    def to_dict(self):
        d = asdict(self)
        d["t"], d["y"] = self.t.tolist(), self.y.tolist()
        return d


def _fit(t, y, f_scale=0.003):
    """Straight-pass fit with a robust (soft L1) loss: frames where the traced path wandered onto
    another source do not drag the fit. Returns (params, rms over inlier frames) or None."""
    lo = [np.log(30), 20, 100, t.min() - 30]
    hi = [np.log(600), 180, 12000, t.max() + 30]
    best = None
    for t0 in np.linspace(t.min() + 10, t.max() - 10, 4):
        for v, d in ((60.0, 1500.0), (100.0, 4000.0)):
            p0 = np.clip([np.median(y), v, d, t0], lo, hi)
            try:
                r = least_squares(lambda p: R.flyby_logf(t, *p) - y, p0, bounds=(lo, hi), loss="soft_l1",
                                  f_scale=f_scale, max_nfev=400)
            except Exception:
                continue
            res = np.abs(r.fun)
            inl = res < 3 * f_scale
            if inl.sum() < 10:
                continue
            cost = r.cost
            if best is None or cost < best[2]:
                J = r.jac[inl]
                s2 = float(np.mean(res[inl] ** 2))
                try:
                    sd_t0 = float(np.sqrt(np.linalg.inv(J.T @ J)[3, 3] * s2))
                except np.linalg.LinAlgError:
                    sd_t0 = np.inf
                best = (r.x, float(np.sqrt(s2)), cost, inl, sd_t0)
    if best is None:
        return None
    return best[0], best[1], best[3], best[4]


def detect(sp: Spectrogram, cfg: DetectConfig = DetectConfig(), n_ridges=8, min_strength=0.8, max_rms=0.006,
           min_swing=0.02, stationary_s=20.0, v_min=30.0, d_min=100.0, on_thr=1.5, min_points=25):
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
            path, _ = R.viterbi_ridge(G, max_jump=4)  # close passes sweep fast (~2 % per hop)
            val = G[path, np.arange(len(path))]
            # suppress this ridge for the next pass
            for o in range(-3, 4):
                G[np.clip(path + o, 0, len(lf) - 1), np.arange(len(path))] = np.log(1e-3)
            on = val > on_thr  # frames where the ridge stands out above the local median
            if on.sum() < min_points:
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
            tt, yy = tt[fit[2]], yy[fit[2]]  # keep inlier frames: the sweep itself
            if len(tt) < min_points:
                continue
            sd_t0 = fit[3]
            fit = fit[:2]
            p, rms = fit
            strength = float(np.mean(G0[np.clip(np.searchsorted(lf, np.exp(yy)), 0, len(lf) - 1), np.searchsorted(t, tt)]))
            if (rms > max_rms or strength < min_strength or not (tt.min() <= p[3] <= tt.max())
                    or p[1] < v_min or p[2] < d_min):
                continue
            out.append(Event(float(p[3]), float(np.exp(p[0])), float(p[1]), float(p[2]), strength, rms,
                             float(min(sd_t0, 1e3)), tt, yy))
    # de-duplicate: a fragment is dropped when most of its ridge points lie on (or on a harmonic of)
    # a stronger event already kept
    out.sort(key=lambda e: -e.strength * len(e.t))
    kept = []
    for e in out:
        dup = False
        for k in kept:
            common, ia, ib = np.intersect1d(np.round(e.t, 1), np.round(k.t, 1), return_indices=True)
            if len(common) < 0.3 * len(e.t):
                continue
            dy = e.y[ia] - k.y[ib]
            for h in (0.0, np.log(2), -np.log(2), np.log(1.5), -np.log(1.5)):
                if np.mean(np.abs(dy - h) < 0.01) > 0.5:
                    dup = True
                    break
            if dup:
                break
        if not dup:
            kept.append(e)
    kept.sort(key=lambda e: e.t_cpa)
    return kept
