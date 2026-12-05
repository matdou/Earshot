"""Simple detector: find a flight's predicted Doppler curve in the spectrogram.

1. Theory: from the ADS-B track and a listening point O, the frequency heard at each moment is f0 * h * r(t)
   (r = Doppler ratio, h = harmonic). This gives a curve (a template) in time x frequency. We keep the frames
   within +-ANGLE degrees of closest approach, where the curve bends (the flat tails look like any steady line).
2. Spectrogram: log power, minus each bin's median over the recording, minus the mean of the bands just beside
   each bin (`contrast map`): a tone is bright against its neighbours, broadband noise is not.
3. Search: slide the template over every moment of the recording and every f0 of a grid. Score at a moment =
   mean contrast along the curve (over frames and harmonics). Best moment = where the curve fits best.
4. Result: the best moment, its score, and `peak` = how far that score stands above the scores at all the other
   moments of the recording (in robust standard deviations): a real match stands out, a wrong curve does not.

`find(sp, seg, O, start)` does all of it for one flight. Everything is in recording time (s since first sample).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .contrast import C, Spec, detector_class, f0_grid
from .score import predict_curve

ANGLE = 60.0   # keep frames within +-ANGLE degrees of closest approach (seen from O)
SIDE_HZ = 30.0  # off bands: [SIDE_HZ/2, SIDE_HZ] Hz on each side of every bin
SLACK = 1.0  # s of clock tolerance around the ADS-B moment for score_expected
MAX_FRAMES = 600  # longest template (frames of 0.128 s): 77 s


def contrast_map(sp: Spec, side_hz=SIDE_HZ):
    """K[t, f] = P[t, f] - mean of P over the bins between side_hz/2 and side_hz away on both sides."""
    a, b = max(1, int(round(side_hz / 2 / sp.df))), max(2, int(round(side_hz / sp.df)))
    Cm, nf = sp.C, sp.nf
    f = np.arange(nf)
    lo1, lo2 = np.clip(f - b, 0, nf), np.clip(f - a + 1, 0, nf)  # [f-b, f-a]
    hi1, hi2 = np.clip(f + a, 0, nf), np.clip(f + b + 1, 0, nf)  # [f+a, f+b]
    n = np.maximum((lo2 - lo1) + (hi2 - hi1), 1)
    off = (Cm[:, lo2] - Cm[:, lo1] + Cm[:, hi2] - Cm[:, hi1]) / n
    K = sp.P - off
    K[:, : b + 1] = np.nan  # edges: no band on one side
    K[:, nf - b - 1:] = np.nan
    return np.nan_to_num(K, nan=0.0).astype(np.float32)


def template(sp: Spec, seg, O, start, angle=ANGLE):
    """(frame times, Doppler ratios, time of closest approach) of the curve heard at O, or None.
    Frames: the spectrogram's frames within +-angle degrees of closest approach (slant <= CPA slant / cos(angle))."""
    t = sp.t
    lr, rng = predict_curve(seg, np.asarray(O, float), start, t, c=C)
    ok = np.isfinite(lr) & np.isfinite(rng)
    if ok.sum() < 8:
        return None
    i0 = int(np.argmin(np.where(ok, rng, np.inf)))
    ok &= rng <= rng[i0] / np.cos(np.radians(angle))
    idx = np.flatnonzero(ok)
    if len(idx) < 8:
        return None
    if len(idx) > MAX_FRAMES:  # very close pass: keep the centre
        k = np.searchsorted(idx, i0)
        idx = idx[max(0, k - MAX_FRAMES // 2): max(0, k - MAX_FRAMES // 2) + MAX_FRAMES]
    return t[idx], np.exp(lr[idx]), float(t[i0])


@njit(parallel=True, cache=True)
def _scan(K, rows, j, B, valid):
    """S[i, g] = mean over template frames m and harmonics h of K[rows[i] + j[m], B[m, g, h]] (B valid)."""
    nt = K.shape[0]
    M, G, H = B.shape
    S = np.full((len(rows), G), np.nan, np.float32)
    for i in prange(len(rows)):
        k = rows[i]
        if k < 0 or k + j[-1] >= nt:
            continue
        for g in range(G):
            acc = 0.0
            n = 0
            for m in range(M):
                row = k + j[m]
                for h in range(H):
                    if valid[m, g, h]:
                        acc += K[row, B[m, g, h]]
                        n += 1
            if n > 0:
                S[i, g] = acc / n
    return S


@dataclass
class Match:
    score: float        # mean contrast along the curve at the best moment (log power, ~0 for noise)
    peak: float         # (score - median over moments) / robust sd over moments
    t_found: float      # recording time of closest approach at the best moment
    t_expected: float   # recording time of closest approach predicted from the ADS-B clock
    f0: float           # best emitted frequency (Hz)
    score_expected: float  # best score (over f0) at the moment predicted by the ADS-B clock, +-SLACK s
    seconds: float      # run time of the search
    n_frames: int

    @property
    def dt(self):
        return self.t_found - self.t_expected


COARSE = 4  # coarse search: every 4th moment (0.5 s) with every 2nd template frame, then full resolution near the best


def scan(sp: Spec, K, tw, r, F0, nh, rows, every=1):
    """Score map (rows x f0): the template (tw, r) moved so that its first frame falls on each frame of `rows`; every:
    keep one template frame in `every`."""
    dt = sp.t[1] - sp.t[0]
    j = np.rint((tw - tw[0]) / dt).astype(np.int64)[::every]
    fb = F0[None, :, None] * np.arange(1, nh + 1)[None, None, :] * r[::every, None, None] / sp.df
    B = np.rint(fb).astype(np.int64)
    valid = (B > 0) & (B < sp.nf - 1)
    return _scan(K, np.asarray(rows, np.int64), j, np.clip(B, 0, sp.nf - 1), valid)


def find(sp: Spec, seg, O, start, cls=None, K=None, angle=ANGLE):
    """Search the curve of flight `seg` heard at O over the whole recording. None if no curve."""
    t0 = time.perf_counter()
    cls = detector_class(seg.type) if cls is None else cls
    w = template(sp, seg, O, start, angle)
    if w is None:
        return None
    tw, r, tc = w
    F0, nh = np.asarray(f0_grid(cls, seg.type)[0], float), int(f0_grid(cls, seg.type)[1])
    K = contrast_map(sp) if K is None else K
    dt = sp.t[1] - sp.t[0]
    span = int(np.rint((tw[-1] - tw[0]) / dt))
    coarse_rows = np.arange(0, len(sp.t) - span, COARSE)
    sc = np.nanmax(scan(sp, K, tw, r, F0, nh, coarse_rows, every=2), 1)  # best f0 per moment
    med = float(np.nanmedian(sc))
    mad = float(np.nanmedian(np.abs(sc - med))) * 1.4826 + 1e-9
    kc = int(coarse_rows[int(np.nanargmax(sc))])
    k0 = int(np.rint((tw[0] - sp.t[0]) / dt))  # the moment predicted by the ADS-B clock
    ns = int(round(SLACK / dt))
    fine = np.unique(np.r_[np.arange(kc - 2 * COARSE, kc + 2 * COARSE + 1), np.arange(k0 - ns, k0 + ns + 1)])
    S = scan(sp, K, tw, r, F0, nh, fine)
    s = np.nanmax(S, 1)
    i = int(np.nanargmax(s))
    near = s[np.abs(fine - k0) <= ns]
    s_exp = float(np.nanmax(near)) if np.isfinite(near).any() else np.nan
    return Match(score=float(s[i]), peak=(float(s[i]) - med) / mad, t_found=float(tc + (fine[i] - k0) * dt),
                 t_expected=tc, f0=float(F0[int(np.nanargmax(S[i]))]), score_expected=s_exp,
                 seconds=time.perf_counter() - t0, n_frames=len(tw))
