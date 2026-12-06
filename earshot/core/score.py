"""Step 4: Overlay a predicted Doppler curve onto a spectrogram and score its local contrast."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .audio import Spectrogram


def log_f0_grid(f_lo: float, f_hi: float, step: float = 1.02) -> np.ndarray:
    """Logarithmically spaced candidate source pitches f0 (2% steps by default)."""
    n = int(np.ceil(np.log(f_hi / f_lo) / np.log(step))) + 1
    return f_lo * (step ** np.arange(n, dtype=np.float64))


@njit(cache=True, parallel=True)
def _scan_contrast(
    logpow: np.ndarray,
    cumsum: np.ndarray,
    frame_idx: np.ndarray,
    ratio: np.ndarray,
    f0_grid: np.ndarray,
    shift_frames: np.ndarray,
    f0_min: float,
    df: float,
    n_harm: int,
) -> tuple[np.ndarray, np.ndarray]:
    """For each time shift s, find the f0 that maximizes local contrast z = mean(on - off) / std * sqrt(n).

    At each frame and harmonic h:
      - on  = logpow at the predicted frequency bin j = round((h * f0 * ratio - f0_min) / df)
      - off = mean logpow in flanking bands +-[gap, bw] right beside j (O(1) via frequency prefix-sum)
    """
    n_t, n_f = logpow.shape
    n_pts = frame_idx.shape[0]
    n_s = shift_frames.shape[0]
    n_a = f0_grid.shape[0]

    best_z = np.full(n_s, -np.inf)
    best_f0 = np.full(n_s, np.nan)

    for s_i in prange(n_s):
        sh = shift_frames[s_i]
        bz = -np.inf
        bf = np.nan
        for a in range(n_a):
            f0 = f0_grid[a]
            # Flanking band half-width in bins: min(60 Hz, 0.45 * f0), at least 2 bins
            bw = int(np.rint(min(60.0, 0.45 * f0) / df))
            if bw < 2:
                bw = 2
            gap = max(1, bw // 2)
            inv_off_cnt = 0.5 / (bw - gap + 1)

            s1 = 0.0
            s2 = 0.0
            cnt = 0
            for i in range(n_pts):
                t = frame_idx[i] + sh
                if t < 0 or t >= n_t:
                    continue
                r = ratio[i]
                c_frame = 0.0
                n_h_ok = 0
                for h in range(1, n_harm + 1):
                    j = int(np.rint((h * f0 * r - f0_min) / df))
                    if j - bw < 0 or j + bw >= n_f:
                        continue
                    on = logpow[t, j]
                    off_sum = (
                        (cumsum[t, j - gap + 1] - cumsum[t, j - bw])
                        + (cumsum[t, j + bw + 1] - cumsum[t, j + gap])
                    )
                    c_frame += on - off_sum * inv_off_cnt
                    n_h_ok += 1
                if n_h_ok > 0:
                    val = c_frame / n_h_ok
                    s1 += val
                    s2 += val * val
                    cnt += 1
            if cnt >= 10:
                mean = s1 / cnt
                var = max(s2 / cnt - mean * mean, 1e-12)
                z = mean / np.sqrt(var) * np.sqrt(cnt)
                if z > bz:
                    bz = z
                    bf = f0
        best_z[s_i] = bz
        best_f0[s_i] = bf
    return best_z, best_f0


def time_scan(
    spec: Spectrogram,
    frame_idx: np.ndarray,
    ratio: np.ndarray,
    shifts_s: np.ndarray,
    f_lo: float = 60.0,
    f_hi: float = 800.0,
    n_harm: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate local-contrast z-score and best source pitch f0 across time offsets `shifts_s` (s)."""
    f0_grid = log_f0_grid(f_lo, f_hi)
    shift_frames = np.round(shifts_s / spec.dt).astype(np.int64)
    n_t, n_f = spec.logpow.shape
    cumsum = np.empty((n_t, n_f + 1), dtype=np.float64)
    cumsum[:, 0] = 0.0
    np.cumsum(spec.logpow, axis=1, dtype=np.float64, out=cumsum[:, 1:])
    return _scan_contrast(spec.logpow, cumsum, frame_idx, ratio, f0_grid, shift_frames, float(spec.f[0]), spec.df, n_harm)
