"""Step 3: Predict the received Doppler frequency ratio curve r(t) = f_obs(t) / f0."""
from __future__ import annotations

import numpy as np

from .tracks import Track

SOUND_SPEED = 343.0 # m/s


def predict_doppler(
    track: Track,
    mic_xyz: np.ndarray,
    rec_start_utc: float,
    spec_t: np.ndarray,
    window_half_s: float = 35.0,
    c: float = SOUND_SPEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict the Doppler ratio curve around closest approach on the spectrogram's time grid.

    Returns:
        frame_idx: integer indices into spec_t
        ratio:     predicted f_obs / f0 at each frame
        slant_m:   3D distance from aircraft to mic at each frame (m)
    """
    # Upsample track to uniform 0.5 s emission grid for clean retarded-time differentiation
    te = np.arange(track.t[0], track.t[-1], 0.5)
    if len(te) < 4:
        return np.empty(0, np.int64), np.empty(0), np.empty(0)
    xyz = np.column_stack([np.interp(te, track.t, track.xyz[:, k]) for k in range(3)])

    # Exact retarded arrival time: t_rec = t_emit + distance / c
    dist = np.linalg.norm(xyz - mic_xyz, axis=1)
    tr = te + dist / c
    # Exact Doppler ratio: f_obs / f0 = dt_emit / dt_rec
    ratio_emit = 1.0 / np.gradient(tr, te)

    # Keep a symmetric window around closest approach
    t_cpa_rec = float(tr[int(np.argmin(dist))]) - rec_start_utc
    t_lo = max(float(tr[0]) - rec_start_utc, t_cpa_rec - window_half_s)
    t_hi = min(float(tr[-1]) - rec_start_utc, t_cpa_rec + window_half_s)

    mask = (spec_t >= t_lo) & (spec_t <= t_hi)
    frame_idx = np.where(mask)[0].astype(np.int64)
    if len(frame_idx) < 10:
        return np.empty(0, np.int64), np.empty(0), np.empty(0)

    t_query_utc = rec_start_utc + spec_t[frame_idx]
    ratio = np.interp(t_query_utc, tr, ratio_emit)
    slant = np.interp(t_query_utc, tr, dist)
    return frame_idx, ratio, slant
