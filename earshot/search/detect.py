"""Action 1: Blind Doppler S-curve detector (audio spectrogram -> flyby events, zero ADS-B).

Scans a spectrogram with a small physics-based bank of straight-line Doppler templates:
    ratio(u; v, tau) = 1 / (1 + (v / c) * u / sqrt(tau^2 + u^2))
where u = t - t_cpa, v is ground speed (m/s), and tau = d_cpa / v (s).

To reject stationary tones (AC hum, lawnmowers, hovering drones) and broadband noise,
each descending Doppler match z_down is compared against a flat tone (v = 0) and
time-reversed ascending controls (-v):
    margin(t) = z_down(t) - max(z_flat(t), z_up(t))
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from earshot.core.audio import Spectrogram
from earshot.core.score import _scan_contrast, log_f0_grid

C_SOUND = 343.0


@dataclass
class DopplerEvent:
    """A blindly detected aircraft flyby from audio alone."""
    t_cpa_s: float        # estimated CPA time in spectrogram seconds
    f0_hz: float          # estimated fundamental pitch at CPA (Hz)
    v_mps: float          # estimated ground speed (m/s)
    tau_s: float          # characteristic S-curve half-width d_cpa / v (s)
    d_cpa_m: float        # estimated closest slant distance v * tau (m)
    z_down: float         # descending Doppler local-contrast z-score
    z_flat: float         # flat-line (v=0) control z-score at same time
    z_up: float           # ascending (-v) control z-score at same time
    margin: float         # z_down - max(z_flat, z_up)


def doppler_template(dt_frame: float, v_mps: float, tau_s: float, window_half_s: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Build relative frame offsets and Doppler frequency ratios for a straight-line flyby."""
    half_n = max(5, int(round(window_half_s / dt_frame)))
    rel_idx = np.arange(-half_n, half_n + 1, dtype=np.int64)
    u = rel_idx.astype(np.float64) * dt_frame
    if v_mps == 0.0:
        ratio = np.ones_like(u)
    else:
        vr = v_mps * u / np.sqrt(tau_s * tau_s + u * u)
        ratio = 1.0 / (1.0 + vr / C_SOUND)
    return rel_idx, ratio


def _cumsum_spec(spec: Spectrogram) -> np.ndarray:
    n_t, n_f = spec.logpow.shape
    cs = np.empty((n_t, n_f + 1), dtype=np.float64)
    cs[:, 0] = 0.0
    np.cumsum(spec.logpow, axis=1, dtype=np.float64, out=cs[:, 1:])
    return cs


def detect_flybys(
    spec: Spectrogram,
    f_lo: float = 45.0,
    f_hi: float = 260.0,
    n_harm: int = 4,
    step_s: float = 2.0,
    window_half_s: float = 20.0,
    min_z: float = 7.0,
    min_margin: float = 2.0,
    min_sep_s: float = 25.0,
    max_events: int = 40,
) -> list[DopplerEvent]:
    """Detect aircraft Doppler S-curves blindly in `spec` and refine (t_cpa, f0, v, d_cpa).

    Pass 1: Coarse scan across the full spectrogram with 6 descending templates + flat & ascending controls.
    Pass 2: Local 0.5 s refinement on a denser (v, tau) grid around each surviving peak.
    """
    n_t = len(spec.t)
    if n_t < 20:
        return []

    cs = _cumsum_spec(spec)
    f0_grid = log_f0_grid(f_lo, f_hi, step=1.02)
    f0_min = float(spec.f[0])
    dt = spec.dt
    df = spec.df

    # Coarse time grid covering [window_half_s, dur - window_half_s]
    t_start = float(spec.t[0]) + window_half_s
    t_end = float(spec.t[-1]) - window_half_s
    if t_end <= t_start:
        return []
    coarse_t = np.arange(t_start, t_end, step_s)
    coarse_frames = np.round((coarse_t - float(spec.t[0])) / dt).astype(np.int64)

    # Pass 1: coarse descending bank (6 templates) + controls (1 flat + 2 ascending)
    coarse_down_params = [(55.0, 6.0), (55.0, 15.0), (90.0, 6.0), (90.0, 15.0), (135.0, 8.0), (135.0, 18.0)]
    coarse_up_params = [(-75.0, 10.0), (-125.0, 12.0)]

    z_down_best = np.full(len(coarse_frames), -np.inf)
    for v, tau in coarse_down_params:
        rel_idx, ratio = doppler_template(dt, v, tau, window_half_s)
        z, _ = _scan_contrast(spec.logpow, cs, rel_idx, ratio, f0_grid, coarse_frames, f0_min, df, n_harm)
        z_down_best = np.maximum(z_down_best, z)

    rel_flat, ratio_flat = doppler_template(dt, 0.0, 10.0, window_half_s)
    z_flat, _ = _scan_contrast(spec.logpow, cs, rel_flat, ratio_flat, f0_grid, coarse_frames, f0_min, df, n_harm)

    z_up_best = np.full(len(coarse_frames), -np.inf)
    for v, tau in coarse_up_params:
        rel_idx, ratio = doppler_template(dt, v, tau, window_half_s)
        z, _ = _scan_contrast(spec.logpow, cs, rel_idx, ratio, f0_grid, coarse_frames, f0_min, df, n_harm)
        z_up_best = np.maximum(z_up_best, z)

    margin = z_down_best - np.maximum(z_flat, z_up_best)

    # Non-maximum suppression on coarse peaks that pass both z and margin gates
    valid = np.where((z_down_best >= min_z) & (margin >= min_margin))[0]
    if len(valid) == 0:
        return []
    order = valid[np.argsort(margin[valid])[::-1]]
    kept_idx: list[int] = []
    min_sep_bins = max(1, int(round(min_sep_s / step_s)))
    for idx in order:
        if all(abs(int(idx) - k) >= min_sep_bins for k in kept_idx):
            kept_idx.append(int(idx))
            if len(kept_idx) >= max_events * 2:
                break

    # Pass 2: Local fine (t_cpa, v, tau, f0) refinement around each candidate peak
    fine_v = [35.0, 50.0, 65.0, 85.0, 110.0, 140.0, 175.0]
    fine_tau = [3.0, 5.0, 8.0, 12.0, 18.0, 26.0]
    fine_templates = [(v, tau, *doppler_template(dt, v, tau, window_half_s)) for v in fine_v for tau in fine_tau]
    up_templates = [doppler_template(dt, -v, tau, window_half_s) for v in (60.0, 100.0, 145.0) for tau in (6.0, 15.0)]

    events: list[DopplerEvent] = []
    for k in kept_idx:
        t0 = float(coarse_t[k])
        local_t = np.arange(max(t_start, t0 - 10.0), min(t_end, t0 + 10.0) + 1e-6, 0.5)
        local_frames = np.round((local_t - float(spec.t[0])) / dt).astype(np.int64)

        best_z = -np.inf
        best_params = (t0, float("nan"), 0.0, 0.0)
        best_li = 0
        for v, tau, rel_idx, ratio in fine_templates:
            z, f0s = _scan_contrast(spec.logpow, cs, rel_idx, ratio, f0_grid, local_frames, f0_min, df, n_harm)
            li = int(np.argmax(z))
            if float(z[li]) > best_z:
                best_z = float(z[li])
                best_li = li
                best_params = (float(local_t[li]), float(f0s[li]), v, tau)

        # Evaluate flat & ascending controls at the refined peak frame (+-2s max to be conservative)
        ctrl_frames = local_frames[max(0, best_li - 4) : min(len(local_frames), best_li + 5)]
        zf, _ = _scan_contrast(spec.logpow, cs, rel_flat, ratio_flat, f0_grid, ctrl_frames, f0_min, df, n_harm)
        z_f_val = float(np.max(zf))
        z_u_val = -np.inf
        for rel_u, ratio_u in up_templates:
            zu, _ = _scan_contrast(spec.logpow, cs, rel_u, ratio_u, f0_grid, ctrl_frames, f0_min, df, n_harm)
            z_u_val = max(z_u_val, float(np.max(zu)))

        m_val = best_z - max(z_f_val, z_u_val)
        if best_z >= min_z and m_val >= min_margin:
            tc, bf0, bv, btau = best_params
            events.append(
                DopplerEvent(
                    t_cpa_s=tc,
                    f0_hz=bf0,
                    v_mps=bv,
                    tau_s=btau,
                    d_cpa_m=bv * btau,
                    z_down=best_z,
                    z_flat=z_f_val,
                    z_up=z_u_val,
                    margin=m_val,
                )
            )

    # Sort by margin descending, enforce final separation, cap at max_events
    events.sort(key=lambda e: e.margin, reverse=True)
    final: list[DopplerEvent] = []
    for e in events:
        if all(abs(e.t_cpa_s - f.t_cpa_s) >= min_sep_s for f in final):
            final.append(e)
            if len(final) >= max_events:
                break
    return final
