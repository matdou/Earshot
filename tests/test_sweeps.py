"""Tests for earshot.sweeps: physical flyby sweep feature extraction."""
import numpy as np
import pytest

from earshot.audio import spectrogram
from earshot.config import AudioConfig
from earshot.sweeps import (
    C_DEFAULT,
    Sweep,
    curve_map,
    extract_sweep_at,
    extract_sweeps,
    retarded_flyby_log_ratio,
    strong_sweeps,
)


def test_retarded_flyby_physics():
    """Verify exact Doppler physics: CPA zero-crossing, asymptotes, and slope."""
    c = 346.0
    v = 60.0
    r = 1000.0
    tcpa = 100.0

    # At heard CPA, pitch passes through unshifted f0 (log ratio = 0)
    lr_cpa = retarded_flyby_log_ratio(np.array([tcpa]), v, r, tcpa, c=c)[0]
    assert np.isclose(lr_cpa, 0.0, atol=1e-5)

    # Approach asymptote (t << tcpa): moving source approaching head-on: f_obs -> f0 / (1 - v/c)
    lr_approach = retarded_flyby_log_ratio(np.array([tcpa - 300.0]), v, r, tcpa, c=c)[0]
    assert np.isclose(np.exp(lr_approach), 1.0 / (1.0 - v / c), rtol=0.01)

    # Recede asymptote (t >> tcpa): moving source receding directly: f_obs -> f0 / (1 + v/c)
    lr_recede = retarded_flyby_log_ratio(np.array([tcpa + 300.0]), v, r, tcpa, c=c)[0]
    assert np.isclose(np.exp(lr_recede), 1.0 / (1.0 + v / c), rtol=0.01)

    # Full pitch ratio before vs after gives speed: f_before / f_after = (c + v) / (c - v)
    pitch_ratio = np.exp(lr_approach - lr_recede)
    assert np.isclose(pitch_ratio, (c + v) / (c - v), rtol=0.01)

    # Maximum slope at CPA: |d ln f / dt| = v^2 / (c * r)
    dt = 0.01
    lr_pair = retarded_flyby_log_ratio(np.array([tcpa - dt, tcpa + dt]), v, r, tcpa, c=c)
    num_slope = (lr_pair[1] - lr_pair[0]) / (2 * dt)
    theory_slope = -(v * v) / (c * r)
    assert np.isclose(num_slope, theory_slope, rtol=0.02)


def test_extract_sweeps_rendered_single_flyby():
    """Verify sweep feature extraction on a rendered single propeller flyby."""
    fs = 4000
    dur = 300.0
    t = np.arange(int(dur * fs)) / fs
    rng = np.random.default_rng(2026)

    # Background noise
    x = 0.04 * rng.normal(size=len(t))

    # Known flyby ground truth
    true_v = 62.0
    true_r = 950.0
    true_tcpa = 150.0
    true_f0 = 115.0
    c = 346.0

    lr = retarded_flyby_log_ratio(t, true_v, true_r, true_tcpa, c=c)
    phase = 2 * np.pi * np.cumsum(true_f0 * np.exp(lr)) / fs
    s_dist = np.sqrt(true_r ** 2 + (true_v * (t - true_tcpa)) ** 2)
    amp = 0.45 * (1000.0 / np.maximum(s_dist, 100.0)) * (s_dist < 4000.0)

    # Harmonics h = 1, 2, 3
    for h, g in ((1, 1.0), (2, 0.6), (3, 0.35)):
        x += g * amp * np.sin(h * phase)

    cfg = AudioConfig(target_fs=fs)
    sp = spectrogram(x.astype(np.float32), cfg)
    sweeps = extract_sweeps(sp, z_min=10.0, c=c)

    assert len(sweeps) >= 1
    best = sweeps[0]

    # Verify accuracy against known answers
    assert abs(best.t_cpa - true_tcpa) <= 1.5, f"t_cpa error: {best.t_cpa} vs {true_tcpa}"
    assert abs(best.f_centre - true_f0) <= 2.0, f"f_centre error: {best.f_centre} vs {true_f0}"
    assert abs(best.v - true_v) <= 10.0, f"v error: {best.v} vs {true_v}"
    assert abs(best.r - true_r) <= 250.0, f"r error: {best.r} vs {true_r}"

    # Verify physical diagnostic features
    assert best.symmetry >= 0.85, f"Low symmetry for straight pass: {best.symmetry}"
    assert best.harmonic_count >= 2, f"Under-counted harmonics: {best.harmonic_count}"
    assert best.strength >= 20.0, f"Low curve_map z: {best.strength}"

    # Verify 1-sigma uncertainty calibration on this clean pass
    assert abs(best.t_cpa - true_tcpa) <= best.sigma_t_cpa
    assert abs(best.v - true_v) <= best.sigma_v
    assert abs(best.r - true_r) <= best.sigma_r

    # Test targeted extraction with extract_sweep_at
    targeted = extract_sweep_at(sp, t_target=true_tcpa, c=c)
    assert targeted is not None
    assert abs(targeted.t_cpa - true_tcpa) <= 1.5
    assert abs(targeted.v - true_v) <= 10.0
