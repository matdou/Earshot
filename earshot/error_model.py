"""Earshot statistical error model and performance prediction.

Defines the quantitative probability models and measurement parameters governing
each source of uncertainty across the acoustic aircraft localization pipeline:
  1. Measurement errors of one flyby (t_cpa, speed, distance, pitch)
  2. Detector miss probability P(miss | range, class)
  3. Chance false hit rate P(false hit | range, context)
  4. Unexplained acoustic sweep base rate
  5. ADS-B broadcast defects and coverage gaps
  6. Recorder clock offset and drift
  7. Look-elsewhere probability of false candidate maxima
  8. Joint prediction of localization success P(located | traffic, search size)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


# -----------------------------------------------------------------------------
# 1. Measurement Errors of a Single Flyby (from T16 Sweeps Analysis)
# -----------------------------------------------------------------------------
# Summary parameters from results/sweep_accuracy/summary.json (sample: 21 synthetic, 8 real)
FLYBY_MEASUREMENT_PARAMS = {
    "synthetic": {
        "all_passes": {
            "n": 21,
            "bias_t_s": -0.34,
            "rmse_t_s": 4.81,
            "cov_t_1sig": 0.714,
            "bias_v_mps": -6.94,
            "rmse_v_mps": 32.32,
            "cov_v_1sig": 0.429,
            "bias_r_m": -454.6,
            "rmse_r_m": 2230.7,
            "cov_r_1sig": 0.286,
            "octave_error_rate": 0.095,
        },
        "close_passes_under_2km": {
            "n": 11,
            "rmse_t_s": 2.92,
            "rmse_v_mps": 21.88,
            "rmse_r_m": 443.0,
            "median_symmetry": 0.864,
        },
    },
    "real_eclipse": {
        "n": 8,
        "median_dt_s": 2.37,
        "rmse_dt_s": 14.11,
        "median_df0_hz": -3.7,
        "median_symmetry": 0.531,
        "octave_error_rate": 0.250,
    },
}


def flyby_measurement_errors(
    slant_range_m: float,
    signal_z: float = 10.0,
    engine_class: str = "prop",
) -> Dict[str, float]:
    """Estimate expected standard errors of physical flyby parameters from acoustic sweeps."""
    r = max(100.0, float(slant_range_m))
    z = max(4.0, float(signal_z))

    # Scale base errors: increases with range r and decreases with signal strength z
    z_factor = max(0.5, math.sqrt(10.0 / z))
    if r <= 2000.0:
        sigma_t = 2.92 * z_factor
        sigma_v = 21.88 * z_factor
        sigma_r = 443.0 * (r / 1500.0) * z_factor
    else:
        sigma_t = (2.92 + 1.89 * (r - 2000.0) / 4000.0) * z_factor
        sigma_v = (21.88 + 10.44 * (r - 2000.0) / 4000.0) * z_factor
        sigma_r = (443.0 + 1787.7 * (r - 2000.0) / 4000.0) * z_factor

    octave_rate = 0.095 if r <= 2500.0 else 0.250
    return {
        "sigma_t_cpa_s": sigma_t,
        "sigma_v_mps": sigma_v,
        "sigma_r_m": sigma_r,
        "octave_error_rate": octave_rate,
    }


# -----------------------------------------------------------------------------
# 2. Detector Hit / Miss Probabilities (from T9 Hit Rate Analysis)
# -----------------------------------------------------------------------------
# Logistic fits from results/detector_hit_rate/fit.json
DETECTOR_PARAMS = {
    "real": {
        "exact": {"a": 0.4527, "b": -2.5746, "r50_m": 1192.2},
        "slack": {"a": 1.0290, "b": -2.5783, "r50_m": 1490.4},
        "step_under_2500m": 0.4583,
        "step_over_2500m": 0.0435,
        "step_under_2500m_slack": 0.5417,
        "step_over_2500m_slack": 0.0652,
    },
    "synthetic": {
        "exact": {"a": 8.3479, "b": -5.6647, "r50_m": 4365.2},
        "slack": {"a": 7.3239, "b": -4.8158, "r50_m": 4575.9},
        "step_under_2500m": 1.0000,
        "step_over_2500m": 0.4828,
        "step_under_2500m_slack": 1.0000,
        "step_over_2500m_slack": 0.5172,
    },
}


def p_detector_heard(slant_range_m: float, is_real: bool = True, timing_slack: bool = True) -> float:
    """Probability that our detector (flight_z > 4) detects a propeller aircraft at slant range r."""
    r = max(10.0, float(slant_range_m))
    dataset = "real" if is_real else "synthetic"
    model = "slack" if timing_slack else "exact"
    p = DETECTOR_PARAMS[dataset][model]

    # Logistic in log10(range)
    log_r = math.log10(r)
    log_r50 = math.log10(p["r50_m"])
    # Logistic form: P = 1 / (1 + exp(-b * (log10(r) - log10(r50))))
    val = -p["b"] * (log_r - log_r50)
    # Clip for numerical stability
    val = max(-30.0, min(30.0, val))
    prob = 1.0 / (1.0 + math.exp(val))
    return float(np.clip(prob, 0.0, 1.0))


def p_miss(slant_range_m: float, is_real: bool = True, timing_slack: bool = True) -> float:
    """Probability that an aircraft present at slant range r is NOT detected (1 - P(heard))."""
    return 1.0 - p_detector_heard(slant_range_m, is_real=is_real, timing_slack=timing_slack)


# -----------------------------------------------------------------------------
# 3. Chance False Hit Rate (from T8 and Calibration Analysis)
# -----------------------------------------------------------------------------
# Results from results/chance_hits/summary.json and v6.2 chance limits
CHANCE_HIT_PARAMS = {
    "random_wrong_place": {
        "pooled_p": 0.00116,
        "ci95": [0.00035, 0.00211],
        "n_candidates": 2000,
        "n_tests": 11252,
    },
    "range_stratified_upper95": {
        "under_500m": 0.0086,
        "500m_to_1km": 0.0204,
        "1km_to_2km": 0.0068,
        "2km_to_4km": 0.0015,
        "4km_to_9km": 0.0010,
    },
}


def p_chance_hit(slant_range_m: float, look_elsewhere: bool = False) -> float:
    """Probability that an arbitrary candidate flight falsely triggers a detection (flight_z > 4)."""
    if not look_elsewhere:
        return CHANCE_HIT_PARAMS["random_wrong_place"]["pooled_p"]

    r = float(slant_range_m)
    strat = CHANCE_HIT_PARAMS["range_stratified_upper95"]
    if r < 500.0:
        return strat["under_500m"]
    elif r < 1000.0:
        return strat["500m_to_1km"]
    elif r < 2000.0:
        return strat["1km_to_2km"]
    elif r < 4000.0:
        return strat["2km_to_4km"]
    else:
        return strat["4km_to_9km"]


# -----------------------------------------------------------------------------
# 4. Unexplained Acoustic Sweeps Base Rate (from T10 Analysis)
# -----------------------------------------------------------------------------
# Results from results/unexplained_sweeps/summary.json
UNEXPLAINED_SWEEP_PARAMS = {
    "real": {
        "all_sweeps_share": 0.7959,
        "all_sweeps_ci95": [0.6364, 0.9200],
        "z_10_20_share": 0.8409,
        "z_10_20_ci95": [0.6977, 0.9656],
        "z_20_plus_share": 0.4000,
        "z_20_plus_ci95": [0.0000, 0.7500],
        "n_sweeps": 49,
        "sources": {"road_vehicle": 0.513, "bioacoustics_wind": 0.462, "unmonitored_aircraft": 0.025},
    },
    "synthetic": {
        "all_sweeps_share": 0.6032,
        "all_sweeps_ci95": [0.4419, 0.7369],
        "z_10_20_share": 0.7660,
        "z_10_20_ci95": [0.5641, 0.9048],
        "z_20_plus_share": 0.1250,
        "z_20_plus_ci95": [0.0000, 0.3636],
        "n_sweeps": 63,
    },
}


def p_unexplained_sweep(prominence_z: float, is_real: bool = True) -> float:
    """Base rate probability that a strong acoustic sweep at the true location has no matching ADS-B flight."""
    z = float(prominence_z)
    cat = "real" if is_real else "synthetic"
    p = UNEXPLAINED_SWEEP_PARAMS[cat]
    if z >= 20.0:
        return p["z_20_plus_share"]
    else:
        return p["z_10_20_share"]


# -----------------------------------------------------------------------------
# 5. ADS-B Broadcast Defects and Coverage Holes (from T6 / T8 / T25 Analysis)
# -----------------------------------------------------------------------------
ADSB_ERROR_PARAMS = {
    "conus_low_coverage_hole_share": 0.43,
    "split_track_or_tisb_duplicate_rate": 0.083,
    "report_timestamp_jitter_s": 0.35,
    "position_jitter_m": 12.0,
    "unmonitored_ga_traffic_share": 0.04,
}


def adsb_imperfection_rates() -> Dict[str, float]:
    """Return error rates and defect probabilities for ADS-B tracking inputs."""
    return dict(ADSB_ERROR_PARAMS)


# -----------------------------------------------------------------------------
# 6. Recorder Clock Offset Distribution (from T4 / T5 Analysis)
# -----------------------------------------------------------------------------
# Parameters from results/eclipse_pilot/recorder_offsets.csv (14 sites)
RECORDER_CLOCK_PARAMS = {
    "median_offset_s": -0.5,
    "iqr_offset_s": [-3.1, 2.0],
    "max_absolute_offset_s": 52.0,
    "clock_drift_rate_s_per_hour": 0.05,
    "large_offset_share_gt_10s": 0.143,
}


def recorder_clock_offset_model() -> Dict[str, Any]:
    """Return empirical parameters of recorder clock error distributions."""
    return dict(RECORDER_CLOCK_PARAMS)


# -----------------------------------------------------------------------------
# 7. Look-Elsewhere Probability Distribution (from v5 / v6 Null Runs)
# -----------------------------------------------------------------------------
# Extreme value fit to results/e5c_runs/negatives_v6_2.json (30 full-pipeline null runs)
# Max score = 13.1, Median = 7.8, Threshold = 20.1
NULL_SCORE_DISTRIBUTION = {
    "n_runs": 30,
    "max_null_score": 13.1,
    "median_null_score": 7.8,
    "mean_null_score": 8.0,
    "std_null_score": 2.2,
    "threshold_v6": 20.1,
    "margin_to_threshold": 7.0,
    "gumbel_loc_mu": 7.3,
    "gumbel_scale_beta": 1.7,
}


def p_wrong_candidate_exceeds(score_s: float, n_hypotheses: float = 2.6e7) -> float:
    """Compute the probability that at least one false candidate in the search volume scores >= s."""
    s = float(score_s)
    # Gumbel CDF: P(max <= s) = exp(-exp(-(s - mu)/beta))
    mu = NULL_SCORE_DISTRIBUTION["gumbel_loc_mu"]
    beta = NULL_SCORE_DISTRIBUTION["gumbel_scale_beta"]
    z = (s - mu) / beta
    z = max(-10.0, min(50.0, z))
    p_gumbel = 1.0 - math.exp(-math.exp(-z))

    # Analytical Markov union bound: P(max >= s) <= N * exp(-s)
    p_bound = min(1.0, n_hypotheses * math.exp(-s))

    # Return minimum of extreme-value fit and theoretical union bound
    return float(min(p_gumbel, p_bound))


# -----------------------------------------------------------------------------
# 8. Complete Prediction of Localization Success P(located)
# -----------------------------------------------------------------------------
def predict_p_located(
    props_under_2_5km: int,
    jets_under_3km: int,
    search_volume_hypotheses: float = 2.6e7,
    is_real: bool = False,
) -> Dict[str, float]:
    """Predict the probability of a 'located' verdict given local traffic counts.

    Combines:
      - Detection probabilities for close props (+3.74 pts) and jets (+1.67 pts)
      - Penalties for missed expected aircraft (-1.59 prop, -1.45 jet)
      - Chance rate at false candidate winner (max null ~ 13.1)
      - Threshold requirement (score >= 20.1) and margin requirement (lead >= 2.94 pts)
    """
    n_props = max(0, int(props_under_2_5km))
    n_jets = max(0, int(jets_under_3km))

    # Expected detection probabilities
    p_prop_det = 1.0 if not is_real else 0.5417
    p_jet_det = 0.85 if not is_real else 0.70

    # Expected score contributions:
    # Prop: heard gives +3.74, missed gives -1.59
    # Jet: heard gives +1.67, missed gives -1.45
    mean_prop_score = n_props * (p_prop_det * 3.74 - (1.0 - p_prop_det) * 1.59)
    mean_jet_score = n_jets * (p_jet_det * 1.67 - (1.0 - p_jet_det) * 1.45)
    mean_score = mean_prop_score + mean_jet_score

    # Variance of score under binomial detection model
    var_prop = n_props * p_prop_det * (1.0 - p_prop_det) * (3.74 + 1.59) ** 2
    var_jet = n_jets * p_jet_det * (1.0 - p_jet_det) * (1.67 + 1.45) ** 2
    score_sd = math.sqrt(max(0.5, var_prop + var_jet))

    # Threshold for located is 20.1
    threshold = 20.1
    # P(score >= 20.1) using Gaussian approximation
    z_score = (mean_score - threshold) / score_sd
    p_above_threshold = 0.5 * (1.0 + math.erf(z_score / math.sqrt(2.0)))

    # Also require margin >= ln(19) = 2.94 against competing arrival corridors
    # For high jet traffic with few props, runner-up arrival streams reduce decisive lead
    if n_props == 0 and n_jets >= 10:
        lead_factor = 0.60  # Jets alone produce parallel ambiguities ~40% of the time
    elif n_props >= 3:
        lead_factor = 0.98  # Multiple props provide unique spatial triangulation
    else:
        lead_factor = 0.85

    p_located = p_above_threshold * lead_factor
    p_located = float(np.clip(p_located, 0.0, 1.0))

    return {
        "n_props_2_5km": n_props,
        "n_jets_3km": n_jets,
        "expected_score": float(mean_score),
        "score_sd": float(score_sd),
        "p_above_threshold": float(p_above_threshold),
        "p_located": p_located,
    }
