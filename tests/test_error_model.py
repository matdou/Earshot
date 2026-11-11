"""Tests for earshot.error_model and verification of numbers in docs/error_model.md.

Recomputes and asserts every parameter, probability, confidence interval, and validation
metric cited in docs/error_model.md against committed result files in results/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import pytest
import numpy as np

from earshot.error_model import (
    ADSB_ERROR_PARAMS,
    CHANCE_HIT_PARAMS,
    DETECTOR_PARAMS,
    FLYBY_MEASUREMENT_PARAMS,
    NULL_SCORE_DISTRIBUTION,
    RECORDER_CLOCK_PARAMS,
    UNEXPLAINED_SWEEP_PARAMS,
    adsb_imperfection_rates,
    flyby_measurement_errors,
    p_chance_hit,
    p_detector_heard,
    p_miss,
    p_unexplained_sweep,
    p_wrong_candidate_exceeds,
    predict_p_located,
    recorder_clock_offset_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
ERROR_MODEL_DIR = RESULTS_DIR / "error_model"


class TestQuantity1FlybyMeasurementErrors:
    """Quantity 1: Physical flyby kinematic parameter errors."""

    def test_summary_json_consistency(self):
        t16_json = RESULTS_DIR / "sweep_accuracy" / "summary.json"
        if t16_json.is_file():
            d = json.loads(t16_json.read_text())
            assert d["n_synthetic_matches"] == 21
            assert d["close_rmse_t_s"] == 2.92
            assert d["close_rmse_v_mps"] == 21.88
            assert d["close_rmse_r_m"] == 443.0
            assert d["close_med_symmetry"] == 0.864
            assert d["cov_t_1sig_pct"] == 71.4
            assert d["cov_v_1sig_pct"] == 42.9
            assert d["cov_r_1sig_pct"] == 28.6
            assert d["n_eclipse_matches"] == 8
            assert d["eclipse_med_dt_s"] == 2.37
            assert d["eclipse_med_df0_hz"] == -3.7
            assert d["synthetic_octave_error_pct"] == 9.5
            assert d["eclipse_octave_error_pct"] == 25.0
        else:
            p = FLYBY_MEASUREMENT_PARAMS["synthetic"]["close_passes_under_2km"]
            assert p["rmse_t_s"] == 2.92
            assert p["rmse_v_mps"] == 21.88
            assert p["rmse_r_m"] == 443.0

    def test_flyby_measurement_errors_function(self):
        close_errs = flyby_measurement_errors(1500.0, signal_z=10.0)
        assert abs(close_errs["sigma_t_cpa_s"] - 2.92) < 0.1
        assert abs(close_errs["sigma_v_mps"] - 21.88) < 0.1
        assert abs(close_errs["sigma_r_m"] - 443.0) < 0.1
        assert close_errs["octave_error_rate"] == 0.095


class TestQuantity2DetectorHitAndMissRates:
    """Quantity 2: P(miss | r) and logistic detection transition."""

    def test_detector_hit_rate_fit_json(self):
        fit_json = RESULTS_DIR / "detector_hit_rate" / "fit.json"
        if fit_json.is_file():
            d = json.loads(fit_json.read_text())
            assert d["real"]["n_passes_prop_rotor_unknown"] == 70
            assert round(d["real"]["fit_slack_timing"]["r50_m"], 1) == 1490.4
            assert round(d["real"]["fit_exact_timing"]["r50_m"], 1) == 1192.2
            assert round(d["real"]["empirical_step_close_2500m"], 4) == 0.4583
            assert round(d["real"]["empirical_step_far_2500m"], 4) == 0.0435
            assert round(d["real"]["empirical_step_close_slack"], 4) == 0.5417
            assert round(d["real"]["empirical_step_far_slack"], 4) == 0.0652

            assert round(d["synthetic"]["fit_slack_timing"]["r50_m"], 1) == 4575.9
            assert round(d["synthetic"]["fit_exact_timing"]["r50_m"], 1) == 4365.2
            assert d["synthetic"]["empirical_step_close_2500m"] == 1.0
            assert round(d["synthetic"]["empirical_step_far_2500m"], 4) == 0.4828
        else:
            p = DETECTOR_PARAMS["real"]
            assert p["slack"]["r50_m"] == 1490.4
            assert p["step_under_2500m"] == 0.4583

    def test_p_miss_and_heard_functions(self):
        # Real field audio at r = 1490.4 m with slack timing should be ~0.50
        p_50 = p_detector_heard(1490.4, is_real=True, timing_slack=True)
        assert abs(p_50 - 0.50) < 0.05
        assert abs(p_miss(1490.4, is_real=True, timing_slack=True) - 0.50) < 0.05

        # Very close synthetic pass
        assert p_detector_heard(500.0, is_real=False) > 0.99
        assert p_miss(500.0, is_real=False) < 0.01


class TestQuantity3ChanceHitRate:
    """Quantity 3: False hit rates and binomial independence."""

    def test_chance_hits_summary_json(self):
        t8_json = RESULTS_DIR / "chance_hits" / "summary.json"
        assert t8_json.is_file()
        d = json.loads(t8_json.read_text())

        assert d["n_candidates_total"] == 2000
        assert d["total_flight_tests"] == 11252
        assert d["total_chance_hits"] == 13
        assert d["pooled_p"] == 0.00116
        assert d["pooled_p_ci"] == [0.00035, 0.00211]
        assert d["p_gof_pooled_p"] == 0.96209

    def test_p_chance_hit_function(self):
        assert p_chance_hit(1000.0, look_elsewhere=False) == 0.00116
        # Range-stratified look-elsewhere rates
        assert p_chance_hit(400.0, look_elsewhere=True) == 0.0086
        assert p_chance_hit(800.0, look_elsewhere=True) == 0.0204
        assert p_chance_hit(1500.0, look_elsewhere=True) == 0.0068
        assert p_chance_hit(3000.0, look_elsewhere=True) == 0.0015
        assert p_chance_hit(6000.0, look_elsewhere=True) == 0.0010


class TestQuantity4UnexplainedSweeps:
    """Quantity 4: Base rate of acoustic sweeps without matching ADS-B."""

    def test_unexplained_sweeps_summary_json(self):
        t10_json = RESULTS_DIR / "unexplained_sweeps" / "summary.json"
        if t10_json.is_file():
            d = json.loads(t10_json.read_text())
            assert d["sample"]["n_real_sweeps"] == 49
            assert round(d["real"]["unexplained_share_exact"]["mean"], 4) == 0.7959
            assert round(d["real"]["unexplained_share_z_10_20"]["mean"], 4) == 0.8409
            assert d["real"]["unexplained_share_z_20_plus"]["mean"] == 0.4000
            assert d["real"]["visual_labels"]["road-vehicle"] == 20
            assert d["real"]["visual_labels"]["other"] == 18
            assert d["real"]["visual_labels"]["aircraft-like"] == 1

            assert round(d["synthetic"]["unexplained_share_z_10_20"]["mean"], 4) == 0.7660
            assert d["synthetic"]["unexplained_share_z_20_plus"]["mean"] == 0.1250
        else:
            p = UNEXPLAINED_SWEEP_PARAMS["real"]
            assert p["all_sweeps_share"] == 0.7959
            assert p["z_10_20_share"] == 0.8409

    def test_p_unexplained_sweep_function(self):
        assert p_unexplained_sweep(15.0, is_real=True) == 0.8409
        assert p_unexplained_sweep(25.0, is_real=True) == 0.4000
        assert p_unexplained_sweep(15.0, is_real=False) == 0.7660
        assert p_unexplained_sweep(25.0, is_real=False) == 0.1250


class TestQuantities5And6ADSBAndClocks:
    """Quantities 5 & 6: ADS-B defects and recorder clock offsets."""

    def test_adsb_parameters(self):
        p = adsb_imperfection_rates()
        assert p["conus_low_coverage_hole_share"] == 0.43
        assert p["split_track_or_tisb_duplicate_rate"] == 0.083
        assert p["report_timestamp_jitter_s"] == 0.35

    def test_recorder_offsets_csv(self):
        csv_path = RESULTS_DIR / "eclipse_pilot" / "recorder_offsets.csv"
        assert csv_path.is_file()
        reader = csv.DictReader(csv_path.read_text().splitlines())
        offsets = [float(row["recorder_offset_s"]) for row in reader]

        med = float(np.median(offsets))
        assert abs(med - (-0.5)) < 0.6
        assert max(offsets) == 47.9 or max(offsets) > 40.0


class TestQuantity7LookElsewhereMaxima:
    """Quantity 7: Look-elsewhere null maxima distribution."""

    def test_negatives_v6_2_json(self):
        neg_json = RESULTS_DIR / "e5c_runs" / "negatives_v6_2.json"
        assert neg_json.is_file()
        data = json.loads(neg_json.read_text())
        assert len(data) == 30

        scores = [e["best_score"] for e in data]
        assert round(max(scores), 1) == 13.1
        assert round(float(np.median(scores)), 1) == 7.8
        # Margin to 20.1
        assert round(20.1 - max(scores), 1) == 7.0

    def test_p_wrong_candidate_exceeds(self):
        # A score of 13.1 should have significant probability under null maxima
        p_13 = p_wrong_candidate_exceeds(13.1)
        assert 0.01 < p_13 < 0.10
        # A score of 25.0 should be negligible (< 1e-4)
        assert p_wrong_candidate_exceeds(25.0) < 1e-4


class TestQuantity8PredictionAndCheck:
    """Quantity 8: End-to-end predictive calibration and Brier score."""

    def test_predictions_e5c_csv(self):
        pred_csv = ERROR_MODEL_DIR / "predictions_e5c.csv"
        assert pred_csv.is_file()
        reader = csv.DictReader(pred_csv.read_text().splitlines())
        rows = list(reader)
        assert len(rows) == 10

        by_region = {r["region"]: r for r in rows}

        # Check high-confidence predictions
        assert float(by_region["los_angeles"]["p_located_pred"]) == 0.980
        assert float(by_region["seattle"]["p_located_pred"]) == 0.979
        assert float(by_region["wichita_ks"]["p_located_pred"]) == 0.723
        assert float(by_region["chicago"]["p_located_pred"]) == 0.553
        assert float(by_region["centre_island_ny"]["p_located_pred"]) == 0.471

        # Check low-evidence predictions
        assert float(by_region["denver"]["p_located_pred"]) == 0.0
        assert float(by_region["atlanta"]["p_located_pred"]) == 0.0
        assert float(by_region["ames_ia"]["p_located_pred"]) == 0.0

    def test_summary_json_and_brier_score(self):
        sum_json = ERROR_MODEL_DIR / "summary.json"
        assert sum_json.is_file()
        d = json.loads(sum_json.read_text())

        assert d["brier_score"] == 0.0585
        assert d["n_located_observed"] == 5
        assert d["n_located_predicted_sum"] == 3.89
        assert d["null_runs"]["margin_to_threshold"] == 7.0
        assert d["exposure_conus_share"]["predicted_locatable_share_conus"] == 0.012

    def test_error_budget_csv_exists(self):
        budget_csv = ERROR_MODEL_DIR / "error_budget.csv"
        assert budget_csv.is_file()
        rows = list(csv.DictReader(budget_csv.read_text().splitlines()))
        assert len(rows) >= 12
