"""Unit tests for acoustic Doppler SNR degradation models (ORCS E4200)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from scripts.snr_models import fit_huber_snr, fit_ols

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results", "snr_models")


def test_synthetic_snr_recovery():
    """Verify OLS recovery on synthetic data with known log-range decay and altitude gain."""
    rng = np.random.default_rng(42)
    N = 300
    true_b0 = 5.0
    true_b_logr = -1.80
    true_b_alt = 0.45
    true_sigma = 1.2
    
    r_km = rng.uniform(0.5, 6.0, N)
    alt_km = rng.uniform(0.1, 3.0, N)
    
    z = true_b0 + true_b_logr * np.log(r_km) + true_b_alt * np.log(alt_km) + rng.normal(0.0, true_sigma, N)
    
    X = np.column_stack([np.ones(N), np.log(r_km), np.log(alt_km)])
    names = ["intercept", "log_r", "log_alt"]
    res = fit_ols(X, z, names)
    
    b_rec = res["beta"]
    se = res["coef_rows"]
    
    assert abs(b_rec[1] - true_b_logr) < 2.0 * se[1]["se"], f"Expected {true_b_logr}, got {b_rec[1]}"
    assert abs(b_rec[2] - true_b_alt) < 2.0 * se[2]["se"], f"Expected {true_b_alt}, got {b_rec[2]}"


def test_artifacts_exist():
    """Verify expected result files, CSVs, JSON, and plot artifacts exist."""
    expected = [
        "models.csv",
        "coefficients.csv",
        "snr_models.json",
        "snr_curves.png",
        "snr_curves_plot.npz",
        "SUMMARY.md",
    ]
    for fn in expected:
        p = os.path.join(RES_DIR, fn)
        assert os.path.isfile(p), f"Artifact missing: {p}"


def test_hypothesis_test_outcomes():
    """Verify statistical hypothesis testing conclusions."""
    json_path = os.path.join(RES_DIR, "snr_models.json")
    with open(json_path) as fp:
        data = json.load(fp)
        
    ht = data["hypothesis_tests"]
    
    # 1. Geometric spreading is decisively significant (p < 1e-8)
    geom = ht["geometric_spreading_f_test"]
    assert geom["significant"] is True
    assert geom["p_value"] < 1e-8
    assert geom["decay_rate_per_log_km"] < -1.0
    
    # 2. Acoustic environment (altitude, elevation, background noise) is significant (p < 0.001)
    env = ht["acoustic_environment_f_test"]
    assert env["significant"] is True
    assert env["p_value"] < 0.001


def test_physical_properties():
    """Verify physical properties: decay with distance, positive altitude gain, and threshold horizon."""
    csv_path = os.path.join(RES_DIR, "coefficients.csv")
    df = pd.read_csv(csv_path)
    
    m2_logr = df[(df.model == "M2") & (df.variable == "log_r_km")].iloc[0]
    assert m2_logr["coef"] < 0.0, "Doppler SNR must decay with distance"
    assert m2_logr["p_value"] < 1e-6
    
    m4_alt = df[(df.model == "M4") & (df.variable == "log_alt_km")].iloc[0]
    assert m4_alt["coef"] > 0.0, "Higher altitude must improve line-of-sight and SNR"
    assert m4_alt["p_value"] < 0.05
    
    # Check 50% detection threshold radius R* in (1.0, 2.5) km
    json_path = os.path.join(RES_DIR, "snr_models.json")
    with open(json_path) as fp:
        data = json.load(fp)
    r_star = data["hypothesis_tests"]["geometric_spreading_f_test"]["r_star_50pct_threshold_km"]
    assert 1.0 < r_star < 2.5, f"R* = {r_star} should be in (1.0, 2.5) km"


def test_model_nesting_hierarchy():
    """Verify RSS decreases monotonically as nested terms are added."""
    csv_path = os.path.join(RES_DIR, "models.csv")
    df = pd.read_csv(csv_path).set_index("model")
    
    rss1 = df.loc["M1: Constant Baseline", "rss"]
    rss2 = df.loc["M2: Geometric Spreading (log r)", "rss"]
    rss3 = df.loc["M3: Geometric + Absorption (log r + r)", "rss"]
    rss4 = df.loc["M4: Acoustic Environment (alt, elev, bg)", "rss"]
    rss5 = df.loc["M5: Environment + Engine Class", "rss"]
    rss6 = df.loc["M6: Site Fixed Effects", "rss"]
    
    assert rss1 > rss2 > rss3 > rss4 > rss5 > rss6
