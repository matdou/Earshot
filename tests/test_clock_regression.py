"""Unit tests for recorder clock offset and drift regression (ORCS E4200 topic 6)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from scripts.clock_regression import fit_huber, fit_ols, huber_loss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results", "clock_regression")


def test_synthetic_recovery():
    """Verify OLS parameter and SE recovery on synthetic data with known site offsets and drift."""
    rng = np.random.default_rng(42)
    S = 6
    N_per_site = 20
    true_offsets = np.array([-2.5, -1.0, 0.0, 1.2, 2.0, 3.5])
    true_drift = -0.40  # s/hr
    true_sigma = 1.5    # s
    
    rows = []
    for s_idx, off in enumerate(true_offsets):
        for _ in range(N_per_site):
            t = rng.uniform(0.5, 3.5)
            y = off + true_drift * t + rng.normal(0.0, true_sigma)
            row = np.zeros(S + 1)
            row[s_idx] = 1.0
            row[-1] = t
            rows.append((row, y))
            
    X = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    
    res = fit_ols(X, y)
    recovered_offsets = res["beta"][:S]
    recovered_drift = res["beta"][-1]
    se_drift = res["se_beta"][-1]
    
    # Check drift recovery within 2 standard errors
    assert abs(recovered_drift - true_drift) < 2.0 * se_drift, f"Expected drift {true_drift}, got {recovered_drift}"
    # Check offsets recovery
    assert np.all(np.abs(recovered_offsets - true_offsets) < 2.0 * res["se_beta"][:S])


def test_artifacts_exist():
    """Verify all result files, CSVs, JSON, and plots are produced."""
    expected = [
        "models.csv",
        "site_parameters.csv",
        "clock_models.json",
        "drift_plot.png",
        "drift_plot.npz",
        "SUMMARY.md",
    ]
    for fn in expected:
        p = os.path.join(RES_DIR, fn)
        assert os.path.isfile(p), f"Artifact missing: {p}"


def test_hypothesis_test_outcomes():
    """Verify theoretical statistical conclusions on real flyby measurements."""
    json_path = os.path.join(RES_DIR, "clock_models.json")
    with open(json_path) as fp:
        data = json.load(fp)
        
    ht = data["hypothesis_tests"]
    
    # 1. Site intercepts (M1 vs M2) are statistically significant (p < 0.05)
    site_test = ht["site_intercepts_f_test"]
    assert site_test["p_value"] < 0.05, f"Site intercepts should be significant: p={site_test['p_value']}"
    assert site_test["significant_at_05"] is True
    
    # 2. Common clock drift (M2 vs M3) is NOT statistically significant over 4 hours (p > 0.10)
    drift_test = ht["common_drift_f_test"]
    assert drift_test["p_value"] > 0.10, f"Common drift should not be significant: p={drift_test['p_value']}"
    assert drift_test["significant_at_05"] is False
    
    # 3. Heterogeneous site slopes (M2 vs M4) are NOT statistically significant (p > 0.10)
    slopes_test = ht["site_slopes_f_test"]
    assert slopes_test["p_value"] > 0.10, f"Site slopes should not be significant: p={slopes_test['p_value']}"
    assert slopes_test["significant_at_05"] is False


def test_model_hierarchy():
    """Verify nesting hierarchy of RSS and R^2 across models."""
    csv_path = os.path.join(RES_DIR, "models.csv")
    df = pd.read_csv(csv_path).set_index("model")
    
    rss1 = df.loc["M1: Pooled Constant Offset", "rss"]
    rss2 = df.loc["M2: Site Fixed Intercepts", "rss"]
    rss3 = df.loc["M3: Common Linear Drift", "rss"]
    rss4 = df.loc["M4: Site-Specific Linear Drift", "rss"]
    
    assert rss1 > rss2, f"M2 RSS {rss2} should be strictly less than M1 RSS {rss1}"
    assert rss2 >= rss3, f"M3 RSS {rss3} should be <= M2 RSS {rss2}"
    assert rss3 >= rss4, f"M4 RSS {rss4} should be <= M3 RSS {rss3}"
    
    # R^2 monotonicity
    r2_1 = df.loc["M1: Pooled Constant Offset", "r2"]
    r2_2 = df.loc["M2: Site Fixed Intercepts", "r2"]
    r2_3 = df.loc["M3: Common Linear Drift", "r2"]
    r2_4 = df.loc["M4: Site-Specific Linear Drift", "r2"]
    assert r2_1 == 0.0
    assert r2_2 < r2_3 < r2_4


def test_drift_physical_properties():
    """Verify that estimated drift is consistent with quartz crystal physics."""
    json_path = os.path.join(RES_DIR, "clock_models.json")
    with open(json_path) as fp:
        data = json.load(fp)
        
    drift_test = data["hypothesis_tests"]["common_drift_f_test"]
    delta = drift_test["drift_s_per_h"]
    ppm = drift_test["drift_ppm"]
    
    # AudioMoth quartz oscillators operate within +/- 200 ppm
    assert abs(ppm) < 200.0, f"Drift in ppm ({ppm}) outside physical quartz bounds"
    assert abs(delta) < 1.0, f"Drift ({delta} s/h) should be under 1 second per hour"
