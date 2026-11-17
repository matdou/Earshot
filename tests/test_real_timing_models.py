"""Unit tests for timing models on real aircraft finds (ORCS E4200 topic 3)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from scripts.real_timing_models import (
    fit_model,
    km,
    load_real_counts,
    nbd_lp,
    surv,
    waits,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results", "real_timing_models")


def test_synthetic_exponential_recovery():
    """Verify that MLE accurately recovers true Poisson arrival rate lambda."""
    rng = np.random.default_rng(42)
    true_lam = 1.25
    T_max = 4.0
    w = 1.0
    nw = int(T_max / w)
    
    # Simulate arrivals for 500 sessions
    N = 500
    lo_list, hi_list = [], []
    for _ in range(N):
        # Draw waiting time to 1st event
        t = rng.exponential(1.0 / true_lam)
        if t <= T_max:
            m = int(t / w)
            lo_list.append(m * w)
            hi_list.append((m + 1) * w)
        else:
            lo_list.append(T_max)
            hi_list.append(np.inf)
            
    lo = np.array(lo_list)
    hi = np.array(hi_list)
    best, _ = fit_model(lo, hi, kind="pois", weib=False, k=1)
    recovered_lam = float(np.exp(best.x[0]))
    assert abs(recovered_lam - true_lam) / true_lam < 0.15, f"Expected {true_lam}, got {recovered_lam}"


def test_synthetic_weibull_recovery():
    """Verify that MLE recovers sub-exponential shape c < 1 (clustering)."""
    rng = np.random.default_rng(123)
    true_lam = 1.0
    true_c = 0.5
    T_max = 4.0
    
    # In a Weibull process with c, t^c ~ Exp(lambda)
    N = 600
    lo_list, hi_list = [], []
    for _ in range(N):
        u = rng.exponential(1.0 / true_lam)
        t = u ** (1.0 / true_c)
        if t <= T_max:
            m = int(t)
            lo_list.append(float(m))
            hi_list.append(float(m + 1))
        else:
            lo_list.append(T_max)
            hi_list.append(np.inf)
            
    best, _ = fit_model(np.array(lo_list), np.array(hi_list), kind="pois", weib=True, k=1)
    recovered_c = float(np.exp(best.x[-1]))
    assert abs(recovered_c - true_c) / true_c < 0.20, f"Expected c={true_c}, got {recovered_c}"


def test_artifacts_exist():
    """Verify all expected result files and plots are generated."""
    expected_files = [
        "models.csv",
        "timing_models.json",
        "timing_models.png",
        "timing_models_plot.npz",
        "SUMMARY.md",
    ]
    for fn in expected_files:
        path = os.path.join(RES_DIR, fn)
        assert os.path.isfile(path), f"Missing artifact: {path}"


def test_k1_clustering_and_heterogeneity():
    """Verify that on real finds, Weibull shape c < 1 and Pareto II beats Exponential."""
    json_path = os.path.join(RES_DIR, "timing_models.json")
    with open(json_path) as fp:
        data = json.load(fp)
        
    k1 = data["by_k"]["k=1"]
    models = {m["model"]: m for m in k1["models"]}
    
    # 1. Weibull shape c < 1.0 (temporal clustering)
    weib = models["Weibull"]
    assert weib["params"]["c"] < 0.6, f"Weibull shape {weib['params']['c']} should be < 0.6"
    
    # 2. LRT of Exponential vs Weibull is highly significant
    lrt_weib = next(l for l in k1["lrt"] if l["restricted"] == "exponential" and l["general"] == "Weibull")
    assert lrt_weib["p"] < 0.01, f"LRT p-value {lrt_weib['p']} should be < 0.01"
    
    # 3. Pareto II improves LL over Exponential by > 4 units
    exp_ll = models["exponential"]["loglik"]
    pareto_ll = models["exponential-gamma (Pareto II)"]["loglik"]
    assert pareto_ll - exp_ll > 4.0, f"Pareto LL gain {pareto_ll - exp_ll} should be > 4.0"


def test_quantiles_and_good_places():
    """Verify quantile ordering and that top-quartile sites have faster arrival times."""
    csv_path = os.path.join(RES_DIR, "models.csv")
    df = pd.read_csv(csv_path)
    
    for _, row in df.iterrows():
        t50 = row["t50_rand_min"]
        t80 = row["t80_rand_min"]
        t95 = row["t95_rand_min"]
        if pd.notna(t50) and pd.notna(t80) and pd.notna(t95):
            assert t50 < t80 < t95, f"Monotonicity violated for {row['model']} k={row['target_k']}"
            
        t95_good = row["t95_good_min"]
        if pd.notna(t95) and pd.notna(t95_good):
            # For 95% coverage, good places are universally faster than random places
            assert t95_good < t95, f"Good places 95% time {t95_good} should be < random {t95}"

    # For exponential model, lambda_good must exceed lambda_rand for both k=1 and k=3
    exp_k1 = df[(df.target_k == 1) & (df.model == "exponential")].iloc[0]
    assert exp_k1["t50_good_min"] < exp_k1["t50_rand_min"]
    exp_k3 = df[(df.target_k == 3) & (df.model == "exponential")].iloc[0]
    assert exp_k3["t50_good_min"] < exp_k3["t50_rand_min"]


def test_real_vs_adsb_contrast():
    """Verify that real acoustic detection is slower than ADS-B traffic passes."""
    json_path = os.path.join(RES_DIR, "timing_models.json")
    with open(json_path) as fp:
        data = json.load(fp)
        
    if "comparison_real_vs_adsb" in data:
        c1 = data["comparison_real_vs_adsb"]["k=1"]
        # Real finds rate < ADS-B rate
        assert c1["exponential_rate_finds_per_hr"] < c1["exponential_rate_adsb_per_hr"]
        # Median time to real find > time to ADS-B pass
        assert c1["median_min_real_find"] > c1["median_min_adsb_pass"]
        # Real finds show stronger clustering (smaller c) than ADS-B passes
        assert c1["weibull_shape_c_real"] < c1["weibull_shape_c_adsb"]
