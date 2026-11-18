"""Unit tests for multi-armed bandit sequential search (ORCS E4200 topic 5)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from scripts.bandit_search import (
    run_epsilon_greedy,
    run_full_grid,
    run_successive_halving,
    run_thompson_sampling,
    run_ucb1,
    simulate_acoustic_grid,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results", "bandit_search")


def test_synthetic_bandit_execution():
    """Verify all bandit algorithms return valid arm indices and valid pull counts."""
    rng = np.random.default_rng(42)
    K = 100
    M = 10
    grid, X, _ = simulate_acoustic_grid(rng, K=K, M=M)
    
    full_w, full_p, scores = run_full_grid(X)
    assert 0 <= full_w < K
    assert full_p == K * M
    
    sh_w, sh_p = run_successive_halving(X, eta=2)
    assert 0 <= sh_w < K
    assert 0 < sh_p < full_p
    
    ucb_w, ucb_p = run_ucb1(X, budget_frac=0.5)
    assert 0 <= ucb_w < K
    assert 0 < ucb_p <= int(K * M * 0.5) + 1
    
    ts_w, ts_p = run_thompson_sampling(X, budget_frac=0.5)
    assert 0 <= ts_w < K
    assert 0 < ts_p <= int(K * M * 0.5) + 1
    
    eps_w, eps_p = run_epsilon_greedy(X, budget_frac=0.5, eps=0.1)
    assert 0 <= eps_w < K
    assert 0 < eps_p <= int(K * M * 0.5) + 1


def test_artifacts_exist():
    """Verify all result files, CSVs, JSON, and plot artifacts exist."""
    expected = [
        "algorithms.csv",
        "traffic_scaling.csv",
        "bandit_results.json",
        "bandit_pareto.png",
        "bandit_pareto_plot.npz",
        "SUMMARY.md",
    ]
    for fn in expected:
        p = os.path.join(RES_DIR, fn)
        assert os.path.isfile(p), f"Artifact missing: {p}"


def test_sh_speedup_and_accuracy():
    """Verify Successive Halving achieves >= 2x speedup with high accuracy and low regret."""
    csv_path = os.path.join(RES_DIR, "algorithms.csv")
    df = pd.read_csv(csv_path).set_index("algorithm")
    
    sh2 = df.loc["Successive Halving (eta=2)"]
    # >= 2x speedup (evaluates < 50% of full grid pulls)
    assert sh2["speedup_factor"] >= 2.0
    assert sh2["budget_pct"] < 50.0
    
    # High accuracy
    assert sh2["spatial_500m_acc_pct"] >= 85.0
    assert sh2["exact_top1_acc_pct"] >= 80.0
    
    # Near-zero regret (< 0.5 points)
    assert sh2["mean_regret"] < 0.5


def test_sh_beats_ucb_and_thompson():
    """Verify Successive Halving outperforms cumulative-regret bandits in pure exploration."""
    csv_path = os.path.join(RES_DIR, "algorithms.csv")
    df = pd.read_csv(csv_path).set_index("algorithm")
    
    sh2_acc = df.loc["Successive Halving (eta=2)", "spatial_500m_acc_pct"]
    ucb_acc = df.loc["UCB1 (c=1.5)", "spatial_500m_acc_pct"]
    ts_acc = df.loc["Thompson Sampling", "spatial_500m_acc_pct"]
    
    assert sh2_acc > ucb_acc + 20.0, f"SH-2 ({sh2_acc}%) should substantially beat UCB1 ({ucb_acc}%)"
    assert sh2_acc > ts_acc + 20.0, f"SH-2 ({sh2_acc}%) should substantially beat Thompson ({ts_acc}%)"


def test_traffic_scaling_monotonicity():
    """Verify speedup and accuracy across traffic densities M."""
    csv_path = os.path.join(RES_DIR, "traffic_scaling.csv")
    df = pd.read_csv(csv_path)
    
    sh2_df = df[df.algorithm == "SH-2"]
    assert len(sh2_df) >= 3
    # Speedup should remain >= 2.0x across traffic densities
    for _, row in sh2_df.iterrows():
        assert row["mean_speedup"] >= 2.0
        assert row["spatial_acc"] >= 80.0
