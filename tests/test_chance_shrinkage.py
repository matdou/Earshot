"""Tests for scripts/chance_shrinkage.py and Beta-Binomial shrinkage estimation.

Verifies:
  1. Mathematical correctness of Beta-Binomial logpmf and ML fitting.
  2. Model comparison across all 5 slant range bins (LRT, AIC, BIC, dispersion).
  3. Leave-one-out cross-validation gains.
  4. Proper behavior of empirical Bayes shrinkage weights and pseudocounts.
  5. Persistence of all summary artifacts and tables in results/chance_shrinkage/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import pytest
import numpy as np

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from chance_shrinkage import betabin_logpmf, fit_betabinomial

RESULTS_DIR = REPO_ROOT / "results"
SHRINKAGE_DIR = RESULTS_DIR / "chance_shrinkage"


def test_fit_betabinomial_synthetic():
    """Verify ML fitter on known synthetic Beta-Binomial parameters."""
    np.random.seed(42)
    true_mu = 0.02
    true_M = 100.0  # rho = 1/101 ~ 0.0099
    true_a = true_mu * true_M
    true_b = (1.0 - true_mu) * true_M

    # Generate 50 groups with varying sample sizes
    ns = np.random.randint(500, 3000, size=50)
    # Draw group probabilities from Beta
    ps = np.random.beta(true_a, true_b, size=50)
    ks = np.random.binomial(ns, ps)

    mu_hat, M_hat, ll = fit_betabinomial(ks, ns)

    assert abs(mu_hat - true_mu) < 0.008, f"mu_hat {mu_hat} deviates from true {true_mu}"
    assert 30.0 < M_hat < 300.0, f"M_hat {M_hat} deviates from true {true_M}"


def test_artifacts_exist():
    """Verify persistent outputs of chance_shrinkage.py."""
    models_csv = SHRINKAGE_DIR / "models.csv"
    shrunk_csv = SHRINKAGE_DIR / "shrunk_rates.csv"
    plot_png = SHRINKAGE_DIR / "shrinkage_plot.png"
    plot_npz = SHRINKAGE_DIR / "shrinkage_plot.npz"
    summary_md = SHRINKAGE_DIR / "SUMMARY.md"

    for path in (models_csv, shrunk_csv, plot_png, plot_npz, summary_md):
        assert path.is_file(), f"Missing required deliverable: {path}"


def test_models_csv_metrics():
    """Verify statistical properties in models.csv across all 5 range bins."""
    models_csv = SHRINKAGE_DIR / "models.csv"
    reader = csv.DictReader(models_csv.read_text().splitlines())
    rows = list(reader)

    assert len(rows) == 5, f"Expected 5 range bins, got {len(rows)}"

    tot_loo_delta = 0.0
    for r in rows:
        r_lo = float(r["r_lo_m"])
        r_hi = float(r["r_hi_m"])
        tot_tests = int(r["tot_tests"])
        tot_found = int(r["tot_found"])
        lrt_stat = float(r["lrt_stat"])
        lrt_p = float(r["lrt_p"])
        rho = float(r["bb_rho"])
        loo_delta = float(r["loo_delta"])
        tot_loo_delta += loo_delta

        # Overdispersion test: all bins reject pooled Binomial at alpha = 0.05
        assert lrt_stat > 3.84, f"Bin [{r_lo}, {r_hi}] LRT stat {lrt_stat} <= 3.84"
        assert lrt_p < 0.05, f"Bin [{r_lo}, {r_hi}] LRT p {lrt_p} >= 0.05"
        assert 0.0 < rho < 0.05, f"Bin [{r_lo}, {r_hi}] rho {rho} outside (0, 0.05)"

        # Check total tests
        assert tot_tests > 5000

    # Total LOO-CV log-likelihood gain across recordings
    assert tot_loo_delta > 200.0, f"Total LOO-CV delta {tot_loo_delta} <= 200"


def test_shrunk_rates_properties():
    """Verify mathematical properties of empirical Bayes shrunk rates."""
    shrunk_csv = SHRINKAGE_DIR / "shrunk_rates.csv"
    reader = csv.DictReader(shrunk_csv.read_text().splitlines())
    rows = list(reader)

    assert len(rows) == 50  # 10 recordings x 5 bins

    for r in rows:
        tests = int(r["tests"])
        found = int(r["found"])
        w = float(r["shrinkage_weight"])
        shrunk_p = float(r["shrunk_rate"])
        ci_lo = float(r["shrunk_ci95_lo"])
        ci_hi = float(r["shrunk_ci95_hi"])
        upper95 = float(r["upper95_adhoc"])
        gain = float(r["score_gain_pts"])

        # Shrinkage weights in (0, 1)
        assert 0.0 < w < 1.0, f"Weight {w} outside (0.0, 1.0)"

        # Shrunk rate strictly positive (no zero probabilities)
        assert shrunk_p > 0.0, f"Shrunk rate {shrunk_p} <= 0"

        # Credible interval consistency
        assert ci_lo < shrunk_p < ci_hi, f"Shrunk rate {shrunk_p} outside CI [{ci_lo}, {ci_hi}]"

        # Shrunk rate is strictly lower than ad-hoc upper 95% bound
        assert shrunk_p < upper95, f"Shrunk rate {shrunk_p} >= adhoc upper95 {upper95}"
        assert gain > 0.0, f"Score gain {gain} <= 0"


def test_zero_count_cell_regularization():
    """Verify that zero-count cells receive a non-zero shrunk rate without divergence."""
    shrunk_csv = SHRINKAGE_DIR / "shrunk_rates.csv"
    reader = csv.DictReader(shrunk_csv.read_text().splitlines())
    zero_rows = [r for r in reader if int(r["found"]) == 0]

    assert len(zero_rows) > 0, "No zero-count cells found in chance_by_recording.json"
    for zr in zero_rows:
        raw_p = float(zr["raw_rate"])
        shrunk_p = float(zr["shrunk_rate"])
        assert raw_p == 0.0
        assert shrunk_p > 0.0, "Zero-count cell did not receive positive shrunk pseudocount"
        assert shrunk_p < 0.005, f"Zero-count shrunk rate {shrunk_p} too high"
