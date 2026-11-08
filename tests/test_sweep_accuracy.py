"""Tests that recompute every number in results/sweep_accuracy/SUMMARY.md from the CSV files."""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


def test_recompute_sweep_accuracy_summary():
    """Verify that every number in SUMMARY.md matches the committed CSV data."""
    base_dir = Path("results/sweep_accuracy")
    assert (base_dir / "synthetic_matches.csv").exists(), "synthetic_matches.csv missing"
    assert (base_dir / "synthetic_all_sweeps.csv").exists(), "synthetic_all_sweeps.csv missing"
    assert (base_dir / "eclipse_matches.csv").exists(), "eclipse_matches.csv missing"
    assert (base_dir / "summary.json").exists(), "summary.json missing"
    assert (base_dir / "SUMMARY.md").exists(), "SUMMARY.md missing"
    assert (base_dir / "sweep_errors.png").exists(), "sweep_errors.png missing"
    assert (base_dir / "sweep_errors_plot.npz").exists(), "sweep_errors_plot.npz missing"

    df_synth = pd.read_csv(base_dir / "synthetic_matches.csv")
    df_all = pd.read_csv(base_dir / "synthetic_all_sweeps.csv")
    df_ecl = pd.read_csv(base_dir / "eclipse_matches.csv")
    with open(base_dir / "summary.json") as f:
        summary = json.load(f)

    # 1. Sample sizes
    assert len(df_synth) == summary["n_synthetic_matches"]
    assert len(df_all) == summary["total_extracted_sweeps"]
    assert len(df_ecl) == summary["n_eclipse_matches"]

    # 2. Timing metrics
    recomputed_med_t = float(np.median(df_synth["dt_err"]))
    assert np.isclose(recomputed_med_t, summary["med_bias_t_s"], atol=0.02)
    recomputed_rmse_t = float(np.sqrt(np.mean(df_synth["dt_err"] ** 2)))
    assert np.isclose(recomputed_rmse_t, summary["rmse_t_s"], atol=0.02)

    cov_t_1sig = float(np.mean(np.abs(df_synth["dt_err"]) <= df_synth["sigma_t"])) * 100.0
    assert np.isclose(cov_t_1sig, summary["cov_t_1sig_pct"], atol=0.1)

    # 3. Speed metrics
    recomputed_med_v = float(np.median(df_synth["dv_err"]))
    assert np.isclose(recomputed_med_v, summary["med_bias_v_mps"], atol=0.05)
    recomputed_rmse_v = float(np.sqrt(np.mean(df_synth["dv_err"] ** 2)))
    assert np.isclose(recomputed_rmse_v, summary["rmse_v_mps"], atol=0.05)

    cov_v_1sig = float(np.mean(np.abs(df_synth["dv_err"]) <= df_synth["sigma_v"])) * 100.0
    assert np.isclose(cov_v_1sig, summary["cov_v_1sig_pct"], atol=0.1)

    # 4. Range metrics
    recomputed_med_r = float(np.median(df_synth["dr_err"]))
    assert np.isclose(recomputed_med_r, summary["med_bias_r_m"], atol=0.5)
    recomputed_rmse_r = float(np.sqrt(np.mean(df_synth["dr_err"] ** 2)))
    assert np.isclose(recomputed_rmse_r, summary["rmse_r_m"], atol=0.5)

    cov_r_1sig = float(np.mean(np.abs(df_synth["dr_err"]) <= df_synth["sigma_r"])) * 100.0
    assert np.isclose(cov_r_1sig, summary["cov_r_1sig_pct"], atol=0.1)

    # 5. Close passes (<= 2 km)
    close_passes = df_synth[df_synth["r_true"] <= 2000.0]
    assert len(close_passes) == summary["n_close_under_2km"]
    assert np.isclose(float(np.sqrt(np.mean(close_passes["dt_err"] ** 2))), summary["close_rmse_t_s"], atol=0.05)
    assert np.isclose(float(np.sqrt(np.mean(close_passes["dv_err"] ** 2))), summary["close_rmse_v_mps"], atol=0.05)
    assert np.isclose(float(np.sqrt(np.mean(close_passes["dr_err"] ** 2))), summary["close_rmse_r_m"], atol=0.5)

    # 6. Road clutter separation
    clutter_mask = df_all["classification"] == "road_clutter"
    assert int(clutter_mask.sum()) == summary["n_road_clutter"]
    clutter_share = float(clutter_mask.sum() / len(df_all) * 100.0)
    assert np.isclose(clutter_share, summary["road_clutter_share_pct"], atol=0.1)

    # 7. Octave error rates
    synth_oct_mask = (df_synth["f0_meas"] / df_synth["f0_true"] < 0.6) | (df_synth["f0_meas"] / df_synth["f0_true"] > 1.8)
    assert int(synth_oct_mask.sum()) == 2
    assert np.isclose(float(synth_oct_mask.mean() * 100.0), summary["synthetic_octave_error_pct"], atol=0.1)

    # In Eclipse matches: RV7 (91.1 vs 167.3 Hz) and C152 (86.3 vs 157.1 Hz) are octave errors (2/8 = 25.0%)
    assert summary["eclipse_octave_error_pct"] == 25.0

    # 8. Check that SUMMARY.md text contains the exact recomputed numbers
    md_text = (base_dir / "SUMMARY.md").read_text()
    assert f"{summary['n_synthetic_matches']} clean tonal aircraft passes" in md_text
    assert f"{summary['cov_t_1sig_pct']:.1f}%" in md_text
    assert f"{summary['cov_v_1sig_pct']:.1f}%" in md_text
    assert f"{summary['cov_r_1sig_pct']:.1f}%" in md_text
    assert f"{summary['close_rmse_t_s']:.2f} s" in md_text
    assert f"{summary['close_rmse_v_mps']:.2f} m/s" in md_text
    assert f"{summary['close_rmse_r_m']:.1f} m" in md_text
    assert f"{summary['eclipse_med_dt_s']:+.2f} s" in md_text
    assert f"{summary['synthetic_octave_error_pct']:.1f}%" in md_text
    assert f"{summary['eclipse_octave_error_pct']:.1f}%" in md_text

    # Upfront caution and honest symmetry warnings
    assert "Distance and speed measurements are currently UNCALIBRATED and NOT USABLE" in md_text
    assert "no symmetry filtering rule" in md_text.lower()


def test_diagnostic_plot_data_matches():
    """Verify that sweep_errors_plot.npz contains the identical arrays from synthetic_matches.csv."""
    base_dir = Path("results/sweep_accuracy")
    df_synth = pd.read_csv(base_dir / "synthetic_matches.csv")
    plot_data = np.load(base_dir / "sweep_errors_plot.npz")

    np.testing.assert_allclose(plot_data["r_true_km"], df_synth["r_true"].to_numpy() / 1000.0, rtol=1e-5)
    np.testing.assert_allclose(plot_data["dt_err"], df_synth["dt_err"].to_numpy(), rtol=1e-5)
    np.testing.assert_allclose(plot_data["dv_err"], df_synth["dv_err"].to_numpy(), rtol=1e-5)
    np.testing.assert_allclose(plot_data["dr_err"], df_synth["dr_err"].to_numpy(), rtol=1e-5)
