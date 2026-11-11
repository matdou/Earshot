"""Tests for T9: Detector hit rate at the true place (scripts/detector_hit_rate.py).

Verifies that all deliverables exist, that passes.csv contains valid data for both
real and synthetic passes, that fit.json and SUMMARY.md match the numbers recomputed
from passes.csv, and that the statistical models conform to expected physical bounds.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.detector_hit_rate import fit_logistic_mle, r_at_p  # noqa: E402


def test_detector_hit_rate_help():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "detector_hit_rate.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Measure hit rate of our own detector at the true place" in " ".join(res.stdout.split())


def test_detector_hit_rate_deliverables_exist():
    out_dir = ROOT / "results" / "detector_hit_rate"
    for name in ("passes.csv", "fit.json", "hit_rate.png", "hit_rate_plot.npz", "SUMMARY.md"):
        p = out_dir / name
        assert p.is_file(), f"Missing deliverable: {p}"
        assert p.stat().st_size > 0, f"Empty deliverable: {p}"


def test_detector_hit_rate_passes_csv_integrity():
    csv_path = ROOT / "results" / "detector_hit_rate" / "passes.csv"
    df = pd.read_csv(csv_path)

    expected_cols = {
        "dataset", "site", "hex", "type", "class", "r",
        "z_0", "max_slack_z", "found_0", "found_slack", "t5_heard",
    }
    assert expected_cols.issubset(set(df.columns))

    # Real passes
    df_real = df[df["dataset"] == "real"]
    assert len(df_real) == 126
    assert df_real["site"].nunique() == 14
    real_prop = df_real[df_real["class"].isin(["prop", "rotor", "unknown"])]
    real_jets = df_real[df_real["class"] == "jet"]
    assert len(real_prop) == 70
    assert len(real_jets) == 56

    # Jets must not trigger harmonic spatial detector
    assert int(real_jets["found_0"].sum()) == 0
    assert int(real_jets["found_slack"].sum()) == 0

    # Synthetic passes
    df_synth = df[df["dataset"] == "synthetic"]
    assert len(df_synth) == 51
    assert df_synth["site"].nunique() == 10
    assert df_synth["r"].max() <= 9000.0


def test_detector_hit_rate_summary_and_fit_consistency():
    out_dir = ROOT / "results" / "detector_hit_rate"
    df = pd.read_csv(out_dir / "passes.csv")
    fit = json.loads((out_dir / "fit.json").read_text())
    summary_md = (out_dir / "SUMMARY.md").read_text()

    real_prop = df[(df["dataset"] == "real") & (df["class"].isin(["prop", "rotor", "unknown"]))]
    synth_prop = df[(df["dataset"] == "synthetic") & (df["class"].isin(["prop", "rotor", "unknown"]))]

    # 1. Check empirical fractions
    synth_close = synth_prop[synth_prop["r"] < 2500]
    synth_far = synth_prop[synth_prop["r"] >= 2500]
    real_close = real_prop[real_prop["r"] < 2500]
    real_far = real_prop[real_prop["r"] >= 2500]

    assert len(synth_close) == 22
    assert int(synth_close["found_0"].sum()) == 22  # 100%
    assert len(synth_far) == 29
    assert int(synth_far["found_0"].sum()) == 14

    assert len(real_close) == 24
    assert int(real_close["found_0"].sum()) == 11   # 45.8%
    assert int(real_close["found_slack"].sum()) == 13  # 54.2%
    assert len(real_far) == 46
    assert int(real_far["found_0"].sum()) == 2     # 4.3%
    assert int(real_far["found_slack"].sum()) == 3  # 6.5%

    assert pytest.approx(fit["synthetic"]["empirical_step_close_2500m"]) == 1.0
    assert pytest.approx(fit["synthetic"]["empirical_step_far_2500m"], abs=1e-3) == 14 / 29
    assert pytest.approx(fit["real"]["empirical_step_close_2500m"], abs=1e-3) == 11 / 24
    assert pytest.approx(fit["real"]["empirical_step_far_2500m"], abs=1e-3) == 2 / 46

    # 2. Check summary text mentions key counts
    assert "22/22" in summary_md
    assert "14/29" in summary_md
    assert "11/24" in summary_md
    assert "2/46" in summary_md

    # 3. Model comparison: synthetic audio is significantly easier than real audio
    r50_synth = fit["synthetic"]["fit_exact_timing"]["r50_m"]
    r50_real = fit["real"]["fit_exact_timing"]["r50_m"]
    assert r50_synth > 3500.0, f"Synthetic r50 should be > 3500m, got {r50_synth}"
    assert r50_real < 2000.0, f"Real r50 should be < 2000m, got {r50_real}"
    assert r50_synth > 2.0 * r50_real


def test_detector_hit_rate_plot_npz():
    plot_npz = ROOT / "results" / "detector_hit_rate" / "hit_rate_plot.npz"
    data = np.load(plot_npz)
    for key in ("r_grid", "curve_real", "curve_real_lo", "curve_real_hi", "curve_synth", "bins"):
        assert key in data
    assert len(data["r_grid"]) == len(data["curve_real"])
    assert np.all(data["curve_real"] >= 0.0) and np.all(data["curve_real"] <= 1.0)
    assert np.all(data["curve_synth"] >= 0.0) and np.all(data["curve_synth"] <= 1.0)


def test_logistic_fit_helpers():
    # Synthetic test data: perfect step at 2000 m
    r = np.array([500, 1000, 1500, 2500, 3000, 4000], dtype=float)
    y = np.array([1, 1, 1, 0, 0, 0], dtype=float)
    a, b = fit_logistic_mle(r, y)
    assert b < 0.0  # Detection probability decreases with distance
    r50 = r_at_p(a, b, 0.5)
    assert 1500.0 < r50 < 2500.0
