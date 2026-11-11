"""Tests for T10: How many strong sounds have no ADS-B aircraft? (scripts/unexplained_sweeps.py).

Verifies that all deliverables exist, that sweeps.csv contains valid data for both
real and synthetic sweeps, that summary.json and SUMMARY.md match the numbers recomputed
from sweeps.csv, and that panel images exist on disk for all unexplained sweeps.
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
from scripts.unexplained_sweeps import cluster_bootstrap_share  # noqa: E402


def test_unexplained_sweeps_help():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "unexplained_sweeps.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "How many strong sounds have no ADS-B aircraft?" in " ".join(res.stdout.split())


def test_unexplained_sweeps_deliverables_exist():
    out_dir = ROOT / "results" / "unexplained_sweeps"
    for name in ("sweeps.csv", "summary.json", "SUMMARY.md"):
        p = out_dir / name
        assert p.is_file(), f"Missing deliverable: {p}"
        assert p.stat().st_size > 0, f"Empty deliverable: {p}"

    panels_dir = out_dir / "panels"
    assert panels_dir.is_dir(), f"Missing panels directory: {panels_dir}"
    panels = list(panels_dir.glob("*.png"))
    assert len(panels) >= 70, f"Expected at least 70 panel images, found {len(panels)}"


def test_unexplained_sweeps_csv_integrity():
    csv_path = ROOT / "results" / "unexplained_sweeps" / "sweeps.csv"
    df = pd.read_csv(csv_path)

    expected_cols = {
        "dataset", "site", "sweep_idx", "t_sweep_s", "z_sweep",
        "classification_exact", "classification_slack", "matched_hex",
        "matched_type", "matched_class", "matched_r_m", "matched_h_s",
        "matched_dt_s", "matched_z_0", "matched_max_slack_z",
        "rec_offset_s", "visual_label", "visual_notes", "panel_file",
    }
    assert expected_cols.issubset(set(df.columns))

    # All sweeps must satisfy z >= 10.0
    assert (df["z_sweep"] >= 10.0).all()

    # Total counts
    assert len(df) == 112
    real_df = df[df["dataset"] == "real"]
    synth_df = df[df["dataset"] == "synthetic"]
    assert len(real_df) == 49
    assert len(synth_df) == 63
    assert real_df["site"].nunique() == 12
    assert synth_df["site"].nunique() == 10

    # Valid classifications
    valid_classes = {"explained-and-found", "explained-not-found", "unexplained"}
    assert set(df["classification_exact"].unique()).issubset(valid_classes)
    assert set(df["classification_slack"].unique()).issubset(valid_classes)

    # Unexplained sweeps must have a panel file on disk
    unexp = df[df["classification_slack"] == "unexplained"]
    assert len(unexp) == 77
    for _, row in unexp.iterrows():
        p_rel = row["panel_file"]
        assert p_rel, f"Missing panel path for unexplained sweep: {row['site']} at {row['t_sweep_s']}s"
        p_abs = ROOT / "results" / "unexplained_sweeps" / p_rel
        assert p_abs.is_file(), f"Panel file does not exist: {p_abs}"
        assert p_abs.stat().st_size > 0


def test_unexplained_sweeps_summary_consistency():
    out_dir = ROOT / "results" / "unexplained_sweeps"
    df = pd.read_csv(out_dir / "sweeps.csv")
    summary = json.loads((out_dir / "summary.json").read_text())
    summary_md = (out_dir / "SUMMARY.md").read_text()

    real_df = df[df["dataset"] == "real"]
    synth_df = df[df["dataset"] == "synthetic"]

    # Real counts
    real_unexp = (real_df["classification_slack"] == "unexplained").sum()
    real_found = (real_df["classification_slack"] == "explained-and-found").sum()
    real_notfound = (real_df["classification_slack"] == "explained-not-found").sum()

    assert real_unexp == 39
    assert real_found == 3
    assert real_notfound == 7
    assert summary["real"]["breakdown"]["unexplained"] == 39
    assert summary["real"]["breakdown"]["explained_and_found"] == 3
    assert summary["real"]["breakdown"]["explained_not_found"] == 7

    # Synthetic counts
    synth_unexp = (synth_df["classification_slack"] == "unexplained").sum()
    synth_found = (synth_df["classification_slack"] == "explained-and-found").sum()
    synth_notfound = (synth_df["classification_slack"] == "explained-not-found").sum()

    assert synth_unexp == 38
    assert synth_found == 22
    assert synth_notfound == 3
    assert summary["synthetic"]["breakdown"]["unexplained"] == 38
    assert summary["synthetic"]["breakdown"]["explained_and_found"] == 22
    assert summary["synthetic"]["breakdown"]["explained_not_found"] == 3

    # Strength breakdown (z >= 20 vs z < 20)
    real_20 = real_df[real_df["z_sweep"] >= 20.0]
    synth_20 = synth_df[synth_df["z_sweep"] >= 20.0]
    assert len(real_20) == 5
    assert (real_20["classification_slack"] == "unexplained").sum() == 2
    assert len(synth_20) == 16
    assert (synth_20["classification_slack"] == "unexplained").sum() == 2

    # Verify key shares appear in SUMMARY.md
    assert "79.6%" in summary_md or f"{39/49:.1%}" in summary_md
    assert "60.3%" in summary_md or f"{38/63:.1%}" in summary_md
    assert "12.5%" in summary_md or f"{2/16:.1%}" in summary_md
    assert "40.0%" in summary_md or f"{2/5:.1%}" in summary_md


def test_cluster_bootstrap_share_helper():
    # 2 clusters, each with 10 rows; cluster A has 10 ones, cluster B has 10 zeros
    df = pd.DataFrame({
        "cluster": ["A"] * 10 + ["B"] * 10,
        "flag": [True] * 10 + [False] * 10,
    })
    res = cluster_bootstrap_share(df, "cluster", "flag", n_boot=200, seed=42)
    assert res["mean"] == 0.5
    assert 0.0 <= res["ci95"][0] <= 0.5
    assert 0.5 <= res["ci95"][1] <= 1.0
