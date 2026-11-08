"""Tests for T7: Flyby count dispersion analysis (scripts/flyby_dispersion.py)."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_flyby_dispersion_help():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "flyby_dispersion.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Are close-flyby counts Poisson?" in " ".join(res.stdout.split())


def test_flyby_dispersion_outputs():
    exp_dir = ROOT / "results" / "exposure"
    counts_csv = exp_dir / "dispersion_counts.csv"
    cells_csv = exp_dir / "dispersion_cells.csv"
    models_csv = exp_dir / "dispersion_models.csv"
    shares_csv = exp_dir / "dispersion_corrected_shares.csv"
    summary_json = exp_dir / "dispersion_summary.json"
    summary_md = exp_dir / "dispersion_SUMMARY.md"
    plot_png = exp_dir / "dispersion.png"

    for p in (counts_csv, cells_csv, models_csv, shares_csv, summary_json, summary_md, plot_png):
        assert p.is_file(), f"Missing deliverable {p}"

    df_cells = pd.read_csv(cells_csv)
    assert len(df_cells) == 200
    assert set(df_cells["region"].unique()) == {"west", "central", "northeast", "southeast"}
    assert (df_cells["mean_per_30m"] >= 0.5).all()
    assert float(df_cells["dispersion"].median()) > 1.1

    df_counts = pd.read_csv(counts_csv)
    assert len(df_counts) == 200 * 60

    df_models = pd.read_csv(models_csv)
    assert len(df_models) == 3
    alpha_cell = float(df_models.loc[df_models["model"] == "cell mean", "alpha"].iloc[0])
    alpha_hour = float(df_models.loc[df_models["model"] == "cell x hour-of-day mean", "alpha"].iloc[0])
    assert alpha_cell > alpha_hour > 0.0

    summary = json.loads(summary_json.read_text())
    assert summary["n_sampled_cells"] == 200
    assert summary["windows_per_cell"] == 60
