"""Tests for T7: Flyby count dispersion analysis (scripts/flyby_dispersion.py).

Verifies that all CSV deliverables exist and recomputes the summary numbers directly from the
committed CSVs, asserting that results/exposure/dispersion_SUMMARY.md matches them.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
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


def test_flyby_dispersion_csvs_match_summary_md():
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

    md_text = summary_md.read_text().replace("\\%", "%")
    df_counts = pd.read_csv(counts_csv)
    df_cells = pd.read_csv(cells_csv)
    df_models = pd.read_csv(models_csv)
    df_shares = pd.read_csv(shares_csv)
    summary = json.loads(summary_json.read_text())

    # 1. Recompute per-cell mean, variance, and dispersion from raw window counts (dispersion_counts.csv)
    assert len(df_counts) == 200 * 60
    grp = df_counts.groupby("cell", sort=False)["count"]
    re_mean = grp.mean().to_numpy()
    re_var = grp.var(ddof=1).to_numpy()
    re_disp = re_var / re_mean

    assert np.allclose(re_mean, df_cells["mean_per_30m"].to_numpy(), atol=1e-3)
    assert np.allclose(re_var, df_cells["var"].to_numpy(), atol=1e-3)
    assert np.allclose(re_disp, df_cells["dispersion"].to_numpy(), atol=1e-3)

    med_d = f"{np.median(re_disp):.3f}"
    q25_d = f"{np.percentile(re_disp, 25):.3f}"
    q75_d = f"{np.percentile(re_disp, 75):.3f}"
    assert med_d == f"{summary['dispersion_median']:.3f}"
    assert med_d in md_text
    assert q25_d in md_text and q75_d in md_text

    n_p05 = int((df_cells["p_poisson_dispersion"] < 0.05).sum())
    n_lr05 = int((df_cells["p_lr"] < 0.05).sum())
    assert f"{n_p05} / 200" in md_text
    assert f"{n_lr05} / 200" in md_text

    # 2. Verify model table numbers from dispersion_models.csv appear in dispersion_SUMMARY.md
    for _, row in df_models.iterrows():
        assert f"{row['pearson_dispersion']:.3f}" in md_text
        assert f"{row['alpha']:.4f}" in md_text
        assert f"{row['alpha_lo']:.4f}" in md_text
        assert f"{row['alpha_hi']:.4f}" in md_text

    # 3. Recompute P(>= k) averages across the 200 cells and check against dispersion_SUMMARY.md
    for k in (1, 2, 4):
        obs_pct = f"{df_cells[f'obs_ge{k}'].mean() * 100:.2f}%"
        pois_pct = f"{df_cells[f'poisson_ge{k}'].mean() * 100:.2f}%"
        nb_pct = f"{df_cells[f'nb_ge{k}'].mean() * 100:.2f}%"
        assert obs_pct in md_text
        assert pois_pct in md_text
        assert nb_pct in md_text

    # 4. Verify corrected CONUS share table numbers from dispersion_corrected_shares.csv appear in dispersion_SUMMARY.md
    for _, row in df_shares.iterrows():
        assert f"{row['t6_share_mean_ge_k'] * 100:.2f}%" in md_text
        assert f"{row['observed_share_windows_ge_k'] * 100:.2f}%" in md_text
        assert f"{row['poisson_share_ge_k'] * 100:.2f}%" in md_text
        assert f"{row['nb_share_ge_k'] * 100:.2f}%" in md_text
