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


def test_aircraft_on_tile_boundary_counted_once():
    """Two aircraft within 0.05 deg of 29.5 N, near their cells' centres, (where the old overlapping 5-degree tiles both took them) are each counted
    once, in the 30-min counts (flyby_dispersion) and in the hourly counts (exposure_map)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from exposure_map import DLAT, DLON, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, count_close_by_hour
    from flyby_dispersion import count_close_30min

    lats = np.arange(LAT_MIN, LAT_MAX + 1e-6, DLAT)
    lons = np.arange(LON_MIN, LON_MAX + 1e-6, DLON)
    ix = 400
    # aircraft 0 near the centre of grid row 56 (29.54 N), aircraft 1 near that of row 55 (29.45 N): both in the overlap
    lat = np.r_[lats[56] + np.array([-0.004, 0.0, 0.004]), lats[55] + np.array([0.001, 0.003])]
    lon = np.full(5, lons[ix])
    t = 15 * 3600.0 + np.array([0.0, 10.0, 20.0, 0.0, 10.0])  # UTC 15:00, one window and hour
    z = np.full(5, 300.0)
    hexc = np.array([0, 0, 0, 1, 1])
    c30 = count_close_30min(lat, lon, t, z, hexc, lats, lons)
    c60 = count_close_by_hour(lat, lon, z, t, hexc, lats, lons)
    rows = np.clip(np.rint((lat - LAT_MIN) / DLAT).astype(int), 0, len(lats) - 1)
    assert set(rows) == {55, 56}
    for c in (c30, c60):
        assert int(c.sum()) == 2
        assert int(c[55, ix].sum()) == 1 and int(c[56, ix].sum()) == 1
