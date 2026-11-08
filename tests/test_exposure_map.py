"""Tests for T6: CONUS exposure map and Part A E5 table (scripts/exposure_map.py)."""
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_exposure_map_help():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "exposure_map.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CONUS 10 km ADS-B prop exposure map" in " ".join(res.stdout.split())


def test_exposure_outputs():
    exp_dir = ROOT / "results" / "exposure"
    part_a_path = exp_dir / "part_a_e5_cases.csv"
    coarse_path = exp_dir / "cells_coarse_50km.csv"
    hr_path = exp_dir / "exposure_by_hour.csv"
    png_path = exp_dir / "exposure_map_3hours.png"
    summary_path = exp_dir / "SUMMARY.md"

    assert part_a_path.is_file()
    assert coarse_path.is_file()
    assert hr_path.is_file()
    assert png_path.is_file()
    assert summary_path.is_file()

    part_a = pd.read_csv(part_a_path)
    assert len(part_a) == 10
    assert int(part_a["correct"].sum()) == 3

    hr_df = pd.read_csv(hr_path)
    assert len(hr_df) >= 24
    assert {"day", "local_hour", "share_all_ge1_per_30m", "share_cov_ge1_per_30m"}.issubset(set(hr_df.columns))

    coarse_df = pd.read_csv(coarse_path)
    assert "elev_m" in coarse_df.columns
    denver = coarse_df[(coarse_df["lat"].between(39.5, 40.1)) & (coarse_df["lon"].between(-105.3, -104.6))]
    assert len(denver) >= 1
    assert float(denver["elev_m"].mean()) > 1400.0
    assert float(denver["daytime_mean_props_per_hr"].max()) > 0.5
