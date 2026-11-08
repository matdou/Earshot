"""Tests for the Eclipse Soundscapes ground-truth pilot (T4)."""
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_eclipse_pilot_help():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "eclipse_pilot.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Eclipse Soundscapes ground-truth pilot" in res.stdout


def test_eclipse_pilot_sites_and_labels_csv():
    sites_path = ROOT / "results" / "eclipse_pilot" / "sites.csv"
    labels_path = ROOT / "results" / "eclipse_pilot" / "labels.csv"
    summary_path = ROOT / "results" / "eclipse_pilot" / "SUMMARY.md"

    assert sites_path.is_file()
    assert labels_path.is_file()
    assert summary_path.is_file()

    sites = pd.read_csv(sites_path)
    assert len(sites) == 20
    assert (sites["coord_decimals"] >= 5).all()
    assert (sites["nearest_ga_km"] <= 20.0).all()
    assert sites["state"].nunique() >= 6

    labels = pd.read_csv(labels_path)
    required_cols = {
        "site", "file", "t_in_file", "source", "type",
        "matched_hex", "closest_distance_m", "adsb_cpa_s", "clock_offset_s",
    }
    assert required_cols.issubset(set(labels.columns))
    assert set(labels["source"].unique()).issubset({"spectrogram", "adsb_only"})
    spec_rows = labels[labels["source"] == "spectrogram"]
    adsb_rows = labels[labels["source"] == "adsb_only"]
    assert len(spec_rows) >= 8
    assert spec_rows["t_in_file"].notna().all()
    assert adsb_rows["t_in_file"].isna().all()
