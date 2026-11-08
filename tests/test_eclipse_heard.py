"""Tests for T5: Eclipse Soundscapes P(heard | distance) logistic regression (scripts/eclipse_heard.py)."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_eclipse_heard_help():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "eclipse_heard.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "How often is a flyby heard, by distance?" in " ".join(res.stdout.split())


def test_eclipse_heard_rebuild(tmp_path):
    passes_csv = ROOT / "results" / "eclipse_pilot" / "passes.csv"
    summary_md = ROOT / "results" / "eclipse_pilot" / "heard_SUMMARY.md"
    plot_png = ROOT / "results" / "eclipse_pilot" / "heard_vs_distance.png"

    assert passes_csv.is_file()
    assert summary_md.is_file()
    assert plot_png.is_file()

    df = pd.read_csv(passes_csv)
    assert len(df) >= 100
    assert df["site"].nunique() >= 5
    required_cols = {
        "site", "hex", "type", "class", "slant_range_m",
        "alt_m", "background", "heard", "source", "offset_s", "f0_hz", "recorder_offset_s",
    }
    assert required_cols.issubset(set(df.columns))
    assert set(df["source"].unique()).issubset({"spectrogram", "adsb_only"})
    heard = df.dropna(subset=["offset_s"])
    assert float((heard["offset_s"] - heard["recorder_offset_s"]).abs().max()) <= 25.0

    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eclipse_heard.py"),
            "--passes-csv", str(passes_csv),
            "--out-dir", str(tmp_path),
            "--n-boot", "100",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout)
    assert out["n_passes"] == len(df)
    assert out["n_sites"] == df["site"].nunique()
    assert out["beta_full"]["log_r_km"] < 0.0
    assert (tmp_path / "heard_vs_distance.png").is_file()
