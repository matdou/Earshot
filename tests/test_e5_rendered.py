"""Unit tests for T18 synthetic cases metadata and summary consistency."""

import glob
import json
import os
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results", "e5c")
CSV_PATH = os.path.join(RESULTS_DIR, "cases_40_rendered.csv")
SUMMARY_MD = os.path.join(RESULTS_DIR, "T18_SUMMARY.md")


def test_40_cases_json_exist():
    """Assert all 40 truth JSON files (cases 10 to 49) exist and have valid structure."""
    if not os.path.exists(CSV_PATH):
        pytest.skip("cases_40_rendered.csv not yet built (rendering in progress)")

    df = pd.read_csv(CSV_PATH)
    assert len(df) == 40, f"Expected 40 cases, got {len(df)}"
    assert sorted(df["case"].tolist()) == list(range(10, 50))

    for k in range(10, 50):
        matches = glob.glob(os.path.join(RESULTS_DIR, f"case{k:03d}_*.json"))
        assert len(matches) == 1, f"Missing or multiple json for case {k:03d}"
        with open(matches[0]) as f:
            data = json.load(f)
        assert "lat" in data and "lon" in data and "start" in data and "dur" in data
        assert "rendered" in data
        assert isinstance(data["rendered"], list)


def test_csv_matches_truth_jsons():
    """Verify that every number in the CSV is faithfully computed from the truth JSON."""
    if not os.path.exists(CSV_PATH):
        pytest.skip("cases_40_rendered.csv not yet built")

    df = pd.read_csv(CSV_PATH)
    for _, row in df.iterrows():
        case_id = int(row["case"])
        matches = glob.glob(os.path.join(RESULTS_DIR, f"case{case_id:03d}_*.json"))
        assert len(matches) == 1
        with open(matches[0]) as f:
            data = json.load(f)

        assert abs(data["lat"] - row["lat"]) < 1e-4
        assert abs(data["lon"] - row["lon"]) < 1e-4
        assert abs(data["start"] - row["start_utc"]) < 1.0

        rendered = data.get("rendered", [])
        props = [x for x in rendered if x.get("cls") != "jet"]
        jets = [x for x in rendered if x.get("cls") == "jet"]

        assert int(row["n_tonal"]) == data.get("n_tonal", len(props))
        assert int(row["n_jets"]) == data.get("n_jets", len(jets))

        props_2_5 = sum(1 for p in props if p.get("rmin", 99999) < 2500)
        assert int(row["props_within_2_5km"]) == props_2_5


def test_seasonal_and_regional_balance():
    """Verify 20 summer and 20 winter cases across 20 distinct regions."""
    if not os.path.exists(CSV_PATH):
        pytest.skip("cases_40_rendered.csv not yet built")

    df = pd.read_csv(CSV_PATH)
    summer = df[df["season"] == "summer"]
    winter = df[df["season"] == "winter"]

    assert len(summer) == 20
    assert len(winter) == 20
    assert set(summer["date"]) == {"2025-07-15"}
    assert set(winter["date"]) == {"2025-01-15"}

    # All 20 regions must appear
    assert len(set(df["region"])) == 20


def test_summary_md_consistent_with_csv():
    """Verify that numbers quoted in T18_SUMMARY.md match the CSV exactly."""
    if not os.path.exists(SUMMARY_MD):
        pytest.skip("T18_SUMMARY.md not yet built")

    df = pd.read_csv(CSV_PATH)
    with open(SUMMARY_MD) as f:
        md = f.read()

    n_close_prop = len(df[df["props_within_2_5km"] >= 1])
    n_multi_prop = len(df[df["props_within_2_5km"] >= 2])
    n_zero_prop = len(df[df["props_within_2_5km"] == 0])

    assert f"**{n_close_prop} / 40**" in md
    assert f"**{n_multi_prop} / 40**" in md
    assert f"**{n_zero_prop} / 40**" in md


def test_renderer_filter_parity(tmp_path):
    """Verify bit-for-bit WAV hash and metadata parity between pushdown filter and full load on Case 5."""
    import hashlib
    import subprocess
    import sys

    day = os.path.join(ROOT, "data", "adsb_20250715_conus_low.parquet")
    if not os.path.exists(day):
        pytest.skip(f"Parquet file {day} not found")

    lat = 39.77511872963953
    lon = -105.01129438467763
    start = 1752606039.557515
    dur = 30.0  # sufficient duration to verify audio synthesis pipeline and hash bit-identity
    seed = 5

    w_filtered = str(tmp_path / "filtered.wav")
    w_nofilter = str(tmp_path / "nofilter.wav")

    cmd1 = [sys.executable, os.path.join(ROOT, "scripts", "synth_recording.py"),
            day, str(lat), str(lon), str(start), str(dur), w_filtered, "--seed", str(seed)]
    subprocess.run(cmd1, check=True)

    cmd2 = [sys.executable, os.path.join(ROOT, "scripts", "synth_recording.py"),
            day, str(lat), str(lon), str(start), str(dur), w_nofilter, "--seed", str(seed), "--no-filter"]
    subprocess.run(cmd2, check=True)

    with open(w_filtered, "rb") as f:
        hash_filtered = hashlib.sha256(f.read()).hexdigest()
    with open(w_nofilter, "rb") as f:
        hash_nofilter = hashlib.sha256(f.read()).hexdigest()

    assert hash_filtered == hash_nofilter, f"WAV hashes differ: {hash_filtered} vs {hash_nofilter}"

    with open(str(tmp_path / "filtered.json")) as f:
        meta_filtered = json.load(f)
    with open(str(tmp_path / "nofilter.json")) as f:
        meta_nofilter = json.load(f)

    assert meta_filtered == meta_nofilter, "Truth JSONs differ between filtered and full reads"

