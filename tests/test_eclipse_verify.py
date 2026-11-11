"""Unit tests for Milestone T23: Real recordings benchmark on Eclipse Soundscapes."""
import json
from pathlib import Path
import pytest
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO / "results" / "eclipse_verify"


def test_qualifying_sites():
    passes_file = REPO / "results" / "eclipse_pilot" / "passes.csv"
    assert passes_file.exists(), "passes.csv must exist"
    df = pd.read_csv(passes_file)
    target = df[(df["class"] != "jet") & (df["heard"] == 1) & (df["slant_range_m"] <= 2500)]
    qualifying = sorted(target["site"].unique())
    assert len(qualifying) == 8, f"Expected 8 qualifying sites, got {len(qualifying)}: {qualifying}"
    expected = ['ESID_0175', 'ESID_0377', 'ESID_0755', 'ESID_0757', 'ESID_0786', 'ESID_0912', 'ESID_0917', 'ESID_0921']
    assert qualifying == expected


def test_script_exists():
    script_file = REPO / "scripts" / "eclipse_verify.py"
    assert script_file.exists(), "scripts/eclipse_verify.py must exist"


def test_results_structure():
    if not (RESULTS_DIR / "summary.json").exists():
        pytest.skip("summary.json not yet generated")

    summary_file = RESULTS_DIR / "summary.json"
    with open(summary_file) as f:
        data = json.load(f)

    assert data["n_sites"] == 8
    assert len(data["sites"]) == 8
    assert data["false_claims"]["total"] == 160

    # Ensure every site has the expected outputs
    for s in data["sites"]:
        site_name = s["site"]
        site_dir = RESULTS_DIR / "runs" / site_name
        assert (site_dir / "true_tol60" / "verify.json").exists()
        assert (site_dir / "true_offset_tol5" / "verify.json").exists()
        assert (site_dir / "false_claims.json").exists()
        assert (site_dir / "locate" / "locate.json").exists()
        assert "position_error_m" in s["locate"]
        assert "aircraft_line" in s["locate"]


def test_summary_md_exists():
    summary_md = RESULTS_DIR / "SUMMARY.md"
    if not summary_md.exists():
        pytest.skip("SUMMARY.md not yet generated")
    content = summary_md.read_text()
    assert "# Milestone T23: Real Recordings Benchmark" in content
    assert "ESID_0175" in content
    assert "ESID_0377" in content
