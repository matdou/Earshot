"""Tests for scripts/case_report.py (T17)."""
import json
from pathlib import Path
import pytest

from scripts.case_report import resolve_case_inputs, build_markdown_report


def test_resolve_case_inputs_positive():
    """Verify input resolution for a synthetic case with ground truth."""
    case_path = "results/e5c/case005_denver"
    info = resolve_case_inputs(case_path)
    assert info["case_name"] == "case005_denver"
    assert not info["is_negative"]
    assert info["truth"] is not None
    assert "lat" in info["truth"]
    assert info["spec_path"].exists()
    assert info["loud_path"].exists()
    assert info["tbd_path"].exists()
    assert "best" in info["tbd"]


def test_resolve_case_inputs_negative():
    """Verify input resolution for a negative / null calibration run."""
    case_path = "results/negatives/synth_wrong_time_case002_dallas"
    info = resolve_case_inputs(case_path)
    assert info["case_name"] == "synth_wrong_time_case002_dallas"
    assert info["is_negative"]
    assert info["truth"] is None
    assert info["spec_path"].exists()
    assert info["day_parquet"].name == "adsb_20250715_conus_low.parquet"
    assert info["tbd_path"].exists()
    assert "best" in info["tbd"]


def test_build_markdown_report(tmp_path):
    """Verify report formatting and section assembly."""
    case_info = resolve_case_inputs("results/e5c/case005_denver")
    dummy_explain = {
        "points": [
            {
                "name": "truth",
                "score": 7.14,
                "terms": [{"kind": "prop", "type": "DA40", "hex": "a99af8", "r": 1500, "heard_s": 1545, "z": 7.0, "heard": True, "points": 3.74, "note": ""}],
                "unexplained": [1575.0],
            }
        ],
        "strong_sweeps": [(1575.0, 16.0)],
    }
    dummy_simulate = {
        "points": [
            {"name": "truth", "similarity": 0.841, "recall": 0.68, "precision": 0.68, "n_tonal": 2, "n_jets": 1, "props_within_2_5km": 2}
        ]
    }

    out_md = tmp_path / "case005_denver.md"
    build_markdown_report(
        case_info=case_info,
        explain_data=dummy_explain,
        simulate_data=dummy_simulate,
        out_md=str(out_md),
        explain_img="case005_denver_explain.png",
        simulate_img="case005_denver_simulate.png",
    )

    assert out_md.exists()
    text = out_md.read_text()
    assert "# Case Report: `case005_denver`" in text
    assert "Verdict" in text
    assert "Position Error" in text
    assert "Rank 2011" in text
    assert "Top Scored Candidates" in text
    assert "Doppler Pitch and Per-Flight Evidence" in text
    assert "Acoustic Spectrogram Simulation & Compare" in text
    assert "Execution Timings and Search Diagnostics" in text
