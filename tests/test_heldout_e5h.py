"""Tests for T22 held-out 40-case evaluation."""
import glob
import json
import os
from pathlib import Path


def test_heldout_cases_count_and_completeness():
    """Verify all 40 held-out cases (10-49) completed in cases_time5.jsonl."""
    cases_file = Path("results/e5h/cases_time5.jsonl")
    assert cases_file.exists(), "cases_time5.jsonl must exist"

    rows = [json.loads(line) for line in cases_file.read_text().splitlines() if line.strip()]
    case_ids = sorted(r["case"] for r in rows)
    assert len(case_ids) == 40
    assert case_ids == list(range(10, 50))


def test_heldout_truth_jsons_exist():
    """Verify all 40 truth JSONs exist in results/e5h/."""
    for c in range(10, 50):
        matches = glob.glob(f"results/e5h/case{c:03d}_*.json")
        assert len(matches) == 1, f"Missing or multiple truth jsons for case {c}"
        data = json.load(open(matches[0]))
        assert "lat" in data and "lon" in data and "start" in data
        assert "rendered" in data and "n_tonal" in data


def test_verify_eval_heldout_completeness():
    """Verify all 40 cases have claims verification output."""
    files = sorted(glob.glob("results/verify_eval_heldout/case*.json"))
    assert len(files) == 40

    exact_supp = sum(1 for f in files if json.load(open(f))["true_exact"]["verdict"] == "supported")
    # At least 80% of true exact claims must be supported
    assert exact_supp >= 32, f"Expected >= 32 supported, got {exact_supp}"


def test_displaced_cases_have_explain_artifacts():
    """Verify any case located > 1 km has explain diagnostic files."""
    rows = [json.loads(l) for l in open("results/e5h/cases_time5.jsonl") if l.strip()]
    displaced = [r for r in rows if r.get("verdict") == "located" and r.get("err_m", 0) > 1000]

    assert len(displaced) == 2, "Expected exactly 2 displaced cases in held-out test"
    for d in displaced:
        c = d["case"]
        reg = d["region"]
        case_dir = Path(f"results/e5h/case{c:03d}_{reg}")
        assert (case_dir / "explain.png").exists(), f"Missing explain.png for case {c}"
        assert (case_dir / "explain.json").exists(), f"Missing explain.json for case {c}"
        assert (case_dir / "explain_plot.npz").exists(), f"Missing explain_plot.npz for case {c}"


def test_summary_markdown_exists_and_consistent():
    """Verify results/e5h/SUMMARY.md exists and contains expected key metrics."""
    summary_path = Path("results/e5h/SUMMARY.md")
    assert summary_path.exists()
    content = summary_path.read_text()

    assert "40.0% [26.3% – 55.4%]" in content  # Located & correct CI
    assert "88.9%" in content                  # Precision among located
    assert "case026_phoenix" in content        # Displaced case 26
    assert "case046_phoenix" in content        # Displaced case 46
