"""Tests verifying documentation integrity and consistency for docs/method.md.

Ensures that:
  1. docs/method.md exists and contains all required technical sections.
  2. The pipeline diagram exists in docs/figures/ and is reproducible via scripts/draw_pipeline_diagram.py.
  3. Every numerical claim cited in the document matches committed result files in results/e5c_runs/.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import pytest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
METHOD_MD = DOCS_DIR / "method.md"
FIGURES_DIR = DOCS_DIR / "figures"
DIAGRAM_SVG = FIGURES_DIR / "pipeline_diagram.svg"
DIAGRAM_PNG = FIGURES_DIR / "pipeline_diagram.png"
DIAGRAM_DATA = FIGURES_DIR / "pipeline_diagram_data.json"


def test_method_doc_structure():
    assert METHOD_MD.is_file(), "docs/method.md does not exist"
    content = METHOD_MD.read_text()

    required_sections = [
        "Problem Formulation and Inputs",
        "Pipeline Architecture",
        "Stage 1: Acoustic Preprocessing and Maps",
        "Stage 2: Coarse Candidate Shortlisting",
        "Stage 3: Likelihood Ratio Scoring Model",
        "Stage 4: Continuous Local Optimization",
        "Stage 5: Statistical Significance and Verdict",
        "Empirical Evaluation Evidence",
    ]
    for sec in required_sections:
        assert sec in content, f"Missing required section in docs/method.md: '{sec}'"


def test_pipeline_diagram_generation():
    assert DIAGRAM_SVG.is_file(), "Pipeline diagram SVG does not exist"
    assert DIAGRAM_PNG.is_file(), "Pipeline diagram PNG does not exist"
    assert DIAGRAM_DATA.is_file(), "Pipeline diagram data JSON does not exist"

    # Verify script execution regenerates files
    cmd = [REPO_ROOT / ".venv" / "bin" / "python3", str(REPO_ROOT / "scripts" / "draw_pipeline_diagram.py")]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert res.returncode == 0
    assert DIAGRAM_SVG.stat().st_size > 1000
    assert DIAGRAM_PNG.stat().st_size > 1000


def test_cited_synthetic_results_match():
    """Verify cited results in docs/method.md match cases_dense_v6_2.jsonl."""
    v6_2_path = REPO_ROOT / "results" / "e5c_runs" / "cases_dense_v6_2.jsonl"
    assert v6_2_path.is_file()

    lines = [json.loads(line) for line in v6_2_path.read_text().strip().split("\n") if line]
    cases_by_region = {row["region"]: row for row in lines}

    # Check 5 located cases
    assert cases_by_region["los_angeles"]["verdict"] == "located"
    assert round(cases_by_region["los_angeles"]["err_m"]) == 103

    assert cases_by_region["seattle"]["verdict"] == "located"
    assert round(cases_by_region["seattle"]["err_m"]) == 40

    assert cases_by_region["chicago"]["verdict"] == "located"
    assert round(cases_by_region["chicago"]["err_m"]) == 262

    assert cases_by_region["wichita_ks"]["verdict"] == "located"
    assert round(cases_by_region["wichita_ks"]["err_m"]) == 123

    assert cases_by_region["centre_island_ny"]["verdict"] == "located"
    assert round(cases_by_region["centre_island_ny"]["err_m"]) == 229

    # Check ambiguous & no match
    assert cases_by_region["phoenix"]["verdict"] == "ambiguous"
    assert cases_by_region["dallas"]["verdict"] == "ambiguous"
    assert cases_by_region["denver"]["verdict"] == "no match"
    assert cases_by_region["atlanta"]["verdict"] == "no match"
    assert cases_by_region["ames_ia"]["verdict"] == "no match"


def test_cited_null_results_match():
    """Verify cited null metrics in docs/method.md match negatives_v6_2.json."""
    neg_path = REPO_ROOT / "results" / "e5c_runs" / "negatives_v6_2.json"
    assert neg_path.is_file()

    neg_data = json.loads(neg_path.read_text())
    assert len(neg_data) == 30

    # 30 of 30 no match
    for entry in neg_data:
        assert entry["verdict"] == "no match"

    scores = [e["best_score"] for e in neg_data]
    max_score = max(scores)
    med_score = float(np.median(scores))

    # Cited: max 13.1, median 7.8
    assert round(max_score, 1) == 13.1
    assert round(med_score, 1) == 7.8
