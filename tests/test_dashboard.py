"""Unit tests for the visual findings interactive HTML dashboard."""
import os
import pytest

from scripts.generate_findings_dashboard import generate_html, load_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML_PATH = os.path.join(ROOT, "docs", "interactive_findings.html")


def test_load_data_integrity():
    """Verify data packaging extracts valid flyby points and model parameters."""
    data = load_data()
    assert "flybys" in data
    assert len(data["flybys"]) == 292
    assert "timing" in data
    assert "bandit" in data
    assert "clock" in data
    
    # Check flyby sample properties
    f0 = data["flybys"][0]
    assert "r" in f0
    assert "z" in f0
    assert "alt" in f0
    assert "found" in f0


def test_html_generation():
    """Verify HTML generation contains required components and valid structure."""
    data = load_data()
    html = generate_html(data)
    
    assert "<!DOCTYPE html>" in html
    assert "Earshot Acoustic Modeling & Localization Findings" in html
    assert "snrCanvas" in html
    assert "timingCanvas" in html
    assert "banditCanvas" in html
    assert "clockCanvas" in html
    assert "Detection Horizon R*" in html
    assert "Successive Halving" in html


def test_artifact_exists():
    """Verify docs/interactive_findings.html is written and non-empty."""
    assert os.path.isfile(HTML_PATH)
    assert os.path.getsize(HTML_PATH) > 10000
