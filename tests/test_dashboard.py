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

    # Check empirical survival waiting time data
    k1_emp = data["timing"]["k1"]["empirical"]
    assert k1_emp["n_episodes"] == 52
    assert k1_emp["observed_events"] == 38
    assert k1_emp["censored_episodes"] == 14
    assert len(k1_emp["intervals"]) == 4
    assert k1_emp["intervals"][0]["hour"] == 1
    assert k1_emp["intervals"][0]["events"] == 33
    assert k1_emp["intervals"][0]["km_survival"] == 0.3654

    k3_emp = data["timing"]["k3"]["empirical"]
    assert k3_emp["n_episodes"] == 52
    assert k3_emp["observed_events"] == 30
    assert k3_emp["censored_episodes"] == 22
    assert k3_emp["intervals"][0]["km_survival"] == 0.8269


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

    # Tab 2 empirical data & step line elements
    assert "Empirical Kaplan-Meier Step (Field Data)" in html
    assert "empirical-intervals-table" in html
    assert "empirical-finds-badge" in html
    assert "timingTooltip" in html
    assert "getWeibullSurvival" in html


def test_artifact_exists():
    """Verify docs/interactive_findings.html is written and non-empty."""
    assert os.path.isfile(HTML_PATH)
    assert os.path.getsize(HTML_PATH) > 10000
