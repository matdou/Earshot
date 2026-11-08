"""Verification test for T19 real data survey document."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SURVEY_PATH = os.path.join(ROOT, "docs", "real_data_survey.md")


def test_survey_exists_and_contains_sections():
    """Verify docs/real_data_survey.md exists and covers all required candidates and analyses."""
    assert os.path.exists(SURVEY_PATH), "docs/real_data_survey.md is missing"
    with open(SURVEY_PATH) as f:
        content = f.read()

    # Core candidates must be analyzed
    required_candidates = [
        "Eclipse Soundscapes",
        "Australian Acoustic Obs",
        "NEON",
        "National Park Service",
        "AeroSonicDB",
        "Airport Noise Monitoring Terminals",
    ]
    for candidate in required_candidates:
        assert candidate in content, f"Survey missing analysis of {candidate}"

    # Verification & Download Matrix
    assert "Verification & Download Matrix" in content
    assert "| Candidate Source | Exact URL Checked | Verification Date |" in content

    # Hardware references
    assert "AudioMoth" in content
    assert "Song Meter" in content
    assert "Larson Davis" in content or "Sound Level Meter" in content

    # Key analytical dimensions
    assert "Clock Synchronization" in content or "clock" in content.lower()
    assert "Position Accuracy" in content or "GPS" in content
    assert "License" in content or "license" in content.lower()
    assert "Download" in content or "API" in content

    # Ranking table must be present
    assert "| Rank | Dataset Name |" in content
    assert "Rank 1" in content or "**1**" in content


def test_survey_addresses_legal_and_drift_constraints():
    """Verify survey explicitly covers clock drift and privacy/wiretapping constraints."""
    with open(SURVEY_PATH) as f:
        content = f.read()

    # Wiretapping / privacy explanation for airport raw audio
    assert "wiretapping" in content.lower() or "eavesdropping" in content.lower() or "privacy" in content.lower()

    # Clock drift characterization
    assert "drift" in content.lower()


def test_survey_fact_checks_and_provenance():
    """Verify that survey adheres strictly to checked facts and provenance."""
    with open(SURVEY_PATH) as f:
        content = f.read()

    # Site 613 was an erroneous hallucination; must not appear
    assert "613" not in content, "Erroneous 'site 613' must not appear in survey"

    # NEON fact-check: must state that DP1.10003.001 is bird point counts and has NO raw audio product
    assert "Breeding landbird point counts" in content
    assert "No audio product" in content or "no audio product" in content.lower()

    # 126 passes must be traced strictly to the 14 project sites
    assert "126 aircraft passes" in content or "126 matched" in content or "126 passes" in content
    assert "14 project-selected sites" in content or "14 sites" in content
