"""Simple detector on a real NYC railcam hour (skipped without data/youtube). Close low passes: the curve predicted at
the listening point must be found near the ADS-B moment for most passes, and points 300 m / 1 km away must score
lower at the ADS-B moment. Thresholds are the targets the detector is tuned toward (scripts/simple_nyc_test.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
VID, HOUR = "81zxtE82Eik", 2
pytestmark = pytest.mark.skipif(not (ROOT / f"data/youtube/nyc20/audio/{VID}.opus").exists()
                                or not (ROOT / "data/youtube/cams.json").exists(), reason="no NYC data")


@pytest.fixture(scope="module")
def table():
    sys.path.insert(0, str(ROOT / "scripts"))
    import simple_nyc_test as S
    df, _ = S.run(VID, HOUR, max_passes=15)
    return df, S.summarize(df)


def test_found_at_adsb_moment(table):
    df, s = table
    assert s["true"]["found_1s"] >= 0.5


def test_true_point_beats_300m_and_1km(table):
    df, s = table
    assert s["true"]["score_adsb"] > s["300m"]["score_adsb"] > s["1000m"]["score_adsb"]
    assert s["median_ratio_1000m_over_true"] < 0.5


def test_true_point_stands_out_of_chance(table):
    df, s = table
    assert s["true"]["score_adsb"] > 2 * max(s["wrong_time"]["score_adsb"], 0.05)
