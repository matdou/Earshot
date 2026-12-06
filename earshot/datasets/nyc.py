"""Clean dataset definitions & paths for NYC railcam, Manhattan street clip, and US CONUS ADS-B.

Unlike A2O (whose exact sensor coordinates are private and stay in gitignored
`data/a2o/private_sites.json`), the NYC railcam and team Manhattan clip positions are
public/team-owned and defined cleanly here. All large audio and ADS-B files live under
gitignored `data/`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Site:
    name: str
    lat: float
    lon: float
    mic_z_m: float = 2.0

    @property
    def mic_xyz(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.mic_z_m], dtype=float)


# Public NYC YouTube railcam (stream 81zxtE82Eik)
YOUTUBE_DIR = Path("data/youtube")
NYC_RAILCAM = Site(name="NYC Railcam (81zxtE82Eik)", lat=40.876903, lon=-73.917781, mic_z_m=1.5)
RAILCAM_STREAM_ID = "81zxtE82Eik"
RAILCAM_AUDIO = YOUTUBE_DIR / "audio" / f"{RAILCAM_STREAM_ID}.opus"
RAILCAM_ADSB = [
    YOUTUBE_DIR / "adsb" / "adsb_20251021_nyc.parquet",
    YOUTUBE_DIR / "adsb" / "adsb_20251022_nyc.parquet",
]
RAILCAM_CLOCKS_CSV = YOUTUBE_DIR / "clocks.csv"
RAILCAM_PASSES_CSV = YOUTUBE_DIR / "contrast_passes.csv"

# Team-recorded unseen 20-minute Manhattan street clip (2026-11-07 14:12:04 UTC)
MANHATTAN_DIR = Path("data/manhattan")
MANHATTAN_CLIP = Site(name="Manhattan Street Clip", lat=40.814806, lon=-73.959519, mic_z_m=10.0)
MANHATTAN_AUDIO = MANHATTAN_DIR / "audio" / "manhattan_street.m4a"
MANHATTAN_ADSB = MANHATTAN_DIR / "adsb" / "adsb_20261107_nyc.parquet"

# National US low-altitude ADS-B parquet (2025-07-15) for count & waiting-time models
CONUS_DIR = Path("data/conus")
CONUS_ADSB = CONUS_DIR / "adsb_20250715_conus_low.parquet"
