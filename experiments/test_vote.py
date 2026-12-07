"""End-to-end Stage 0 test: Action 1 (blind audio detect) -> Action 2 (sparse 2 km ADS-B tile voting).

Tests completely blind localization across the entire 55 x 49 km (2,700 km^2) Greater Orlando
ADS-B dataset (including MCO, KORL, KSFB airports) on Winter Park Clip 1 + Clip 2 (3.58 h).
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time

import pandas as pd

from earshot.core.audio import FS, decode_audio
from earshot.datasets.gt import load_gt
from earshot.search.detect import detect_flybys
from earshot.search.vote import vote_tiles
from .locate_audio import FAST_CFG, _medsub_spec

WP_DIR = Path("data/winterpark")
META_PATH = WP_DIR / "metadata.json"
ADSB_PATH = WP_DIR / "adsb" / "adsb_20261202_winterpark.parquet"

# Optional post-hoc ground truth loaded from gitignored data/winterpark/gt.json
_GT = load_gt(WP_DIR)
GT_LAT, GT_LON = _GT if _GT is not None else (float("nan"), float("nan"))


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return float(math.hypot((lat2 - lat1) * m_lat, (lon2 - lon1) * m_lon))


def main() -> None:
    meta = json.loads(META_PATH.read_text())

    # 1. Action 1: Blind Doppler S-curve detection on Clip 1 + Clip 2 (zero ADS-B)
    t0 = time.perf_counter()
    event_times_utc: list[float] = []
    t_det_total = 0.0
    for idx, true_iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        clip = meta["clips"][idx]
        w0 = datetime.fromisoformat(true_iso).timestamp()
        dur = float(clip["duration_s"])
        audio = decode_audio(WP_DIR / clip["file"], 0.0, dur, fs=FS)
        spec = _medsub_spec(audio, FAST_CFG["prop"])
        td0 = time.perf_counter()
        events = detect_flybys(spec, f_lo=50.0, f_hi=260.0, n_harm=4)
        t_det_total += time.perf_counter() - td0
        print(f"Clip {idx+1} ({dur/60:.1f} min): {len(events)} blind events detected")
        for ev in events:
            event_times_utc.append(w0 + ev.t_cpa_s)
    t_prep_det = time.perf_counter() - t0
    print(f"Total Action 1: {len(event_times_utc)} blind events in {t_det_total:.1f} s detect ({t_prep_det:.1f} s with audio prep)")

    # 2. Action 2: Sparse 2 km tile voting across the ENTIRE 55 x 49 km (2,700 km^2) Orlando ADS-B file
    t1 = time.perf_counter()
    adsb_df = pd.read_parquet(ADSB_PATH)
    t_read = time.perf_counter() - t1

    t2 = time.perf_counter()
    cands = vote_tiles(event_times_utc, adsb_df, tile_km=2.0, radius_km=3.0, dt_tol_s=12.0, max_alt_m=4000.0, top_k=20)
    t_vote = time.perf_counter() - t2
    print(f"Total Action 2: ADS-B load {t_read:.2f} s + sparse 2 km tile voting {t_vote:.3f} s ({len(adsb_df):,} rows)")

    print(f"\nTop 15 candidate 2 km tiles across 2,700 km^2 of Greater Orlando:")
    print(f"{'Rank':>4} {'z_score':>8} {'hits':>5} {'exp':>6} {'err_m':>8}  {'lat, lon'}")
    print("-" * 62)
    for r, c in enumerate(cands[:15], 1):
        err = haversine_m(c.lat, c.lon, GT_LAT, GT_LON)
        tag = "  <--- WINTER PARK!" if err < 2500.0 else ""
        print(f"{r:4d} {c.z_score:8.2f} {c.hits:5d} {c.expected:6.1f} {err:8.0f}  ({c.lat:.4f}, {c.lon:.4f}){tag}")


if __name__ == "__main__":
    main()
