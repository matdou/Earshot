"""Ablate per-level zoom schedules vs simple single constants across L0 (2 km) -> L3 (31 m).

Tests whether changing `window_half_s`, `tol_s` (+ re-centering), and `max_slant_m` across
zoom levels actually helps, or if a single constant across all 4 levels works just as well.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time

import pandas as pd

from earshot.core.audio import FS, decode_audio
from earshot.core.tracks import load_tracks
from earshot.datasets.gt import load_gt
from earshot.search import (
    attach_candidates,
    detect_flybys,
    split_cells,
    successive_halving_level,
    tiles_to_arms,
    vote_tiles,
)
from .locate_audio import FAST_CFG, _medsub_spec, classify_type

WP_DIR = Path("data/winterpark")
META_PATH = WP_DIR / "metadata.json"
ADSB_PATH = WP_DIR / "adsb" / "adsb_20261202_winterpark.parquet"

_GT = load_gt(WP_DIR)
GT_LAT, GT_LON = _GT if _GT is not None else (float("nan"), float("nan"))


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return float(math.hypot((lat2 - lat1) * m_lat, (lon2 - lon1) * m_lon))


def run_cfg(
    label: str,
    top_tiles: list,
    pass_items: list,
    ref_lat: float,
    ref_lon: float,
    win_sched: tuple[float, float, float, float],
    tol_sched: tuple[float, float, float, float],
    slant_sched: tuple[float, float, float, float],
    recenter_dt: bool = True,
) -> dict:
    t0 = time.perf_counter()
    rounds_sched = [
        [(6, 10), (16, 5), (24, 3)],
        [(6, 16), (14, 6), (26, 2)],
        [(6, 12), (16, 4), (24, 2)],
        [(8, 10), (20, 3), (40, 1)],
    ]
    cur_arms = tiles_to_arms(top_tiles, tile_km=2.0, ref_lat=ref_lat)
    dt_center = -3.0
    total_evals = 0
    errs = []
    for lv in range(4):
        if lv > 0:
            cur_arms = split_cells(cur_arms, 4, lv)
        active = attach_candidates(cur_arms, pass_items, ref_lat, ref_lon, slant_sched[lv], order="closest")
        survivors, evs, _ = successive_halving_level(
            active, pass_items, FAST_CFG, ref_lat, ref_lon, win_sched[lv], tol_sched[lv], rounds_sched[lv], dt_center=dt_center
        )
        total_evals += evs
        if recenter_dt:
            dt_center = survivors[0].best_dt
        errs.append(haversine_m(survivors[0].lat, survivors[0].lon, GT_LAT, GT_LON))
        cur_arms = survivors
    elapsed = time.perf_counter() - t0
    best = cur_arms[0]
    return {
        "label": label,
        "err_m": errs[-1],
        "errs": errs,
        "score": best.score,
        "evals": total_evals,
        "time_s": elapsed,
    }


def main() -> None:
    meta = json.loads(META_PATH.read_text())
    t0 = time.perf_counter()
    events_scored = []
    specs_by_clip = []
    for idx, true_iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        clip = meta["clips"][idx]
        w0 = datetime.fromisoformat(true_iso).timestamp()
        dur = float(clip["duration_s"])
        audio = decode_audio(WP_DIR / clip["file"], 0.0, dur, fs=FS)
        specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in FAST_CFG.items()}
        specs_by_clip.append((w0, dur, specs))
        for ev in detect_flybys(specs["prop"], f_lo=50.0, f_hi=260.0, n_harm=4):
            events_scored.append((ev.margin, w0 + ev.t_cpa_s))
    events_scored.sort(reverse=True)
    adsb_df = pd.read_parquet(ADSB_PATH)
    # Use the best Action 2 voting config (top 20 events, dt_tol=6s, rad=2km)
    top_tiles = vote_tiles([t for _, t in events_scored[:20]], adsb_df, tile_km=2.0, radius_km=2.0, dt_tol_s=6.0, max_alt_m=4000.0, top_k=15)

    ref_lat = float(adsb_df["lat"].median())
    ref_lon = float(adsb_df["lon"].median())
    pass_items = []
    for w0, dur, specs in specs_by_clip:
        tracks = load_tracks([ADSB_PATH], ref_lat, ref_lon, w0 - 120.0, w0 + dur + 120.0, radius_km=40.0)
        for tr in tracks:
            if not (tr.aircraft_type or "").strip():
                continue
            cls = classify_type(tr.aircraft_type)
            if cls in ("prop", "rotor"):
                pass_items.append((cls, tr, tr.xyz, w0, dur, specs[cls]))
    print(f"Prep done in {time.perf_counter() - t0:.1f} s ({len(pass_items)} tracks, {len(top_tiles)} top tiles)\n")

    base_win = (25.0, 25.0, 12.5, 12.5)
    base_tol = (6.0, 4.0, 2.5, 2.0)
    base_sl = (3200.0, 2800.0, 2800.0, 2800.0)

    groups = [
        ("1. DOPPLER WINDOW (window_half_s)", [
            ("Schedule 25->25->12.5->12.5", base_win, base_tol, base_sl, True),
            ("Constant 10.0 s", (10.0, 10.0, 10.0, 10.0), base_tol, base_sl, True),
            ("Constant 12.5 s", (12.5, 12.5, 12.5, 12.5), base_tol, base_sl, True),
            ("Constant 18.0 s", (18.0, 18.0, 18.0, 18.0), base_tol, base_sl, True),
            ("Constant 25.0 s", (25.0, 25.0, 25.0, 25.0), base_tol, base_sl, True),
            ("Constant 35.0 s", (35.0, 35.0, 35.0, 35.0), base_tol, base_sl, True),
        ]),
        ("2. TIME SEARCH (tol_s & dt re-centering)", [
            ("Schedule 6->4->2.5->2 (recenter)", base_win, base_tol, base_sl, True),
            ("Constant ±2.0 s (recenter)",       base_win, (2.0, 2.0, 2.0, 2.0), base_sl, True),
            ("Constant ±2.0 s (NO recenter)",    base_win, (2.0, 2.0, 2.0, 2.0), base_sl, False),
            ("Constant ±4.0 s (recenter)",       base_win, (4.0, 4.0, 4.0, 4.0), base_sl, True),
            ("Constant ±6.0 s (NO recenter)",    base_win, (6.0, 6.0, 6.0, 6.0), base_sl, False),
        ]),
        ("3. MAX SLANT DISTANCE (max_slant_m)", [
            ("Schedule 3.2->2.8->2.8->2.8 km", base_win, base_tol, base_sl, True),
            ("Constant 2.5 km", base_win, base_tol, (2500.0, 2500.0, 2500.0, 2500.0), True),
            ("Constant 2.8 km", base_win, base_tol, (2800.0, 2800.0, 2800.0, 2800.0), True),
            ("Constant 3.2 km", base_win, base_tol, (3200.0, 3200.0, 3200.0, 3200.0), True),
            ("Constant 4.0 km", base_win, base_tol, (4000.0, 4000.0, 4000.0, 4000.0), True),
        ]),
        ("4. ALL-CONSTANT SIMPLEST MODELS (zero schedule!)", [
            ("ALL CONST: win=12.5, tol=4, sl=2.8k", (12.5,)*4, (4.0,)*4, (2800.0,)*4, False),
            ("ALL CONST: win=18.0, tol=4, sl=2.8k", (18.0,)*4, (4.0,)*4, (2800.0,)*4, False),
            ("ALL CONST: win=25.0, tol=4, sl=2.8k", (25.0,)*4, (4.0,)*4, (2800.0,)*4, False),
            ("ALL CONST: win=12.5, tol=2, sl=2.8k", (12.5,)*4, (2.0,)*4, (2800.0,)*4, True),
        ]),
    ]

    t_all = time.perf_counter()
    for gname, cfgs in groups:
        print(f"\n=== {gname} ===")
        print(f"{'Config':<38} | {'L3 Err':>7} {'Z/√n':>6} {'Time':>6} | L0 -> L1 -> L2 -> L3 (m)")
        print("-" * 92)
        for lbl, ws, ts, sl, rc in cfgs:
            r = run_cfg(lbl, top_tiles, pass_items, ref_lat, ref_lon, ws, ts, sl, rc)
            e_str = " -> ".join(f"{e:4.0f}" for e in r["errs"])
            print(f"{r['label']:<38} | {r['err_m']:6.1f}m {r['score']:6.1f} {r['time_s']:5.1f}s | {e_str}")
    print(f"\nTotal ablation time: {time.perf_counter() - t_all:.1f} s")


if __name__ == "__main__":
    main()
