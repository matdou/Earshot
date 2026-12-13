"""Two-site, multi-seed apples-to-apples Bandit Localization Benchmark (L0 2 km -> L3 31 m).

Benchmarks on TWO completely independent 2,700 km^2 sites:
  1. Winter Park, FL (Dec 2, 2026 — 2 hours, suburban eagle cam)
  2. NYC Railcam (Oct 21, 2025 — 3 hours, noisy urban rail corridor)

Runs 5 random seeds for every stochastic method (Thompson, Top-Two TS, SH random order) and also computes
the exact Full Exhaustive (L0–L3) evaluation budget so compute savings are reported transparently.
Caches exact results to `out/bandit_benchmark_2sites.json`.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

from earshot.core.audio import FS, decode_audio
from earshot.core.tracks import load_tracks
from earshot.datasets.gt import load_gt
from earshot.search import (
    attach_candidates,
    detect_flybys,
    exhaustive_level,
    gp_ucb_level,
    lucb_level,
    split_cells,
    successive_halving_level,
    tiles_to_arms,
    ts_level,
    vote_tiles,
)
from .bench import OUT_DIR
from .dataset import ADSB_PATHS, AUDIO_PATH, CAM_LAT, CAM_LON, CLOCKS_CSV, STREAM_ID
from .locate_audio import FAST_CFG, _medsub_spec, classify_type

OUT_JSON = OUT_DIR / "bandit_benchmark_2sites.json"
WIN_H = 18.0
TOL_S = 4.0
MAX_SLANT = 2800.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    m_lat = 111132.0
    m_lon = 111132.0 * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return float(math.hypot((lat2 - lat1) * m_lat, (lon2 - lon1) * m_lon))


def run_one(
    l02_algo: str,
    l3_algo: str,
    order: str,
    top_tiles: list,
    pass_items: list,
    ref_lat: float,
    ref_lon: float,
    gt_lat: float,
    gt_lon: float,
    dt_center: float,
    tight: bool = False,
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    cur_arms = tiles_to_arms(top_tiles, tile_km=2.0, ref_lat=ref_lat)
    total_evals = 0
    traj = []

    sh_rounds = (
        [[(4, 8), (10, 3)], [(4, 10), (10, 2)], [(4, 8), (12, 2)], [(6, 8), (16, 1)]]
        if tight
        else [[(6, 10), (16, 5), (24, 3)], [(6, 16), (14, 6), (26, 2)], [(6, 12), (16, 4), (24, 2)], [(8, 10), (20, 3), (40, 1)]]
    )
    budget_cfg = [
        (3, 4, 220, 24),
        (2, 4, 340, 28),
        (2, 4, 320, 32),
        (1, 5, 340, 40),
    ]
    labels = ["L0 2km", "L1 500m", "L2 125m", "L3 31m"]

    for lv in range(4):
        if lv > 0:
            cur_arms = split_cells(cur_arms, 4, lv)
        active = attach_candidates(cur_arms, pass_items, ref_lat, ref_lon, MAX_SLANT, order=order, seed=seed + lv)
        algo = l3_algo if lv == 3 else l02_algo

        if algo == "sh":
            survivors, evs, _ = successive_halving_level(active, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, sh_rounds[lv], dt_center=dt_center)
        elif algo == "lucb":
            kk, ip, me, mp = budget_cfg[lv]
            survivors, evs, _ = lucb_level(active, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, keep_k=kk, init_pulls=ip, max_evals=me, max_pulls_per_arm=mp, beta=0.5, dt_center=dt_center)
        elif algo in ("ts", "ttts"):
            kk, ip, me, mp = budget_cfg[lv]
            survivors, evs, _ = ts_level(active, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, keep_k=kk, init_pulls=ip, max_evals=me, max_pulls_per_arm=mp, top_two=(algo == "ttts"), dt_center=dt_center, seed=seed + 100 + lv)
        elif algo == "exhaustive":
            kk = budget_cfg[lv][0]
            mp = budget_cfg[lv][3]
            survivors, evs, _ = exhaustive_level(active, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, keep_k=kk, max_pulls_per_arm=mp, dt_center=dt_center)
        elif algo == "gp_ucb":
            survivors, evs, _ = gp_ucb_level(active, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, keep_k=1, init_pulls=2, max_evals=280, max_pulls_per_arm=40, lengthscale_m=90.0, beta=1.5, dt_center=dt_center)
        else:
            raise ValueError(algo)

        total_evals += evs
        traj.append([labels[lv], int(total_evals), round(haversine_m(survivors[0].lat, survivors[0].lon, gt_lat, gt_lon), 1), round(float(survivors[0].score), 2)])
        cur_arms = survivors

    best = cur_arms[0]
    return {
        "evals": int(total_evals),
        "time_s": round(time.perf_counter() - t0, 2),
        "err_m": round(haversine_m(best.lat, best.lon, gt_lat, gt_lon), 1),
        "score": round(float(best.score), 2),
        "traj": traj,
    }


def benchmark_site(site_name: str, top_tiles: list, pass_items: list, ref_lat: float, ref_lon: float, gt_lat: float, gt_lon: float, dt_center: float) -> list[dict]:
    # Compute full L0–L3 exhaustive eval count cleanly (using exact same candidate counts)
    variants = [
        ("SH-tight (all levels)",    "sh",         "sh",         "closest", True,  1),
        ("Thompson (closest)",       "ts",         "ts",         "closest", False, 5),
        ("Top-Two TS (closest)",     "ttts",       "ttts",       "closest", False, 5),
        ("LUCB (all levels)",        "lucb",       "lucb",       "closest", False, 1),
        ("SH-tight + GP-UCB L3",     "sh",         "gp_ucb",     "closest", True,  1),
        ("SH-tight + Exhaustive L3", "sh",         "exhaustive", "closest", True,  1),
        ("Full Exhaustive (L0–L3)",  "exhaustive", "exhaustive", "closest", False, 1),
        ("SH (random order)",        "sh",         "sh",         "random",  False, 5),
    ]
    print(f"\n=== SITE: {site_name} ({len(top_tiles)} L0 tiles, {len(pass_items)} prop/rotor passes) ===")
    out = []
    for name, l02, l3, order, tight, n_seeds in variants:
        runs = [run_one(l02, l3, order, top_tiles, pass_items, ref_lat, ref_lon, gt_lat, gt_lon, dt_center, tight=tight, seed=42 + 17 * s) for s in range(n_seeds)]
        errs = [r["err_m"] for r in runs]
        evs = [r["evals"] for r in runs]
        tms = [r["time_s"] for r in runs]
        # Pick median-error run for representative trajectory
        med_idx = int(np.argsort(errs)[len(errs) // 2])
        rec = {
            "name": name, "order": order, "n_seeds": n_seeds,
            "evals_med": int(np.median(evs)), "evals_min": int(min(evs)), "evals_max": int(max(evs)),
            "time_med_s": round(float(np.median(tms)), 1),
            "err_med_m": round(float(np.median(errs)), 1), "err_min_m": round(float(min(errs)), 1), "err_max_m": round(float(max(errs)), 1),
            "score_med": round(float(np.median([r["score"] for r in runs])), 1),
            "traj": runs[med_idx]["traj"],
        }
        out.append(rec)
        rng_s = f"[{rec['err_min_m']:.0f}–{rec['err_max_m']:.0f} m]" if n_seeds > 1 else ""
        print(f"  {name:<26} | evals={rec['evals_med']:4d} | time={rec['time_med_s']:5.1f}s | err={rec['err_med_m']:5.1f}m {rng_s:<14} | Z/sn={rec['score_med']:5.1f}")
    return out


def run_benchmark(force: bool = False) -> dict:
    if OUT_JSON.exists() and not force:
        return json.loads(OUT_JSON.read_text())

    t0 = time.perf_counter()
    all_res: dict[str, list[dict]] = {}

    # 1. Winter Park, FL (Dec 2, 2026 — 2 hours, 2,700 km^2)
    wp_dir = Path("data/winterpark")
    gt_wp = load_gt(wp_dir)
    assert gt_wp is not None
    meta = json.loads((wp_dir / "metadata.json").read_text())
    wp_adsb = wp_dir / "adsb" / "adsb_20261202_winterpark.parquet"
    ev_wp, specs_wp = [], []
    for idx, iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        w0 = datetime.fromisoformat(iso).timestamp()
        dur = float(meta["clips"][idx]["duration_s"])
        au = decode_audio(wp_dir / meta["clips"][idx]["file"], 0.0, dur, fs=FS)
        sp = {cls: _medsub_spec(au, cfg) for cls, cfg in FAST_CFG.items()}
        specs_wp.append((w0, dur, sp))
        for ev in detect_flybys(sp["prop"], f_lo=50.0, f_hi=260.0, n_harm=4):
            ev_wp.append((ev.margin, w0 + ev.t_cpa_s))
    ev_wp.sort(reverse=True)
    adsb_wp = pd.read_parquet(wp_adsb)
    top_wp = vote_tiles([t for _, t in ev_wp[:20]], adsb_wp, tile_km=2.0, radius_km=2.0, dt_tol_s=6.0, max_alt_m=4000.0, top_k=15)
    rlat_wp, rlon_wp = float(np.median(adsb_wp["lat"])), float(np.median(adsb_wp["lon"]))
    items_wp = []
    for w0, dur, sp in specs_wp:
        for tr in load_tracks([wp_adsb], rlat_wp, rlon_wp, w0 - 120.0, w0 + dur + 120.0, radius_km=40.0):
            if (tr.aircraft_type or "").strip():
                cls = classify_type(tr.aircraft_type)
                if cls in ("prop", "rotor"):
                    items_wp.append((cls, tr, tr.xyz, w0, dur, sp[cls]))
    all_res["winterpark_dec2"] = benchmark_site("Winter Park, FL (2,700 km^2)", top_wp, items_wp, rlat_wp, rlon_wp, gt_wp[0], gt_wp[1], dt_center=-3.0)

    # 2. NYC Railcam (Oct 21, 2025 — 3 hours, 2,700 km^2 box around NYC)
    cdf = pd.read_csv(CLOCKS_CSV)
    sub_nyc = cdf[cdf["id"] == STREAM_ID].sort_values("hour").iloc[:3]
    ev_nyc, specs_nyc = [], []
    for _, cr in sub_nyc.iterrows():
        h, w0 = int(cr["hour"]), float(cr["start_unix"])
        au = decode_audio(AUDIO_PATH, h * 3600.0, 3600.0, fs=FS)
        sp = {cls: _medsub_spec(au, cfg) for cls, cfg in FAST_CFG.items()}
        specs_nyc.append((w0, 3600.0, sp))
        for ev in detect_flybys(sp["prop"], f_lo=50.0, f_hi=260.0, n_harm=4):
            ev_nyc.append((ev.margin, w0 + ev.t_cpa_s))
    ev_nyc.sort(reverse=True)
    adsb_nyc = pd.concat([pd.read_parquet(p) for p in ADSB_PATHS], ignore_index=True)
    # Restrict to 50x50 km (~2,700 km^2) box around NYC matching Winter Park's search area
    adsb_nyc = adsb_nyc[(adsb_nyc["lat"].between(CAM_LAT - 0.25, CAM_LAT + 0.25)) & (adsb_nyc["lon"].between(CAM_LON - 0.30, CAM_LON + 0.30))]
    top_nyc = vote_tiles([t for _, t in ev_nyc[:25]], adsb_nyc, tile_km=2.0, radius_km=2.0, dt_tol_s=6.0, max_alt_m=4000.0, top_k=15)
    rlat_nyc, rlon_nyc = float(np.median(adsb_nyc["lat"])), float(np.median(adsb_nyc["lon"]))
    items_nyc = []
    for w0, dur, sp in specs_nyc:
        for tr in load_tracks(ADSB_PATHS, rlat_nyc, rlon_nyc, w0 - 120.0, w0 + dur + 120.0, radius_km=40.0):
            if (tr.aircraft_type or "").strip():
                cls = classify_type(tr.aircraft_type)
                if cls in ("prop", "rotor"):
                    items_nyc.append((cls, tr, tr.xyz, w0, dur, sp[cls]))
    all_res["nyc_oct21"] = benchmark_site("NYC Railcam (2,700 km^2)", top_nyc, items_nyc, rlat_nyc, rlon_nyc, CAM_LAT, CAM_LON, dt_center=0.0)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved 2-site multi-seed benchmark -> {OUT_JSON} in {time.perf_counter()-t0:.1f} s")
    return all_res


if __name__ == "__main__":
    run_benchmark(force=True)
