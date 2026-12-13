"""Apples-to-apples bandit shootout (all methods run L0 2 km -> L1 500 m -> L2 125 m -> L3 31 m).

Compares:
  1. SH-tight (all levels)
  2. SH-tight + Exhaustive L3 (deterministic full-pass polish on final 31 m box)
  3. SH-tight + GP-UCB L3 (spatial Gaussian Process using 2D cell adjacency)
  4. LUCB (all levels)
  5. LUCB + GP-UCB L3
  6. Thompson Sampling & Top-Two TS (closest)
  7. SH (random order) baseline
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from .locate_audio import FAST_CFG, _medsub_spec, classify_type

WP_DIR = Path("data/winterpark")
META_PATH = WP_DIR / "metadata.json"
ADSB_PATH = WP_DIR / "adsb" / "adsb_20261202_winterpark.parquet"

_GT = load_gt(WP_DIR)
GT_LAT, GT_LON = _GT if _GT is not None else (float("nan"), float("nan"))

WIN_H = 18.0
TOL_S = 4.0
MAX_SLANT = 2800.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return float(math.hypot((lat2 - lat1) * m_lat, (lon2 - lon1) * m_lon))


def run_variant(
    name: str,
    l02_algo: str,
    l3_algo: str,
    order: str,
    top_tiles: list,
    pass_items: list,
    ref_lat: float,
    ref_lon: float,
    tight: bool = False,
) -> dict:
    t0 = time.perf_counter()
    cur_arms = tiles_to_arms(top_tiles, tile_km=2.0, ref_lat=ref_lat)
    dt_center = -3.0
    total_evals = 0
    traj = []

    sh_rounds = (
        [[(4, 8), (10, 3)], [(4, 10), (10, 2)], [(4, 8), (12, 2)], [(6, 8), (16, 1)]]
        if tight
        else [[(6, 10), (16, 5), (24, 3)], [(6, 16), (14, 6), (26, 2)], [(6, 12), (16, 4), (24, 2)], [(8, 10), (20, 3), (40, 1)]]
    )
    budget_cfg = [
        (3, 4, 200, 24),
        (2, 4, 340, 28),
        (2, 4, 320, 32),
        (1, 5, 340, 40),
    ]
    labels = ["L0 2km", "L1 500m", "L2 125m", "L3 31m"]

    for lv in range(4):
        if lv > 0:
            cur_arms = split_cells(cur_arms, 4, lv)
        active = attach_candidates(cur_arms, pass_items, ref_lat, ref_lon, MAX_SLANT, order=order, seed=42 + lv)
        algo = l3_algo if lv == 3 else l02_algo

        if algo == "sh":
            survivors, evs, _ = successive_halving_level(active, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, sh_rounds[lv], dt_center=dt_center)
        elif algo == "lucb":
            kk, ip, me, mp = budget_cfg[lv]
            survivors, evs, _ = lucb_level(active, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, keep_k=kk, init_pulls=ip, max_evals=me, max_pulls_per_arm=mp, beta=0.5, dt_center=dt_center)
        elif algo in ("ts", "ttts"):
            kk, ip, me, mp = budget_cfg[lv]
            survivors, evs, _ = ts_level(active, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, keep_k=kk, init_pulls=ip, max_evals=me, max_pulls_per_arm=mp, top_two=(algo == "ttts"), dt_center=dt_center, seed=100 + lv)
        elif algo == "exhaustive":
            survivors, evs, _ = exhaustive_level(active, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, keep_k=1, max_pulls_per_arm=40, dt_center=dt_center)
        elif algo == "gp_ucb":
            survivors, evs, _ = gp_ucb_level(active, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, keep_k=1, init_pulls=2, max_evals=280, max_pulls_per_arm=40, lengthscale_m=90.0, beta=1.5, dt_center=dt_center)
        else:
            raise ValueError(algo)

        total_evals += evs
        traj.append((labels[lv], total_evals, haversine_m(survivors[0].lat, survivors[0].lon, GT_LAT, GT_LON), survivors[0].score))
        cur_arms = survivors

    elapsed = time.perf_counter() - t0
    best = cur_arms[0]
    return {
        "name": name,
        "l02": l02_algo,
        "l3": l3_algo,
        "order": order,
        "evals": total_evals,
        "time_s": elapsed,
        "err_m": haversine_m(best.lat, best.lon, GT_LAT, GT_LON),
        "score": best.score,
        "traj": traj,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_PATH.read_text())

    t0 = time.perf_counter()
    events_scored: list[tuple[float, float]] = []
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
    top_tiles = vote_tiles([t for _, t in events_scored[:20]], adsb_df, tile_km=2.0, radius_km=2.0, dt_tol_s=6.0, max_alt_m=4000.0, top_k=15)
    print(f"Prep + Action 1 + Action 2 done in {time.perf_counter() - t0:.1f} s ({len(top_tiles)} top tiles)\n")

    ref_lat = float(np.median(adsb_df["lat"]))
    ref_lon = float(np.median(adsb_df["lon"]))
    pass_items = []
    for w0, dur, specs in specs_by_clip:
        tracks = load_tracks([ADSB_PATH], ref_lat, ref_lon, w0 - 120.0, w0 + dur + 120.0, radius_km=40.0)
        for tr in tracks:
            if not (tr.aircraft_type or "").strip():
                continue
            cls = classify_type(tr.aircraft_type)
            if cls in ("prop", "rotor"):
                pass_items.append((cls, tr, tr.xyz, w0, dur, specs[cls]))

    variants = [
        ("SH-tight (all levels)",   "sh",   "sh",         "closest", True),
        ("SH-tight + GP-UCB L3",    "sh",   "gp_ucb",     "closest", True),
        ("SH-tight + Exhaustive L3","sh",   "exhaustive", "closest", True),
        ("LUCB (all levels)",       "lucb", "lucb",       "closest", False),
        ("LUCB + GP-UCB L3",        "lucb", "gp_ucb",     "closest", False),
        ("Thompson (closest)",      "ts",   "ts",         "closest", False),
        ("Top-Two TS (closest)",    "ttts", "ttts",       "closest", False),
        ("SH (random order)",       "sh",   "sh",         "random",  False),
    ]

    print("=== BANDIT + SPATIAL GP-UCB / EXHAUSTIVE L3 SHOOTOUT (ALL TO 31 m) ===")
    print(f"{'Variant':<26} | {'Evals':>6} {'Time':>6} {'Err(m)':>7} {'Z/√n':>6} | Trajectory (level: err / evals)")
    print("-" * 112)
    results = []
    for vname, l02, l3, order, tight in variants:
        res = run_variant(vname, l02, l3, order, top_tiles, pass_items, ref_lat, ref_lon, tight=tight)
        results.append(res)
        tr_str = " -> ".join(f"{l.split()[0]}:{e:.0f}m({ev})" for l, ev, e, _ in res["traj"])
        print(f"{res['name']:<26} | {res['evals']:6d} {res['time_s']:5.1f}s {res['err_m']:7.1f} {res['score']:6.1f} | {tr_str}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    palette = ["#1f77b4", "#17becf", "#2ca02c", "#d62728", "#e377c2", "#9467bd", "#ff7f0e", "#98df8a"]
    markers = {"sh": "o", "gp_ucb": "P", "exhaustive": "D", "lucb": "s", "ts": "^", "ttts": "v"}

    for res, col in zip(results, palette):
        mk = markers.get(res["l3"], "o")
        ax1.scatter([res["evals"]], [res["err_m"]], s=120, color=col, marker=mk, edgecolor="black", lw=0.7, zorder=5, label=res["name"])
        ax1.annotate(f"{res['err_m']:.0f}m", (res["evals"], res["err_m"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax1.set_xlabel("Total Doppler Pass Evaluations (L0–L3)", fontsize=10)
    ax1.set_ylabel("Final L3 Localization Error (m)", fontsize=10)
    ax1.set_title("Final Accuracy vs Compute Budget (All to 31 m)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="center right", fontsize=8, framealpha=0.92)

    for res, col in zip(results, palette):
        xs = [ev for _, ev, _, _ in res["traj"]]
        ys = [er for _, _, er, _ in res["traj"]]
        ls = "-" if res["order"] == "closest" else "--"
        mk = markers.get(res["l3"], "o")
        ax2.plot(xs, ys, marker=mk, lw=1.9, ls=ls, color=col, label=res["name"])
    ax2.set_yscale("log")
    ax2.set_xlabel("Cumulative Doppler Pass Evaluations", fontsize=10)
    ax2.set_ylabel("Error vs True Location (m, log scale)", fontsize=10)
    ax2.set_title("Zoom Convergence: L0 (2 km) → L1 (500 m) → L2 (125 m) → L3 (31 m)", fontsize=10.2, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8, framealpha=0.92)

    fig.suptitle("Bandit + Spatial GP-UCB & Exhaustive L3 Shootout Over 2,700 km²", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = OUT_DIR / "bandit_ablation_orlando.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
