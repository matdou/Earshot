"""Dev ablation: Action 2 voting sweep + Action 3 bandit comparison (SH vs LUCB, closest vs random, L2 vs L3)."""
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
    lucb_level,
    split_cells,
    successive_halving_level,
    tiles_to_arms,
    vote_tiles,
)
from .bench import OUT_DIR
from .locate_audio import FAST_CFG, _medsub_spec, classify_type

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


def run_bandit_variant(
    name: str,
    algo: str,
    order: str,
    top_tiles: list,
    pass_items: list,
    ref_lat: float,
    ref_lon: float,
    include_l3: bool = False,
    beta: float = 0.7,
    tight: bool = False,
) -> dict:
    """Run one Action 3 bandit variant from top_tiles down to L2 (125 m) or L3 (31 m)."""
    t0 = time.perf_counter()
    cur_arms = tiles_to_arms(top_tiles, tile_km=2.0, ref_lat=ref_lat)
    dt_center = -3.0
    total_evals = 0
    traj = []  # [(level_label, cum_evals, err_m, best_score)]

    if tight:
        sh_levels = [
            ("L0 2km",  0, 3200.0, "std",  6.0, [(4, 8),  (10, 3)]),
            ("L1 500m", 4, 2800.0, "std",  4.0, [(4, 10), (10, 2)]),
            ("L2 125m", 4, 2800.0, "core", 2.5, [(6, 8),  (16, 1)]),
        ]
    else:
        sh_levels = [
            ("L0 2km",  0, 3200.0, "std",  6.0, [(6, 10), (16, 5), (24, 3)]),
            ("L1 500m", 4, 2800.0, "std",  4.0, [(6, 16), (14, 6), (26, 2)]),
            ("L2 125m", 4, 2800.0, "core", 2.5, [(8, 12), (20, 4), (40, 1)]),
        ]
    if include_l3:
        # Keep top 2 at L2 and split into 31 m cells at L3!
        sh_levels[-1] = ("L2 125m", 4, 2800.0, "core", 2.5, [(6, 12), (16, 4), (24, 2)])
        sh_levels.append(("L3 31m", 4, 2800.0, "core", 2.0, [(8, 10), (20, 3), (40, 1)]))

    lucb_levels = [
        ("L0 2km",  0, 3200.0, "std",  6.0, 3, 4, 260, 24),
        ("L1 500m", 4, 2800.0, "std",  4.0, 2, 4, 520, 28),
        ("L2 125m", 4, 2800.0, "core", 2.5, 2 if include_l3 else 1, 5, 520, 40),
    ]
    if include_l3:
        lucb_levels.append(("L3 31m", 4, 2800.0, "core", 2.0, 1, 6, 520, 40))

    if algo == "sh":
        for lv_idx, (lbl, sub_n, max_slant, mode, tol_s, rounds) in enumerate(sh_levels):
            if sub_n > 0:
                cur_arms = split_cells(cur_arms, sub_n, lv_idx)
            active = attach_candidates(cur_arms, pass_items, ref_lat, ref_lon, max_slant, order=order, seed=42 + lv_idx)
            survivors, evs, _ = successive_halving_level(
                active, pass_items, FAST_CFG, ref_lat, ref_lon, mode, tol_s, rounds, dt_center=dt_center
            )
            total_evals += evs
            dt_center = survivors[0].best_dt
            err = haversine_m(survivors[0].lat, survivors[0].lon, GT_LAT, GT_LON)
            traj.append((lbl, total_evals, err, survivors[0].score))
            cur_arms = survivors
    else:
        for lv_idx, (lbl, sub_n, max_slant, mode, tol_s, keep_k, init_p, max_ev, max_pa) in enumerate(lucb_levels):
            if sub_n > 0:
                cur_arms = split_cells(cur_arms, sub_n, lv_idx)
            active = attach_candidates(cur_arms, pass_items, ref_lat, ref_lon, max_slant, order=order, seed=42 + lv_idx)
            survivors, evs, _ = lucb_level(
                active,
                pass_items,
                FAST_CFG,
                ref_lat,
                ref_lon,
                mode,
                tol_s,
                keep_k=keep_k,
                init_pulls=init_p,
                max_evals=max_ev,
                max_pulls_per_arm=max_pa,
                beta=beta,
                dt_center=dt_center,
            )
            total_evals += evs
            dt_center = survivors[0].best_dt
            err = haversine_m(survivors[0].lat, survivors[0].lon, GT_LAT, GT_LON)
            traj.append((lbl, total_evals, err, survivors[0].score))
            cur_arms = survivors

    elapsed = time.perf_counter() - t0
    best = cur_arms[0]
    return {
        "name": name,
        "algo": algo,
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

    # 1. Prep audio + Action 1 blind detection ONCE
    t0 = time.perf_counter()
    events_scored: list[tuple[float, float]] = []  # (margin, t_utc)
    specs_by_clip = []
    for idx, true_iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        clip = meta["clips"][idx]
        w0 = datetime.fromisoformat(true_iso).timestamp()
        dur = float(clip["duration_s"])
        audio = decode_audio(WP_DIR / clip["file"], 0.0, dur, fs=FS)
        specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in FAST_CFG.items()}
        specs_by_clip.append((w0, dur, specs))
        evs = detect_flybys(specs["prop"], f_lo=50.0, f_hi=260.0, n_harm=4)
        for ev in evs:
            events_scored.append((ev.margin, w0 + ev.t_cpa_s))
    events_scored.sort(reverse=True)
    adsb_df = pd.read_parquet(ADSB_PATH)
    print(f"Prep + Action 1 ({len(events_scored)} blind events) done in {time.perf_counter() - t0:.1f} s\n")

    # 2. Part A: Action 2 Voting parameter sweep
    print("=== PART A: ACTION 2 (SPARSE TILE VOTING) PARAMETER SWEEP ===")
    print(f"{'dt_tol':>6} {'rad_km':>6} {'top_ev':>6} | {'WP rank':>7} {'WP z':>6} {'#1 err_m':>8} {'top15 has WP?'}")
    print("-" * 66)
    best_vote_tiles = None
    for dt_tol, rad_km, k_ev in [
        (6.0,  2.0, 20),
        (6.0,  2.0, 56),
        (8.0,  2.5, 25),
        (8.0,  2.5, 56),
        (10.0, 3.0, 30),
        (12.0, 3.0, 56),
        (15.0, 3.0, 56),
    ]:
        ev_t = [t for _, t in events_scored[:k_ev]]
        tiles = vote_tiles(ev_t, adsb_df, tile_km=2.0, radius_km=rad_km, dt_tol_s=dt_tol, max_alt_m=4000.0, top_k=50)
        wp_rank, wp_z = 999, 0.0
        for r, c in enumerate(tiles, 1):
            if haversine_m(c.lat, c.lon, GT_LAT, GT_LON) < 1500.0:
                wp_rank, wp_z = r, c.z_score
                break
        err1 = haversine_m(tiles[0].lat, tiles[0].lon, GT_LAT, GT_LON) if tiles else 99999.0
        print(f"{dt_tol:6.1f} {rad_km:6.1f} {k_ev:6d} | {wp_rank:7d} {wp_z:6.2f} {err1:8.0f} {'YES' if wp_rank <= 15 else 'NO'}")
        if (dt_tol, rad_km, k_ev) == (12.0, 3.0, 56):
            best_vote_tiles = tiles[:15]

    # 3. Part B: Load tracks once & benchmark all Action 3 bandit variants
    ref_lat = float(np.median(adsb_df["lat"]))
    ref_lon = float(np.median(adsb_df["lon"]))
    pass_items = []
    for w0, dur, specs in specs_by_clip:
        tracks = load_tracks([ADSB_PATH], ref_lat, ref_lon, w0 - 120.0, w0 + dur + 120.0, radius_km=40.0)
        for tr in tracks:
            if not (tr.aircraft_type or "").strip():
                continue
            cls = classify_type(tr.aircraft_type)
            if cls not in ("prop", "rotor"):
                continue
            pass_items.append((cls, tr, tr.xyz, w0, dur, specs[cls]))

    variants = [
        ("SH-tight (closest, L2 125m)", "sh",   "closest", False, 0.7, True),
        ("SH (closest, L2 125m)",       "sh",   "closest", False, 0.7, False),
        ("SH (random i.i.d., L2 125m)", "sh",   "random",  False, 0.7, False),
        ("LUCB b=0.7 (closest, L2)",    "lucb", "closest", False, 0.7, False),
        ("LUCB b=0.7 (random, L2)",     "lucb", "random",  False, 0.7, False),
        ("SH (closest, L3 31m)",        "sh",   "closest", True,  0.7, False),
        ("LUCB b=0.5 (closest, L3 31m)","lucb", "closest", True,  0.5, False),
    ]

    print("\n=== PART B: ACTION 3 (ZOOMING BANDIT) ALGORITHM ABLATION ===")
    print(f"{'Variant':<32} | {'Evals':>6} {'Time':>6} {'Err(m)':>7} {'Z/√n':>6} | Trajectory (level: err / evals)")
    print("-" * 112)
    results = []
    for vname, algo, order, inc_l3, beta, tight in variants:
        res = run_bandit_variant(vname, algo, order, best_vote_tiles, pass_items, ref_lat, ref_lon, inc_l3, beta, tight)
        results.append(res)
        tr_str = " -> ".join(f"{l.split()[0]}:{e:.0f}m({ev})" for l, ev, e, _ in res["traj"])
        print(f"{res['name']:<32} | {res['evals']:6d} {res['time_s']:5.1f}s {res['err_m']:7.1f} {res['score']:6.1f} | {tr_str}")

    # 4. Plot 2-panel comparison figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    colors = ["#1f77b4", "#2ca02c", "#98df8a", "#d62728", "#ff9896", "#9467bd", "#ff7f0e"]

    # Panel 1: Accuracy vs Pass Evaluations (Pareto frontier)
    for res, col in zip(results, colors):
        mk = "o" if res["algo"] == "sh" else "s"
        ax1.scatter([res["evals"]], [res["err_m"]], s=110, color=col, marker=mk, edgecolor="black", lw=0.8, zorder=5, label=res["name"])
        ax1.annotate(f"{res['err_m']:.0f} m", (res["evals"], res["err_m"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax1.set_xlabel("Total Doppler Pass Evaluations", fontsize=10)
    ax1.set_ylabel("Final Localization Error (m)", fontsize=10)
    ax1.set_title("Accuracy vs Compute Budget (2,700 km² Blind Search)", fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # Panel 2: Zoom convergence trajectory (cumulative evals -> error m)
    for res, col in zip(results, colors):
        xs = [ev for _, ev, _, _ in res["traj"]]
        ys = [er for _, _, er, _ in res["traj"]]
        ls = "-" if res["order"] == "closest" else "--"
        ax2.plot(xs, ys, marker="o", lw=1.8, ls=ls, color=col, label=res["name"])
    ax2.set_yscale("log")
    ax2.set_xlabel("Cumulative Doppler Pass Evaluations", fontsize=10)
    ax2.set_ylabel("Error vs True Nest (m, log scale)", fontsize=10)
    ax2.set_title("Zoom Convergence: L0 (2 km) -> L1 (500 m) -> L2 (125 m) -> L3 (31 m)", fontsize=11, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8, framealpha=0.9)

    fig.suptitle("Bandit Ablation on Winter Park (2,700 km²): Successive Halving vs LUCB, Closest vs Random, L2 vs L3", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = OUT_DIR / "bandit_ablation_orlando.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
