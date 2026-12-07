"""Full blind wide-area pipeline: Action 1 (detect) -> Action 2 (vote) -> Action 3 (zooming bandit).

Produces a 4-row x 2-column iterative zoom visualization (`out/pipeline_zoom_orlando.png`):
  Left column  : pure `inferno` score map (color = score) at each zoom level
  Right column : clean full-color OpenStreetMap at the exact same extent with next-level zoom box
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
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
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
from .bench import OUT_DIR
from .locate_audio import FAST_CFG, _medsub_spec, classify_type, fetch_basemap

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


def _bounds_from_rects(rects: list[tuple[float, float, float, float]], pad_frac: float = 0.12) -> tuple[float, float, float, float]:
    """Return (lon0, lon1, lat0, lat1) enclosing list of (lat, lon, half_lat, half_lon)."""
    lon0 = min(lo - hl for _, lo, _, hl in rects)
    lon1 = max(lo + hl for _, lo, _, hl in rects)
    lat0 = min(la - ha for la, _, ha, _ in rects)
    lat1 = max(la + ha for la, _, ha, _ in rects)
    # Keep roughly square in km so maps look crisp
    mid_lat = 0.5 * (lat0 + lat1)
    cos_lat = math.cos(math.radians(mid_lat))
    w_km = (lon1 - lon0) * 111.32 * cos_lat
    h_km = (lat1 - lat0) * 111.132
    side_km = max(w_km, h_km) * (1.0 + 2.0 * pad_frac)
    c_lon = 0.5 * (lon0 + lon1)
    c_lat = 0.5 * (lat0 + lat1)
    d_lon = (side_km / 2.0) / (111.32 * cos_lat)
    d_lat = (side_km / 2.0) / 111.132
    return (c_lon - d_lon, c_lon + d_lon, c_lat - d_lat, c_lat + d_lat)


def main() -> None:
    t0_wall = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_PATH.read_text())

    # 1. Decode Clip 1 + Clip 2 & run Action 1 (blind Doppler S-curve detection)
    events_scored: list[tuple[float, float]] = []
    specs_by_clip: list[tuple[float, float, dict]] = []
    t_det_total = 0.0
    for idx, true_iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        clip = meta["clips"][idx]
        w0 = datetime.fromisoformat(true_iso).timestamp()
        dur = float(clip["duration_s"])
        audio = decode_audio(WP_DIR / clip["file"], 0.0, dur, fs=FS)
        specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in FAST_CFG.items()}
        specs_by_clip.append((w0, dur, specs))
        td0 = time.perf_counter()
        events = detect_flybys(specs["prop"], f_lo=50.0, f_hi=260.0, n_harm=4)
        t_det_total += time.perf_counter() - td0
        for ev in events:
            events_scored.append((ev.margin, w0 + ev.t_cpa_s))
    events_scored.sort(reverse=True)
    event_times_utc = [t for _, t in events_scored[:20]]
    t_prep_det = time.perf_counter() - t0_wall
    print(f"Action 1 (detect): {len(events_scored)} blind events (top {len(event_times_utc)} used) in {t_det_total:.1f} s ({t_prep_det:.1f} s incl. audio prep)")

    # 2. Action 2: Sparse 2 km tile voting across the ENTIRE 55 x 49 km (2,700 km^2) Orlando ADS-B dataset
    t_v0 = time.perf_counter()
    adsb_df = pd.read_parquet(ADSB_PATH)
    all_tiles = vote_tiles(event_times_utc, adsb_df, tile_km=2.0, radius_km=2.0, dt_tol_s=6.0, max_alt_m=4000.0, top_k=None)
    t_vote = time.perf_counter() - t_v0
    top_tiles = all_tiles[:15]
    print(f"Action 2 (vote)  : {len(all_tiles)} active 2 km tiles -> top {len(top_tiles)} kept in {t_vote:.2f} s")

    # 3. Action 3: Load prop/rotor tracks over the Orlando box and run Zooming Bandit on top 15 tiles
    t_b0 = time.perf_counter()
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

    # Stage definitions: L0 (top 15 2km tiles -> 3) -> L1 (500m -> 2) -> L2 (125m -> 1)
    arms_l0 = tiles_to_arms(top_tiles, tile_km=2.0, ref_lat=ref_lat)
    stages = []

    # Row 0 data: Action 2 voting map (all_tiles)
    h_lat_2km = 1000.0 / 111132.0
    h_lon_2km = 1000.0 / (111320.0 * math.cos(math.radians(ref_lat)))
    stages.append({
        "title": f"Stage 0: Blind 2 km Tile Voting (55×49 km, {len(all_tiles)} tiles -> top {len(top_tiles)})",
        "cbar": "Voting z-score",
        "cells": [(t.lat, t.lon, h_lat_2km, h_lon_2km, t.z_score) for t in all_tiles],
        "kept": [(t.lat, t.lon, h_lat_2km, h_lon_2km, t.z_score) for t in top_tiles],
        "best": (top_tiles[0].lat, top_tiles[0].lon, top_tiles[0].z_score),
        "err_m": haversine_m(top_tiles[0].lat, top_tiles[0].lon, GT_LAT, GT_LON),
    })

    # Constant physics parameters across all zoom levels (proven simpler & better in ablate_zoom_params.py)
    levels_cfg = [
        ("Stage 1a: Bandit L0 — 2.0 km tiles", 0, 2800.0, 18.0, 4.0, [(6, 10), (16, 5), (24, 3)]),
        ("Stage 1b: Bandit L1 — 500 m tiles",  4, 2800.0, 18.0, 4.0, [(6, 16), (14, 6), (26, 2)]),
        ("Stage 1c: Bandit L2 — 125 m tiles",  4, 2800.0, 18.0, 4.0, [(8, 12), (20, 4), (40, 1)]),
    ]

    cur_arms = arms_l0
    total_evals = 0
    dt_center = -3.0
    for lv_idx, (name, sub_n, max_slant, mode, tol_s, rounds) in enumerate(levels_cfg):
        tl = time.perf_counter()
        if sub_n > 0:
            cur_arms = split_cells(cur_arms, sub_n, lv_idx)
        active = attach_candidates(cur_arms, pass_items, ref_lat, ref_lon, max_slant)
        survivors, evs, sig_mask = successive_halving_level(
            active, pass_items, FAST_CFG, ref_lat, ref_lon, mode, tol_s, rounds, dt_center=dt_center
        )
        total_evals += evs
        dt_center = survivors[0].best_dt
        err_m = haversine_m(survivors[0].lat, survivors[0].lon, GT_LAT, GT_LON)
        print(
            f"  {name:<36} | {len(active):3d} -> {len(survivors):2d} kept | {evs:4d} evals ({time.perf_counter()-tl:4.1f}s) | "
            f"Z/√n={survivors[0].score:5.1f} | err={err_m:6.0f} m"
        )
        stages.append({
            "title": f"{name} ({len(active)} -> {len(survivors)} kept, {evs} evals)",
            "cbar": "Doppler Z/√n",
            "cells": [(a.lat, a.lon, a.half_lat, a.half_lon, a.score) for a in active if a.n_pulls > 0],
            "kept": [(a.lat, a.lon, a.half_lat, a.half_lon, a.score) for a in survivors],
            "best": (survivors[0].lat, survivors[0].lon, survivors[0].score),
            "err_m": err_m,
        })
        cur_arms = survivors

    t_bandit = time.perf_counter() - t_b0
    t_total = time.perf_counter() - t0_wall
    best_lat, best_lon, best_sc = stages[-1]["best"]
    final_err = stages[-1]["err_m"]
    print(f"\n=== FULL BLIND PIPELINE (2,700 km^2 -> 125 m) ===")
    print(f"  Timing : detect={t_det_total:.1f}s | vote={t_vote:.2f}s | bandit={t_bandit:.1f}s | total={t_total:.1f}s")
    print(f"  Evals  : {total_evals:,} Doppler pass evals")
    print(f"  Result : ({best_lat:.5f}, {best_lon:.5f}) | Error = {final_err:.1f} m")

    # Save raw stage data so plots can be restyled in 1 second
    np.savez(
        OUT_DIR / "pipeline_orlando.npz",
        stages_json=json.dumps(stages),
        gt=np.array([GT_LAT, GT_LON]),
        timing=np.array([t_det_total, t_vote, t_bandit, t_total, total_evals]),
    )

    # 4. Plot 4-row x 2-column iterative zoom figure: Left = pure inferno score map, Right = clean OSM map
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 19.5))
    cmap = plt.cm.inferno

    # Compute each row's extent first so each row can draw the next row's zoom box!
    extents = []
    for row_i, st in enumerate(stages):
        rects = [(la, lo, ha, hl) for la, lo, ha, hl, _ in st["cells"]]
        pad = 0.04 if row_i == 0 else (0.12 if row_i == 1 else 0.18)
        extents.append(_bounds_from_rects(rects, pad_frac=pad))

    for row_i, st in enumerate(stages):
        ax_h, ax_m = axes[row_i, 0], axes[row_i, 1]
        lon0, lon1, lat0, lat1 = extents[row_i]
        scores = np.array([sc for _, _, _, _, sc in st["cells"]], dtype=float)
        vmin = max(0.0, float(np.percentile(scores, 5)))
        vmax = max(vmin + 1.0, float(np.max(scores)))
        norm = Normalize(vmin=vmin, vmax=vmax)

        # --- LEFT: Pure score heatmap (colors = score) ---
        ax_h.set_facecolor("#0b0714")
        for la, lo, ha, hl, sc in st["cells"]:
            ax_h.add_patch(
                Rectangle(
                    (lo - hl, la - ha),
                    2 * hl,
                    2 * ha,
                    facecolor=cmap(norm(sc)),
                    edgecolor="#222222",
                    lw=0.35 if row_i <= 1 else 0.5,
                )
            )
        # Highlight kept cells on heatmap with crisp cyan border
        for la, lo, ha, hl, _ in st["kept"]:
            ax_h.add_patch(
                Rectangle((lo - hl, la - ha), 2 * hl, 2 * ha, facecolor="none", edgecolor="#00f5ff", lw=1.6, zorder=4)
            )
        # Next zoom box on heatmap
        if row_i + 1 < len(extents):
            nlon0, nlon1, nlat0, nlat1 = extents[row_i + 1]
            ax_h.add_patch(
                Rectangle((nlon0, nlat0), nlon1 - nlon0, nlat1 - nlat0, facecolor="none", edgecolor="white", lw=1.5, ls="--", zorder=5)
            )
        b_lat, b_lon, b_sc = st["best"]
        ax_h.scatter([GT_LON], [GT_LAT], marker="*", s=180, color="white", edgecolor="black", lw=0.8, zorder=7, label="True nest")
        ax_h.scatter([b_lon], [b_lat], marker="X", s=95, color="#39ff14", edgecolor="black", lw=0.8, zorder=8, label=f"Best ({st['err_m']:.0f} m)")
        ax_h.set_xlim(lon0, lon1)
        ax_h.set_ylim(lat0, lat1)
        ax_h.set_aspect("auto")
        ax_h.set_title(f"{st['title']}\nScore map (best = {b_sc:.1f}, err = {st['err_m']:.0f} m)", fontsize=10, fontweight="bold")
        ax_h.set_xlabel("Lon", fontsize=8.5)
        ax_h.set_ylabel("Lat", fontsize=8.5)
        ax_h.tick_params(labelsize=8)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax_h, fraction=0.046, pad=0.02)
        cb.set_label(st["cbar"], fontsize=8.5)
        cb.ax.tick_params(labelsize=8)
        ax_h.legend(loc="lower right", fontsize=8, framealpha=0.85)

        # --- RIGHT: Clean full-color OSM map at the exact same zoom extent ---
        try:
            bm, ext = fetch_basemap(lat0, lat1, lon0, lon1)
            ax_m.imshow(bm, extent=ext, aspect="auto", zorder=0)
        except Exception as exc:
            print(f"Basemap fetch failed row {row_i}: {exc}")
        # Draw subtle outlines of evaluated tiles and bold color-coded borders for kept tiles
        for la, lo, ha, hl, sc in st["cells"]:
            ax_m.add_patch(
                Rectangle((lo - hl, la - ha), 2 * hl, 2 * ha, facecolor="none", edgecolor="#333333", lw=0.35, alpha=0.45, zorder=2)
            )
        for la, lo, ha, hl, sc in st["kept"]:
            ax_m.add_patch(
                Rectangle((lo - hl, la - ha), 2 * hl, 2 * ha, facecolor=cmap(norm(sc)), edgecolor="#d62728", lw=1.8, alpha=0.38, zorder=3)
            )
            ax_m.add_patch(
                Rectangle((lo - hl, la - ha), 2 * hl, 2 * ha, facecolor="none", edgecolor="#d62728", lw=1.8, zorder=4)
            )
        if row_i + 1 < len(extents):
            nlon0, nlon1, nlat0, nlat1 = extents[row_i + 1]
            ax_m.add_patch(
                Rectangle((nlon0, nlat0), nlon1 - nlon0, nlat1 - nlat0, facecolor="none", edgecolor="black", lw=2.0, ls="--", zorder=5, label="Next zoom")
            )
        ax_m.scatter([GT_LON], [GT_LAT], marker="*", s=200, color="white", edgecolor="black", lw=1.0, zorder=7, label="True nest")
        ax_m.scatter([b_lon], [b_lat], marker="X", s=105, color="#39ff14", edgecolor="black", lw=1.0, zorder=8, label=f"Best ({st['err_m']:.0f} m)")
        ax_m.set_xlim(lon0, lon1)
        ax_m.set_ylim(lat0, lat1)
        w_km = (lon1 - lon0) * 111.32 * math.cos(math.radians(0.5 * (lat0 + lat1)))
        ax_m.set_title(f"OpenStreetMap — {w_km:.1f} × {w_km:.1f} km view", fontsize=10, fontweight="bold")
        ax_m.set_xlabel("Lon", fontsize=8.5)
        ax_m.set_ylabel("Lat", fontsize=8.5)
        ax_m.tick_params(labelsize=8)
        ax_m.legend(loc="lower right", fontsize=8, framealpha=0.9)

    fig.suptitle(
        f"Blind Wide-Area Localization: 2,700 km² Orlando -> {final_err:.0f} m Error "
        f"(detect {t_det_total:.1f}s + vote {t_vote:.2f}s + bandit {t_bandit:.1f}s, {total_evals:,} evals)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_path = OUT_DIR / "pipeline_zoom_orlando.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
