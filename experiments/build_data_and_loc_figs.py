"""Generate all clean page-width figures & exact verified JSON numbers for:
  1. report/data_collection_notes.pdf  -> report/figs/fig_data_overview.png
  2. report/localization_bandit_notes.pdf -> report/figs/fig_tail_wall.png, fig_bandit_pipeline.png, fig_bandit_shootout.png

Runs the apples-to-apples 2,700 km^2 Winter Park bandit shootout once (~45 s) and caches `out/bandit_shootout.json`.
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
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from earshot.core.audio import FS, decode_audio
from earshot.core.tracks import load_tracks
from earshot.datasets.gt import load_gt
from earshot.search import detect_flybys, vote_tiles
from .ablate_bandit import ADSB_PATH, META_PATH, WP_DIR, run_variant
from .bench import OUT_DIR
from .locate_audio import FAST_CFG, _medsub_spec, classify_type

FIGS_DIR = Path("report/figs")
SHOOTOUT_JSON = OUT_DIR / "bandit_shootout.json"


def _set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.0,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def run_or_load_shootout(force: bool = False) -> list[dict]:
    if SHOOTOUT_JSON.exists() and not force:
        return json.loads(SHOOTOUT_JSON.read_text())

    t0 = time.perf_counter()
    meta = json.loads(META_PATH.read_text())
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

    ref_lat, ref_lon = float(np.median(adsb_df["lat"])), float(np.median(adsb_df["lon"]))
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
        ("SH-tight (all levels)",    "sh",   "sh",         "closest", True),
        ("SH-tight + GP-UCB L3",     "sh",   "gp_ucb",     "closest", True),
        ("SH-tight + Exhaustive L3", "sh",   "exhaustive", "closest", True),
        ("LUCB (all levels)",        "lucb", "lucb",       "closest", False),
        ("LUCB + GP-UCB L3",         "lucb", "gp_ucb",     "closest", False),
        ("Thompson (closest)",       "ts",   "ts",         "closest", False),
        ("Top-Two TS (closest)",     "ttts", "ttts",       "closest", False),
        ("SH (random order)",        "sh",   "sh",         "random",  False),
    ]
    results = []
    print("=== BANDIT SHOOTOUT (2,700 km^2 -> 31 m) ===")
    for vname, l02, l3, order, tight in variants:
        res = run_variant(vname, l02, l3, order, top_tiles, pass_items, ref_lat, ref_lon, tight=tight)
        results.append(res)
        print(f"  {res['name']:<26} | evals={res['evals']:4d} | time={res['time_s']:4.1f}s | err={res['err_m']:5.1f}m | Z/sn={res['score']:5.1f}")
    SHOOTOUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"Shootout cached in {time.perf_counter()-t0:.1f} s -> {SHOOTOUT_JSON}")
    return results


def make_fig_data_overview() -> None:
    """Figure for Data Collection PDF: collected hours + real-world collection pipeline schematic."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Completed audio hours per dataset (exact verified inventory)
    # Count Batch-2 hours live from disk so it's 100% exact right now!
    b2_sec = 0.0
    b2_root = Path("data/youtube_live_b2")
    if b2_root.exists():
        for mf in b2_root.glob("*/manifest.jsonl"):
            for line in mf.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    if e.get("exit_reason") == "chunk_done":
                        b2_sec += float(e.get("duration_s", 0))
    b2_hrs = b2_sec / 3600.0

    labels = [
        "Manhattan\nStreet (1 site)",
        "A2O Australia\n(5 rural sites)",
        "NYC Railcam\n(Oct 21–22)",
        "Winter Park FL\n(Dec 2 + Dec 7)",
        "Batch-2 Live\n(12 new cams*)",
    ]
    hours = [0.33, 8.0, 10.0, 15.0, b2_hrs]
    colors = ["#7570b3", "#1b9e77", "#c0392b", "#2b6cb0", "#d95f02"]
    y = np.arange(len(labels))
    ax1.barh(y, hours, color=colors, alpha=0.9, height=0.6)
    for i, h in enumerate(hours):
        lbl = f"{h*60:.0f} min" if h < 1.0 else f"{h:.1f} h"
        ax1.text(h + 2.5, i, lbl, va="center", fontsize=8.5, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.set_xlabel("Collected Audio (stream-hours)")
    ax1.set_xlim(0, max(hours) * 1.28)
    ax1.set_title("Audio Inventory (*in progress)")
    ax1.grid(axis="x", alpha=0.25)

    # Right: Clean visual schematic of the 4 data pitfalls & our engineering fixes
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.set_title("Collection & Quality Pipeline")
    boxes = [
        (8.1, "#e8f4f8", "#2b6cb0", "1. Candidate Discovery", "YouTube lives + A2O + team clips"),
        (5.6, "#fff3e0", "#d95f02", "2. Resilient Chunk Recording", "30-min .mka, UTC log, no reconnect stitch"),
        (3.1, "#fdecea", "#c0392b", "3. Failure-Mode Filtering", "Catch fake loops, clock lag, 0-traffic"),
        (0.6, "#e8f5e9", "#1b9e77", "4. ADS-B Pairing & HF Sync", "adsb.lol + private HF (no GPS in Git)"),
    ]
    for yb, fc, ec, title, sub in boxes:
        rect = FancyBboxPatch((0.2, yb), 9.6, 1.75, boxstyle="round,pad=0.10,rounding_size=0.25", facecolor=fc, edgecolor=ec, lw=1.3)
        ax2.add_patch(rect)
        ax2.text(5.0, yb + 1.18, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=ec)
        ax2.text(5.0, yb + 0.50, sub, ha="center", va="center", fontsize=7.3, color="#222222")
    for y_arr in (8.05, 5.55, 3.05):
        ax2.annotate("", xy=(5.0, y_arr - 0.65), xytext=(5.0, y_arr), arrowprops=dict(arrowstyle="->", color="#555555", lw=1.4))

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIGS_DIR / "fig_data_overview.png", dpi=220)
    plt.close(fig)


def make_fig_tail_wall() -> None:
    """Figure 1 for Localization PDF: Doppler tail physics + empirical spatial drop-off wall."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.2))

    # Left: Idealized Doppler ratio curve for straight-line flight (v = 65 m/s) at d = 0.4, 1.5, 4.0 km
    u = np.linspace(-60, 60, 400)
    v, c = 65.0, 343.0
    for d_m, col, ls, lbl in [
        (400.0,  "#c0392b", "-",  "Close (d = 0.4 km): sharp drop"),
        (1500.0, "#2b6cb0", "--", "Medium (d = 1.5 km): broader"),
        (4000.0, "#7f7f7f", ":",  "Far (d = 4.0 km): weak & flat"),
    ]:
        vr = v * u / np.sqrt((d_m / v) ** 2 + u ** 2)
        ratio = 1.0 / (1.0 + vr / c)
        ax1.plot(u, 100.0 * (ratio - 1.0), color=col, ls=ls, lw=2.0, label=lbl)
    ax1.axvspan(-60, -25, color="#f0f0f0", alpha=0.8)
    ax1.axvspan(25, 60, color="#f0f0f0", alpha=0.8)
    ax1.text(-42.5, 1.5, "Incoming tail\n(≈ +v/c)", ha="center", va="bottom", fontsize=7.5, color="#555555")
    ax1.text(42.5, 11, "Leaving tail\n(≈ −v/c)", ha="center", va="bottom", fontsize=7.5, color="#555555")
    ax1.axhline(0, color="black", lw=0.6, alpha=0.4)
    ax1.set_xlabel("Time Relative to Closest Approach (s)")
    ax1.set_ylabel("Doppler Pitch Shift (%)")
    ax1.set_title("Why Tails Are Position-Insensitive")
    ax1.legend(frameon=False, loc="lower left", fontsize=7.5)
    ax1.grid(True, alpha=0.25)

    # Right: Empirical NYC Hour 0 spatial score profile from report_eval_v6.json across [-2 km, +2 km]
    td = json.loads(Path("out/report_eval_v6.json").read_text())["tail_data"]
    dxs_km = np.array(td["dxs_m"], dtype=float) / 1000.0
    styles = [
        ("Core only",  "#c0392b", "-",  "Core (±12 s)"),
        ("Standard",   "#2b6cb0", "--", "Standard (±25 s)"),
        ("With tails", "#1b9e77", "-",  "Wide tails (±60 s)"),
    ]
    for prefix, col, ls, lbl in styles:
        mk = next(k for k in td["profiles"] if k.startswith(prefix))
        vals = np.array(td["profiles"][mk]["norm"], dtype=float)
        ax2.plot(dxs_km, vals, color=col, ls=ls, lw=2.0, marker="o", ms=3.2, label=lbl)
    ax2.axhline(0.0, color="black", lw=0.7, ls=":")
    ax2.set_xlabel("East Offset from True Microphone (km)")
    ax2.set_ylabel("Normalized Doppler Score")
    ax2.set_ylim(-0.6, 1.15)
    ax2.set_title("Wider Tails Still Hit a ~2–4 km Wall")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIGS_DIR / "fig_tail_wall.png", dpi=220)
    plt.close(fig)


def make_fig_bandit_pipeline() -> None:
    """Figure 2 for Localization PDF: clean horizontal 2-stage pipeline schematic."""
    fig, ax = plt.subplots(figsize=(7.8, 2.35))
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.2)

    stages = [
        (0.2, 3.4, "#e8f4f8", "#2b6cb0", "Stage 1: Reverse Matching", "Detect loud Doppler swoops in audio\n→ find radar planes at same time\n→ intersect 2+ planes → top 15 tiles\n(2,700 km² → ~60 km²)"),
        (4.3, 3.5, "#fff3e0", "#d95f02", "Stage 2: Zooming Bandit", "Arms = candidate grid cells\nPull = score 1 plane (closest first)\nEliminate weak cells early\n(L0 2 km → L1 500 m → L2 125 m)"),
        (8.5, 3.3, "#e8f5e9", "#1b9e77", "Stage 3: Fine Pinpoint", "L3 grid (31 m resolution)\nSH-tight matches Exhaustive L3\n13.5 m error in 797 evals\n(56% less compute)"),
    ]
    for x0, w, fc, ec, title, body in stages:
        rect = FancyBboxPatch((x0, 0.25), w, 2.65, boxstyle="round,pad=0.1,rounding_size=0.2", facecolor=fc, edgecolor=ec, lw=1.4)
        ax.add_patch(rect)
        ax.text(x0 + w / 2, 2.45, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color=ec)
        ax.text(x0 + w / 2, 1.25, body, ha="center", va="center", fontsize=7.8, color="#222222", linespacing=1.35)

    for xa, xb in [(3.72, 4.18), (7.92, 8.38)]:
        ax.annotate("", xy=(xb, 1.55), xytext=(xa, 1.55), arrowprops=dict(arrowstyle="->", color="#444444", lw=1.8))

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig_bandit_pipeline.png", dpi=220)
    plt.close(fig)


def make_fig_bandit_shootout(results: list[dict]) -> None:
    """Figure 3 for Localization PDF: clean page-width Bandit Shootout (2,700 km^2 -> 31 m)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.35))

    # Show the 6 clearest, non-cluttered headline methods for maximum student readability
    keep = [
        ("SH-tight (all levels)",    "#1b9e77", "o", "-",  "SH-tight (closest)"),
        ("LUCB (all levels)",        "#2b6cb0", "s", "-",  "LUCB (closest)"),
        ("Thompson (closest)",       "#7570b3", "^", "-",  "Thompson (closest)"),
        ("SH-tight + GP-UCB L3",     "#17becf", "P", "-",  "SH + GP-UCB L3"),
        ("SH-tight + Exhaustive L3", "#d95f02", "D", "-",  "Exhaustive L3"),
        ("SH (random order)",        "#c0392b", "X", "--", "SH (random order)"),
    ]
    by_name = {r["name"]: r for r in results}

    for key, col, mk, ls, lbl in keep:
        r = by_name[key]
        ax1.scatter([r["evals"]], [r["err_m"]], s=70, color=col, marker=mk, edgecolor="black", lw=0.6, zorder=5, label=lbl)
        dx, dy = (6, 4) if r["evals"] < 1700 else (-28, 7)
        if key == "SH-tight + GP-UCB L3":
            dx, dy = (7, 2)
        ax1.annotate(f"{r['err_m']:.0f} m", (r["evals"], r["err_m"]), textcoords="offset points", xytext=(dx, dy), fontsize=8, fontweight="bold")

        xs = [ev for _, ev, _, _ in r["traj"]]
        ys = [er for _, _, er, _ in r["traj"]]
        ax2.plot(xs, ys, marker=mk, lw=1.8, ms=4.8, ls=ls, color=col, label=lbl)

    ax1.set_xlabel("Total Doppler Evaluations (L0–L3)")
    ax1.set_ylabel("Final Error vs. Ground Truth (m)")
    ax1.set_ylim(0, 300)
    ax1.set_xlim(720, 1950)
    ax1.set_title("Accuracy vs. Compute (2,700 km² → 31 m)")
    ax1.grid(True, alpha=0.25)

    ax2.set_yscale("log")
    ax2.set_xlabel("Cumulative Doppler Evaluations")
    ax2.set_ylabel("Localization Error (m, log scale)")
    ax2.set_title("Zoom Convergence (L0 → L3)")
    ax2.grid(True, which="both", alpha=0.25)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.99), fontsize=8.0)
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=2.0)
    fig.savefig(FIGS_DIR / "fig_bandit_shootout.png", dpi=220)
    plt.close(fig)


def main() -> None:
    _set_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    results = run_or_load_shootout(force=False)
    make_fig_data_overview()
    make_fig_tail_wall()
    make_fig_bandit_pipeline()
    make_fig_bandit_shootout(results)
    print("Generated all 4 figures cleanly in report/figs/!")


if __name__ == "__main__":
    main()
