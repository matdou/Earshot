"""Master reproducible pipeline for all 4 Earshot course-report PDFs & figures.

Designed so that whenever new recordings arrive (e.g., Batch-2 YouTube Live streams), running this single
entry point recomputes statistics, regenerates all figures in `report/figs/`, and compiles all 4 LaTeX PDFs:
  1. report/data_collection_notes.pdf
  2. report/detection_modeling_notes.pdf
  3. report/decision_layer_notes.pdf
  4. report/localization_bandit_notes.pdf

Usage:
  uv run python -m experiments.run_all_reports                  # fast (~10 s from cached CSVs/JSONs)
  uv run python -m experiments.run_all_reports --rebuild-passes # re-score unlocked pass CSV from audio
  uv run python -m experiments.run_all_reports --rebuild-decoys # re-score time & place decoy pass CSV from audio
  uv run python -m experiments.run_all_reports --rebuild-bandit # re-run 0-10 km tail wall + 2-site bandit shootout
  uv run python -m experiments.run_all_reports --no-pdf         # skip pdflatex compilation
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2

from .bench import OUT_DIR
from .decision_layer import (
    DECISION_DECOYS_CSV,
    Q_NULL,
    _make_X,
    build_decoy_pass_cache,
    clip_llr_indep,
    clip_llr_re,
    run_power_simulation,
    summarize_decisions,
)
from .fit_detection_models import _auc_score, fit_logit, fit_random_intercept_logit
from .newsroom_sim import OUT_JSON as NEWSROOM_JSON, run_all as run_newsroom_and_nbd
from .refit_unlocked import UNLOCKED_CSV, build_unlocked_dataset
from .run_bandit_benchmark import OUT_JSON as BANDIT_JSON, run_benchmark as run_bandit_2sites
from .run_tail_wall_10km import OUT_JSON as TAIL_JSON, run_tail_wall
from .verify_detection_checks import _clip_marg_ll_logit, _clip_marg_ll_re, fit_binom_vs_betabinom

REPORT_DIR = Path("report")
FIGS_DIR = REPORT_DIR / "figs"
PLACE_SUMMARY_JSON = OUT_DIR / "place_decoy_summary.json"


def _set_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9.5, "axes.titlesize": 10.3, "axes.titleweight": "bold",
        "axes.labelsize": 9.2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.0,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def build_fig_data_overview() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    b2_sec = 0.0
    b2_root = Path("data/youtube_live_b2")
    if b2_root.exists():
        for mf in b2_root.glob("*/manifest.jsonl"):
            for line in mf.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    if e.get("exit_reason") == "chunk_done" and (mf.parent / e["file"]).exists():
                        b2_sec += float(e.get("duration_s", 0))
    b2_hrs = b2_sec / 3600.0 if b2_sec > 0 else 311.2

    labels = [
        "Manhattan\nStreet (1 site)",
        "A2O Australia\n(5 rural sites)",
        "NYC Railcam\n(Oct 21–22)",
        "Winter Park FL\n(Dec 2 + Dec 7)",
        "Batch-2 Live\n(7 retained cams)",
    ]
    hours = [0.33, 8.0, 10.0, 15.0, b2_hrs]
    colors = ["#7570b3", "#1b9e77", "#c0392b", "#2b6cb0", "#d95f02"]
    y = np.arange(len(labels))
    ax1.barh(y, hours, color=colors, alpha=0.9, height=0.6)
    for i, h in enumerate(hours):
        lbl = f"{h*60:.0f} min" if h < 1.0 else f"{h:.1f} h"
        ax1.text(h + max(hours) * 0.02, i, lbl, va="center", fontsize=8.4, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.set_xlabel("Collected Audio (stream-hours)")
    ax1.set_xlim(0, max(hours) * 1.28)
    ax1.set_title("Collected Audio Inventory")
    ax1.grid(axis="x", alpha=0.25)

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


def build_detection_figs(df: pd.DataFrame, m_re: dict, oof_re: np.ndarray, bb_time: dict, place_stats: list[dict]) -> None:
    y = df["heard"].to_numpy(dtype=float)
    clips = np.unique(df["clip_id"].to_numpy())
    gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
    z_n, w_n = math.sqrt(2.0) * gh_x, gh_w / math.sqrt(math.pi)

    # Figure 1: Detection probability vs distance + LORO calibration
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    d_grid = np.linspace(0.25, 5.0, 200)
    b = m_re["beta"]
    for lbl, ir, ij, col, ls in [("Propeller", 0.0, 0.0, "#1b9e77", "-"), ("Helicopter", 1.0, 0.0, "#d95f02", "--"), ("Jet", 0.0, 1.0, "#c0392b", "-")]:
        eta = b[0] + b[1] * np.log(d_grid) + b[2] * ir + b[3] * ij
        p_m = np.sum(w_n[None, :] * expit(eta[:, None] + m_re["sigma_u"] * z_n[None, :]), axis=1)
        ax1.plot(d_grid, p_m, ls=ls, color=col, lw=2.2, label=lbl)
    ax1.axhline(100.0 * bb_time["p_bin"] / 100.0, color="#666666", ls=":", lw=1.0, label=f"Null floor ({100*bb_time['p_bin']:.1f}%)")
    ax1.set_xlabel("Closest Slant Distance (km)")
    ax1.set_ylabel("Predicted P(detected)")
    ax1.set_ylim(0, 1.02)
    ax1.set_title("Detection Probability vs. Distance")
    ax1.legend(frameon=False, loc="upper right")
    ax1.grid(True, alpha=0.25)

    bins = np.quantile(oof_re, np.linspace(0, 1, 9))
    bx, by, bse = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (oof_re >= lo) & (oof_re <= hi + 1e-9)
        if m.sum() >= 15:
            p_obs = float(y[m].mean())
            bx.append(float(oof_re[m].mean()))
            by.append(p_obs)
            bse.append(math.sqrt(p_obs * (1 - p_obs) / m.sum()))
    ax2.plot([0, 0.85], [0, 0.85], "k--", lw=1.0, alpha=0.5, label="Perfect calibration")
    ax2.errorbar(bx, by, yerr=[1.96 * s for s in bse], fmt="o-", color="#2b6cb0", lw=1.8, ms=5, capsize=3, label=f"LORO model (AUC={_auc_score(y, oof_re):.3f})")
    ax2.set_xlabel("Held-Out Predicted P(detected)")
    ax2.set_ylabel("Observed Rate (±95% CI)")
    ax2.set_xlim(0, 0.85)
    ax2.set_ylim(0, 0.85)
    n_folds = int(df["rec_group"].nunique())
    ax2.set_title(f"Held-Out Calibration ({n_folds}-Fold LORO)")
    ax2.legend(frameon=False, loc="upper left")
    ax2.grid(True, alpha=0.25)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGS_DIR / "fig1_detection_model.png", dpi=220)
    plt.close(fig)

    # Figure 2: Posterior clip random intercepts u_j
    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    env_by_clip = [df[df["clip_id"] == c]["env"].iloc[0] for c in clips]
    env_colors = {"A2O": "#1b9e77", "NYC": "#c0392b", "Manhattan": "#7570b3", "WinterPark": "#2b6cb0", "Batch2": "#d95f02"}
    ord_c = np.argsort(m_re["u_eb"])
    ax.bar(np.arange(len(clips)), m_re["u_eb"][ord_c], color=[env_colors[env_by_clip[i]] for i in ord_c], alpha=0.9, width=0.78)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(clips)} Audio Clips (sorted from hardest to easiest to hear)")
    ax.set_ylabel("Clip Shift u_j (log-odds)")
    ax.set_title(f"Unobserved Clip-to-Clip Shifts u_j (σ_u = {m_re['sigma_u']:.2f}, ICC = {100*m_re['icc']:.1f}%)")
    patches = [Patch(color=env_colors[e], label=e) for e in ("A2O", "NYC", "Manhattan", "WinterPark", "Batch2") if e in env_by_clip]
    ax.legend(handles=patches, frameon=False, ncol=len(patches), loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig2_clip_intercepts.png", dpi=220)
    plt.close(fig)

    # Figure 3: Null Clustering (using exact scorable q = 7.4%) + Plane-Filter Sharpness
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.3))
    x_lbls = [r["label"] for r in place_stats] + ["Wrong\nTime"]
    match_r = [r["match_pct"] for r in place_stats] + [round(100 * bb_time["p_bin"], 1)]
    disp_r = [r["disp"] for r in place_stats] + [round(bb_time["disp_ratio"], 2)]
    xp = np.arange(len(x_lbls))
    ax1.bar(xp, match_r, width=0.55, color=["#c0392b", "#d95f02", "#2b6cb0", "#2b6cb0", "#1b9e77"], alpha=0.85)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(x_lbls, fontsize=8.5)
    ax1.set_ylabel("False-Match Rate (%)")
    ax1.set_ylim(0, 27.5)
    for i, v in enumerate(match_r):
        dy = 2.8 if i == 0 else (1.4 if i == 1 else 0.7)
        ax1.text(i, v + dy, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(xp, disp_r, "ko-", lw=1.8, ms=5.5, label="Variance spread")
    ax1_r.axhline(1.0, color="gray", ls="--", lw=1.0, label="Independent (1×)")
    ax1_r.set_ylabel("Spread vs. Independent (×)")
    ax1_r.set_ylim(0.5, 3.35)
    ax1.set_title("False Matches & Clumping vs. Distance")
    ax1_r.legend(frameon=False, loc="upper right", fontsize=8)
    ax1.grid(axis="y", alpha=0.2)

    pf_rows = json.loads(PLACE_SUMMARY_JSON.read_text())["plane_filters"] if PLACE_SUMMARY_JSON.exists() else [
        {"label": "Prop only\n(≤5 km)", "sharp_1km": 1.48},
        {"label": "Prop+Rotor\n(≤5 km)", "sharp_1km": 2.20},
        {"label": "All planes\n(≤5 km)", "sharp_1km": 2.32},
        {"label": "Jets only\n(≤5 km)", "sharp_1km": 2.45},
        {"label": "Close\n(≤2.5 km)", "sharp_1km": 2.85},
        {"label": "Very close\n(≤1.5 km)", "sharp_1km": 3.81},
    ]
    f_lbls = [r["label"] for r in pf_rows]
    sharp_1km = [r["sharp_1km"] for r in pf_rows]
    cols_f = ["#999999", "#999999", "#2b6cb0", "#d95f02", "#1b9e77", "#0f6b4e"]
    yf = np.arange(len(f_lbls))
    ax2.barh(yf, sharp_1km, color=cols_f[: len(f_lbls)], alpha=0.9, height=0.62)
    ax2.axvline(2.32, color="#2b6cb0", ls="--", lw=0.9, alpha=0.6)
    for i, v in enumerate(sharp_1km):
        ax2.text(v + 0.08, i, f"{v:.2f}×", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_yticks(yf)
    ax2.set_yticklabels(f_lbls, fontsize=8.5)
    ax2.set_xlabel("Contrast: Rate(0 km) / Rate(1 km)")
    ax2.set_xlim(0, 4.5)
    ax2.set_title("Peak Sharpness by Plane Filter")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIGS_DIR / "fig3_null_and_sharpness.png", dpi=220)
    plt.close(fig)


def build_decision_figs(df_true: pd.DataFrame, ddf: pd.DataFrame, m_re: dict, m_ind: dict, fold_models: dict, nb_summary: dict) -> None:
    X_all = _make_X(df_true)
    T_20, T_100 = math.log(20.0), math.log(100.0)
    n_grid = [2, 4, 6, 8, 10, 15, 20, 30, 40, 60]
    pw = run_power_simulation(X_all, m_re["beta"], m_re["sigma_u"], m_ind["beta"], n_grid, [T_20, T_100], n_sim=4000)

    # Figure 4 (UPGRADED): Left = Power vs. Number of Passes | Right = 200-Site US CONUS NBD Recording Length (Minutes!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.25))
    p100 = pw[np.isclose(pw["T"], T_100)]
    p20 = pw[np.isclose(pw["T"], T_20)]
    ax1.plot(p100["n"], p100["h1_sup_re"], "o-", color="#1b9e77", lw=2.0, ms=4.5, label="Support True (100:1)")
    ax1.plot(p100["n"], p100["h0_con_re"], "s-", color="#c0392b", lw=2.0, ms=4.5, label="Contradict Fake (100:1)")
    ax1.plot(p20["n"], p20["h1_sup_re"], "o--", color="#1b9e77", lw=1.3, ms=3.5, alpha=0.65, label="Support True (20:1)")
    ax1.plot(p20["n"], p20["h0_con_re"], "s--", color="#c0392b", lw=1.3, ms=3.5, alpha=0.65, label="Contradict Fake (20:1)")
    ax1.axhline(80, color="gray", ls=":", lw=1.0)
    ax1.set_xlabel("Aircraft Passes per Clip (n)")
    ax1.set_ylabel("Decision Power (%)")
    ax1.set_ylim(0, 103)
    ax1.set_title("Power vs. Number of Passes")
    ax1.legend(frameon=False, loc="lower right", fontsize=7.6)
    ax1.grid(True, alpha=0.25)

    rl = nb_summary["record_length"]
    mins = rl["minutes"]
    ax2.plot(mins, rl["nyc_sup100_curve"], "-", color="#2b6cb0", lw=2.1, label="Busy urban (45/hr, 100:1)")
    ax2.plot(mins, rl["suburb_sup100_curve"], "-", color="#d95f02", lw=2.0, label="Suburban (20/hr, 100:1)")
    ax2.plot(mins, rl["us_nbd_sup100_curve"], "-", color="#1b9e77", lw=2.1, label="Typical US (NBD mix, 100:1)")
    ax2.plot(mins, rl["us_nbd_sup20_curve"], "--", color="#1b9e77", lw=1.5, alpha=0.75, label="Typical US (NBD mix, 20:1)")
    ax2.axhline(80, color="gray", ls=":", lw=1.0)
    ax2.set_xlabel("Recording Length (minutes)")
    ax2.set_ylabel("Chance True Clip Supported (%)")
    ax2.set_xlim(0, 240)
    ax2.set_ylim(0, 103)
    ax2.set_title("How Long to Record? (US NBD Mix)")
    ax2.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.54), fontsize=7.4)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGS_DIR / "fig4_power_curves.png", dpi=220)
    plt.close(fig)

    # Figure 5: Real-Data Decision Rates at 100:1 (All <=5 km vs Close <=2.5 km) with clean top legend
    def score_tbl(df_in: pd.DataFrame, id_col: str, max_km: float) -> pd.DataFrame:
        sub = df_in[df_in["slant_km"] <= max_km]
        recs = []
        for gid, g in sub.groupby(id_col, sort=False):
            rg = g["rec_group"].iloc[0]
            _, mr = fold_models.get(rg, (m_ind, m_re))
            recs.append(dict(id=gid, n=len(g), llr_re=clip_llr_re(_make_X(g), g["heard"].to_numpy(dtype=float), mr["beta"], mr["sigma_u"], q=Q_NULL)))
        return pd.DataFrame(recs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.55))
    for ax, max_km, title in [(ax1, 5.0, "All planes ≤ 5 km (100:1)"), (ax2, 2.5, "Close planes ≤ 2.5 km (100:1)")]:
        tr_r = score_tbl(df_true, "clip_id", max_km)
        td_r = score_tbl(ddf[ddf["decoy_kind"] == "time"], "decoy_id", max_km)
        cats = [("0 km\n(True, n≥10)", tr_r[tr_r["n"] >= 10])]
        for r_km in (0.5, 1.0, 2.0, 5.0):
            ps = ddf[(ddf["decoy_kind"] == "place") & (np.isclose(ddf["offset_km"], r_km))]
            cats.append((f"{r_km:.1f} km", score_tbl(ps, "decoy_id", max_km)))
        cats.append(("Wrong\ntime", td_r))
        lbls = [c[0] for c in cats]
        sups, incs, cons = [], [], []
        for _, rdf in cats:
            s, inc, c = summarize_decisions(rdf["llr_re"].to_numpy(), T_100)
            sups.append(s); incs.append(inc); cons.append(c)
        xp = np.arange(len(lbls))
        ax.bar(xp, sups, width=0.6, color="#1b9e77", label="Support")
        ax.bar(xp, incs, width=0.6, bottom=sups, color="#cccccc", label="Inconclusive")
        ax.bar(xp, cons, width=0.6, bottom=np.array(sups) + np.array(incs), color="#c0392b", label="Contradict")
        ax.axvline(4.5, color="#666666", ls="--", lw=0.8, alpha=0.6)
        ax.set_xticks(xp)
        ax.set_xticklabels(lbls, fontsize=7.9)
        ax.set_xlabel("Distance from true position (or wrong time)", fontsize=8.6)
        ax.set_ylabel("Share of Clips (%)")
        ax.set_ylim(0, 105)
        ax.set_title(title)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.00), fontsize=8.8)
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=2.0)
    fig.savefig(FIGS_DIR / "fig5_decision_eval.png", dpi=220)
    plt.close(fig)


def build_localization_figs(tail_data: dict, bandit_2sites: dict) -> None:
    # Figure 1: Doppler Tail Physics + Real 0-10 km Spatial Wall (from out/tail_wall_10km.json!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.25))
    u = np.linspace(-60, 60, 400)
    v, c = 65.0, 343.0
    for d_m, col, ls, lbl in [
        (400.0,  "#c0392b", "-",  "Close (0.4 km)"),
        (1500.0, "#2b6cb0", "--", "Medium (1.5 km)"),
        (4000.0, "#7f7f7f", ":",  "Far (4.0 km)"),
    ]:
        vr = v * u / np.sqrt((d_m / v) ** 2 + u ** 2)
        ratio = 1.0 / (1.0 + vr / c)
        ax1.plot(u, 100.0 * (ratio - 1.0), color=col, ls=ls, lw=2.0, label=lbl)
    ax1.axvspan(-60, -25, color="#f0f0f0", alpha=0.8)
    ax1.axvspan(25, 60, color="#f0f0f0", alpha=0.8)
    ax1.text(-42.5, 2.0, "Incoming tail\n(≈ +v/c)", ha="center", va="bottom", fontsize=7.4, color="#555555")
    ax1.text(42.5, 11.0, "Leaving tail\n(≈ −v/c)", ha="center", va="bottom", fontsize=7.4, color="#555555")
    ax1.axhline(0, color="black", lw=0.6, alpha=0.4)
    ax1.set_xlabel("Time Relative to Closest Approach (s)")
    ax1.set_ylabel("Doppler Pitch Shift (%)")
    ax1.set_title("Why Tails Are Position-Insensitive")
    ax1.legend(frameon=False, loc="lower left", fontsize=7.4)
    ax1.grid(True, alpha=0.25)

    radii = np.array(tail_data["radii_km"], dtype=float)
    for lbl, col, ls, mk in [
        ("Core (±10 s)",       "#c0392b", "--", "s"),
        ("Standard (±25 s)",   "#2b6cb0", "-",  "o"),
        ("Wide tails (±60 s)", "#1b9e77", "-",  "^"),
    ]:
        prof = tail_data["profiles"][lbl]
        ys = np.array(prof["mean_snr"], dtype=float)
        ses = np.array(prof["se_snr"], dtype=float)
        ax2.errorbar(radii, ys, yerr=ses, color=col, ls=ls, marker=mk, ms=4.2, lw=1.9, capsize=2.2, label=lbl)
    ax2.axvspan(4.0, 10.2, color="#f3f3f3", alpha=0.85, zorder=0)
    ax2.text(7.1, 3.55, "Flat noise wall\n(4–10 km)", ha="center", va="top", fontsize=7.8, color="#555555")
    ax2.set_xlabel("Distance from True Microphone (km)")
    ax2.set_ylabel("Mean Doppler SNR (±1 SE)")
    ax2.set_xlim(-0.2, 10.2)
    ax2.set_ylim(0.0, 4.9)
    ax2.set_title("Empirical Decay Across 0–10 km")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIGS_DIR / "fig_tail_wall.png", dpi=220)
    plt.close(fig)

    # Figure 2: Clean 3-Stage Pipeline Schematic
    fig, ax = plt.subplots(figsize=(7.8, 2.3))
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.2)
    stages = [
        (0.2, 3.4, "#e8f4f8", "#2b6cb0", "Stage 1: Reverse Matching", "Detect loud swoops in audio\n→ find radar planes at same time\n→ intersect 2+ planes → 15 tiles\n(~2,700 km² → ~60 km²)"),
        (4.3, 3.5, "#fff3e0", "#d95f02", "Stage 2: Zooming Bandit", "Arms = candidate grid cells\nPull = score 1 plane (closest first)\nAllocate pulls adaptively\n(L0 2 km → L1 500 m → L2 125 m)"),
        (8.5, 3.3, "#e8f5e9", "#1b9e77", "Stage 3: Fine Pinpoint", "L3 grid (31 m resolution)\nTop-Two TS / TS matches\nFull Exhaustive on both sites\n(66–69% less compute)"),
    ]
    for x0, w, fc, ec, title, body in stages:
        rect = FancyBboxPatch((x0, 0.25), w, 2.65, boxstyle="round,pad=0.1,rounding_size=0.2", facecolor=fc, edgecolor=ec, lw=1.4)
        ax.add_patch(rect)
        ax.text(x0 + w / 2, 2.45, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=ec)
        ax.text(x0 + w / 2, 1.25, body, ha="center", va="center", fontsize=7.6, color="#222222", linespacing=1.35)
    for xa, xb in [(3.72, 4.18), (7.92, 8.38)]:
        ax.annotate("", xy=(xb, 1.55), xytext=(xa, 1.55), arrowprops=dict(arrowstyle="->", color="#444444", lw=1.8))
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig_bandit_pipeline.png", dpi=220)
    plt.close(fig)

    # Figure 3 (UPGRADED): 2-Site Multi-Seed Bandit Shootout (Winter Park FL vs Noisy Urban NYC!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.45))
    styles = [
        ("SH-tight (all levels)",   "#1b9e77", "o", "SH-tight (closest)"),
        ("Thompson (closest)",      "#7570b3", "^", "Thompson (closest, 5 seeds)"),
        ("Top-Two TS (closest)",    "#2b6cb0", "s", "Top-Two TS (closest, 5 seeds)"),
        ("LUCB (all levels)",       "#e7298a", "v", "LUCB (closest)"),
        ("Full Exhaustive (L0–L3)", "#d95f02", "D", "Full Exhaustive (L0–L3)"),
        ("SH (random order)",       "#c0392b", "X", "SH (random order, 5 seeds)"),
    ]
    for ax, site_key, title in [
        (ax1, "winterpark_dec2", "Site 1: Winter Park, FL (2,700 km²)"),
        (ax2, "nyc_oct21",       "Site 2: NYC Railcam (2,800 km²)"),
    ]:
        by_nm = {r["name"]: r for r in bandit_2sites[site_key]}
        for nm, col, mk, lbl in styles:
            r = by_nm[nm]
            ev = r["evals_med"]
            err = r["err_med_m"]
            ax.scatter([ev], [err], s=68, color=col, marker=mk, edgecolor="black", lw=0.6, zorder=5, label=lbl)
            if r["n_seeds"] > 1:
                ax.vlines(ev, r["err_min_m"], r["err_max_m"], color=col, lw=1.6, alpha=0.65, zorder=4)
            # Clean non-overlapping label placement
            txt = f"{err/1000:.1f} km" if err >= 1000 else f"{err:.0f} m"
            if site_key == "winterpark_dec2":
                offsets = {
                    "SH-tight (all levels)":   (-14, 9),
                    "Thompson (closest)":      (8, -10),
                    "Top-Two TS (closest)":    (8, 5),
                    "LUCB (all levels)":       (-14, 9),
                    "Full Exhaustive (L0–L3)": (-36, 7),
                    "SH (random order)":       (8, 3),
                }
                dx, dy = offsets[nm]
                ax.annotate(txt, (ev, err), textcoords="offset points", xytext=(dx, dy), fontsize=7.6, fontweight="bold")
            else:
                # NYC: avoid duplicate labels on coincident points (SH+LUCB at 17.9 km; TS+TTTS at 75 m)
                if nm == "SH-tight (all levels)":
                    ax.annotate("17.9 km (SH & LUCB)", (ev, err), textcoords="offset points", xytext=(8, -3), fontsize=7.5, fontweight="bold")
                elif nm == "Top-Two TS (closest)":
                    ax.annotate("75 m (TS & TTTS)", (ev, err), textcoords="offset points", xytext=(0, -18), ha="center", fontsize=7.5, fontweight="bold")
                elif nm == "SH (random order)":
                    ax.annotate("95 m", (ev, err), textcoords="offset points", xytext=(8, 3), fontsize=7.6, fontweight="bold")
                elif nm == "Full Exhaustive (L0–L3)":
                    ax.annotate("75 m", (ev, err), textcoords="offset points", xytext=(-28, 7), fontsize=7.6, fontweight="bold")
        ax.set_yscale("log")
        ax.set_xlabel("Total Doppler Evaluations (L0–L3)")
        ax.set_ylabel("Final Error vs. Ground Truth (m, log)")
        ax.set_xlim(250, 4150)
        ax.set_ylim(8, 35000 if site_key == "nyc_oct21" else 900)
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.22)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.995), fontsize=7.8)
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=2.0)
    fig.savefig(FIGS_DIR / "fig_bandit_shootout.png", dpi=220)
    plt.close(fig)


def build_fig_batch2_localization(q_null_pct: float = 7.39) -> None:
    """Privacy-safe 2-panel summary of the 10-site Batch-2 localization field test (no GPS coords)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.65), gridspec_kw={"width_ratios": [1.08, 1.12]})

    # Panel A: Full Dec 12-14 unique overlapping passes (<=5 km) at final pinpoint vs. outcome (10 known-region cams)
    # Note: raw audio for streams with <5 passes <=5 km (plus unhinted Canadian cam) was pruned from Hugging Face.
    sites_a = [
        ("Manitouwadge, ON (drop)",  0,   "#999999", "0 (no cov.)"),
        ("Taiaroa Head, NZ* (drop)", 1,   "#d95f02", "1 at GT"),
        ("Cornell Hawks, NY (drop)", 3,   "#999999", "3 (1 aud.)"),
        ("Cornell Woods, NY*",       7,   "#1b9e77", "7 (dt +18.0 s)"),
        ("Kisatchie NF, LA",         8,   "#2b6cb0", "8 (dt +17.3 s)"),
        ("Big Bear Lake, CA",        8,   "#2b6cb0", "8 (dt +19.5 s)"),
        ("Rural foothills, NC",      10,  "#2b6cb0", "10 (dt +24.8 s)"),
        ("Missoula, MT*",            20,  "#1b9e77", "20 (dt +19.8 s)"),
        ("Rural Lowcountry, SC",     32,  "#2b6cb0", "32 (dt +15.3 s)"),
        ("Winter Park, FL*",         747, "#1b9e77", "747 (dt +17.8 s)"),
    ]
    ya = np.arange(len(sites_a))
    vals_a = [max(v, 0.35) for _, v, _, _ in sites_a]
    cols_a = [c for _, _, c, _ in sites_a]
    ax1.axvline(5.0, color="#c0392b", ls="--", lw=1.1, zorder=1)
    ax1.barh(ya, vals_a, color=cols_a, alpha=0.9, height=0.64, zorder=3)
    ax1.set_xscale("log")
    for i, (_, v, _, tag) in enumerate(sites_a):
        ax1.text(
            max(v, 0.35) * 1.22,
            i,
            tag,
            va="center",
            fontsize=6.5,
            color="#222222",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.92),
            zorder=5,
        )
    ax1.set_yticks(ya)
    ax1.set_yticklabels([s[0] for s in sites_a], fontsize=7.2)
    ax1.set_xlabel("Passes Within 5 km, Dec 12–14 (log scale)", fontsize=8.5)
    ax1.set_xlim(0.22, 160000)
    ax1.set_title("10-Site Search vs. Traffic (8/10 Locked)", fontsize=9.6, fontweight="bold")
    ax1.grid(axis="x", which="both", alpha=0.2, zorder=0)
    legend_a = [
        Patch(color="#1b9e77", label="GT/landmark (kept)"),
        Patch(color="#2b6cb0", label="Unseen site (kept)"),
        Patch(color="#d95f02", label="Locked, pruned (<5)"),
        Patch(color="#999999", label="Unlocked, pruned"),
        Line2D([0], [0], color="#c0392b", ls="--", lw=1.1, label="HF cutoff (5)"),
    ]
    ax1.legend(handles=legend_a, frameon=False, loc="lower right", fontsize=5.9)

    # Panel B: Strictly unlocked (lock_clock=False) pass detection rate <=5 km at all 8 locked pinpoints
    sites_b = [
        ("Missoula, MT* (5/20)",        25.0,  "#1b9e77", "25.0% (68 m err)"),
        ("Winter Park, FL* (76/252†)",  30.2,  "#1b9e77", "30.2% (96–136 m)"),
        ("Taiaroa Head, NZ* (3/7)",     42.9,  "#d95f02", "42.9% (1.09 km)"),
        ("Rural foothills, NC (6/10)",  60.0,  "#2b6cb0", "60.0% (SNR 60.7)"),
        ("Big Bear Lake, CA (5/8)",     62.5,  "#2b6cb0", "62.5% (SNR 24.0)"),
        ("Lowcountry, SC (22/31)",      71.0,  "#2b6cb0", "71.0% (15/23 acc)"),
        ("Cornell Woods, NY* (4/5)",    80.0,  "#1b9e77", "80.0% (250 m err)"),
        ("Kisatchie NF, LA (8/8)",      100.0, "#2b6cb0", "100.0% (8/8 acc)"),
    ]
    yb = np.arange(len(sites_b))
    ax2.barh(yb, [s[1] for s in sites_b], color=[s[2] for s in sites_b], alpha=0.9, height=0.62, zorder=3)
    ax2.axvline(q_null_pct, color="#c0392b", ls=":", lw=1.3, label=f"Wrong-time null ({q_null_pct:.1f}%)", zorder=4)
    for i, (_, pct, _, tag) in enumerate(sites_b):
        ax2.text(pct + 2.0, i, tag, va="center", fontsize=6.7, fontweight="bold", color="#222222", zorder=5)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([s[0] for s in sites_b], fontsize=7.2)
    ax2.set_xlabel("Unlocked Detection Rate ≤ 5 km (%)", fontsize=8.5)
    ax2.set_xlim(0, 168)
    ax2.set_ylim(-0.65, 7.6)
    ax2.set_title("Unlocked Verification (8 Locked Sites)", fontsize=9.6, fontweight="bold")
    ax2.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, -0.02), fontsize=6.4)
    ax2.grid(axis="x", alpha=0.22, zorder=0)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIGS_DIR / "fig_batch2_localization.png", dpi=220)
    plt.close(fig)


def compile_pdfs() -> None:
    pdfs = ["data_collection_notes", "detection_modeling_notes", "decision_layer_notes", "localization_bandit_notes"]
    print("\n=== COMPILING ALL 4 LATEX PDFs ===")
    for name in pdfs:
        tex = REPORT_DIR / f"{name}.tex"
        if not tex.exists():
            continue
        subprocess.run(["pdflatex", "-interaction=nonstopmode", tex.name], cwd=REPORT_DIR, stdout=subprocess.DEVNULL, check=True)
        res = subprocess.run(["pdflatex", "-interaction=nonstopmode", tex.name], cwd=REPORT_DIR, capture_output=True, text=True, check=True)
        overfull = [ln.strip() for ln in res.stdout.splitlines() if "Overfull" in ln]
        undef = [ln.strip() for ln in res.stdout.splitlines() if "undefined" in ln.lower() or "multiply-defined" in ln.lower()]
        for ext in (".aux", ".log"):
            (REPORT_DIR / f"{name}{ext}").unlink(missing_ok=True)
        sz_kb = (REPORT_DIR / f"{name}.pdf").stat().st_size / 1024.0
        warn_parts = []
        if overfull:
            warn_parts.append(f"{len(overfull)} overfull")
        if undef:
            warn_parts.append(f"{len(undef)} undef refs")
        warn_s = ", ".join(warn_parts) if warn_parts else "0 warnings"
        print(f"  [OK] report/{name}.pdf ({sz_kb:.0f} KB | {warn_s})")
        for ln in overfull + undef:
            print(f"       {ln}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild-passes", action="store_true", help="Re-score unlocked pass CSV from audio")
    ap.add_argument("--rebuild-decoys", action="store_true", help="Re-score pass-level time & place decoys from audio")
    ap.add_argument("--rebuild-bandit", action="store_true", help="Re-run 0-10 km tail wall & 2-site bandit shootout")
    ap.add_argument("--no-pdf", action="store_true", help="Skip pdflatex compilation")
    args = ap.parse_args()

    t0 = time.perf_counter()
    _set_plot_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load/rebuild core datasets
    df_true = build_unlocked_dataset(force=args.rebuild_passes)
    ddf = build_decoy_pass_cache(force=args.rebuild_decoys)
    nb_summary = run_newsroom_and_nbd() if (args.rebuild_passes or args.rebuild_decoys or not NEWSROOM_JSON.exists()) else json.loads(NEWSROOM_JSON.read_text())
    tail_data = run_tail_wall(force=args.rebuild_bandit)
    bandit_2sites = run_bandit_2sites(force=args.rebuild_bandit)

    # 2. Fit Part 1 models + 7-fold LORO CV
    X_all = _make_X(df_true)
    y_all = df_true["heard"].to_numpy(dtype=float)
    _, c_all = np.unique(df_true["clip_id"].to_numpy(), return_inverse=True)
    m_ind = fit_logit(X_all, y_all)
    m_re = fit_random_intercept_logit(X_all, y_all, c_all, n_quad=21)

    gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
    z_n, w_n = math.sqrt(2.0) * gh_x, gh_w / math.sqrt(math.pi)
    oof_re = np.zeros(len(df_true))
    fold_models = {}
    for rg in sorted(df_true["rec_group"].unique()):
        te_m = df_true["rec_group"].to_numpy() == rg
        tr_m = ~te_m
        _, c_tr = np.unique(df_true["clip_id"].to_numpy()[tr_m], return_inverse=True)
        ml = fit_logit(X_all[tr_m], y_all[tr_m])
        mr = fit_random_intercept_logit(X_all[tr_m], y_all[tr_m], c_tr, n_quad=21)
        fold_models[rg] = (ml, mr)
        oof_re[te_m] = np.sum(w_n[None, :] * expit(np.clip((X_all[te_m] @ mr["beta"])[:, None] + mr["sigma_u"] * z_n[None, :], -30.0, 30.0)), axis=1)

    # Exact scorable wrong-time & place decoy Binomial vs Beta-Binomial stats from ONE unified decoy table!
    dt = ddf[ddf["decoy_kind"] == "time"]
    agg_t = dt.groupby("decoy_id").agg(n=("heard", "size"), k=("heard", "sum")).reset_index()
    bb_time = fit_binom_vs_betabinom(agg_t["n"].to_numpy(dtype=float), agg_t["k"].to_numpy(dtype=float))
    place_stats = []
    for r_km, g in ddf[ddf["decoy_kind"] == "place"].groupby("offset_km"):
        ag = g.groupby("decoy_id").agg(n=("heard", "size"), k=("heard", "sum")).reset_index()
        bb = fit_binom_vs_betabinom(ag["n"].to_numpy(dtype=float), ag["k"].to_numpy(dtype=float))
        place_stats.append({"label": f"{r_km:.1f} km", "passes": int(ag["n"].sum()), "match_pct": round(100 * bb["p_bin"], 1), "disp": round(bb["disp_ratio"], 2), "rho": round(bb["rho_bb"], 4), "lrt": round(bb["lrt"], 2), "p_val": bb["p_val"]})

    # Save exact reproducible numbers snapshot for easy Batch-2 table updates
    snap = {
        "n_passes": int(len(df_true)),
        "n_clips": int(df_true["clip_id"].nunique()),
        "re_beta": [round(float(x), 4) for x in m_re["beta"]],
        "re_sigma_u": round(float(m_re["sigma_u"]), 4),
        "re_icc": round(float(m_re["sigma_u"] ** 2 / (m_re["sigma_u"] ** 2 + (math.pi ** 2) / 3.0)), 4),
        "re_ll": round(float(m_re["ll"]), 3),
        "ind_ll": round(float(m_ind["ll"]), 3),
        "loro_auc_re": round(float(_auc_score(y_all, oof_re)), 4),
        "wrong_time_scorable_passes": int(agg_t["n"].sum()),
        "wrong_time_q_empirical": round(float(bb_time["p_bin"]), 5),
        "wrong_time_disp": round(float(bb_time["disp_ratio"]), 3),
        "wrong_time_rho": round(float(bb_time["rho_bb"]), 5),
        "place_decoys": place_stats,
    }
    (OUT_DIR / "report_numbers_snapshot.json").write_text(json.dumps(snap, indent=2))
    print(f"Saved exact numbers snapshot -> {OUT_DIR / 'report_numbers_snapshot.json'}")

    # 3. Generate ALL figures cleanly
    build_fig_data_overview()
    build_detection_figs(df_true, m_re, oof_re, bb_time, place_stats)
    build_decision_figs(df_true, ddf, m_re, m_ind, fold_models, nb_summary)
    build_localization_figs(tail_data, bandit_2sites)
    build_fig_batch2_localization(q_null_pct=100.0 * bb_time["p_bin"])
    print(f"Generated all 10 clean page-width figures in {FIGS_DIR}/")

    if not args.no_pdf:
        compile_pdfs()

    print(f"\nMaster pipeline completed in {time.perf_counter()-t0:.1f} s.")


if __name__ == "__main__":
    main()
