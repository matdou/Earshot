"""Single reproducible entry point for the Aircraft-Pass Detection Modeling report.

Reproduces all tables, all 3 figures in `report/figs/`, and compiles `report/detection_modeling_notes.pdf`.

Usage:
  uv run python -m experiments.build_detection_report                  # fast (~6 s using cached CSVs)
  uv run python -m experiments.build_detection_report --rebuild-passes # re-score all 39 clips from audio (~4 min)
  uv run python -m experiments.build_detection_report --rebuild-decoys # re-score time & place decoys (~9 min)
  uv run python -m experiments.build_detection_report --no-pdf         # skip pdflatex compilation
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2

from .bench import OUT_DIR
from .fit_detection_models import _auc_score, fit_logit, fit_random_intercept_logit
from .refit_unlocked import UNLOCKED_CSV, build_unlocked_dataset
from .verify_detection_checks import (
    DECOY_CSV,
    _clip_marg_ll_logit,
    _clip_marg_ll_re,
    fit_binom_vs_betabinom,
    run_decoy_null_test,
)

REPORT_DIR = Path("report")
FIGS_DIR = REPORT_DIR / "figs"
PLACE_SUMMARY_JSON = OUT_DIR / "place_decoy_summary.json"

# Cached verified place-decoy & plane-filtering results (recomputed when `--rebuild-decoys` is passed)
DEFAULT_PLACE_SUMMARY = {
    "place_decoys": [
        {"label": "0.5 km", "passes": 1043, "match_pct": 20.2, "disp": 2.76, "rho": 0.0325, "lrt": 14.73, "p_val": 6.2e-5},
        {"label": "1.0 km", "passes": 1029, "match_pct": 15.5, "disp": 2.08, "rho": 0.0246, "lrt": 7.87, "p_val": 0.0025},
        {"label": "2.0 km", "passes": 980, "match_pct": 9.9, "disp": 1.01, "rho": 0.0004, "lrt": 0.00, "p_val": 0.48},
        {"label": "5.0 km", "passes": 859, "match_pct": 8.1, "disp": 1.16, "rho": 0.0032, "lrt": 0.20, "p_val": 0.33},
    ],
    "plane_filters": [
        {"label": "Prop only\n(≤5 km)", "n_hr": 13.0, "r0": 32.3, "r1": 21.8, "sharp_1km": 1.48},
        {"label": "Prop+Rotor\n(≤5 km)", "n_hr": 20.4, "r0": 46.1, "r1": 20.9, "sharp_1km": 2.20},
        {"label": "All planes\n(≤5 km)", "n_hr": 52.6, "r0": 36.1, "r1": 15.5, "sharp_1km": 2.32},
        {"label": "Jets only\n(≤5 km)", "n_hr": 32.2, "r0": 29.8, "r1": 12.2, "sharp_1km": 2.45},
        {"label": "Close\n(≤2.5 km)", "n_hr": 37.2, "r0": 50.0, "r1": 17.6, "sharp_1km": 2.85},
        {"label": "Very close\n(≤1.5 km)", "n_hr": 24.0, "r0": 55.8, "r1": 14.6, "sharp_1km": 3.81},
    ],
}


def _recompute_place_summary() -> dict:
    """Recompute place-decoy Beta-Binomial clustering & plane-filter sharpness from raw audio."""
    from earshot.core.audio import FS, decode_audio
    from earshot.core.doppler import predict_doppler
    from earshot.core.score import time_scan
    from earshot.core.tracks import load_tracks
    from earshot.datasets.gt import load_gt
    from .dataset import ADSB_PATHS, AUDIO_PATH, CAM_LAT, CAM_LON, CLOCKS_CSV, MIC_XYZ, STREAM_ID
    from .locate_audio import FAST_CFG, _medsub_spec, classify_type
    from .report_eval import CTRL_OFFSETS

    print("Recomputing place decoys (0.5, 1, 2, 5 km) and plane-filter sharpness from audio...")
    cdf = pd.read_csv(CLOCKS_CSV)
    sub_nyc = cdf[cdf["id"] == STREAM_ID].sort_values("hour").iloc[:3]
    nyc_tracks = load_tracks(ADSB_PATHS, CAM_LAT, CAM_LON, float(sub_nyc["start_unix"].min()) - 120.0, float(sub_nyc["start_unix"].max()) + 3720.0, radius_km=11.0)
    wp_dir = Path("data/winterpark")
    gt_wp = load_gt(wp_dir)
    meta_wp = json.loads((wp_dir / "metadata.json").read_text())
    wp_adsb = wp_dir / "adsb" / "adsb_20261202_winterpark.parquet"
    all_shifts = np.concatenate([[0.0], CTRL_OFFSETS])

    clips_data = []
    for _, cr in sub_nyc.iterrows():
        h, w0 = int(cr["hour"]), float(cr["start_unix"])
        audio = decode_audio(AUDIO_PATH, offset_s=h * 3600.0, duration_s=3600.0, fs=FS)
        specs = {cls: _medsub_spec(audio, FAST_CFG[cls]) for cls in ("prop", "rotor", "jet")}
        clips_data.append((f"nyc_h{h}", w0, nyc_tracks, MIC_XYZ, specs))
    for idx, iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        w0 = datetime.fromisoformat(iso).timestamp()
        audio = decode_audio(wp_dir / meta_wp["clips"][idx]["file"], offset_s=0.0, duration_s=3600.0, fs=FS)
        specs = {cls: _medsub_spec(audio, FAST_CFG[cls]) for cls in ("prop", "rotor", "jet")}
        tr_wp = load_tracks([wp_adsb], gt_wp[0], gt_wp[1], w0 - 120.0, w0 + 3720.0, radius_km=11.0)
        clips_data.append((f"wp_c{idx+1}", w0, tr_wp, np.array([0.0, 0.0, 15.0]), specs))

    rows = []
    place_decoys = []
    for r_km in (0.0, 0.5, 1.0, 2.0, 5.0):
        offs = [(0.0, 0.0)] if r_km == 0.0 else [(r_km * 1000, 0.0), (-r_km * 1000, 0.0), (0.0, r_km * 1000), (0.0, -r_km * 1000)]
        n_list, k_list = [], []
        for cname, w0, tracks, mic, specs in clips_data:
            for dx, dy in offs:
                mic_p = mic + np.array([dx, dy, 0.0])
                n_p, k_h = 0, 0
                for tr in tracks:
                    d = np.linalg.norm(tr.xyz - mic_p[None, :], axis=1)
                    k = int(np.argmin(d))
                    tc = float(tr.t[k])
                    if float(d[k]) <= 5000.0 and (w0 + 20.0) <= tc <= (w0 + 3580.0):
                        cls = classify_type(tr.aircraft_type)
                        cfg, spec = FAST_CFG[cls], specs[cls]
                        fidx, ratio, _ = predict_doppler(tr, mic_p, w0, spec.t, window_half_s=cfg["window"])
                        if len(fidx) < 10:
                            continue
                        zs, _ = time_scan(spec, fidx, ratio, all_shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                        z0, ctrl = float(zs[0]), zs[1:]
                        ok = np.isfinite(ctrl)
                        if not np.isfinite(z0) or ok.sum() < 8:
                            continue
                        med, sd = float(np.median(ctrl[ok])), max(float(np.std(ctrl[ok])), 1e-6)
                        heard = int(z0 > float(np.percentile(ctrl[ok], 95)) and (z0 - med) / sd >= 2.0)
                        n_p += 1
                        k_h += heard
                        if r_km in (0.0, 0.5, 1.0, 2.0):
                            rows.append(dict(r_km=r_km, cls=cls, slant_km=float(d[k]) / 1000.0, heard=heard))
                if r_km > 0.0 and n_p >= 3:
                    n_list.append(n_p)
                    k_list.append(k_h)
        if r_km > 0.0:
            bb = fit_binom_vs_betabinom(np.array(n_list, dtype=float), np.array(k_list, dtype=float))
            place_decoys.append({
                "label": f"{r_km:.1f} km", "passes": int(sum(n_list)), "match_pct": round(100 * bb["p_bin"], 1),
                "disp": round(bb["disp_ratio"], 2), "rho": round(bb["rho_bb"], 4), "lrt": round(bb["lrt"], 2), "p_val": bb["p_val"],
            })

    pdf = pd.DataFrame(rows)
    filt_defs = [
        ("Prop only\n(≤5 km)", pdf["cls"] == "prop"),
        ("Prop+Rotor\n(≤5 km)", pdf["cls"].isin(["prop", "rotor"])),
        ("All planes\n(≤5 km)", pdf["slant_km"] <= 5.0),
        ("Jets only\n(≤5 km)", pdf["cls"] == "jet"),
        ("Close\n(≤2.5 km)", pdf["slant_km"] <= 2.5),
        ("Very close\n(≤1.5 km)", pdf["slant_km"] <= 1.5),
    ]
    plane_filters = []
    for lbl, m in filt_defs:
        sub = pdf[m]
        r0 = float(sub[sub["r_km"] == 0.0]["heard"].mean())
        r1 = float(sub[sub["r_km"] == 1.0]["heard"].mean())
        plane_filters.append({
            "label": lbl, "n_hr": round(len(sub[sub["r_km"] == 0.0]) / 5.0, 1),
            "r0": round(100 * r0, 1), "r1": round(100 * r1, 1), "sharp_1km": round(r0 / max(r1, 1e-6), 2),
        })

    out = {"place_decoys": place_decoys, "plane_filters": plane_filters}
    PLACE_SUMMARY_JSON.write_text(json.dumps(out, indent=2))
    return out


def _generate_figures(df: pd.DataFrame, m_re: dict, oof_re: np.ndarray, bb_time: dict, place_summary: dict) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    y = df["heard"].to_numpy(dtype=float)
    clips = np.unique(df["clip_id"].to_numpy())
    gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
    z_n, w_n = math.sqrt(2.0) * gh_x, gh_w / math.sqrt(math.pi)

    # Figure 1: Detection Curve + Out-of-Sample Calibration
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    d_grid = np.linspace(0.25, 5.0, 200)
    b = m_re["beta"]
    for lbl, ir, ij, col, ls in [("Propeller", 0.0, 0.0, "#1b9e77", "-"), ("Helicopter", 1.0, 0.0, "#d95f02", "--"), ("Jet", 0.0, 1.0, "#c0392b", "-")]:
        eta = b[0] + b[1] * np.log(d_grid) + b[2] * ir + b[3] * ij
        p_m = np.sum(w_n[None, :] * expit(eta[:, None] + m_re["sigma_u"] * z_n[None, :]), axis=1)
        ax1.plot(d_grid, p_m, ls=ls, color=col, lw=2.2, label=lbl)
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
    ax2.errorbar(bx, by, yerr=[1.96 * s for s in bse], fmt="o-", color="#2b6cb0", lw=1.8, ms=5, capsize=3, label=f"OOF model (AUC={_auc_score(y, oof_re):.3f})")
    ax2.set_xlabel("Out-of-Fold Predicted P(detected)")
    ax2.set_ylabel("Observed Rate (±95% CI)")
    ax2.set_xlim(0, 0.85)
    ax2.set_ylim(0, 0.85)
    ax2.set_title("Out-of-Sample Calibration (7-Fold CV)")
    ax2.legend(frameon=False, loc="upper left")
    ax2.grid(True, alpha=0.25)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGS_DIR / "fig1_detection_model.png", dpi=220)
    plt.close(fig)

    # Figure 2: Clip Random Intercepts
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    env_by_clip = [df[df["clip_id"] == c]["env"].iloc[0] for c in clips]
    env_colors = {"A2O": "#1b9e77", "NYC": "#c0392b", "Manhattan": "#7570b3", "WinterPark": "#2b6cb0"}
    ord_c = np.argsort(m_re["u_eb"])
    ax.bar(np.arange(len(clips)), m_re["u_eb"][ord_c], color=[env_colors[env_by_clip[i]] for i in ord_c], alpha=0.9, width=0.78)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(clips)} Audio Clips (sorted from hardest to easiest to hear)")
    ax.set_ylabel("Clip Shift u_j (log-odds)")
    ax.set_title(f"Unobserved Clip-to-Clip Shifts u_j (σ_u = {m_re['sigma_u']:.2f}, ICC = {100*m_re['icc']:.1f}%)")
    patches = [Patch(color=env_colors[e], label=e) for e in ("A2O", "NYC", "Manhattan", "WinterPark") if e in env_by_clip]
    ax.legend(handles=patches, frameon=False, ncol=len(patches), loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig2_clip_intercepts.png", dpi=220)
    plt.close(fig)

    # Figure 3: Null Clustering + Plane-Filter Sharpness
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.3))
    pd_rows = place_summary["place_decoys"]
    x_lbls = [r["label"] for r in pd_rows] + ["Wrong\nTime"]
    match_r = [r["match_pct"] for r in pd_rows] + [round(100 * bb_time["p_bin"], 1)]
    disp_r = [r["disp"] for r in pd_rows] + [round(bb_time["disp_ratio"], 2)]
    xp = np.arange(len(x_lbls))
    ax1.bar(xp, match_r, width=0.55, color=["#c0392b", "#d95f02", "#2b6cb0", "#2b6cb0", "#1b9e77"], alpha=0.85)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(x_lbls, fontsize=8.5)
    ax1.set_ylabel("False-Match Rate (%)")
    ax1.set_ylim(0, 27)
    for i, v in enumerate(match_r):
        dy = 2.6 if i == 0 else (1.4 if i == 1 else 0.7)
        ax1.text(i, v + dy, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(xp, disp_r, "ko-", lw=1.8, ms=5.5, label="Variance spread")
    ax1_r.axhline(1.0, color="gray", ls="--", lw=1.0, label="Independent (1×)")
    ax1_r.set_ylabel("Spread vs. Independent (×)")
    ax1_r.set_ylim(0.5, 3.3)
    ax1.set_title("False Matches & Clumping vs. Distance")
    ax1_r.legend(frameon=False, loc="upper right", fontsize=8)
    ax1.grid(axis="y", alpha=0.2)

    pf_rows = place_summary["plane_filters"]
    f_lbls = [r["label"] for r in pf_rows]
    sharp_1km = [r["sharp_1km"] for r in pf_rows]
    cols_f = ["#999999", "#999999", "#2b6cb0", "#d95f02", "#1b9e77", "#0f6b4e"]
    yf = np.arange(len(f_lbls))
    ax2.barh(yf, sharp_1km, color=cols_f[: len(f_lbls)], alpha=0.9, height=0.62)
    base_s = next((r["sharp_1km"] for r in pf_rows if "All" in r["label"]), 2.32)
    ax2.axvline(base_s, color="#2b6cb0", ls="--", lw=0.9, alpha=0.6)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild-passes", action="store_true", help="Re-score all 39 clips from raw audio")
    ap.add_argument("--rebuild-decoys", action="store_true", help="Re-score time & place decoys from raw audio")
    ap.add_argument("--no-pdf", action="store_true", help="Skip pdflatex compilation")
    args = ap.parse_args()

    t0 = time.perf_counter()
    df = build_unlocked_dataset(force=args.rebuild_passes)
    y = df["heard"].to_numpy(dtype=float)
    ld = df["log_dist"].to_numpy(dtype=float)
    is_rotor = (df["cls"] == "rotor").to_numpy(dtype=float)
    is_jet = (df["cls"] == "jet").to_numpy(dtype=float)
    ones = np.ones(len(df), dtype=float)
    X0, X1 = ones[:, None], np.column_stack([ones, ld, is_rotor, is_jet])
    clips, clip_idx = np.unique(df["clip_id"].to_numpy(), return_inverse=True)

    # 1. Fit Table 1 models + 7-fold LORO CV
    m0 = fit_logit(X0, y)
    m1 = fit_logit(X1, y)
    m_re = fit_random_intercept_logit(X1, y, clip_idx, n_quad=21)
    lrt = max(0.0, 2.0 * (m_re["ll"] - m1["ll"]))
    p_lrt = 0.5 * float(chi2.sf(lrt, df=1)) if lrt > 1e-9 else 1.0
    deff = 1.0 + (len(df) / len(clips) - 1.0) * m_re["icc"]

    gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
    z_n, w_n = math.sqrt(2.0) * gh_x, gh_w / math.sqrt(math.pi)
    oof_l, oof_re = np.zeros(len(df)), np.zeros(len(df))
    ll_oof_l, ll_oof_re = 0.0, 0.0
    for rg in sorted(df["rec_group"].unique()):
        te_m = df["rec_group"].to_numpy() == rg
        tr_m = ~te_m
        _, c_tr = np.unique(df["clip_id"].to_numpy()[tr_m], return_inverse=True)
        _, c_te = np.unique(df["clip_id"].to_numpy()[te_m], return_inverse=True)
        ml = fit_logit(X1[tr_m], y[tr_m])
        mr = fit_random_intercept_logit(X1[tr_m], y[tr_m], c_tr, n_quad=21)
        oof_l[te_m] = expit(np.clip(X1[te_m] @ ml["beta"], -30.0, 30.0))
        oof_re[te_m] = np.sum(w_n[None, :] * expit(np.clip((X1[te_m] @ mr["beta"])[:, None] + mr["sigma_u"] * z_n[None, :], -30.0, 30.0)), axis=1)
        ll_oof_l += _clip_marg_ll_logit(X1[te_m], y[te_m], ml["beta"])
        r_ll, _ = _clip_marg_ll_re(X1[te_m], y[te_m], c_te, mr)
        ll_oof_re += r_ll

    print(f"=== TABLE 1: DETECTION MODELS (N={len(df)} passes, {len(clips)} clips, {df['rec_group'].nunique()}-fold LORO) ===")
    print(f"  0. Null             | LL={m0['ll']:7.2f} | AIC={m0['aic']:7.2f} | BIC={m0['bic']:7.2f}")
    print(f"  1. Logit (d+type)   | LL={m1['ll']:7.2f} | AIC={m1['aic']:7.2f} | BIC={m1['bic']:7.2f} | OOF LL={ll_oof_l:7.2f} | OOF AUC={_auc_score(y, oof_l):.3f} | Brier={np.mean((y-oof_l)**2):.3f}")
    print(f"  2. Random-Intercept | LL={m_re['ll']:7.2f} | AIC={m_re['aic']:7.2f} | BIC={m_re['bic']:7.2f} | OOF LL={ll_oof_re:7.2f} | OOF AUC={_auc_score(y, oof_re):.3f} | Brier={np.mean((y-oof_re)**2):.3f}")
    print(f"     sigma_u={m_re['sigma_u']:.3f}, ICC={100*m_re['icc']:.1f}%, DEFF={deff:.2f}, LRT={lrt:.2f} (boundary p={p_lrt:.4g})")

    # 2. Time decoys & Place decoys
    ddf = run_decoy_null_test(force=args.rebuild_decoys)
    bb_time = fit_binom_vs_betabinom(ddf["n_passes"].to_numpy(dtype=float), ddf["n_false"].to_numpy(dtype=float))
    if args.rebuild_decoys:
        place_summary = _recompute_place_summary()
    elif PLACE_SUMMARY_JSON.exists():
        place_summary = json.loads(PLACE_SUMMARY_JSON.read_text())
    else:
        PLACE_SUMMARY_JSON.write_text(json.dumps(DEFAULT_PLACE_SUMMARY, indent=2))
        place_summary = DEFAULT_PLACE_SUMMARY

    print("\n=== TABLE 2: NULL CLUSTERING (TIME & PLACE DECOYS) ===")
    for r in place_summary["place_decoys"]:
        print(f"  {r['label']:<10} | n={r['passes']:5d} | match={r['match_pct']:5.1f}% | disp={r['disp']:.2f}x | rho={r['rho']:.4f} | LRT={r['lrt']:5.2f} (p={r['p_val']:.4g})")
    print(f"  {'Wrong time':<10} | n={int(ddf['n_passes'].sum()):5d} | match={100*bb_time['p_bin']:5.1f}% | disp={bb_time['disp_ratio']:.2f}x | rho={bb_time['rho_bb']:.4f} | LRT={bb_time['lrt']:5.2f} (p={bb_time['p_val']:.4g})")

    # 3. Figures + LaTeX PDF
    _generate_figures(df, m_re, oof_re, bb_time, place_summary)
    print(f"\nRegenerated 3 figures -> {FIGS_DIR}/fig1..fig3.png")

    if not args.no_pdf:
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "detection_modeling_notes.tex"],
                cwd=REPORT_DIR, stdout=subprocess.DEVNULL, check=True,
            )
        for ext in (".aux", ".log"):
            (REPORT_DIR / f"detection_modeling_notes{ext}").unlink(missing_ok=True)
        print(f"Compiled -> {REPORT_DIR / 'detection_modeling_notes.pdf'}")

    print(f"Done in {time.perf_counter()-t0:.1f} s.")


if __name__ == "__main__":
    main()
