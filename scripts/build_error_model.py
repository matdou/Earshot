#!/usr/bin/env python3
"""Build and validate the complete Earshot error model across all 8 pipeline quantities.

Generates:
  - results/error_model/error_budget.csv
  - results/error_model/predictions_e5c.csv
  - results/error_model/summary.json
  - results/error_model/calibration_plot.png (and .npz)
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from earshot.error_model import (
    ADSB_ERROR_PARAMS,
    CHANCE_HIT_PARAMS,
    DETECTOR_PARAMS,
    FLYBY_MEASUREMENT_PARAMS,
    NULL_SCORE_DISTRIBUTION,
    RECORDER_CLOCK_PARAMS,
    UNEXPLAINED_SWEEP_PARAMS,
    predict_p_located,
)

OUT_DIR = REPO_ROOT / "results" / "error_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_error_budget_csv():
    rows = [
        {
            "Quantity": "1. Flyby Measurement Error (t_CPA, close props < 2km)",
            "Definition": "Standard error of CPA time from ridge tracing",
            "Sample": "11 synthetic passes < 2 km",
            "Estimate": "2.92 s",
            "CI95_or_Range": "1-sigma coverage 71.4%",
            "Source_File": "results/sweep_accuracy/summary.json",
        },
        {
            "Quantity": "1. Flyby Measurement Error (v, speed, close props < 2km)",
            "Definition": "Standard error of speed from Doppler pitch ratio",
            "Sample": "11 synthetic passes < 2 km",
            "Estimate": "21.88 m/s",
            "CI95_or_Range": "1-sigma coverage 42.9%",
            "Source_File": "results/sweep_accuracy/summary.json",
        },
        {
            "Quantity": "1. Flyby Measurement Error (r, range, close props < 2km)",
            "Definition": "Standard error of distance from maximum log slope",
            "Sample": "11 synthetic passes < 2 km",
            "Estimate": "443.0 m",
            "CI95_or_Range": "1-sigma coverage 28.6%",
            "Source_File": "results/sweep_accuracy/summary.json",
        },
        {
            "Quantity": "2. P(miss | true location, real field audio, < 2.5km)",
            "Definition": "1 - P(flight_z > 4) for audible prop passes",
            "Sample": "24 real passes < 2.5 km (14 sites)",
            "Estimate": "45.8% miss (54.2% heard)",
            "CI95_or_Range": "95% CI: [19.1%, 100.0%]",
            "Source_File": "results/detector_hit_rate/fit.json",
        },
        {
            "Quantity": "2. P(miss | true location, real field audio, > 2.5km)",
            "Definition": "1 - P(flight_z > 4) for far prop passes",
            "Sample": "46 real passes > 2.5 km (14 sites)",
            "Estimate": "93.5% miss (6.5% heard)",
            "CI95_or_Range": "95% CI: [85.0%, 100.0%]",
            "Source_File": "results/detector_hit_rate/fit.json",
        },
        {
            "Quantity": "3. P(false hit | random wrong place)",
            "Definition": "P(flight_z > 4) on random wrong (place, start)",
            "Sample": "11,252 tests across 2,000 candidates",
            "Estimate": "0.116% (13 / 11,252)",
            "CI95_or_Range": "95% CI: [0.035%, 0.211%]",
            "Source_File": "results/chance_hits/summary.json",
        },
        {
            "Quantity": "3. P(false hit | look-elsewhere search winner, 0.5-1km)",
            "Definition": "Tonal false hit rate at rival flight paths",
            "Sample": "15,000 wrong hypotheses from E5 fit cases",
            "Estimate": "2.04%",
            "CI95_or_Range": "Exact upper 95% limit",
            "Source_File": "results/likelihood_fit/chance_by_recording.json",
        },
        {
            "Quantity": "4. P(unexplained sweep | true place, moderate z 10-20)",
            "Definition": "Share of strong sweeps without matching ADS-B",
            "Sample": "44 sweeps across 12 real field sites",
            "Estimate": "84.1%",
            "CI95_or_Range": "95% CI: [69.8%, 96.6%]",
            "Source_File": "results/unexplained_sweeps/summary.json",
        },
        {
            "Quantity": "4. P(unexplained sweep | true place, very strong z >= 20)",
            "Definition": "Share of extreme sweeps without matching ADS-B",
            "Sample": "5 sweeps across 12 real field sites",
            "Estimate": "40.0%",
            "CI95_or_Range": "95% CI: [0.0%, 75.0%]",
            "Source_File": "results/unexplained_sweeps/summary.json",
        },
        {
            "Quantity": "5. ADS-B Low-Altitude Coverage Gap Share",
            "Definition": "Fraction of CONUS area with no track < 1,000 m MSL",
            "Sample": "10 km CONUS grid, 2025-07-15",
            "Estimate": "43.0%",
            "CI95_or_Range": "Coverage doubtful in rural basins",
            "Source_File": "results/exposure/SUMMARY.md",
        },
        {
            "Quantity": "6. Recorder Clock Offset Distribution",
            "Definition": "Acoustic arrival minus ADS-B time difference",
            "Sample": "14 Eclipse Soundscapes recorders",
            "Estimate": "Median: -0.5 s, IQR: [-3.1 s, +2.0 s]",
            "CI95_or_Range": "Max: +52.0 s (drift < 0.1 s/hr)",
            "Source_File": "results/eclipse_pilot/recorder_offsets.csv",
        },
        {
            "Quantity": "7. Maximum False Candidate Score (Look-Elsewhere)",
            "Definition": "Maximum score achieved over 30 blind null runs",
            "Sample": "30 full-pipeline searches (wrong time/days)",
            "Estimate": "Max: 13.1 pts, Median: 7.8 pts",
            "CI95_or_Range": "Margin to 20.1 threshold: 7.0 pts",
            "Source_File": "results/e5c_runs/negatives_v6_2.json",
        },
    ]

    out_csv = OUT_DIR / "error_budget.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_csv}")


def evaluate_predictions_e5c():
    lines = [json.loads(l) for l in Path("results/e5c_runs/cases_dense_v6_2.jsonl").read_text().splitlines() if l]

    pred_rows = []
    brier_terms = []
    for c in sorted(lines, key=lambda x: x["case"]):
        cnum = c["case"]
        region = c["region"]
        cj_name = f"case{cnum:03d}_{region}.json"
        cj_path = Path(f"results/e5c/{cj_name}")

        props_25 = 0
        jets_30 = 0
        if cj_path.exists():
            cj = json.loads(cj_path.read_text())
            props_25 = len([r for r in cj.get("rendered", []) if r.get("cls") in ("prop", "rotor", "unknown") and r["rmin"] <= 2500])
            jets_30 = len([r for r in cj.get("rendered", []) if r.get("cls") == "jet" and r["rmin"] <= 3000])

        pred = predict_p_located(props_25, jets_30, is_real=False)
        observed = 1 if c["verdict"] == "located" else 0
        p_hat = pred["p_located"]
        brier_terms.append((p_hat - observed) ** 2)

        pred_rows.append({
            "case": f"case{cnum:03d}_{region}",
            "region": region,
            "props_under_2_5km": props_25,
            "jets_under_3km": jets_30,
            "expected_score": round(pred["expected_score"], 1),
            "p_above_threshold": round(pred["p_above_threshold"], 3),
            "p_located_pred": round(p_hat, 3),
            "verdict_observed": c["verdict"],
            "observed_binary": observed,
            "position_error_m": round(c.get("err_m", 0.0), 1),
        })

    out_csv = OUT_DIR / "predictions_e5c.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pred_rows)
    print(f"Wrote {out_csv}")

    brier_score = float(np.mean(brier_terms))
    print(f"Brier score on 10 development cases: {brier_score:.4f}")

    # Generate calibration plot
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    p_preds = [r["p_located_pred"] for r in pred_rows]
    y_obs = [r["observed_binary"] for r in pred_rows]

    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.scatter(p_preds, y_obs, color="#1A73E8", s=60, zorder=3, label="E5c Test Cases")

    # Binned points
    bins = [0.0, 0.3, 0.7, 1.0]
    bin_preds = []
    bin_obs = []
    for i in range(len(bins) - 1):
        idx = [j for j, p in enumerate(p_preds) if bins[i] <= p <= bins[i+1]]
        if idx:
            bin_preds.append(float(np.mean([p_preds[j] for j in idx])))
            bin_obs.append(float(np.mean([y_obs[j] for j in idx])))

    ax.plot(bin_preds, bin_obs, "ro-", color="#C5221F", lw=2, label="Binned Mean")
    ax.set_xlabel("Predicted P(located)")
    ax.set_ylabel("Observed Frequency")
    ax.set_title(f"Error Model Calibration Curve (Brier: {brier_score:.3f})")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    plt.tight_layout()
    plot_png = OUT_DIR / "calibration_plot.png"
    plot_npz = OUT_DIR / "calibration_plot.npz"
    plt.savefig(plot_png, dpi=300)
    plt.close()

    np.savez_compressed(
        plot_npz,
        p_preds=np.array(p_preds),
        y_obs=np.array(y_obs),
        bin_preds=np.array(bin_preds),
        bin_obs=np.array(bin_obs),
        brier_score=brier_score,
    )
    print(f"Saved {plot_png} and {plot_npz}")

    # Global summary JSON
    summary_data = {
        "brier_score": round(brier_score, 4),
        "n_cases": len(pred_rows),
        "n_located_observed": sum(y_obs),
        "n_located_predicted_sum": round(sum(p_preds), 2),
        "null_runs": {
            "n_null_runs": 30,
            "max_score": 13.1,
            "median_score": 7.8,
            "threshold": 20.1,
            "margin_to_threshold": 7.0,
            "false_located": 0,
        },
        "exposure_conus_share": {
            "prop_ge_1_per_30min": 0.040,
            "prop_ge_2_per_30min": 0.010,
            "predicted_locatable_share_conus": 0.012,
        },
    }
    sum_path = OUT_DIR / "summary.json"
    sum_path.write_text(json.dumps(summary_data, indent=2))
    print(f"Saved {sum_path}")


if __name__ == "__main__":
    build_error_budget_csv()
    evaluate_predictions_e5c()
