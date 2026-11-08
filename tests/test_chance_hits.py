"""Tests for T8: Chance-hit independence and false-match dispersion at wrong candidates.

Enforces the strict session rules:
1. All artifacts exist and are non-empty (`candidates.csv`, `recordings.csv`,
   `k_distribution.csv`, `track_type_breakdown.csv`, `repeat_aircraft.csv`,
   `summary.json`, `SUMMARY.md`).
2. Recomputes every summary figure directly from the CSVs and verifies that
   `SUMMARY.md` contains the exact recomputed figures (so any made-up or stale
   number fails the test).
3. Verifies provenance labeling in `SUMMARY.md` (explicitly distinguishing
   automated `full_score` evaluation from human listening).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "chance_hits"


def _normalize_md(text: str) -> str:
    return text.replace("\\%", "%").replace("{,}", ",")


def test_chance_hits_files_and_candidate_integrity():
    """Verify all committed CSV/JSON/MD outputs exist and satisfy task constraints."""
    for fname in [
        "candidates.csv",
        "recordings.csv",
        "k_distribution.csv",
        "track_type_breakdown.csv",
        "repeat_aircraft.csv",
        "summary.json",
        "SUMMARY.md",
        "chance_hits.png",
    ]:
        fpath = OUT_DIR / fname
        assert fpath.exists(), f"Missing {fpath}"
        assert fpath.stat().st_size > 0, f"Empty {fpath}"

    cand_df = pd.read_csv(OUT_DIR / "candidates.csv")
    rec_df = pd.read_csv(OUT_DIR / "recordings.csv")

    assert len(rec_df) == 10
    assert len(cand_df) == 2000
    assert set(cand_df.groupby("case").size().values) == {200}

    # Every wrong candidate must be >= 5 km (5000 m) and >= 300 s from truth
    assert (cand_df["dist_truth_m"] >= 5000.0).all()
    assert (cand_df["time_err_s"].abs() >= 300.0).all()
    assert (cand_df["k_found"] <= cand_df["n_tested"]).all()


def test_summary_numbers_recomputed_from_csv():
    """Recompute all figures from CSVs and assert they appear in SUMMARY.md."""
    cand_df = pd.read_csv(OUT_DIR / "candidates.csv")
    rec_df = pd.read_csv(OUT_DIR / "recordings.csv")
    k_df = pd.read_csv(OUT_DIR / "k_distribution.csv")
    tt_df = pd.read_csv(OUT_DIR / "track_type_breakdown.csv")
    rep_df = pd.read_csv(OUT_DIR / "repeat_aircraft.csv")
    summary = json.loads((OUT_DIR / "summary.json").read_text())
    md_text = _normalize_md((OUT_DIR / "SUMMARY.md").read_text())

    # Provenance check: must explicitly state automated full_score and no human listening
    assert "automatically" in md_text.lower()
    assert "no human listening" in md_text.lower()
    assert "full_score" in md_text

    # 1. Total flight tests, chance hits, pooled p
    total_tests = int(cand_df["n_tested"].sum())
    total_hits = int(cand_df["k_found"].sum())
    pooled_p = round(total_hits / total_tests, 5)

    assert total_tests == int(rec_df["total_flight_tests"].sum()) == summary["total_flight_tests"]
    assert total_hits == int(rec_df["total_chance_hits"].sum()) == summary["total_chance_hits"]
    assert pooled_p == summary["pooled_p"]

    assert f"{total_tests:,}" in md_text or str(total_tests) in md_text
    assert str(total_hits) in md_text
    assert f"{pooled_p:.5f}" in md_text

    # 2. Per-recording recomputation from candidates.csv
    for _, row in rec_df.iterrows():
        case = row["case"]
        sub = cand_df[cand_df["case"] == case]
        n_sum = int(sub["n_tested"].sum())
        k_sum = int(sub["k_found"].sum())
        p_rec = round(k_sum / n_sum, 5)
        max_k = int(sub["k_found"].max())
        obs_var = round(float(np.var(sub["k_found"], ddof=1)), 4)

        assert n_sum == int(row["total_flight_tests"])
        assert k_sum == int(row["total_chance_hits"])
        assert p_rec == round(float(row["pooled_p"]), 5)
        assert max_k == int(row["max_k_found"])
        assert obs_var == round(float(row["obs_var_k"]), 4)

        # Assert every case's key figures appear in SUMMARY.md
        assert case in md_text
        assert str(n_sum) in md_text
        assert str(k_sum) in md_text
        assert str(row["pooled_p"]) in md_text
        assert str(row["var_ratio_k"]) in md_text

    # 3. Spread of recording p across the 10 recordings
    rec_ps = rec_df["pooled_p"].to_numpy(dtype=float)
    rec_p_min = round(float(np.min(rec_ps)), 5)
    rec_p_med = round(float(np.median(rec_ps)), 5)
    rec_p_q25 = round(float(np.percentile(rec_ps, 25)), 5)
    rec_p_q75 = round(float(np.percentile(rec_ps, 75)), 5)
    rec_p_max = round(float(np.max(rec_ps)), 5)
    rec_p_sd = round(float(np.std(rec_ps, ddof=1)), 5)

    assert rec_p_min == summary["recording_p_min"]
    assert rec_p_med == summary["recording_p_median"]
    assert [rec_p_q25, rec_p_q75] == summary["recording_p_iqr"]
    assert rec_p_max == summary["recording_p_max"]
    assert rec_p_sd == summary["recording_p_sd"]

    assert f"{rec_p_med:.5f}" in md_text
    assert f"{rec_p_q25:.5f}" in md_text
    assert f"{rec_p_q75:.5f}" in md_text
    assert f"{rec_p_min:.5f}" in md_text
    assert f"{rec_p_sd:.5f}" in md_text

    # 4. Recompute k_distribution.csv from candidates.csv and assert in SUMMARY.md
    n_all = cand_df["n_tested"].to_numpy(dtype=int)
    k_all = cand_df["k_found"].to_numpy(dtype=int)
    p_hat = total_hits / total_tests

    # Map each candidate to its recording's p_r
    rec_p_map = {
        r["case"]: float(r["pooled_p"])
        for _, r in rec_df.iterrows()
    }
    p_rec_all = np.array([rec_p_map[c] for c in cand_df["case"]], dtype=float)

    for _, k_row in k_df.iterrows():
        k_label = str(k_row["k"])
        obs_c = int(k_row["observed_candidates"])
        if k_label.startswith(">="):
            k_min = int(k_label[2:])
            recomp_obs = int(np.sum(k_all >= k_min))
            exp_pool = sum(
                float(1.0 - binom.cdf(k_min - 1, int(ni), p_hat)) for ni in n_all if ni >= k_min
            )
            exp_rec = sum(
                float(1.0 - binom.cdf(k_min - 1, int(ni), float(pr)))
                for ni, pr in zip(n_all, p_rec_all)
                if ni >= k_min
            )
        else:
            kv = int(k_label)
            recomp_obs = int(np.sum(k_all == kv))
            exp_pool = sum(
                (1.0 if kv == 0 else 0.0)
                if ni == 0
                else (float(binom.pmf(kv, int(ni), p_hat)) if ni >= kv else 0.0)
                for ni in n_all
            )
            exp_rec = sum(
                (1.0 if kv == 0 else 0.0)
                if ni == 0
                else (float(binom.pmf(kv, int(ni), float(pr))) if ni >= kv else 0.0)
                for ni, pr in zip(n_all, p_rec_all)
            )

        assert obs_c == recomp_obs
        assert round(exp_pool, 2) == round(float(k_row["expected_binomial_pooled_p"]), 2)
        assert round(exp_rec, 2) == round(float(k_row["expected_binomial_recording_p"]), 2)

        assert str(obs_c) in md_text
        assert str(k_row["expected_binomial_pooled_p"]) in md_text
        assert str(k_row["expected_binomial_recording_p"]) in md_text

    # 5. Track type breakdown recomputed from repeat_aircraft.csv
    assert int(rep_df["n_candidates_found"].sum()) == total_hits
    assert len(rep_df) == int(tt_df["n_distinct_aircraft"].sum())

    for _, tt_row in tt_df.iterrows():
        tt = tt_row["track_type"]
        sub_rep = rep_df[rep_df["track_type"] == tt]
        n_ac = len(sub_rep)
        tot_w = int(sub_rep["n_candidates_found"].sum())
        max_w = int(sub_rep["n_candidates_found"].max())
        mean_w = tot_w / n_ac

        assert n_ac == int(tt_row["n_distinct_aircraft"])
        assert tot_w == int(tt_row["total_wrong_hits"])
        assert max_w == int(tt_row["max_hits_single_aircraft"])
        assert np.isclose(mean_w, float(tt_row["mean_hits_per_aircraft"]))

        assert tt in md_text
        assert str(n_ac) in md_text
        assert str(tot_w) in md_text
        assert f"{mean_w:.2f}" in md_text

    # 6. Top 5 repeat aircraft hexes and hit counts appear in SUMMARY.md
    for _, ac_row in rep_df.head(5).iterrows():
        assert str(ac_row["hex"]) in md_text
        assert str(int(ac_row["n_candidates_found"])) in md_text
