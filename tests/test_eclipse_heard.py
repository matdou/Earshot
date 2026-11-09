"""Tests for T5: Eclipse Soundscapes P(heard | distance) logistic regression (scripts/eclipse_heard.py).

Verifies that all deliverables exist, that scripts/eclipse_heard.py reproduces the committed
heard_summary.json from passes.csv, and that every bin count, regression coefficient, and
per-site clock offset recomputed from passes.csv / recorder_offsets.csv appears in heard_SUMMARY.md.
"""
import json


def _rounded(x, nd=9):
    if isinstance(x, float):
        return "nan" if x != x else round(x, nd)  # NaN != NaN
    if isinstance(x, dict):
        return {k: _rounded(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_rounded(v, nd) for v in x]
    return x
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_eclipse_heard_help():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "eclipse_heard.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "How often is a flyby heard, by distance?" in " ".join(res.stdout.split())


def test_eclipse_heard_rebuild_and_summary_matches_csv(tmp_path):
    pilot_dir = ROOT / "results" / "eclipse_pilot"
    passes_csv = pilot_dir / "passes.csv"
    rec_off_csv = pilot_dir / "recorder_offsets.csv"
    summary_json = pilot_dir / "heard_summary.json"
    summary_md = pilot_dir / "heard_SUMMARY.md"
    plot_png = pilot_dir / "heard_vs_distance.png"

    for p in (passes_csv, rec_off_csv, summary_json, summary_md, plot_png):
        assert p.is_file(), f"Missing deliverable {p}"

    df = pd.read_csv(passes_csv)
    df_rec = pd.read_csv(rec_off_csv)
    md_text = summary_md.read_text().replace("\\%", "%")

    assert len(df) >= 100
    assert df["site"].nunique() == 14
    assert len(df_rec) == 14
    required_cols = {
        "site", "hex", "type", "class", "slant_range_m",
        "alt_m", "background", "heard", "source", "offset_s", "f0_hz", "recorder_offset_s",
    }
    assert required_cols.issubset(set(df.columns))
    assert set(df["source"].unique()).issubset({"spectrogram", "adsb_only"})
    heard = df.dropna(subset=["offset_s"])
    assert float((heard["offset_s"] - heard["recorder_offset_s"]).abs().max()) <= 25.0

    # 1. Recompute distance-bin counts directly from passes.csv and check against heard_SUMMARY.md
    bins = [(0, 1500), (1500, 2500), (2500, 3500), (3500, 5000), (5000, 8000)]
    for lo, hi in bins:
        sub = df[(df["slant_range_m"] >= lo) & (df["slant_range_m"] < hi if hi < 8000 else df["slant_range_m"] <= hi)]
        p = sub[sub["class"] != "jet"]
        j = sub[sub["class"] == "jet"]
        assert f"{int(p['heard'].sum())} / {len(p)}" in md_text
        assert f"{int(j['heard'].sum())} / {len(j)}" in md_text
        assert f"{int(sub['heard'].sum())} / {len(sub)}" in md_text

    props = df[df["class"] != "jet"]
    jets = df[df["class"] == "jet"]
    assert f"{int(props['heard'].sum())} / {len(props)}" in md_text
    assert f"{int(jets['heard'].sum())} / {len(jets)}" in md_text
    assert f"{int(df['heard'].sum())} / {len(df)}" in md_text

    # 2. Recompute per-site clock offsets from recorder_offsets.csv and passes.csv and check heard_SUMMARY.md
    for _, r in df_rec.iterrows():
        assert r["site"] in md_text
        assert f"{r['recorder_offset_s']:.1f}" in md_text

    # 3. Verify script rebuilds exact summary JSON and matches heard_SUMMARY.md
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eclipse_heard.py"),
            "--passes-csv", str(passes_csv),
            "--out-dir", str(tmp_path),
            "--n-boot", "1000",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout)
    committed = json.loads(summary_json.read_text())
    assert _rounded(out) == _rounded(committed)  # last-digit float differences between machines are not errors
    assert f"{out['r50_prop_km']:.2f}" in md_text
    assert f"{out['beta_full']['log_r_km']:.3f}" in md_text
    assert f"{out['step_replacements']['prop_lt_2500m']:.3f}" in md_text
    assert f"{out['step_replacements']['prop_ge_2500m']:.3f}" in md_text
    assert (tmp_path / "heard_vs_distance.png").is_file()
