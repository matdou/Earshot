"""T17: One-command case report.

Generates a standalone comprehensive report in results/reports/<case_name>.md (+ figures):
- Verdict, p-value, margin, tail rate, position and start time error
- Top candidates score table
- Shortlist rank of the true area (or null notice for negative runs)
- Explain figure and per-flight evidence breakdown (scripts/explain.py)
- Simulate-and-compare acoustic spectrogram reconstruction (scripts/simulate_compare.py)
- Execution timings breakdown (timings.json)

Works for:
1. Synthetic and real cases with ground truth (e.g., results/e5c/case005_denver).
2. Calibration / negative runs without ground truth (e.g., results/negatives/synth_day0712_case005_denver),
   comparing the winning candidate with the runner-up.

Usage:
  python scripts/case_report.py results/e5c/case005_denver
  python scripts/case_report.py results/negatives/synth_day0712_case005_denver [--out-dir results/reports]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)

# First-pass coarse curve shortlist baseline ranks from docs/data_science.md Section 3.6
BASELINE_SHORTLIST_RANKS = {
    "chicago": 0,
    "wichita": 0,
    "wichita_ks": 0,
    "centre_island": 3,
    "centre_island_ny": 3,
    "phoenix": 5,
    "dallas": 7,
    "los_angeles": 44,
    "seattle": 106,
    "ames": 205,
    "ames_ia": 205,
    "atlanta": 251,
    "denver": 2011,
}


def resolve_case_inputs(case_input: str) -> dict:
    """Resolve directory structure, tbd.json, timings.json, spec.npz, loud.npz, day parquet, and truth."""
    p = Path(case_input).resolve()
    if p.suffix == ".json" and p.is_file():
        # Passed case JSON directly
        case_dir = p.parent / p.stem
        case_name = p.stem
    elif p.is_dir():
        case_dir = p
        case_name = p.name
    else:
        case_dir = p
        case_name = p.name

    # 1. tbd.json and timings.json
    tbd_path = None
    timings_path = None
    for cand_tbd in [case_dir / "tbd" / "tbd.json", case_dir / "tbd.json"]:
        if cand_tbd.exists():
            tbd_path = cand_tbd
            break
    for cand_tim in [case_dir / "tbd" / "timings.json", case_dir / "timings.json"]:
        if cand_tim.exists():
            timings_path = cand_tim
            break

    if not tbd_path:
        raise FileNotFoundError(f"Could not find tbd.json in {case_dir} or {case_dir}/tbd")

    with open(tbd_path) as f:
        tbd_data = json.load(f)

    timings_data = {}
    if timings_path and timings_path.exists():
        with open(timings_path) as f:
            timings_data = json.load(f)

    # 2. Check for ground truth
    truth_path = None
    truth_data = None
    for cand_truth in [
        case_dir.parent / f"{case_dir.name}.json",
        case_dir / f"{case_dir.name}.json",
        case_dir / "truth.json",
    ]:
        if cand_truth.exists():
            truth_path = cand_truth
            with open(cand_truth) as f:
                truth_data = json.load(f)
            break

    # 3. Locate Spectrogram and Loudness
    spec_path = None
    loud_path = None
    if (case_dir / "spec.npz").exists():
        spec_path = case_dir / "spec.npz"
        loud_path = case_dir / "loudness.npz"
    else:
        # Check if this is a negative run referencing a synthetic case
        match_case = re.search(r"case\d{3}_[a-z_]+", case_name)
        if match_case:
            base_ref = match_case.group(0)
            ref_dir = Path("results/e5c") / base_ref
            if (ref_dir / "spec.npz").exists():
                spec_path = ref_dir / "spec.npz"
                loud_path = ref_dir / "loudness.npz"
        elif "noair_" in case_name or "no_aircraft_" in case_name:
            reg = case_name.replace("no_aircraft_", "").replace("noair_", "")
            ref_dir = Path("results/negatives") / f"noair_{reg}"
            if (ref_dir / "spec.npz").exists():
                spec_path = ref_dir / "spec.npz"
                loud_path = ref_dir / "loudness.npz"
        elif "wrong_time" in case_name or "wrong_region" in case_name:
            ref_spec = Path("results/centre_island/audit/spec_low.npz")
            ref_loud = Path("results/centre_island/loudness.npz")
            if ref_spec.exists():
                spec_path = ref_spec
                loud_path = ref_loud

    if not spec_path or not spec_path.exists():
        raise FileNotFoundError(f"Could not locate spec.npz for {case_dir}")

    # 4. Locate day ADS-B parquet
    day_parquet = Path("data/adsb_20250715_conus_low.parquet")
    if "day0712" in case_name:
        day_parquet = Path("data/adsb_20250712_conus_low.parquet")
    elif "day0115" in case_name:
        day_parquet = Path("data/adsb_20250115_conus_low.parquet")
    elif not case_name.startswith("synth_") and ("wrong_time_" in case_name or "wrong_region_" in case_name or ("centre_island" in case_name and not truth_data)):
        day_parquet = Path("data/adsb_20260908_nyc.parquet")

    return {
        "case_name": case_name,
        "case_dir": case_dir,
        "tbd_path": tbd_path,
        "tbd": tbd_data,
        "timings_path": timings_path,
        "timings": timings_data,
        "truth_path": truth_path,
        "truth": truth_data,
        "spec_path": spec_path,
        "loud_path": loud_path,
        "day_parquet": day_parquet,
        "is_negative": truth_data is None,
    }


def generate_explain_artifacts(case_info: dict, out_prefix: str) -> dict:
    """Run scripts/explain.py and return the parsed JSON result."""
    out_json = f"{out_prefix}.json"
    cmd = [
        sys.executable,
        f"{HERE}/explain.py",
        str(case_info["spec_path"]),
        str(case_info["loud_path"]),
        str(case_info["day_parquet"]),
        "--out",
        out_prefix,
    ]

    tbd = case_info["tbd"]
    winner = tbd["best"]

    if not case_info["is_negative"]:
        truth = case_info["truth"]
        cmd += [
            "--center",
            str(truth["lat"]),
            str(truth["lon"]),
            "--point",
            "truth",
            str(truth["lat"]),
            str(truth["lon"]),
            str(truth["start"]),
            "--point",
            "winner",
            str(winner["lat"]),
            str(winner["lon"]),
            str(winner["start"]),
        ]
    else:
        all_cands = tbd.get("all", [])
        runner_up = all_cands[1] if len(all_cands) > 1 else winner
        cmd += [
            "--center",
            str(winner["lat"]),
            str(winner["lon"]),
            "--point",
            "winner",
            str(winner["lat"]),
            str(winner["lon"]),
            str(winner["start"]),
            "--point",
            "runner_up",
            str(runner_up["lat"]),
            str(runner_up["lon"]),
            str(runner_up["start"]),
        ]

    print(f"Running explain.py: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    with open(out_json) as f:
        return json.load(f)


def generate_simulate_artifacts(case_info: dict, out_prefix: str, seed: int | None = None, run_version: str = "v4") -> dict:
    """Run scripts/simulate_compare.py and return the parsed JSON result."""
    out_json = f"{out_prefix}.json"
    cmd = [
        sys.executable,
        f"{HERE}/simulate_compare.py",
        str(case_info["spec_path"]),
        str(case_info["day_parquet"]),
        "--out",
        out_prefix,
    ]
    if seed is not None:
        cmd += ["--seed", str(seed)]

    tbd = case_info["tbd"]
    winner = tbd["best"]

    if not case_info["is_negative"]:
        truth = case_info["truth"]
        cmd += [
            "--point",
            "truth",
            str(truth["lat"]),
            str(truth["lon"]),
            str(truth["start"]),
            "--point",
            f"answer_{run_version}",
            str(winner["lat"]),
            str(winner["lon"]),
            str(winner["start"]),
        ]
    else:
        all_cands = tbd.get("all", [])
        runner_up = all_cands[1] if len(all_cands) > 1 else winner
        cmd += [
            "--point",
            "winner",
            str(winner["lat"]),
            str(winner["lon"]),
            str(winner["start"]),
            "--point",
            "runner_up",
            str(runner_up["lat"]),
            str(runner_up["lon"]),
            str(runner_up["start"]),
        ]

    print(f"Running simulate_compare.py: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    with open(out_json) as f:
        return json.load(f)


def build_markdown_report(
    case_info: dict,
    explain_data: dict,
    simulate_data: dict,
    out_md: str,
    explain_img: str,
    simulate_img: str,
    run_version: str = "v4",
):
    """Assemble and write the final report."""
    case_name = case_info["case_name"]
    tbd = case_info["tbd"]
    best = tbd["best"]
    timings = case_info["timings"]
    is_neg = case_info["is_negative"]
    truth = case_info.get("truth")

    # Shortlist rank
    shortlist_rank_str = "N/A (Null Calibration Run)"
    if not is_neg:
        reg_clean = case_name.replace("case", "").split("_", 1)[-1]
        for k, v in BASELINE_SHORTLIST_RANKS.items():
            if k in case_name or k == reg_clean:
                shortlist_rank_str = f"Rank {v} in first-pass shortlist"
                break
        # Also check rank in scored candidates
        all_cands = tbd.get("all", [])
        close_ranks = [i for i, c in enumerate(all_cands) if c.get("err_m", 999999) <= 3000]
        if close_ranks:
            shortlist_rank_str += f" (Rank {close_ranks[0]} among {len(all_cands)} refined candidates)"
        else:
            min_c = min(all_cands, key=lambda c: c.get("err_m", 999999))
            shortlist_rank_str += f" (Truth missed from top {len(all_cands)} scored; closest at {min_c.get('err_m', 0)/1000:.1f} km)"

    lines = [
        f"# Case Report: `{case_name}`",
        "",
        "## 1. Executive Summary and Verdict",
        f"- **Case Name**: `{case_name}`",
        f"- **Solver / Run Version**: `{run_version}`",
        f"- **Run Type**: {'Calibration / Negative Run (No Ground Truth)' if is_neg else 'Ground-Truth Search Evaluation'}",
        f"- **Verdict**: `{tbd.get('verdict', 'unknown')}`",
        f"- **P-Value**: `{tbd.get('p_value', 1.0):.4f}` (Margin: `{tbd.get('margin', 0.0):.2f}`, Tail Rate: `{tbd.get('tail_rate', 0.0):.4f}`)",
        f"- **Winning Score**: `{best.get('score', 0.0):.2f}` (Shortlist Proxy: `{best.get('proxy', 0.0):.2f}`)",
    ]

    if not is_neg and "err_m" in best:
        lines.extend([
            f"- **Position Error**: **{best['err_m']:.1f} m** ({best['err_m']/1000.0:.2f} km)",
            f"- **Start Time Error**: **{best.get('start_err_s', 0.0):+.1f} s**",
            f"- **True Location**: `({truth['lat']:.5f}, {truth['lon']:.5f})` at `{truth['start']:.1f}` UNIX",
        ])

    lines.extend([
        f"- **Winning Position**: `({best['lat']:.5f}, {best['lon']:.5f})` at `{best['start']:.1f}` UNIX",
        f"- **First-Pass Shortlist Rank**: {shortlist_rank_str}",
        "",
        "## 2. Top Scored Candidates",
        "",
        "| Rank | Score | Proxy | Lat | Lon | Start Time | Error (m) | Start Error (s) | Found Flights | Missed | Jets |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])

    for i, c in enumerate(tbd.get("all", [])[:10]):
        err_m_str = f"{c['err_m']:.0f}" if "err_m" in c and c["err_m"] is not None else "-"
        st_err_str = f"{c['start_err_s']:+.1f}" if "start_err_s" in c and c["start_err_s"] is not None else "-"
        found_str = f"{len(c.get('found', []))}"
        lines.append(
            f"| {i} | {c.get('score', 0.0):.2f} | {c.get('proxy', 0.0):.2f} | {c['lat']:.5f} | {c['lon']:.5f} | "
            f"{c['start']:.1f} | {err_m_str} | {st_err_str} | {found_str} | {c.get('missed', 0)} | {c.get('jets', '-')} |"
        )

    lines.extend([
        "",
        "## 3. Doppler Pitch and Per-Flight Evidence (`scripts/explain.py`)",
        "",
        f"![Explain Figure]({explain_img})",
        "",
    ])

    # Per-flight terms table
    for p in explain_data.get("points", []):
        pt_name = p.get("name", "candidate")
        lines.extend([
            f"### Flight Breakdown for `{pt_name}` (Score: {p.get('score', 0.0):.2f})",
            "",
            "| Kind | Type | Hex | Range (m) | Heard at (s) | z | Heard? | Score Points | Note |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for t_item in p.get("terms", []):
            h_str = "yes" if t_item.get("heard") else "no"
            lines.append(
                f"| {t_item.get('kind', '-')} | `{t_item.get('type') or '?'}` | `{t_item.get('hex', '-')}` | "
                f"{t_item.get('r', 0.0):.0f} | {t_item.get('heard_s', 0.0):.0f} | {t_item.get('z', 0.0):.1f} | "
                f"{h_str} | {t_item.get('points', 0.0):+.2f} | {t_item.get('note', '')} |"
            )
        unexplained = p.get("unexplained", [])
        n_sweeps = len(explain_data.get("strong_sweeps", []))
        lines.append(f"\n- **Unexplained Strong Sweeps**: {len(unexplained)} of {n_sweeps} total sweeps\n")

    lines.extend([
        "## 4. Acoustic Spectrogram Simulation & Compare (`scripts/simulate_compare.py`)",
        "",
        f"![Simulate Compare Figure]({simulate_img})",
        "",
        "| Point | Similarity | Recall | Precision | Tonal Aircraft | Jets | Props < 2.5 km |",
        "|---|---|---|---|---|---|---|",
    ])

    for pt in simulate_data.get("points", []):
        lines.append(
            f"| `{pt.get('name')}` | **{pt.get('similarity', 0.0):.3f}** | {pt.get('recall', 0.0):.2f} | "
            f"{pt.get('precision', 0.0):.2f} | {pt.get('n_tonal', 0)} | {pt.get('n_jets', 0)} | {pt.get('props_within_2_5km', 0)} |"
        )

    lines.extend([
        "",
        "## 5. Execution Timings and Search Diagnostics",
        "",
    ])

    if "stages" in timings:
        lines.extend([
            "| Stage | Runtime (s) | Status |",
            "|---|---|---|",
        ])
        cand_score_s = 0.0
        cand_score_cnt = 0
        local_search_s = 0.0
        local_search_cnt = 0
        for st in timings["stages"]:
            name = st.get("stage", "-")
            sec = st.get("seconds", 0.0)
            if name.startswith("score candidate") or name.startswith("refine candidate"):
                cand_score_s += sec
                cand_score_cnt += 1
            elif name.startswith("local search candidate") or name.startswith("local search "):
                local_search_s += sec
                local_search_cnt += 1
            else:
                lines.append(f"| {name} | {sec:.2f} s | `{st.get('status', 'done')}` |")
        if cand_score_cnt > 0:
            lines.append(f"| candidate evaluation / scoring ({cand_score_cnt} total) | {cand_score_s:.2f} s | `done` |")
        if local_search_cnt > 0:
            lines.append(f"| local search refinement ({local_search_cnt} total) | {local_search_s:.2f} s | `done` |")
        lines.append(f"\n- **Total Elapsed Runtime**: **{timings.get('elapsed_seconds', 0.0):.1f} s**")
    elif "timings" in tbd:
        tb_tim = tbd["timings"]
        lines.extend([
            f"- **Load & Shortlist Proxy**: {tb_tim.get('load_and_proxy', 0.0):.1f} s",
            f"- **Score Shortlist**: {tb_tim.get('score_shortlist', 0.0):.1f} s",
            f"- **Local Search Refinement**: {tb_tim.get('local_search', 0.0):.1f} s",
            f"- **Total Search Runtime**: **{tbd.get('runtime_s', 0.0):.1f} s**",
        ])

    lines.extend([
        "",
        "---",
        f"*Report generated by `scripts/case_report.py` for `{case_name}`.*",
    ])

    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote case report to {out_md}")


def main():
    parser = argparse.ArgumentParser(description="One-command case report generator (T17)")
    parser.add_argument("case", help="Path to case directory or json (e.g., results/e5c/case005_denver)")
    parser.add_argument("--out-dir", default="results/reports", help="Directory for output report and figures")
    parser.add_argument("--run-version", default=None, help="Run version label (e.g., v4, v5; default auto-detected)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for simulation (default: derived from case number)")
    parser.add_argument("--keep-figures", action="store_true", help="Keep generated PNGs and plot NPZs tracked by git")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    case_info = resolve_case_inputs(args.case)
    case_name = case_info["case_name"]

    # Detect run version if not specified
    run_version = args.run_version
    if not run_version:
        case_dir_str = str(case_info["case_dir"])
        if "v5" in case_dir_str or "v5" in case_name:
            run_version = "v5"
        elif "v4" in case_dir_str or "v4" in case_name:
            run_version = "v4"
        elif "results/e5c/" in case_dir_str:
            run_version = "v4 (baseline)"
        else:
            run_version = "evaluated"

    # Derive seed if not specified
    seed = args.seed
    if seed is None:
        match_seed = re.search(r"case(\d{3})", case_name)
        if match_seed:
            seed = int(match_seed.group(1))

    explain_prefix = os.path.join(args.out_dir, f"{case_name}_explain")
    simulate_prefix = os.path.join(args.out_dir, f"{case_name}_simulate")
    report_md = os.path.join(args.out_dir, f"{case_name}.md")

    explain_data = generate_explain_artifacts(case_info, explain_prefix)
    simulate_data = generate_simulate_artifacts(case_info, simulate_prefix, seed=seed, run_version=run_version)

    explain_img = f"{case_name}_explain.png"
    simulate_img = f"{case_name}_simulate.png"

    build_markdown_report(
        case_info=case_info,
        explain_data=explain_data,
        simulate_data=simulate_data,
        out_md=report_md,
        explain_img=explain_img,
        simulate_img=simulate_img,
        run_version=run_version,
    )


if __name__ == "__main__":
    main()
