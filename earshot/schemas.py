"""Result file schemas and validation for Earshot pipeline outputs.

Pure Python schema validator (no external dependencies) covering:
  - tbd.json (full search result and verdict)
  - cases.jsonl (batch case summary lines)
  - negatives_*.json (null run results)
  - benchmark_*.json (accuracy and performance benchmarks)
  - timings.json (checkpoint stage timings from StageCache)
  - explain.json and *_plot.npz (visual explanation numbers and plot arrays)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union


class SchemaValidationError(Exception):
    """Raised when a result file does not conform to its expected schema."""
    pass


def _check_type(val: Any, expected_types: Tuple[type, ...], field_name: str) -> List[str]:
    """Helper to check if val matches one of expected types (handling None/float/int)."""
    if not isinstance(val, expected_types):
        type_names = "/".join(t.__name__ for t in expected_types)
        return [f"Field '{field_name}' expected {type_names}, got {type(val).__name__} ({val!r})"]
    return []


def validate_timings(data: Any) -> List[str]:
    """Validate timings.json written by StageCache in earshot/runtime.py."""
    errors = []
    if not isinstance(data, dict):
        return ["Root of timings.json must be a dict"]
    if "elapsed_seconds" not in data:
        errors.append("Missing required field 'elapsed_seconds'")
    elif not isinstance(data["elapsed_seconds"], (int, float)):
        errors.append(f"'elapsed_seconds' must be float, got {type(data['elapsed_seconds']).__name__}")

    if "stages" not in data:
        errors.append("Missing required field 'stages'")
    elif not isinstance(data["stages"], list):
        errors.append(f"'stages' must be a list, got {type(data['stages']).__name__}")
    else:
        for idx, stage in enumerate(data["stages"]):
            if not isinstance(stage, dict):
                errors.append(f"Stage[{idx}] must be a dict")
                continue
            for req in ("stage", "seconds", "status"):
                if req not in stage:
                    errors.append(f"Stage[{idx}] missing '{req}'")
            if "status" in stage and stage["status"] not in ("done", "cached", "failed"):
                errors.append(f"Stage[{idx}] invalid status '{stage['status']}'")
            if "seconds" in stage and not isinstance(stage["seconds"], (int, float)):
                errors.append(f"Stage[{idx}] 'seconds' must be float, got {type(stage['seconds']).__name__}")
    return errors


def validate_candidate(cand: Any, path: str = "candidate") -> List[str]:
    """Validate a candidate dictionary (such as 'best' or elements of 'all' in tbd.json)."""
    errors = []
    if not isinstance(cand, dict):
        return [f"{path} must be a dict, got {type(cand).__name__}"]

    required_fields = ("score", "lat", "lon", "start")
    for req in required_fields:
        if req not in cand:
            errors.append(f"{path} missing required field '{req}'")
        elif not isinstance(cand[req], (int, float)):
            errors.append(f"{path}['{req}'] must be numeric, got {type(cand[req]).__name__}")

    # Modern fields (v5+)
    if "refined" in cand and not isinstance(cand["refined"], bool):
        errors.append(f"{path}['refined'] must be bool, got {type(cand['refined']).__name__}")
    if "found" in cand and not isinstance(cand["found"], list):
        errors.append(f"{path}['found'] must be list, got {type(cand['found']).__name__}")
    if "missed" in cand and not isinstance(cand["missed"], int):
        errors.append(f"{path}['missed'] must be int, got {type(cand['missed']).__name__}")

    # Optional truth errors
    for opt in ("err_m", "start_err_s"):
        if opt in cand and cand[opt] is not None and not isinstance(cand[opt], (int, float)):
            errors.append(f"{path}['{opt}'] must be numeric or None, got {type(cand[opt]).__name__}")

    return errors


def validate_tbd(data: Any) -> Tuple[str, List[str]]:
    """Validate tbd.json written by earshot/locate.py or scripts/tbd_search.py.

    Returns (version_name, error_list).
    """
    errors = []
    if not isinstance(data, dict):
        return "invalid", ["Root of tbd.json must be a dict"]

    common_reqs = ("best", "verdict", "p_value", "margin", "runtime_s")
    for req in common_reqs:
        if req not in data:
            errors.append(f"Missing required field '{req}'")

    if "verdict" in data and not isinstance(data["verdict"], str):
        errors.append(f"'verdict' must be str, got {type(data['verdict']).__name__}")

    if "best" in data:
        errors.extend(validate_candidate(data["best"], path="best"))

    if "all" in data:
        if not isinstance(data["all"], list):
            errors.append(f"'all' must be a list, got {type(data['all']).__name__}")
        else:
            for idx, c in enumerate(data["all"][:10]):  # check sample
                errors.extend(validate_candidate(c, path=f"all[{idx}]"))

    # Determine version:
    # Modern (v6+ union bound): has n_hypotheses, p_strict, threshold, p_chance
    # Legacy (v1-v4): has tail_rate, lacks n_hypotheses
    if "n_hypotheses" in data:
        version = "v6_bound"
        for req in ("threshold", "n_hypotheses", "p_chance"):
            if req not in data:
                errors.append(f"Modern tbd.json missing '{req}'")
        if "p_chance" in data and isinstance(data["p_chance"], dict):
            if "table" not in data["p_chance"]:
                errors.append("p_chance missing 'table'")
    elif "tail_rate" in data:
        version = "legacy_tail"
    else:
        version = "intermediate"

    return version, errors


def validate_cases_line(row: Any, idx: int = 0) -> Tuple[str, List[str]]:
    """Validate a single parsed JSON line from a cases.jsonl or trials.jsonl file."""
    errors = []
    if not isinstance(row, dict):
        return "invalid", [f"Line {idx} must be a JSON object"]

    # Two main kinds of cases lines (plus historical trial lines):
    # 1. Pipeline result line: has verdict, p, err_m, start_err_s
    # 2. Case definitions / render manifest: has date, season, props_within_2_5km
    # 3. Experiment trial line (trials.jsonl): has status, L, half_km, T0
    if "verdict" in row:
        kind = "eval_result"
        if "case" not in row:
            errors.append(f"Line {idx} missing 'case'")
        for req in ("region", "lat", "lon", "start", "verdict", "p"):
            if req not in row:
                errors.append(f"Line {idx} missing '{req}'")
        for num in ("lat", "lon", "start", "p"):
            if num in row and not isinstance(row[num], (int, float)):
                errors.append(f"Line {idx}['{num}'] must be numeric")
        for opt in ("err_m", "start_err_s"):
            if opt in row and row[opt] is not None and not isinstance(row[opt], (int, float)):
                errors.append(f"Line {idx}['{opt}'] must be numeric or None")
    elif "props_within_2_5km" in row or "date" in row:
        kind = "render_manifest"
        if "case" not in row:
            errors.append(f"Line {idx} missing 'case'")
        for req in ("region", "lat", "lon", "start", "n_tonal", "n_jets"):
            if req not in row:
                errors.append(f"Line {idx} missing '{req}'")
    elif "status" in row and "half_km" in row:
        kind = "trial_result"
        for req in ("region", "status", "half_km"):
            if req not in row:
                errors.append(f"Line {idx} missing '{req}'")
    else:
        kind = "unknown"
        errors.append(f"Line {idx} does not match known cases schema")

    return kind, errors


def validate_negatives(data: Any) -> Tuple[str, List[str]]:
    """Validate negatives_*.json written by scripts/negatives.py."""
    errors = []
    if not isinstance(data, list):
        return "invalid", ["negatives JSON must be a list of job results"]

    if len(data) == 0:
        return "empty", []

    first = data[0]
    if not isinstance(first, dict):
        return "invalid", ["negatives entries must be dicts"]

    # Check version:
    # v3+: has 'best', 'timings'
    # v1/v2: only has 'name', 'best_score', 'margin', 'p', 'verdict'
    if "best" in first:
        version = "v3_full"
        req_fields = ("name", "verdict", "p", "margin", "best_score", "best")
    else:
        version = "v1_scores_only"
        req_fields = ("name", "verdict", "p", "margin", "best_score")

    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            errors.append(f"Entry[{idx}] must be a dict")
            continue
        # Check for recorded error run
        if entry.get("verdict") == "error":
            if "name" not in entry:
                errors.append(f"Entry[{idx}] missing 'name'")
            continue

        for req in req_fields:
            if req not in entry:
                errors.append(f"Entry[{idx}] missing '{req}'")
        if "best_score" in entry and not isinstance(entry["best_score"], (int, float)):
            errors.append(f"Entry[{idx}]['best_score'] must be numeric")
        if "best" in entry and isinstance(entry["best"], dict):
            errors.extend(validate_candidate(entry["best"], path=f"entry[{idx}]['best']"))

    return version, errors


def validate_benchmark(data: Any) -> Tuple[str, List[str]]:
    """Validate benchmark_*.json output."""
    errors = []
    if not isinstance(data, (dict, list)):
        return "invalid", ["benchmark JSON must be a list or dict"]

    if isinstance(data, list):
        version = "case_benchmark_list"
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                errors.append(f"Benchmark[{idx}] must be dict")
    else:
        version = "benchmark_summary_dict"

    return version, errors


def validate_explain(data: Any) -> List[str]:
    """Validate explain.json written by scripts/explain.py."""
    errors = []
    if not isinstance(data, dict):
        return ["Root of explain.json must be a dict"]

    for req in ("points", "strong_sweeps"):
        if req not in data:
            errors.append(f"Missing required field '{req}'")

    if "points" in data:
        if not isinstance(data["points"], list):
            errors.append("'points' must be a list")
        else:
            for idx, pt in enumerate(data["points"]):
                if not isinstance(pt, dict):
                    errors.append(f"Point[{idx}] must be a dict")
                    continue
                for req in ("name", "lat", "lon", "start", "score", "terms", "unexplained"):
                    if req not in pt:
                        errors.append(f"Point[{idx}] missing '{req}'")
                if "terms" in pt and isinstance(pt["terms"], list):
                    for tidx, tm in enumerate(pt["terms"][:5]):
                        if not isinstance(tm, dict):
                            errors.append(f"Point[{idx}] term[{tidx}] must be dict")
                        elif "kind" not in tm or "heard" not in tm or "points" not in tm:
                            errors.append(f"Point[{idx}] term[{tidx}] missing kind/heard/points")

    if "strong_sweeps" in data:
        if not isinstance(data["strong_sweeps"], list):
            errors.append("'strong_sweeps' must be a list")
        else:
            for idx, sw in enumerate(data["strong_sweeps"]):
                if not isinstance(sw, (list, tuple)) or len(sw) != 2:
                    errors.append(f"Sweep[{idx}] must be [time, z] pair")

    return errors


def validate_plot_npz(npz_data: Any) -> Tuple[str, List[str]]:
    """Validate explain_plot.npz or simulate_plot.npz."""
    errors = []
    # Two main types of plot NPZs in the pipeline:
    # 1. explain_plot (scripts/explain.py): spec_f, spec_t, spec_db, meta
    # 2. simulate_plot (scripts/simulate_compare.py): f, t, x0, x1, x2, meta
    if "spec_db" in npz_data:
        version = "explain_plot"
        for req in ("meta", "spec_f", "spec_t", "spec_db"):
            if req not in npz_data:
                errors.append(f"Missing plot array '{req}'")
        if "spec_db" in npz_data and "spec_f" in npz_data and "spec_t" in npz_data:
            db = npz_data["spec_db"]
            f = npz_data["spec_f"]
            t = npz_data["spec_t"]
            if db.shape != (len(f), len(t)):
                errors.append(f"spec_db shape {db.shape} mismatch with (len(f), len(t)) = ({len(f)}, {len(t)})")
    elif "x0" in npz_data:
        version = "simulate_plot"
        for req in ("meta", "f", "t", "x0", "x1", "x2"):
            if req not in npz_data:
                errors.append(f"Missing simulate plot array '{req}'")
    else:
        version = "unknown_plot"
        errors.append("NPZ file does not have recognized plot keys (expected 'spec_db' or 'x0')")

    return version, errors


def validate_explain_plot(npz_data: Any) -> List[str]:
    """Validate explain_plot.npz (legacy alias)."""
    _, errs = validate_plot_npz(npz_data)
    return errs


def validate_file(path: Union[str, Path]) -> Dict[str, Any]:
    """Convenience function to inspect and validate any results file by path."""
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "file_type": "missing", "version": "none", "errors": [f"File not found: {p}"]}

    name = p.name
    try:
        if name == "timings.json":
            data = json.loads(p.read_text())
            errs = validate_timings(data)
            return {"valid": len(errs) == 0, "file_type": "timings.json", "version": "v1", "errors": errs}

        elif name == "tbd.json":
            data = json.loads(p.read_text())
            ver, errs = validate_tbd(data)
            return {"valid": len(errs) == 0, "file_type": "tbd.json", "version": ver, "errors": errs}

        elif name.endswith(".jsonl"):
            lines = [json.loads(l) for l in p.read_text().strip().split("\n") if l]
            all_errs = []
            ver = "unknown"
            for i, line in enumerate(lines):
                ver, errs = validate_cases_line(line, idx=i)
                all_errs.extend(errs)
            return {"valid": len(all_errs) == 0, "file_type": "cases.jsonl", "version": ver, "errors": all_errs}

        elif name.startswith("negatives") and name.endswith(".json"):
            data = json.loads(p.read_text())
            ver, errs = validate_negatives(data)
            return {"valid": len(errs) == 0, "file_type": "negatives.json", "version": ver, "errors": errs}

        elif name.startswith("benchmark") and name.endswith(".json"):
            data = json.loads(p.read_text())
            ver, errs = validate_benchmark(data)
            return {"valid": len(errs) == 0, "file_type": "benchmark.json", "version": ver, "errors": errs}

        elif "explain" in name and name.endswith(".json"):
            data = json.loads(p.read_text())
            errs = validate_explain(data)
            return {"valid": len(errs) == 0, "file_type": "explain.json", "version": "v1", "errors": errs}

        elif name.endswith("_plot.npz"):
            import numpy as np
            npz = np.load(p, allow_pickle=True)
            ver, errs = validate_plot_npz(npz)
            return {"valid": len(errs) == 0, "file_type": f"{ver}.npz", "version": ver, "errors": errs}

        else:
            return {"valid": True, "file_type": "unrecognized", "version": "unknown", "errors": []}
    except Exception as e:
        return {"valid": False, "file_type": "error", "version": "corrupt", "errors": [str(e)]}
