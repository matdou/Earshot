"""Smoke test: the search and benchmark scripts import and expose the names they share."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.path.join(str(ROOT), "scripts"))

LEGACY_SCRIPTS = (
    "blind_time_search.py",
    "run_pipeline.py",
    "run_events.py",
    "locate_recording.py",
    "rescore_candidates.py",
    "rescore_negative.py",
    "rescore_nuisance.py",
    "score_candidates_full.py",
    "smoke_search.py",
)


def test_tbd_search_names():
    import tbd_search
    for name in ("N_SHORT", "N_REFINE", "full_score", "local_search", "refine", "shortlist", "curve_map", "cpa_rows"):
        assert hasattr(tbd_search, name), name


def test_benchmark_imports():
    import benchmark  # noqa: F401


def test_tbd_and_legacy_scripts_help():
    paths = [ROOT / "scripts" / "tbd_search.py"] + [ROOT / "scripts" / "legacy" / name for name in LEGACY_SCRIPTS]
    for path in paths:
        assert path.is_file(), path
        proc = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, text=True)
        assert proc.returncode == 0, f"{path}: {proc.stderr}"
