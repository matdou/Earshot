"""Smoke test: the search and benchmark scripts import and expose the names they share."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "history"))


def test_tbd_search_names():
    import tbd_search
    for name in ("N_SHORT", "N_REFINE", "full_score", "local_search", "refine", "shortlist", "curve_map", "cpa_rows"):
        assert hasattr(tbd_search, name), name


def test_benchmark_imports():
    import benchmark  # noqa: F401
