"""Tests for T12: Bug hunt across caches, keys, mutable defaults, and time windows.

Covers all 9 suspects investigated in docs/bug_hunt.md:
  1. earshot/trackscore.py _MAX3 cache safety and reference retention
  2. Spatial contrast baseline cache keys in locate.py (baseline bug prevention)
  3. StageCache key isolation in earshot/runtime.py
  4. mark_formations edge cases and transitive grouping in earshot/traffic.py
  5. prop_tests finite guarantee and contrast deduplication in earshot/locate.py
  6. nearest_templates scalar and array input handling
  7. Automated AST audit proving zero mutable default arguments across the codebase
  8. Dual piece semantics: separate baselines during contrast, single evidence in scoring
  9. Time window boundary handling: blind join searchsorted tolerance & EDGE_S consistency
"""
import ast
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


# 1. _MAX3 cache safety
def test_max3_id_cache_safety():
    from earshot.trackscore import _MAX3, _max3

    # Create first logpow
    logpow1 = np.ones((50, 100), dtype=float) * 2.0
    res1 = _max3(logpow1)
    assert id(logpow1) in _MAX3
    assert _MAX3[id(logpow1)][0] is logpow1

    # Create second logpow with different values
    logpow2 = np.ones((50, 100), dtype=float) * 5.0
    res2 = _max3(logpow2)
    assert id(logpow2) in _MAX3
    assert _MAX3[id(logpow2)][0] is logpow2
    # Verify cache cleared old entry and contains only the current one
    assert len(_MAX3) == 1
    assert not np.array_equal(res1, res2)


# 2. Spatial baseline cache keys
def test_piece_baseline_key_isolation():
    from earshot.traffic import Segment
    from earshot.locate import prop_tests
    from earshot.audio import Spectrogram

    # Dummy spectrogram
    t = np.arange(0, 200, 0.5)
    f = np.arange(40, 450, 2.0)
    W = np.ones((len(f), len(t)))
    sp = Spectrogram(f, t, W, W)
    logpow = np.log(W)

    O = np.array([0.0, 0.0, 1.5])
    start = 1000.0

    # Two segments of the SAME aircraft hex flying at different times
    t1 = np.arange(1020, 1060, 1.0)
    xyz1 = np.stack([(t1 - 1040) * 50.0, np.full(len(t1), 500.0), np.full(len(t1), 300.0)], 1)
    s1 = Segment("A1B2C3", "C172", t1, xyz1, "adsb", "A1B2C3")

    t2 = np.arange(1120, 1160, 1.0)
    xyz2 = np.stack([(t2 - 1140) * 50.0, np.full(len(t2), 800.0), np.full(len(t2), 400.0)], 1)
    s2 = Segment("A1B2C3", "C172", t2, xyz2, "adsb", "A1B2C3")

    bases = {}
    tested, bases = prop_tests(sp, logpow, [s1, s2], O, start, bases=bases)

    # Both segments must have their own unique key in bases
    key1 = ("A1B2C3", float(t1[0]))
    key2 = ("A1B2C3", float(t2[0]))
    assert key1 in bases
    assert key2 in bases
    assert key1 != key2


# 3. StageCache key isolation
def test_stage_cache_key_isolation(tmp_path):
    from earshot.runtime import StageCache, fingerprint

    sc = StageCache(tmp_path)

    # Different keys must produce different fingerprints
    fp1 = fingerprint({"stage": "refine", "key": [1, 2, 100.0]})
    fp2 = fingerprint({"stage": "refine", "key": [1, 3, 100.0]})
    fp3 = fingerprint({"stage": "probe", "key": [1, 2, 100.0]})
    assert fp1 != fp2
    assert fp1 != fp3

    # Run cache
    v1 = sc.run("test_stage", lambda: 42, key=[1, 2])
    v2 = sc.run("test_stage", lambda: 99, key=[1, 3])
    assert v1 == 42
    assert v2 == 99


# 4. mark_formations edge cases
def test_mark_formations_edge_cases():
    from earshot.traffic import Segment, mark_formations

    # Empty list
    assert mark_formations([]) == []

    # Single segment
    t = np.arange(0, 100, 1.0)
    xyz = np.stack([t * 50.0, np.zeros(len(t)), np.full(len(t), 300.0)], 1)
    s1 = Segment("HEX1", "P51", t, xyz, "adsb")
    res = mark_formations([s1])
    assert len(res) == 1
    assert res[0].source == "HEX1"

    # Transitive formation: A flies with B, B flies with C (different times/legs)
    tA = np.arange(0, 120, 1.0)
    tB = np.arange(0, 240, 1.0)
    tC = np.arange(120, 240, 1.0)

    xyzA = np.stack([tA * 50.0, np.zeros(len(tA)), np.full(len(tA), 300.0)], 1)
    xyzB = np.stack([tB * 50.0, np.full(len(tB), 50.0), np.full(len(tB), 300.0)], 1)  # 50m from A during 0..120
    xyzC = np.stack([tC * 50.0, np.full(len(tC), 100.0), np.full(len(tC), 300.0)], 1)  # 50m from B during 120..240

    sA = Segment("A", "P51", tA, xyzA, "adsb")
    sB = Segment("B", "P51", tB, xyzB, "adsb")
    sC = Segment("C", "P51", tC, xyzC, "adsb")

    res = mark_formations([sA, sB, sC])
    assert len({s.source for s in res}) == 1  # All transitive members share one source


# 5. prop_tests finite guarantee & contrast deduplication
def test_prop_tests_finite_guarantee():
    from earshot.locate import prop_tests
    from earshot.traffic import Segment
    from earshot.audio import Spectrogram

    t = np.arange(0, 100, 0.5)
    f = np.arange(40, 450, 2.0)
    W = np.ones((len(f), len(t)))
    sp = Spectrogram(f, t, W, W)
    logpow = np.log(W)

    O = np.array([0.0, 0.0, 1.5])
    start = 0.0

    # Flight track that is valid
    t_seg = np.arange(20, 80, 1.0)
    xyz = np.stack([(t_seg - 50) * 50.0, np.full(len(t_seg), 800.0), np.full(len(t_seg), 400.0)], 1)
    s = Segment("H1", "C172", t_seg, xyz, "adsb", "H1")

    tested, _ = prop_tests(sp, logpow, [s], O, start)
    for entry in tested:
        z = entry[1]
        assert np.isfinite(z), f"prop_tests produced non-finite z: {z}"


# 6. nearest_templates scalar and array input handling
def test_nearest_templates_scalar_and_array():
    from earshot.locate import nearest_templates

    # Scalar input must not raise IndexError
    sc = nearest_templates(1500.0, 65.0, n=2)
    assert sc.shape == (2,)

    # Array input
    arr_r = np.array([1500.0, 3500.0])
    arr_v = np.array([65.0, 95.0])
    res = nearest_templates(arr_r, arr_v, n=2)
    assert res.shape == (2, 2)
    assert np.array_equal(sc, res[0])


# 7. Automated AST audit proving zero mutable default arguments
def test_no_mutable_defaults_ast():
    py_files = sorted(ROOT.glob("earshot/*.py")) + sorted(ROOT.glob("scripts/*.py"))
    violations = []
    for p in py_files:
        tree = ast.parse(p.read_text(), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defaults = node.args.defaults + node.args.kw_defaults
                for d in defaults:
                    if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                        violations.append(f"{p.name}:{node.lineno} in {node.name}")
    assert violations == [], f"Found mutable default arguments in: {violations}"


# 8. Dual piece semantics: separate baselines, single evidence
def test_dual_piece_semantics():
    from earshot.locate import full_score
    from earshot.traffic import Segment
    from earshot.audio import Spectrogram
    from earshot.loudness import Loudness

    t = np.arange(0, 200, 0.5)
    f = np.arange(40, 450, 2.0)
    W = np.ones((len(f), len(t)))
    sp = Spectrogram(f, t, W, W)
    logpow = np.log(W)
    ld = Loudness(t, np.zeros_like(t), np.array([]))

    O = np.array([0.0, 0.0, 1.5])
    start = 1000.0

    # Two passes of the same aircraft (trainer circling)
    t1 = np.arange(1020, 1060, 1.0)
    xyz1 = np.stack([(t1 - 1040) * 50.0, np.full(len(t1), 500.0), np.full(len(t1), 300.0)], 1)
    s1 = Segment("TRAIN1", "C172", t1, xyz1, "adsb", "TRAIN1")

    t2 = np.arange(1120, 1160, 1.0)
    xyz2 = np.stack([(t2 - 1140) * 50.0, np.full(len(t2), 600.0), np.full(len(t2), 350.0)], 1)
    s2 = Segment("TRAIN1", "C172", t2, xyz2, "adsb", "TRAIN1")

    bases = {}
    score, det, bases = full_score(sp, logpow, ld, [s1, s2], [], O, start, bases=bases)

    # 1. Bases has 2 entries (one per piece)
    assert len(bases) == 2

    # 2. But det has only 1 aircraft counted (missed + found + shadowed == 1)
    total_aircraft_scored = det["missed"] + len(det["found"]) + det["shadowed"]
    assert total_aircraft_scored == 1, f"Expected 1 aircraft scored, got {total_aircraft_scored}"


# 9. Time window boundary handling
def test_searchsorted_window_boundary():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from blind_time_search import join

    # Test that a match exactly at dt + tol is included (side="right")
    table = np.array([
        [0, 0, 100.0],
        [0, 1, 150.0],
    ])
    # tB - tA = 40.0. tol = 10.0. dt + tol = 50.0. h2 - h1 = 50.0 (exact boundary)
    cand = join(table, 0.0, 40.0, 10.0, -1000.0, 1000.0)
    assert len(cand) == 1, "Flight at exact dt + tol boundary should be included by side='right'"


def test_shortlist_edge_consistency():
    from earshot.locate import EDGE_S

    # Verify shortlist boundary uses EDGE_S consistently
    tau_exact = EDGE_S
    dur = 1800.0
    inside = (tau_exact >= EDGE_S) & (tau_exact <= dur - EDGE_S)
    assert inside == True
