"""Smoke test: every kept script imports without running its main."""
import importlib.util
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts", "archive"), os.path.join(ROOT, "scripts")]

SCRIPTS = ["a2o_clock", "a2o_locate", "a2o_place", "a2o_raw", "ab_detection_law", "bench_detection", "chance_by_recording",
           "common", "count_models", "detect_v2", "detection_model", "detection_models", "eclipse_compare", "eclipse_finegrid", "ring_test", "eclipse_place", "eclipse_clock_check", "progress_figures", "verify_wrong_place",
           "eclipse_joint", "eclipse_more", "eclipse_raw", "eclipse_search", "eclipse_triage", "explain", "exposure_map", "extract_adsblol",
           "fetch_adsblol_day", "fetch_eclipse_audio", "fit_likelihoods", "flyby_dispersion", "locate_eval", "plot_explain",
           "rank_eval", "rank_live_cams", "real_flybys", "record_streams", "render_e5_cases", "site_failures",
           "synth_recording", "timing_error_law", "timing_models", "triage_model", "youtube_data", "youtube_sources"]
ARCHIVED = ["a2o_targeted", "eclipse_place_v2", "eclipse_place_lik", "eclipse_v2_vs_old", "report_figures", "viewer_build", "viewer_confusion", "youtube_eval", "youtube_heard",
            "youtube_nyc_ablation", "youtube_nyc_classtune", "youtube_nyc_clocks", "youtube_nyc_clockscan",
            "youtube_nyc_confusion", "youtube_nyc_contrast", "youtube_nyc_diagnose", "youtube_nyc_falsedet",
            "youtube_nyc_harmonics", "youtube_nyc_jetband", "youtube_nyc_jets", "youtube_nyc_jettune", "youtube_nyc_jettype",
            "youtube_nyc_jetwindow", "youtube_nyc_jointfit", "youtube_nyc_jointscan", "youtube_nyc_llr",
            "youtube_nyc_llr_check", "youtube_nyc_llr_decision", "youtube_nyc_shift", "youtube_nyc_truth", "youtube_nyc_verify"]


def test_list_is_complete():
    found = sorted(f[:-3] for f in os.listdir(os.path.join(ROOT, "scripts")) if f.endswith(".py"))
    assert found == sorted(SCRIPTS)


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_imports(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", os.path.join(ROOT, "scripts", name + ".py"))
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_archive_list_is_complete():
    found = sorted(f[:-3] for f in os.listdir(os.path.join(ROOT, "scripts", "archive")) if f.endswith(".py"))
    assert found == sorted(ARCHIVED)


@pytest.mark.parametrize("name", ARCHIVED)
def test_archived_script_imports(name):
    """Archived scripts are not maintained, but they must still import (their paths and the modules they use)."""
    spec = importlib.util.spec_from_file_location(f"archived_{name}", os.path.join(ROOT, "scripts", "archive", name + ".py"))
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
