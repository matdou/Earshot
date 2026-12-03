"""Smoke test: every kept script imports without running its main."""
import importlib.util
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

SCRIPTS = ["common", "fetch_adsblol_day", "extract_adsblol", "fetch_eclipse_audio", "synth_recording", "render_e5_cases",
           "fit_likelihoods", "timing_error_law", "chance_by_recording", "rank_eval", "eclipse_joint", "eclipse_more", "real_flybys", "detection_models", "ab_detection_law", "triage_model", "site_failures", "a2o_locate", "a2o_targeted", "record_streams", "youtube_sources", "youtube_eval", "youtube_heard", "youtube_nyc_diagnose", "youtube_nyc_truth", "youtube_nyc_jets", "viewer_build", "youtube_nyc_shift", "youtube_nyc_contrast", "youtube_nyc_ablation", "youtube_nyc_verify", "youtube_nyc_jointfit", "youtube_nyc_falsedet",
           "explain", "plot_explain", "exposure_map", "flyby_dispersion", "count_models", "timing_models",
           "locate_eval", "rank_live_cams",
           "a2o_raw", "bench_detection", "report_figures", "viewer_confusion", "youtube_nyc_classtune", "youtube_nyc_clockscan",
           "youtube_nyc_confusion", "youtube_nyc_harmonics", "youtube_nyc_jetband", "youtube_nyc_jettune", "youtube_nyc_jettype",
           "youtube_nyc_jetwindow", "youtube_nyc_jointscan", "youtube_nyc_llr", "youtube_nyc_llr_check", "youtube_nyc_llr_decision", "a2o_place", "a2o_clock", "detect_v2", "detection_model", "eclipse_search", "eclipse_raw", "eclipse_compare", "eclipse_finegrid"]


def test_list_is_complete():
    found = sorted(f[:-3] for f in os.listdir(os.path.join(ROOT, "scripts")) if f.endswith(".py"))
    assert found == sorted(SCRIPTS)


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_imports(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", os.path.join(ROOT, "scripts", name + ".py"))
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
