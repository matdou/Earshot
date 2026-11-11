"""Rescore blind-search candidates (location + start) with more detected events.

Usage: python scripts/history/rescore_candidates.py BLIND_LOG EVENTS.json DAY.parquet --center LAT LON [--truth LAT LON] [--true-start UNIX]
"""
import argparse, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot.adsb import flights, load_day  # noqa: E402
from earshot.search import SearchConfig, locate  # noqa: E402
from earshot.traffic import project  # noqa: E402
from locate_recording import curves_at, load_events  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("log"); ap.add_argument("events"); ap.add_argument("day")
ap.add_argument("--center", nargs=2, type=float, required=True)
ap.add_argument("--truth", nargs=2, type=float); ap.add_argument("--true-start", type=float)
a = ap.parse_args()
cands = [json.loads(l) for l in open(a.log) if l.startswith('{"score"')]
evs = load_events(a.events)
dur = max(max(e["t"]) for e in evs) + 60
df = load_day(a.day)
lat0, lon0 = a.center
cfg = SearchConfig(p=int(os.environ.get("P", "2")), r_max=9000.0, r_pd=3000.0, assoc_penalty=float(os.environ.get("ASSOC", "0")), pd_model=float(os.environ.get("PD", "0.5")))
for c in cands:
    x, y = project(np.array([c["lat"]]), np.array([c["lon"]]), lat0, lon0)
    best = None
    for d in np.arange(-4, 5, 2.0):
        T = c["start"] + d
        segs = flights(df, lat0, lon0, 80.0, T - 120, T + dur, ground_m=10.0)
        r = locate(curves_at(evs, T), segs, T, T + dur, 1500.0, cfg, center=(x[0], y[0]))
        if best is None or r["score"] > best:
            best = r["score"]
    print(f"2-event score {c['score']:7.1f} -> {len(evs)}-event score {best:7.1f}   err {c.get('err_m', float('nan')):8.0f} m  start err {c.get('start_err_s', float('nan')):+7.0f} s", flush=True)
