"""Locate a real recording: detected Doppler events + one day of ADS-B, searched over a box.

Usage:
  python scripts/history/locate_recording.py EVENTS.json DAY.parquet --center LAT LON --half-km 75
      --start UNIX [--offsets -600:600:30] [--truth LAT LON] [--elev 10] --out DIR

--start is the assumed unix time of the first sample. With --offsets, the start is scanned over
that range (s) and the best (offset, location) is reported, which is the unknown-clock case.
Decoys: the same events searched against traffic from 2-3 h earlier/later, re-timed.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot.adsb import flights, load_day  # noqa: E402
from earshot.search import SearchConfig, locate  # noqa: E402
from earshot.sim import Curve  # noqa: E402
from earshot.traffic import Segment, project  # noqa: E402

SIGMA_FLOOR = 0.003  # log-frequency noise per ridge point (AeroSonicDB fit residual ~0.004)


def load_events(path, min_points=25):  # same minimum as earshot.events.detect
    evs = json.load(open(path))
    return [e for e in evs if len(e["t"]) >= min_points]


def curves_at(evs, start):
    out = []
    for e in evs:
        t = np.asarray(e["t"]) + start
        # one point per second (STFT hop is 0.5 s; neighbouring frames are correlated)
        _, idx = np.unique(np.round(t), return_index=True)
        y = np.asarray(e["y"])[idx]
        out.append(Curve(np.round(t[idx]), y, np.full(len(idx), max(SIGMA_FLOOR, e.get("rms", 0))), "event"))
    return out


def shift(segs, dt):
    return [Segment(s.hex, s.type, s.t + dt, s.xyz, s.src) for s in segs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events")
    ap.add_argument("day")
    ap.add_argument("--center", nargs=2, type=float, required=True)
    ap.add_argument("--half-km", type=float, default=75.0)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--offsets", default="0:0:1")
    ap.add_argument("--truth", nargs=2, type=float)
    ap.add_argument("--elev", type=float, default=10.0)
    ap.add_argument("--decoys", type=int, default=4)
    ap.add_argument("--r-max", type=float, default=9000.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lat0, lon0 = a.center
    evs = load_events(a.events)
    df = load_day(a.day)
    o0, o1, ostep = (float(x) for x in a.offsets.split(":"))
    offsets = np.arange(o0, o1 + ostep / 2, ostep) if ostep > 0 else np.array([o0])
    dur = max(max(e["t"]) for e in evs) + 60
    truth_xy = None
    if a.truth:
        tx, ty = project(np.array([a.truth[0]]), np.array([a.truth[1]]), lat0, lon0)
        truth_xy = np.array([tx[0], ty[0]])
    cfg = SearchConfig(r_max=a.r_max, r_pd=a.r_max / 3)
    results = []
    tic = time.time()
    for off in offsets:
        start = a.start + off
        segs = flights(df, lat0, lon0, a.half_km, start - 120, start + dur, ground_m=a.elev)
        cur = curves_at(evs, start)
        r = locate(cur, segs, start, start + dur, a.half_km * 1000, cfg, probe=truth_xy)
        row = dict(offset=float(off), score=r["score"], xy=[float(v) for v in r["xy"]], modes=r["modes"][:5])
        if truth_xy is not None:
            row["err_m"] = float(np.linalg.norm(np.array(r["xy"]) - truth_xy))
            row["truth_score"] = r["probe_score"]
        results.append(row)
        print(f"offset {off:+7.0f}s score {r['score']:8.1f} " + (f"err {row['err_m']:8.0f} m truth {row['truth_score']:8.1f}" if truth_xy is not None else ""), flush=True)
    best = max(results, key=lambda z: z["score"])
    # decoys at the best offset
    rng = np.random.default_rng(0)
    dec = []
    start = a.start + best["offset"]
    cur = curves_at(evs, start)
    for _ in range(a.decoys):
        dt = rng.choice([-1, 1]) * rng.uniform(2 * 3600, 3 * 3600)
        dsegs = shift(flights(df, lat0, lon0, a.half_km, start - 120 + dt, start + dur + dt, ground_m=a.elev), -dt)
        dr = locate(cur, dsegs, start, start + dur, a.half_km * 1000, cfg)
        dec.append(dr["score"] if dr else 0.0)
    R = 6371000.0
    bx, by = best["xy"]
    best_ll = (lat0 + np.rad2deg(by / R), lon0 + np.rad2deg(bx / (R * np.cos(np.deg2rad(lat0)))))
    summary = dict(n_events=len(evs), best=best, best_latlon=best_ll, decoy_scores=dec,
                   verdict=("located" if best["score"] > max(dec) + 10 else "abstain") if dec else "no decoys run", runtime_s=time.time() - tic,
                   all=results)
    json.dump(summary, open(f"{a.out}/locate.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "all"}, indent=1))


if __name__ == "__main__":
    main()
