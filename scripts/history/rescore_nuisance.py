"""Rescore blind-search candidates with recording-level nuisances profiled out.

For each candidate (place, start) from a blind-search log: locate within 1.5 km at nominal
atmosphere, then maximise the score over sound speed, a uniform wind and small start shifts on a
fine local grid. Every candidate gets the same freedom, so the comparison stays fair.

Usage: python scripts/history/rescore_nuisance.py BLIND_LOG EVENTS.json DAY.parquet --center LAT LON
           [--p 2 --rpm-tau 0.003]
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot.adsb import flights, load_day  # noqa: E402
from earshot.search import SearchConfig, grid_box, locate, score_cells  # noqa: E402
from earshot.traffic import project  # noqa: E402
from locate_recording import curves_at, load_events  # noqa: E402

C_GRID = (331.0, 335.0, 339.0, 343.0, 345.0, 347.0, 349.0, 351.0, 355.0)  # about -8 C .. 40 C
WIND_SPEEDS = (0.0, 4.0, 8.0)
WIND_DIRS = np.deg2rad(np.arange(0, 360, 45))


def winds():
    yield (0.0, 0.0)
    for d in WIND_DIRS:  # 4 m/s from 8 directions
        yield (4.0 * np.sin(d), 4.0 * np.cos(d))
    for d in WIND_DIRS[::2]:  # 8 m/s from 4 directions
        yield (8.0 * np.sin(d), 8.0 * np.cos(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("events")
    ap.add_argument("day")
    ap.add_argument("--center", nargs=2, type=float, required=True)
    ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--rpm-tau", type=float, default=None)
    ap.add_argument("--type-penalty", type=float, default=0.0)
    ap.add_argument("--c-range", nargs=2, type=float, default=(335.0, 351.0),
                    help="plausible sound speed (m/s) from season/climatology or weather data")
    ap.add_argument("--out")
    a = ap.parse_args()
    cands = [json.loads(line) for line in open(a.log) if line.startswith('{"score"')]
    evs = load_events(a.events)
    dur = max(max(e["t"]) for e in evs) + 60
    df = load_day(a.day)
    lat0, lon0 = a.center
    base = dict(p=a.p, rpm_tau=a.rpm_tau, r_max=9000.0, r_pd=3000.0, type_penalty=a.type_penalty)
    rows = []
    for c in cands:
        x, y = project(np.array([c["lat"]]), np.array([c["lon"]]), lat0, lon0)
        T0 = c["start"]
        segs = flights(df, lat0, lon0, 80.0, T0 - 150, T0 + dur + 30, ground_m=10.0)
        cfg = SearchConfig(**base)
        r = locate(curves_at(evs, T0), segs, T0, T0 + dur, 1500.0, cfg, center=(x[0], y[0]))
        g = grid_box(r["xy"][0], r["xy"][1], 300.0, 25.0)
        # only flights that can matter near this candidate (curves and missed detections)
        near = [s_ for s_ in segs if np.linalg.norm(s_.xyz[:, :2] - np.array(r["xy"]), axis=1).min() < 15000]
        best = (-np.inf, None)
        for dt in (-2.0, 0.0, 2.0):
            cur = curves_at(evs, T0 + dt)
            for cs in [c_ for c_ in C_GRID if a.c_range[0] <= c_ <= a.c_range[1]]:
                for w in winds():
                    cf = SearchConfig(**base, c=cs, wind=w)
                    s = score_cells(cur, near, g, T0 + dt, T0 + dt + dur, cf, 0.0)
                    i = int(np.argmax(s))
                    if s[i] > best[0]:
                        best = (float(s[i]), dict(dt=dt, c=cs, wind=[round(w[0], 1), round(w[1], 1)], xy=g[i].tolist()))
        row = dict(nominal=float(r["score"]), profiled=best[0], **best[1], err_m=c.get("err_m"), start_err_s=c.get("start_err_s"))
        rows.append(row)
        print(f"nominal {row['nominal']:7.1f}  profiled {row['profiled']:7.1f}  c {row['c']:.0f} wind {row['wind']}  "
              f"err {row['err_m']:8.0f} m  start err {row['start_err_s']:+6.0f} s", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
