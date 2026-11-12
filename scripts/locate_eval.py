"""`python -m earshot locate` on the rendered test recordings, where the truth is known.

For each case the search box (5 km radius, 500 m grid) is centred 1.5 km from the true place, so that the answer
is not a grid cell. Two runs: with the true start, and with a start 45 minutes off. The second has no right
answer in the box and must come out "no match" (by construction of the p-value, 95 % of the time).
Writes results/locate_eval/<case>.json and <case>_wrong.json with the verdict, p, distance to the truth, seconds.

Usage: python scripts/locate_eval.py [--cases results/e5c] [--only REGION] [--procs 4]
"""
import argparse
import glob
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from earshot import cli  # noqa: E402

R = 6371000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="results/e5c")
    ap.add_argument("--day", default="data/adsb_20250715_conus_low.parquet")
    ap.add_argument("--only")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="results/locate_eval")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for js in sorted(glob.glob(f"{a.cases}/case0*.json")):
        case = js[:-5]
        name = os.path.basename(case)
        if a.only and a.only not in name:
            continue
        t = json.load(open(js))
        lat0 = t["lat"] - np.rad2deg(700.0 / R)  # box centre: 1,300 m west and 700 m south of the truth
        lon0 = t["lon"] - np.rad2deg(1300.0 / (R * np.cos(np.deg2rad(t["lat"]))))
        for tag, start in (("", t["start"]), ("_wrong", t["start"] + 2700.0)):
            f = f"{a.out}/{name}{tag}.json"
            if os.path.exists(f):
                continue
            t0 = time.time()
            s = cli.locate(SimpleNamespace(recording=case, day=a.day, near=[lat0, lon0], radius_km=5.0, nulls=19, grid_m=500.0,
                                           procs=a.procs, time=str(start), elev=t["ground_m"], out=f"{a.out}/.cache/{name}{tag}"))
            dy = np.deg2rad(s["lat"] - t["lat"]) * R
            dx = np.deg2rad(s["lon"] - t["lon"]) * R * np.cos(np.deg2rad(t["lat"]))
            json.dump(dict(case=name, true_start=not tag, verdict=s["verdict"], p=s["p_value"], score=s["score"],
                           best_wrong_start=s["best_wrong_start"], error_m=float(np.hypot(dx, dy)), start_error_s=s["start"] - t["start"],
                           found=len(s["aircraft"]["found"]), missed=s["aircraft"]["missed"], seconds=time.time() - t0),
                      open(f, "w"), indent=1)


if __name__ == "__main__":
    main()
