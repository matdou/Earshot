"""Calibration runs: the full event-free search on inputs where every answer is wrong.

Kinds of negative:
  - wrong_time:   the real Oyster Bay recording, searched in a 1 h window hours away from the true start;
  - wrong_region: the real recording, searched in a box centred far from the true location;
  - no_aircraft:  synthetic recordings with background and road traffic only (no aircraft rendered);
  - synth_wrong_time: each results/e5c synthetic case searched exactly as in e5 (same box, 2 h window),
                  but with the window centred 4 h before the true start (the same search effort, every
                  answer wrong): the null distribution of winning scores for the verdict.
Each run's verdict and p-value are collected; any "located" is a false positive. Runs in parallel.

Usage: python scripts/negatives.py OUT.json [--procs 2] [--kinds real,noair,synth]
"""
import argparse
import json
import os
import subprocess
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = dict(spec="results/centre_island/audit/spec_low.npz", loud="results/centre_island/loudness.npz",
            day="data/adsb_20260908_nyc.parquet", start=1788898650.0, dur=3600.0)


def jobs():
    out = []
    for h in (-6, -4, -3, 3, 4, 5):  # wrong start windows (hours from the truth), right region
        t0 = REAL["start"] + h * 3600
        out.append(dict(name=f"wrong_time_{h:+d}h", spec=REAL["spec"], loud=REAL["loud"], day=REAL["day"],
                        center=(40.85, -73.5), half=40, t_from=t0 - 1800, t_to=t0 + 1800, dur=REAL["dur"]))
    for name, c in (("wrong_region_north", (41.45, -73.5)), ("wrong_region_west", (40.85, -74.30)),
                    ("wrong_region_east", (40.85, -72.70))):  # boxes excluding the true point, right time
        out.append(dict(name=name, spec=REAL["spec"], loud=REAL["loud"], day=REAL["day"], center=c, half=25,
                        t_from=REAL["start"] - 1800, t_to=REAL["start"] + 1800, dur=REAL["dur"]))
    for k, reg, center in ((0, "dallas", (32.78, -96.80)), (1, "chicago", (41.88, -87.63)), (2, "los_angeles", (34.05, -118.25))):
        d = f"results/negatives/noair_{reg}"
        out.append(dict(name=f"no_aircraft_{reg}", synth=dict(dir=d, center=center, seed=500 + k), day="data/adsb_20250715_conus_low.parquet",
                        center=center, half=30, dur=1800.0))
    return out


def synth_jobs(e5_dir="results/e5c", shift_h=-4.0, day="data/adsb_20250715_conus_low.parquet", tag="wrong_time",
               time_tol=None):
    """Each e5 case searched as in e5 but with every answer wrong: window shifted by `shift_h`, or the
    traffic of another `day` at the same clock time (shift_h=0). `time_tol`: a start known to +-S s (a file
    timestamp) instead of the +-1 h window; those runs get their own names and directories."""
    import glob
    sys.path.insert(0, HERE)
    from e2_real_traffic import REGIONS
    out = []
    for js in sorted(glob.glob(f"{e5_dir}/case*.json")):
        d = js[:-5]
        t = json.load(open(js))
        reg = os.path.basename(d).split("_", 1)[1]
        lat0, lon0, _ = REGIONS[reg]
        import pandas as pd
        d0 = float(pd.read_parquet(day, columns=["t"]).t.median() // 86400 * 86400) if shift_h == 0 else None
        t0 = (d0 + t["start"] % 86400) if d0 is not None else t["start"] + shift_h * 3600
        w = 3600.0 if time_tol is None else time_tol
        name = f"synth_{tag}_{os.path.basename(d)}" if time_tol is None else f"synth_{tag}_t{time_tol:g}_{os.path.basename(d)}"
        out.append(dict(name=name, spec=f"{d}/spec.npz", loud=f"{d}/loudness.npz", day=day, center=(lat0, lon0), half=30,
                        t_from=t0 - w, t_to=t0 + w, dur=t["dur"]))
    return out


def run(job):
    import numpy as np
    sys.path.insert(0, os.path.dirname(HERE))
    if "synth" in job:  # render background + road traffic only
        d = job["synth"]["dir"]
        os.makedirs(d, exist_ok=True)
        start = 1752580800.0 + 15 * 3600  # 2025-07-15 15:00 UTC
        lat, lon = job["center"][0] + 0.05, job["center"][1] + 0.05
        wav = f"{d}.wav"
        if not os.path.exists(wav):
            subprocess.run([sys.executable, f"{HERE}/synth_recording.py", job["day"], str(lat), str(lon), str(start),
                            str(job["dur"]), wav, "--seed", str(job["synth"]["seed"]), "--r-tone", "0", "--r-jet", "0"],
                           check=True, capture_output=True)
        from earshot.audio import decode, from_file
        from earshot.loudness import Loudness
        if not os.path.exists(f"{d}/spec.npz"):
            from_file(wav).save(f"{d}/spec.npz")
        if not os.path.exists(f"{d}/loud.npz"):
            Loudness.from_audio(decode(wav, 8000), 8000).save(f"{d}/loud.npz")
        job = dict(job, spec=f"{d}/spec.npz", loud=f"{d}/loud.npz", t_from=start - 3600, t_to=start + 3600)
    out = f"results/negatives/{job['name']}"
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/tbd.json"):  # never report a stale result if this run fails
        os.remove(f"{out}/tbd.json")
    with open(f"{out}/run.log", "a") as log:  # live progress: tail -f, or scripts/progress.py
        subprocess.run([sys.executable, "-u", f"{HERE}/tbd_search.py", job["spec"], job["loud"], job["day"],
                        "--center", str(job["center"][0]), str(job["center"][1]), "--half-km", str(job["half"]),
                        "--t-from", str(job["t_from"]), "--t-to", str(job["t_to"]), "--dur", str(job["dur"]),
                        "--grid-m", "500", "--out", out], stdout=log, stderr=subprocess.STDOUT, text=True)
    try:
        r = json.load(open(f"{out}/tbd.json"))
        return dict(name=job["name"], verdict=r["verdict"], p=r["p_value"], margin=r["margin"],
                    best_score=r["best"]["score"], best=r["best"], timings=r.get("timings"))
    except Exception:
        return dict(name=job["name"], verdict="error", detail=open(f"{out}/run.log").read()[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--kinds", default="real,noair,synth")
    ap.add_argument("--resume", action="store_true", help="keep finished runs already in OUT")
    ap.add_argument("--time-tol", type=float, help="synth runs with the start known to +-S seconds")
    ap.add_argument("--max-runs", type=int, help="do at most this many of the remaining runs, then stop (a batch "
                    "longer than the 2 h limit of a background task is run in chunks with --resume)")
    a = ap.parse_args()
    kinds = a.kinds.split(",")
    todo = [j for j in jobs() if ("synth" in j and "noair" in kinds) or ("synth" not in j and "real" in kinds)]
    todo += synth_jobs(time_tol=a.time_tol) if "synth" in kinds else []
    if "synth_day" in kinds:  # same recordings against other days' traffic
        for day, tag in (("data/adsb_20250712_conus_low.parquet", "day0712"), ("data/adsb_20250115_conus_low.parquet", "day0115")):
            if not os.path.exists(day):  # not fetched yet: run the rest, rerun with --resume later
                print(f"skipping {tag}: {day} missing", flush=True)
                continue
            todo += synth_jobs(shift_h=0.0, day=day, tag=tag, time_tol=a.time_tol)
    os.makedirs("results/negatives", exist_ok=True)
    rows = json.load(open(a.out)) if a.resume and os.path.exists(a.out) else []
    todo = [j for j in todo if j["name"] not in {r["name"] for r in rows if r["verdict"] != "error"}]
    rows = [r for r in rows if r["verdict"] != "error"]
    print(f"{len(todo)} runs to do" + (f", {a.max_runs} now" if a.max_runs and len(todo) > a.max_runs else ""), flush=True)
    todo = todo[:a.max_runs] if a.max_runs else todo
    with Pool(a.procs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run, todo):
            rows.append(r)
            print(json.dumps(r), flush=True)
            json.dump(rows, open(a.out, "w"), indent=1)
    bad = [r for r in rows if r["verdict"] == "located"]
    print(f"\n{len(rows)} negative runs; false 'located': {len(bad)}")


if __name__ == "__main__":
    main()
