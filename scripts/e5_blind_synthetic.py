"""E5: blind tests of the whole pipeline on synthetic recordings rendered from real US traffic.

Each case: random point within `--radius-km` of a region centre, random local-daytime start, a
`--dur` s recording rendered by synth_recording.py, then run_pipeline.py with the date known and the
start searched within +-`--window-h` hours over a box centred on the region (not on the answer).
Outputs one JSON line per case: truth, result, error, verdict.

Usage: python scripts/e5_blind_synthetic.py DAY.parquet OUTDIR --cases 12 [--regions dallas,...]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e2_real_traffic import REGIONS  # noqa: E402

US = ["centre_island_ny", "los_angeles", "dallas", "atlanta", "chicago", "denver", "phoenix", "seattle",
      "wichita_ks", "ames_ia"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("out")
    ap.add_argument("--cases", type=int, default=12)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--regions", default=",".join(US))
    ap.add_argument("--radius-km", type=float, default=15.0)
    ap.add_argument("--dur", type=float, default=1800.0)
    ap.add_argument("--window-h", type=float, default=1.0)
    ap.add_argument("--half-km", type=float, default=30.0)
    ap.add_argument("--method", choices=("events", "tbd"), default="tbd")
    ap.add_argument("--resume", action="store_true", help="skip cases already in OUT/cases.jsonl (after a crash)")
    ap.add_argument("--time-tol", type=float, help="the start is known to +-S seconds (a file timestamp): search only "
                    "that window; results go to CASE/tbd_tS and OUT/cases_timeS.jsonl")
    a = ap.parse_args()
    sub = "tbd" if a.time_tol is None else f"tbd_t{a.time_tol:g}"
    cases_file = f"{a.out}/cases.jsonl" if a.time_tol is None else f"{a.out}/cases_time{a.time_tol:g}.jsonl"
    os.makedirs(a.out, exist_ok=True)
    regions = a.regions.split(",")
    import pandas as pd
    day_t0 = float(np.floor(pd.read_parquet(a.day, columns=["t"]).t.median() / 86400) * 86400)
    done = set()
    if a.resume and os.path.exists(cases_file):
        done = {json.loads(l)["case"] for l in open(cases_file) if l.strip()}
    for k in range(a.first, a.first + a.cases):
        if k in done:
            continue
        rng = np.random.default_rng(1000 + k)
        reg = regions[k % len(regions)]
        lat0, lon0, _ = REGIONS[reg]
        r, th = a.radius_km * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        lat = lat0 + r * np.cos(th) / 111.0
        lon = lon0 + r * np.sin(th) / (111.0 * np.cos(np.deg2rad(lat0)))
        utc_off = -round(lon0 / 15.0) + 1
        start = day_t0 + (9 + utc_off) * 3600 + rng.uniform(0, 7 * 3600)
        case = f"{a.out}/case{k:03d}_{reg}"
        wav = f"{case}.wav"
        if not os.path.exists(wav):
            subprocess.run([sys.executable, f"{HERE}/synth_recording.py", a.day, str(lat), str(lon), str(start),
                            str(a.dur), wav, "--seed", str(k)], check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        truth = json.load(open(f"{case}.json"))
        # the search tries starts every 10 s from --t-from: shift that grid at random so the true start is not
        # exactly on it (it was, which flattered every timing result: the score peak is only ~5 s wide)
        jitter = float(np.random.default_rng(5000 + k).uniform(0.0, 10.0))
        window = ["--t-from", str(start - a.window_h * 3600 + jitter), "--t-to", str(start + a.window_h * 3600 + jitter)]
        if a.time_tol is not None:  # the timestamp is off by up to 0.6 x its tolerance, so the truth is inside
            off = (jitter / 10.0 * 1.2 - 0.6) * a.time_tol
            window = ["--t-from", str(start + off - a.time_tol), "--t-to", str(start + off + a.time_tol)]
        known = ["--truth", str(lat), str(lon), "--true-start", str(start)]
        if a.method == "events":
            proc = subprocess.run([sys.executable, "-u", f"{HERE}/history/run_pipeline.py", wav, a.day, "--center", str(lat0),
                                   str(lon0), "--half-km", str(a.half_km), *window, *known, "--out", case],
                                  capture_output=True, text=True)
            result_path = f"{case}/result.json"
        else:  # track-before-detect search: spectrogram + loudness, then tbd_search.py
            os.makedirs(case, exist_ok=True)
            if os.path.exists(f"{case}/{sub}/tbd.json"):  # never report a stale result if this run fails
                os.remove(f"{case}/{sub}/tbd.json")
            sys.path.insert(0, os.path.dirname(HERE))
            from earshot.audio import decode, from_file
            from earshot.loudness import Loudness
            if not os.path.exists(f"{case}/spec.npz"):
                from_file(wav).save(f"{case}/spec.npz")
            if not os.path.exists(f"{case}/loudness.npz"):
                Loudness.from_audio(decode(wav, 8000), 8000).save(f"{case}/loudness.npz")
            os.makedirs(f"{case}/{sub}", exist_ok=True)
            with open(f"{case}/{sub}/run.log", "a") as log:  # live progress: tail -f, or scripts/progress.py
                proc = subprocess.run([sys.executable, "-u", f"{HERE}/tbd_search.py", f"{case}/spec.npz",
                                       f"{case}/loudness.npz", a.day, "--center", str(lat0), str(lon0), "--half-km",
                                       str(a.half_km), *window, "--dur", str(a.dur), "--grid-m", "500", *known, "--out",
                                       f"{case}/{sub}"], stdout=log, stderr=subprocess.STDOUT, text=True)
            result_path = f"{case}/{sub}/tbd.json"
        row = dict(case=k, region=reg, lat=lat, lon=lon, start=start, n_tonal=truth["n_tonal"], n_jets=truth["n_jets"],
                   tonal_within_2km=sum(1 for x in truth["rendered"] if x["cls"] != "jet" and x["rmin"] < 2000))
        if os.path.exists(result_path):
            res = json.load(open(result_path))
            b = res["best"]
            row.update(verdict=res["verdict"], p=res["p_value"], err_m=b.get("err_m"), start_err_s=b.get("start_err_s"))
        else:
            detail = open(f"{case}/{sub}/run.log").read()[-300:] if a.method == "tbd" else proc.stderr[-300:]
            row.update(verdict="error", detail=detail)
        with open(cases_file, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
