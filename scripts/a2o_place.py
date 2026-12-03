"""Blind placement of each A2O sensor by the contrast detector, compared with the exact coordinates the Australian
Acoustic Observatory shared (data/a2o/sites_exact.json, untracked).

Per sensor, all its hours with raw audio (data/a2o/raw): a grid of +-R m (step G) around the PUBLIC (obfuscated)
position; at each point, every close low pass (earshot.contrast.passes) is tested at the exact GPS clock with the
current detector version; heard = z > the class threshold of that version on this dataset (results/bench/
detection_*.json, a2o rows; jets and helicopters use the nyc thresholds when a2o has too few passes). Score of a point =
number of passes heard, summed over the sensor's hours. Reported per sensor (offsets in m, no coordinates): public ->
exact distance, best point -> exact distance, best score, score at the public point and at the exact point, number of
grid points within 1 of the best (ties).
Output: results/a2o_place/per_sensor.csv, summary.json.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/a2o_place.py [--version v2] [--R 800] [--G 100] [--procs 4]
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import a2o_locate as A  # noqa: E402
import bench_detection as B  # noqa: E402
from earshot import datasets as DS  # noqa: E402
from earshot import contrast as CT  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "results/a2o_place"
M_LAT = 111320.0


def thresholds(version):
    th = {}
    for f in sorted((ROOT / "results/bench").glob("detection_*.json")):
        r = json.load(open(f))["results"]
        for k, e in r.items():
            if version in e:
                ds, cls = k.split("/")
                if ds == "a2o" and e["passes"] >= 30:
                    th[cls] = e[version]["threshold"]
                elif cls not in th and ds == "nyc":
                    th.setdefault("_nyc_" + cls, e[version]["threshold"])
    for c in B.CLASSES:
        th.setdefault(c, th.get("_nyc_" + c, np.inf))
    return {c: th[c] for c in B.CLASSES}


def hour(job):
    stem, ex, pub, d, version, thr = job
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    CT.use(version)
    sp, segs, _, start = DS.a2o(stem)  # segments in the frame of the exact position
    c = np.cos(np.radians(ex["lat"]))
    pe = np.array([(pub["lon"] - ex["lon"]) * M_LAT * c, (pub["lat"] - ex["lat"]) * M_LAT])  # public point, m from exact
    S = np.zeros((len(d), len(d)))
    for i, dx in enumerate(d):
        for j, dy in enumerate(d):
            O = np.array([pe[0] + dx, pe[1] + dy, 1.5])
            for seg, sl, th in CT.passes(segs, O, start, float(sp.t[-1])):
                cls = CT.detector_class(seg.type)
                if cls in thr:
                    z = CT.contrast(sp, seg, O, start, cls)[0]
                    S[i, j] += np.isfinite(z) and z > thr[cls]
    print(stem, int(S.max()), flush=True)
    return stem, S, pe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2")
    ap.add_argument("--R", type=float, default=800.0)
    ap.add_argument("--G", type=float, default=100.0)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    thr = thresholds(a.version)
    ex = {s["site"]: s for s in json.load(open(A.DATA / "sites_exact.json"))["sites"]}
    pub = {s["site"]: s for s in json.load(open(A.DATA / "sites.json"))}
    d = np.arange(-a.R, a.R + 1e-6, a.G)
    jobs = [(f.stem, ex[int(f.stem.split("_")[0])], pub[int(f.stem.split("_")[0])], d, a.version, thr)
            for f in sorted((A.DATA / "raw").glob("*.opus")) if int(f.stem.split("_")[0]) in ex]
    with mp.get_context("fork").Pool(a.procs) as pool:
        res = pool.map(hour, jobs, chunksize=1)
    rows = []
    for site in sorted({int(s.split("_")[0]) for s, _, _ in res}):
        R = [(S, pe) for s, S, pe in res if int(s.split("_")[0]) == site]
        S = sum(r[0] for r in R)
        pe = R[0][1]
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        best = pe + [d[i], d[j]]
        ie = (int(np.argmin(np.abs(d + pe[0]))), int(np.argmin(np.abs(d + pe[1]))))  # grid point nearest the exact one
        rows.append(dict(site=site, hours=len(R), public_to_exact_m=round(float(np.hypot(*pe))),
                         best_to_exact_m=round(float(np.hypot(*best))), best_score=int(S.max()),
                         score_public=int(S[len(d) // 2, len(d) // 2]), score_exact_cell=int(S[ie]),
                         ties_within_1=int((S >= S.max() - 1).sum()), grid_points=int(S.size)))
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "per_sensor.csv", index=False)
    summ = dict(version=a.version, thresholds=thr, grid=dict(R=a.R, G=a.G), sensors=len(D),
                median_public_to_exact_m=float(D.public_to_exact_m.median()), median_best_to_exact_m=float(D.best_to_exact_m.median()),
                closer_than_public=int((D.best_to_exact_m < D.public_to_exact_m).sum()))
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1)
    print(D.to_string(index=False))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
