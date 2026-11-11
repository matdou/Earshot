"""Re-score finished v5 searches (true cases and null runs) with the v6 likelihoods and union-bound verdict.

No new search: the candidates each v5 run kept (tbd.json "all", up to 100 distinct places/starts) are scored again
with the v6 full_score (earshot.evidence), the best 5 get a small local refinement (+-500 m at 250 m, start
+-10 s at 5 s), and the verdict is earshot.verdict.bound_verdict. Each run also scores `--n-random` random
(place, start) hypotheses in its box and window (for true cases at least 5 km and 5 min from the truth): the
direct check that the scores are honest likelihood ratios (mean LR ~ 1, P(LR >= t) <= 1 / t).

Usage: python scripts/history/rescore_v6.py OUT.json [--day data/adsb_20250715_conus_low.parquet] [--n-random 300]
Runs are grouped by traffic day (one CONUS table in memory per process).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
ROOT = os.path.dirname(SCRIPTS)
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)
from e2_real_traffic import REGIONS  # noqa: E402
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.terrain import elevation  # noqa: E402
from earshot.traffic import project  # noqa: E402
from earshot.verdict import bound_verdict, n_hypotheses  # noqa: E402
import tbd_search as T  # noqa: E402

R = 6371000.0
DAY0715 = "data/adsb_20250715_conus_low.parquet"


def runs():
    """(name, kind, spec dir, day, centre, half_km, t_from, t_to, dur, truth or None, v5 tbd.json)."""
    out = []
    for js in sorted(glob.glob("results/e5c/case*.json")):
        d = js[:-5]
        t = json.load(open(js))
        reg = os.path.basename(d).split("_", 1)[1]
        k = int(os.path.basename(d)[4:7])
        jitter = float(np.random.default_rng(5000 + k).uniform(0.0, 10.0))
        lat0, lon0, _ = REGIONS[reg]
        out.append(dict(name=os.path.basename(d), kind="true", dir=d, day=DAY0715, center=(lat0, lon0), half=30.0,
                        t_from=t["start"] - 3600 + jitter, t_to=t["start"] + 3600 + jitter, dur=t["dur"],
                        truth=(t["lat"], t["lon"], t["start"]), v5=f"{d}/tbd/tbd.json"))
    import negatives
    jobs = negatives.synth_jobs()
    for day, tag in (("data/adsb_20250712_conus_low.parquet", "day0712"), ("data/adsb_20250115_conus_low.parquet", "day0115")):
        jobs += negatives.synth_jobs(shift_h=0.0, day=day, tag=tag)
    for j in jobs:
        out.append(dict(name=j["name"], kind="null", dir=os.path.dirname(j["spec"]), day=j["day"], center=j["center"],
                        half=float(j["half"]), t_from=j["t_from"], t_to=j["t_to"], dur=j["dur"], truth=None,
                        v5=f"results/negatives/{j['name']}/tbd.json"))
    return out


def xy(lat, lon, lat0, lon0):
    x, y = project(np.array([lat]), np.array([lon]), lat0, lon0)
    return np.array([x[0], y[0], 1.5])


def rescore(run, df, n_random, rng):
    lat0, lon0 = run["center"]
    ground = float(elevation(lat0, lon0))
    sp = Spectrogram.load(f"{run['dir']}/spec.npz")
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(f"{run['dir']}/loudness.npz")
    segs = flights(df, lat0, lon0, run["half"], run["t_from"] - 400, run["t_to"] + run["dur"] + 400, ground_m=ground,
                   keep=("prop", "rotor", "unknown", "jet"))
    props = [s for s in segs if engine_class(s.type) != "jet"]
    jets = [s for s in segs if engine_class(s.type) == "jet"]
    v5 = json.load(open(run["v5"]))

    def score(O, t):
        sc, det, _ = T.full_score(sp, logpow, ld, props, jets, O, t)
        return float(sc), det

    cands = []
    for r in v5["all"]:
        O = xy(r["lat"], r["lon"], lat0, lon0)
        sc, det = score(O, r["start"])
        cands.append(dict(O=O, start=r["start"], score=sc, det=det, v5_score=r["score"]))
    cands.sort(key=lambda c: -c["score"])
    for c in cands[:5]:  # small local refinement with the new score
        best = (c["score"], c["O"], c["start"], c["det"])
        for dx in (-500.0, -250.0, 0.0, 250.0, 500.0):
            for dy in (-500.0, -250.0, 0.0, 250.0, 500.0):
                for dt in (-10.0, -5.0, 0.0, 5.0, 10.0):
                    O = c["O"] + [dx, dy, 0.0]
                    sc, det = score(O, c["start"] + dt)
                    if sc > best[0]:
                        best = (sc, O, c["start"] + dt, det)
        c["score"], c["O"], c["start"], c["det"] = best
    cands.sort(key=lambda c: -c["score"])
    for c in cands:
        c["lat"] = float(lat0 + np.rad2deg(c["O"][1] / R))
        c["lon"] = float(lon0 + np.rad2deg(c["O"][0] / (R * np.cos(np.deg2rad(lat0)))))
    top = cands[0]
    others = T.distinct_others(cands, top)
    runner = max((c["score"] for c in others), default=-np.inf)
    n_hyp = n_hypotheses(run["half"], run["t_to"] - run["t_from"])
    label, p, post, thr = bound_verdict(top["score"], runner, n_hyp)
    row = dict(name=run["name"], kind=run["kind"], verdict=label, p=p, posterior=post, threshold=thr, score=top["score"],
               runner_up=runner, lat=top["lat"], lon=top["lon"], start=top["start"], det=top["det"],
               v5_verdict=v5["verdict"], v5_score=v5["best"]["score"])
    h = run["half"] * 1000.0
    if run["truth"] is not None:
        Ot = xy(run["truth"][0], run["truth"][1], lat0, lon0)
        row["err_m"] = float(np.linalg.norm(top["O"][:2] - Ot[:2]))
        row["start_err_s"] = float(top["start"] - run["truth"][2])
        row["truth_score"], row["truth_det"] = score(Ot, run["truth"][2])
    rand = []
    while len(rand) < n_random:  # random hypotheses: the honesty check
        O = np.array([rng.uniform(-h, h), rng.uniform(-h, h), 1.5])
        t = rng.uniform(run["t_from"], run["t_to"])
        if run["truth"] is not None and (np.linalg.norm(O[:2] - Ot[:2]) < 5000 or abs(t - run["truth"][2]) < 300):
            continue
        rand.append(score(O, t)[0])
    row["random_llr"] = rand
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--day", help="only the runs on this traffic day")
    ap.add_argument("--n-random", type=int, default=300)
    ap.add_argument("--only", help="comma-separated run names")
    a = ap.parse_args()
    todo = [r for r in runs() if (a.day is None or r["day"] == a.day) and (a.only is None or r["name"] in a.only.split(","))]
    done = json.load(open(a.out)) if os.path.exists(a.out) else []
    todo = [r for r in todo if r["name"] not in {d["name"] for d in done}]
    rng = np.random.default_rng(7)
    by_day = {}
    for r in todo:
        by_day.setdefault(r["day"], []).append(r)
    for day, rs in by_day.items():
        df = load_day(day)
        for r in rs:
            row = rescore(r, df, a.n_random, rng)
            done.append(row)
            json.dump(done, open(a.out, "w"), indent=0)
            print(json.dumps({k: v for k, v in row.items() if k not in ("random_llr", "det", "truth_det")}), flush=True)


if __name__ == "__main__":
    main()
