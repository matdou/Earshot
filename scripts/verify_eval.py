"""How well does `python -m earshot verify` answer "was it recorded here, at this time?" on the rendered cases.

For each case, with the chance table its search measured (CASE/tbd/tbd.json) and the same verdict code as the
command line (earshot.cli.judge_claim):
  true claims    the true place and start, exact (1 hypothesis), and a sloppy claim 150 m and 3 s off checked
                 with --pos-tol 250 --time-tol 5 (105 hypotheses);
  false claims   `--n-false` random places and starts in the box and window (>= 5 km and >= 5 min from the
                 truth), the true place at 8 wrong times (10-45 min off), 20 wrong places at the true time
                 (3-25 km off), all exact; a subset of the random ones also with the tolerances;
  near misses    the truth displaced by 100 m ... 2 km (8 directions) or shifted by 5 ... 60 s: up to what error a
                 claim is still supported (the resolution of a verification).

Usage: python scripts/verify_eval.py [--cases results/e5c] [--only REGION,...] [--out results/verify_eval]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from e2_real_traffic import REGIONS  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.adsb import engine_class  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.cli import judge_claim  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.traffic import project  # noqa: E402
from quick_check import tracks  # noqa: E402

DAY = "data/adsb_20250715_conus_low.parquet"


def run(case, n_false, n_tol, rng):
    t = json.load(open(case + ".json"))
    reg = os.path.basename(case).split("_", 1)[1]
    lat0, lon0, _ = REGIONS[reg]
    t_from, t_to = t["start"] - 3600, t["start"] + 3600
    segs = tracks(case, t, DAY, lat0, lon0, 30.0, t_from, t_to)
    props = [s for s in segs if engine_class(s.type) != "jet"]
    jets = [s for s in segs if engine_class(s.type) == "jet"]
    sp = Spectrogram.load(f"{case}/spec.npz")
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(f"{case}/loudness.npz")
    tbd_path = f"{case}/tbd/tbd.json" if os.path.exists(f"{case}/tbd/tbd.json") else f"{case}/tbd_t5/tbd.json"
    pc = np.array(json.load(open(tbd_path))["p_chance"]["table"])
    x, y = project(np.array([t["lat"]]), np.array([t["lon"]]), lat0, lon0)
    Ot, T = np.array([x[0], y[0], 1.5]), t["start"]

    def judge(O, start, pos_tol=0.0, time_tol=0.0):
        def score_at(dx, dy, d):
            sc, det, _ = L.full_score(sp, logpow, ld, props, jets, O + [dx, dy, 0.0], start + d, p_chance=pc)
            return sc, det
        j = judge_claim(score_at, pos_tol, time_tol)
        return dict(verdict=j["verdict"], p=j["p_value"], score=j["score"])

    res = dict(case=os.path.basename(case), n_tonal=t.get("n_tonal"), n_jets=t.get("n_jets"))
    res["true_exact"] = judge(Ot, T)
    th = rng.uniform(0, 2 * np.pi)
    res["true_sloppy"] = judge(Ot + [150 * np.cos(th), 150 * np.sin(th), 0.0], T + 3.0, 250.0, 5.0)
    false = []
    while len(false) < n_false:
        O = np.array([rng.uniform(-3e4, 3e4), rng.uniform(-3e4, 3e4), 1.5])
        st = rng.uniform(t_from, t_to)
        if np.linalg.norm(O[:2] - Ot[:2]) < 5000 or abs(st - T) < 300:
            continue
        false.append((O, st))
    res["false_random"] = [judge(O, st) for O, st in false]
    res["false_random_tol"] = [judge(O, st, 250.0, 5.0) for O, st in false[:n_tol]]
    res["false_time"] = [dict(dt=d, **judge(Ot, T + d)) for d in (-2700, -1800, -1200, -600, 600, 1200, 1800, 2700)]
    fp = []
    for _ in range(20):
        r, q = rng.uniform(3000, 25000), rng.uniform(0, 2 * np.pi)
        fp.append(dict(r=r, **judge(Ot + [r * np.cos(q), r * np.sin(q), 0.0], T)))
    res["false_place"] = fp
    res["near_place"] = {str(r): [judge(Ot + [r * np.cos(q), r * np.sin(q), 0.0], T)["verdict"]
                                  for q in np.linspace(0, 2 * np.pi, 8, endpoint=False)] for r in (100, 250, 500, 1000, 2000)}
    res["near_time"] = {str(d): [judge(Ot, T + s * d)["verdict"] for s in (-1, 1)] for d in (5, 10, 20, 30, 60)}
    return res


def share(rows, label):
    return sum(r["verdict"] == label for r in rows) / max(len(rows), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="results/e5c")
    ap.add_argument("--only")
    ap.add_argument("--n-false", type=int, default=150)
    ap.add_argument("--n-tol", type=int, default=12)
    ap.add_argument("--out", default="results/verify_eval")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for js in sorted(glob.glob(f"{a.cases}/case[0-9]*.json")):
        case = js[:-5]
        name = os.path.basename(case)
        if a.only and not any(o in name for o in a.only.split(",")):
            continue
        out = f"{a.out}/{name}.json"
        if os.path.exists(out):
            continue
        r = run(case, a.n_false, a.n_tol, np.random.default_rng(31 + int(name[4:7])))
        json.dump(r, open(out, "w"), indent=1)
        fr = r["false_random"]
        print(f"{name[8:]:18s} true: exact {r['true_exact']['verdict']} (score {r['true_exact']['score']:.1f}, p {r['true_exact']['p']:.2g}), "
              f"sloppy {r['true_sloppy']['verdict']} (p {r['true_sloppy']['p']:.2g}) | false random: supported "
              f"{100 * share(fr, 'supported'):.1f}%, contradicted {100 * share(fr, 'contradicted'):.0f}% | wrong time supported "
              f"{sum(x['verdict'] == 'supported' for x in r['false_time'])}/8, wrong place {sum(x['verdict'] == 'supported' for x in r['false_place'])}/20",
              flush=True)


if __name__ == "__main__":
    main()
