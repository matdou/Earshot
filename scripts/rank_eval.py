"""Check of the rank p-value of `python -m earshot verify` (earshot.cli.rank_pvalue) on the rendered cases:
the true claim, and `--n-false` false claims (random place and start, >= 5 km and >= 5 min from the truth), each
judged against 100 wrong times and 100 wrong places of its own. A false claim must get p <= 0.05 at most 5 % of
the time. Usage: python scripts/rank_eval.py [--only REGION] [--grade] [--out results/rank_eval]"""
import argparse, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from e2_real_traffic import REGIONS  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.adsb import engine_class  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.cli import rank_pvalue  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.traffic import project  # noqa: E402
from quick_check import tracks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="results/e5c"); ap.add_argument("--only"); ap.add_argument("--n-false", type=int, default=12)
    ap.add_argument("--out", default="results/rank_eval")
    ap.add_argument("--grade", action="store_true", help="as the command line does: chance table and strength of the finds measured on the recording (earshot.locate.GRADE)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for js in sorted(glob.glob(f"{a.cases}/case0*.json")):
        case = js[:-5]; name = os.path.basename(case)
        if (a.only and a.only not in name) or os.path.exists(f"{a.out}/{name}.json"):
            continue
        t = json.load(open(js)); lat0, lon0, _ = REGIONS[name.split("_", 1)[1]]
        segs = tracks(case, t, "data/adsb_20250715_conus_low.parquet", lat0, lon0, 30.0, t["start"] - 3600, t["start"] + 3600)
        props = [s for s in segs if engine_class(s.type) != "jet"]; jets = [s for s in segs if engine_class(s.type) == "jet"]
        sp = Spectrogram.load(f"{case}/spec.npz"); logpow = np.log(np.maximum(sp.W, 1e-3)); ld = Loudness.load(f"{case}/loudness.npz")
        pc = np.array(json.load(open(f"{case}/tbd/tbd.json"))["p_chance"]["table"])
        if a.grade:
            cal = L.calibrate_chance(sp, logpow, props, t["start"] - 1800, t["start"] + 1800)
            pc, L.GRADE = np.array(cal["table"]), [np.array(v) for v in cal["z_found"]]
        x, y = project(np.array([t["lat"]]), np.array([t["lon"]]), lat0, lon0); Ot = np.array([x[0], y[0], 1.5])
        rng = np.random.default_rng(77 + int(name[4:7]))

        def judge(O, T, seed):
            f = lambda dx, dy, d: float(L.full_score(sp, logpow, ld, props, jets, O + [dx, dy, 0.0], T + d, p_chance=pc)[0])
            s = f(0.0, 0.0, 0.0)
            return dict(score=s, **rank_pvalue(f, s, half_s=1500.0, k=100, seed=seed))
        res = dict(case=name, true=judge(Ot, t["start"], 1), false=[])
        while len(res["false"]) < a.n_false:
            O = np.array([rng.uniform(-1.5e4, 1.5e4), rng.uniform(-1.5e4, 1.5e4), 1.5]); T = t["start"] + rng.uniform(-1800, 1800)
            if np.linalg.norm(O[:2] - Ot[:2]) < 5000 or abs(T - t["start"]) < 300:
                continue
            res["false"].append(judge(O, T, 100 + len(res["false"])))
        json.dump(res, open(f"{a.out}/{name}.json", "w"), indent=1)
        print(f"{name[8:]:18s} true: score {res['true']['score']:.1f} p {res['true']['p']:.3f} (time {res['true']['p_time']:.3f}, place {res['true']['p_place']:.3f}) | "
              f"false with p<=0.05: {sum(f['p'] <= 0.05 and f['score'] > 0 for f in res['false'])}/{a.n_false}", flush=True)


if __name__ == "__main__":
    main()
