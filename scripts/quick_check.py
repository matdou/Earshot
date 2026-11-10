"""Quick check of the score on one rendered case (minutes, not a full search):

  1. score at the ground truth;
  2. best false estimate: `--n-random` random wrong (place, start) hypotheses in the search box and window,
     >= 5 km and >= 5 min from the truth, the best `--refine` of them refined locally (+-500 m at 250 m,
     start +-10 s at 5 s); margin = truth - best false;
  3. the truth re-scored with errors: start off by +-5/10/30 s, position off by 250/500/1000 m (8 directions),
     ADS-B times jittered per flight (Normal, sigma `--jitter` s, 5 draws).
The flight tracks are cached per case (results/**/.cache, gitignored), so only the first run loads the day.

Usage: python scripts/quick_check.py results/e5c/case001_los_angeles [--day data/adsb_20250715_conus_low.parquet]
"""
import argparse
import copy
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from e2_real_traffic import REGIONS  # noqa: E402
from earshot.adsb import engine_class, flights, load_box  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.terrain import elevation  # noqa: E402
from earshot.traffic import project  # noqa: E402
from earshot.verdict import n_hypotheses  # noqa: E402
import tbd_search as T  # noqa: E402


def tracks(case, t, day, lat0, lon0, half, t_from, t_to):
    path = os.path.join(os.path.dirname(case), ".cache", os.path.basename(case) + f"_tracks_{os.path.basename(day)}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    ground = float(elevation(lat0, lon0))
    segs = flights(load_box(day, lat0, lon0, half, t_from - 400, t_to + t["dur"] + 400),
                   lat0, lon0, half, t_from - 400, t_to + t["dur"] + 400, ground_m=ground,
                   keep=("prop", "rotor", "unknown", "jet"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pickle.dump(segs, open(path, "wb"))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", help="case directory (with spec.npz, loudness.npz) next to its truth JSON")
    ap.add_argument("--day", default="data/adsb_20250715_conus_low.parquet")
    ap.add_argument("--half-km", type=float, default=30.0)
    ap.add_argument("--window-h", type=float, default=1.0)
    ap.add_argument("--n-random", type=int, default=500)
    ap.add_argument("--refine", type=int, default=10)
    ap.add_argument("--jitter", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tic = time.time()
    case = a.case.rstrip("/")
    t = json.load(open(case + ".json"))
    reg = os.path.basename(case).split("_", 1)[1]
    lat0, lon0, _ = REGIONS[reg]
    t_from, t_to = t["start"] - a.window_h * 3600, t["start"] + a.window_h * 3600
    segs = tracks(case, t, a.day, lat0, lon0, a.half_km, t_from, t_to)
    props = [s for s in segs if engine_class(s.type) != "jet"]
    jets = [s for s in segs if engine_class(s.type) == "jet"]
    sp = Spectrogram.load(f"{case}/spec.npz")
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(f"{case}/loudness.npz")
    x, y = project(np.array([t["lat"]]), np.array([t["lon"]]), lat0, lon0)
    Ot = np.array([x[0], y[0], 1.5])

    cal = T.calibrate_chance(sp, logpow, props, t_from, t_to)  # this recording's own chance rate, as the search
    pc = np.array(cal["table"])

    def score(O, start, p=props, j=jets):
        sc, det, _ = T.full_score(sp, logpow, ld, p, j, O, start, p_chance=pc)
        return float(sc), det

    n_hyp = n_hypotheses(a.half_km, t_to - t_from)
    thr = np.log(n_hyp) + np.log(20.0)
    s_true, d_true = score(Ot, t["start"])
    print(f"{os.path.basename(case)}: {len(props)} props, {len(jets)} jets, {len(ld.peaks)} loudness peaks; "
          f"located needs score > {thr:.1f}")
    print("  chance rate of one test by range (upper 95 %, this recording): " + "  ".join(
        f"{100 * v:.2f}% ({f}/{n})" for v, f, n in zip(cal["table"], cal["found"], cal["tests"])) + f"  [{cal['n']} hypotheses]")
    print(f"  truth          score {s_true:6.1f}  found {d_true['found']}  missed {d_true['missed']}  "
          f"jets {d_true['jets']}  loudness {d_true['loudness']:.1f}")

    rng = np.random.default_rng(a.seed)
    h = a.half_km * 1000.0
    wrong = []
    while len(wrong) < a.n_random:
        O = np.array([rng.uniform(-h, h), rng.uniform(-h, h), 1.5])
        st = rng.uniform(t_from, t_to)
        if np.linalg.norm(O[:2] - Ot[:2]) < 5000 or abs(st - t["start"]) < 300:
            continue
        wrong.append((score(O, st)[0], O, st))
    wrong.sort(key=lambda z: -z[0])
    best = None
    for s0, O0, st0 in wrong[:a.refine]:
        b = (s0, O0, st0)
        for dx in (-500.0, -250.0, 0.0, 250.0, 500.0):
            for dy in (-500.0, -250.0, 0.0, 250.0, 500.0):
                for dt in (-10.0, -5.0, 0.0, 5.0, 10.0):
                    O = O0 + [dx, dy, 0.0]
                    if np.linalg.norm(O[:2] - Ot[:2]) < 5000:
                        continue
                    sc = score(O, st0 + dt)[0]
                    if sc > b[0]:
                        b = (sc, O, st0 + dt)
        if best is None or b[0] > best[0]:
            best = b
    s_false, d_false = score(best[1], best[2])
    llr = np.array([w[0] for w in wrong])
    print(f"  best false     score {s_false:6.1f}  found {d_false['found']}  missed {d_false['missed']}  "
          f"jets {d_false['jets']}  loudness {d_false['loudness']:.1f}  "
          f"({np.linalg.norm(best[1][:2] - Ot[:2]) / 1000:.1f} km, {best[2] - t['start']:+.0f} s from the truth)")
    print(f"  margin truth - best false = {s_true - s_false:+.1f};  random wrong: mean LR {np.mean(np.exp(llr)):.2f}, "
          f"P(llr >= 3) = {np.mean(llr >= 3):.3f} (bound {np.exp(-3):.3f})")

    print("  errors, score at the truth:")
    line = []
    for dt in (-30, -10, -5, 5, 10, 30):
        line.append(f"{dt:+d}s {score(Ot, t['start'] + dt)[0]:5.1f}")
    print("    start   " + "  ".join(line))
    line = []
    for r in (250, 500, 1000):
        v = [score(Ot + [r * np.cos(q), r * np.sin(q), 0.0], t["start"])[0] for q in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        line.append(f"{r} m mean {np.mean(v):5.1f} min {np.min(v):5.1f}")
    print("    place   " + "  ".join(line))
    v = []
    for k in range(5):
        jr = np.random.default_rng(100 + k)
        jp, jj = [], []
        for s in segs:
            s2 = copy.copy(s)
            s2.t = s.t + jr.normal(0.0, a.jitter)
            (jj if engine_class(s.type) == "jet" else jp).append(s2)
        v.append(score(Ot, t["start"], jp, jj)[0])
    print(f"    ADS-B time jitter sigma {a.jitter:.0f} s: " + " ".join(f"{x:5.1f}" for x in v))
    print(f"  [{time.time() - tic:.0f} s]")


if __name__ == "__main__":
    main()
