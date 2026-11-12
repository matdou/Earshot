"""Chance rate of the tonal test, recording by recording.

The score's likelihood ratios use one chance rate per range bin, P(z > Z_FOUND | wrong place), measured on the
fit cases (results/likelihood_fit/params.json). Is it the same on every recording? For each e5 recording, against
another day's traffic (every place is wrong), the test is run at `--n` wrong hypotheses placed 200-1500 m from a
real prop track at a time when that aircraft's closest approach falls inside the recording (close passes: where the
chance rate is highest and where the bins need samples). Every shift of every tested aircraft counts as one test.

Output: per recording and range bin, tests / found / rate, the exact 95 % upper limit (n_eff = tests / 2.5, as in
the fit) and the ratio of the rate to the global upper limit the score uses.

Usage: python scripts/chance_by_recording.py [--day data/adsb_20250712_conus_low.parquet] [--n 150]
           [--out results/likelihood_fit/chance_by_recording.json]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from earshot import evidence as ev  # noqa: E402
from earshot.adsb import engine_class, flights, load_box  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.terrain import elevation  # noqa: E402
from fit_likelihoods import prop_tests  # noqa: E402
from earshot.locate import Z_FOUND  # noqa: E402
from common import REGIONS  # noqa: E402

BINS = [0.0, 500.0, 1000.0, 2000.0, 4000.0, 9000.0]


def synth_jobs(e5_dir="results/e5c", shift_h=-4.0, day="data/adsb_20250715_conus_low.parquet", tag="wrong_time",
               time_tol=None):
    """Each e5 case searched as in e5 but with every answer wrong: window shifted by `shift_h`, or the
    traffic of another `day` at the same clock time (shift_h=0). `time_tol`: a start known to +-S s (a file
    timestamp) instead of the +-1 h window; those runs get their own names and directories."""
    import glob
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


def measure(job, n, rng):
    lat0, lon0 = job["center"]
    ground = float(elevation(lat0, lon0))
    t0, t1 = job["t_from"] - 400, job["t_to"] + job["dur"] + 400
    segs = flights(load_box(job["day"], lat0, lon0, job["half"], t0, t1), lat0, lon0, job["half"], t0, t1,
                   ground_m=ground, keep=("prop", "rotor", "unknown"))
    sp = Spectrogram.load(job["spec"])
    logpow = np.log(np.maximum(sp.W, 1e-3))
    dur = job["dur"]
    pr = [s for s in segs if engine_class(s.type) != "jet" and len(s.t) > 30]
    rows, k = [], 0
    while pr and k < n:
        s = pr[rng.integers(len(pr))]
        i = rng.integers(len(s.t))
        rr, th = rng.uniform(200, 1500), rng.uniform(0, 2 * np.pi)
        Ow = np.array([s.xyz[i, 0] + rr * np.cos(th), s.xyz[i, 1] + rr * np.sin(th), 1.5])
        sw = s.t[i] - rng.uniform(100, dur - 100)
        if not (job["t_from"] <= sw <= job["t_to"]):
            continue
        k += 1
        near = [x for x in segs if np.linalg.norm(x.xyz[:, :2] - Ow[:2], axis=1).min() <= 9000]
        rows += [(r, z) for r, z in prop_tests(sp, logpow, near, Ow, sw, dur, ev.SLACK_SHIFTS)]
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = [np.asarray(z) for r, z in rows if lo <= r < hi]
        n_t = int(sum(len(z) for z in sel))
        f = int(sum(int((z > Z_FOUND).sum()) for z in sel))
        any_f = int(sum(bool((z > Z_FOUND).any()) for z in sel))
        n_eff = max(n_t / 2.5, 1.0)
        k_eff = f * n_eff / max(n_t, 1)
        up = float(stats.beta.ppf(0.975, k_eff + 1, max(n_eff - k_eff, 1e-9))) if n_t else None
        glob = float(ev.p_chance(np.array([0.5 * (lo + hi)]))[0])
        out.append(dict(r_lo=lo, r_hi=hi, aircraft=len(sel), aircraft_found_any_shift=any_f, tests=n_t, found=f,
                        rate=f / n_t if n_t else None, upper95=up, global_upper95=glob,
                        ratio=(f / n_t) / glob if n_t else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="data/adsb_20250712_conus_low.parquet")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--only", help="comma-separated region names")
    ap.add_argument("--out", default="results/likelihood_fit/chance_by_recording.json")
    a = ap.parse_args()
    jobs = synth_jobs(shift_h=0.0, day=a.day, tag="other_day")
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    rng = np.random.default_rng(21)
    for j in jobs:
        name = j["name"].split("_", 3)[-1]
        if (a.only and not any(o in name for o in a.only.split(","))) or name in res:
            continue
        res[name] = measure(j, a.n, rng)
        json.dump(res, open(a.out, "w"), indent=1)
        print(name + ": " + "  ".join(
            f"{b['r_lo'] / 1000:g}-{b['r_hi'] / 1000:g} km {100 * b['rate']:.2f}% of {b['tests']} (x{b['ratio']:.1f})"
            if b["tests"] else f"{b['r_lo'] / 1000:g}-{b['r_hi'] / 1000:g} km -" for b in res[name]), flush=True)


if __name__ == "__main__":
    main()
