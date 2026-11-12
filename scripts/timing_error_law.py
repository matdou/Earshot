"""Law of timing errors: when a flyby is heard, how far from its ADS-B predicted time?

Two measurements:
  1. real recordings (Eclipse pilot, results/eclipse_pilot/passes.csv): offset of each heard pass (acoustic minus
     ADS-B closest approach) minus its recorder's clock offset. Passes at exactly 0.0 s are dropped: they are the
     anchors that defined the recorder offset. Normal, Laplace and Student-t (centred) are fitted by maximum
     likelihood and compared by log likelihood;
  2. synthetic fit cases (results/e5fit, rendered with exact timing): for each prop within 4 km of the truth, the
     spatial contrast z(delta) with the start shifted by delta = -15..15 s; the shift of the maximum and the width
     of the z peak (how finely the allowance must be sampled).
Writes results/likelihood_fit/timing_law.json, read by earshot.evidence.

Usage: python scripts/timing_error_law.py [--day data/adsb_20250715_conus_low.parquet] [--cases results/e5fit]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))


def real_offsets(path="results/eclipse_pilot/passes.csv", r_max=4000.0):
    p = pd.read_csv(path)
    h = p[(p.heard == 1) & p.offset_s.notna() & (p.slant_range_m < r_max)].copy()
    rel = (h.offset_s - h.recorder_offset_s).to_numpy()
    return rel[rel != 0.0]


def fit_laws(x):
    out = {}
    s = float(np.sqrt(np.mean(x ** 2)))
    out["normal"] = dict(scale=s, loglik=float(stats.norm(0, s).logpdf(x).sum()), k=1)
    b = float(np.mean(np.abs(x)))
    out["laplace"] = dict(scale=b, loglik=float(stats.laplace(0, b).logpdf(x).sum()), k=1)
    df, loc, sc = stats.t.fit(x, floc=0.0)
    out["student_t"] = dict(df=float(df), scale=float(sc), loglik=float(stats.t(df, 0, sc).logpdf(x).sum()), k=2)
    for v in out.values():
        v["aic"] = 2 * v["k"] - 2 * v["loglik"]
    return out


def synthetic_profiles(day, cases_dir, shifts):
    from earshot.adsb import engine_class, flights, load_day
    from earshot.audio import Spectrogram
    from earshot.locate import C, Z_FOUND, flight_z, trim
    df = load_day(day)
    best, widths = [], []
    for js in sorted(glob.glob(f"{cases_dir}/case*.json")):
        t = json.load(open(js))
        d = js[:-5]
        sp = Spectrogram.load(f"{d}/spec.npz")
        logpow = np.log(np.maximum(sp.W, 1e-3))
        segs = flights(df, t["lat"], t["lon"], 6.0, t["start"] - 400, t["start"] + t["dur"] + 400, ground_m=t["ground_m"],
                       keep=("prop", "rotor", "unknown"))
        O = np.array([0.0, 0.0, 1.5])
        for s in segs:
            if engine_class(s.type) == "jet" or np.linalg.norm(s.xyz[:, :2], axis=1).min() > 4000:
                continue
            ts = trim(s, O)
            if len(ts.t) < 3:
                continue
            z = np.array([flight_z(sp, logpow, ts, O, t["start"] + dlt)[0] for dlt in shifts])
            if not np.isfinite(z).all() or z.max() <= Z_FOUND:
                continue
            k = int(np.argmax(z))
            best.append(float(shifts[k]))
            half = z.max() / 2  # full width at half maximum of the z peak
            above = shifts[z >= half]
            widths.append(float(above.max() - above.min()))
        print(f"{os.path.basename(d)}: {len(best)} found props so far", flush=True)
    return np.array(best), np.array(widths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="data/adsb_20250715_conus_low.parquet")
    ap.add_argument("--cases", default="results/e5fit")
    ap.add_argument("--out", default="results/likelihood_fit/timing_law.json")
    a = ap.parse_args()
    x = real_offsets()
    laws = fit_laws(x)
    best_law = min(laws, key=lambda k: laws[k]["aic"])
    shifts = np.arange(-15.0, 15.5, 1.0)
    syn_best, syn_width = synthetic_profiles(a.day, a.cases, shifts)
    res = dict(real=dict(n=int(len(x)), offsets_s=sorted(np.round(x, 1).tolist()), laws=laws, best=best_law,
                         note="Eclipse passes.csv, heard, < 4 km, offset minus recorder offset, exact zeros dropped"),
               synthetic=dict(n=int(len(syn_best)), best_shift_sd=float(np.std(syn_best)) if len(syn_best) else None,
                              best_shift_mad_sd=float(1.4826 * np.median(np.abs(syn_best))) if len(syn_best) else None,
                              z_peak_fwhm_s_median=float(np.median(syn_width)) if len(syn_width) else None,
                              best_shifts=syn_best.tolist()))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: (v if k != "real" else {kk: vv for kk, vv in v.items() if kk != "offsets_s"}) for k, v in res.items()
                      if k != "synthetic"} | {"synthetic": {k: v for k, v in res["synthetic"].items() if k != "best_shifts"}},
                     indent=1))


if __name__ == "__main__":
    main()
