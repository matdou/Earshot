"""Fit the detection model the score's likelihood ratios need, at the true place and start of rendered cases.

Measured, per flight, at the truth of each case (results/e5fit, cases 100-119, rendered only for this fit, kept
apart from the evaluation cases 0-9 and from T18's cases 10-49):
  - jets: slant range r and offset of the nearest loudness peak from the heard closest approach;
  - props: slant range r and spatial contrast z (the score's own test, z > Z_FOUND = "found").
Fitted by maximum likelihood:
  - jet timing: peak offset of a detected jet ~ Normal(0, sigma_t);
  - jet detection: P(peak caused | r) = logistic(a + b log r); a hit window of +-2.5 sigma_t also catches a
    background peak with the recording's own chance c, so P(hit) = p(r) + (1 - p(r)) c;
  - prop detection: P(z > Z_FOUND | r) = logistic(a + b log r) (chance hits at the truth are ~0.1 %, ignored).
The chance rate of a prop "found" at a wrong place comes from T8 (results/chance_hits, 11,252 flight tests at
2,000 random wrong candidates): 0.00116, 95 % CI 0.00035-0.00211; the upper limit is used (an underestimate
would inflate every likelihood ratio).

Usage: python scripts/fit_likelihoods.py data/adsb_20250715_conus_low.parquet results/e5fit --out results/likelihood_fit
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness, heard_cpa  # noqa: E402
from tbd_search import C, Z_FOUND, flight_z, trim  # noqa: E402


SIGMA_REAL = 2.0  # s, T4 (docs/data_science.md 3.5)


def ceiling(rows, hit, r_max):
    """Upper limit for a detection curve: posterior mean (k + 1) / (n + 2) of the hit rate at r < r_max. A
    logistic fit reaches ~1 at short range from a handful of passes, which would make one close miss cost ~10."""
    sel = [hit(x) for x in rows if x["r"] < r_max]
    return float((sum(sel) + 1) / (len(sel) + 2))


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def fit_logistic(r, y, chance=None):
    """ML fit of P(y | r) = p(r) + (1 - p(r)) chance, p = logistic(a + b log(r / 1 km)). Returns (a, b, se_a, se_b)."""
    r, y = np.asarray(r, float), np.asarray(y, float)
    ch = np.zeros_like(r) if chance is None else np.asarray(chance, float)
    x = np.log(r / 1000.0)

    def nll(th):
        p = logistic(th[0] + th[1] * x)
        q = np.clip(p + (1 - p) * ch, 1e-9, 1 - 1e-9)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).sum()

    res = minimize(nll, [0.0, -2.0], method="BFGS")
    se = np.sqrt(np.diag(res.hess_inv)) if hasattr(res, "hess_inv") else [np.nan, np.nan]
    return float(res.x[0]), float(res.x[1]), float(se[0]), float(se[1])


def measure(day, case_json):
    t = json.load(open(case_json))
    d = case_json[:-5]
    sp = Spectrogram.load(f"{d}/spec.npz")
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(f"{d}/loudness.npz")
    segs = flights(day, t["lat"], t["lon"], 12.0, t["start"] - 400, t["start"] + t["dur"] + 400, ground_m=t["ground_m"],
                   keep=("prop", "rotor", "unknown", "jet"))
    O = np.array([0.0, 0.0, 1.5])
    dur = t["dur"]
    jets, props = [], {}
    for s in segs:
        if engine_class(s.type) == "jet":
            h, r = heard_cpa(s, O, C)
            h -= t["start"]
            if r < 8000 and 30 <= h <= dur - 30:
                off = float(ld.peaks[np.argmin(np.abs(ld.peaks - h))] - h) if len(ld.peaks) else np.inf
                jets.append(dict(case=os.path.basename(d), r=r, off=off))
        else:
            if np.linalg.norm(s.xyz[:, :2], axis=1).min() > 9000:
                continue
            ts = trim(s, O)
            if len(ts.t) < 3:
                continue
            z, r, _ = flight_z(sp, logpow, ts, O, t["start"])
            k = int(np.argmin(np.linalg.norm(ts.xyz - O, axis=1)))
            h = ts.t[k] + r / C - t["start"]
            if not np.isfinite(z) or not (10 <= h <= dur - 10):
                continue
            src = s.source or s.hex  # one test per aircraft (best piece), as full_score does
            if src not in props or z > props[src]["z"]:
                props[src] = dict(case=os.path.basename(d), r=float(r), z=float(z))
    tt = np.arange(30, dur - 30, 1.0)
    return jets, list(props.values()), dict(case=os.path.basename(d), n_peaks=int(len(ld.peaks)), dur=dur), tt, ld.peaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("cases_dir")
    ap.add_argument("--out", default="results/likelihood_fit")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load_day(a.day)
    jets, props, recs, cover = [], [], [], {}
    for js in sorted(glob.glob(f"{a.cases_dir}/case*.json")):
        j, p, rec, tt, peaks = measure(df, js)
        jets += j
        props += p
        recs.append(rec)
        cover[rec["case"]] = (tt, peaks)
        print(f"{rec['case']}: {len(j)} jets, {len(p)} props, {rec['n_peaks']} peaks", flush=True)
    # jet timing: offsets of clear hits (|off| < 15 s within 4 km), robust spread (MAD), combined in quadrature
    # with the real-recording scatter of acoustic vs ADS-B closest approach (T4, Eclipse close passes after the
    # recorder offset: -3.1 to +2.0 s, sd ~ 2 s), which the synthetic renderer does not have
    offs = np.array([x["off"] for x in jets if x["r"] < 4000 and abs(x["off"]) < 15])
    sigma_render = float(1.4826 * np.median(np.abs(offs - np.median(offs)))) if len(offs) > 3 else 5.0
    sigma_t = float(np.hypot(sigma_render, SIGMA_REAL))
    w = 2.5 * sigma_t
    for x in jets:  # chance that a hit window this wide holds a background peak, in that recording
        tt, peaks = cover[x["case"]]
        x["chance"] = float(np.mean([np.any(np.abs(peaks - u) < w) for u in tt])) if len(peaks) else 0.0
        x["hit"] = int(abs(x["off"]) < w)
    ja, jb, jsa, jsb = fit_logistic([x["r"] for x in jets], [x["hit"] for x in jets], [x["chance"] for x in jets])
    pa, pb, psa, psb = fit_logistic([x["r"] for x in props], [int(x["z"] > Z_FOUND) for x in props])
    bins = [0, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000]

    def table(rows, key):
        out = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = [x for x in rows if lo <= x["r"] < hi]
            if sel:
                out.append(dict(r_lo=lo, r_hi=hi, n=len(sel), observed=float(np.mean([key(x) for x in sel]))))
        return out

    params = dict(
        source=f"{a.cases_dir} at the truth, {len(recs)} cases; scripts/fit_likelihoods.py",
        jet=dict(sigma_t_s=sigma_t, sigma_render_s=sigma_render, sigma_real_s=SIGMA_REAL, n_timing=int(len(offs)),
                 a=ja, b=jb, se_a=jsa, se_b=jsb, n=len(jets), p_max=ceiling(jets, lambda x: x["hit"], 1500.0),
                 by_range=table(jets, lambda x: x["hit"])),
        prop=dict(z_found=Z_FOUND, a=pa, b=pb, se_a=psa, se_b=psb, n=len(props),
                  p_max=ceiling(props, lambda x: x["z"] > Z_FOUND, 2000.0),
                  by_range=table(props, lambda x: x["z"] > Z_FOUND),
                  p_chance=0.00211, p_chance_note="T8 upper 95 % limit of 0.00116 (results/chance_hits)"),
        recordings=recs)
    json.dump(params, open(f"{a.out}/params.json", "w"), indent=1)
    json.dump(dict(jets=jets, props=props), open(f"{a.out}/measurements.json", "w"), indent=0)
    print(json.dumps({k: v for k, v in params.items() if k != "recordings"}, indent=1))


if __name__ == "__main__":
    main()
