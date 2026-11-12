"""Fit the detection model the score's likelihood ratios need, at the true place and start of rendered cases.

Measured, per flight, at the truth of each case (results/e5fit, cases 100-119, rendered only for this fit, kept
apart from the evaluation cases 0-9 and from T18's cases 10-49), at exact (rendered) timing. Real timing errors
are not modelled here: they enter the score through the measured law of timing errors (earshot.evidence:
Laplace kernel for jets, prior-weighted shifts for props), so the quantities below are per correct timing:
  - jets: slant range r and offset of the nearest loudness peak from the heard closest approach;
  - props: slant range r and the spatial contrast z at the predicted time (z > Z_FOUND = "found").
Fitted by maximum likelihood:
  - jet detection: P(peak caused | r) = logistic(a + b log r); the hit window (2.5 x the renders' timing spread)
    also catches a background peak with the recording's own chance c, so P(hit) = p(r) + (1 - p(r)) c;
  - prop detection: P(z > Z_FOUND | r) = logistic(a + b log r);
  - both capped at the posterior mean (k + 1) / (n + 2) of the close-range hit rate.
The prop chance rate P(found | wrong place) of one test is measured at 40 wrong hypotheses per case (3-8 km away,
start 5-30 min off); its exact 95 % upper limit is used (an underestimate would inflate every likelihood ratio).

Usage: python scripts/fit_likelihoods.py data/adsb_20250715_conus_low.parquet results/e5fit --out results/likelihood_fit
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness, heard_cpa  # noqa: E402
from earshot.locate import C, Z_FOUND, flight_zs, trim  # noqa: E402
from earshot import evidence as ev  # noqa: E402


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


def prop_tests(sp, logpow, segs, O, start, dur, shifts=(0.0,)):
    """(slant range, z per shift) of each aircraft's best piece (by best z), as full_score tests them (props within
    9 km, heard inside)."""
    out = {}
    for s in segs:
        if engine_class(s.type) == "jet" or np.linalg.norm(s.xyz[:, :2] - O[:2], axis=1).min() > 9000:
            continue
        ts = trim(s, O)
        if len(ts.t) < 3:
            continue
        zs, r, _ = flight_zs(sp, logpow, ts, O, start, shifts=np.asarray(shifts, float))
        k = int(np.argmin(np.linalg.norm(ts.xyz - O, axis=1)))
        h = ts.t[k] + r / C - start
        if not np.isfinite(zs).all() or not (10 <= h <= dur - 10):
            continue
        src = s.source or s.hex
        if src not in out or zs.max() > max(out[src][1]):
            out[src] = (float(r), [float(v) for v in zs])
    return list(out.values())


def measure(day, case_json, rng, n_wrong=40, n_close=100):
    """At the truth: jets' nearest-peak offsets and props' z. At `n_wrong` wrong hypotheses (3-8 km away, start
    5-30 min off): props' z, for the chance rate of one test."""
    t = json.load(open(case_json))
    d = case_json[:-5]
    sp = Spectrogram.load(f"{d}/spec.npz")
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(f"{d}/loudness.npz")
    segs = flights(day, t["lat"], t["lon"], 12.0, t["start"] - 2400, t["start"] + t["dur"] + 2400, ground_m=t["ground_m"],
                   keep=("prop", "rotor", "unknown", "jet"))
    O = np.array([0.0, 0.0, 1.5])
    dur = t["dur"]
    jets = []
    for s in segs:
        if engine_class(s.type) == "jet":
            h, r = heard_cpa(s, O, C)
            h -= t["start"]
            if r < 8000 and 30 <= h <= dur - 30:
                off = float(ld.peaks[np.argmin(np.abs(ld.peaks - h))] - h) if len(ld.peaks) else np.inf
                jets.append(dict(case=os.path.basename(d), r=r, off=off))
    props = [dict(case=os.path.basename(d), r=r, z=z[0]) for r, z in prop_tests(sp, logpow, segs, O, t["start"], dur)]
    wrong = []
    sh = ev.SLACK_SHIFTS
    for _ in range(n_wrong):  # wrong places at typical ranges
        rr, th = rng.uniform(3000, 8000), rng.uniform(0, 2 * np.pi)
        Ow = np.array([rr * np.cos(th), rr * np.sin(th), 1.5])
        sw = t["start"] + rng.choice([-1, 1]) * rng.uniform(300, 1800)
        wrong += [dict(case=os.path.basename(d), r=r, zs=z, kind="random")
                  for r, z in prop_tests(sp, logpow, segs, Ow, sw, dur, sh)]
    pr = [s for s in segs if engine_class(s.type) != "jet" and len(s.t) > 30]
    n = 0
    while pr and n < n_close:  # wrong places 200-1500 m from a real flight track: close passes, where chance is higher
        s = pr[rng.integers(len(pr))]
        k = rng.integers(len(s.t))
        rr, th = rng.uniform(200, 1500), rng.uniform(0, 2 * np.pi)
        Ow = np.array([s.xyz[k, 0] + rr * np.cos(th), s.xyz[k, 1] + rr * np.sin(th), 1.5])
        sw = s.t[k] - rng.uniform(100, dur - 100)  # its closest approach falls inside the recording
        if np.hypot(Ow[0], Ow[1]) < 3000 or abs(sw - t["start"]) < 300:
            continue
        n += 1
        wrong += [dict(case=os.path.basename(d), r=r, zs=z, kind="close")
                  for r, z in prop_tests(sp, logpow, segs, Ow, sw, dur, sh)]
    tt = np.arange(30, dur - 30, 1.0)
    return jets, props, wrong, dict(case=os.path.basename(d), n_peaks=int(len(ld.peaks)), dur=dur), tt, ld.peaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("cases_dir")
    ap.add_argument("--out", default="results/likelihood_fit")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load_day(a.day)
    jets, props, wrong, recs, cover = [], [], [], [], {}
    rng = np.random.default_rng(11)
    for js in sorted(glob.glob(f"{a.cases_dir}/case*.json")):
        j, p, w, rec, tt, peaks = measure(df, js, rng)
        jets += j
        props += p
        wrong += w
        recs.append(rec)
        cover[rec["case"]] = (tt, peaks)
        print(f"{rec['case']}: {len(j)} jets, {len(p)} props, {rec['n_peaks']} peaks", flush=True)
    # hit window at exact (rendered) timing: 2.5 x the robust spread of clear hits' offsets (|off| < 15 s within
    # 4 km); real timing errors are not in the renders and enter the score through the Laplace kernel instead
    offs = np.array([x["off"] for x in jets if x["r"] < 4000 and abs(x["off"]) < 15])
    sigma_render = float(1.4826 * np.median(np.abs(offs - np.median(offs)))) if len(offs) > 3 else 2.0
    w = max(2.5 * sigma_render, 2.0)
    for x in jets:  # chance that a hit window this wide holds a background peak, in that recording
        tt, peaks = cover[x["case"]]
        x["chance"] = float(np.mean([np.any(np.abs(peaks - u) < w) for u in tt])) if len(peaks) else 0.0
        x["hit"] = int(abs(x["off"]) < w)
    ja, jb, jsa, jsb = fit_logistic([x["r"] for x in jets], [x["hit"] for x in jets], [x["chance"] for x in jets])
    pa, pb, psa, psb = fit_logistic([x["r"] for x in props], [int(x["z"] > Z_FOUND) for x in props])
    # chance rate of one test by slant range: every shift of every wrong test counts; nearby shifts are correlated
    # (z peak 5 s wide, shifts 2 s apart), so the exact 95 % upper limit uses n_eff = tests x shifts / 2.5
    chance_bins = [0.0, 500.0, 1000.0, 2000.0, 4000.0, 9000.0]
    chance = []
    for lo, hi in zip(chance_bins[:-1], chance_bins[1:]):
        sel = [x for x in wrong if lo <= x["r"] < hi]
        k = sum(int(np.sum(np.asarray(x["zs"]) > Z_FOUND)) for x in sel)
        n_t = sum(len(x["zs"]) for x in sel)
        n_eff = max(n_t / 2.5, 1.0)
        k_eff = k * n_eff / max(n_t, 1)
        up = float(stats.beta.ppf(0.975, k_eff + 1, max(n_eff - k_eff, 1e-9))) if sel else 0.01
        chance.append(dict(r_lo=lo, r_hi=hi, flights=len(sel), tests=n_t, found=k, rate=k / max(n_t, 1), upper95=up))
        print(f"chance {lo:5.0f}-{hi:5.0f} m: {k} found of {n_t} tests ({len(sel)} flights) -> upper 95 % {up:.5f}")
    p_chance = max(c["upper95"] for c in chance)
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
        jet=dict(sigma_render_s=sigma_render, hit_window_s=w, n_timing=int(len(offs)),
                 a=ja, b=jb, se_a=jsa, se_b=jsb, n=len(jets), p_max=ceiling(jets, lambda x: x["hit"], 1500.0),
                 by_range=table(jets, lambda x: x["hit"])),
        prop=dict(z_found=Z_FOUND, a=pa, b=pb, se_a=psa, se_b=psb, n=len(props),
                  p_max=ceiling(props, lambda x: x["z"] > Z_FOUND, 2000.0),
                  by_range=table(props, lambda x: x["z"] > Z_FOUND),
                  p_chance=p_chance, p_chance_by_range=chance,
                  p_chance_note="per test (one timing shift), by slant range: exact 95 % upper limit at wrong "
                                "hypotheses (random and 200-1500 m from real tracks); p_chance = the largest"),
        recordings=recs)
    json.dump(params, open(f"{a.out}/params.json", "w"), indent=1)
    json.dump(dict(jets=jets, props=props, wrong=wrong), open(f"{a.out}/measurements.json", "w"), indent=0)
    print(json.dumps({k: v for k, v in params.items() if k != "recordings"}, indent=1))


if __name__ == "__main__":
    main()
