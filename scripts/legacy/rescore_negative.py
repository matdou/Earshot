"""Negative evidence: penalise candidates where loud nearby propeller aircraft should be audible
but the audio shows no matching ridge.

For each rescored candidate (place, start, atmosphere): every prop/rotor flight whose slant range
falls below R_LOUD during the recording, and whose heard closest approach is not within +-60 s of a
detected event, is tested with the audit's ridge matcher (predicted curve vs ridges, against a
time-shifted control). Each such flight that is NOT found costs PENALTY.

Usage: python scripts/legacy/rescore_negative.py RESCORE.json BLIND_LOG EVENTS.json DAY.parquet SPEC_LOW.npz
           --center LAT LON [--r-loud 2500 --penalty 20]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(SCRIPTS))
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)
from earshot.adsb import flights, load_day  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.score import predict_curve  # noqa: E402
from earshot.traffic import Segment  # noqa: E402
from audit_flights import match, ridge_candidates  # noqa: E402
from locate_recording import load_events  # noqa: E402


_RIDGES = {}  # ridge tracing per 10 s time window, shared by all candidates


def _ridges(sp, h):
    key = (id(sp), int(round(h / 10.0)))
    if key not in _RIDGES:
        hc = key[1] * 10.0
        _RIDGES[key] = ridge_candidates(sp, hc - 95, hc + 95, 48)
    return _RIDGES[key]


def _trim(seg, O, half_s=300.0):
    """The part of a flight around its closest approach to O (the rest cannot be on the curve)."""
    k = int(np.argmin(np.linalg.norm(seg.xyz - O, axis=1)))
    m = np.abs(seg.t - seg.t[k]) <= half_s
    return Segment(seg.hex, seg.type, seg.t[m], seg.xyz[m], seg.src)


def heard(sp, seg, O, start, c):
    seg = _trim(seg, O)
    if len(seg.t) < 3:
        return None, np.inf, np.nan
    lr, r = predict_curve(seg, O, start, sp.t, c=c)
    if not np.isfinite(r).any():
        return None, np.inf, np.nan
    i = int(np.nanargmin(r))
    h = sp.t[i]
    cands = _ridges(sp, h)
    best = 0
    for tt, yy, _ in cands:
        m = match(tt, yy, sp.t, lr)
        if m:
            best = max(best, m["n"])
    null = 0
    for dt in (-45.0, 45.0):
        lr_s, _ = predict_curve(seg, O, start + dt, sp.t, c=c)
        for tt, yy, _ in cands:
            m = match(tt, yy, sp.t, lr_s)
            if m:
                null = max(null, m["n"])
    return (best >= 25 and best > 1.5 * null), float(np.nanmin(r)), h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rescore")
    ap.add_argument("log")
    ap.add_argument("events")
    ap.add_argument("day")
    ap.add_argument("spec")
    ap.add_argument("--center", nargs=2, type=float, required=True)
    ap.add_argument("--r-loud", type=float, default=2500.0)
    ap.add_argument("--penalty", type=float, default=20.0)
    a = ap.parse_args()
    rows = json.load(open(a.rescore))
    cands = [json.loads(line) for line in open(a.log) if line.startswith('{"score"')]
    evs = load_events(a.events)
    ev_t = [e["t_cpa"] for e in evs]
    sp = Spectrogram.load(a.spec)
    df = load_day(a.day)
    lat0, lon0 = a.center
    dur = sp.t[-1]
    for row, c in zip(rows, cands):
        start = c["start"] + row["dt"]
        O = np.array([row["xy"][0], row["xy"][1], 1.5])
        segs = flights(df, lat0, lon0, 80.0, start - 120, start + dur + 60, ground_m=10.0, keep=("prop", "rotor"))
        missing, found = [], []
        for s in segs:
            d = np.linalg.norm(s.xyz[:, :2] - O[:2], axis=1).min()
            if d > a.r_loud:
                continue
            h_ok, rmin, h = heard(sp, s, O, start, row["c"])
            if h_ok is None or rmin > a.r_loud or any(abs(h - t) < 60 for t in ev_t):
                continue
            (found if h_ok else missing).append(f"{s.type}@{rmin:.0f}m")
        row["negative"] = -a.penalty * len(missing)
        row["final"] = row["profiled"] + row["negative"]
        print(f"profiled {row['profiled']:7.1f}  missing loud props {len(missing):2d} {missing[:4]}  found {len(found)}  "
              f"final {row['final']:7.1f}  err {row['err_m']:8.0f} m", flush=True)
    json.dump(rows, open(a.rescore.replace(".json", "_neg.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
