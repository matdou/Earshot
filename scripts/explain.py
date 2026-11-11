"""Why does one (place, start) score higher than another? Per-flight breakdown and a picture.

For each point: every flight the score tests there (props within 9 km, jets within 3 km), where and when it
should be heard, whether the recording shows it (spatial z), and what it adds to the score. Also the
strongest sweeps in the recording and which point's flights explain them: the score never penalises a
point for leaving a strong sound unexplained, so this is where to look when a wrong point wins.

Usage:
  python scripts/explain.py --case results/e5c/case005_denver          (truth vs the search's winner)
  python scripts/explain.py SPEC LOUD DAY --center LAT LON --point NAME LAT LON START [--point ...]
Writes OUT.json (numbers), OUT.png and OUT_plot.npz (all data the figure shows; redraw it with
scripts/plot_explain.py to change colours, size or labels). Default OUT: next to the spectrogram, explain.*
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from tbd_search import (C, EDGE_S, PROP_R, Z_FOUND, calibrate_chance, curve_map, flight_zs, jet_score,  # noqa: E402
                        prop_evidence, trim)
from earshot import evidence as ev  # noqa: E402
from earshot.adsb import engine_class, flights  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness, heard_cpa  # noqa: E402
from earshot.score import predict_curve  # noqa: E402
from earshot.terrain import elevation  # noqa: E402
from earshot.trackscore import _brightness  # noqa: E402
from earshot.traffic import project  # noqa: E402

STRONG_Z = 10.0  # curve-template z counted as a strong sweep
EXPLAIN_S = 10.0  # a strong sweep is explained by a heard flight whose closest approach is within this


def shift_note(e):
    return f"best shift {e['shift_s']:+.0f} s " if "shift_s" in e else ""


def terms(sp, logpow, ld, props, jets, O, start, exclusive_s=20.0, p_chance=None):
    """The terms full_score sums (same rules, same order), one dict per tested flight. `p_chance`: the
    recording's own chance-rate table (tbd_search.calibrate_chance), or None for the pooled one."""
    tested = []
    dur_sp = float(sp.t[-1])
    for seg in props:
        d = np.linalg.norm(seg.xyz - O, axis=1)
        k0 = int(np.argmin(d))
        if d[k0] > PROP_R or not (EDGE_S <= seg.t[k0] + d[k0] / C - start <= dur_sp - EDGE_S):
            continue
        tseg = trim(seg, O)
        if len(tseg.t) < 3:
            continue
        zs, r, _ = flight_zs(sp, logpow, tseg, O, start)
        if not np.isfinite(zs).any():
            continue
        zs = np.where(np.isfinite(zs), zs, -np.inf)
        k = int(np.argmin(np.linalg.norm(tseg.xyz - O, axis=1)))
        tested.append(dict(kind="prop", hex=seg.hex, type=seg.type, source=seg.source or seg.hex,
                           heard_s=float(tseg.t[k] + r / C - start), z=float(zs.max()), zs=zs,
                           shift_s=float(ev.SLACK_SHIFTS[int(np.argmax(zs))]), r=float(r), seg=tseg))
    best = {}
    for e in tested:
        if e["source"] not in best or e["z"] > best[e["source"]]["z"]:
            best[e["source"]] = e
    dropped = [e for e in tested if best[e["source"]] is not e]
    tested = list(best.values())
    llr, credited, shadowed = prop_evidence([(e["heard_s"], e["z"], e["r"], e["zs"]) for e in tested], p_chance, exclusive_s)
    for i, e in enumerate(tested):
        e["heard"] = i in credited
        e["points"] = float(llr[i])
        e["note"] = "z > 4 but its sweep is claimed by a stronger flight: left out" if i in shadowed else ""
    for e in dropped:
        e.update(heard=False, points=0.0, note="same sound source as a stronger piece / aircraft")
    # jets: the loudness evidence is one point-process likelihood ratio (earshot.evidence.jet_llr), which does not
    # split exactly into per-jet terms; each jet is listed with its detection probability and timing, and the
    # total is one "loudness" term
    dur = float(ld.t[-1])
    llr, n_jets, explained = jet_score(ld, jets, O, start)
    for seg in jets:
        h, r = heard_cpa(seg, O, C)
        h -= start
        if r > ev.JET_R or not (-5 * ev.TIME_B <= h <= dur + 5 * ev.TIME_B):
            continue
        hit = bool(np.any(np.abs(ld.peaks - h) < ev.TIME_SLACK))
        tested.append(dict(kind="jet", hex=seg.hex, type=seg.type, heard_s=float(h), z=np.nan, r=float(r), heard=hit,
                           points=0.0, p_detect=float(ev.p_jet(r)), note="loudness peak" if hit else ""))
    tested.append(dict(kind="loudness", hex="", type="", heard_s=np.nan, z=np.nan, r=np.nan, heard=False,
                       points=float(llr), note=f"point-process LLR: {n_jets} jets, {explained:.1f} of "
                                               f"{len(ld.peaks)} peaks explained"))
    return tested + dropped


def strong_sweeps(sp, R=None, min_gap_s=20.0):
    """(time in recording, z) of the strongest flyby-curve detections, strongest first."""
    R = curve_map(sp) if R is None else R
    m = R.max(0)
    dt = sp.t[1] - sp.t[0]
    out = []
    for i in np.argsort(-m):
        if m[i] < STRONG_Z:
            break
        if all(abs(sp.t[i] - t) > min_gap_s for t, _ in out):
            out.append((float(sp.t[i]), float(m[i])))
    return out


def best_f0(sp, logpow, seg, O, start):
    """f0 whose curve is brightest (for drawing only)."""
    lr, r = predict_curve(seg, O, start, sp.t, c=C)
    m = np.isfinite(lr) & (r < max(1500.0, 2.0 * np.nanmin(r)))
    if m.sum() < 20:
        return None, lr, m
    grid = np.arange(40.0, 300.0, 1.0)
    b = [_brightness(logpow, sp, sp.t[m], lr[m], np.array([f])) for f in grid]
    return float(grid[int(np.argmax(b))]), lr, m


def plot_data(sp, logpow, points, sweeps, path):
    """Everything the figure shows, saved so it can be redrawn with scripts/plot_explain.py."""
    from plot_explain import save
    f_sub, t_sub, W = sp.window(0, sp.t[-1], 40.0, 450.0)
    pts = []
    for p in points:
        curves = []
        for e in p["terms"]:
            if e["kind"] != "prop" or e.get("note", "").startswith("same sound"):
                continue
            d = e.get("shift_s", 0.0)  # drawn where its best timing shift puts it
            f0, lr, m = best_f0(sp, logpow, e["seg"], p["O"], p["start"] + d)
            if f0 is not None:
                curves.append(dict(t=sp.t[m], f=f0 * np.exp(lr[m]), heard=e["heard"], label_t=e["heard_s"] - d,
                                   label=f"{e['type'] or '?'} {e['r'] / 1000:.1f}km z{e['z']:.1f}{d:+.0f}s {e['points']:+.1f}"))
        pts.append(dict(name=p["name"], curves=curves, unexplained=p["unexplained"],
                        jets=[(e["heard_s"], e["heard"]) for e in p["terms"] if e["kind"] == "jet"],
                        title=f"{p['name']}: score {p['score']:.1f}  ({p['lat']:.5f}, {p['lon']:.5f}, start {p['start']:.0f})"))
    save(path, f_sub, t_sub, 10 * np.log10(np.maximum(W, 1e-3)), pts, sweeps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", nargs="?")
    ap.add_argument("loudness", nargs="?")
    ap.add_argument("day", nargs="?")
    ap.add_argument("--case", help="an e5c case directory: truth and the search's winner, files found automatically")
    ap.add_argument("--center", nargs=2, type=float)
    ap.add_argument("--half-km", type=float, default=30.0)
    ap.add_argument("--t-from", type=float, help="the search's start window (flight tracks are cut the same way)")
    ap.add_argument("--t-to", type=float)
    ap.add_argument("--point", nargs=4, action="append", metavar=("NAME", "LAT", "LON", "START"), default=[])
    ap.add_argument("--out", help="output prefix (default: <spectrogram dir>/explain)")
    ap.add_argument("--chance-from", help="a search's tbd.json: use its chance-rate table for this recording "
                    "(default: measured here, starts within 5 min of the points)")
    a = ap.parse_args()
    if a.case:
        from e2_real_traffic import REGIONS
        d = a.case.rstrip("/")
        t = json.load(open(d + ".json"))
        a.spec, a.loudness = f"{d}/spec.npz", f"{d}/loudness.npz"
        a.day = a.day or "data/adsb_20250715_conus_low.parquet"
        a.center = REGIONS[os.path.basename(d).split("_", 1)[1]][:2]
        tbd_path = f"{d}/tbd/tbd.json" if os.path.exists(f"{d}/tbd/tbd.json") else f"{d}/tbd_t5/tbd.json"
        w = json.load(open(tbd_path))["best"]
        a.chance_from = a.chance_from or tbd_path
        a.t_from, a.t_to = t["start"] - 3600.0, t["start"] + 3600.0  # as e5_blind_synthetic.py (--window-h 1)
        a.point = [("truth", t["lat"], t["lon"], t["start"]), ("winner", w["lat"], w["lon"], w["start"])] + a.point
    lat0, lon0 = a.center
    pts = [(n, float(la), float(lo), float(s)) for n, la, lo, s in a.point]
    sp = Spectrogram.load(a.spec)
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(a.loudness)
    ground = float(elevation(lat0, lon0))
    dur = float(sp.t[-1])
    a.t_from = min(p[3] for p in pts) if a.t_from is None else a.t_from
    a.t_to = max(p[3] for p in pts) if a.t_to is None else a.t_to
    t0, t1 = a.t_from - 400, a.t_to + dur + 400  # as tbd_search.py
    dlat, dlon = (a.half_km + 15) / 111.0, (a.half_km + 15) / (111.0 * np.cos(np.deg2rad(lat0)))
    df = pd.read_parquet(a.day, filters=[("lat", ">=", lat0 - dlat), ("lat", "<=", lat0 + dlat), ("lon", ">=", lon0 - dlon),
                                         ("lon", "<=", lon0 + dlon), ("t", ">=", t0 - 60), ("t", "<=", t1 + 60)])
    segs = flights(df, lat0, lon0, a.half_km, t0, t1, ground_m=ground, keep=("prop", "rotor", "unknown", "jet"))
    props = [s for s in segs if engine_class(s.type) != "jet"]
    jets = [s for s in segs if engine_class(s.type) == "jet"]
    sweeps = strong_sweeps(sp)
    # chance rate of the tonal test on this recording: from the search's result if given, else measured here
    if a.chance_from:
        pc = np.array(json.load(open(a.chance_from))["p_chance"]["table"])
    else:
        pc = np.array(calibrate_chance(sp, logpow, props, a.t_from - 300, a.t_to + 300)["table"])
    print("chance rate of one test by range (upper 95 %): " + "  ".join(f"{100 * v:.2f}%" for v in pc))
    out = []
    for name, la, lo, st in pts:
        x, y = project(np.array([la]), np.array([lo]), lat0, lon0)
        O = np.array([x[0], y[0], 1.5])
        tm = terms(sp, logpow, ld, props, jets, O, st, p_chance=pc)
        heard_t = [e["heard_s"] for e in tm if e["heard"] and e["kind"] == "prop"]
        unexplained = [t for t, _ in sweeps if not any(abs(t - h) < EXPLAIN_S for h in heard_t)]
        out.append(dict(name=name, lat=la, lon=lo, start=st, O=O, score=sum(e["points"] for e in tm), terms=tm,
                        unexplained=unexplained))
    for p in out:
        print(f"\n== {p['name']}  score {p['score']:.2f}  at ({p['lat']:.5f}, {p['lon']:.5f}) start {p['start']:.0f}")
        print(f"   {'kind':4s} {'type':5s} {'hex':8s} {'range':>7s} {'heard at':>8s} {'z':>6s} {'heard':>5s} {'points':>7s}  note")
        for e in sorted(p["terms"], key=lambda e: -abs(e["points"])):
            print(f"   {e['kind']:4s} {e['type'] or '?':5s} {e['hex']:8s} {e['r']:6.0f}m {e['heard_s']:7.0f}s {e['z']:6.1f} "
                  f"{'yes' if e['heard'] else 'no':>5s} {e['points']:+7.2f}  "
                  f"{shift_note(e)}{e['note']}")
        print(f"   strong sweeps (z > {STRONG_Z:g}) not explained here: "
              f"{[f'{t:.0f}s z{z:.0f}' for t, z in sweeps if t in p['unexplained']]} of {len(sweeps)}")
    prefix = a.out or os.path.join(os.path.dirname(a.spec), "explain")
    from plot_explain import draw
    plot_data(sp, logpow, out, sweeps, prefix + "_plot.npz")
    draw(prefix + "_plot.npz", prefix + ".png")
    for p in out:
        p.pop("O")
        for e in p["terms"]:
            e.pop("seg", None)
            if "zs" in e:
                e["zs"] = [float(v) if np.isfinite(v) else None for v in e["zs"]]
    json.dump(dict(points=out, strong_sweeps=sweeps), open(prefix + ".json", "w"), indent=1)
    print(f"\nwrote {prefix}.png, {prefix}.json, {prefix}_plot.npz (redraw: python scripts/plot_explain.py "
          f"{prefix}_plot.npz --out NEW.png)")


if __name__ == "__main__":
    main()
