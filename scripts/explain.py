"""Why does one (place, start) score higher than another? Per-flight breakdown and a picture.

For each point: every flight the score tests there (props within 9 km, jets within 3 km), where and when it
should be heard, whether the recording shows it (spatial z), and what it adds to the score. Also the
strongest sweeps in the recording and which point's flights explain them: the score never penalises a
point for leaving a strong sound unexplained, so this is where to look when a wrong point wins.

Usage:
  python scripts/explain.py --case results/e5c/case005_denver          (truth vs the search's winner)
  python scripts/explain.py SPEC LOUD DAY --center LAT LON --point NAME LAT LON START [--point ...]
Writes OUT.json and OUT.png (default: next to the spectrogram, explain.*).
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
from tbd_search import C, P_CHANCE, Z_FOUND, curve_map, flight_z, p_heard, trim  # noqa: E402
from earshot.adsb import engine_class, flights  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness, heard_cpa  # noqa: E402
from earshot.score import predict_curve  # noqa: E402
from earshot.terrain import elevation  # noqa: E402
from earshot.trackscore import _brightness  # noqa: E402
from earshot.traffic import project  # noqa: E402

STRONG_Z = 10.0  # curve-template z counted as a strong sweep
EXPLAIN_S = 10.0  # a strong sweep is explained by a heard flight whose closest approach is within this


def terms(sp, logpow, ld, props, jets, O, start, exclusive_s=20.0):
    """The terms full_score sums (same rules, same order), one dict per tested flight."""
    tested = []
    for seg in props:
        if np.linalg.norm(seg.xyz[:, :2] - O[:2], axis=1).min() > 9000:
            continue
        tseg = trim(seg, O)
        if len(tseg.t) < 3:
            continue
        z, r, _ = flight_z(sp, logpow, tseg, O, start)
        if not np.isfinite(z):
            continue
        k = int(np.argmin(np.linalg.norm(tseg.xyz - O, axis=1)))
        tested.append(dict(kind="prop", hex=seg.hex, type=seg.type, source=seg.source or seg.hex,
                           heard_s=float(tseg.t[k] + r / C - start), z=float(z), r=float(r), seg=tseg))
    best = {}
    for e in tested:
        if e["source"] not in best or e["z"] > best[e["source"]]["z"]:
            best[e["source"]] = e
    dropped = [e for e in tested if best[e["source"]] is not e]
    tested = list(best.values())
    credited = set()
    for i in sorted(range(len(tested)), key=lambda i: -tested[i]["z"]):
        if tested[i]["z"] > Z_FOUND and all(abs(tested[i]["heard_s"] - tested[j]["heard_s"]) > exclusive_s for j in credited):
            credited.add(i)
    for i, e in enumerate(tested):
        ph = p_heard(e["r"])
        e["heard"] = i in credited
        e["points"] = float(np.log(ph / P_CHANCE) if e["heard"] else np.log((1 - ph) / (1 - P_CHANCE)))
        e["note"] = "" if e["heard"] or e["z"] <= Z_FOUND else "z > 4 but its sweep is claimed by a stronger flight"
    for e in dropped:
        e.update(heard=False, points=0.0, note="same sound source as a stronger piece / aircraft")
    dur = ld.t[-1]
    for seg in jets:
        h, r = heard_cpa(seg, O, C)
        h -= start
        if r > 3000.0 or not (10.0 <= h <= dur - 10.0):
            continue
        hit = bool(np.any(np.abs(ld.peaks - h) < 10.0))
        tested.append(dict(kind="jet", hex=seg.hex, type=seg.type, heard_s=float(h), z=np.nan, r=float(r), heard=hit,
                           points=float(np.log(0.8 / 0.15) if hit else np.log(0.2 / 0.85)), note="loudness peak" if hit else ""))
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


def plot(sp, logpow, points, sweeps, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(points), 1, figsize=(16, 4.2 * len(points)), sharex=True, squeeze=False)
    f_sub, t_sub, W = sp.window(0, sp.t[-1], 40.0, 450.0)
    for ax, p in zip(axes[:, 0], points):
        ax.imshow(10 * np.log10(np.maximum(W, 1e-3)), aspect="auto", origin="lower", cmap="magma", vmin=-5, vmax=15,
                  extent=[t_sub[0], t_sub[-1], f_sub[0], f_sub[-1]])
        for e in p["terms"]:
            if e["kind"] != "prop" or e.get("note", "").startswith("same sound"):
                continue
            f0, lr, m = best_f0(sp, logpow, e["seg"], p["O"], p["start"])
            if f0 is None:
                continue
            col = "lime" if e["heard"] else "cyan"
            for h in (1, 2):
                ax.plot(sp.t[m], h * f0 * np.exp(lr[m]), color=col, lw=1.0, ls="-" if e["heard"] else "--", alpha=0.9)
            ax.text(e["heard_s"], 435, f"{e['type'] or '?'} {e['r'] / 1000:.1f}km z{e['z']:.1f} {e['points']:+.1f}",
                    color=col, fontsize=7, rotation=90, va="top")
        for e in p["terms"]:
            if e["kind"] == "jet":
                ax.axvline(e["heard_s"], color="white" if e["heard"] else "grey", lw=0.8, ls=":")
        for t, z in sweeps:
            ax.plot(t, 60, marker="v", color="red" if t in p["unexplained"] else "lime", ms=8)
        ax.set_ylim(40, 450)
        ax.set_ylabel("Hz")
        ax.set_title(f"{p['name']}: score {p['score']:.1f}  ({p['lat']:.5f}, {p['lon']:.5f}, start {p['start']:.0f})   "
                     f"solid green = heard, dashed cyan = not heard, white/grey dotted = jet peak yes/no, "
                     f"triangles = strong sweeps (red: unexplained here)", fontsize=9)
    axes[-1, 0].set_xlabel("time in recording (s)")
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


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
    a = ap.parse_args()
    if a.case:
        from e2_real_traffic import REGIONS
        d = a.case.rstrip("/")
        t = json.load(open(d + ".json"))
        a.spec, a.loudness = f"{d}/spec.npz", f"{d}/loudness.npz"
        a.day = a.day or "data/adsb_20250715_conus_low.parquet"
        a.center = REGIONS[os.path.basename(d).split("_", 1)[1]][:2]
        w = json.load(open(f"{d}/tbd/tbd.json"))["best"]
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
    out = []
    for name, la, lo, st in pts:
        x, y = project(np.array([la]), np.array([lo]), lat0, lon0)
        O = np.array([x[0], y[0], 1.5])
        tm = terms(sp, logpow, ld, props, jets, O, st)
        heard_t = [e["heard_s"] for e in tm if e["heard"] and e["kind"] == "prop"]
        unexplained = [t for t, _ in sweeps if not any(abs(t - h) < EXPLAIN_S for h in heard_t)]
        out.append(dict(name=name, lat=la, lon=lo, start=st, O=O, score=sum(e["points"] for e in tm), terms=tm,
                        unexplained=unexplained))
    for p in out:
        print(f"\n== {p['name']}  score {p['score']:.2f}  at ({p['lat']:.5f}, {p['lon']:.5f}) start {p['start']:.0f}")
        print(f"   {'kind':4s} {'type':5s} {'hex':8s} {'range':>7s} {'heard at':>8s} {'z':>6s} {'heard':>5s} {'points':>7s}  note")
        for e in sorted(p["terms"], key=lambda e: -abs(e["points"])):
            print(f"   {e['kind']:4s} {e['type'] or '?':5s} {e['hex']:8s} {e['r']:6.0f}m {e['heard_s']:7.0f}s {e['z']:6.1f} "
                  f"{'yes' if e['heard'] else 'no':>5s} {e['points']:+7.2f}  {e['note']}")
        print(f"   strong sweeps (z > {STRONG_Z:g}) not explained here: "
              f"{[f'{t:.0f}s z{z:.0f}' for t, z in sweeps if t in p['unexplained']]} of {len(sweeps)}")
    prefix = a.out or os.path.join(os.path.dirname(a.spec), "explain")
    plot(sp, logpow, out, sweeps, prefix + ".png")
    for p in out:
        p.pop("O")
        for e in p["terms"]:
            e.pop("seg", None)
    json.dump(dict(points=out, strong_sweeps=sweeps), open(prefix + ".json", "w"), indent=1)
    print(f"\nwrote {prefix}.png, {prefix}.json")


if __name__ == "__main__":
    main()
