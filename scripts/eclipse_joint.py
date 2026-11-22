"""Real public recordings: how precisely do several hours of one fixed recorder agree on where it is?

A recorder does not move, and each hour hears different aircraft. For a site cut into hour-long pieces
(`--parts`, cut by halves()), with one clock offset for the whole file:
  1. each piece's score map on a grid around the reported coordinates (earshot.locate.full_score, the chance
     table measured on that piece);
  2. leave one hour out: the best place of the sum of the other hours' maps is ranked among all the cells of the
     left-out hour's map. The left-out hour played no part in choosing that place, so
         p = (1 + cells scoring at least as high) / (cells + 1)
     is roughly the chance that a place picked without it fits it this well (a rank over places at the right
     time; approximate, because cells see different traffic and are not exchangeable. The exact test of a place
     against wrong times and wrong places is `python -m earshot verify`);
  3. precision: the distances between the leave-one-out places, and from each hour's own best place to the best
     place of all hours together.
The clock offset is the one that maximises the summed score at the best place (one scan, then the maps are
recomputed if it moved by more than 2 s).
`--offset-m` is a control: with the grid centred elsewhere the best place must stay where it was.
Writes results/eclipse_joint/<site>.json, <site>_maps.npz and <site>.png.

Usage: python scripts/eclipse_joint.py --site 755 [--tag 4h --parts 4 --radius-km 5 --grid-m 250 --procs 1]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from earshot import locate as L  # noqa: E402
from earshot.adsb import engine_class, flights, load_box  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.terrain import elevation  # noqa: E402

P = {}  # the pieces (set before the pool forks)
PILOT_SITES = "data/eclipse_pilot/sites.csv"  # volunteer coordinates: local only, not in git
MORE_SITES = "data/eclipse_more/sites.csv"  # sites added by scripts/eclipse_more.py (coordinates: not in git)


def site_row(site):
    """The site's row (esid, lat, lon, daytime_wav, zenodo_record_id): the pilot's sites.csv, else the list
    scripts/eclipse_more.py keeps under data/. Returns (row, is_pilot)."""
    s = pd.read_csv(PILOT_SITES).set_index("esid")
    if site in s.index:
        return s.loc[site], True
    return pd.read_csv(MORE_SITES).set_index("esid").loc[site], False


def halves(npz, work, parts=2):
    """Write the recording cut into `parts` equal pieces as recording directories; returns [(dir, offset of its
    first sample in the file, its length)]."""
    sp = Spectrogram.load(str(npz))
    ld = Loudness.load(str(npz)[:-4] + "_loud.npz")
    edges = np.linspace(0.0, float(sp.t[-1]) + 1.0, parts + 1)
    out = []
    for name, lo, hi in [("ABCDEFGH"[i], edges[i], edges[i + 1]) for i in range(parts)]:
        d = work / name
        d.mkdir(parents=True, exist_ok=True)
        m = (sp.t >= lo) & (sp.t < hi)
        Spectrogram(f=sp.f, t=sp.t[m] - sp.t[m][0], P=sp.P[:, m], W=sp.W[:, m]).save(str(d / "spec.npz"))
        ml = (ld.t >= lo) & (ld.t < hi)
        Loudness(t=ld.t[ml] - ld.t[ml][0], db=ld.db[ml], peaks=ld.peaks[(ld.peaks >= lo) & (ld.peaks < hi)] - lo).save(str(d / "loudness.npz"))
        out.append((d, float(sp.t[m][0]), float(sp.t[m][-1] - sp.t[m][0])))
    return out


def load_pieces(site, day="data/adsb_20240408_conus_low.parquet", data="data/eclipse_pilot", tag="4h", parts=4, radius_km=5.0):
    """Fill P with the hour-long pieces of a site (spectrogram, loudness, traffic, chance table, start time).
    Returns (the site's row of sites.csv, clock offsets found by earlier per-piece searches, if any)."""
    s = site_row(site)[0]
    wav = str(s.daytime_wav)[:-4]
    t_file = datetime.strptime(wav, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    work = Path(data) / f"ESID_{site}" / f"split_{tag}_{parts}"
    if not (work / "ABCDEFGH"[parts - 1] / "piece.json").exists():  # cut the pieces (no search needed here)
        for d, off, dur in halves(Path(data) / f"ESID_{site}" / f"{wav}_{tag}.npz", work, parts):
            json.dump([off, dur], open(d / "piece.json", "w"))
    ground = float(elevation(s.lat, s.lon))
    half = radius_km + 9.0
    clocks = []
    for k in range(parts):
        d = work / "ABCDEFGH"[k]
        off, dur = json.load(open(d / "piece.json"))
        sp = Spectrogram.load(str(d / "spec.npz"))
        t0 = t_file + off
        segs = flights(load_box(day, s.lat, s.lon, half, t0 - 2300, t0 + dur + 2300), s.lat, s.lon, half, t0 - 2300, t0 + dur + 2300,
                       ground_m=ground, keep=("prop", "rotor", "unknown", "jet"))
        props = [x for x in segs if engine_class(x.type) != "jet"]
        logpow = np.log(np.maximum(sp.W, 1e-3))
        tbd = d / "search" / "tbd.json"
        if tbd.exists():
            r = json.load(open(tbd))
            pc = np.array(r["p_chance"]["table"])
            clocks.append(r["best"]["start"] - t0)
        else:
            cal = d / "chance.json"  # measured once per piece
            if not cal.exists():
                json.dump(L.calibrate_chance(sp, logpow, props, t0 - 1800, t0 + 1800), open(cal, "w"), default=float)
            pc = np.array(json.load(open(cal))["table"])
        P[k] = dict(sp=sp, logpow=logpow, ld=Loudness.load(str(d / "loudness.npz")), props=props,
                    jets=[x for x in segs if engine_class(x.type) == "jet"], pc=pc, t0=t0)
        print(f"piece {'ABCDEFGH'[k]}: {len(props)} props, {len(P[k]['jets'])} jets in the area", flush=True)
    return s, clocks


def piece_score(job):
    k, x, y, clock = job
    p = P[k]
    return float(L.full_score(p["sp"], p["logpow"], p["ld"], p["props"], p["jets"], np.array([x, y, 1.5]), p["t0"] + clock,
                              p_chance=p["pc"])[0])


def maps(pool, grid, clock):
    jobs = [(k, x, y, clock) for k in sorted(P) for x, y in grid]
    return np.array(pool.map(piece_score, jobs, chunksize=64)).reshape(len(P), len(grid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=int, required=True)
    ap.add_argument("--day", default="data/adsb_20240408_conus_low.parquet")
    ap.add_argument("--data", default="data/eclipse_pilot")
    ap.add_argument("--tag", default="4h")
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--radius-km", type=float, default=5.0)
    ap.add_argument("--grid-m", type=float, default=250.0)
    ap.add_argument("--clock", type=float, help="clock offset to start from (default: median of the pieces' searches)")
    ap.add_argument("--offset-m", type=float, nargs=2, default=[0.0, 0.0], metavar=("EAST", "NORTH"),
                    help="centre the grid this far from the reported position (control: the best place must not follow the grid)")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", default="results/eclipse_joint")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s, clocks = load_pieces(a.site, a.day, a.data, a.tag, a.parts, a.radius_km)
    h = a.radius_km * 1000.0
    xs = np.arange(-h, h + 1, a.grid_m)
    grid = np.array([(x + a.offset_m[0], y + a.offset_m[1]) for y in xs for x in xs])
    clock = a.clock if a.clock is not None else float(np.median(clocks)) if clocks else 0.0
    scan = np.arange(-30.0, 31.0, 2.0)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for it in range(3):
            M = maps(pool, grid, clock)
            bx, by = grid[int(np.argmax(M.sum(0)))]
            cs = np.array(pool.map(piece_score, [(k, bx, by, clock + c) for c in scan for k in sorted(P)])).reshape(len(scan), len(P))
            best = clock + float(scan[int(np.argmax(cs.sum(1)))])
            print(f"pass {it + 1}: clock {clock:+.0f} s, best place ({bx:+.0f}, {by:+.0f}) m, summed score {M.sum(0).max():.1f}; "
                  f"best clock at that place {best:+.0f} s", flush=True)
            if abs(best - clock) <= 2.0:
                break
            clock = best
    n, tot = len(P), M.sum(0)
    j_all = int(np.argmax(tot))
    own = [int(np.argmax(M[k])) for k in range(n)]
    loo = []
    for k in range(n):
        j = int(np.argmax(tot - M[k]))
        loo.append(dict(left_out="ABCDEFGH"[k], x=float(grid[j][0]), y=float(grid[j][1]), score_on_left_out=float(M[k, j]),
                        best_on_left_out=float(M[k].max()), p=float((1 + np.sum(M[k] >= M[k, j])) / (len(grid) + 1)),
                        to_all_m=float(np.hypot(*(grid[j] - grid[j_all]))),
                        own_to_loo_m=float(np.hypot(*(grid[own[k]] - grid[j])))))
    R = 6371000.0
    ll = lambda x, y: (float(s.lat + np.rad2deg(y / R)), float(s.lon + np.rad2deg(x / (R * np.cos(np.deg2rad(s.lat))))))
    lx = np.array([[q["x"], q["y"]] for q in loo])
    res = dict(site=f"ESID_{a.site:04d}", clock_s=clock, grid_m=a.grid_m, radius_km=a.radius_km, cells=len(grid),
               all=dict(x=float(grid[j_all][0]), y=float(grid[j_all][1]), lat=ll(*grid[j_all])[0], lon=ll(*grid[j_all])[1],
                        score=float(tot[j_all]), from_reported_m=float(np.hypot(*grid[j_all])),
                        within_2_points_m=float(np.max(np.hypot(*(grid[tot >= tot[j_all] - 2.0] - grid[j_all]).T)))),
               own=[dict(piece="ABCDEFGH"[k], x=float(grid[own[k]][0]), y=float(grid[own[k]][1]), score=float(M[k].max()),
                         to_all_m=float(np.hypot(*(grid[own[k]] - grid[j_all]))), score_at_all=float(M[k, j_all]),
                         score_near_reported=float(M[k, int(np.argmin(np.hypot(*grid.T)))])) for k in range(n)],
               leave_one_out=loo,
               loo_spread_m=float(max(np.hypot(*(lx[i] - lx[j])) for i in range(n) for j in range(n))))
    if not site_row(a.site)[1]:  # sites beyond the pilot: offsets from the reported point only, no coordinates in results/
        del res["all"]["lat"], res["all"]["lon"]
    tag = ("" if not any(a.offset_m) else "_offset%+d%+d" % tuple(a.offset_m)) + (
        "" if (a.grid_m, a.radius_km) == (250.0, 5.0) else "_grid%d" % a.grid_m)
    res["site"] += tag
    res["grid_offset_m"] = list(a.offset_m)
    json.dump(res, open(f"{a.out}/{res['site']}.json", "w"), indent=1)
    np.savez_compressed(f"{a.out}/{res['site']}_maps.npz", M=M.astype(np.float32), grid=grid, xs=xs, clock=clock)
    print(json.dumps(res["all"]))
    for q, o in zip(loo, res["own"]):
        print(f"  without {q['left_out']}: best place ({q['x']:+.0f}, {q['y']:+.0f}) m, {q['to_all_m']:.0f} m from the all-hours place; on "
              f"{q['left_out']} it scores {q['score_on_left_out']:.1f} (best cell of {q['left_out']} {q['best_on_left_out']:.1f}), "
              f"p = {q['p']:.4f}; {q['left_out']}'s own best place is {q['own_to_loo_m']:.0f} m from it")
    if not any(a.offset_m):
        plot(res, M, xs, a.out)


def plot(res, M, xs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(M)
    fig, ax = plt.subplots(1, n + 1, figsize=(3.6 * (n + 1), 3.9), constrained_layout=True)
    ext = [xs[0] / 1e3, xs[-1] / 1e3, xs[0] / 1e3, xs[-1] / 1e3]
    panels = [(M.sum(0), "all hours together")] + [(M[k], f"hour {'ABCDEFGH'[k]} alone") for k in range(n)]
    for a_, (m, title) in zip(ax, panels):
        g = m.reshape(len(xs), len(xs))
        im = a_.imshow(g, origin="lower", extent=ext, cmap="viridis", vmin=np.percentile(m, 50), vmax=m.max())
        a_.plot(0, 0, "w+", ms=10, mew=1.5)
        a_.plot(res["all"]["x"] / 1e3, res["all"]["y"] / 1e3, "o", mfc="none", mec="w", ms=9, mew=1.5)
        a_.set_title(title, fontsize=10)
        a_.set_xlabel("km east of the reported position")
        fig.colorbar(im, ax=a_, shrink=0.8, label="score")
    for k in range(n):
        q = res["leave_one_out"][k]
        ax[k + 1].plot(q["x"] / 1e3, q["y"] / 1e3, "rx", ms=8, mew=1.5)
    ax[0].set_ylabel("km north")
    fig.suptitle(f"{res['site']}: score of each place (+ reported position, o best place of all hours, x best place of the other hours)",
                 fontsize=10)
    fig.savefig(f"{out}/{res['site']}.png", dpi=130)


if __name__ == "__main__":
    main()
