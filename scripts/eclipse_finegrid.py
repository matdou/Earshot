"""Eclipse site: a fine position grid (100 m, +-1 km around the volunteers' point) judged with detector v2 on the 4 h of
audio, every point with the same thresholds, to measure how wide the position peak is (not just where its top is).

Per point: every close low pass (within 5 km) is tested at clock offsets -10..+10 s (0.5 s) and at 24 wrong offsets
(150-900 s either side). Thresholds per class = 95th percentile of z at the wrong offsets of all points; score =
passes heard at the best clock offset. Reported: the best point, and the extent (east-west, north-south) of the points
within 1 and 2 passes of the best. Leave one hour out: the place found without an hour, ranked on that
hour alone among all grid points (p), and the volunteers' point's rank for comparison.
Output: results/eclipse_compare/fine_<esid>.npz, fine_<esid>.json (offsets in m east/north of the volunteers' point; no
coordinates); drafts/figures/fig_eclipse_fine_<esid>.png. Rows are cached in data/eclipse_pilot/fine_cache/ (resumable).
Placement mode (--half 3000 --step 250 --tag place, the v2 rewrite of scripts/eclipse_joint.py): a wider grid, the
clock window centred on --clock (s, per site: esid:s,...; default 0); an hour is confirmed when the place chosen
without it ranks in the best 5 % of its own map (p_mid <= 0.05, ties counted half), the site is placed when >= 3 of
its 4 hours are (the rule of scripts/eclipse_joint.py). Outputs fine_<tag>_<esid>.*. found_gt.csv is only written with --write-gt.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/eclipse_finegrid.py PLACES.json --sites 755,912 [--procs 4]
       [--half 1000 --step 100 --clock 755:0,912:-3 --tag place]
"""
import argparse
import json
import multiprocessing as mp
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from earshot import datasets as DS  # noqa: E402
from earshot import contrast as CT  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "results/eclipse_compare"
SEARCH = ROOT / "results/eclipse_search"  # scripts/eclipse_search.py
NEAR = np.arange(-10.0, 10.0 + 1e-6, 0.5)
WRONG = np.concatenate([-np.linspace(150, 900, 12), np.linspace(150, 900, 12)])
D = np.arange(-1000.0, 1000.0 + 1e-6, 100.0)
G = {}


def load(esid):
    sp, segs, _, t0 = DS.eclipse(esid)
    G.update(sp=sp, segs=segs, t0=t0 + G.get("center", 0.0), wav=DS.eclipse_audio(esid).name)  # clocks relative to center


def row(i):
    """z of every pass at every point of grid row i (dx = D[i]), cached."""
    f = G["cache"] / f"row_{i:02d}.pkl"
    if f.exists():
        out = pickle.load(open(f, "rb"))
        if all(len(r) == 3 for pt in out for r in pt):  # older caches lack the heard time
            return out
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    sp, segs, t0 = G["sp"], G["segs"], G["t0"]
    shifts = np.concatenate([NEAR, WRONG])
    out = []
    for dy in D:
        O = np.array([D[i], dy, 1.5])
        rows = []
        for seg, sl, th in CT.passes(segs, O, t0, float(sp.t[-1]), **CT.FAR):
            c = CT.detector_class(seg.type)
            if c in ("jet", "prop", "rotor"):
                z = CT.z_at(sp, seg, O, t0, c, shifts, rules=False)
                if z is not None:
                    rows.append((c, z.astype(np.float32), th))
        out.append(rows)
    pickle.dump(out, open(f, "wb"))
    print(f"row {i} done", flush=True)
    return out


def found_gt_row(esid, H, Cb):
    """The place used as ground truth: centre of the largest connected region within 1 pass of the best (the single
    best cell is one of many ties); the clock: median of the best clock offsets in that region."""
    from scipy import ndimage
    m = H >= H.max() - 1
    lab, n = ndimage.label(m)
    big = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    X, Y = np.meshgrid(D, D, indexing="ij")
    c0 = len(D) // 2
    clock = float(np.median(Cb[big]))
    st = datetime.fromtimestamp(G.get("t0", 0.0) + clock, timezone.utc)
    clock += G.get("center", 0.0)
    return dict(esid=esid, dx_m=round(float(X[big].mean())), dy_m=round(float(Y[big].mean())),
                start_utc=st.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " UTC", file_start=G.get("wav", "")[:15], clock_s=clock, pos_sd_east_m=round(float(X[big].std())),
                pos_sd_north_m=round(float(Y[big].std())),
                clock_range_s=f"{Cb[big].min():+.1f}..{Cb[big].max():+.1f}", heard=int(np.median(H[big])),
                heard_volunteers_point=int(H[c0, c0]), cells=int(big.sum()),
                method="centre of the main region within 1 pass of the best, 100 m grid +-1 km; clock = median of its best clock offsets",
                source=f"results/eclipse_compare/fine_{esid}.json")


def loho(R, thr):
    """Leave one hour out: the place found from the other hours (centre of the main region within 1 pass of their
    best), then judged on the left-out hour alone: its rank among all grid points, p = (1 + points scoring higher) /
    (points + 1) (ties count for the place), and the volunteers' point's p for comparison."""
    hours = sorted({int(th // 3600) for rr in R for pt in rr for _, _, th in pt})
    out = []
    for h in hours:
        Hin, Hout = np.zeros((len(D), len(D))), np.zeros((len(D), len(D)))
        for i, rr in enumerate(R):
            for j, pt in enumerate(rr):
                a = [(c, z) for c, z, th in pt if int(th // 3600) != h]
                b = [(c, z) for c, z, th in pt if int(th // 3600) == h]
                Hin[i, j] = max(sum((z[:len(NEAR)] > thr[c]).astype(float) for c, z in a)) if a else 0
                Hout[i, j] = max(sum((z[:len(NEAR)] > thr[c]).astype(float) for c, z in b)) if b else 0
        g = found_gt_row(0, Hin, np.zeros_like(Hin))
        i, j = int(np.argmin(np.abs(D - g["dx_m"]))), int(np.argmin(np.abs(D - g["dy_m"])))
        c0 = len(D) // 2
        p = lambda v: float((1 + (Hout > v).sum()) / (Hout.size + 1))
        pm = lambda v: float((1 + (Hout > v).sum() + 0.5 * ((Hout == v).sum() - 1)) / (Hout.size + 1))  # ties half
        out.append(dict(hour=h, dx_m=g["dx_m"], dy_m=g["dy_m"], heard_out=int(Hout[i, j]), heard_out_best=int(Hout.max()),
                        heard_out_volunteers=int(Hout[c0, c0]), p=p(Hout[i, j]), p_volunteers=p(Hout[c0, c0]),
                        p_mid=pm(Hout[i, j]), p_mid_volunteers=pm(Hout[c0, c0])))
    return out


def extent(mask):
    ii, jj = np.nonzero(mask)
    return [float(D[ii].min()), float(D[ii].max())], [float(D[jj].min()), float(D[jj].max())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("places")
    ap.add_argument("--sites", default="755")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--half", type=float, default=1000.0)
    ap.add_argument("--step", type=float, default=100.0)
    ap.add_argument("--clock", default="", help="esid:s,... centre of the clock window per site (default 0)")
    ap.add_argument("--tag", default="", help="output fine_<tag>_<esid>.* instead of fine_<esid>.*")
    ap.add_argument("--write-gt", action="store_true", help="also replace the site's row of found_gt.csv by the audio place "
                    "(off: found_gt.csv is frozen, it uses the volunteers' point; see results/eclipse_compare/README.md)")
    a = ap.parse_args()
    global D
    D = np.arange(-a.half, a.half + 1e-6, a.step)
    a.centers = {int(k): float(v) for k, v in (x.split(":") for x in a.clock.split(",") if x)}
    for esid in [int(x) for x in a.sites.split(",") if x]:
        one(a, esid)


def one(a, esid):
    G["center"] = a.centers.get(esid, 0.0)
    grid = "" if (a.half, a.step) == (1000.0, 100.0) and not G["center"] else f"_{a.half:.0f}_{a.step:.0f}_c{G['center']:+g}"
    G["cache"] = DS.ECLIPSE / "fine_cache" / f"{esid}{grid}"
    name = f"fine_{a.tag}_{esid}" if a.tag else f"fine_{esid}"
    G["cache"].mkdir(parents=True, exist_ok=True)
    load(esid)
    with mp.get_context("fork").Pool(a.procs) as pool:
        R = pool.map(row, range(len(D)), chunksize=1)
    allrows = [r[:2] for rr in R for pt in rr for r in pt]
    thr = {}
    for c in {c for c, _ in allrows}:
        w = np.concatenate([z[len(NEAR):] for k, z in allrows if k == c])
        thr[c] = float(np.percentile(w[np.isfinite(w)], 95))
    H = np.zeros((len(D), len(D)))
    Cb = np.zeros((len(D), len(D)))
    for i, rr in enumerate(R):
        for j, pt in enumerate(rr):
            n = sum((z[:len(NEAR)] > thr[c]).astype(float) for c, z, _ in pt) if pt else np.zeros(len(NEAR))
            H[i, j], Cb[i, j] = n.max(), NEAR[int(np.argmax(n))] + G["center"]
    i, j = np.unravel_index(int(np.argmax(H)), H.shape)
    c0 = len(D) // 2
    J = json.load(open(a.places)).get(str(esid))
    res = dict(esid=esid, grid_m=a.step, half_m=a.half, clock_center_s=G["center"], thresholds=thr, best_dx_m=float(D[i]), best_dy_m=float(D[j]),
               heard_best=int(H[i, j]), clock_best_s=float(Cb[i, j]), heard_volunteers=int(H[c0, c0]),
               within1_east=extent(H >= H.max() - 1)[0], within1_north=extent(H >= H.max() - 1)[1],
               within2_east=extent(H >= H.max() - 2)[0], within2_north=extent(H >= H.max() - 2)[1],
               points_within1=int((H >= H.max() - 1).sum()), points_within2=int((H >= H.max() - 2).sum()))
    np.savez(OUT / f"{name}.npz", offsets_m=D, heard=H, clock_s=Cb)
    res["leave_one_hour_out"] = L = loho(R, thr)
    res["hours_confirmed"] = sum(h["p_mid"] <= 0.05 for h in L)
    res["placed"] = bool(len(L) >= 4 and res["hours_confirmed"] >= 3)
    res["passes"] = int(max(len(pt) for rr in R for pt in rr))
    gt = found_gt_row(esid, H, Cb)
    res["found_gt"] = gt
    if a.write_gt:
        F = OUT / "found_gt.csv"
        old = pd.read_csv(F) if F.exists() else pd.DataFrame()
        old = old[old.esid != esid] if len(old) else old
        pd.concat([old, pd.DataFrame([gt])]).sort_values("esid").to_csv(F, index=False)
    json.dump(res, open(OUT / f"{name}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(H.T, origin="lower", extent=[D[0] - a.step / 2, D[-1] + a.step / 2] * 2, cmap="Greys")
    fig.colorbar(im, ax=ax, label="passes heard (v2, best clock within +-10 s)")
    ax.contour(D, D, H.T, levels=[H.max() - 2.5, H.max() - 1.5], colors=["#f4b400", "#e8432e"], linewidths=1.2)
    ax.plot(0, 0, "o", ms=9, mfc="#7f8c8d", mec="white", label=f"volunteers' point: {int(H[c0, c0])}")
    ax.plot(D[i], D[j], "*", ms=14, mfc="#e8432e", mec="white", label=f"best: {int(H[i, j])} ({D[i]:+.0f}, {D[j]:+.0f} m)")
    o = SEARCH / f"site_{esid}_{DS.ECLIPSE_HOURS}h.json"
    oo = json.load(open(o)) if o.exists() else None
    if oo and max(abs(oo["best_dx_m"]), abs(oo["best_dy_m"])) <= a.half:
        ax.plot(oo["best_dx_m"], oo["best_dy_m"], "o", ms=9, mfc="#f47230", mec="white", label="our coarse search")
    if J and max(map(abs, J["all"])) <= a.half:
        ax.plot(*J["all"], "o", ms=9, mfc="#257de0", mec="white", label="earlier search")
    ax.set_xlim(-a.half - a.step, a.half + a.step)
    ax.set_ylim(-a.half - a.step, a.half + a.step)
    ax.set_xlabel("m east of the volunteers' point")
    ax.set_ylabel("m north")
    ax.set_title(f"ESID {esid}: {a.step:.0f} m grid; red: within 1 pass of the best, yellow: within 2", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / f"drafts/figures/fig_eclipse_{name}.png", dpi=150)


if __name__ == "__main__":
    main()
