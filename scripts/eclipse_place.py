"""Eclipse sites: where was the recording made? The map is `verify` run at every cell: at each point of a +-3 km grid
(250 m), every low pass within 5 km is tested with the detector exactly as for one place (earshot.contrast.z_at, its
rules, the current VERSION), at ONE clock for the whole recording (the site's clock centre) and at the 24 wrong clock
offsets. Threshold per class = 95th percentile of the wrong-offset z over the site (5 % false alarm). Score of a cell =
number of passes heard there. No weights, no fitted model.
Test (Jules' rule, as scripts/eclipse_joint.py): leave one hour out: best cell of the other hours, ranked in the
left-out hour's map (p_mid, ties half); hour confirmed when p_mid <= 0.05, site placed when >= 3 of its 4 hours are.
Clock centre per site: results/eclipse_compare/fine_place_<esid>.json clock_center_s (clear clock-scan peak, else 0).
Output: results/eclipse_v2/count_<version>_<esid>.json, count_<version>_summary.csv (offsets in m, no coordinates);
rows cached in data/eclipse_pilot/place_cache/<version>_<esid>/.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/eclipse_place.py [--sites 755,921] [--procs 4] [--version v2.1]
"""
import argparse
import json
import multiprocessing as mp
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from earshot import contrast as CT  # noqa: E402
from earshot import datasets as DS  # noqa: E402

OUT = ROOT / "results/eclipse_v2"
CLOCKS = ROOT / "results/eclipse_compare"
HALF, STEP = 3000.0, 250.0
D = np.arange(-HALF, HALF + 1e-6, STEP)
SHIFTS = np.r_[0.0, CT.WRONG]
G = {}


def clock_centre(esid):
    f = CLOCKS / f"fine_place_{esid}.json"
    return float(json.load(open(f))["clock_center_s"]) if f.exists() else 0.0


def row(i):
    """Per cell of grid row i: [(class, z at the clock then at the wrong offsets, heard time)], cached."""
    f = G["cache"] / f"row_{i:02d}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    warnings.simplefilter("ignore")
    sp, segs, t0 = G["sp"], G["segs"], G["t0"]
    out = []
    for dy in D:
        O = np.array([D[i], dy, 1.5])
        cell = []
        for seg, _, th in CT.passes(segs, O, t0, float(sp.t[-1]), **CT.FAR):
            c = CT.detector_class(seg.type)
            if c in CT.CLASSES:
                z = CT.z_at(sp, seg, O, t0, c, SHIFTS)
                if not np.isnan(z[0]):
                    cell.append((c, z.astype(np.float32), th))
        out.append(cell)
    pickle.dump(out, open(f, "wb"))
    return out


def p_mid(H, v):
    return float((1 + (H > v).sum() + 0.5 * ((H == v).sum() - 1)) / (H.size + 1))


def site(esid, procs):
    c0 = clock_centre(esid)
    sp, segs, _, t0 = DS.eclipse(esid)
    G.update(sp=sp, segs=segs, t0=t0 + c0, cache=DS.ECLIPSE / "place_cache" / f"{CT.VERSION}_{esid}_c{c0:+g}")
    G["cache"].mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(procs) as pool:
        R = pool.map(row, range(len(D)), chunksize=1)
    n = len(D)
    thr = {}
    for c in CT.CLASSES:
        w = np.concatenate([z[1:] for rr in R for cell in rr for k, z, _ in cell if k == c] or [np.zeros(0)])
        w = w[~np.isnan(w)]  # -inf (a rule failed: tested, not heard) counts as below
        if len(w):
            thr[c] = float(np.percentile(w, 95))
    heard = [[[(int(th // 3600), bool(z[0] > thr[k])) for k, z, th in cell] for cell in rr] for rr in R]
    hours = sorted({h for rr in heard for cell in rr for h, _ in cell})

    def hmap(keep):
        return np.array([[sum(1 for h, y in cell if y and keep(h)) for cell in rr] for rr in heard], float)

    loho = []
    for h in hours:
        Hin, Hout = hmap(lambda x: x != h), hmap(lambda x: x == h)
        a, b = np.unravel_index(int(np.argmax(Hin)), Hin.shape)
        loho.append(dict(hour=h, dx_m=float(D[a]), dy_m=float(D[b]), p_mid=round(p_mid(Hout, Hout[a, b]), 4),
                         p_mid_volunteers=round(p_mid(Hout, Hout[n // 2, n // 2]), 4)))
    H = hmap(lambda x: True)
    a, b = np.unravel_index(int(np.argmax(H)), H.shape)
    conf = sum(x["p_mid"] <= 0.05 for x in loho)
    res = dict(esid=esid, version=CT.VERSION, clock_center_s=c0, thresholds=thr, hours=len(loho), hours_confirmed=conf,
               placed=bool(len(loho) >= 4 and conf >= 3), heard_best=int(H[a, b]), heard_volunteers=int(H[n // 2, n // 2]),
               tested_volunteers=len(heard[n // 2][n // 2]), best_dx_m=float(D[a]), best_dy_m=float(D[b]),
               best_from_volunteers_m=round(float(np.hypot(D[a], D[b]))), cells_at_top=int((H == H.max()).sum()),
               leave_one_hour_out=loho)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"count_{CT.VERSION}_{esid}.json", "w"), indent=1)
    np.save(OUT / f"count_{CT.VERSION}_{esid}_map.npy", H.astype(np.int16))
    print(esid, "placed" if res["placed"] else "not placed", conf, "of", len(loho), [x["p_mid"] for x in loho],
          f"| best {res['best_from_volunteers_m']} m, heard {res['heard_best']} (volunteers' point {res['heard_volunteers']} of "
          f"{res['tested_volunteers']}), cells at top {res['cells_at_top']}", flush=True)
    return res


def summary():
    old = {s["site"]: s for s in json.load(open(ROOT / "results/ab_law_alt292/summary.json"))["sites"]}
    rows = []
    for f in sorted(OUT.glob(f"count_{CT.VERSION}_*.json")):
        r = json.load(open(f))
        o = old.get(r["esid"], {})
        rows.append(dict(esid=r["esid"], hours=r["hours_confirmed"], of=r["hours"], placed=r["placed"], best_m=r["best_from_volunteers_m"],
                         old_hours=o.get("hours_a"), old_placed=o.get("placed_a"), old_best_m=o.get("from_reported_a_m")))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / f"count_{CT.VERSION}_summary.csv", index=False)
    print(f"{CT.VERSION}: {len(S)} sites, {int(S.placed.sum())} placed, {int(S.hours.sum())} hours confirmed; old detector on the "
          f"same sites: {int(S.old_placed.fillna(False).sum())} placed, {int(S.old_hours.fillna(0).sum())} hours")
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--version", default=CT.VERSION)
    a = ap.parse_args()
    CT.use(a.version)
    sites = [int(s) for s in a.sites.split(",") if s] or DS.units("eclipse")
    for e in sites:
        site(int(e), a.procs)
    print(summary().to_string(index=False))


if __name__ == "__main__":
    main()
