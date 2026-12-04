"""Eclipse sites: placement score of detector v2 (frozen 2026-12-04, chosen on ESID 755, 756, 912, 921), from the rows
cached by scripts/eclipse_finegrid.py --tag place (z of every pass at every cell of +-3 km at 250 m; no audio redone).

Why a new score: v2 is a detector built to be tolerant (free f0, 6 harmonics, the whole pass), so a pass heard at the
right place is still above threshold from 1-2 km away (drafts/figures/fig_v2_plateau_912*.png); counting passes
above threshold gives flat maps. The score of a cell:
  sum over passes of  w * max(z - threshold, 0),   w = min(1, (1 km / slant)^2)
  - z at one clock for the whole map (the site's clock centre), not the best clock of each cell;
  - the same passes at every cell (those testable from the volunteers' point; a pass not testable at a cell adds 0);
  - slant = slant range at closest approach from the volunteers' point: distant passes, whose Doppler curve is shallow
    and fits from anywhere, weigh less.
Leave one hour out as scripts/eclipse_finegrid.py: the best cell of the other hours, ranked in the left-out hour's
map, p_mid (ties half); hour confirmed when p_mid <= 0.05, site placed when >= 3 of its 4 hours are.
Output: results/eclipse_v2/place_<esid>.json, place_summary.csv (with the old detector's result: results/ab_law_alt292
arm A); offsets in m, no coordinates.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/eclipse_place_v2.py [--sites 175,231] [--procs 2]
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from earshot import contrast as CT  # noqa: E402
from earshot import datasets as DS  # noqa: E402

PLACE = ROOT / "results/eclipse_compare"
OUT = ROOT / "results/eclipse_v2/archive"
NEAR = np.arange(-10.0, 10.0 + 1e-6, 0.5)  # clock offsets of the cached rows (scripts/eclipse_finegrid.py NEAR)
I0 = int(np.argmin(np.abs(NEAR)))
TUNED_ON = (755, 756, 912, 921)


def weight(slant_m):
    return min(1.0, (1000.0 / slant_m) ** 2)


def ids_at(sp, segs, O, t0):
    """Identity (hex@first time) and slant of the passes of a cell, in the order of the cached rows."""
    out = []
    for seg, s, th in CT.passes(segs, O, t0, float(sp.t[-1]), **CT.FAR):
        c = CT.detector_class(seg.type)
        if c in CT.CLASSES:
            st = CT.SETTINGS[c]
            if CT._window(sp, seg, O, t0, st["window"], st.get("half")) is not None:
                out.append((f"{seg.hex}@{seg.t[0]:.0f}", s))
    return out


def p_mid(H, v):
    return float((1 + (H > v).sum() + 0.5 * ((H == v).sum() - 1)) / (H.size + 1))


def site(esid):
    warnings.simplefilter("ignore")
    j = json.load(open(PLACE / f"fine_place_{esid}.json"))
    c0, thr = j["clock_center_s"], j["thresholds"]
    D = np.arange(-j["half_m"], j["half_m"] + 1e-6, j["grid_m"])
    n = len(D)
    cache = DS.ECLIPSE / "fine_cache" / f"{esid}_{j['half_m']:.0f}_{j['grid_m']:.0f}_c{c0:+g}"
    sp, segs, _, t0 = DS.eclipse(esid)
    t0 += c0
    ref = dict(ids_at(sp, segs, np.array([0.0, 0.0, 1.5]), t0))  # the passes used, and their weights
    wt = {i: weight(s) for i, s in ref.items()}
    M = {}  # (cell, id) -> (margin at the map's clock, hour)
    for a, dx in enumerate(D):
        rows = pickle.load(open(cache / f"row_{a:02d}.pkl", "rb"))
        for b, dy in enumerate(D):
            ids = ids_at(sp, segs, np.array([dx, dy, 1.5]), t0)
            assert len(ids) == len(rows[b]), (esid, a, b)
            for (i, _), (k, z, th) in zip(ids, rows[b]):
                if i in wt:
                    M[(a, b, i)] = (wt[i] * max(float(np.nan_to_num(z[I0], nan=-1e9)) - thr[k], 0.0), int(th // 3600))
    hour = {}
    for (a, b, i), (_, h) in M.items():
        hour.setdefault(i, h)
    hours = sorted(set(hour.values()))
    loho = []
    for h in hours:
        Hin, Hout = np.zeros((n, n)), np.zeros((n, n))
        for (a, b, i), (m, _) in M.items():
            if hour[i] == h:
                Hout[a, b] += m
            else:
                Hin[a, b] += m
        a, b = np.unravel_index(int(np.argmax(Hin)), Hin.shape)
        loho.append(dict(hour=h, dx_m=float(D[a]), dy_m=float(D[b]), p_mid=round(p_mid(Hout, Hout[a, b]), 4),
                         p_mid_volunteers=round(p_mid(Hout, Hout[n // 2, n // 2]), 4),
                         passes=sum(1 for i in wt if hour.get(i) == h)))
    H = np.zeros((n, n))
    for (a, b, i), (m, _) in M.items():
        H[a, b] += m
    a, b = np.unravel_index(int(np.argmax(H)), H.shape)
    conf = sum(x["p_mid"] <= 0.05 for x in loho)
    res = dict(esid=esid, tuned_on=esid in TUNED_ON, clock_center_s=c0, passes=len(wt), hours=len(loho),
               hours_confirmed=conf, placed=bool(len(loho) >= 4 and conf >= 3), best_dx_m=float(D[a]), best_dy_m=float(D[b]),
               best_from_volunteers_m=round(float(np.hypot(D[a], D[b]))), leave_one_hour_out=loho,
               score="sum of min(1, (1 km / slant)^2) * max(z - threshold, 0) at one clock, same passes at every cell")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"place_{esid}.json", "w"), indent=1)
    print(esid, "placed" if res["placed"] else "not placed", conf, "of", len(loho), [x["p_mid"] for x in loho], flush=True)
    return res


def summary():
    old = {s["site"]: s for s in json.load(open(ROOT / "results/ab_law_alt292/summary.json"))["sites"]}
    rows = []
    for f in sorted(OUT.glob("place_*.json")):
        r = json.load(open(f))
        o = old.get(r["esid"], {})
        rows.append(dict(esid=r["esid"], tuned_on=r["tuned_on"], v2_hours=r["hours_confirmed"], v2_of=r["hours"], v2_placed=r["placed"],
                         v2_from_volunteers_m=r["best_from_volunteers_m"], old_hours=o.get("hours_a"), old_placed=o.get("placed_a"),
                         old_from_volunteers_m=o.get("from_reported_a_m")))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "place_summary.csv", index=False)
    for name, m in (("all", S.esid > 0), ("not tuned on", ~S.tuned_on)):
        T = S[m]
        print(f"{name}: {len(T)} sites; v2 {int(T.v2_placed.sum())} placed, {int(T.v2_hours.sum())} hours; "
              f"old {int(T.old_placed.fillna(False).sum())} placed, {int(T.old_hours.fillna(0).sum())} hours")
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    have = sorted(int(f.stem.split("_")[-1]) for f in PLACE.glob("fine_place_*.json"))
    sites = [int(s) for s in a.sites.split(",") if s] or have
    with mp.get_context("fork").Pool(a.procs) as pool:
        pool.map(site, sites, chunksize=1)
    print(summary().to_string(index=False))


if __name__ == "__main__":
    main()
