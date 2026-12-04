"""Eclipse sites: where was the recording made? The map is `verify` run at every cell: at each point of a +-3 km grid
(250 m), every low pass within 5 km is tested with the detector exactly as for one place (earshot.contrast.z_at, its
rules, the current VERSION), at ONE clock for the whole recording (the site's clock centre) and at the 24 wrong clock
offsets. Threshold per class = 95th percentile of the wrong-offset z over the site (5 % false alarm). Score of a cell =
sum over the passes of max(z - threshold, 0): how far the heard passes beat chance (the count of passes heard is
kept as `count`; on the 14 pilot sites the count threw most of the information away: 7 hours confirmed vs 20, frozen
2026-12-04 before the 18 newer sites were scored). No weights, no fitted model.
Test (Jules' rule, as scripts/eclipse_joint.py): leave one hour out: best cell of the other hours, ranked in the
left-out hour's map (p_mid, ties half); hour confirmed when p_mid <= 0.05, site placed when >= 3 of its 4 hours are.
Clock per site: scripts/eclipse_search.py --clock-only (passes heard at the volunteers' point vs clock offset, +-20 min):
the peak if it beats every clock >= 60 s away by >= 3 passes, else 0 s.
Output: results/eclipse_v2/place_<version>_<esid>.json, place_<version>_summary.csv (offsets in m, no coordinates);
rows cached in data/eclipse_pilot/place_cache/<version>_<esid>/.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/eclipse_place.py [--sites 755,921] [--procs 4] [--version v2.1] [--strict]\n--strict: for each held-out hour, the clock chosen without it (results/eclipse_search/clock_check.csv); place_<version>_strict_<esid>.json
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
CLOCKS = ROOT / "results/eclipse_search"
HALF, STEP = 3000.0, 250.0
D = np.arange(-HALF, HALF + 1e-6, STEP)
SHIFTS = np.r_[0.0, CT.WRONG]
PILOT = (175, 231, 281, 377, 426, 755, 756, 757, 762, 786, 910, 912, 917, 921)
G = {}


def clock_centre(esid):
    f = CLOCKS / f"clock_{esid}.csv"
    if not f.exists():
        return 0.0
    d = pd.read_csv(f).set_index("offset_s").heard
    b = float(d.idxmax())
    return b if d.max() - d[np.abs(d.index - b) >= 60].max() >= 3 else 0.0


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
    marg = [[[(int(th // 3600), max(float(z[0]) - thr[k], 0.0)) for k, z, th in cell] for cell in rr] for rr in R]
    hours = sorted({h for rr in marg for cell in rr for h, _ in cell})

    def hmap(keep, count):
        return np.array([[sum((m > 0) if count else m for h, m in cell if keep(h)) for cell in rr] for rr in marg], float)

    res = dict(esid=esid, version=CT.VERSION, clock_center_s=c0, thresholds=thr, hours=len(hours),
               tested_volunteers=len(marg[n // 2][n // 2]))
    for name, count in (("margin", False), ("count", True)):
        loho = []
        for h in hours:
            Hin, Hout = hmap(lambda x: x != h, count), hmap(lambda x: x == h, count)
            a, b = np.unravel_index(int(np.argmax(Hin)), Hin.shape)
            loho.append(dict(hour=h, dx_m=float(D[a]), dy_m=float(D[b]), p_mid=round(p_mid(Hout, Hout[a, b]), 4),
                             p_mid_volunteers=round(p_mid(Hout, Hout[n // 2, n // 2]), 4)))
        H = hmap(lambda x: True, count)
        a, b = np.unravel_index(int(np.argmax(H)), H.shape)
        conf = sum(x["p_mid"] <= 0.05 for x in loho)
        res[name] = dict(hours_confirmed=conf, placed=bool(len(loho) >= 4 and conf >= 3), score_best=round(float(H[a, b]), 2),
                         score_volunteers=round(float(H[n // 2, n // 2]), 2), best_dx_m=float(D[a]), best_dy_m=float(D[b]),
                         best_from_volunteers_m=round(float(np.hypot(D[a], D[b]))), cells_at_top=int((H == H.max()).sum()),
                         leave_one_hour_out=loho)
        if name == "margin":
            np.save(OUT / f"place_{CT.VERSION}_{esid}_map.npy", H.astype(np.float32))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"place_{CT.VERSION}_{esid}.json", "w"), indent=1)
    r = res["margin"]
    print(esid, "placed" if r["placed"] else "not placed", r["hours_confirmed"], "of", len(hours),
          [x["p_mid"] for x in r["leave_one_hour_out"]], f"| best {r['best_from_volunteers_m']} m; count: "
          f"{res['count']['hours_confirmed']} hours", flush=True)
    return res


def summary():
    old = {s["site"]: s for s in json.load(open(ROOT / "results/ab_law_alt292/summary.json"))["sites"]}
    rows = []
    for f in sorted(OUT.glob(f"place_{CT.VERSION}_*.json")):
        if not f.stem.rsplit("_", 1)[-1].isdigit() or "_strict_" in f.stem:
            continue
        r = json.load(open(f))
        o = old.get(r["esid"], {})
        rows.append(dict(esid=r["esid"], pilot=r["esid"] in PILOT, of=r["hours"], hours=r["margin"]["hours_confirmed"],
                         placed=r["margin"]["placed"], best_m=r["margin"]["best_from_volunteers_m"],
                         count_hours=r["count"]["hours_confirmed"], count_placed=r["count"]["placed"],
                         old_hours=o.get("hours_a"), old_placed=o.get("placed_a"), old_best_m=o.get("from_reported_a_m")))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / f"place_{CT.VERSION}_summary.csv", index=False)
    for name, m in (("pilot", S.pilot), ("newer", ~S.pilot), ("all", S.esid > 0)):
        T = S[m]
        print(f"{CT.VERSION} {name}: {len(T)} sites; margin {int(T.placed.sum())} placed, {int(T.hours.sum())} hours; count "
              f"{int(T.count_placed.sum())}, {int(T.count_hours.sum())}; old {int(T.old_placed.fillna(False).sum())}, "
              f"{int(T.old_hours.fillna(0).sum())}")
    return S


def rows_at(esid, c, procs):
    """Grid rows and per-class thresholds of a site at clock c (cached)."""
    sp, segs, _, t0 = DS.eclipse(esid)
    G.update(sp=sp, segs=segs, t0=t0 + c, cache=DS.ECLIPSE / "place_cache" / f"{CT.VERSION}_{esid}_c{c:+g}")
    G["cache"].mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(procs) as pool:
        R = pool.map(row, range(len(D)), chunksize=1)
    thr = {}
    for k in CT.CLASSES:
        w = np.concatenate([z[1:] for rr in R for cell in rr for kk, z, _ in cell if kk == k] or [np.zeros(0)])
        w = w[~np.isnan(w)]
        if len(w):
            thr[k] = float(np.percentile(w, 95))
    return R, thr


def site_strict(esid, procs):
    """Fully held-out version of the test: for each held-out hour, both maps at the clock chosen WITHOUT that hour
    (results/eclipse_search/clock_check.csv loho_clocks, scripts/eclipse_clock_check.py), margin score."""
    C = pd.read_csv(CLOCKS / "clock_check.csv").set_index("esid")
    folds = {int(h): float(c) for h, c in json.loads(C.loc[esid, "loho_clocks"]).items()}
    n = len(D)
    cache = {c: rows_at(esid, c, procs) for c in sorted(set(folds.values()))}
    loho = []
    for h, c in sorted(folds.items()):
        R, thr = cache[c]
        Hin, Hout = np.zeros((n, n)), np.zeros((n, n))
        for i, rr in enumerate(R):
            for j, cell in enumerate(rr):
                for k, z, th in cell:
                    m = max(float(z[0]) - thr[k], 0.0)
                    if int(th // 3600) == h:
                        Hout[i, j] += m
                    else:
                        Hin[i, j] += m
        a, b = np.unravel_index(int(np.argmax(Hin)), Hin.shape)
        loho.append(dict(hour=h, clock_s=c, dx_m=float(D[a]), dy_m=float(D[b]), p_mid=round(p_mid(Hout, Hout[a, b]), 4)))
    conf = sum(x["p_mid"] <= 0.05 for x in loho)
    res = dict(esid=esid, version=CT.VERSION, hours=len(loho), hours_confirmed=conf, placed=bool(len(loho) >= 4 and conf >= 3),
               leave_one_hour_out=loho)
    json.dump(res, open(OUT / f"place_{CT.VERSION}_strict_{esid}.json", "w"), indent=1)
    print(esid, "strict:", "placed" if res["placed"] else "not placed", conf, "of", len(loho), [x["p_mid"] for x in loho], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--version", default=CT.VERSION)
    ap.add_argument("--strict", action="store_true", help="clock chosen without the held-out hour (site_strict)")
    a = ap.parse_args()
    CT.use(a.version)
    sites = [int(s) for s in a.sites.split(",") if s] or DS.units("eclipse")
    for e in sites:
        (site_strict if a.strict else site)(int(e), a.procs)
    if not a.strict:
        print(summary().to_string(index=False))


if __name__ == "__main__":
    main()
