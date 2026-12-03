"""Eclipse Soundscapes sites: find the recorder's clock and position from the audio, with contrast detector v2.

Per site (data/eclipse_pilot/sites.csv, the hour of raw audio <ESID>/<start>_1h.wav, ADS-B data/adsb_20240408_conus_
low.parquet): the volunteers' coordinates may be km off and the clock unchecked.
1. Clock: at the volunteers' position, every close low pass (within 5 km) is tested at clock offsets -1200..+1200 s
   (0.5 s); threshold per class = 95th percentile of z at offsets more than 300 s from the best; score(c) = passes
   heard. Best offset, and the best offset at least 60 s away (for the margin).
2. Position: at the best clock (+-5 s, 0.5 s), a grid of +-3 km at 500 m around the volunteers' point, then the 8
   neighbours at 250 m of the best coarse point; score = passes heard (thresholds of step 1). Best point, its distance
   from the volunteers' point, ties within 1 on the coarse grid. (The 1 h run of d428f22 used a full 250 m grid.)
Output: results/eclipse_search/per_site.csv (site_<esid>_<HOURS>h.json as each site ends), clock_<esid>.csv (offsets in s, positions as m east/north of the
volunteers' point; no coordinates).
Data: earshot.datasets.eclipse (4 h of audio, scripts/eclipse_raw.py). The 1 h run of d428f22 (per_site.csv) used
the cached hour of WAV; that mode is gone.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/eclipse_search.py [--procs 4] [--sites 175,231]
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from earshot import contrast as CT  # noqa: E402
from earshot import datasets as DS  # noqa: E402

ROOT = HERE.parent
DATA = ROOT / "data/eclipse_pilot"
ADSB = ROOT / "data/adsb_20240408_conus_low.parquet"
OUT = ROOT / "results/eclipse_search"
C = np.arange(-1200.0, 1200.0 + 1e-6, 0.5)
HOURS = DS.ECLIPSE_HOURS
OPT = {}
def site(esid):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    sp, segs, O0, t0 = DS.eclipse(esid)
    # 1. clock
    rows = []
    for seg, sl, th in CT.passes(segs, O0, t0, float(sp.t[-1]), **CT.FAR):
        cls = CT.detector_class(seg.type)
        if cls in ("jet", "prop", "rotor"):
            z = CT.z_at(sp, seg, O0, t0, cls, C, rules=False)
            if z is not None:
                rows.append((cls, z))
    if not rows:
        return dict(esid=esid, passes=0)
    Z = np.array([z for _, z in rows])
    cls = np.array([c for c, _ in rows])
    best0 = np.zeros(len(C))
    thr = {}
    for it in range(2):  # thresholds from offsets far from the current best clock
        cb = C[int(np.argmax(best0))] if it else 0.0
        far = np.abs(C - cb) > 300
        thr = {c: float(np.nanpercentile(Z[cls == c][:, far][np.isfinite(Z[cls == c][:, far])], 95)) for c in set(cls)}
        best0 = sum((Z[cls == c] > thr[c]).sum(0) for c in thr)
    ib = int(np.argmax(best0))
    away = np.abs(C - C[ib]) >= 60
    pd.DataFrame({"offset_s": C, "heard": best0}).to_csv(OUT / f"clock_{esid}.csv", index=False)
    clock = float(C[ib])
    if OPT.get("clock_only"):  # step 1 only: site_<esid>_clock.json
        out = dict(esid=esid, passes=len(rows), clock_s=clock, heard_at_clock=int(best0[ib]), best_60s_away=int(best0[away].max()),
                   heard_at_0=int(best0[int(np.argmin(np.abs(C)))]), clear=bool(best0[ib] - best0[away].max() >= 3))
        pd.Series(out).to_json(OUT / f"site_{esid}_clock.json")
        print(out, flush=True)
        return out
    # 2. position at the best clock (+-5 s): grid of +-3 km at 500 m, then 250 m around the best coarse point
    cl = np.arange(-5.0, 5.0 + 1e-6, 0.5) + clock

    def heard_at(dx, dy):
        O = np.array([dx, dy, 1.5])
        n = np.zeros(len(cl))
        for seg, sl, th in CT.passes(segs, O, t0 + clock, float(sp.t[-1]), **CT.FAR):
            c = CT.detector_class(seg.type)
            if c in thr:
                z = CT.z_at(sp, seg, O, t0, c, cl, rules=False)
                if z is not None:
                    n += z > thr[c]
        return n.max()

    d = np.arange(-3000.0, 3000.0 + 1e-6, 500.0)
    G = np.array([[heard_at(dx, dy) for dy in d] for dx in d])
    i, j = np.unravel_index(int(np.argmax(G)), G.shape)
    fine = {}
    for ddx in (-250.0, 0.0, 250.0):
        for ddy in (-250.0, 0.0, 250.0):
            x, y = d[i] + ddx, d[j] + ddy
            fine[(x, y)] = G[i, j] if ddx == ddy == 0 else heard_at(x, y)
    (bx, by), hb = max(fine.items(), key=lambda kv: kv[1])
    np.save(OUT / f"grid_{esid}.npy", G)
    out = dict(esid=esid, passes=len(rows), clock_s=clock, heard_at_clock=int(best0[ib]), best_60s_away=int(best0[away].max()),
               heard_at_0=int(best0[int(np.argmin(np.abs(C)))]), best_dx_m=float(bx), best_dy_m=float(by),
               best_dist_m=round(float(np.hypot(bx, by))), heard_best_point=int(hb),
               heard_volunteer_point=int(G[len(d) // 2, len(d) // 2]), ties_within_1_coarse=int((G >= G.max() - 1).sum()))
    pd.Series(out).to_json(OUT / f"site_{esid}_{HOURS}h.json")
    print(out, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--sites", default="")
    ap.add_argument("--clock-only", action="store_true", help="step 1 only (clock_<esid>.csv, site_<esid>_clock.json); "
                    "clear = the best clock beats every clock >= 60 s away by >= 3 passes")
    a = ap.parse_args()
    OPT["clock_only"] = a.clock_only
    OUT.mkdir(parents=True, exist_ok=True)
    have = sorted(int(p.parent.name.split("_")[1]) for p in DATA.glob(f"ESID_*/*_{HOURS}h.opus"))
    sites = [int(s) for s in a.sites.split(",") if s] or have
    with mp.get_context("fork").Pool(a.procs) as pool:
        res = pool.map(site, sites, chunksize=1)
    D = pd.DataFrame(res)
    D.to_csv(OUT / ("per_site_clock.csv" if a.clock_only else f"per_site_{HOURS}h.csv"), index=False)
    print(D.to_string(index=False))


if __name__ == "__main__":
    main()
