"""Are the Eclipse clocks real? The clock scan (scripts/eclipse_search.py --clock-only) picks the clock offset at which
most passes are heard at the volunteers' point, over the 4 hours together. Two checks of that offset:
1. Same in every hour: a recorder's clock only drifts slowly, so each hour scanned alone should peak at the same offset
   (within a few s). A peak that is a coincidence of a few passes would not repeat hour after hour.
3. Leave one hour out: the placement test holds each hour out, but the clock was chosen with all 4 hours; the clock
   chosen from the other 3 hours alone should be the same (else the held-out hour helped choose its own clock).
2. Several directions: moving the microphone along a flight path looks like shifting the clock for that path, so an
   offset carried by passes all flying one way (one corridor) may be a position error. Spread of the passes heard at
   the clock: axial resultant R of their headings (0 = all directions, 1 = one line), and the number of distinct
   directions (45-degree sectors, opposite headings together).
Same detector, thresholds and offsets as the scan (z of every pass within 5 km at -1200..+1200 s, 0.5 s; threshold per
class = 95th percentile of z more than 300 s from the overall best).
Output: results/eclipse_search/clock_check.csv (offsets in s, no coordinates).
Usage: NUMBA_NUM_THREADS=1 python -I scripts/eclipse_clock_check.py [--sites 367,903] [--procs 2]
"""
import argparse
import json
import multiprocessing as mp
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

OUT = ROOT / "results/eclipse_search"
C = np.arange(-1200.0, 1200.0 + 1e-6, 0.5)  # as scripts/eclipse_search.py
AGREE_S = 3.0


def heading(seg, O):
    k = int(np.argmin(np.hypot(seg.xyz[:, 0] - O[0], seg.xyz[:, 1] - O[1])))
    a, b = max(k - 3, 0), min(k + 3, len(seg.t) - 1)
    d = seg.xyz[b, :2] - seg.xyz[a, :2]
    return float(np.degrees(np.arctan2(d[1], d[0])))


def site(esid):
    warnings.simplefilter("ignore")
    sp, segs, O0, t0 = DS.eclipse(esid)
    rows = []
    for seg, _, th in CT.passes(segs, O0, t0, float(sp.t[-1]), **CT.FAR):
        c = CT.detector_class(seg.type)
        if c in CT.CLASSES:
            z = CT.z_at(sp, seg, O0, t0, c, C, rules=False)
            if z is not None:
                rows.append((c, z, int(th // 3600), heading(seg, O0)))
    if not rows:
        return dict(esid=esid, passes=0)
    Z = np.array([r[1] for r in rows])
    cls = np.array([r[0] for r in rows])
    hour = np.array([r[2] for r in rows])
    hdg = np.array([r[3] for r in rows])
    best = np.zeros(len(C))
    for it in range(2):  # thresholds from offsets far from the current best clock (as the scan)
        cb = C[int(np.argmax(best))] if it else 0.0
        far = np.abs(C - cb) > 300
        thr = {c: float(np.nanpercentile(Z[cls == c][:, far][np.isfinite(Z[cls == c][:, far])], 95)) for c in set(cls)}
        H = np.array([np.nan_to_num(Z[i], nan=-1e9) > thr[cls[i]] for i in range(len(rows))])
        best = H.sum(0)
    ib = int(np.argmax(best))
    clock = float(C[ib])
    per_hour = {}
    for h in sorted(set(hour)):
        n = H[hour == h].sum(0)
        j = int(np.argmax(n))
        away = np.abs(C - C[j]) >= 60
        per_hour[h] = dict(clock_s=float(C[j]), heard=int(n[j]), best_60s_away=int(n[away].max()), heard_at_overall=int(n[ib]))
    loho = {int(h): float(C[int(np.argmax(H[hour != h].sum(0)))]) for h in sorted(set(hour))}
    clocks = [v["clock_s"] for v in per_hour.values() if v["heard"] - v["best_60s_away"] >= 2]  # hours with a peak of their own
    agree = sum(abs(c - clock) <= AGREE_S for c in clocks)
    heard = H[:, ib]
    a2 = np.radians(2 * hdg[heard])
    R = float(np.hypot(np.cos(a2).mean(), np.sin(a2).mean())) if heard.any() else np.nan
    sectors = len({int(((h % 180) + 22.5) // 45) % 4 for h in hdg[heard]})
    out = dict(esid=esid, passes=len(rows), clock_s=clock, heard_at_clock=int(best[ib]),
               hours_with_peak=len(clocks), hours_agreeing=agree, hour_clocks=json.dumps({int(k): v["clock_s"] for k, v in per_hour.items()}),
               hour_heard=json.dumps({int(k): f"{v['heard']} (vs {v['best_60s_away']})" for k, v in per_hour.items()}),
               heading_R=round(R, 2), directions=sectors, loho_clocks=json.dumps(loho),
               loho_agreeing=sum(abs(c - clock) <= AGREE_S for c in loho.values()))
    print(out, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    sites = [int(s) for s in a.sites.split(",") if s] or [int(u) for u in DS.units("eclipse")]
    with mp.get_context("fork").Pool(a.procs) as pool:
        res = pool.map(site, sites, chunksize=1)
    S = pd.DataFrame(res)
    S.to_csv(OUT / "clock_check.csv", index=False)
    print(S.drop(columns=["hour_heard"]).to_string(index=False))


if __name__ == "__main__":
    main()
