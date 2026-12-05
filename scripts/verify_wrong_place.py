"""How often does verify support a WRONG place? NYC railcam hours (true place and clock known): the claim is the true
clock but a point 1 or 3 km from the true building (3 directions each). Verify exactly as for any claim (scripts/
progress_figures.py): at that point, every low pass within 5 km is tested at the clock and at the 24 wrong clock
offsets; threshold per class = 95th percentile of the wrong-offset z; S = sum of max(z - threshold, 0)
(--sumz: S = sum of z standardised over all 25 clocks, floored at -3);
p = (1 + #{S_wrong >= S}) / 25; supported if p <= 0.05. The true point is tested the same way for comparison.
A wrong place can be supported for real reasons: the aircraft heard at the true point are often also heard 1 km away
(one pass pins a line, not a point), so the rate should fall with distance.
Output: results/progress/verify_wrong_place_<version>.json (no coordinates).
Usage: NUMBA_NUM_THREADS=1 python -I scripts/verify_wrong_place.py [--units 58] [--procs 4] [--version v2.1] [--symmetric]
"""
import argparse
import json
import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from earshot import contrast as CT  # noqa: E402
from earshot import datasets as DS  # noqa: E402

OUT = ROOT / "results/progress"
DIST = (1000.0, 3000.0)
ANG = np.radians([30.0, 150.0, 270.0])
SHIFTS = np.r_[0.0, CT.WRONG]
SYM = False
SUMZ = False
MIDDLE = False


def verify_at(sp, segs, O, start):
    Z, cls = [], []
    for seg, _, th in CT.passes(segs, O, start, float(sp.t[-1]), **CT.FAR):
        if MIDDLE and not 900 <= th < 2700:
            continue
        c = CT.detector_class(seg.type)
        if c in CT.CLASSES:
            z = CT.z_at(sp, seg, O, start, c, SHIFTS)
            if not np.isnan(z[0]):
                Z.append(np.nan_to_num(z, nan=-np.inf)); cls.append(c)
    if not Z:
        return dict(passes=0, p=1.0)
    Z, cls = np.array(Z), np.array(cls)
    M = np.zeros_like(Z)
    for c in set(cls):
        k = cls == c
        if SUMZ:  # score S: z standardised by the class pool over all 25 clocks, floored at -3
            v = Z[k].ravel(); v = v[np.isfinite(v)]
            M[k] = np.maximum((Z[k] - v.mean()) / max(v.std(), 1e-6), -3.0) if len(v) > 2 else -3.0
            continue
        thr = float(np.percentile(Z[k] if SYM else Z[k, 1:], 95))  # symmetric: pooled over all 25 clocks
        M[k] = np.clip(Z[k] - thr, 0, None)
    S = M.sum(0)
    return dict(passes=int(len(Z)), p=float((1 + (S[1:] >= S[0]).sum()) / len(S)))


def unit(u):
    warnings.simplefilter("ignore")
    sp, segs, O, start = DS.load("nyc", u)
    out = [dict(unit=u, dist_m=0.0, **verify_at(sp, segs, O, start))]
    for d in DIST:
        for a in ANG:
            out.append(dict(unit=u, dist_m=d, **verify_at(sp, segs, O + np.array([d * np.cos(a), d * np.sin(a), 0.0]), start)))
    print(u, [(r["dist_m"], r["p"]) for r in out], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--version", default=CT.VERSION)
    ap.add_argument("--symmetric", action="store_true", help="threshold from all 25 clocks (claimed + 24 shifted)")
    ap.add_argument("--sumz", action="store_true", help="score S (sum of standardised z, as verify_symmetric.py)"
                    " instead of the hinge sum")
    ap.add_argument("--middle", action="store_true", help="only passes 15-45 min into the hour, so no shifted curve"
                    " leaves the audio (edge check)")
    a = ap.parse_args()
    CT.use(a.version)
    global SYM, SUMZ, MIDDLE
    SYM, SUMZ, MIDDLE = a.symmetric, a.sumz, a.middle
    us = list(DS.units("nyc"))
    us = us[:a.units] if a.units else us
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = [r for rr in pool.map(unit, us, chunksize=1) for r in rr]
    res = {}
    for d in (0.0,) + DIST:
        q = [r for r in rows if r["dist_m"] == d]
        res[f"{d / 1000:g} km"] = dict(claims=len(q), supported=round(float(np.mean([r["p"] <= 0.05 for r in q])), 3),
                                      median_passes=float(np.median([r["passes"] for r in q])))
    json.dump(dict(version=CT.VERSION, hours=len(us), directions=len(ANG), results=res, rows=rows),
              open(OUT / f"verify_wrong_place_{CT.VERSION}{'_sym' if SYM else ''}{'_sumz' if SUMZ else ''}{'_middle' if MIDDLE else ''}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
