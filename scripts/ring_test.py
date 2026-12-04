"""How sharp in position is the contrast detector? NYC streams (true place known): every close low pass, z at the true
point and on circles around it (250, 500, 1000 m, 8 directions), true clock. Per version and class: threshold = 95th
percentile of z at the 24 wrong clock offsets (per recording and class, as everywhere); detection = share of passes
heard at the true point; leak(r) = among passes heard there, share of circle points still heard. A good detector keeps
detection and lowers leak. Chose v2.1 (earshot.contrast.SETTINGS_V21) from v2 and variants (window by angle, no
slack, no blur) on 2026-12-04.
Output: results/bench/ring_test_nyc.json (no coordinates).
Usage: NUMBA_NUM_THREADS=1 python -I scripts/ring_test.py [--versions v2,v2.1] [--units 58] [--procs 4]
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

R = (250.0, 500.0, 1000.0)
ANG = np.radians(np.arange(0, 360, 45))


def unit(job):
    u, versions = job
    warnings.simplefilter("ignore")
    sp, segs, O, start = DS.load("nyc", u)
    rows = []
    for seg, slant, _ in CT.passes(segs, O, start, float(sp.t[-1])):
        c = CT.detector_class(seg.type)
        if c not in CT.CLASSES:
            continue
        for v in versions:
            CT.use(v)
            z = CT.z_at(sp, seg, O, start, c, np.r_[0.0, CT.WRONG])
            ring = {r: [float(CT.z_at(sp, seg, O + np.array([r * np.cos(a), r * np.sin(a), 0.0]), start, c, [0.0])[0]) for a in ANG]
                    for r in R}
            rows.append(dict(unit=u, cls=c, slant=slant, version=v, z0=z[0], zw=z[1:], **{f"r{int(r)}": ring[r] for r in R}))
    return rows


def summarize(df):
    out = []
    for (v, c), g in df.groupby(["version", "cls"], sort=False):
        thr = {u: np.nanpercentile(np.concatenate(gg.zw.values), 95) for u, gg in g.groupby("unit")}
        t = g.unit.map(thr).values
        heard = np.nan_to_num(g.z0.values.astype(float), nan=-1e9) > t
        rec = dict(version=v, cls=c, passes=len(g), detection=round(float(heard.mean()), 3))
        for r in R:
            ring = np.nan_to_num(np.array(g[f"r{int(r)}"].tolist(), float), nan=-1e9)
            rec[f"leak_{int(r)}m"] = round(float((ring[heard] > t[heard, None]).mean()), 3) if heard.any() else None
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default="v2,v2.1")
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    versions = a.versions.split(",")
    us = list(DS.units("nyc"))
    us = us[:a.units] if a.units else us
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = [r for rr in pool.map(unit, [(u, versions) for u in us], chunksize=1) for r in rr]
    S = summarize(pd.DataFrame(rows))
    out = ROOT / "results/bench/ring_test_nyc.json"
    json.dump(dict(units=len(us), radii_m=list(R), directions=len(ANG), false_alarm=CT.FALSE_ALARM, results=S), open(out, "w"), indent=1)
    print(pd.DataFrame(S).to_string(index=False))


if __name__ == "__main__":
    main()
