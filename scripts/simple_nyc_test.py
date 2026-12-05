"""Performance test of the whole-recording search with the contrast detector (earshot.simple) on a real NYC railcam hour (true place and clock known).

For every close low pass of the hour (props, rotors, jets): the curve predicted at the listening point O is searched
over the whole hour -> best moment, score, peak (how much it stands out), time error, run time. The same flight's
curve predicted at points 300 m and 1 km away (4 directions) is searched in the same recording: it should score
lower, and at the ADS-B moment much lower. Also: the curve of each flight shifted by +-15 min (a flight that is not in
the audio at that moment) gives the chance level.

Output: printed table, results/simple_nyc/<vid>_h<k>.csv and summary.json.
Usage: python scripts/simple_nyc_test.py [--vid 81zxtE82Eik] [--hour 2] [--max-passes 40]
Needs data/youtube (cams.json, adsb/, nyc20/audio/), see earshot/datasets.py.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from earshot import contrast as CT  # noqa: E402
from earshot import datasets as DS  # noqa: E402
from earshot import simple  # noqa: E402

DISTS = (300.0, 1000.0)
EXTRA = ("a4a80e",)  # P337 at 1.5 km: the clearest flyby of 81zxtE82Eik h2
DIRS = np.arange(0, 360, 90)


def run(vid, hour, max_passes):
    t0 = time.perf_counter()
    sp, segs, O, start = DS.nyc(vid, hour)
    t_load = time.perf_counter() - t0
    t_map = 0.0
    ps = [p for p in CT.passes(segs, O, start, float(sp.t[-1])) if CT.detector_class(p[0].type) in CT.CLASSES]
    ps = sorted(ps, key=lambda p: p[1])[:max_passes]
    extra = [p for p in CT.passes(segs, O, start, float(sp.t[-1]), **CT.FAR) if p[0].hex in EXTRA]
    ps += [p for p in extra if p[0].hex not in {q[0].hex for q in ps}]
    print(f"{vid} h{hour}: {len(ps)} close low passes; load {t_load:.1f} s")
    rows = []
    for seg, slant, th in ps:
        cls = CT.detector_class(seg.type)
        m0 = simple.find(sp, seg, O, start, cls)
        if m0 is None:
            continue
        base = dict(hex=seg.hex, type=seg.type, cls=cls, slant_m=round(slant), t_cpa=round(th, 1))
        rows.append({**base, "where": "true", "dist_m": 0, "dir": 0, **_row(m0)})
        for d in DISTS:
            for a in DIRS:
                P = O + d * np.array([np.sin(np.radians(a)), np.cos(np.radians(a)), 0.0])
                m = simple.find(sp, seg, P, start, cls)
                if m is not None:
                    rows.append({**base, "where": f"{int(d)}m", "dist_m": int(d), "dir": int(a), **_row(m)})
        for sh in (900.0,):  # a curve that is not in the audio there: chance level
            m = simple.find(sp, seg, O, start + sh, cls)
            if m is not None:
                rows.append({**base, "where": "wrong_time", "dist_m": 0, "dir": int(sh), **_row(m)})
        r = rows[-1 - 1 - 2 * len(DIRS)]
        print(f"  {seg.hex} {seg.type:5s} {cls:5s} slant {slant:5.0f} m  true: z {r['z']:.1f} at ADS-B "
              f"{r['z_adsb']:.1f} peak {r['peak']:5.1f} dt {r['dt_s']:+6.1f} s  ({r['ms']:.0f} ms)")
    return pd.DataFrame(rows), dict(load_s=t_load, map_s=t_map)


def _row(m):
    return dict(z=m.z, z_adsb=m.z_adsb, peak=m.peak, dt_s=m.dt, f0=m.f0, ms=1000 * m.seconds)


def summarize(df):
    out = {}
    for w, g in df.groupby("where", sort=False):
        out[w] = dict(n=len(g), z=float(g.z.median()), z_adsb=float(g.z_adsb.replace(-np.inf, np.nan).median()), heard_adsb=float((g.z_adsb > 0).mean()),
                      peak=float(g.peak.median()), abs_dt_s=float(g.dt_s.abs().median()),
                      found_1s=float((g.dt_s.abs() <= 1.0).mean()), ms=float(g.ms.median()))
    # per pass: does the true point beat every point at 300 m / 1 km at the ADS-B moment?
    true = df[df["where"] == "true"].set_index("hex")
    for d in DISTS:
        g = df[df.dist_m == d]
        best = g.groupby("hex").z_adsb.max()
        ok = (true.z_adsb.reindex(best.index) > best)
        ratio = (g.groupby("hex").z_adsb.median() / true.z_adsb.reindex(best.index))
        out[f"true_beats_all_{int(d)}m"] = float(ok.mean())
        out[f"median_ratio_{int(d)}m_over_true"] = float(ratio.median())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", default="81zxtE82Eik")
    ap.add_argument("--hour", type=int, default=2)
    ap.add_argument("--max-passes", type=int, default=12)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    df, timing = run(a.vid, a.hour, a.max_passes)
    s = summarize(df)
    s.update(timing, vid=a.vid, hour=a.hour, passes=int((df["where"] == "true").sum()))
    out = ROOT / "results/simple_nyc"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{a.vid}_h{a.hour}.csv", index=False, float_format="%.3f")
    json.dump(s, open(out / f"summary_{a.vid}_h{a.hour}.json", "w"), indent=1)
    print("\nmedian per point (z: free search over the hour; z_adsb: at the ADS-B moment, class rules; -inf counted as not heard):")
    print(pd.DataFrame({k: v for k, v in s.items() if isinstance(v, dict)}).T.round(2).to_string())
    for k, v in s.items():
        if not isinstance(v, dict):
            print(f"{k}: {v if isinstance(v, str) else round(float(v), 3)}")


if __name__ == "__main__":
    main()
