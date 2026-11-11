"""Tailor the forward model on a recording with a known answer.

For each aircraft heard at the true point (ridges matched as in audit_flights), compare the predicted
curve with the measured ridge under different assumptions and report the residual:
  ground elevation (terrain model vs a fixed guess), altitude source (GNSS vs barometric, with or
  without a pressure correction), sound speed and wind.
Then rerun the known-start localization with the best assumption set.

Usage: python scripts/history/gt_tailor.py SPEC_LOW.npz EVENTS_TOP2.json DAY.parquet LAT LON START
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import locate_recording as LR  # noqa: E402
from earshot.adsb import flights, load_day  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.search import SearchConfig, locate, predict  # noqa: E402
from earshot.terrain import elevation  # noqa: E402
from earshot.traffic import FT, Segment, project  # noqa: E402


def segment_with_altitude(df, hexid, lat0, lon0, t0, t1, ground, alt_src, qnh_dz=0.0):
    g = df[(df.hex == hexid) & (df.t >= t0) & (df.t <= t1)].sort_values("t")
    g = g[~g.t.duplicated()]
    x, y = project(g.lat.to_numpy(), g.lon.to_numpy(), lat0, lon0)
    if alt_src == "geom":
        alt = g.alt_geom_ft.to_numpy(float)
        alt = np.where(np.isfinite(alt), alt, g.alt_baro_ft.to_numpy(float))
    else:
        alt = g.alt_baro_ft.to_numpy(float)
    z = alt * FT + qnh_dz - ground
    tg = np.arange(np.ceil(g.t.iloc[0]), np.floor(g.t.iloc[-1]) + 1)
    xyz = np.stack([np.interp(tg, g.t, x), np.interp(tg, g.t, y), np.interp(tg, g.t, z)], 1)
    return Segment(hexid, str(g.type.iloc[0]), tg, xyz, "")


def residual(curve, seg, c, wind, p):
    lr, valid, _ = predict(seg, np.array([[0.0, 0.0, 1.5]]), curve.t, c, wind)
    m = valid[0]
    res = curve.y[m] - lr[0][m]
    tn = (curve.t[m] - curve.t[m].mean()) / max(1.0, np.ptp(curve.t[m]) / 2)
    A = np.stack([tn ** k for k in range(p + 1)], 1)
    coef, *_ = np.linalg.lstsq(A, res, rcond=None)
    r = res - A @ coef
    return float(np.sqrt(np.mean(r ** 2))), float(np.median(np.abs(r)))


def main():
    spec, events, day, lat, lon, start = sys.argv[1:7]
    lat, lon, start = float(lat), float(lon), float(start)
    evs = LR.load_events(events)
    df = load_day(day)
    df["hex"] = df["hex"].astype(str)
    ground_dem = float(elevation(lat, lon))
    print(f"terrain at the true point: {ground_dem:.1f} m")
    # the two events and their aircraft (identified by the audit)
    pairs = [(evs[0], "a1dfeb"), (evs[1], "ace391")] if evs[0]["t_cpa"] < evs[1]["t_cpa"] else [(evs[1], "a1dfeb"), (evs[0], "ace391")]
    curves = LR.curves_at([e for e, _ in pairs], start)
    rows = []
    for (ev, hexid), cv in zip(pairs, curves):
        for ground, alt_src, qnh, c, p in itertools.product((ground_dem, 10.0), ("geom", "baro"), (0.0, 60.0, -60.0),
                                                           (340.0, 343.0, 346.0, 349.0), (0, 1, 2)):
            seg = segment_with_altitude(df, hexid, lat, lon, start - 300, start + 4000, ground, alt_src, qnh)
            best = min((residual(cv, seg, c, (w * np.sin(d), w * np.cos(d)), p), w, d)
                       for w in (0.0, 4.0, 8.0) for d in np.deg2rad(np.arange(0, 360, 45)))
            rows.append(dict(hex=hexid, ground=round(ground, 1), alt=alt_src, qnh_dz=qnh, c=c, p=p,
                             rms=best[0][0], wind=best[1], wind_dir=round(np.rad2deg(best[2]))))
    r = pd.DataFrame(rows)
    r.to_csv("results/centre_island/gt_tailor.csv", index=False)
    print("\nresidual rms (log f) by assumption, best over wind; rpm degree 0 / 2:")
    for hexid in ("a1dfeb", "ace391"):
        sub = r[r.hex == hexid]
        print(f"\n{hexid} ({'PC-12' if hexid == 'a1dfeb' else 'King Air 350'})")
        t = sub.groupby(["ground", "alt", "qnh_dz", "p"]).rms.min().unstack("p").round(4)
        print(t.to_string())
        b = sub[sub.p == 0].sort_values("rms").iloc[0]
        print(f"best (rpm const): ground {b.ground} alt {b.alt} qnh_dz {b.qnh_dz} c {b.c} wind {b.wind} m/s from {b.wind_dir} deg -> {b.rms:.4f}")


if __name__ == "__main__":
    main()
