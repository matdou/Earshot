"""ADS-B traffic: segmentation, 1 Hz interpolation in a local frame."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FT = 0.3048
KT = 0.514444
R_EARTH = 6371000.0


@dataclass
class Segment:
    hex: str
    type: str
    t: np.ndarray  # unix s, 1 s grid
    xyz: np.ndarray  # (n, 3) local ENU metres (z = altitude above the region's ground level)
    src: str
    source: str = ""  # sound source id: the hex, or a shared id for aircraft flying in formation


FORMATION_M = 150.0   # median horizontal separation under which two aircraft fly together (one sound);
#                       P51 formation 70-100 m, busy training circuit 250-500 m (Phoenix 2025-07-15)
FORMATION_MIN_S = 60  # ... over at least this much common time with both airborne
FORMATION_MIN_ALT = 150.0  # m above ground: "airborne" (aircraft parked at one airport are not a formation)


def mark_formations(segs, max_sep=FORMATION_M, min_s=FORMATION_MIN_S, min_alt=FORMATION_MIN_ALT):
    """Set `source` on each segment: its hex, or one shared id for aircraft that fly together (formation,
    airshow). Their Doppler curves are nearly identical, so they are one sound source, not independent
    evidence. Segments of the same hex always share a source."""
    parent = {s.hex: s.hex for s in segs}

    def root(h):
        while parent[h] != h:
            h = parent[h]
        return h

    for i, a in enumerate(segs):
        for b in segs[i + 1:]:
            if a.hex == b.hex or root(a.hex) == root(b.hex):
                continue
            lo, hi = max(a.t[0], b.t[0]), min(a.t[-1], b.t[-1])
            if hi - lo < min_s:
                continue
            tt = np.arange(lo, hi, 5.0)
            pa = np.stack([np.interp(tt, a.t, a.xyz[:, k]) for k in range(3)], 1)
            pb = np.stack([np.interp(tt, b.t, b.xyz[:, k]) for k in range(3)], 1)
            up = (pa[:, 2] > min_alt) & (pb[:, 2] > min_alt)
            if up.sum() * 5.0 < min_s:
                continue
            if np.median(np.hypot(*(pa[up, :2] - pb[up, :2]).T)) < max_sep:
                parent[root(b.hex)] = root(a.hex)
    for s in segs:
        s.source = root(s.hex)
    return segs


def project(lat, lon, lat0, lon0):
    x = np.deg2rad(lon - lon0) * R_EARTH * np.cos(np.deg2rad(lat0))
    y = np.deg2rad(lat - lat0) * R_EARTH
    return x, y


def segments_in_box(df: pd.DataFrame, lat0, lon0, half_km, t0, t1, ground_m=0.0,
                    max_gap=20.0, margin_km=6.0, min_len=20):
    """Cut traffic to a box (+margin) and window, split at gaps, interpolate to 1 Hz."""
    dlat = (half_km + margin_km) / 111.0
    dlon = dlat / np.cos(np.deg2rad(lat0))
    q = df[(df.t >= t0 - 60) & (df.t <= t1 + 60) & (df.lat.between(lat0 - dlat, lat0 + dlat))
           & (df.lon.between(lon0 - dlon, lon0 + dlon))]
    segs = []
    for hx, g in q.groupby("hex", observed=True):
        g = g.sort_values("t")
        g = g[~g.t.duplicated()]
        if len(g) < 3:
            continue
        tt = g.t.to_numpy(float)
        cut = np.where(np.diff(tt) > max_gap)[0] + 1
        for part in np.split(np.arange(len(g)), cut):
            if len(part) < 3:
                continue
            gp = g.iloc[part]
            ts = gp.t.to_numpy(float)
            if ts[-1] - ts[0] < min_len:
                continue
            x, y = project(gp.lat.to_numpy(), gp.lon.to_numpy(), lat0, lon0)
            alt = gp.alt_geom_ft.to_numpy(float)
            baro = gp.alt_baro_ft.to_numpy(float)
            alt = np.where(np.isfinite(alt), alt, baro) * FT - ground_m
            tg = np.arange(np.ceil(ts[0]), np.floor(ts[-1]) + 1)
            xyz = np.stack([np.interp(tg, ts, x), np.interp(tg, ts, y), np.interp(tg, ts, alt)], 1)
            segs.append(Segment(str(hx), str(gp.type.iloc[0]), tg, xyz, str(gp.src.iloc[0])))
    return segs
