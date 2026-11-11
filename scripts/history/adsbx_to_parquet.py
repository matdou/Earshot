"""Convert downloaded ADSBExchange readsb-hist snapshots (a directory of HHMMSSZ.json.gz) into the
track table used everywhere else (same columns as scripts/extract_adsblol.py).

Usage: python scripts/history/adsbx_to_parquet.py DIR LAT0,LAT1,LON0,LON1 OUT.parquet
"""
import glob
import gzip
import json
import sys

import numpy as np
import pandas as pd

d, bbox, out = sys.argv[1], [float(v) for v in sys.argv[2].split(",")], sys.argv[3]
rows = []
for fn in sorted(glob.glob(f"{d}/*Z.json.gz")):
    raw = open(fn, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    snap = json.loads(raw)
    now = snap["now"]
    for a in snap["aircraft"]:
        lat, lon, alt = a.get("lat"), a.get("lon"), a.get("alt_baro")
        if lat is None or not (bbox[0] < lat < bbox[1] and bbox[2] < lon < bbox[3]) or alt is None:
            continue
        if alt == "ground":
            alt = 0.0
        sp = a.get("seen_pos", 0.0)
        if sp > 6:
            continue
        src = "mlat" if "lat" in a.get("mlat", []) else ("tisb" if "lat" in a.get("tisb", []) else a.get("type", ""))
        rows.append(dict(hex=a["hex"].lower(), type=a.get("t", ""), t=round(now - sp, 1), lat=lat, lon=lon,
                         alt_baro_ft=float(alt), alt_geom_ft=float(a["alt_geom"]) if "alt_geom" in a else np.nan,
                         gs_kt=a.get("gs", np.nan), track_deg=a.get("track", np.nan), src=src))
df = pd.DataFrame(rows).drop_duplicates(["hex", "t"])
for k in ["hex", "type", "src"]:
    df[k] = df[k].astype("category")
df.to_parquet(out)
print(len(df), "points,", df.hex.nunique(), "aircraft")
