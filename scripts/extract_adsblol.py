"""Stream an adsb.lol globe_history day tarball and keep low-altitude CONUS trace points.

Usage: cat day.tar.aa day.tar.ab | python scripts/extract_adsblol.py out.parquet
Columns: hex, type, t (unix s), lat, lon, alt_baro_ft, alt_geom_ft, gs_kt, track_deg, src
"""
import gzip
import json
import sys
import tarfile

import numpy as np
import pandas as pd

import os
# one box "lat0,lat1,lon0,lon1", or several separated by ";"
BOXES = [tuple(float(v) for v in b.split(",")) for b in os.environ.get("BBOX", "24,50,-125,-66").split(";") if b.strip()]
BBOX = (min(b[0] for b in BOXES), max(b[1] for b in BOXES), min(b[2] for b in BOXES), max(b[3] for b in BOXES))
MAX_ALT = float(os.environ.get("MAX_ALT", "15000"))

cols = {k: [] for k in ["hex", "type", "t", "lat", "lon", "alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg", "src"]}
parts = []


def flush():
    global cols
    if not cols["t"]:
        return
    d = pd.DataFrame(cols)
    for k in ["hex", "type", "src"]:
        d[k] = d[k].astype("category")
    for k in ["lat", "lon"]:
        d[k] = d[k].astype("float64")
    for k in ["alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg"]:
        d[k] = pd.to_numeric(d[k], errors="coerce").astype("float32")
    parts.append(d)
    cols = {k: [] for k in cols}


def main():
    out = sys.argv[1]
    n_files = n_keep = n_bad = 0
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tf:
        for m in tf:
            if not m.isfile() or "trace_full" not in m.name:
                continue
            n_files += 1
            raw = tf.extractfile(m).read()
            try:  # a corrupt member (seen once in 2026-04-30) loses one aircraft, not the day
                if raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                d = json.loads(raw)
            except Exception:
                n_bad += 1
                continue
            t0 = d.get("timestamp", 0)
            hx = d.get("icao", "")
            typ = d.get("t", "") or ""
            for p in d.get("trace", []):
                lat, lon, alt = p[1], p[2], p[3]
                if lat is None or not (BBOX[0] < lat < BBOX[1] and BBOX[2] < lon < BBOX[3]):
                    continue
                if len(BOXES) > 1 and not any(b[0] < lat < b[1] and b[2] < lon < b[3] for b in BOXES):
                    continue
                if alt == "ground" or alt is None or alt > MAX_ALT:
                    continue
                cols["hex"].append(hx)
                cols["type"].append(typ)
                cols["t"].append(t0 + p[0])
                cols["lat"].append(lat)
                cols["lon"].append(lon)
                cols["alt_baro_ft"].append(alt)
                cols["alt_geom_ft"].append(p[10] if len(p) > 10 and p[10] is not None else np.nan)
                cols["gs_kt"].append(p[4] if p[4] is not None else np.nan)
                cols["track_deg"].append(p[5] if p[5] is not None else np.nan)
                cols["src"].append(p[9] if len(p) > 9 and p[9] is not None else "")
                n_keep += 1
            if n_files % 5000 == 0:
                flush()
                print(n_files, n_keep, flush=True)
    flush()
    df = pd.concat(parts, ignore_index=True)
    for k in ["hex", "type", "src"]:
        df[k] = df[k].astype("category")
    df.to_parquet(out)
    print("files", n_files, "points", n_keep, "aircraft", df.hex.nunique(), "unreadable", n_bad)


if __name__ == "__main__":
    main()
