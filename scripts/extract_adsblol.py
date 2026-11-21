"""Stream an adsb.lol globe_history day tarball and keep low-altitude CONUS trace points.

Usage: cat day.tar.aa day.tar.ab | python scripts/extract_adsblol.py out.parquet
Columns: hex, type, t (unix s), lat, lon, alt_baro_ft, alt_geom_ft, gs_kt, track_deg, src
"""
import gzip
import json
import sys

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


def _header_ok(h):
    if len(h) < 512 or h[257:262] != b"ustar":
        return False
    try:
        want = int(h[148:156].strip(b"\0 ") or b"-1", 8)
    except ValueError:
        return False
    return sum(h[:148]) + 32 * 8 + sum(h[156:512]) == want


def tar_members(f, chunk=1 << 22):
    """(name, data) of the regular files of a tar stream. Unlike tarfile's stream mode, a corrupt stretch (seen in the
    2026-04-30 archive: tarfile stops there as if the archive ended) is skipped: the reader looks for the next valid
    header (ustar magic + checksum) and goes on. Yields ("", None) once per resync."""
    buf, pos, eof = bytearray(), 0, False

    def fill(n):
        nonlocal buf, pos, eof
        if pos > (1 << 24):
            del buf[:pos]
            pos = 0
        while not eof and len(buf) - pos < n:
            b = f.read(chunk)
            if not b:
                eof = True
            buf += b
        return len(buf) - pos >= n
    while fill(512):
        h = bytes(buf[pos:pos + 512])
        if h == bytes(512):
            pos += 512
            continue
        if not _header_ok(h):
            yield "", None
            while True:  # byte-level search for the next header
                fill(1 << 20)
                i = buf.find(b"ustar", pos + 258)
                if i < 0:
                    if eof:
                        return
                    pos = max(pos, len(buf) - 600)
                    continue
                if fill(i - 257 - pos + 512) and _header_ok(bytes(buf[i - 257:i + 255])):
                    pos = i - 257
                    break
                pos = i - 257 + 1
            continue
        size = int(h[124:136].strip(b"\0 ") or b"0", 8)
        name = (h[345:500].rstrip(b"\0") + b"/" if h[345] else b"") + h[:100].rstrip(b"\0")
        n = (size + 511) // 512 * 512
        if not fill(512 + n):
            return
        data = bytes(buf[pos + 512:pos + 512 + size])
        pos += 512 + n
        if h[156:157] in (b"0", b"\0"):
            yield name.decode("utf-8", "replace"), data


def main():
    out = sys.argv[1]
    n_files = n_keep = n_bad = n_resync = 0
    for name, raw in tar_members(sys.stdin.buffer):
        if raw is None:
            n_resync += 1
            continue
        if "trace_full" not in name:
            continue
        n_files += 1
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
    print("files", n_files, "points", n_keep, "aircraft", df.hex.nunique(), "unreadable", n_bad, "resyncs", n_resync)


if __name__ == "__main__":
    main()
