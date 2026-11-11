"""Fetch ADSBExchange readsb-hist 5 s global snapshots, keep low-altitude CONUS aircraft.

Usage: python scripts/history/fetch_adsbx.py 2025/07/01 15 19 data/adsb_20250701.csv.gz [UNIX_CENTRES] [HALF_S]
  With UNIX_CENTRES (comma-separated), only snapshots within HALF_S (default 150) of a centre are fetched.
Output columns: t (unix s, position time), hex, type, cat, lat, lon, alt_baro_ft, alt_geom_ft,
gs_kt, track_deg, baro_rate_fpm, src (adsb/mlat/tisb/other).
"""
import sys, json, gzip, io, csv, urllib.request, concurrent.futures as cf

day, h0, h1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
CENTRES = [float(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
HALF = float(sys.argv[6]) if len(sys.argv) > 6 else 150.0
import os
BBOX = tuple(float(v) for v in os.environ.get("BBOX", "24,50,-125,-66").split(","))
WORKERS = int(os.environ.get("WORKERS", "12"))
MAX_ALT = 15000  # ft


def fetch(name):
    url = f"https://samples.adsbexchange.com/readsb-hist/{day}/{name}Z.json.gz"
    for attempt in range(4):
        try:
            raw = urllib.request.urlopen(url, timeout=60).read()
            break
        except Exception as e:  # noqa
            err = e
    else:
        return name, None
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    d = json.loads(raw)
    now = d["now"]
    rows = []
    for a in d["aircraft"]:
        lat, lon = a.get("lat"), a.get("lon")
        if lat is None or not (BBOX[0] < lat < BBOX[1] and BBOX[2] < lon < BBOX[3]):
            continue
        alt = a.get("alt_baro")
        if alt == "ground" or alt is None or alt > MAX_ALT:
            continue
        sp = a.get("seen_pos", 0.0)
        if sp > 6:  # stale position, would repeat
            continue
        src = "mlat" if "lat" in a.get("mlat", []) else ("tisb" if "lat" in a.get("tisb", []) else a.get("type", "other"))
        rows.append((round(now - sp, 1), a["hex"], a.get("t", ""), a.get("category", ""), lat, lon, alt,
                     a.get("alt_geom", ""), a.get("gs", ""), a.get("track", ""), a.get("baro_rate", ""), src))
    return name, rows


names = [f"{h:02d}{m:02d}{s:02d}" for h in range(h0, h1) for m in range(60) for s in range(0, 60, 5)]
if CENTRES:
    import calendar
    import time as _time
    d0 = calendar.timegm(_time.strptime(day, "%Y/%m/%d"))
    names = [n for n in names if any(abs(d0 + int(n[:2]) * 3600 + int(n[2:4]) * 60 + int(n[4:]) - c) <= HALF for c in CENTRES)]
    print("snapshots to fetch:", len(names), flush=True)
n = 0
with gzip.open(out, "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "hex", "type", "cat", "lat", "lon", "alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg", "baro_rate_fpm", "src"])
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for i, (name, rows) in enumerate(ex.map(fetch, names)):
            if rows is None:
                print("missing", name, flush=True)
                continue
            w.writerows(rows)
            n += len(rows)
            if i % 120 == 0:
                print(name, n, flush=True)
print("done", n)
