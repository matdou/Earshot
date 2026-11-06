"""Fetch ADSBExchange readsb-hist 5 s global snapshots, keep low-altitude CONUS aircraft.

Usage: python scripts/fetch_adsbx.py 2025/07/01 15 19 data/adsb_20250701.csv.gz
Output columns: t (unix s, position time), hex, type, cat, lat, lon, alt_baro_ft, alt_geom_ft,
gs_kt, track_deg, baro_rate_fpm, src (adsb/mlat/tisb/other).
"""
import sys, json, gzip, io, csv, urllib.request, concurrent.futures as cf

day, h0, h1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
BBOX = (24.0, 50.0, -125.0, -66.0)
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
n = 0
with gzip.open(out, "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "hex", "type", "cat", "lat", "lon", "alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg", "baro_rate_fpm", "src"])
    with cf.ThreadPoolExecutor(12) as ex:
        for i, (name, rows) in enumerate(ex.map(fetch, names)):
            if rows is None:
                print("missing", name, flush=True)
                continue
            w.writerows(rows)
            n += len(rows)
            if i % 120 == 0:
                print(name, n, flush=True)
print("done", n)
