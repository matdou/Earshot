"""Rank YouTube cameras by low, close propeller and rotor traffic (ADS-B only), to pick which to record or download.

Inputs (local only, never in git): data/youtube/vr_live.txt (first line a summary, then "<video id> <title>" per live
stream) and data/youtube/vr_cams.json (town-level camera positions estimated from the title, with the time zone;
"lat": null for an unknown or ambiguous town).

Per adsb.lol day: the globe_history archive is streamed (scripts/youtube_eval.py, no tarball on disk; a copy left by
fetch_adsblol_day.py in data/adsblol_<year> is read instead) into a temporary low-altitude extraction that is deleted
once counted. Per camera and local day: passes of props and helicopters (engine_class prop or rotor) within 3 km /
5 km horizontally of the camera, below MAX_AGL_M above its ground, between 7:00 and 19:00 local time; a pass is one
visit, so a tour helicopter that comes back after more than 10 min counts again, and within 3 km over the whole local day (passes3_per_h_24h, for streams that run day and night).
Counts are cached per day in data/youtube/<cams stem>_counts_<day>.json.
Other camera lists (e.g. one entry per camera of archived channels): --cams FILE --live FILE --out FILE; cameras
anywhere in the world are extracted in one pass (one box per 10-degree group of cameras).

Output: data/youtube/vr_live_ranked.csv or --out (id, title, town, unknown_position, daytime_h, passes3_per_h, passes5_per_h, passes3_per_h_24h,
passes3_by_day), best first. No coordinates.

Usage: python scripts/rank_live_cams.py [--days 2026.11.07 2026.11.18 2026.11.19]
"""
import argparse
import json
import sys
from datetime import datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from earshot.adsb import flights, load_box  # noqa: E402
from earshot.terrain import elevation  # noqa: E402
from youtube_eval import release_parts, stream_extract  # noqa: E402

YT = ROOT / "data/youtube"
CAMS = YT / "vr_cams.json"
OUT = YT / "vr_live_ranked.csv"
DAYS = ["2026.11.07", "2026.11.18", "2026.11.19"]
RADII = (3000.0, 5000.0)
MAX_AGL_M = 1500.0
MAX_ALT_FT = 13000  # extraction ceiling (MSL): 1500 m above the highest camera ground (Laramie, ~2200 m)
HALF_KM = 5.0
DAYTIME = (time(7), time(19))
PASS_GAP_S = 600.0  # a new pass when the same aircraft comes back after 10 min outside the radius


def parts(day):
    """The day's archive parts: the local copy in data/adsblol_<year> when complete, else the adsb.lol URLs."""
    urls = release_parts(day)
    local = [ROOT / f"data/adsblol_{day[:4]}" / u.rsplit("/", 1)[1] for u in urls]
    return [p.as_uri() for p in local] if urls and all(p.exists() for p in local) else urls


def close_passes(path, lat, lon, tz, t0, t1):
    """{local date: [daytime hours inside [t0, t1), sources within 3 km, within 5 km, within 3 km at any hour]}."""
    z = ZoneInfo(tz)
    wins = {}
    for d in sorted({datetime.fromtimestamp(t, z).date() for t in (t0, t1 - 1)}):
        a, b = (max(t0, datetime.combine(d, DAYTIME[0], z).timestamp()), min(t1, datetime.combine(d, DAYTIME[1], z).timestamp()))
        if b > a:
            wins[d.isoformat()] = (a, b)
    segs = flights(load_box(str(path), lat, lon, HALF_KM, t0, t1), lat, lon, HALF_KM, t0, t1,
                   ground_m=float(elevation(lat, lon)), keep=("prop", "rotor"))
    # times each aircraft is low and inside each radius; a pass is a visit, split at gaps > PASS_GAP_S
    inside = {R: {} for R in RADII}
    for s in segs:
        r, low = np.hypot(s.xyz[:, 0], s.xyz[:, 1]), s.xyz[:, 2] <= MAX_AGL_M
        for R in RADII:
            tt = s.t[low & (r <= R)]
            if len(tt):
                inside[R].setdefault(s.source, []).append(tt)

    def passes(R, a, b):
        n = 0
        for parts in inside[R].values():
            tt = np.sort(np.concatenate(parts))
            tt = tt[(tt >= a) & (tt < b)]
            n += int(len(tt) > 0) + int((np.diff(tt) > PASS_GAP_S).sum())
        return n
    # the whole-day count goes on the first local date (the window [t0, t1) is one UTC day)
    return {d: [round((b - a) / 3600, 3)] + [passes(R, a, b) for R in RADII]
            + [passes(RADII[0], t0, t1) if i == 0 else 0] for i, (d, (a, b)) in enumerate(wins.items())}


def boxes(cams, pad_lat=0.2, pad_lon=0.3):
    """BBOX for extract_adsblol.py: one box per 10-degree group of cameras, joined by ';'."""
    groups = {}
    for c in cams.values():
        groups.setdefault((c["lat"] // 10, c["lon"] // 10), []).append(c)
    return ";".join(f"{min(c['lat'] for c in g) - pad_lat:.2f},{max(c['lat'] for c in g) + pad_lat:.2f},"
                    f"{min(c['lon'] for c in g) - pad_lon:.2f},{max(c['lon'] for c in g) + pad_lon:.2f}"
                    for g in groups.values())


def day_counts(day, cams, tag="vr"):
    """Stream one adsb.lol day into a temporary extraction, count at every placed camera, delete the extraction."""
    bbox = boxes(cams)
    tmp = YT / f"{tag}_adsb_{day.replace('.', '')}.parquet"
    t0 = datetime.strptime(day, "%Y.%m.%d").replace(tzinfo=timezone.utc).timestamp()
    try:
        stream_extract(parts(day), tmp, bbox, max_alt=MAX_ALT_FT)
        memo = {}
        for c in cams.values():
            key = (c["lat"], c["lon"], c["tz"])
            if key not in memo:
                memo[key] = close_passes(tmp, *key, t0, t0 + 86400)
                print(f"  {day} {c['town']}: {memo[key]}", flush=True)
        Path(str(tmp) + ".log").unlink(missing_ok=True)
        return {vid: memo[(c["lat"], c["lon"], c["tz"])] for vid, c in cams.items()}
    finally:
        tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", nargs="+", default=DAYS)
    ap.add_argument("--live", default=str(YT / "vr_live.txt"))
    ap.add_argument("--cams", default=str(CAMS))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    C = json.loads(Path(a.cams).read_text())
    tag = Path(a.cams).stem.removesuffix("_cams")
    live = [ln.split(" ", 1) for ln in Path(a.live).read_text().splitlines()[1:] if ln.strip()]
    placed = {vid: C[vid] for vid, _ in live if C.get(vid, {}).get("lat") is not None}
    per = {vid: {} for vid in placed}  # vid -> local date -> [hours, n3, n5]
    for day in a.days:
        f = YT / f"{tag}_counts_{day.replace('.', '')}.json"
        if not f.exists():
            f.write_text(json.dumps(day_counts(day, placed, tag)))
        for vid, dd in json.loads(f.read_text()).items():
            for d, v in dd.items():
                if vid in per:
                    old = per[vid].get(d, [0, 0, 0, 0])
                    per[vid][d] = [x + y for x, y in zip(old, v)]
    rows = []
    for vid, title in live:
        dd = per.get(vid, {})
        h = sum(v[0] for v in dd.values())
        rows.append(dict(id=vid, title=title, town=C.get(vid, {}).get("town", ""), unknown_position=vid not in placed,
                         daytime_h=round(h, 1),
                         passes3_per_h=round(sum(v[1] for v in dd.values()) / h, 3) if h else np.nan,
                         passes5_per_h=round(sum(v[2] for v in dd.values()) / h, 3) if h else np.nan,
                         passes3_per_h_24h=round(sum(v[3] for v in dd.values()) / (24 * len(a.days)), 3) if h else np.nan,
                         passes3_by_day=" ".join(f"{d}:{v[1]}" for d, v in sorted(dd.items()))))
    df = pd.DataFrame(rows).sort_values(["passes3_per_h", "passes5_per_h"], ascending=False, na_position="last")
    df.to_csv(a.out, index=False)
    print(f"{len(placed)} of {len(live)} cams placed; median passes per daytime hour within 3 km "
          f"{df.passes3_per_h.median():.3f}, within 5 km {df.passes5_per_h.median():.3f} -> {a.out}")
    print(df.head(40)[["id", "town", "passes3_per_h", "passes5_per_h", "passes3_per_h_24h", "passes3_by_day"]].to_string(index=False))


if __name__ == "__main__":
    main()
