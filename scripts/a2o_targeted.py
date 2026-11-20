"""A2O sites picked by traffic: do sites near cities, GA fields or helicopter routes place more often than random ones?

scripts/a2o_locate.py picked A2O sites at random: exact (GPS) clocks, but thin low traffic (median 0 close props per
hour), 3 of 11 site-days placed. Here sites and days are chosen by close low traffic first, then the same fetch,
locate (±5 km box, leave one hour out, +2 h null) and a verify (as scripts/youtube_eval.py: rank of the true clock
among clocks >= 5 min away, at the site's public point; the same rank at ±2 h is the null) are run.

Steps (resumable; site positions, traffic tables and audio caches under data/a2o/, never in git):
  sites    every A2O site with a public (obfuscated) position: first / last recording, recordings since adsb.lol
           starts (2023-03) -> data/a2o/targeted/sites_all.json
  days     candidate days (10th and 25th of each month): how many sites have audio; DAYS_N days spread over the
           period, most sites first -> data/a2o/targeted/days.json; each day's adsb.lol archive streamed (no tarball
           on disk) through scripts/extract_adsblol.py, Australia, below 15,000 ft -> data/a2o/adsb_<day>_aus_low.parquet
  traffic  per site, day and local daytime hour (07-19, offset round(lon / 15) as a2o_locate): props, rotorcraft and
           untyped (the existing filter) with closest approach <= 3 km and <= 5 km of the public point, below
           1,500 m above the site; audio cover of each hour -> data/a2o/targeted/traffic.csv
  plan     sites ranked by close passes (3 km) per daytime hour; for the top sites the days with audio, the 4
           busiest daytime hours (each >= 1 close pass, + 2 h still inside the ADS-B day) -> data/a2o/targeted/plan.json
  run      per planned site-day: fetch the 4 hours (a2o_locate.fetch_hour, data/a2o/audio/ layout), locate true and
           null (a2o_locate), verify clock scan, then the 45 MB spectrograms are deleted (--keep-spec keeps them)
           -> data/a2o/targeted/units/<site>_<day>.json
  report   results/a2o_targeted/per_site.csv, summary.json (site ids, rates, ranks, offsets in metres only)

Usage: python scripts/a2o_targeted.py sites|days|traffic|plan|run|report [--procs 4] [--top 12] [--max-units 22]
"""
import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import a2o_locate as A  # noqa: E402
from youtube_eval import rank_at, release_parts, stream_extract  # noqa: E402
from earshot.adsb import flights  # noqa: E402
from earshot.terrain import elevation  # noqa: E402

WORK, OUT = A.DATA / "targeted", Path("results/a2o_targeted")
BBOX = "-44.5,-9.5,112,155"  # Australia (as the earlier aus_low days)
ADSB_START, DAYS_N, LOW_M = date(2023, 3, 1), 12, 1500.0
STEP, SCAN_W, GAP = 16.0, 9000.0, 300.0  # verify clock scan, as youtube_eval


def j(name):
    return json.load(open(WORK / name))


def save(obj, name):
    WORK.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(WORK / name, "w"), indent=1, default=float)


def total(body):
    return A.api("/audio_recordings/filter", body | {"paging": {"items": 1}, "projection": {"include": ["id"]}})["meta"]["paging"]["total"]


def first_last(site):
    b = {"filter": {"site_id": {"eq": site}}, "paging": {"items": 1}, "projection": {"include": ["recorded_date"]}}
    out = []
    for d in ("asc", "desc"):
        r = A.api("/audio_recordings/filter", b | {"sorting": {"order_by": "recorded_date", "direction": d}})["data"]
        out.append(r[0]["recorded_date"][:10] if r else None)
    since = total({"filter": {"site_id": {"eq": site}, "recorded_date": {"gteq": ADSB_START.isoformat() + "T00:00:00Z"}}})
    return out + [since]


def cmd_sites(a):
    S = [s for s in A.api("/sites?items=400")["data"] if s.get("latitude") is not None]
    with ThreadPoolExecutor(8) as ex:
        fl = list(ex.map(lambda s: first_last(s["id"]), S))
    rows = [dict(site=s["id"], name=s["name"], region=s["region_id"], lat=s["latitude"], lon=s["longitude"],
                 first=f, last=l, n_rec_since_adsb=n) for s, (f, l, n) in zip(S, fl)]
    save(rows, "sites_all.json")
    print(f"{len(rows)} sites with a public position; {sum(r['n_rec_since_adsb'] > 0 for r in rows)} record after {ADSB_START}")


def day_recordings(day):
    """{site: [recordings]} of all recordings that overlap a UTC day (starting up to 4 h before it)."""
    d0 = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    lo = (d0 - timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    hi = (d0 + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out, page = {}, 1
    while True:
        b = {"filter": {"recorded_date": {"gteq": lo, "lt": hi}}, "paging": {"items": 500, "page": page},
             "projection": {"include": ["id", "recorded_date", "duration_seconds", "site_id"]}}
        r = A.api("/audio_recordings/filter", b)
        for x in r["data"]:
            t = datetime.fromisoformat(x["recorded_date"].replace("Z", "+00:00")).timestamp()
            out.setdefault(x["site_id"], []).append(dict(id=x["id"], t0=t, dur=float(x["duration_seconds"])))
        if page >= r["meta"]["paging"]["max_page"]:
            return {s: v for s, v in out.items() if any(q["t0"] + q["dur"] > d0.timestamp() for q in v)}
        page += 1


def cmd_days(a):
    f = WORK / "days.json"
    if not f.exists():
        cands = [date(y, m, d) for y in range(2023, 2027) for m in range(1, 13) for d in (10, 25)]
        cands = [c for c in cands if ADSB_START <= c <= date.today() - timedelta(days=7)]
        with ThreadPoolExecutor(6) as ex:
            n = list(ex.map(lambda c: len(day_recordings(c.isoformat())), cands))
        bins = np.array_split(np.arange(len(cands)), DAYS_N)
        pick = []
        for b in bins:
            for i in sorted(b, key=lambda i: -n[i]):
                if release_parts(cands[i].strftime("%Y.%m.%d")):
                    pick.append(i)
                    break
        save(dict(candidates={c.isoformat(): k for c, k in zip(cands, n)}, days=[cands[i].isoformat() for i in pick]), "days.json")
    days = j("days.json")["days"] + a.extra_days
    print("days:", days, flush=True)
    for day in days:
        out = A.adsb_path(day)
        if out.exists():
            continue
        urls = release_parts(day.replace("-", "."))
        print(f"{day}: streaming {len(urls)} part(s)", flush=True)
        stream_extract(urls, out, BBOX)
        Path(str(out) + ".log").unlink(missing_ok=True)


def daytime_hours(lon):
    """UTC hours of the UTC day that are local 07-19 (offset round(lon / 15), as a2o_locate)."""
    off = int(np.round(lon / 15.0))
    return [h for h in range(24) if 7 <= (h + off) % 24 < 19]


def cmd_traffic(a):
    sites = j("sites_all.json")
    days = [d for d in j("days.json")["days"] + a.extra_days if A.adsb_path(d).exists()]
    ground = {s["site"]: g for s, g in zip(sites, ThreadPoolExecutor(8).map(lambda s: _ground(s), sites))}
    rows = []
    for day in days:
        d0 = datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()
        df = pd.read_parquet(A.adsb_path(day))
        df = df[df.alt_baro_ft <= 10000]
        recs = day_recordings(day)
        for s in sites:
            sub = df[(df.lat - s["lat"]).abs().lt(0.12) & (df.lon - s["lon"]).abs().lt(0.15)]
            segs = flights(sub, s["lat"], s["lon"], 6.0, d0, d0 + 86400, ground_m=ground[s["site"]]) if len(sub) else []
            tc, dc = [], []
            for x in segs:
                h = np.hypot(*x.xyz[:, :2].T)
                i = int(np.argmin(h))
                if h[i] <= 5000 and x.xyz[i, 2] <= LOW_M:
                    tc.append(x.t[i])
                    dc.append(h[i])
            tc, dc = np.array(tc), np.array(dc)
            r = recs.get(s["site"], [])
            for h in daytime_hours(s["lon"]):
                t0 = d0 + 3600 * h
                m = (tc >= t0) & (tc < t0 + 3600)
                rows.append(dict(site=s["site"], region=s["region"], day=day, hour_utc=h, n3=int((m & (dc <= 3000)).sum()),
                                 n5=int(m.sum()), audio=A.covered(r, t0) is not None))
        print(day, f"{sum(x['n3'] for x in rows if x['day'] == day)} close passes (3 km) at {len(sites)} sites", flush=True)
        save({str(k): v for k, v in recs.items()}, f"recs_{day}.json")
    pd.DataFrame(rows).to_csv(WORK / "traffic.csv", index=False)


def _ground(s):
    try:
        return float(elevation(s["lat"], s["lon"]))
    except Exception:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sites", "days", "traffic", "plan", "run", "report"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--max-units", type=int, default=22)
    ap.add_argument("--extra-days", default="")
    ap.add_argument("--keep-spec", action="store_true")
    a = ap.parse_args()
    a.extra_days = [d for d in a.extra_days.split(",") if d]
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
