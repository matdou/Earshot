"""A2O sites picked by traffic: do sites near cities, GA fields or helicopter routes place more often than random ones?

scripts/a2o_locate.py took sites of regions chosen from their descriptions, on 4 days: exact (GPS) clocks, but thin
traffic (median 0 close props per hour), 3 of 11 site-days placed. Here all sites are ranked by close low traffic on
14 days first, the busiest days and hours of the top sites are picked, then the same fetch,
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
  verify_random  the same verify on the 11 site-days of scripts/a2o_locate (cached spectrograms, deleted after)
           -> data/a2o/targeted/random_verify/; report puts them in per_site.csv as set=random
  report   results/a2o_targeted/per_site.csv, summary.json (site ids, rates, ranks, offsets in metres only)

Usage: python scripts/a2o_targeted.py sites|days|traffic|plan|run|verify_random|report [--procs 4] [--top 14] [--max-units 22]
       [--aw <AircraftWitness data folder>]  (report: optional check of the site ranking on that open benchmark)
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
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import a2o_locate as A  # noqa: E402
from youtube_eval import rank_at, release_parts, stream_extract  # noqa: E402
from earshot.adsb import flights  # noqa: E402
from earshot.terrain import elevation  # noqa: E402

WORK, OUT = A.DATA / "targeted", Path("results/a2o_targeted")
BBOX = "-44.5,-9.5,112,155"  # Australia (as the earlier aus_low days)
ADSB_START, DAYS_N, LOW_M = date(2023, 3, 1), 12, 1500.0
STEP, SCAN_W = 16.0, 9000.0  # verify clock scan, as youtube_eval (rank_at: wrong clocks >= 5 min away)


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
        cands, n = [c for c, k in zip(cands, n) if k], [k for k in n if k]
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

    def one(day):
        out = A.adsb_path(day)
        if not out.exists():
            urls = release_parts(day.replace("-", "."))
            print(f"{day}: streaming {len(urls)} part(s)", flush=True)
            stream_extract(urls, out, BBOX)
            Path(str(out) + ".log").unlink(missing_ok=True)
            print(f"{day}: done", flush=True)
    with ThreadPoolExecutor(a.procs) as ex:
        list(ex.map(one, days))


def daytime_hours(lon):
    """UTC hours of the UTC day that are local 07-19 (offset round(lon / 15), as a2o_locate)."""
    off = int(np.round(lon / 15.0))
    return [h for h in range(24) if 7 <= (h + off) % 24 < 19]


def cmd_traffic(a):
    sites = j("sites_all.json")
    days = [d for d in j("days.json")["days"] + a.extra_days if A.adsb_path(d).exists()]
    with ThreadPoolExecutor(8) as ex:
        ground = dict(zip([s["site"] for s in sites], ex.map(_ground, sites)))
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



def site_rates():
    """Per site: close passes per local daytime hour over the sampled days (all hours; ADS-B only)."""
    t = pd.read_csv(WORK / "traffic.csv")
    r = t.groupby("site").agg(rate3=("n3", "mean"), rate5=("n5", "mean"), hours=("n3", "size"), audio_hours=("audio", "sum"))
    return t, r.sort_values("rate3", ascending=False)


def cmd_plan(a):
    t, r = site_rates()
    plan = []
    for site in r[r.audio_hours >= 4].index[:a.top]:
        opts = []
        for day, x in t[(t.site == site) & t.audio].groupby("day"):
            d0 = datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()
            x = x[d0 + 3600 * x.hour_utc + A.SHIFT + 3600 <= d0 + 86400 + 1800].sort_values("n3", ascending=False)[:4]
            if len(x) == 4 and x.n3.min() >= A.MIN_N:
                opts.append(dict(site=int(site), day=day, hours=sorted(x.hour_utc.tolist()), n=x.n3.tolist(), rate3=round(r.rate3[site], 3)))
        plan += sorted(opts, key=lambda o: -sum(o["n"]))[:a.per_site]
        print(site, f"{r.rate3[site]:.2f}/h", [(o["day"], o["n"]) for o in opts], flush=True)
    save(plan[:a.max_units], "plan.json")
    print(f"{len(plan[:a.max_units])} site-days planned")


def verify(pool, d0):
    """Clock scan at the public point (as youtube_eval): ranks of the true clock and of the ±2 h nulls among clocks
    >= 5 min away; only clocks whose shifted hours (+-20 min) stay inside the ADS-B day are used."""
    n = len(A.P)
    lo = max(-SCAN_W, min(0.0, d0 + 1200 - min(A.P[k]["t0"] for k in range(n))))
    hi = min(SCAN_W, max(0.0, d0 + 86400 - 1200 - max(A.P[k]["t0"] + A.P[k]["dur"] for k in range(n))))
    cs = np.arange(np.ceil(lo / STEP) * STEP, hi + 1e-6, STEP)
    S = np.array(pool.map(A.score, [(k, 0.0, 0.0, float(c)) for c in cs for k in range(n)], chunksize=8)).reshape(len(cs), n)
    nulls = [c for c in (-A.SHIFT, A.SHIFT) if lo <= c <= hi]
    tot = S.sum(1)
    return dict(clock_range_s=[float(cs[0]), float(cs[-1])], p_true=rank_at(tot, cs, 0.0),
                p_null={f"{c:+.0f}": rank_at(tot, cs, c) for c in nulls},
                best_clock_s=float(cs[int(np.argmax(tot))]),
                hours_true=[rank_at(S[:, k], cs, 0.0) for k in range(n)],
                hours_null={f"{c:+.0f}": [rank_at(S[:, k], cs, c) for k in range(n)] for c in nulls})


def cmd_run(a):
    sites = {s["site"]: s for s in j("sites_all.json")}
    for p in j("plan.json"):
        f = WORK / "units" / f"{p['site']}_{p['day']}.json"
        if f.exists():
            continue
        s = sites[p["site"]]
        recs = j(f"recs_{p['day']}.json")[str(p["site"])]
        try:
            for h in p["hours"]:
                A.fetch_hour(recs, p["site"], p["day"], h)
        except Exception as e:  # a gap or API failure: leave the unit for a later run
            print(f"{p['site']} {p['day']}: fetch failed ({e}); skipped", flush=True)
            continue
        A.load(s, p, pad=(SCAN_W + 2300.0, SCAN_W + 2300.0))
        d0 = datetime.fromisoformat(p["day"]).replace(tzinfo=timezone.utc).timestamp()
        tag = f"{p['site']} {p['day']}"
        res = dict(p, region=s["region"])
        with mp.get_context("fork").Pool(a.procs) as pool:
            res.update(A.maps(pool, tag))
            res["verify"] = v = verify(pool, d0)
        print(f"{tag} verify p {v['p_true']:.3f}, null {v['p_null']}", flush=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(f, "w"), default=float)
        if not a.keep_spec:
            keep = {(q["site"], q["day"], h) for q in json.load(open(A.DATA / "plan.json")) for h in q["hours"]
                    if not (WORK / "random_verify" / f"{q['site']}_{q['day']}.json").exists()}  # verify_random still needs
            for h in p["hours"]:
                if (p["site"], p["day"], h) not in keep:
                    (A.hour_dir(p["site"], p["day"], h) / "spec.npz").unlink(missing_ok=True)



def cmd_verify_random(a):
    """The same verify on the 11 random site-days of scripts/a2o_locate (their cached spectrograms), so both sets are
    compared on locate and on verify -> data/a2o/targeted/random_verify/<site>_<day>.json; then the cached
    spectrograms that no planned targeted unit still needs are deleted (--keep-spec keeps them)."""
    sites = {s["site"]: s for s in json.load(open(A.DATA / "sites.json"))}
    for p in json.load(open(A.DATA / "plan.json")):
        f = WORK / "random_verify" / f"{p['site']}_{p['day']}.json"
        if f.exists() or not (A.DATA / "units" / f"{p['site']}_{p['day']}.json").exists():
            continue
        if not all((A.hour_dir(p["site"], p["day"], h) / "spec.npz").exists() for h in p["hours"]):
            print(f"{p['site']} {p['day']}: spectrograms gone; skipped", flush=True)
            continue
        A.load(sites[p["site"]], p, pad=(SCAN_W + 2300.0, SCAN_W + 2300.0))
        d0 = datetime.fromisoformat(p["day"]).replace(tzinfo=timezone.utc).timestamp()
        with mp.get_context("fork").Pool(a.procs) as pool:
            v = verify(pool, d0)
        print(f"random {p['site']} {p['day']} verify p {v['p_true']:.3f}, null {v['p_null']}", flush=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(site=p["site"], day=p["day"], hours=p["hours"], verify=v), open(f, "w"), default=float)
    if a.keep_spec:
        return
    need = {(p["site"], p["day"], h) for p in j("plan.json") for h in p["hours"]
            if not (WORK / "units" / f"{p['site']}_{p['day']}.json").exists()}
    for p in json.load(open(A.DATA / "plan.json")):
        if (WORK / "random_verify" / f"{p['site']}_{p['day']}.json").exists():
            for h in p["hours"]:
                if (p["site"], p["day"], h) not in need:
                    (A.hour_dir(p["site"], p["day"], h) / "spec.npz").unlink(missing_ok=True)


def aw_check(path, rates):
    """Close (<= 3 km, <= 1,500 m) prop / turboprop / rotor passes per hour per A2O site in the AircraftWitness
    benchmark (5-min clips; passes.jsonl, coverage.jsonl), against the rates here (Spearman over common sites)."""
    import re
    from scipy.stats import spearmanr
    hrs, n = {}, {}
    for line in open(Path(path) / "coverage.jsonl"):
        if '"Australian Acoustic' in line and (c := json.loads(line))["cut_status"] == "present":
            s = int(re.match(r"A2O(\d+)_", c["recording_id"]).group(1))
            t = [datetime.fromisoformat(c[k].replace("Z", "+00:00")).timestamp() for k in ("recording_start_utc", "recording_end_utc")]
            hrs[s] = hrs.get(s, 0.0) + (t[1] - t[0]) / 3600
    for line in open(Path(path) / "passes.jsonl"):
        q = json.loads(line)
        if q["source"].startswith("Australian") and (q["aircraft_category"] or "-")[-1] in "PT" \
                and q["horizontal_distance_m"] <= 3000 and q["altitude_m"] <= LOW_M:
            s = int(q["recording_id"][3:].split("_")[0])
            n[s] = n.get(s, 0) + 1
    hd, nd = {}, {}  # the same per site-day (clips are 5 min, chosen by AircraftWitness, not a random sample of hours)
    for line in open(Path(path) / "coverage.jsonl"):
        if '"Australian Acoustic' in line and (c := json.loads(line))["cut_status"] == "present":
            k = c["recording_id"].rsplit("_", 1)[0]
            hd[k] = hd.get(k, 0.0) + 1 / 12
    for line in open(Path(path) / "passes.jsonl"):
        q = json.loads(line)
        if q["source"].startswith("Australian") and (q["aircraft_category"] or "-")[-1] in "PT" \
                and q["horizontal_distance_m"] <= 3000 and q["altitude_m"] <= LOW_M:
            k = q["recording_id"].rsplit("_", 1)[0]
            nd[k] = nd.get(k, 0) + 1
    busy = {k: nd.get(k, 0) / h for k, h in hd.items()}
    common = [s for s in hrs if s in rates.index]
    aw = {s: n.get(s, 0) / hrs[s] for s in common}
    rho = spearmanr([aw[s] for s in common], [rates.rate3[s] for s in common])
    return dict(sites=len(common), hours=round(sum(hrs[s] for s in common), 1), spearman=round(float(rho.statistic), 3),
                p=round(float(rho.pvalue), 4), aw_top5={str(s): round(v, 2) for s, v in sorted(aw.items(), key=lambda x: -x[1])[:5]},
                site_days=len(hd), site_days_ge3_per_hour=sum(v >= 3 for v in busy.values()),
                site_days_ge3_per_hour_with_1h=sum(v >= 3 and hd[k] >= 1 for k, v in busy.items()),
                note="AircraftWitness altitude is above the WGS84 ellipsoid, typed aircraft only")


RANDOM = dict(site_days=11, placed=3, hours=14, hours_total=44, placed_null=0, hours_null=5)  # results/a2o_locate


def _random_rate(sd):
    """Mean close passes per daytime hour (same count as here) of the random site-days of results/a2o_locate."""
    f = A.OUT / "per_site.csv"
    if not f.exists():
        return None
    q = [sd.rate3.get((x.site, x.day)) for x in pd.read_csv(f).itertuples()]
    q = [x for x in q if x is not None]
    return dict(n=len(q), mean=round(float(np.mean(q)), 3), median=round(float(np.median(q)), 3)) if q else None


def _set_summary(d):
    """Counts of one set of site-days (rows of per_site.csv)."""
    if not len(d):
        return dict(site_days=0)
    ok, v = d[~d.on_box_edge], d[d.verify_p_true.notna()] if "verify_p_true" in d else d.iloc[:0]
    return dict(site_days=len(d), sites=int(d.site.nunique()), mean_day_passes_per_hour_3km=round(float(d.day_passes_per_hour_3km.mean()), 3),
                close_passes_in_hours=int(sum(sum(map(int, x.split())) for x in d.n_close_3km)),
                placed=int(d.placed_true.sum()), placed_not_on_edge=int(ok.placed_true.sum()),
                hours=int(d.hours_true.sum()), hours_total=4 * len(d),
                placed_null=int(d.placed_null.sum()), hours_null=int(d.hours_null.sum()),
                verified_site_days=len(v), verify_supported=int(v.verify_supported.sum()),
                verify_supported_null=int(v.verify_supported_null.sum()), verify_null_draws=int(v.verify_n_null.sum()),
                verify_hours=int(v.verify_hours_true.sum()), verify_hours_total=4 * len(v),
                placed_site_days=[f"{x.site} {x.day}" for x in d[d.placed_true].itertuples()],
                placed_offset_m=d[d.placed_true].offset_m.tolist(),
                verify_supported_site_days=[f"{x.site} {x.day}" for x in v[v.verify_supported.astype(bool)].itertuples()])


def cmd_report(a):
    from scipy.stats import beta
    t, r = site_rates()
    sites = {s["site"]: s for s in j("sites_all.json")}
    U = [json.load(open(f)) | {"set": "targeted"} for p in j("plan.json")
         if (f := WORK / "units" / f"{p['site']}_{p['day']}.json").exists()]
    for p in json.load(open(A.DATA / "plan.json")):  # the random site-days of scripts/a2o_locate, verify added here
        f, g = A.DATA / "units" / f"{p['site']}_{p['day']}.json", WORK / "random_verify" / f"{p['site']}_{p['day']}.json"
        if f.exists():
            u = json.load(open(f))
            n = t.set_index(["site", "day", "hour_utc"]).n3
            U.append(u | {"set": "random", "n": [int(n.get((u["site"], u["day"], h), 0)) for h in u["hours"]],
                          "verify": json.load(open(g))["verify"] if g.exists() else None})
    rank = {s: i + 1 for i, s in enumerate(r.index)}
    sd = t.groupby(["site", "day"]).agg(rate3=("n3", "mean"), audio=("audio", "any"))
    rows = []
    for u in U:
        b, v = u["true"]["best_offset_m"], u["verify"]
        row = dict(set=u["set"], site=u["site"], region=u["region"], day=u["day"], traffic_rank=rank[u["site"]],
                   passes_per_hour_3km=round(r.rate3[u["site"]], 2), passes_per_hour_5km=round(r.rate5[u["site"]], 2),
                   day_passes_per_hour_3km=round(sd.rate3[(u["site"], u["day"])], 2),
                   hours_utc=" ".join(map(str, u["hours"])), n_close_3km=" ".join(map(str, u["n"])))
        for kind in ("true", "null"):
            row[f"hours_{kind}"] = int(sum(q <= 0.05 for q in u[kind]["ranks"]))
            row[f"placed_{kind}"] = row[f"hours_{kind}"] >= 3
            row[f"ranks_{kind}"] = " ".join(f"{q:.3f}" for q in u[kind]["ranks"])
        row.update(offset_m=round(float(np.hypot(*b))), on_box_edge=max(map(abs, b)) >= A.R_BOX,
                   loo_spread_m=round(max(float(np.hypot(*(np.array(x) - np.array(b)))) for x in u["true"]["loo_offset_m"])))
        if v:
            row.update(verify_p_true=round(v["p_true"], 4), verify_supported=v["p_true"] <= 0.05,
                       verify_p_null=" ".join(f"{k}:{q:.3f}" for k, q in v["p_null"].items()),
                       verify_supported_null=sum(q <= 0.05 for q in v["p_null"].values()), verify_n_null=len(v["p_null"]),
                       verify_hours_true=int(sum(q <= 0.05 for q in v["hours_true"])), best_clock_s=v["best_clock_s"])
        rows.append(row)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "per_site.csv", index=False)
    dr, d = d[d.set == "random"], d[d.set == "targeted"]
    # traffic over all sites and sampled days; site-days with >= 3 close passes per daytime hour
    busy = sd.rate3 >= 3
    durs = [q["dur"] for f in WORK.glob("recs_*.json") for v in json.load(open(f)).values() for q in v]
    rec_days = {s: sites[s]["n_rec_since_adsb"] * np.mean(durs) / 86400 for s in r.index}
    share = busy.groupby("site").mean()
    est = float(sum(share[s] * rec_days[s] for s in r.index))
    summ = dict(
        rule="as results/a2o_locate: hour confirmed if leave-one-hour-out rank <= 0.05 in a ±5 km, 500 m map at the exact clock; "
             "site-day placed if >= 3 of 4; null = clock + 2 h. verify: rank of the exact clock among clocks >= 5 min away "
             "(16 s steps, up to ±2.5 h inside the ADS-B day) at the public point; null = the same rank at ±2 h. "
             "Close pass: prop / rotor / untyped, closest approach <= 3 km of the public point, <= 1,500 m above the site, local 07-19.",
        traffic=dict(sites=int(len(r)), days=sorted(t.day.unique().tolist()), daytime_hours_per_site=int(r.hours.median()),
                     median_rate3=round(float(r.rate3.median()), 3), median_rate5=round(float(r.rate5.median()), 3),
                     share_sites_rate3_ge1=round(float((r.rate3 >= 1).mean()), 3),
                     share_sites_rate3_ge3=round(float((r.rate3 >= 3).mean()), 3),
                     quantiles_rate3={f"q{int(q * 100)}": round(float(r.rate3.quantile(q)), 3) for q in (0.5, 0.75, 0.9, 0.95)},
                     top10=[dict(site=int(s), region=int(sites[s]["region"]), rate3=round(x.rate3, 2), rate5=round(x.rate5, 2),
                                 audio_hours_sampled=int(x.audio_hours), last_recording=sites[s]["last"])
                            for s, x in r.head(10).iterrows()],
                     sites_with_audio_on_sampled_days=int((r.audio_hours > 0).sum()),
                     median_rate3_sites_with_audio=round(float(r[r.audio_hours > 0].rate3.median()), 3)),
        busy_site_days=dict(rule="site-day with mean >= 3 close passes (3 km) per daytime hour",
                            sampled=int(busy.sum()), sampled_of=int(len(sd)), sampled_with_audio=int((busy & sd.audio).sum()),
                            sampled_with_audio_of=int(sd.audio.sum()), sites=sorted(int(s) for s in share[share > 0].index),
                            share_upper95=round(float(beta.ppf(0.95, busy.sum() + 1, len(sd) - busy.sum())), 5),
                            a2o_site_days_since_2023_03=round(float(sum(rec_days.values()))), estimated_busy_a2o_site_days=round(est),
                            estimated_busy_upper95=round(float(beta.ppf(0.95, busy.sum() + 1, len(sd) - busy.sum())) * sum(rec_days.values())),
                            site_days_ge1=int((sd.rate3 >= 1).sum()), site_days_ge1_with_audio=int(((sd.rate3 >= 1) & sd.audio).sum()),
                            hours_ge3=int((t.n3 >= 3).sum()), hours_of=int(len(t))),
        targeted=_set_summary(d),
        random=_set_summary(dr) | dict(recorded_in_a2o_locate=RANDOM, rate3_of_its_site_days=_random_rate(sd)))
    if len(d) and len(dr):
        from scipy.stats import fisher_exact
        f = lambda k: fisher_exact([[int(d[k].sum()), len(d) - int(d[k].sum())], [int(dr[k].sum()), len(dr) - int(dr[k].sum())]],
                                   alternative="greater").pvalue
        summ["targeted_vs_random"] = dict(fisher_p_placed=round(float(f("placed_true")), 4),
                                          fisher_p_verify=round(float(f("verify_supported")), 4) if dr.verify_supported.notna().all() else None)
    if a.aw and Path(a.aw).exists():
        summ["aircraftwitness_check"] = aw_check(a.aw, r)
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sites", "days", "traffic", "plan", "run", "verify_random", "report"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--top", type=int, default=14)
    ap.add_argument("--max-units", type=int, default=22)
    ap.add_argument("--per-site", type=int, default=2)
    ap.add_argument("--extra-days", default="2025-01-15,2026-02-11", help="ADS-B days already on disk (a2o_locate)")
    ap.add_argument("--keep-spec", action="store_true")
    ap.add_argument("--aw", default="", help="AircraftWitness data folder (passes.jsonl, coverage.jsonl): optional check")
    a = ap.parse_args()
    a.extra_days = [d for d in a.extra_days.split(",") if d]
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
