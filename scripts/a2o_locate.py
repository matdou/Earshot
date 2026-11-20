"""Australian Acoustic Observatory (A2O): with an exact (GPS) recorder clock, can locate place A2O sites?

A2O recorders (api.acousticobservatory.org, public, no login) keep GPS time; the API gives each site's position
only as an obfuscated public point (`location_obfuscated: true`; replicates Dry/Wet A/B of one region lie
0.2-4 km apart). That public point is the approximate centre here; the true point is unknown, so agreement
can only be stated as an offset from it and between replicates of one region.

Steps (each resumable; caches and all coordinates under data/a2o/, never in git):
  sites            site list + recording availability on the chosen ADS-B days -> data/a2o/sites.json
  plan             per site and day, close low props/rotors (closest approach <= 3 km of the public point, below
                   15,000 ft) per UTC hour from adsb.lol; keeps the 4 busiest daytime hours with audio
                   (>= MIN_N close passes each) -> data/a2o/plan.json
  fetch            the planned hours as 5-min FLAC segments at 8 kHz (API limit 300 s), turned into the
                   pipeline's spectrogram + loudness per hour; the FLAC is deleted
  run              per site, a ±5 km map (500 m grid) of earshot.locate.full_score for each hour at the exact
                   clock (each tonal test still scans ±8 s), and the same with the clock 2 h off (null, wrong
                   time with similar traffic). Leave one hour out (as scripts/site_failures.py): place chosen on
                   the other hours, ranked in the left-out hour's map; hour confirmed if rank <= 0.05, site
                   placed if >= 3 of 4.
  report           results/a2o_locate/per_site.csv, summary.json (offsets in metres from the public point only)

Usage: python scripts/a2o_locate.py sites|plan|fetch|run|report [--days 2025-01-15] [--procs 4] [--sites 253,..]
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from earshot import locate as L  # noqa: E402
from earshot.adsb import engine_class, flights, load_box  # noqa: E402
from earshot.audio import Spectrogram, decode, spectrogram  # noqa: E402
from earshot.config import AudioConfig  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.terrain import elevation  # noqa: E402

API = "https://api.acousticobservatory.org"
DATA, OUT = Path("data/a2o"), Path("results/a2o_locate")
# regions near cities / GA traffic (ids from /regions; chosen from the descriptions)
REGIONS = [53, 64, 1, 107, 86, 22, 13, 57, 62, 35, 103, 14, 52, 51, 61, 55, 43, 39, 6, 15]
R_BOX, G_BOX, SHIFT, SEG, MIN_N, CLOSE_M = 5000.0, 500.0, 7200.0, 300, 1, 3000.0
HALF_KM = R_BOX / 1000.0 + 9.0
P = {}


def api(path, body=None):
    for a in range(5):
        try:
            req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Accept": "application/json", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception:
            if a == 4:
                raise
            time.sleep(2 ** a)


def adsb_path(day):
    return DATA / f"adsb_{day.replace('-', '')}_aus_low.parquet"


def recordings(site, day):
    b = {"filter": {"site_id": {"eq": site}, "recorded_date": {"gteq": day + "T00:00:00Z", "lt": day + "T23:59:59Z"}},
         "paging": {"items": 40}, "projection": {"include": ["id", "recorded_date", "duration_seconds"]}}
    out = []
    for r in api("/audio_recordings/filter", b)["data"]:
        t = datetime.fromisoformat(r["recorded_date"].replace("Z", "+00:00")).timestamp()
        out.append(dict(id=r["id"], t0=t, dur=float(r["duration_seconds"])))
    return out


def cmd_sites(a):
    sites = [s for s in api("/sites?items=400")["data"] if s["region_id"] in REGIONS and s.get("latitude") is not None]
    rows = []
    for s in sites:
        recs = {d: recordings(s["id"], d) for d in a.days}
        rows.append(dict(site=s["id"], name=s["name"], region=s["region_id"], lat=s["latitude"], lon=s["longitude"],
                         obfuscated=s.get("location_obfuscated"), recs=recs))
        print(s["id"], s["name"], {d: round(sum(r["dur"] for r in v) / 3600, 1) for d, v in recs.items()}, flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(DATA / "sites.json", "w"))


def covered(recs, t0, dur=3580.0):
    for r in recs:
        if r["t0"] <= t0 and t0 + dur <= r["t0"] + r["dur"]:
            return r
    return None


def cmd_plan(a):
    sites = json.load(open(DATA / "sites.json"))
    plan, counts = [], []
    for s in sites:
        for day in a.days:
            recs = s["recs"].get(day, [])
            if not recs or not adsb_path(day).exists():
                continue
            d0 = datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()
            df = load_box(str(adsb_path(day)), s["lat"], s["lon"], 6.0, d0, d0 + 86400)
            segs = flights(df, s["lat"], s["lon"], 6.0, d0, d0 + 86400, keep=("prop", "rotor", "unknown"))
            close = [x for x in segs if np.hypot(*x.xyz[:, :2].T).min() <= CLOSE_M]
            tc = np.array([x.t[int(np.argmin(np.hypot(*x.xyz[:, :2].T)))] for x in close]) if close else np.zeros(0)
            local = float(np.round(s["lon"] / 15.0))  # solar-ish offset (h) for "daytime"
            hrs = []
            for h in range(24):
                t0 = d0 + 3600 * h
                lh = (h + local) % 24
                n = int(((tc >= t0) & (tc < t0 + 3600)).sum())
                counts.append(dict(site=s["site"], region=s["region"], day=day, hour_utc=h, n_close=n,
                                   audio=covered(recs, t0) is not None, daytime=7 <= lh < 19))
                if 7 <= lh < 19 and covered(recs, t0) and t0 + SHIFT + 3600 <= d0 + 86400 + 1800:
                    hrs.append((n, h))
            hrs = sorted(hrs, reverse=True)[:4]
            print(s["site"], s["name"], day, "close props/h (best 4):", hrs, flush=True)
            if len(hrs) == 4 and min(n for n, _ in hrs) >= MIN_N:
                plan.append(dict(site=s["site"], day=day, hours=sorted(h for _, h in hrs), n=[n for n, _ in hrs]))
    pd.DataFrame(counts).to_csv(DATA / "traffic_counts.csv", index=False)
    json.dump(plan, open(DATA / "plan.json", "w"), indent=1)
    print(f"{len(plan)} site-days planned", flush=True)


def hour_dir(site, day, h):
    return DATA / "audio" / f"{site}_{day}_{h:02d}"


def cmd_fetch(a):
    sites = {s["site"]: s for s in json.load(open(DATA / "sites.json"))}
    for p in json.load(open(DATA / "plan.json")):
        if a.sites and p["site"] not in a.sites:
            continue
        for h in p["hours"]:
            fetch_hour(sites[p["site"]]["recs"][p["day"]], p["site"], p["day"], h)


def fetch_hour(recs, site, day, h):
    """One UTC hour of a site's audio (recordings `recs` of that day) -> hour_dir: spec.npz, loudness.npz, piece.json."""
    d = hour_dir(site, day, h)
    if (d / "piece.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    t0 = datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() + 3600 * h
    r = covered(recs, t0)
    x8 = []
    for k in range(3600 // SEG):
        off = t0 - r["t0"] + k * SEG
        end = min(off + SEG, r["dur"] - 0.5)
        f = d / f"seg{k:02d}.flac"
        url = f"{API}/audio_recordings/{r['id']}/media.flac?start_offset={off:.3f}&end_offset={end:.3f}&sample_rate=8000"
        for att in range(5):
            try:
                subprocess.run(["curl", "-sSf", "-o", str(f), url], check=True, timeout=300)
                break
            except Exception:
                if att == 4:
                    raise
                time.sleep(5)
        x8.append(decode(str(f), 8000))
        f.unlink()
    x = np.concatenate(x8)
    cfg = AudioConfig()
    x2 = decode_resample(x, 8000, cfg.target_fs)
    spectrogram(x2, cfg).save(str(d / "spec.npz"))
    Loudness.from_audio(x, 8000).save(str(d / "loudness.npz"))
    json.dump(dict(t0=t0, recording=r["id"], offset_s=t0 - r["t0"], seconds=len(x) / 8000), open(d / "piece.json", "w"))
    print(f"fetched {d.name}: {len(x) / 8000:.0f} s", flush=True)


def decode_resample(x, fs_in, fs_out):
    from scipy.signal import resample_poly
    return resample_poly(x, fs_out, fs_in).astype(np.float32)


def grid(r, g):
    xs = np.arange(-r, r + 1, g)
    return np.array([(x, y) for y in xs for x in xs])


def load(s, p, pad=(2300.0, SHIFT + 2300.0)):
    """Hours of plan entry p into P; ADS-B from pad[0] before each hour to pad[1] after its end."""
    ground = float(elevation(s["lat"], s["lon"]))
    P.clear()
    for k, h in enumerate(p["hours"]):
        d = hour_dir(s["site"], p["day"], h)
        meta = json.load(open(d / "piece.json"))
        sp = Spectrogram.load(str(d / "spec.npz"))
        t0 = meta["t0"]
        lo, hi = t0 - pad[0], t0 + pad[1] + float(sp.t[-1])
        segs = flights(load_box(str(adsb_path(p["day"])), s["lat"], s["lon"], HALF_KM, lo, hi), s["lat"], s["lon"], HALF_KM, lo, hi,
                       ground_m=ground, keep=("prop", "rotor", "unknown", "jet"))
        props = [x for x in segs if engine_class(x.type) != "jet"]
        jets = [x for x in segs if engine_class(x.type) == "jet"]
        logpow = np.log(np.maximum(sp.W, 1e-3))
        cal = d / "chance.json"
        if not cal.exists():
            json.dump(L.calibrate_chance(sp, logpow, props, t0 - 1800, t0 + 1800), open(cal, "w"), default=float)
        P[k] = dict(sp=sp, logpow=logpow, ld=Loudness.load(str(d / "loudness.npz")), props=props, jets=jets,
                    pc=np.array(json.load(open(cal))["table"]), t0=t0, dur=float(sp.t[-1]))


def _sel(k, clock):
    p = P[k]
    a, b = p["t0"] + clock - 600.0, p["t0"] + clock + p["dur"] + 600.0
    keep = lambda g: [x for x in g if x.t[-1] >= a and x.t[0] <= b]
    return keep(p["props"]), keep(p["jets"])


def score(job):
    k, x, y, clock = job
    p = P[k]
    props, jets = _sel(k, clock)
    return float(L.full_score(p["sp"], p["logpow"], p["ld"], props, jets, np.array([x, y, 1.5]), p["t0"] + clock, p_chance=p["pc"])[0])


def loo(M, g):
    ps, places = [], []
    for k in range(len(M)):
        j = int(np.argmax(M.sum(0) - M[k]))
        ps.append(float((1 + np.sum(M[k] >= M[k, j])) / (M.shape[1] + 1)))
        places.append(g[j].tolist())
    return ps, g[int(np.argmax(M.sum(0)))].tolist(), places


def maps(pool, tag=""):
    """±R_BOX maps of the hours in P at the exact clock and 2 h off; leave-one-hour-out ranks and places."""
    g, res = grid(R_BOX, G_BOX), {}
    for kind, clock in (("true", 0.0), ("null", SHIFT)):
        M = np.array(pool.map(score, [(k, x, y, clock) for k in range(len(P)) for x, y in g], chunksize=16)).reshape(len(P), len(g))
        ps, best, places = loo(M, g)
        res[kind] = dict(ranks=ps, best_offset_m=best, loo_offset_m=places, max_sum=float(M.sum(0).max()),
                         n_props=[len(_sel(k, clock)[0]) for k in range(len(P))])
        print(f"{tag} {kind}: ranks " + " ".join(f"{q:.3f}" for q in ps) + f"; best ({best[0]:+.0f}, {best[1]:+.0f}) m", flush=True)
    return res


def cmd_run(a):
    sites = {s["site"]: s for s in json.load(open(DATA / "sites.json"))}
    for p in json.load(open(DATA / "plan.json")):
        if a.sites and p["site"] not in a.sites:
            continue
        f = DATA / "units" / f"{p['site']}_{p['day']}.json"
        if f.exists() or not all((hour_dir(p["site"], p["day"], h) / "piece.json").exists() for h in p["hours"]):
            continue
        s = sites[p["site"]]
        load(s, p)
        res = dict(site=p["site"], region=s["region"], name=s["name"], day=p["day"], hours=p["hours"], n_close=p["n"])
        with mp.get_context("fork").Pool(a.procs) as pool:
            res.update(maps(pool, f"{p['site']} {p['day']}"))
        f.parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(f, "w"), default=float)


def cmd_report(a):
    sites = {s["site"]: s for s in json.load(open(DATA / "sites.json"))}
    U = [json.load(open(f)) for f in sorted((DATA / "units").glob("*.json"))]
    rows = []
    for u in U:
        s = sites[u["site"]]
        reg = [v for v in sites.values() if v["region"] == s["region"]]
        clat, clon = np.mean([v["lat"] for v in reg]), np.mean([v["lon"] for v in reg])
        # public point of this replicate relative to the region's mean public point (m, east/north)
        pe = (s["lon"] - clon) * 111320.0 * np.cos(np.radians(clat))
        pn = (s["lat"] - clat) * 110574.0
        row = dict(site=u["site"], region=u["region"], name=u["name"], day=u["day"], hours_utc=" ".join(map(str, u["hours"])),
                   n_close=" ".join(map(str, u["n_close"])), public_from_region_e_m=round(pe), public_from_region_n_m=round(pn))
        for kind in ("true", "null"):
            r = u[kind]
            row[f"hours_{kind}"] = int(sum(q <= 0.05 for q in r["ranks"]))
            row[f"placed_{kind}"] = row[f"hours_{kind}"] >= 3
            row[f"ranks_{kind}"] = " ".join(f"{q:.3f}" for q in r["ranks"])
        b = u["true"]["best_offset_m"]
        row.update(best_e_m=b[0], best_n_m=b[1], best_dist_m=round(float(np.hypot(*b))),
                   best_from_region_e_m=round(b[0] + pe), best_from_region_n_m=round(b[1] + pn),
                   loo_spread_m=round(float(np.max([np.hypot(*(np.array(x) - np.array(b))) for x in u["true"]["loo_offset_m"]]))),
                   props_in_box=" ".join(map(str, u["true"]["n_props"])))
        rows.append(row)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "per_site.csv", index=False)
    cons = {}
    for reg, x in d[d.placed_true].groupby("region"):
        if len(x) >= 2:
            e, n = x.best_from_region_e_m.values, x.best_from_region_n_m.values
            pe, pn = x.public_from_region_e_m.values, x.public_from_region_n_m.values
            cons[int(reg)] = dict(sites=x.site.tolist(), placed_spread_m=round(float(np.hypot(e - e.mean(), n - n.mean()).max())),
                                  public_spread_m=round(float(np.hypot(pe - pe.mean(), pn - pn.mean()).max())))
    tc = pd.read_csv(DATA / "traffic_counts.csv") if (DATA / "traffic_counts.csv").exists() else None
    summ = dict(rule="hour confirmed if leave-one-hour-out rank <= 0.05 in a ±5 km, 500 m map at the exact clock; site placed if >= 3 of 4;"
                     " null = same with the clock 2 h off; offsets from the site's obfuscated public point",
                site_days=len(d), placed_true=int(d.placed_true.sum()) if len(d) else 0,
                hours_true=int(d.hours_true.sum()) if len(d) else 0, placed_null=int(d.placed_null.sum()) if len(d) else 0,
                hours_null=int(d.hours_null.sum()) if len(d) else 0, hours_total=4 * len(d),
                placed_sites=d[d.placed_true].site.tolist() if len(d) else [],
                placed_dist_from_public_m=d[d.placed_true].best_dist_m.tolist() if len(d) else [],
                replicate_consistency=cons)
    if tc is not None:
        day = tc[tc.daytime]
        summ["traffic"] = dict(sites_days=int(day.groupby(["site", "day"]).ngroups),
                               daytime_hours_with_audio=int(day.audio.sum()),
                               median_close_per_daytime_hour=float(day.n_close.median()),
                               share_hours_ge2=round(float((day.n_close >= 2).mean()), 3),
                               per_region_mean_close_per_hour={int(k): round(float(v), 2) for k, v in day.groupby("region").n_close.mean().items()})
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sites", "plan", "fetch", "run", "report"])
    ap.add_argument("--days", default="2025-01-15")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--sites", default="")
    a = ap.parse_args()
    a.days = a.days.split(",")
    a.sites = [int(x) for x in a.sites.split(",")] if a.sites else []
    dict(sites=cmd_sites, plan=cmd_plan, fetch=cmd_fetch, run=cmd_run, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
