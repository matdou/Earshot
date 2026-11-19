"""Why do whole Eclipse sites fail? For the 13 sites whose 4 hours all fail (arm A of results/ab_law_alt292: rank of the
place chosen without the hour <= 0.05 confirms the hour, >= 3 of 4 places the site) and the 4 sites with 4 of 4, three
explanations are tested against a null run that gets exactly the same widening:
  H1 recorder clock off by more than the search (scripts/eclipse_joint.py: ±30 s around the start, up to 3 passes).
     Scan the clock over ±60 min in 16 s steps at the reported point (each tonal test already scans ±8 s), then for
     each left-out hour choose the clock on the OTHER three hours only (best of the scan, refined in 2 s steps), map
     all hours at that clock (±5 km, 500 m grid), choose the place on the other three, rank it in the left-out map.
     Windows ±90 s (baseline, same procedure), ±10 min, ±60 min.
  H2 coordinates off by more than the box: the eclipse_joint procedure (clock from arm A, one ±30 s rescan at the best
     place) on a ±15 km box, 750 m grid, ranks in the whole box and in its ±5.25 km middle (baseline).
  Null (both): the same, with the clock centred 2 h off (+2 h if the file starts before 17:00 UTC, else -2 h): wrong
     time, similar traffic. A rescue counts only if the widened true run places the site and the widened null rarely
     places any.
  H3 (all 34 sites, data on disk): background level of the hour (real_flybys.background), and at the reported point
     and arm A clock, the props within 2 km found (z > 4) against expected under the law in use, and the z of the
     closest predicted flyby.
Caches under data/site_failures/ (units/*.json, maps/*.npy); resumable, one line per finished unit; at most --procs
workers. Writes results/site_failures/per_site.csv and summary.json (offsets in metres only, no coordinates).

Usage: python scripts/site_failures.py [--procs 4] [--sites 426,...] [--only h3,scan,h1,h2] [--report]
"""
import argparse
import warnings
import glob
import json
import multiprocessing as mp
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eclipse_joint as EJ  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.adsb import engine_class, flights, load_box  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.terrain import elevation  # noqa: E402

FAIL = [426, 231, 281, 757, 377, 783, 903, 367, 890, 290, 836, 419, 264]
CTRL = [755, 115, 53, 146]
DAY, DATA = "data/adsb_20240408_conus_low.parquet", "data/eclipse_pilot"
CACHE, OUT = Path("data/site_failures"), Path("results/site_failures")
STEP, SCAN_W, WINDOWS, SHIFT = 16.0, 3600.0, (90, 600, 3600), 7200.0
H1_R, H1_G, H2_R, H2_G, SUB_R = 5000.0, 500.0, 15000.0, 750.0, 5250.0
HALF_KM = H2_R / 1000.0 + 9.0
BG_BAND_HZ = (50.0, 600.0)
P = {}  # the current site's pieces (set before the pool forks)
_SEL = {}


def grid(r, g):
    xs = np.arange(-r, r + 1, g)
    return np.array([(x, y) for y in xs for x in xs])


def load(site):
    """P[k] = hour k of the site with traffic in a ±HALF_KM box over the whole clock range (true and null)."""
    s = EJ.site_row(site)[0]
    t_file = datetime.strptime(str(s.daytime_wav)[:-4], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    work = Path(DATA) / f"ESID_{site}" / "split_4h_4"
    ground = float(elevation(s.lat, s.lon))
    shift = SHIFT if datetime.fromtimestamp(t_file, timezone.utc).hour < 17 else -SHIFT
    P.clear()
    for k in range(4):
        d = work / "ABCDEFGH"[k]
        off, dur = json.load(open(d / "piece.json"))
        sp = Spectrogram.load(str(d / "spec.npz"))
        t0 = t_file + off
        lo, hi = t0 + min(0.0, shift) - SCAN_W - 2300, t0 + dur + max(0.0, shift) + SCAN_W + 2300
        segs = flights(load_box(DAY, s.lat, s.lon, HALF_KM, lo, hi), s.lat, s.lon, HALF_KM, lo, hi, ground_m=ground,
                       keep=("prop", "rotor", "unknown", "jet"))
        tbd = d / "search" / "tbd.json"
        pc = np.array(json.load(open(tbd))["p_chance"]["table"] if tbd.exists() else json.load(open(d / "chance.json"))["table"])
        props = [x for x in segs if engine_class(x.type) != "jet"]
        jets = [x for x in segs if engine_class(x.type) == "jet"]
        P[k] = dict(sp=sp, logpow=np.log(np.maximum(sp.W, 1e-3)), ld=Loudness.load(str(d / "loudness.npz")), props=props, jets=jets,
                    pc=pc, t0=t0, dur=float(sp.t[-1]),
                    span=lambda g: (np.array([x.t[0] for x in g]), np.array([x.t[-1] for x in g]),
                                    np.array([np.abs(x.xyz[:, :2]).max(1).min() for x in g])))
        P[k]["ps"], P[k]["js"] = P[k]["span"](props), P[k]["span"](jets)
        del P[k]["span"]
    return shift


def _select(k, clock, wide):
    """Props and jets of hour k that can matter at this clock (time overlap) inside the box used (H1: ±14 km)."""
    key = (k, clock, wide)
    if key not in _SEL:
        if len(_SEL) > 400:
            _SEL.clear()
        p = P[k]
        a, b = p["t0"] + clock - 600.0, p["t0"] + clock + p["dur"] + 600.0
        lim = 1e9 if wide else H1_R + 9000.0
        pick = lambda g, s: [x for x, t0, t1, r in zip(g, *s) if t1 >= a and t0 <= b and r <= lim]
        _SEL[key] = (pick(p["props"], p["ps"]), pick(p["jets"], p["js"]))
    return _SEL[key]


def score(job):
    k, x, y, clock, wide = job
    p = P[k]
    props, jets = _select(k, clock, wide)
    return float(L.full_score(p["sp"], p["logpow"], p["ld"], props, jets, np.array([x, y, 1.5]), p["t0"] + clock, p_chance=p["pc"])[0])


def piece_map(pool, site, k, clock, tag, g, wide):
    f = CACHE / "maps" / f"{site}_{tag}_{k}_{clock:+.0f}.npy"
    if f.exists():
        return np.load(f)
    m = np.array(pool.map(score, [(k, x, y, clock, wide) for x, y in g], chunksize=16))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, m)
    return m


def loo(maps, g, mask=None):
    """Leave one hour out on maps[k] (cells x hours): rank p of the place chosen on the other hours."""
    M = np.array(maps) if mask is None else np.array(maps)[:, mask]
    gg = g if mask is None else g[mask]
    ps, places = [], []
    for k in range(len(M)):
        j = int(np.argmax(M.sum(0) - M[k]))
        ps.append(float((1 + np.sum(M[k] >= M[k, j])) / (M.shape[1] + 1)))
        places.append(gg[j])
    jall = int(np.argmax(M.sum(0)))
    return ps, float(np.hypot(*gg[jall])), [float(np.hypot(*q)) for q in places]


def arm_a(site):
    j = json.load(open(f"results/eclipse_joint/ESID_{site:04d}.json"))
    r = next(r for r in json.load(open("results/ab_law_alt292/summary.json"))["sites"] if r["site"] == site)
    return float(j["clock_s"]), r


def unit_done(name):
    return (CACHE / "units" / f"{name}.json").exists()


def save_unit(name, res):
    (CACHE / "units").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(CACHE / "units" / f"{name}.json", "w"), default=float)


def do_h3(site, c0):
    rows = []
    for k in range(4):
        p = P[k]
        m = (p["sp"].f >= BG_BAND_HZ[0]) & (p["sp"].f <= BG_BAND_HZ[1])
        props, _ = _select(k, c0, False)
        tested = L.prop_tests(p["sp"], p["logpow"], L.near(props, [0, 0], L.PROP_R), np.array([0.0, 0.0, 1.5]), p["t0"] + c0)[0]
        r = np.array([e[2] for e in tested]); z = np.array([e[1] for e in tested])
        near2 = r <= 2000.0
        i = int(np.argmin(r)) if len(r) else -1
        rows.append(dict(hour="ABCD"[k], bg=float(np.median(p["logpow"][m].mean(0))), n2=int(near2.sum()),
                         found2=int((z[near2] > L.Z_FOUND).sum()), exp2=float(L.p_heard(r[near2]).sum()),
                         r_close=float(r[i]) if i >= 0 else np.nan, z_close=float(z[i]) if i >= 0 else np.nan))
    return rows


def do_scan(pool, site, centre):
    cs = centre + np.arange(-SCAN_W, SCAN_W + 1, STEP)
    S = np.array(pool.map(score, [(k, 0.0, 0.0, float(c), False) for c in cs for k in range(4)], chunksize=8)).reshape(len(cs), 4)
    return dict(clocks=cs.tolist(), S=S.tolist())


def do_h1(pool, site, centre, scan, w):
    cs, S = np.array(scan["clocks"]), np.array(scan["S"])
    inw = np.abs(cs - centre) <= w + 1e-6
    g = grid(H1_R, H1_G)
    ps, clocks, places = [], [], []
    for k in range(4):
        other = [j for j in range(4) if j != k]
        c = float(cs[inw][int(np.argmax(S[inw][:, other].sum(1)))])
        fine = c + np.arange(-8.0, 8.1, 2.0)
        fine = fine[np.abs(fine - centre) <= w + 1e-6]
        v = np.array(pool.map(score, [(j, 0.0, 0.0, float(f), False) for f in fine for j in other])).reshape(len(fine), 3).sum(1)
        c = float(fine[int(np.argmax(v))])
        maps = [piece_map(pool, site, j, c, "h1", g, False) for j in range(4)]
        M = np.array(maps)
        jj = int(np.argmax(M[other].sum(0)))
        ps.append(float((1 + np.sum(M[k] >= M[k, jj])) / (M.shape[1] + 1)))
        clocks.append(c - centre); places.append(float(np.hypot(*g[jj])))
    return dict(ranks=ps, clock_from_centre_s=clocks, loo_from_reported_m=places)


def do_h2(pool, site, start):
    g = grid(H2_R, H2_G)
    clock, scan = start, np.arange(-30.0, 31.0, 2.0)
    for it in range(2):
        maps = [piece_map(pool, site, k, clock, "h2", g, True) for k in range(4)]
        bx, by = g[int(np.argmax(np.sum(maps, 0)))]
        v = np.array(pool.map(score, [(k, bx, by, clock + c, True) for c in scan for k in range(4)])).reshape(len(scan), 4).sum(1)
        best = clock + float(scan[int(np.argmax(v))])
        if abs(best - clock) <= 8.0 or it == 1:
            break
        clock = best
    sub = (np.abs(g[:, 0]) <= SUB_R + 1) & (np.abs(g[:, 1]) <= SUB_R + 1)
    pw, dw, lw = loo(maps, g)
    pn, dn, ln = loo(maps, g, sub)
    return dict(clock_from_start_s=clock - start, ranks=pw, from_reported_m=dw, loo_from_reported_m=lw,
                ranks_box5=pn, from_reported_box5_m=dn)


def run_site(site, procs, only):
    c0, _ = arm_a(site)
    names = []
    if "h3" in only:
        names.append(f"{site}_h3")
    if site in FAIL + CTRL:
        for kind in ("true", "null"):
            names += [f"{site}_scan_{kind}"] * ("scan" in only or "h1" in only)
            names += [f"{site}_h1_{kind}_{w}" for w in WINDOWS] * ("h1" in only)
            names += [f"{site}_h2_{kind}"] * ("h2" in only)
    todo = [n for n in names if not unit_done(n)]
    if not todo:
        return
    shift = load(site)
    with mp.get_context("fork").Pool(procs) as pool:
        for n in todo:
            if unit_done(n):
                continue
            kind = "null" if "_null" in n else "true"
            centre = 0.0 if kind == "true" else shift
            if n.endswith("_h3"):
                res = dict(rows=do_h3(site, c0))
                msg = "bg " + " ".join(f"{r['bg']:+.2f}" for r in res["rows"]) + "; found/expected within 2 km %d/%.1f" % (
                    sum(r["found2"] for r in res["rows"]), sum(r["exp2"] for r in res["rows"]))
            elif "_scan_" in n:
                res = do_scan(pool, site, centre)
                S = np.array(res["S"])
                msg = f"best summed clock {res['clocks'][int(np.argmax(S.sum(1)))] - centre:+.0f} s from centre (score {S.sum(1).max():.1f}, at 0: {S.sum(1)[len(S) // 2]:.1f})"
            elif "_h1_" in n:
                w = int(n.split("_")[-1])
                res = do_h1(pool, site, centre, json.load(open(CACHE / "units" / f"{site}_scan_{kind}.json")), w)
                msg = "ranks " + " ".join(f"{p:.3f}" for p in res["ranks"]) + " clocks " + " ".join(f"{c:+.0f}" for c in res["clock_from_centre_s"])
            else:
                res = do_h2(pool, site, (c0 if kind == "true" else c0 + shift))
                msg = "ranks 15 km " + " ".join(f"{p:.3f}" for p in res["ranks"]) + " / 5 km " + " ".join(f"{p:.3f}" for p in res["ranks_box5"]) + \
                    f"; all-hours place {res['from_reported_m']:.0f} m"
            res.update(site=site, unit=n, shift_s=shift)
            save_unit(n, res)
            print(f"{n}: {msg}", flush=True)


def placed(ranks):
    h = int(sum(p <= 0.05 for p in ranks))
    return h, h >= 3


def report():
    U = {Path(f).stem: json.load(open(f)) for f in glob.glob(str(CACHE / "units" / "*.json"))}
    rows, h3 = [], []
    for site in sorted(set(int(n.split("_")[0]) for n in U)):
        c0, a = arm_a(site)
        grp = "fail" if site in FAIL else "ctrl" if site in CTRL else "other"
        if f"{site}_h3" in U:
            for r in U[f"{site}_h3"]["rows"]:
                h3.append(dict(site=site, group=grp, placed_a=a["hours_a"] >= 3, hours_a=a["hours_a"], **r))
        if grp == "other":
            continue
        row = dict(site=site, group=grp, hours_a=a["hours_a"])
        for kind in ("true", "null"):
            for w in WINDOWS:
                u = U.get(f"{site}_h1_{kind}_{w}")
                if u:
                    row[f"h1_{w}_{kind}"] = placed(u["ranks"])[0]
                    if kind == "true":
                        row[f"h1_{w}_clock_s"] = float(np.median(u["clock_from_centre_s"]))
            u = U.get(f"{site}_h2_{kind}")
            if u:
                row[f"h2_15km_{kind}"] = placed(u["ranks"])[0]
                row[f"h2_5km_{kind}"] = placed(u["ranks_box5"])[0]
                if kind == "true":
                    row["h2_place_from_reported_m"] = round(u["from_reported_m"])
        if f"{site}_h3" in U:
            rr = U[f"{site}_h3"]["rows"]
            row.update(bg=round(float(np.mean([r["bg"] for r in rr])), 3), found2=sum(r["found2"] for r in rr),
                       exp2=round(sum(r["exp2"] for r in rr), 2))
        rows.append(row)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    arms = [f"h1_{w}" for w in WINDOWS] + ["h2_5km", "h2_15km"]

    def rescued(r, arm, base):
        return bool(r.get(f"{arm}_true", 0) >= 3 and r.get(f"{base}_true", 0) < 3 and r.get(f"{arm}_null", 0) < 3)
    if len(d):
        for arm in arms:
            base = "h1_90" if arm.startswith("h1") else "h2_5km"
            if arm != base and f"{arm}_true" in d:
                d[f"rescued_{arm}"] = [rescued(r, arm, base) for r in d.to_dict("records")]
        d.to_csv(OUT / "per_site.csv", index=False)
    summ = dict(rule="hour confirmed if rank <= 0.05, site placed if >= 3 of 4; null = same search with the clock centred 2 h off",
                fail_sites=FAIL, ctrl_sites=CTRL, arms={})
    for arm in arms:
        if f"{arm}_true" not in d:
            continue
        dd = d.dropna(subset=[f"{arm}_true", f"{arm}_null"])
        e = {}
        for grp in ("fail", "ctrl"):
            x = dd[dd.group == grp]
            e[grp] = dict(n=len(x), placed_true=int((x[f"{arm}_true"] >= 3).sum()), hours_true=int(x[f"{arm}_true"].sum()),
                          placed_null=int((x[f"{arm}_null"] >= 3).sum()), hours_null=int(x[f"{arm}_null"].sum()))
        e["null_hour_rate"] = round(float(dd[f"{arm}_null"].sum() / max(1, 4 * len(dd))), 3)
        if f"rescued_{arm}" in d:
            e["rescued"] = [int(s) for s in d[d[f"rescued_{arm}"]].site]
        summ["arms"][arm] = e
    if h3:
        H = pd.DataFrame(h3)
        H.to_csv(CACHE / "h3_hours.csv", index=False)
        g = {}
        for name, m in (("zero_of_4", H.hours_a == 0), ("placed", H.placed_a), ("four_of_4", H.hours_a == 4)):
            x = H[m]
            g[name] = dict(sites=int(x.site.nunique()), bg_median=round(float(x.bg.median()), 3), found2=int(x.found2.sum()),
                           exp2=round(float(x.exp2.sum()), 1), closest_z_median=round(float(x.z_close.median()), 2),
                           closest_r_median_m=round(float(x.r_close.median()), 0),
                           closest_found=f"{int((x.z_close > L.Z_FOUND).sum())}/{int(x.z_close.notna().sum())}")
        from scipy.stats import mannwhitneyu
        sb = H.groupby("site").agg(bg=("bg", "mean"), h=("hours_a", "first"))
        if (sb.h == 0).sum() and (sb.h >= 3).sum():
            g["bg_site_mwu_p_zero_vs_placed"] = round(float(mannwhitneyu(sb[sb.h == 0].bg, sb[sb.h >= 3].bg).pvalue), 3)
        summ["h3"] = g
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--sites", default="")
    ap.add_argument("--only", default="h3,scan,h1,h2")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        allsites = [r["site"] for r in json.load(open("results/ab_law_alt292/summary.json"))["sites"]]
        sites = [int(s) for s in a.sites.split(",")] if a.sites else CTRL + FAIL + [s for s in allsites if s not in CTRL + FAIL]
        only = set(a.only.split(","))
        for site in sites:
            run_site(site, min(4, a.procs), only)
    report()


if __name__ == "__main__":
    main()
