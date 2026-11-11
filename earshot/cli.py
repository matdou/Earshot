"""Command line: three questions about one recording, answered from the aircraft heard in it.

  python -m earshot verify RECORDING DAY.parquet --lat LAT --lon LON --time WHEN [--pos-tol 250] [--time-tol 5]
      "Was it recorded here, at this time?"   One clear flyby can be enough.
  python -m earshot locate RECORDING DAY.parquet --near LAT LON [--radius-km 30] --time WHEN [--time-tol 5]
      "Where was it recorded?" with the file's timestamp (a phone clock is good to a few seconds).
  python -m earshot locate RECORDING DAY.parquet --near LAT LON [--radius-km 30] --from WHEN --to WHEN
      "Where and when?" with the start anywhere in a window.

RECORDING: an audio file (wav, m4a, ...), or a directory that already holds spec.npz and loudness.npz.
DAY.parquet: ADS-B traffic of that day (scripts/fetch_adsblol_day.py). WHEN: unix seconds or ISO 8601 (UTC unless
an offset is given), the time of the first sample.

The answer is a score (log likelihood ratio of the audio for that place and start against audio unrelated to the
traffic, earshot.locate.full_score) turned into a probability by the number of hypotheses tried: p = N exp(-score)
bounds the chance that a wrong answer scores this high (earshot.verdict). So the same recording that cannot be
located blind (N ~ 3e7, needs about 4 aircraft) can be located with its timestamp (N ~ 4e4) or verified (N small).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

SUPPORT_P = 0.05
AGAINST_LLR = -float(np.log(20.0))  # the best reading of the claim is still 20 : 1 against


def parse_time(s: str) -> float:
    """Unix seconds, or ISO 8601 (2025-07-15T14:03:20Z, 2025-07-15 14:03:20+02:00; no offset = UTC)."""
    try:
        return float(s)
    except ValueError:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=dt.timezone.utc)
        return t.timestamp()


def utc(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def prepare(recording: str, out: str):
    """(spec.npz path, loudness.npz path, duration s): made from the audio file into `out`, or taken from a
    directory that already holds them."""
    from .audio import Spectrogram, decode, from_file
    from .loudness import Loudness
    if os.path.isdir(recording):
        spec, loud = os.path.join(recording, "spec.npz"), os.path.join(recording, "loudness.npz")
    else:
        os.makedirs(out, exist_ok=True)
        spec, loud = os.path.join(out, "spec.npz"), os.path.join(out, "loudness.npz")
        if not os.path.exists(spec):
            from_file(recording).save(spec)
        if not os.path.exists(loud):
            Loudness.from_audio(decode(recording, 8000), 8000).save(loud)
    sp = Spectrogram.load(spec)
    return spec, loud, float(sp.t[-1] + (sp.t[1] - sp.t[0]))


def odds(p: float) -> str:
    return "under 1 in a billion" if p < 1e-9 else f"1 in {1 / p:,.0f}" if p < 0.5 else f"{p:.2f}"


def aircraft_line(det) -> str:
    """'3 aircraft heard where predicted (C172 at 1.4 km, ...); 1 predicted but not heard; jets ...'."""
    heard = []
    for lab in det.get("found", []):  # "C172:a3f348@1742m z8.2+0s"
        typ, rest = lab.split(":", 1)
        heard.append(f"{typ or 'unknown type'} at {float(rest.split('@')[1].split('m')[0]) / 1000:.1f} km")
    parts = [f"propeller aircraft and helicopters heard where predicted: {len(heard)}" + (f" ({', '.join(heard)})" if heard else "")]
    if det.get("missed"):
        parts.append(f"predicted but not heard: {det['missed']}")
    if det.get("jets") and not det["jets"].endswith("/0"):
        ex, n = det["jets"].split("/")
        parts.append(f"loudness peaks matched to jets: {float(ex):.0f} (of {n} jets passing)")
    return "; ".join(parts)


def claim_lattice(pos_tol=0.0, time_tol=0.0, step=100.0, t_step=2.0):
    """The fixed set of (dx, dy, dt) tried around a claim known to pos_tol metres and time_tol seconds: a 100 m
    grid inside the circle and 2 s steps, the claim itself included. Its size is the number of hypotheses."""
    m, k = int(np.floor(max(pos_tol, 0.0) / step + 1e-9)), int(np.floor(max(time_tol, 0.0) / t_step + 1e-9))
    return [(i * step, j * step, q * t_step) for i in range(-m, m + 1) for j in range(-m, m + 1)
            if np.hypot(i, j) * step <= pos_tol + 1e-6 or (i == 0 and j == 0) for q in range(-k, k + 1)]


def judge_claim(score_at, pos_tol=0.0, time_tol=0.0):
    """Verdict on a claim. `score_at(dx, dy, dt)` -> (score, details) at that offset from the claim. Returns
    dict(verdict, p_value, score, n_hypotheses, offset, details): supported if p = N exp(-best score) <= 0.05,
    contradicted if even the best reading is 20 : 1 against (score <= -3), undetermined otherwise."""
    lat = claim_lattice(pos_tol, time_tol)
    best = None
    for dx, dy, d in lat:
        sc, det = score_at(dx, dy, d)
        if best is None or sc > best[0]:
            best = (float(sc), (dx, dy, d), det)
    p = float(min(1.0, len(lat) * np.exp(-best[0])))
    label = "supported" if p <= SUPPORT_P else "contradicted" if best[0] <= AGAINST_LLR else "undetermined"
    return dict(verdict=label, p_value=p, score=best[0], n_hypotheses=len(lat), offset=list(best[1]), details=best[2])


def rank_pvalue(stat, claim_stat, half_s=1800.0, gap_s=120.0, r_lo=2000.0, r_hi=12000.0, k=150, seed=0):
    """Probability, measured on this recording, that a wrong time or a wrong place fits as well as the claim.

    `stat(dx, dy, dt)` is the claim's statistic (best score over its lattice) recomputed with the whole claim
    moved by (dx, dy) metres and dt seconds. It is evaluated at `k` wrong times at the claimed place (dt between
    gap_s and half_s, both signs) and at `k` wrong places at the claimed time (r_lo to r_hi away). If the
    recording has nothing to do with the claimed place and time, the claim is one more draw from the same pool, so
        p = (1 + number of wrong ones scoring at least as high) / (k + 1)
    is an exact p-value for each pool (a permutation test: no model, no fitted constant). The claim must beat
    both pools: the larger of the two p is returned, with both. Smallest possible value 1 / (k + 1)."""
    rng = np.random.default_rng(seed)
    dts = rng.uniform(gap_s, half_s, k) * rng.choice([-1.0, 1.0], k)
    rr, th = rng.uniform(r_lo, r_hi, k), rng.uniform(0, 2 * np.pi, k)
    t_null = np.array([stat(0.0, 0.0, d) for d in dts])
    p_null = np.array([stat(r * np.cos(q), r * np.sin(q), 0.0) for r, q in zip(rr, th)])
    pt = float((1 + np.sum(t_null >= claim_stat)) / (k + 1))
    pp = float((1 + np.sum(p_null >= claim_stat)) / (k + 1))
    return dict(p=max(pt, pp), p_time=pt, p_place=pp, k=k, best_wrong_time=float(t_null.max()), best_wrong_place=float(p_null.max()),
                median_wrong=float(np.median(np.r_[t_null, p_null])))


def verify(a) -> dict:
    """Score the claimed place and start (and, with tolerances, a fixed lattice around them); the number of
    lattice points is the number of hypotheses."""
    from . import locate as L
    from .adsb import engine_class, flights, load_box
    from .audio import Spectrogram
    from .loudness import Loudness
    from .terrain import elevation
    from .verdict import bound_verdict  # noqa: F401  (same bound, written out below)
    out = a.out or os.path.join("results", "verify")
    spec, loud, dur = prepare(a.recording, out)
    T = parse_time(a.time)
    sp = Spectrogram.load(spec)
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(loud)
    ground = float(elevation(a.lat, a.lon)) if a.elev is None else a.elev
    half, cal_s = 20.0, 1800.0  # traffic within 20 km; the chance rate is measured at starts within 30 min
    t0, t1 = T - cal_s - 400, T + cal_s + dur + 400
    segs = flights(load_box(a.day, a.lat, a.lon, half, t0, t1), a.lat, a.lon, half, t0, t1, ground_m=ground,
                   keep=("prop", "rotor", "unknown", "jet"))
    props = [s for s in segs if engine_class(s.type) != "jet"]
    jets = [s for s in segs if engine_class(s.type) == "jet"]
    cal = L.calibrate_chance(sp, logpow, props, T - cal_s, T + cal_s)
    pc = np.array(cal["table"])

    def score_at(dx, dy, d):
        sc, det, _ = L.full_score(sp, logpow, ld, props, jets, np.array([dx, dy, 1.5]), T + d, p_chance=pc)
        return sc, det

    j = judge_claim(score_at, a.pos_tol, a.time_tol)
    label, p, score, n, (x, y, d), det = j["verdict"], j["p_value"], j["score"], j["n_hypotheses"], j["offset"], j["details"]
    # measured on this recording: how often does a wrong time or a wrong place fit as well? (same statistic)
    lat_pts = claim_lattice(a.pos_tol, a.time_tol)
    k = int(max(19, min(150, 3000 // len(lat_pts))))
    L.GRADE = [np.array(v) for v in cal["z_found"]]  # ranked statistic: strong finds count for more
    stat = lambda mx, my, md: max(score_at(mx + px, my + py, md + pd_)[0] for px, py, pd_ in lat_pts)
    claim_stat = stat(0.0, 0.0, 0.0)
    rk = dict(rank_pvalue(stat, claim_stat, k=k), claim=float(claim_stat))
    L.GRADE = None
    if label != "contradicted":
        label = "supported" if (rk["p"] <= SUPPORT_P or p <= SUPPORT_P) and score > 0 else "undetermined"
    res = dict(question="verify", verdict=label, p_value=p, score=score, n_hypotheses=n, claim=dict(lat=a.lat, lon=a.lon, start=T),
               best_offset_m=[x, y], best_start_offset_s=d, aircraft=det, props_in_area=len(props), jets_in_area=len(jets),
               p_chance=cal, duration_s=dur, rank=rk)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "verify.json"), "w"), indent=1)
    head = {"supported": "SUPPORTED: the recording fits this place and time.",
            "contradicted": "CONTRADICTED: the traffic at this place and time predicts aircraft the recording does not contain.",
            "undetermined": "UNDETERMINED: not enough aircraft evidence to support or contradict the claim."}[label]
    print(f"\n{head}")
    print(f"  claim: {a.lat:.5f}, {a.lon:.5f}, start {utc(T)}" + (
        f"  (best fit {np.hypot(x, y):.0f} m and {d:+.0f} s from it, {n} positions and starts tried)" if n > 1 else ""))
    print(f"  measured on this recording: of {rk['k']} wrong times at this place, {round(rk['p_time'] * (rk['k'] + 1)) - 1} fit as well; "
          f"of {rk['k']} wrong places at this time, {round(rk['p_place'] * (rk['k'] + 1)) - 1} (p = {rk['p']:.3g}; "
          f"best wrong time {rk['best_wrong_time']:.1f}, best wrong place {rk['best_wrong_place']:.1f}, claim {rk['claim']:.1f})")
    if p <= SUPPORT_P:
        print(f"  bound from the score alone: {odds(p)} (p = {p:.2g})")
    elif label != "supported":
        print(f"  score {score:.1f} (a claim is supported from {np.log(n / SUPPORT_P):.1f}; contradicted below {AGAINST_LLR:.1f})")
    print(f"  {aircraft_line(det)}")
    return res


_MAP = {}  # what the map workers need (set before the pool forks)


def _map_stat(start):
    """Best score over the search box for one start: every cell of a coarse grid, then a 5 x 5 grid at a quarter
    of the step around the 3 best cells, then the start moved by -4 / +4 s at the best point. The same procedure
    for the true start and for the wrong ones, so their results can be ranked against each other."""
    from . import locate as L
    m = _MAP
    f = lambda x, y, t: float(L.full_score(m["sp"], m["logpow"], m["ld"], m["props"], m["jets"], np.array([x, y, 1.5]), t,
                                           p_chance=m["pc"])[0])
    g = m["grid"]
    coarse = np.array([f(x, y, start) for x, y in g])
    best = (-np.inf, 0.0, 0.0, start)
    q = m["step"] / 4.0
    for i in np.argsort(-coarse)[:3]:
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                x, y = g[i][0] + dx * q, g[i][1] + dy * q
                sc = coarse[i] if dx == 0 and dy == 0 else f(x, y, start)
                if sc > best[0]:
                    best = (sc, x, y, start)
    for d in (-4.0, 4.0):
        sc = f(best[1], best[2], start + d)
        if sc > best[0]:
            best = (sc, best[1], best[2], start + d)
    return best, coarse


def locate_ranked(a) -> dict:
    """Where was it recorded, given its start time? The best place of the box at the stated start is compared with
    the best place of the same box at `--nulls` wrong starts (the same search each time). If the recording had
    nothing to do with this area and time, the true start would be one more draw, so
        p = (1 + number of wrong starts whose best place scores at least as high) / (nulls + 1)
    is an exact p-value: a permutation test on the recording itself, no model and no count of hypotheses."""
    import multiprocessing as mp
    from . import locate as L
    from .adsb import engine_class, flights, load_box
    from .audio import Spectrogram
    from .loudness import Loudness
    from .terrain import elevation
    out = a.out or os.path.join("results", "locate")
    spec, loud, dur = prepare(a.recording, out)
    T = parse_time(a.time)
    lat0, lon0 = a.near
    sp = Spectrogram.load(spec)
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(loud)
    ground = float(elevation(lat0, lon0)) if a.elev is None else a.elev
    half_s = 1800.0
    t0, t1 = T - half_s - 400, T + half_s + dur + 400
    segs = flights(load_box(a.day, lat0, lon0, a.radius_km + 9.0, t0, t1), lat0, lon0, a.radius_km + 9.0, t0, t1,
                   ground_m=ground, keep=("prop", "rotor", "unknown", "jet"))
    props = [s for s in segs if engine_class(s.type) != "jet"]
    jets = [s for s in segs if engine_class(s.type) == "jet"]
    cal = L.calibrate_chance(sp, logpow, props, T - half_s, T + half_s)
    h = a.radius_km * 1000.0
    xs = np.arange(-h, h + 1, a.grid_m)
    grid = np.array([(x, y) for y in xs for x in xs])
    _MAP.update(sp=sp, logpow=logpow, ld=ld, props=props, jets=jets, pc=np.array(cal["table"]), grid=grid, step=a.grid_m)
    L.GRADE = [np.array(v) for v in cal["z_found"]]  # ranked statistic: strong finds count for more
    rng = np.random.default_rng(0)
    wrong = T + rng.uniform(120.0, half_s, a.nulls) * rng.choice([-1.0, 1.0], a.nulls)
    print(f"{len(props)} propeller aircraft and helicopters, {len(jets)} jets in the area; {len(grid)} places x "
          f"{a.nulls + 1} starts", flush=True)
    with mp.get_context("fork").Pool(min(a.procs, a.nulls + 1)) as pool:
        res = pool.map(_map_stat, [T] + list(wrong), chunksize=1)
    (score, x, y, start), coarse = res[0]
    nulls = np.array([r[0][0] for r in res[1:]])
    p = float((1 + np.sum(nulls >= score)) / (a.nulls + 1))
    label = "located" if p <= SUPPORT_P and score > 0 else "no match"
    R = 6371000.0
    lat, lon = float(lat0 + np.rad2deg(y / R)), float(lon0 + np.rad2deg(x / (R * np.cos(np.deg2rad(lat0)))))
    close = grid[coarse >= score - 2.0]  # places that fit nearly as well: how well the place is pinned
    spread = float(np.max(np.hypot(close[:, 0] - x, close[:, 1] - y))) if len(close) else 0.0
    _, det, _ = L.full_score(sp, logpow, ld, props, jets, np.array([x, y, 1.5]), start, p_chance=_MAP["pc"])
    s = dict(question="locate", verdict=label, p_value=p, score=float(score), lat=lat, lon=lon, start=float(start), nulls=nulls.tolist(),
             best_wrong_start=float(nulls.max()), spread_m=spread, aircraft=det, grid_m=a.grid_m, radius_km=a.radius_km,
             map=coarse.tolist(), p_chance=cal)
    os.makedirs(out, exist_ok=True)
    json.dump(s, open(os.path.join(out, "locate.json"), "w"), indent=1, default=float)
    print("\nLOCATED" if label == "located" else "\nNO MATCH: no place in this area fits better at the stated time than at wrong times")
    print(f"  best place {lat:.5f}, {lon:.5f}   start {utc(start)}")
    print(f"  measured on this recording: the same search at {a.nulls} wrong start times found a place fitting as well "
          f"{int(np.sum(nulls >= score))} times (p = {p:.3g}; best place at the stated time {score:.1f}, best at a wrong time {nulls.max():.1f})")
    print(f"  places within 2 points of the best lie within {spread:.0f} m of it")
    print(f"  {aircraft_line(det)}")
    return s


def locate(a) -> dict:
    from . import locate as L
    if a.time is not None and not getattr(a, "bound", True):
        return locate_ranked(a)
    out = a.out or os.path.join("results", "locate")
    spec, loud, dur = prepare(a.recording, out)
    if a.time is not None:
        T = parse_time(a.time)
        t_from, t_to = T - a.time_tol, T + a.time_tol
    elif a.t_from is not None and a.t_to is not None:
        t_from, t_to = parse_time(a.t_from), parse_time(a.t_to)
    else:
        raise SystemExit("give --time WHEN (the file's timestamp) or --from WHEN --to WHEN")
    ns = SimpleNamespace(spec=spec, loudness=loud, day=a.day, center=list(a.near), half_km=a.radius_km, t_from=t_from,
                         t_to=t_to, dur=dur, grid_m=500.0, out=os.path.join(out, "search"), elev=a.elev)
    s = L.search(ns)
    b = s["best"]
    label = s["verdict"]
    head = {"located": "LOCATED", "ambiguous": "AMBIGUOUS: a best place, but not sure enough to call it",
            "no match": "NO MATCH: nothing in this area and window fits the recording well enough"}[label]
    print(f"\n{head}")
    print(f"  best place {b['lat']:.5f}, {b['lon']:.5f}   start {utc(b['start'])}")
    print(f"  chance that a wrong answer scores this high anywhere in the search: {odds(s['p_value'])} "
          f"(score {b['score']:.1f}, needed {s['threshold']:.1f}; {s['n_hypotheses']:.2g} hypotheses)")
    if np.isfinite(s["margin"]):
        print(f"  lead over the next distinct place: {s['margin']:.1f} (needs {np.log(19):.1f})")
    print(f"  {aircraft_line(b)}")
    print(f"  details: {os.path.join(out, 'search', 'tbd.json')}")
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m earshot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="was it recorded at this place and time?")
    v.add_argument("recording")
    v.add_argument("day")
    v.add_argument("--lat", type=float, required=True)
    v.add_argument("--lon", type=float, required=True)
    v.add_argument("--time", required=True, help="start of the recording: unix seconds or ISO 8601")
    v.add_argument("--pos-tol", type=float, default=0.0, help="the claimed place is only known to this many metres")
    v.add_argument("--time-tol", type=float, default=0.0, help="the claimed start is only known to this many seconds")
    v.add_argument("--elev", type=float, help="ground elevation in metres (default: terrain tiles)")
    v.add_argument("--out", help="output directory (default results/verify)")
    v.set_defaults(func=verify)
    lo = sub.add_parser("locate", help="where (and when) was it recorded?")
    lo.add_argument("recording")
    lo.add_argument("day")
    lo.add_argument("--near", nargs=2, type=float, required=True, metavar=("LAT", "LON"), help="centre of the search area")
    lo.add_argument("--radius-km", type=float, default=5.0, help="half side of the search box")
    lo.add_argument("--nulls", type=int, default=19, help="wrong start times the answer is ranked against (19: p can reach 0.05)")
    lo.add_argument("--grid-m", type=float, default=500.0, help="step of the place grid")
    lo.add_argument("--procs", type=int, default=4)
    lo.add_argument("--bound", action="store_true", help="with --time: the older search with the union-bound verdict")
    lo.add_argument("--time", help="start of the recording (file timestamp): unix seconds or ISO 8601")
    lo.add_argument("--time-tol", type=float, default=5.0, help="how well --time is known, seconds (phone: 5)")
    lo.add_argument("--from", dest="t_from", help="earliest possible start (instead of --time)")
    lo.add_argument("--to", dest="t_to", help="latest possible start")
    lo.add_argument("--elev", type=float, help="ground elevation in metres (default: terrain tiles)")
    lo.add_argument("--out", help="output directory (default results/locate)")
    lo.set_defaults(func=locate)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    main(sys.argv[1:])
