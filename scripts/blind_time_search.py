"""Blind search over location AND start time (date known), from two detected flyby events.

Idea (as in dopplertrack's pair join): event A heard at recording time tA, event B at tB. At a
candidate ground cell, flight j's heard closest approach h_j and flight l's h_l must satisfy
h_l - h_j ~ tB - tA. Each such (cell, j, l) implies a start time T = h_j - tA. That turns a scan
over all start times into a join, then a cheap likelihood score per candidate, then a full local
search (all flights, fine grid, start time refined) for the best few.

Usage: python scripts/blind_time_search.py EVENTS.json DAY.parquet --center LAT LON --half-km 75
           --t-from UNIX --t-to UNIX [--truth LAT LON --true-start UNIX] --out DIR
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from earshot.adsb import flights, load_day  # noqa: E402
from earshot.search import SearchConfig, curve_llr, locate  # noqa: E402
from earshot.traffic import project  # noqa: E402
from locate_recording import curves_at, load_events  # noqa: E402

C = 343.0


def cpa_table(segs, grid, r_max, step_s=10):
    """For every flight and every grid cell within r_max of its track: heard CPA time and slant range."""
    rows = []  # (cell, flight, heard_time, r)
    for j, s in enumerate(segs):
        P = s.xyz[::step_s]
        T = s.t[::step_s]
        if len(P) < 2 or P[:, 2].max() < 60:
            continue
        lo, hi = P[:, :2].min(0) - r_max, P[:, :2].max(0) + r_max
        idx = np.where((grid[:, 0] >= lo[0]) & (grid[:, 0] <= hi[0]) & (grid[:, 1] >= lo[1]) & (grid[:, 1] <= hi[1]))[0]
        if len(idx) == 0:
            continue
        cells = np.concatenate([grid[idx], np.full((len(idx), 1), 1.5)], 1)
        best_r = np.full(len(idx), np.inf)
        best_t = np.zeros(len(idx))
        for a in range(0, len(P), 200):
            d = np.linalg.norm(cells[:, None, :] - P[None, a:a + 200], axis=-1)
            k = d.argmin(1)
            dm = d[np.arange(len(idx)), k]
            upd = dm < best_r
            best_r[upd] = dm[upd]
            best_t[upd] = T[a + k[upd]]
        ok = best_r < r_max
        rows.append(np.stack([idx[ok], np.full(ok.sum(), j), best_t[ok] + best_r[ok] / C, best_r[ok]], 1))
    return np.concatenate(rows) if rows else np.zeros((0, 4))


def join(table, tA, tB, tol, t_from, t_to):
    """Candidates (cell, j, l, T) with heard-CPA gap matching tB - tA."""
    dt = tB - tA
    order = np.lexsort((table[:, 2], table[:, 0]))
    tab = table[order]
    cells, starts = np.unique(tab[:, 0], return_index=True)
    ends = np.append(starts[1:], len(tab))
    out = []
    for c, a, b in zip(cells, starts, ends):
        h = tab[a:b, 2]
        fl = tab[a:b, 1]
        lo = np.searchsorted(h, h + dt - tol)
        hi = np.searchsorted(h, h + dt + tol)
        for i in np.where(hi > lo)[0]:
            T = h[i] - tA
            if not (t_from <= T <= t_to):
                continue
            for k in range(lo[i], hi[i]):
                if fl[k] != fl[i]:
                    out.append((c, fl[i], fl[k], T))
    return np.array(out) if out else np.zeros((0, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events")
    ap.add_argument("day")
    ap.add_argument("--center", nargs=2, type=float, required=True)
    ap.add_argument("--half-km", type=float, default=75.0)
    ap.add_argument("--t-from", type=float, required=True)
    ap.add_argument("--t-to", type=float, required=True)
    ap.add_argument("--truth", nargs=2, type=float)
    ap.add_argument("--true-start", type=float)
    ap.add_argument("--elev", type=float, default=10.0)
    ap.add_argument("--r-max", type=float, default=9000.0)
    ap.add_argument("--grid-m", type=float, default=1000.0)
    ap.add_argument("--tol-s", type=float, default=20.0)
    ap.add_argument("--n-refine", type=int, default=25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tic = time.time()
    lat0, lon0 = a.center
    evs = sorted(load_events(a.events), key=lambda e: e["t_cpa"])[:2]
    tA, tB = evs[0]["t_cpa"], evs[1]["t_cpa"]
    dur = max(max(e["t"]) for e in evs) + 60
    df = load_day(a.day)
    segs = flights(df, lat0, lon0, a.half_km, a.t_from - 120, a.t_to + dur, ground_m=a.elev)
    h = a.half_km * 1000
    xs = np.arange(-h, h + 1, a.grid_m)
    X, Y = np.meshgrid(xs, xs)
    grid = np.stack([X.ravel(), Y.ravel()], 1)
    table = cpa_table(segs, grid, a.r_max)
    cand = join(table, tA, tB, a.tol_s, a.t_from, a.t_to)
    print(f"flights {len(segs)}, cells {len(grid)}, cpa rows {len(table)}, candidates {len(cand)}, {time.time() - tic:.0f}s", flush=True)

    # cheap score: each event against its own flight at the cell, start time swept +-tol in 2 s steps
    cfg = SearchConfig(r_max=a.r_max, r_pd=a.r_max / 3)
    cheap = []
    for c, j, l, T in cand:
        cell = np.array([[grid[int(c), 0], grid[int(c), 1], 1.5]])
        best = -np.inf
        bestT = T
        for d in np.arange(-a.tol_s, a.tol_s + 1, 4.0):
            cur = curves_at(evs, T + d)
            s = max(0.0, curve_llr(cur[0], segs[int(j)], cell, cfg, 0.02)[0]) + \
                max(0.0, curve_llr(cur[1], segs[int(l)], cell, cfg, 0.02)[0])
            if s > best:
                best, bestT = s, T + d
        cheap.append((best, int(c), int(j), int(l), bestT))
    cheap.sort(key=lambda z: -z[0])
    print(f"cheap scores done {time.time() - tic:.0f}s; top: {[round(z[0], 1) for z in cheap[:10]]}", flush=True)

    # keep distinct (cell neighbourhood, start) candidates, refine with the full catalog
    picked = []
    for z in cheap:
        if z[0] <= 0:
            break
        xy = grid[z[1]]
        if any(np.linalg.norm(xy - grid[p[1]]) < 2000 and abs(z[4] - p[4]) < 30 for p in picked):
            continue
        picked.append(z)
        if len(picked) >= a.n_refine:
            break
    truth_xy = None
    if a.truth:
        tx, ty = project(np.array([a.truth[0]]), np.array([a.truth[1]]), lat0, lon0)
        truth_xy = np.array([tx[0], ty[0]])
    refined = []
    for z in picked:
        xy = grid[z[1]]
        best = None
        for d in np.arange(-10, 11, 2.0):
            T = z[4] + d
            cur = curves_at(evs, T)
            loc = flights(df, lat0, lon0, a.half_km, T - 120, T + dur, ground_m=a.elev)
            r = locate(cur, loc, T, T + dur, 2500.0, cfg, center=(xy[0], xy[1]))
            if best is None or r["score"] > best[0]:
                best = (r["score"], r["xy"], T)
        R = 6371000.0
        ll = (lat0 + np.rad2deg(best[1][1] / R), lon0 + np.rad2deg(best[1][0] / (R * np.cos(np.deg2rad(lat0)))))
        row = dict(score=float(best[0]), lat=float(ll[0]), lon=float(ll[1]), start=float(best[2]), cheap=float(z[0]))
        if truth_xy is not None:
            row["err_m"] = float(np.linalg.norm(np.array(best[1]) - truth_xy))
        if a.true_start:
            row["start_err_s"] = float(best[2] - a.true_start)
        refined.append(row)
        print(json.dumps(row), flush=True)
    refined.sort(key=lambda r: -r["score"])
    top = refined[0]
    other = [r for r in refined[1:] if np.hypot((r["lat"] - top["lat"]) * 111e3, (r["lon"] - top["lon"]) * 84e3) > 2000]
    summary = dict(best=top, runner_up=other[0] if other else None,
                   margin=top["score"] - other[0]["score"] if other else None,
                   n_candidates=int(len(cand)), runtime_s=time.time() - tic, all=refined)
    json.dump(summary, open(f"{a.out}/blind.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "all"}, indent=1))


if __name__ == "__main__":
    main()
