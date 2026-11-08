"""Blind search over location AND start time (date known), from two detected flyby events.

Idea (as in dopplertrack's pair join): event A heard at recording time tA, event B at tB. At a
candidate ground cell, flight j's heard closest approach h_j and flight l's h_l must satisfy
h_l - h_j ~ tB - tA. Each such (cell, j, l) implies a start time T = h_j - tA. That turns a scan
over all start times into a join, then a cheap likelihood score per candidate, then a full local
search (all flights, fine grid, start time refined) for the best few.

Usage: python scripts/legacy/blind_time_search.py EVENTS.json DAY.parquet --center LAT LON --half-km 75
           --t-from UNIX --t-to UNIX [--truth LAT LON --true-start UNIX] --out DIR
"""
import argparse
from itertools import combinations
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(SCRIPTS))
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, HERE)
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.search import SearchConfig, locate, predict  # noqa: E402
from earshot.traffic import project  # noqa: E402
from earshot.verdict import verdict  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness, score as loud_score  # noqa: E402
import locate_recording as LR  # noqa: E402
from locate_recording import SIGMA_FLOOR, curves_at, load_events  # noqa: E402
from rescore_negative import _trim, heard  # noqa: E402
from earshot.trackscore import extra_flyby_llr  # noqa: E402
from earshot.runtime import StageCache  # noqa: E402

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


def cheap_scores(cand, eA, eB, segs, grid, cfg, a, tol):
    """Each event against its own flight at the cell, constant rpm, start swept +-tol in 4 s steps.
    Vectorised: rows = candidates x offsets, grouped by flight. Returns (score, cell, j, l, start)."""
    if len(cand) == 0:
        return []
    offs = np.arange(-tol, tol + 1, 4.0)
    nC, nO = len(cand), len(offs)
    starts = (cand[:, 3][:, None] + offs[None, :]).ravel()
    cells_all = np.concatenate([grid[cand[:, 0].astype(int)], np.full((nC, 1), 1.5)], 1)
    cells_all = np.repeat(cells_all, nO, axis=0)
    total = np.zeros(nC * nO)
    for e, col in ((eA, 1), (eB, 2)):
        tau = np.asarray(e["t"])
        _, ix = np.unique(np.round(tau), return_index=True)
        tau, y = np.round(tau[ix]), np.asarray(e["y"])[ix]
        sig = np.sqrt(max(a.sigma, e.get("rms", 0)) ** 2 + 0.02 ** 2)
        gain = len(tau) * np.log(cfg.sigma_c / sig)
        fl = np.repeat(cand[:, col].astype(int), nO)
        for j in np.unique(fl):
            rows = np.where(fl == j)[0]
            for a0 in range(0, len(rows), 20000):
                rr = rows[a0:a0 + 20000]
                tq = starts[rr][:, None] + tau[None, :]
                lr, valid, rng = predict(segs[j], cells_all[rr], tq, cfg.c)
                res = y[None, :] - lr
                res = res - res.mean(1, keepdims=True)  # constant rpm: profile f0 only
                llr = gain - 0.5 * (res ** 2).sum(1) / sig ** 2 - 0.5 * np.log(len(tau))
                bad = (valid.mean(1) < cfg.min_cover) | (np.where(valid, rng, np.inf).min(1) > cfg.r_max)
                llr[bad] = -np.inf
                total[rr] += np.maximum(0.0, llr)
    total = total.reshape(nC, nO)
    k = total.argmax(1)
    return [(float(total[i, k[i]]), int(cand[i, 0]), int(cand[i, 1]), int(cand[i, 2]), float(cand[i, 3] + offs[k[i]]))
            for i in range(nC)]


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
    ap.add_argument("--tol-s", type=float, default=20.0,
                    help="heard-CPA timing tolerance of the join (s); covers event timing error plus the 1 km / 10 s CPA table")
    ap.add_argument("--n-refine", type=int, default=25)
    ap.add_argument("--n-events", type=int, default=4, help="top events used; every pair is joined")
    ap.add_argument("--n-screen", type=int, default=300, help="distinct cheap candidates checked for silence")
    ap.add_argument("--spec", help="low-band spectrogram (.npz) for the silence (negative evidence) check")
    ap.add_argument("--r-loud", type=float, default=2500.0)
    ap.add_argument("--loudness", help="broadband loudness peaks (.npz, earshot.loudness) for jet timing evidence")
    ap.add_argument("--sigma", type=float, default=0.01, help="log-frequency error floor (measurement + model error)")
    ap.add_argument("--cheap-p", type=int, default=0, help="rpm degree in the cheap stage (0 = constant)")
    ap.add_argument("--doppler-weight", type=float, default=4.0,
                    help="divide the Doppler log-likelihood by this effective-sample factor (residuals are "
                         "correlated over 2-4 s; measured 3.5-4.5x on the Oyster Bay flybys)")
    ap.add_argument("--tbd-z", type=float, default=4.0)
    ap.add_argument("--penalty", type=float, default=20.0)
    ap.add_argument("--p", type=int, default=2, help="rpm polynomial degree in refinement")
    ap.add_argument("--c", type=float, default=346.0, help="sound speed (m/s) from season / weather")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-cache", action="store_true", help="recompute instead of resuming checkpoints")
    ap.add_argument("--score-batch-size", type=int, default=10000,
                    help="candidate count per resumable initial-scoring batch")
    a = ap.parse_args()
    if a.score_batch_size <= 0:
        ap.error("--score-batch-size must be positive")
    os.makedirs(a.out, exist_ok=True)
    LR.SIGMA_FLOOR = a.sigma
    tic = time.time()
    cache = StageCache(a.out, inputs=[a.events, a.day, a.spec, a.loudness],
                       parameters={k: v for k, v in vars(a).items() if k not in ("out", "no_cache")},
                       enabled=not a.no_cache)
    lat0, lon0 = a.center
    evs = load_events(a.events)[: a.n_events]  # events file is ordered by quality
    evs.sort(key=lambda e: e["t_cpa"])
    pairs = list(combinations(evs, 2))
    if len(evs) < 2:
        json.dump(dict(best=None, verdict="insufficient events", p_value=float("nan"), margin=float("nan"), all=[]),
                  open(f"{a.out}/blind.json", "w"), indent=1)
        print("fewer than two usable events: no search")
        return
    dur = max(max(e["t"]) for e in evs) + 60
    # build every flight track for the whole window once; later stages select by time and class
    all_segs = cache.run("prepare flight tracks", lambda: flights(
        load_day(a.day), lat0, lon0, a.half_km, a.t_from - 400, a.t_to + dur + 400,
        ground_m=a.elev, keep=("prop", "rotor", "unknown", "jet")))
    seg_cls = [engine_class(s.type) for s in all_segs]

    def segs_in(t0, t1, keep=("prop", "rotor", "unknown")):
        return [s for s, k in zip(all_segs, seg_cls) if k in keep and s.t[-1] >= t0 and s.t[0] <= t1]

    segs = segs_in(a.t_from - 120, a.t_to + dur)
    h = a.half_km * 1000
    xs = np.arange(-h, h + 1, a.grid_m)
    X, Y = np.meshgrid(xs, xs)
    grid = np.stack([X.ravel(), Y.ravel()], 1)
    table = cache.run("closest approach table", lambda: cpa_table(segs, grid, a.r_max))
    print(f"flights {len(segs)}, cells {len(grid)}, cpa rows {len(table)}, {len(evs)} events, {len(pairs)} pairs, "
          f"{time.time() - tic:.0f}s", flush=True)

    cfg = SearchConfig(p=a.p, c=a.c, r_max=a.r_max, r_pd=a.r_max / 3)
    cheap = []
    for pair_index, (eA, eB) in enumerate(pairs):
        # timing tolerance from the events' own fit uncertainty (short fragments extrapolate CPA poorly)
        tol = float(np.clip(3 * max(eA.get("t_cpa_sd", 0), eB.get("t_cpa_sd", 0)), a.tol_s, 90.0))
        cand = cache.run(f"join pair {pair_index + 1}/{len(pairs)}",
                         lambda: join(table, eA["t_cpa"], eB["t_cpa"], tol, a.t_from, a.t_to))
        n_batches = (len(cand) + a.score_batch_size - 1) // a.score_batch_size
        for batch_index, offset in enumerate(range(0, len(cand), a.score_batch_size)):
            batch = cand[offset:offset + a.score_batch_size]
            cheap += cache.run(f"score pair {pair_index + 1}/{len(pairs)} batch {batch_index + 1}/{n_batches}",
                               lambda: cheap_scores(batch, eA, eB, segs, grid, cfg, a, tol))
        print(f"  events at {eA['t_cpa'] / 60:.1f} and {eB['t_cpa'] / 60:.1f} min: {len(cand)} candidates", flush=True)
    cheap.sort(key=lambda z: -z[0])
    print(f"cheap scores done {time.time() - tic:.0f}s; top: {[round(z[0], 1) for z in cheap[:10]]}", flush=True)

    # keep distinct (cell neighbourhood, start) candidates
    ld = Loudness.load(a.loudness) if a.loudness else None
    picked = []
    for z in cheap:
        if z[0] <= 0:
            break
        xy = grid[z[1]]
        if any(np.linalg.norm(xy - grid[p[1]]) < 2000 and abs(z[4] - p[4]) < 30 for p in picked):
            continue
        picked.append(z)
        if len(picked) >= a.n_screen:
            break
    sp = Spectrogram.load(a.spec) if a.spec else None
    logpow = np.log(np.maximum(sp.W, 1e-3)) if sp is not None else None
    ev_t = [e["t_cpa"] for e in evs]

    def silence_penalty(xy, T):
        """-penalty per loud prop/rotor within r_loud whose curve is absent from the audio."""
        if sp is None:
            return 0.0, []
        O = np.array([xy[0], xy[1], 1.5])
        loud = segs_in(T - 120, T + dur + 60, keep=("prop", "rotor"))
        missing = []
        for s in loud:
            if np.linalg.norm(s.xyz[:, :2] - O[:2], axis=1).min() > a.r_loud:
                continue
            ok, rmin, h = heard(sp, s, O, T, a.c)
            if ok is None or rmin > a.r_loud or any(abs(h - t) < 60 for t in ev_t):
                continue
            if not ok:
                missing.append(f"{s.type}@{rmin:.0f}m")
        return -a.penalty * len(missing), missing

    def screen(z):
        neg, _ = silence_penalty(grid[z[1]], z[4])
        ls = 0.0
        if ld is not None:
            O = np.array([grid[z[1]][0], grid[z[1]][1], 1.5])
            jets = segs_in(z[4] - 300, z[4] + dur + 300, keep=("jet",))
            ls = loud_score(ld, jets, O, z[4], c=a.c)[0]
        return (z[0] + neg + ls, z)

    screened = [cache.run(f"screen candidate {i + 1}/{len(picked)}", lambda z=z: screen(z), key=z)
                for i, z in enumerate(picked)]
    screened.sort(key=lambda q: -q[0])
    print(f"silence screen of {len(picked)} done {time.time() - tic:.0f}s", flush=True)
    truth_xy = None
    if a.truth:
        tx, ty = project(np.array([a.truth[0]]), np.array([a.truth[1]]), lat0, lon0)
        truth_xy = np.array([tx[0], ty[0]])
    def refine(z):
        xy = grid[z[1]]
        best = None
        for d in np.arange(-8, 9, 4.0):
            T = z[4] + d
            cur = curves_at(evs, T)
            loc = segs_in(T - 120, T + dur)
            r = locate(cur, loc, T, T + dur, 1500.0, cfg, center=(xy[0], xy[1]))
            if best is None or r["score"] > best[0]:
                best = (r["score"], r["xy"], T)
        neg, missing = silence_penalty(best[1], best[2])
        lscore, lh, lm = (0.0, 0, 0)
        if ld is not None:
            jets = segs_in(best[2] - 300, best[2] + dur + 300, keep=("jet",))
            lscore, lh, lm = loud_score(ld, jets, np.array([best[1][0], best[1][1], 1.5]), best[2], c=a.c)
        R = 6371000.0
        ll = (lat0 + np.rad2deg(best[1][1] / R), lon0 + np.rad2deg(best[1][0] / (R * np.cos(np.deg2rad(lat0)))))
        # extra flybys: prop/rotor flights (not the two events) whose predicted curve lights up the audio
        tbd, extra = 0.0, []
        if sp is not None:
            O3 = np.array([best[1][0], best[1][1], 1.5])
            tbd, extra, _ = extra_flyby_llr(sp, logpow, segs_in(best[2] - 300, best[2] + dur + 300,
                                            keep=("prop", "rotor", "unknown")), O3, best[2], ev_t, c=a.c,
                                            r_max=a.r_max, z_thr=a.tbd_z, trim=lambda s, O: _trim(s, O, 400))
        total = best[0] / a.doppler_weight + neg + lscore + tbd
        row = dict(score=float(total), fit=float(best[0]), silence=neg, missing=missing[:6], extra=extra, tbd=tbd,
                   loudness=float(lscore), jets_on_peak=f"{lh}/{lh + lm}",
                   lat=float(ll[0]), lon=float(ll[1]), start=float(best[2]), cheap=float(z[0]))
        if truth_xy is not None:
            row["err_m"] = float(np.linalg.norm(np.array(best[1]) - truth_xy))
        if a.true_start:
            row["start_err_s"] = float(best[2] - a.true_start)
        return row

    refined = []
    for i, (_, z) in enumerate(screened[: a.n_refine]):
        row = cache.run(f"refine candidate {i + 1}/{min(a.n_refine, len(screened))}",
                        lambda z=z: refine(z), key=z)
        refined.append(row)
        print(json.dumps(row), flush=True)
    refined.sort(key=lambda r: -r["score"])
    top = refined[0]

    def distinct(r):
        far = np.hypot((r["lat"] - top["lat"]) * 111e3, (r["lon"] - top["lon"]) * 84e3) > 2000
        return far or abs(r["start"] - top["start"]) > 60

    other = [r for r in refined[1:] if distinct(r)]
    label, p, gap, lam = verdict(top["score"], [r["score"] for r in other], n_tail=min(20, len(other)))
    summary = dict(best=top, runner_up=other[0] if other else None, margin=gap, verdict=label, p_value=p,
                   tail_rate=lam, n_candidates=len(cheap), runtime_s=time.time() - tic, all=refined)
    json.dump(summary, open(f"{a.out}/blind.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "all"}, indent=1))


if __name__ == "__main__":
    main()
