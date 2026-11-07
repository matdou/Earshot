"""Blind place + start search without event detection (track-before-detect, plan idea 11).

1. Sweep activity S(t): non-stationary tonal energy over time (stationary lines removed); nothing is
   thresholded or selected in the audio.
2. Shortlist: for every grid cell and start time T, the heard closest approaches of nearby prop and
   rotor flights are read off S (weighted by 1/range), and jets passing within 3 km are matched
   against loudness peaks. This is a cheap table lookup over all (cell, T).
3. Full score for the best distinct (cell, T), with local refinement. Each prop/rotor flight within
   9 km adds its spatial contrast: is its predicted curve brighter from here than from 8 positions
   1.5 km away (clipped z). Jets add loudness-peak timing.
4. Calibrated verdict over the scored candidates (earshot.verdict).

Usage: python scripts/tbd_search.py SPEC.npz LOUDNESS.npz DAY.parquet --center LAT LON --half-km 30
           --t-from UNIX --t-to UNIX --dur S --out DIR [--truth LAT LON --true-start UNIX]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.loudness import Loudness, score as loud_score  # noqa: E402
from earshot.terrain import elevation  # noqa: E402
from earshot.adsb import blade_pass_range  # noqa: E402
from earshot.trackscore import _brightness  # noqa: E402
from earshot.score import predict_curve  # noqa: E402
from earshot.traffic import Segment, project  # noqa: E402
from earshot.verdict import verdict  # noqa: E402
from earshot.runtime import StageCache  # noqa: E402

C = 346.0
SD_FLOOR = 0.1  # log-power units; time-shift nulls on real audio had spreads of 0.03-0.2
Z_FOUND = 4.0
P_CHANCE = 0.019  # P(spatial z > 4 | wrong place): 733 flight tests at 50 wrong candidates (Oyster Bay)


def sweep_activity(sp: Spectrogram, stationary_s=20.0, smooth_s=4.0):
    G = np.log(np.maximum(sp.W, 1e-3))
    k = int(stationary_s / (sp.t[1] - sp.t[0])) | 1
    G = G - median_filter(G, size=(1, k), mode="nearest")
    top = np.sort(G, axis=0)[-3:].mean(0)
    s = uniform_filter1d(top, max(1, int(smooth_s / (sp.t[1] - sp.t[0]))))
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826 + 1e-9
    return np.clip((s - med) / mad, -3, 10)


def cpa_rows(segs, grid, r_max, step_s=10):
    """(cell, flight, heard time, range) for every flight passing within r_max of a cell."""
    out = []
    for j, s in enumerate(segs):
        P, T = s.xyz[::step_s], s.t[::step_s]
        if len(P) < 2:
            continue
        lo, hi = P[:, :2].min(0) - r_max, P[:, :2].max(0) + r_max
        idx = np.where((grid[:, 0] >= lo[0]) & (grid[:, 0] <= hi[0]) & (grid[:, 1] >= lo[1]) & (grid[:, 1] <= hi[1]))[0]
        if len(idx) == 0:
            continue
        cells = np.concatenate([grid[idx], np.full((len(idx), 1), 1.5)], 1)
        best_r, best_t = np.full(len(idx), np.inf), np.zeros(len(idx))
        for a in range(0, len(P), 200):
            d = np.linalg.norm(cells[:, None, :] - P[None, a:a + 200], axis=-1)
            k = d.argmin(1)
            dm = d[np.arange(len(idx)), k]
            upd = dm < best_r
            best_r[upd], best_t[upd] = dm[upd], T[a + k[upd]]
        ok = best_r < r_max
        out.append(np.stack([idx[ok], np.full(ok.sum(), j), best_t[ok] + best_r[ok] / C, best_r[ok]], 1))
    return np.concatenate(out) if out else np.zeros((0, 4))


S_SPIKE = 3.0  # sweep activity (robust z) counted as "a moving tone is present"


def shortlist(rows_p, rows_j, starts, S, t_spec, peaks, dur, n_cells):
    """Proxy score (n_cells x n_starts): likelihood ratios for a sweep spike within +-10 s of each prop's
    heard CPA, and for a loudness peak at each jet's heard CPA. Both are calibrated against how often
    a random time has one, so busy places gain nothing just from having more flights."""
    score = np.zeros((n_cells, len(starts)))
    dt = t_spec[1] - t_spec[0]
    w = int(10 / dt)
    spiky = np.zeros(len(S), bool)
    for o in range(-w, w + 1):
        spiky |= np.roll(S > S_SPIKE, o)
    p_spike = float(np.clip(spiky.mean(), 0.01, 0.9))
    for rows, kind in ((rows_p, "prop"), (rows_j, "jet")):
        if len(rows) == 0:
            continue
        for c in np.unique(rows[:, 0]).astype(int):
            rr = rows[rows[:, 0] == c]
            tau = rr[None, :, 2] - starts[:, None]  # recording time of each heard CPA, per start
            inside = (tau > 10) & (tau < dur - 10)
            if kind == "prop":
                # per flight: is there a sweep spike at its heard CPA? calibrated against how often S spikes
                ti = np.clip(np.round((tau - t_spec[0]) / dt).astype(int), 0, len(S) - 1)
                spike = np.zeros(tau.shape, bool)
                for o in range(-int(10 / dt), int(10 / dt) + 1, max(1, int(2 / dt))):
                    spike |= S[np.clip(ti + o, 0, len(S) - 1)] > S_SPIKE
                ph = np.where(rr[None, :, 3] < 2500.0, 0.8, 0.3)
                v = np.where(spike, np.log(ph / p_spike), np.log((1 - ph) / (1 - p_spike)))
                score[c] += np.where(inside, v, 0.0).sum(1)
            else:
                near = rr[None, :, 3] < 3000.0
                hit = np.zeros(tau.shape, bool)
                for p in peaks:
                    hit |= np.abs(tau - p) < 10.0
                v = np.where(hit, np.log(0.8 / 0.15), np.log(0.2 / 0.85))
                score[c] += np.where(inside & near, v, 0.0).sum(1)
    return score


def trim(seg, O, half=400.0):
    k = int(np.argmin(np.linalg.norm(seg.xyz - O, axis=1)))
    m = np.abs(seg.t - seg.t[k]) <= half
    return Segment(seg.hex, seg.type, seg.t[m], seg.xyz[m], seg.src)


def _bright(sp, logpow, seg, O, start, f0, r_max=9000.0):
    """Brightness along the audible part (slant range < max(1.5 km, 2 x CPA)) of a predicted curve."""
    lr, r = predict_curve(seg, O, start, sp.t, c=C)
    if not np.isfinite(r).any():
        return np.nan, np.inf
    rmin = float(np.nanmin(r))
    m = np.isfinite(lr) & (r < min(r_max, max(1500.0, 2.0 * rmin)))
    return (_brightness(logpow, sp, sp.t[m], lr[m], f0) if m.sum() >= 20 else np.nan), rmin


def flight_z(sp, logpow, seg, O, start, base=None, ring=1500.0):
    """Spatial contrast of a flight's curve: brightness at O against the same flight, same start, seen
    from 8 positions `ring` m away (the question localization asks: does this geometry fit better than
    nearby ones?). `base` = (mean, sd, f0 grid) is reused during local refinement."""
    if base is None:
        rng = blade_pass_range(seg.type)
        f0 = np.arange(rng[0] * 0.85, rng[1] * 1.15, 0.5) if rng else np.arange(50.0, 300.0, 0.5)
        vals = [_bright(sp, logpow, seg, O + [ring * np.cos(a), ring * np.sin(a), 0.0], start, f0)[0]
                for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        vals = [v for v in vals if np.isfinite(v)]
        # spread floor: for very close passes the 8 ring views see almost nothing and agree closely,
        # which would make any brightness at O look significant
        base = (np.mean(vals), max(np.std(vals), SD_FLOOR), f0) if len(vals) >= 6 else (np.nan, np.nan, f0)
    b, rmin = _bright(sp, logpow, seg, O, start, base[2])
    return (b - base[0]) / base[1], rmin, base


def p_heard(r):
    """P(spatial z > Z_FOUND | right place) by slant range. Close passes: ~0.8 (AeroSonicDB prop recall,
    the 265 m synthetic helicopter); 2.5-9 km: ~0.3 (1 of 4 non-event props at the Oyster Bay truth)."""
    return 0.8 if r < 2500.0 else 0.3


def full_score(sp, logpow, ld, props, jets, O, start, bases=None):
    """Sum of per-flight likelihood ratios (found / not found, by range) for props within 9 km, plus
    jet loudness timing. P_CHANCE is P(z > Z_FOUND | wrong place)."""
    bases = {} if bases is None else bases
    s, found, missed = 0.0, [], 0
    for seg in props:
        if np.linalg.norm(seg.xyz[:, :2] - O[:2], axis=1).min() > 9000:
            continue
        tseg = trim(seg, O)
        if len(tseg.t) < 3:
            continue
        z, r, bases[seg.hex] = flight_z(sp, logpow, tseg, O, start, bases.get(seg.hex))
        if not np.isfinite(z):
            continue
        ph = p_heard(r)
        if z > Z_FOUND:
            s += np.log(ph / P_CHANCE)
            found.append(f"{seg.type}@{r:.0f}m z{z:.1f}")
        else:
            s += np.log((1 - ph) / (1 - P_CHANCE))
            missed += 1
    ls, hits, misses = loud_score(ld, jets, O, start, c=C)
    return s + ls, dict(found=found, missed=missed, jets=f"{hits}/{hits + misses}", loudness=ls), bases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("loudness")
    ap.add_argument("day")
    ap.add_argument("--center", nargs=2, type=float, required=True)
    ap.add_argument("--half-km", type=float, default=30.0)
    ap.add_argument("--t-from", type=float, required=True)
    ap.add_argument("--t-to", type=float, required=True)
    ap.add_argument("--dur", type=float, required=True, help="recording length (s)")
    ap.add_argument("--grid-m", type=float, default=1000.0)
    ap.add_argument("--t-step", type=float, default=10.0)
    ap.add_argument("--n-short", type=int, default=30)
    ap.add_argument("--n-refine", type=int, default=5)
    ap.add_argument("--truth", nargs=2, type=float)
    ap.add_argument("--true-start", type=float)
    ap.add_argument("--out", required=True)
    ap.add_argument("--elev", type=float, help="ground elevation in metres; otherwise fetch terrain")
    ap.add_argument("--no-cache", action="store_true", help="recompute instead of resuming checkpoints")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tic = time.time()
    cache = StageCache(a.out, inputs=[a.spec, a.loudness, a.day],
                       parameters={k: v for k, v in vars(a).items() if k not in ("out", "no_cache")},
                       enabled=not a.no_cache)
    lat0, lon0 = a.center
    ground = cache.run("ground elevation", lambda: float(elevation(lat0, lon0)) if a.elev is None else a.elev)
    sp = Spectrogram.load(a.spec)
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(a.loudness)
    S = cache.run("sweep activity", lambda: sweep_activity(sp))
    segs = cache.run("prepare flight tracks", lambda: flights(
        load_day(a.day), lat0, lon0, a.half_km, a.t_from - 400, a.t_to + a.dur + 400,
        ground_m=ground, keep=("prop", "rotor", "unknown", "jet")), key=ground)
    props = [s for s in segs if engine_class(s.type) != "jet"]
    jets = [s for s in segs if engine_class(s.type) == "jet"]
    h = a.half_km * 1000
    xs = np.arange(-h, h + 1, a.grid_m)
    X, Y = np.meshgrid(xs, xs)
    grid = np.stack([X.ravel(), Y.ravel()], 1)
    rows_p = cache.run("prop closest approach table", lambda: cpa_rows(props, grid, 9000.0), key=ground)
    rows_j = cache.run("jet closest approach table", lambda: cpa_rows(jets, grid, 3000.0), key=ground)
    starts = np.arange(a.t_from, a.t_to + 1, a.t_step)
    proxy = cache.run("shortlist proxy", lambda: shortlist(rows_p, rows_j, starts, S, sp.t, ld.peaks, a.dur, len(grid)), key=ground)
    print(f"{len(props)} props, {len(jets)} jets, {len(grid)} cells x {len(starts)} starts; proxy done {time.time() - tic:.0f}s",
          flush=True)

    # distinct shortlist
    order = np.argsort(-proxy, axis=None)
    picked = []
    for flat in order:
        c, k = np.unravel_index(flat, proxy.shape)
        if any(np.hypot(*(grid[c] - grid[pc])) < 3000 and abs(starts[k] - starts[pk]) < 60 for pc, pk in picked):
            continue
        picked.append((c, k))
        if len(picked) >= a.n_short:
            break

    truth_xy = None
    if a.truth:
        tx, ty = project(np.array([a.truth[0]]), np.array([a.truth[1]]), lat0, lon0)
        truth_xy = np.array([tx[0], ty[0]])
    # score every shortlisted candidate once, then refine the best few locally
    first = []
    for i, (c, k) in enumerate(picked):
        O = np.array([grid[c][0], grid[c][1], 1.5])
        sc, det, bases = cache.run(f"score candidate {i + 1}/{len(picked)}",
                                   lambda: full_score(sp, logpow, ld, props, jets, O, starts[k]),
                                   key=[int(c), int(k), ground])
        first.append((sc, c, k, bases))
    first.sort(key=lambda z: -z[0])
    print(f"shortlist scored {time.time() - tic:.0f}s; top {[round(z[0], 1) for z in first[:8]]}", flush=True)
    def refine(rank, sc0, c, k, bases):
        center, T0 = grid[c].copy(), starts[k]
        best = (sc0, np.array([center[0], center[1], 1.5]), T0, None)
        if rank < a.n_refine:
            # coarse-to-fine: 3x3 at 500 m with start +-10 s, then 3x3 at 150 m with start +-4 s
            for step, dts in ((500.0, (-10.0, 0.0, 10.0)), (150.0, (-4.0, 0.0, 4.0))):
                for dx in (-step, 0.0, step):
                    for dy in (-step, 0.0, step):
                        for d in dts:
                            O = np.array([center[0] + dx, center[1] + dy, 1.5])
                            sc, det, bases = full_score(sp, logpow, ld, props, jets, O, T0 + d, bases=bases)
                            if sc > best[0] or best[3] is None:
                                best = (sc, O.copy(), T0 + d, det)
                center, T0 = best[1][:2], best[2]
        if best[3] is None:
            _, det, _ = full_score(sp, logpow, ld, props, jets, best[1], best[2], bases=bases)
            best = (best[0], best[1], best[2], det)
        sc, O, T, det = best
        R = 6371000.0
        row = dict(score=float(sc), proxy=float(proxy[c, k]), refined=rank < a.n_refine,
                   lat=float(lat0 + np.rad2deg(O[1] / R)),
                   lon=float(lon0 + np.rad2deg(O[0] / (R * np.cos(np.deg2rad(lat0))))), start=float(T), **det)
        if truth_xy is not None:
            row["err_m"] = float(np.linalg.norm(O[:2] - truth_xy))
        if a.true_start:
            row["start_err_s"] = float(T - a.true_start)
        return row

    results = []
    for rank, (sc0, c, k, bases) in enumerate(first):
        row = cache.run(f"refine candidate {rank + 1}/{len(first)}",
                        lambda: refine(rank, sc0, c, k, bases), key=[int(c), int(k), ground])
        results.append(row)
        print(json.dumps(row), flush=True)
    results.sort(key=lambda r: -r["score"])
    top = results[0]
    other = [r for r in results[1:] if np.hypot((r["lat"] - top["lat"]) * 111e3, (r["lon"] - top["lon"]) * 84e3) > 2000
             or abs(r["start"] - top["start"]) > 60]
    label, p, gap, lam = verdict(top["score"], [r["score"] for r in other], n_tail=min(20, len(other)))
    summary = dict(best=top, verdict=label, p_value=p, margin=gap, tail_rate=lam, runtime_s=time.time() - tic,
                   all=results)
    json.dump(summary, open(f"{a.out}/tbd.json", "w"), indent=1)
    extra = f"  err {top['err_m']:.0f} m, start err {top['start_err_s']:+.0f} s" if "err_m" in top else ""
    print(f"\nRESULT {top['lat']:.5f}, {top['lon']:.5f}  start {top['start']:.0f}  verdict {label} (p = {p:.3f}, "
          f"lead {gap:.1f}){extra}  [{time.time() - tic:.0f}s]")


if __name__ == "__main__":
    main()
