"""The current method: blind place + start search without event detection (track-before-detect), its score and
its verdict. Command line: `python -m earshot` (earshot/cli.py); batch script: scripts/tbd_search.py.

1. Acoustic map R(template, t): how strongly a flyby curve of each shape is present at each moment (stationary
   lines removed); nothing is selected in the audio.
2. Shortlist: for every grid cell and start time T, each nearby prop/rotor flight asks R about its own expected
   curve at its heard closest approach, and jets passing within 3 km are matched against loudness peaks: a cheap
   table lookup over all (cell, T).
3. Chance rate of the tonal test on this recording (calibrate_chance), then the full score of the best distinct
   (cell, T), a coarse probe around each, and a local search around the best: each prop/rotor flight in range
   adds its spatial contrast (is its predicted curve brighter from here than from 8 positions 1.5 km away?), jets
   add loudness-peak timing. Every term is a log likelihood ratio (earshot.evidence).
4. Verdict from the union bound: p = n_hypotheses x exp(-score) (earshot.verdict.bound_verdict).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d  # noqa: F401

from . import evidence as ev
from .adsb import blade_pass_range, engine_class, flights, load_box
from .audio import Spectrogram
from .loudness import Loudness
from .runtime import StageCache
from .score import predict_curve
from .terrain import elevation
from .trackscore import _brightness, brightness_shifts
from .traffic import Segment, project
from .verdict import bound_verdict, n_hypotheses, n_reachable, verdict

C = 346.0
SD_FLOOR = 0.1  # log-power units; time-shift nulls on real audio had spreads of 0.03-0.2
Z_FOUND = 4.0
P_CHANCE = ev.P_CHANCE_PROP  # largest P(z > 4 | wrong place) of one test; by range: earshot.evidence.p_chance


SLOPES = np.array([0.002, 0.004, 0.008, 0.016, 0.032])  # fractional frequency fall rate at CPA (1/s)


def slope_map(sp: Spectrogram, bpo=96, half_s=8.0, stationary_s=20.0):
    """R[k, t]: robust z of the strongest falling tone with fall rate SLOPES[k] centred at frame t.
    A line filter of +-half_s along each slope on the log-frequency, stationary-removed spectrogram."""
    from earshot import ridges as Rg
    lf, L = Rg.to_logf(sp.f, sp.W, max(45.0, sp.f[0]), min(440.0, sp.f[-1]), bpo)
    G = np.log(np.maximum(L, 1e-3))
    dt = sp.t[1] - sp.t[0]
    G = G - median_filter(G, size=(1, int(stationary_s / dt) | 1), mode="nearest")
    G = np.clip(G, -2, 6)
    n = int(half_s / dt)
    out = np.zeros((len(SLOPES), G.shape[1]))
    for k, sl in enumerate(SLOPES):
        bins_per_frame = sl * dt * bpo / np.log(2)
        acc = np.zeros_like(G)
        for u in range(-n, n + 1):
            sh = int(round(-bins_per_frame * u))  # frequency falls as time increases
            acc += np.roll(np.roll(G, sh, axis=0), -u, axis=1)
        r = (acc / (2 * n + 1)).max(0)
        med = np.median(r)
        out[k] = (r - med) / (np.median(np.abs(r - med)) * 1.4826 + 1e-9)
    return out


TEMPLATE_V = (45.0, 65.0, 95.0)  # m/s
TEMPLATE_D = (250.0, 600.0, 1500.0, 3500.0, 7000.0)  # m, closest-approach distance
TEMPLATES = [(v, d) for v in TEMPLATE_V for d in TEMPLATE_D]


def curve_map(sp: Spectrogram, bpo=96, stationary_s=20.0, step_s=1.0):
    """R[k, t]: robust z of how strongly the straight-flyby curve TEMPLATES[k] (speed, CPA distance) is
    present with its closest approach heard at frame t, at any source frequency. Keeps the Doppler shape
    (approach, drop, recede) rather than only the slope at CPA."""
    from earshot import ridges as Rg
    lf, L = Rg.to_logf(sp.f, sp.W, max(45.0, sp.f[0]), min(440.0, sp.f[-1]), bpo)
    G = np.log(np.maximum(L, 1e-3))
    dt = sp.t[1] - sp.t[0]
    G = np.clip(G - median_filter(G, size=(1, int(stationary_s / dt) | 1), mode="nearest"), -2, 6)
    out = np.zeros((len(TEMPLATES), G.shape[1]))
    for k, (v, d) in enumerate(TEMPLATES):
        half = min(60.0, max(15.0, 1.5 * d / v))
        us = np.arange(-half, half + 1e-9, step_s)
        sv = v * us
        lr = -np.log1p(-(v / C) * (-sv) / np.sqrt(d * d + sv * sv))  # log Doppler factor, CPA at u = 0
        acc = np.zeros_like(G)
        for u, l in zip(us, lr):
            acc += np.roll(np.roll(G, -int(round(l * bpo / np.log(2))), axis=0), -int(round(u / dt)), axis=1)
        r = (acc / len(us)).max(0)
        med = np.median(r)
        out[k] = (r - med) / (np.median(np.abs(r - med)) * 1.4826 + 1e-9)
    return out


def nearest_templates(r, v, n=2):
    """Indices of the n templates closest to (speed v, CPA distance r) in log space."""
    tv = np.log(np.array([t[0] for t in TEMPLATES]))
    td = np.log(np.array([t[1] for t in TEMPLATES]))
    r_arr = np.atleast_1d(np.asarray(r, float))
    v_arr = np.atleast_1d(np.asarray(v, float))
    dist = (np.log(np.maximum(v_arr, 20.0))[:, None] - tv[None, :]) ** 2 + (np.log(np.maximum(r_arr, 100.0))[:, None] - td[None, :]) ** 2
    out = np.argsort(dist, axis=1)[:, :n]
    return out[0] if np.ndim(r) == 0 and np.ndim(v) == 0 else out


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
        best_r, best_t, best_k = np.full(len(idx), np.inf), np.zeros(len(idx)), np.zeros(len(idx), int)
        for a in range(0, len(P), 200):
            d = np.linalg.norm(cells[:, None, :] - P[None, a:a + 200], axis=-1)
            k = d.argmin(1)
            dm = d[np.arange(len(idx)), k]
            upd = dm < best_r
            best_r[upd], best_t[upd], best_k[upd] = dm[upd], T[a + k[upd]], a + k[upd]
        ok = best_r < r_max
        v = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) / np.maximum(np.diff(T), 1e-3)
        speed = v[np.clip(best_k[ok], 0, len(v) - 1)]
        out.append(np.stack([idx[ok], np.full(ok.sum(), j), best_t[ok] + best_r[ok] / C, best_r[ok], speed], 1))
    return np.concatenate(out) if out else np.zeros((0, 5))


S_SPIKE = 3.0  # sweep activity (robust z) counted as "a moving tone is present"
TIME_TOL = 5.0  # s; on the 500 m grid a cell centre is <= 350 m from the truth (CPA shift ~5 s); +-15 s let
#                too many chance tones in (true-area shortlist rank, 15 s -> 5 s: Seattle 106 -> 19, Ames 205 -> 57, LA 44 -> 4)


def shortlist(rows_p, rows_j, starts, Rmap, t_spec, peaks, dur, n_cells, map_kind="slope"):
    """Proxy score (n_cells x n_starts): likelihood ratios for a sweep spike within +-10 s of each prop's
    heard CPA, and for a loudness peak at each jet's heard CPA. Both are calibrated against how often
    a random time has one, so busy places gain nothing just from having more flights."""
    score = np.zeros((n_cells, len(starts)))
    dt = t_spec[1] - t_spec[0]
    w = int(TIME_TOL / dt)
    raw = Rmap > S_SPIKE
    if map_kind == "slope":  # neighbouring steepness bands too: the cell centre misjudges range
        near_band = raw | np.roll(raw, 1, axis=0) | np.roll(raw, -1, axis=0)
        near_band[0] |= raw[1]
        near_band[-1] |= raw[-2]
    else:  # curve templates: each row looks at its two nearest templates (see below)
        near_band = raw
    spiky = np.zeros(Rmap.shape, bool)  # per band: within +-TIME_TOL of a spike
    for o in range(-w, w + 1):
        spiky |= np.roll(near_band, o, axis=1)
    p_spike = np.clip(spiky.mean(1), 0.01, 0.9)
    for rows, kind in ((rows_p, "prop"), (rows_j, "jet")):
        if len(rows) == 0:
            continue
        for c in np.unique(rows[:, 0]).astype(int):
            rr = rows[rows[:, 0] == c]
            tau = rr[None, :, 2] - starts[:, None]  # recording time of each heard CPA, per start
            inside = (tau >= EDGE_S) & (tau <= dur - EDGE_S)
            if kind == "prop":
                # per flight: is there a falling tone of its expected steepness (v^2 / (c r)) within
                # +-10 s of its heard CPA? calibrated per steepness band against how often that band spikes
                ti = np.clip(np.round((tau - t_spec[0]) / dt).astype(int), 0, Rmap.shape[1] - 1)
                if map_kind == "slope":
                    rate = rr[:, 4] ** 2 / (C * np.maximum(rr[:, 3], 100.0))
                    band = np.abs(np.log(rate[:, None] / SLOPES[None, :])).argmin(1)
                    spike = spiky[band[None, :], ti]
                    pc = p_spike[band][None, :]
                else:
                    nb = nearest_templates(rr[:, 3], rr[:, 4])
                    spike = spiky[nb[None, :, 0], ti] | spiky[nb[None, :, 1], ti]
                    pc = np.clip(1 - (1 - p_spike[nb[:, 0]]) * (1 - p_spike[nb[:, 1]]), 0.01, 0.95)[None, :]
                ph = np.where(rr[None, :, 3] < 2500.0, 0.8, 0.3)
                v = np.where(spike, np.log(ph / pc), np.log((1 - ph) / (1 - pc)))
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
    return Segment(seg.hex, seg.type, seg.t[m], seg.xyz[m], seg.src, seg.source)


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


def flight_zs(sp, logpow, seg, O, start, base=None, shifts=None):
    """flight_z at each timing shift in `shifts` (default ev.SLACK_SHIFTS), with the baseline of the predicted
    time, all shifts in one pass (earshot.trackscore.brightness_shifts). Returns (z per shift, slant range, base)."""
    shifts = ev.SLACK_SHIFTS if shifts is None else np.asarray(shifts, float)
    if base is None:
        _, _, base = flight_z(sp, logpow, seg, O, start)
    zs = np.full(len(shifts), np.nan)
    lr, r = predict_curve(seg, O, start, sp.t, c=C)
    if not np.isfinite(r).any():
        return zs, np.inf, base
    rmin = float(np.nanmin(r))
    if not np.isfinite(base[0]):
        return zs, rmin, base
    m = np.isfinite(lr) & (r < min(9000.0, max(1500.0, 2.0 * rmin)))
    if m.sum() < 20:
        return zs, rmin, base
    b = brightness_shifts(logpow, sp, sp.t[m], lr[m], base[2], shifts)
    zs = np.where(np.isfinite(b), (b - base[0]) / base[1], np.nan)
    return zs, rmin, base


def p_heard(r):
    """P(spatial z > Z_FOUND | right place) by slant range, fitted (earshot.evidence.p_prop)."""
    return ev.p_prop(r)


PROP_P_MIN = 0.03
PROP_R = float(min(9000.0, next((r for r in np.arange(500.0, 9001.0, 50.0) if ev.p_prop(r) < PROP_P_MIN), 9000.0)))
EDGE_S = 10.0  # an aircraft is tested only if its closest approach is heard this far inside the recording: the
#                detection curve was fitted on such passes only (scripts/fit_likelihoods.py)


# Strength of a find, for the statistics that are ranked against wrong times and places (earshot.cli rank_pvalue,
# locate_ranked). Per range bin, the z of the chance finds measured on this recording (calibrate_chance "z_found").
# A found aircraft then adds log((1 + chance finds) / (1 + chance finds at least this strong)): nothing for a bare
# z 4, about log(number of chance finds) for a z none of them reaches. This is not a likelihood ratio and is not
# used for the union-bound p; a ranked statistic needs no calibration, only to be the same for the claim and for
# the wrong times and places it is ranked against. None = off.
GRADE = None


def prop_evidence(tested, p_chance=None, exclusive_s=20.0):
    """Per-aircraft log likelihood ratios of the tonal test. `tested`: (heard time, best z, range, ..., z per
    shift) per aircraft. One sound per aircraft: found aircraft whose heard closest approaches fall within
    `exclusive_s` of each other are likely claiming the same sweep, so only the strongest keeps the credit; the
    others are left out (factor 1, or their own ratio if it is below 1), which can only lower the product, so
    it stays an honest likelihood ratio. (Until v6.1 they were scored as missed, which punished two real
    aircraft heard within 20 s.) Returns (llr per aircraft, credited indices, shadowed indices)."""
    credited = set()
    for i in sorted(range(len(tested)), key=lambda i: -tested[i][1]):
        if tested[i][1] > Z_FOUND and all(abs(tested[i][0] - tested[j][0]) > exclusive_s for j in credited):
            credited.add(i)
    shadowed = {i for i, e in enumerate(tested) if e[1] > Z_FOUND and i not in credited}
    if not tested:
        return np.zeros(0), credited, shadowed
    llr = ev.prop_llr_each(np.array([e[-1] > Z_FOUND for e in tested]), np.array([e[2] for e in tested]), p_chance)
    for i in shadowed:
        llr[i] = min(0.0, llr[i])
    if GRADE is not None:  # ranking statistic only (see GRADE): a strong find counts for more than a bare one
        for i in credited:
            zc = GRADE[int(ev.chance_bin(tested[i][2]))]
            llr[i] += np.log((1.0 + len(zc)) / (1.0 + np.sum(zc >= tested[i][1])))
    return llr, credited, shadowed


def prop_tests(sp, logpow, props, O, start, bases=None):
    """The tonal tests the score uses at (O, start): one per aircraft (its best-matching track piece), for props
    within PROP_R whose closest approach is heard inside the recording. Returns (tested, bases); tested holds
    (heard time, best z, slant range, label, aircraft, z per shift)."""
    bases = {} if bases is None else bases
    dur = float(sp.t[-1])
    tested = []
    for seg in props:
        # flights the test can hardly hear (P(found) < PROP_P_MIN) are left out: their likelihood ratio is ~1
        # either way, and leaving a factor out (by geometry, not by what the audio shows) keeps the product an
        # honest likelihood ratio. Same for closest approaches heard outside the recording (EDGE_S).
        d = np.linalg.norm(seg.xyz - O, axis=1)
        k0 = int(np.argmin(d))
        if d[k0] > PROP_R or not (EDGE_S <= seg.t[k0] + d[k0] / C - start <= dur - EDGE_S):
            continue
        tseg = trim(seg, O)
        if len(tseg.t) < 3:
            continue
        key = (seg.hex, float(seg.t[0]))  # per track piece: pieces of one aircraft fly different paths
        zs, r, bases[key] = flight_zs(sp, logpow, tseg, O, start, bases.get(key))
        if not np.isfinite(zs).any():
            continue
        zs = np.where(np.isfinite(zs), zs, -np.inf)
        z, d = float(zs.max()), float(ev.SLACK_SHIFTS[int(np.argmax(zs))])
        k = int(np.argmin(np.linalg.norm(tseg.xyz - O, axis=1)))
        tested.append((tseg.t[k] + r / C - start, z, r, f"{seg.type}:{seg.hex}@{r:.0f}m z{z:.1f}{d:+.0f}s",
                       seg.source or seg.hex, zs))
    # One piece of evidence per aircraft: a circling aircraft (trainer in the pattern) is split into several
    # track pieces, which are not independent tests; only its best-matching piece is kept. Without this,
    # one trainer credited 4-6 times produced all three false "located" in the e5c batch. Aircraft flying in
    # formation share one source (earshot.traffic.mark_formations): three P51s 100 m apart gave a false
    # "located" on other-day traffic (Seattle, 2025-07-12).
    best = {}
    for e in tested:
        if e[4] not in best or e[1] > best[e[4]][1]:
            best[e[4]] = e
    return list(best.values()), bases


# 600 hypotheses take ~3 min and bring the upper limits of a quiet recording down to the pooled table (Phoenix:
# 0.83 / 1.74 / 0.69 / 0.10 / 0.12 % against 0.86 / 2.04 / 0.68 / 0.15 / 0.10 %); with 200 the limit of a rate seen
# once in 4,000 tests stays at 0.25-0.3 %, which costs every find beyond 2 km about 1 point.
CAL_N, CAL_MAX_N, CAL_MIN_TESTS = 600, 1500, 5000


def calibrate_chance(sp, logpow, props, t_from, t_to, seed=0):
    """Chance rate of the tonal test on this recording, by range bin: the test run at wrong hypotheses, each
    200-1500 m from a point of a real prop track at a start that puts that point inside the recording (close
    passes, where chance matches are most frequent), starts within the search window. Every shift of every
    tested aircraft is one test. CAL_N hypotheses, more (up to CAL_MAX_N) until each bin has CAL_MIN_TESTS tests.
    Returns dict(table = exact 95 % upper limit per bin (earshot.evidence.chance_upper), tests, found, n).
    The rate differs by a factor 0.2 to 9 between recordings (scripts/chance_by_recording.py): a recording
    with many real sweeps matches wrong flight paths more often, so a rate pooled over other recordings does
    not make an honest likelihood ratio. A hypothesis that happens to be the truth can only raise the rate."""
    rng = np.random.default_rng(seed)
    dur = float(sp.t[-1])
    nb = len(ev.CHANCE_EDGES) + 1
    tests, found = np.zeros(nb), np.zeros(nb)
    zf = [[] for _ in range(nb)]
    pr = [s for s in props if len(s.t) > 30]
    n = tries = 0
    while pr and n < CAL_MAX_N and tries < 50 * CAL_MAX_N and (n < CAL_N or tests.min() < CAL_MIN_TESTS):
        tries += 1
        s = pr[rng.integers(len(pr))]
        i = rng.integers(len(s.t))
        rr, th = rng.uniform(200.0, 1500.0), rng.uniform(0.0, 2 * np.pi)
        O = np.array([s.xyz[i, 0] + rr * np.cos(th), s.xyz[i, 1] + rr * np.sin(th), 1.5])
        start = s.t[i] - rng.uniform(100.0, max(dur - 100.0, 101.0))
        if not (t_from <= start <= t_to):
            continue
        n += 1
        for e in prop_tests(sp, logpow, near(props, O, PROP_R), O, start)[0]:
            b = int(ev.chance_bin(e[2]))
            tests[b] += len(e[5])
            found[b] += int((e[5] > Z_FOUND).sum())
            if e[1] > Z_FOUND:
                zf[b].append(float(e[1]))
    return dict(table=[float(v) for v in ev.chance_upper(tests, found)], tests=[int(v) for v in tests],
                found=[int(v) for v in found], n=n, z_found=[sorted(v) for v in zf])


def full_score(sp, logpow, ld, props, jets, O, start, bases=None, exclusive_s=20.0, p_chance=None):
    """Log likelihood ratio of the audio for (O, start) against audio unrelated to the traffic: per-aircraft
    found / not-found ratios for props within PROP_R, averaged over the law of timing errors (fitted p_heard;
    chance rate of one test `p_chance`: the recording's own table from calibrate_chance, or the pooled one if
    None; earshot.evidence.prop_llr_each), plus the point-process ratio of the loudness peaks for jets
    (earshot.evidence). Every term is an honest likelihood ratio (mean at most 1 under the null), which the
    union-bound verdict needs.
    One sound per aircraft (prop_evidence): of found flights heard within `exclusive_s` of each other only the
    strongest keeps the credit, the others are left out."""
    tested, bases = prop_tests(sp, logpow, props, O, start, bases)
    llr, credited, shadowed = prop_evidence(tested, p_chance, exclusive_s)
    found = [tested[i][3] for i in sorted(credited)]
    s = float(llr.sum())
    ls, n_jets, explained = jet_score(ld, jets, O, start)
    return s + ls, dict(found=found, missed=len(tested) - len(found) - len(shadowed), shadowed=len(shadowed),
                        jets=f"{explained:.1f}/{n_jets}", loudness=ls), bases


def jet_score(ld, jets, O, start):
    """Point-process loudness evidence (earshot.evidence.jet_llr) for the jets within JET_R of O.
    Returns (llr, number of jets used, expected number of peaks they explain)."""
    dur = float(ld.t[-1])
    h, p = [], []
    for seg in jets:
        d = np.linalg.norm(seg.xyz - O, axis=1)
        k = int(np.argmin(d))
        if d[k] > ev.JET_R:
            continue
        hk = seg.t[k] + d[k] / C - start
        if -5 * ev.TIME_B <= hk <= dur + 5 * ev.TIME_B:
            h.append(hk)
            p.append(float(ev.p_jet(d[k])))
    llr, explained = ev.jet_llr(ld.peaks, dur, h, p)
    return llr, len(h), explained


# Distinct shortlist picks are up to ~3 km / 60 s from the truth (suppression radius), and the score peak is
# narrow (a few hundred m), so greedy coarse-to-fine steps from the pick miss it. Local search is therefore a
# dense grid first (250 m over +-2.25 km, start +-20 s), then fine steps from the best few points.
N_SHORT = 100   # distinct (region, start) candidates fully scored
N_REFINE = 10   # best of those by probe searched locally (~1 min each)
N_PROXY = 5     # plus the best by first-pass rank: the probe (750 m steps) can miss a 250 m peak that the first
#                 pass ranks high (v6 Seattle: true area 4th by first pass, 70th by probe, truth scores 38.7)
# two-stage variant of the dense grid: 500 m coarse points at odd multiples of 250 m (+-250 ... +-2250, so the
# coarse pass covers the full +-2.25 km reach and stays on the 250 m dense lattice), then 250 m around the best
COARSE_HALF, COARSE_STEP, COARSE_DTS, N_COARSE = 2250.0, 500.0, (-10.0, 0.0, 10.0), 6
DENSE_HALF, DENSE_STEP, DENSE_DTS = 2250.0, 250.0, (-20.0, -10.0, 0.0, 10.0, 20.0)
FINE_STEPS = ((250.0, (-5.0, 0.0, 5.0)), (100.0, (-2.0, 0.0, 2.0)))
REFINE_STEPS = FINE_STEPS


def in_window(t, t_lim):
    """Is start t inside the search window? The verdict counts the hypotheses of the window, so the local steps
    must not leave it (they did until v6.2, which did not matter for a 2 h window)."""
    return t_lim is None or (t_lim[0] - 1e-6 <= t <= t_lim[1] + 1e-6)


def refine(sp, logpow, ld, props, jets, center, T0, bases=None, p_chance=None, steps=REFINE_STEPS, t_lim=None):
    """Coarse-to-fine local search around (center, T0): a 3x3 grid at each step size with the given start
    offsets, re-centred on the best point after each step. The spatial baselines (`bases`) are recomputed
    at each step's centre, so they stay local. Returns (score, O, start, details)."""
    best = None
    center = np.asarray(center, float)[:2].copy()
    for i, (step, dts) in enumerate(steps):
        bases = bases if i == 0 else None
        for dx in (-step, 0.0, step):
            for dy in (-step, 0.0, step):
                for d in dts:
                    if d != 0.0 and not in_window(T0 + d, t_lim):
                        continue
                    O = np.array([center[0] + dx, center[1] + dy, 1.5])
                    sc, det, bases = full_score(sp, logpow, ld, props, jets, O, T0 + d, bases=bases, p_chance=p_chance)
                    if best is None or sc > best[0]:
                        best = (sc, O.copy(), T0 + d, det)
        center, T0 = best[1][:2].copy(), best[2]
    # final score with baselines at the chosen point itself
    sc, det, _ = full_score(sp, logpow, ld, props, jets, best[1], best[2], p_chance=p_chance)
    return (sc, best[1], best[2], det)


def near(segs, center, r):
    """Flights whose horizontal track comes within r of center (order kept)."""
    c = np.asarray(center, float)[:2]
    return [s for s in segs if np.linalg.norm(s.xyz[:, :2] - c, axis=1).min() <= r]


def local_search(sp, logpow, ld, props, jets, center, T0, bases=None, p_chance=None, n_seeds=3, t_lim=None):
    """Two-stage coarse-to-fine grid around (center, T0) with the pick's spatial baselines (cheap):
    first a 500 m coarse pass over +-2.25 km with start offsets -10/0/+10 s, then a 250 m pass around the
    best coarse areas across +-20 s, followed by `refine` from the best `n_seeds` points with fresh
    baselines. Returns (score, O, start, details)."""
    # exact pre-filter: a flight farther than (reach + scoring radius) from the region centre can never be
    # scored at any point this search visits (props: 9 km horizontal; jets: ev.JET_R slant for loudness)
    reach = float(np.hypot(DENSE_HALF, DENSE_HALF)) + 1000.0  # grid corner + fine steps (< 500 m)
    props = near(props, center, reach + 9000.0)
    jets = near(jets, center, reach + ev.JET_R)
    if bases is None:
        _, _, bases = full_score(sp, logpow, ld, props, jets, np.r_[center[0], center[1], 1.5], T0, p_chance=p_chance)
    seen = {}

    def eval_pt(dx, dy, d):
        key = (float(dx), float(dy), float(d))
        if d != 0.0 and not in_window(T0 + d, t_lim):
            return -np.inf
        if key not in seen:
            O = np.array([center[0] + dx, center[1] + dy, 1.5])
            sc = full_score(sp, logpow, ld, props, jets, O, T0 + d, bases=bases, p_chance=p_chance)[0]
            seen[key] = (sc, O, T0 + d)
        return seen[key][0]

    # Stage 1: coarse 500 m grid over [-2250, 2250] with start offsets (-10, 0, +10 s)
    offs_c = np.arange(-COARSE_HALF, COARSE_HALF + 1, COARSE_STEP)
    coarse_cells = []
    for cx in offs_c:
        for cy in offs_c:
            best_c = max(eval_pt(cx, cy, d) for d in COARSE_DTS)
            coarse_cells.append((best_c, cx, cy))
    coarse_cells.sort(key=lambda z: -z[0])
    areas = []
    for _, cx, cy in coarse_cells:
        if all(np.hypot(cx - ax, cy - ay) >= COARSE_STEP for ax, ay in areas):
            areas.append((cx, cy))
            if len(areas) >= N_COARSE:
                break

    # Stage 2: 250 m pass around the top coarse areas across all DENSE_DTS (-20..+20 s)
    for rank, (cx, cy) in enumerate(areas):
        rad = 500.0 if rank < 2 else DENSE_STEP
        sub = np.arange(-rad, rad + 1, DENSE_STEP)
        for ox in sub:
            dx = cx + ox
            if abs(dx) > DENSE_HALF:
                continue
            for oy in sub:
                dy = cy + oy
                if abs(dy) > DENSE_HALF:
                    continue
                for d in DENSE_DTS:
                    eval_pt(dx, dy, d)

    pts = sorted(seen.values(), key=lambda z: -z[0])
    seeds = []
    for item in pts:
        if all(np.hypot(*(item[1][:2] - s[1][:2])) >= DENSE_STEP for s in seeds):
            seeds.append(item)
            if len(seeds) >= n_seeds:
                break
    if len(seeds) < n_seeds:
        seeds = pts[:n_seeds]
    fin = [refine(sp, logpow, ld, props, jets, O, t, p_chance=p_chance, t_lim=t_lim) for _, O, t in seeds]
    return max(fin, key=lambda z: z[0])


PROBE_OFFS, PROBE_DTS = (-1500.0, -750.0, 0.0, 750.0, 1500.0), (-10.0, 0.0, 10.0)


def probe(sp, logpow, ld, props, jets, center, T0, bases, p_chance=None, t_lim=None):
    """Best score on a coarse grid (5 x 5 at 750 m, start -10/0/+10 s) around a shortlisted point, with the
    point's own baselines. The score peak is a few hundred metres wide and a shortlist cell centre can be 1-1.5 km
    from the truth, so the centre score alone ranks the true area badly (Wichita: 67th of 100 by centre score,
    first by probe). Used to choose which candidates get the local search."""
    reach = float(np.hypot(PROBE_OFFS[-1], PROBE_OFFS[-1]))
    props, jets = near(props, center, reach + 9000.0), near(jets, center, reach + ev.JET_R)
    best = -np.inf
    for dx in PROBE_OFFS:
        for dy in PROBE_OFFS:
            for d in PROBE_DTS:
                if d != 0.0 and not in_window(T0 + d, t_lim):
                    continue
                O = np.array([center[0] + dx, center[1] + dy, 1.5])
                best = max(best, full_score(sp, logpow, ld, props, jets, O, T0 + d, bases=bases, p_chance=p_chance)[0])
    return best


def distinct_others(results, top):
    """Candidates that are a different answer from `top` (> 2 km or > 60 s away)."""
    return [r for r in results if r is not top and
            (np.hypot((r["lat"] - top["lat"]) * 111e3, (r["lon"] - top["lon"]) * 111e3 * np.cos(np.deg2rad(top["lat"])))
             > 2000 or abs(r["start"] - top["start"]) > 60)]


def final_verdict(results, n_hyp):
    """Union-bound verdict (earshot.verdict.bound_verdict) of the best result, with the best distinct runner-up.
    Also returns the old tail-fit p (v5) for comparison. Returns (label, p, lead, posterior, threshold, p_tail)."""
    results = sorted(results, key=lambda r: -r["score"])
    top = results[0]
    other = distinct_others(results, top)
    runner = max((r["score"] for r in other), default=-np.inf)
    label, p, post, thr = bound_verdict(top["score"], runner, n_hyp)
    same_effort = [r["score"] for r in other if r.get("refined") == top.get("refined")]
    p_tail = verdict(top["score"], same_effort, n_tail=min(20, len(same_effort)))[1]
    return label, p, float(top["score"] - runner), post, thr, p_tail


SEARCH_DEFAULTS = dict(half_km=30.0, grid_m=1000.0, t_step=10.0, n_short=N_SHORT, map="curve", n_refine=N_REFINE,
                       n_proxy=N_PROXY, truth=None, true_start=None, elev=None, no_cache=False, keep_cache=False)


def search(a):
    """Run the whole search and write OUT/tbd.json. `a`: a namespace with spec, loudness (paths of the .npz made
    by earshot.audio / earshot.loudness), day (ADS-B parquet), center (lat, lon), half_km, t_from, t_to (window of
    the recording's start, unix s), dur (recording length, s), out, and the options of SEARCH_DEFAULTS. Stages are
    checkpointed in OUT/.cache (earshot.runtime.StageCache): the same call again resumes. Returns the summary
    (best, verdict, p_value, p_strict, all candidates)."""
    for k, v in SEARCH_DEFAULTS.items():
        if not hasattr(a, k):
            setattr(a, k, v)
    os.makedirs(a.out, exist_ok=True)
    tic = time.time()
    cache = StageCache(a.out, inputs=[a.spec, a.loudness, a.day],
                       parameters={k: v for k, v in vars(a).items() if k not in ("out", "no_cache", "keep_cache")},
                       enabled=not a.no_cache)
    lat0, lon0 = a.center
    ground = cache.run("ground elevation", lambda: float(elevation(lat0, lon0)) if a.elev is None else a.elev)
    sp = Spectrogram.load(a.spec)
    logpow = np.log(np.maximum(sp.W, 1e-3))
    ld = Loudness.load(a.loudness)
    Rmap = cache.run("acoustic map", lambda: curve_map(sp) if a.map == "curve" else slope_map(sp))
    segs = cache.run("prepare flight tracks", lambda: flights(
        load_box(a.day, lat0, lon0, a.half_km, a.t_from - 400, a.t_to + a.dur + 400),
        lat0, lon0, a.half_km, a.t_from - 400, a.t_to + a.dur + 400,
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
    t_lim = (a.t_from, a.t_to)
    proxy = cache.run("shortlist proxy", lambda: shortlist(rows_p, rows_j, starts, Rmap, sp.t, ld.peaks, a.dur, len(grid), map_kind=a.map), key=ground)
    t_proxy = time.time() - tic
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
    # P(z > 4 | wrong place) of one test, by slant range, measured on this recording against this traffic
    # (calibrate_chance): the per-hypothesis rate. The search keeps the rare spots where coincidences pile up;
    # that selection is paid for once, by the number of hypotheses in the verdict.
    cal = cache.run("chance rate of this recording", lambda: calibrate_chance(sp, logpow, props, a.t_from, a.t_to),
                    key=ground)
    pc = np.array(cal["table"])
    print("chance rate of one test by range (upper 95 %): " + "  ".join(
        f"{100 * v:.2f}% ({f}/{n})" for v, f, n in zip(cal["table"], cal["found"], cal["tests"])), flush=True)
    # score every shortlisted candidate once, then refine the best few locally
    first = []
    for i, (c, k) in enumerate(picked):
        O = np.array([grid[c][0], grid[c][1], 1.5])
        sc, det, bases = cache.run(f"score candidate {i + 1}/{len(picked)}",
                                   lambda: full_score(sp, logpow, ld, props, jets, O, starts[k], p_chance=pc),
                                   key=[int(c), int(k), ground])
        first.append((sc, c, k, bases))
    # choose the candidates for the local search by a cheap probe around each, not by the centre score alone
    probes = {}
    for i, (sc, c, k, bases) in enumerate(first):
        probes[(c, k)] = cache.run(f"probe candidate {i + 1}/{len(first)}",
                                   lambda: probe(sp, logpow, ld, props, jets, grid[c], starts[k], bases, p_chance=pc, t_lim=t_lim),
                                   key=[int(c), int(k), ground])
    first.sort(key=lambda z: -probes[(z[1], z[2])])
    # local search: the best by probe, plus the best by first-pass rank (`picked` is in that order)
    to_refine = {(z[1], z[2]) for z in first[:a.n_refine]} | set(picked[:a.n_proxy])
    t_score = time.time() - tic - t_proxy
    print(f"shortlist scored and probed {time.time() - tic:.0f}s; top probes "
          f"{[round(probes[(z[1], z[2])], 1) for z in first[:8]]}", flush=True)
    def search_candidate(rank, sc0, c, k, bases):
        center, T0 = grid[c].copy(), starts[k]
        best = (sc0, np.array([center[0], center[1], 1.5]), T0, None)
        if (c, k) in to_refine:
            best = local_search(sp, logpow, ld, props, jets, center, T0, bases, p_chance=pc, t_lim=t_lim)
        if best[3] is None:
            _, det, _ = full_score(sp, logpow, ld, props, jets, best[1], best[2], bases=bases, p_chance=pc)
            best = (best[0], best[1], best[2], det)
        sc, O, T, det = best
        R = 6371000.0
        row = dict(score=float(sc), proxy=float(proxy[c, k]), probe=float(probes[(c, k)]), refined=(c, k) in to_refine,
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
                        lambda: search_candidate(rank, sc0, c, k, bases), key=[int(c), int(k), ground])
        results.append(row)
        print(json.dumps(row), flush=True)
    results.sort(key=lambda r: -r["score"])
    top = results[0]
    n_hyp = n_hypotheses(a.half_km, a.t_to - a.t_from)
    label, p, gap, post, thr, p_tail = final_verdict(results, n_hyp)
    timings = dict(load_and_proxy=t_proxy, score_and_probe_shortlist=t_score, local_search=time.time() - tic - t_proxy - t_score)
    n_reach = n_reachable(a.half_km, a.t_to - a.t_from)
    summary = dict(best=top, verdict=label, p_value=p, margin=gap, posterior=post, threshold=thr, n_hypotheses=n_hyp,
                   p_strict=float(min(1.0, n_reach * np.exp(-top["score"]))), n_reachable=n_reach,
                   threshold_strict=float(np.log(n_reach) + np.log(20.0)),
                   p_tail_v5=p_tail, p_chance=cal, runtime_s=time.time() - tic,
                   timings=timings,
                   all=results)
    json.dump(summary, open(f"{a.out}/tbd.json", "w"), indent=1)
    if not a.keep_cache:
        cache.clear()
    extra = f"  err {top['err_m']:.0f} m, start err {top['start_err_s']:+.0f} s" if "err_m" in top else ""
    print(f"\nRESULT {top['lat']:.5f}, {top['lon']:.5f}  start {top['start']:.0f}  verdict {label} (p = {p:.3f}, "
          f"lead {gap:.1f}){extra}  [{time.time() - tic:.0f}s]")
    return summary
