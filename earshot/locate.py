"""The score: how well does a recording fit a place and a start time?

For a candidate microphone position O and start, the archived tracks say which aircraft should be heard and when.
- Each propeller aircraft or helicopter in range is tested: is its predicted Doppler curve brighter in the
  spectrogram from O than from 8 positions 1.5 km away (flight_zs)? Found or not found, it contributes a
  likelihood ratio built from measured probabilities (earshot.evidence): how often an aircraft at that range is
  found, how far heard times are from track times, and how often the test fires on a wrong flight in this very
  recording (calibrate_chance).
- Jets contribute through the loudness peaks they explain (jet_score).
full_score sums them: a log likelihood ratio of the audio for (O, start) against audio unrelated to the traffic.
The command line (earshot/cli.py) turns it into a p-value by ranking it against wrong times and places.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np

from . import evidence as ev
from .adsb import blade_pass_range
from .kernel import _m3, brightness, brightness_shifts
from .numba_grid import (
    numba_bright_curve,
    numba_closest_point,
    numba_flight_zs_single,
    numba_min_horiz_dist,
    numba_upsample_track,
)
from .score import predict_curve
from .traffic import Segment

C = 346.0
SD_FLOOR = 0.1  # log-power units; time-shift nulls on real audio had spreads of 0.03-0.2
Z_FOUND = 4.0
# Tonal detector of the score. "legacy": spatial-ring contrast (flight_zs, z > Z_FOUND, likelihoods of
# earshot.evidence fitted on that z). "contrast": local spectral contrast (earshot.contrast) on an 8 kHz log
# spectrogram, props / rotors / jets alike, thresholded per recording and class at wrong moments (5 % false alarm)
# with its own measured detection rates (earshot.contrast.llr); evidence.p_prop / p_chance (ring z scale) are not
# used by it. The ring stays the legacy test (and locate's spatial contrast) only.
DETECTOR = "legacy"
P_CHANCE = ev.P_CHANCE_PROP  # largest P(z > 4 | wrong place) of one test; by range: earshot.evidence.p_chance


def trim(seg, O, half=400.0):
    k, _ = numba_closest_point(seg.xyz, float(O[0]), float(O[1]), float(O[2]))
    m = np.abs(seg.t - seg.t[k]) <= half
    return Segment(seg.hex, seg.type, seg.t[m], seg.xyz[m], seg.src, seg.source)


def _curve(sp, seg, O, start):
    """The flight's predicted curve on the frames it can reach: (recording times, log Doppler ratio, slant range).
    Same values as predict_curve on the whole recording, without the frames where it is undefined."""
    dt = sp.t[1] - sp.t[0]
    late = float(np.linalg.norm(seg.xyz - O, axis=1).max()) / C  # longest travel time of the sound
    i0 = max(0, int((seg.t[0] - start - sp.t[0]) / dt) - 2)
    i1 = min(len(sp.t), int((seg.t[-1] + late - start - sp.t[0]) / dt) + 3)
    t = sp.t[i0:max(i0, i1)]
    if len(t) == 0:
        return t, t, t
    lr, r = predict_curve(seg, O, start, t, c=C)
    return t, lr, r


def _bright(sp, logpow, seg, O, start, f0, r_max=9000.0):
    """Brightness along the audible part (slant range < max(1.5 km, 2 x CPA)) of a predicted curve."""
    t, lr, r = _curve(sp, seg, O, start)
    if not np.isfinite(r).any():
        return np.nan, np.inf
    rmin = float(np.nanmin(r))
    m = np.isfinite(lr) & (r < min(r_max, max(1500.0, 2.0 * rmin)))
    return (brightness(logpow, sp, t[m], lr[m], f0) if m.sum() >= 20 else np.nan), rmin


def ring_base(sp, logpow, seg, O, start, ring=1500.0):
    """What the same flight, same start, looks like from 8 positions `ring` m away: (mean, sd, f0 grid)."""
    rng = blade_pass_range(seg.type)
    f0 = np.arange(rng[0] * 0.85, rng[1] * 1.15, 0.5) if rng else np.arange(50.0, 300.0, 0.5)
    vals = [_bright(sp, logpow, seg, O + [ring * np.cos(a), ring * np.sin(a), 0.0], start, f0)[0]
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    vals = [v for v in vals if np.isfinite(v)]
    # spread floor: for very close passes the 8 ring views see almost nothing and agree closely, which would
    # make any brightness at O look significant
    return (np.mean(vals), max(np.std(vals), SD_FLOOR), f0) if len(vals) >= 6 else (np.nan, np.nan, f0)


def flight_z(sp, logpow, seg, O, start, base=None, ring=1500.0):
    """Spatial contrast of a flight's curve: brightness at O against the same flight seen from the ring (the
    question localization asks: does this geometry fit better than nearby ones?)."""
    if base is None:
        base = ring_base(sp, logpow, seg, O, start, ring)
    b, rmin = _bright(sp, logpow, seg, O, start, base[2])
    return (b - base[0]) / base[1], rmin, base


def flight_zs(sp, logpow, seg, O, start, base=None, shifts=None):
    """flight_z at each timing shift in `shifts` (default ev.SLACK_SHIFTS), against the ring of the predicted
    time, all shifts in one pass. Returns (z per shift, slant range, base)."""
    shifts = ev.SLACK_SHIFTS if shifts is None else np.asarray(shifts, float)
    sp_dt = float(sp.t[1] - sp.t[0])
    shifts_frames = np.round(shifts / sp_dt).astype(np.int64)
    m3 = _m3(logpow)
    te, S = numba_upsample_track(seg.t, seg.xyz, 0.5)
    O_arr = np.asarray(O, dtype=np.float64)
    sp_t0, sp_t_last, sp_nt = float(sp.t[0]), float(sp.t[-1]), len(sp.t)
    f_first, df = float(sp.f[0]), float(sp.f[1] - sp.f[0])

    if base is None:
        rng = blade_pass_range(seg.type)
        f0 = np.arange(rng[0] * 0.85, rng[1] * 1.15, 0.5) if rng else np.arange(50.0, 300.0, 0.5)
        zs, rmin, mean_r, sd_r = numba_flight_zs_single(
            S, te, O_arr, float(start), sp_t0, sp_t_last, sp_dt, sp_nt,
            m3, f0, f_first, df, shifts_frames, C, 1500.0, SD_FLOOR, 2,
        )
        return zs, float(rmin), (float(mean_r), float(sd_r), f0)

    b_O, rmin = numba_bright_curve(
        S, te, O_arr, float(start), sp_t0, sp_t_last, sp_dt, sp_nt,
        m3, np.asarray(base[2], dtype=np.float64), f_first, df, shifts_frames, C, 9000.0, 2,
    )
    if not np.isfinite(base[0]):
        return np.full(len(shifts), np.nan), float(rmin), base
    zs = np.where(np.isfinite(b_O), (b_O - base[0]) / base[1], np.nan)
    return zs, float(rmin), base


def p_heard(r):
    """P(spatial z > Z_FOUND | right place) by slant range, fitted (earshot.evidence.p_prop)."""
    return ev.p_prop(r)


PROP_P_MIN = 0.03
PROP_R = float(min(9000.0, next((r for r in np.arange(500.0, 9001.0, 50.0) if ev.p_prop(r) < PROP_P_MIN), 9000.0)))
PROP_R = float(ev.P["prop"].get("r_max", PROP_R))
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
    aircraft heard within 20 s.) An entry with 7 fields (prop_tests) ends with z per shift and the height above
    the recorder at closest approach; a shorter one ends with z per shift. Returns (llr per aircraft, credited indices, shadowed indices)."""
    credited = set()
    for i in sorted(range(len(tested)), key=lambda i: -tested[i][1]):
        if tested[i][1] > Z_FOUND and all(abs(tested[i][0] - tested[j][0]) > exclusive_s for j in credited):
            credited.add(i)
    shadowed = {i for i, e in enumerate(tested) if e[1] > Z_FOUND and i not in credited}
    if not tested:
        return np.zeros(0), credited, shadowed
    full = all(len(e) >= 7 for e in tested)
    zs = [e[5] if full else e[-1] for e in tested]
    alt = np.array([e[6] for e in tested], float) if full else None
    llr = ev.prop_llr_each(np.array([z > Z_FOUND for z in zs]), np.array([e[2] for e in tested]), p_chance, alt)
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
    (heard time, best z, slant range, label, aircraft, z per shift, height above the recorder at closest approach,
    m, as scripts/real_flybys.py records it)."""
    bases = {} if bases is None else bases
    dur = float(sp.t[-1])
    ox, oy, oz = float(O[0]), float(O[1]), float(O[2])
    t_lo = start + EDGE_S - PROP_R / C
    t_hi = start + dur - EDGE_S
    tested = []
    for seg in props:
        # flights the test can hardly hear (P(found) < PROP_P_MIN) are left out: their likelihood ratio is ~1
        # either way, and leaving a factor out (by geometry, not by what the audio shows) keeps the product an
        # honest likelihood ratio. Same for closest approaches heard outside the recording (EDGE_S).
        if seg.t[-1] < t_lo or seg.t[0] > t_hi:
            continue
        k0, dmin = numba_closest_point(seg.xyz, ox, oy, oz)
        if dmin > PROP_R or not (EDGE_S <= seg.t[k0] + dmin / C - start <= dur - EDGE_S):
            continue
        m = np.abs(seg.t - seg.t[k0]) <= 400.0
        tseg = Segment(seg.hex, seg.type, seg.t[m], seg.xyz[m], seg.src, seg.source)
        if len(tseg.t) < 3:
            continue
        key = (seg.hex, float(seg.t[0]))  # per track piece: pieces of one aircraft fly different paths
        zs, r, bases[key] = flight_zs(sp, logpow, tseg, O, start, bases.get(key))
        if not np.isfinite(zs).any():
            continue
        zs = np.where(np.isfinite(zs), zs, -np.inf)
        z, d = float(zs.max()), float(ev.SLACK_SHIFTS[int(np.argmax(zs))])
        tested.append((seg.t[k0] + r / C - start, z, r, f"{seg.type}:{seg.hex}@{r:.0f}m z{z:.1f}{d:+.0f}s",
                       seg.source or seg.hex, zs, float(seg.xyz[k0, 2])))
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
    if not pr:
        return dict(table=[float(v) for v in ev.chance_upper(tests, found)], tests=[int(v) for v in tests],
                    found=[int(v) for v in found], n=0, z_found=[sorted(v) for v in zf])

    _m3(logpow)  # pre-warm shared max3 buffer before multi-threading

    def _eval_one(hyp):
        O, start = hyp
        return prop_tests(sp, logpow, near(props, O, PROP_R), O, start)[0]

    n = tries = 0
    max_workers = min(os.cpu_count() or 4, 8)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        while n < CAL_MAX_N and tries < 50 * CAL_MAX_N and (n < CAL_N or tests.min() < CAL_MIN_TESTS):
            target = (CAL_N - n) if n < CAL_N else min(64, CAL_MAX_N - n)
            batch = []
            while len(batch) < target and tries < 50 * CAL_MAX_N:
                tries += 1
                s = pr[rng.integers(len(pr))]
                i = rng.integers(len(s.t))
                rr, th = rng.uniform(200.0, 1500.0), rng.uniform(0.0, 2 * np.pi)
                O = np.array([s.xyz[i, 0] + rr * np.cos(th), s.xyz[i, 1] + rr * np.sin(th), 1.5])
                start = s.t[i] - rng.uniform(100.0, max(dur - 100.0, 101.0))
                if not (t_from <= start <= t_to):
                    continue
                batch.append((O, start))
            if not batch:
                break
            for tested in pool.map(_eval_one, batch):
                n += 1
                for e in tested:
                    b = int(ev.chance_bin(e[2]))
                    tests[b] += len(e[5])
                    found[b] += int((e[5] > Z_FOUND).sum())
                    if e[1] > Z_FOUND:
                        zf[b].append(float(e[1]))
                if n >= CAL_N and tests.min() >= CAL_MIN_TESTS:
                    break
    return dict(table=[float(v) for v in ev.chance_upper(tests, found)], tests=[int(v) for v in tests],
                found=[int(v) for v in found], n=n, z_found=[sorted(v) for v in zf])


def full_score(sp, logpow, ld, props, jets, O, start, bases=None, exclusive_s=20.0, p_chance=None, detector=None,
               csp=None, cthr=None):
    """Log likelihood ratio of the audio for (O, start) against audio unrelated to the traffic: per-aircraft
    found / not-found ratios for props within PROP_R, averaged over the law of timing errors (fitted p_heard;
    chance rate of one test `p_chance`: the recording's own table from calibrate_chance, or the pooled one if
    None; earshot.evidence.prop_llr_each), plus the point-process ratio of the loudness peaks for jets
    (earshot.evidence). Every term is an honest likelihood ratio (mean at most 1 under the null).
    One sound per aircraft (prop_evidence): of found flights heard within `exclusive_s` of each other only the
    strongest keeps the credit, the others are left out.
    detector (default DETECTOR) = "contrast": the tonal term is earshot.contrast.score over the close low passes
    of props and jets on `csp` (earshot.contrast.Spec of the same recording) with thresholds `cthr` {class: z}."""
    if (detector or DETECTOR) == "contrast":
        from . import contrast as ct
        tested = ct.tests(csp, list(props) + list(jets), O, start)
        s = ct.score(tested, cthr or {})
        ls, n_jets, explained = jet_score(ld, jets, O, start)
        found = [f"{e['seg'].type}:{e['seg'].hex} z{e['z']:.1f}" for e in tested if e["z"] > (cthr or {}).get(e["cls"], np.inf)]
        return s + ls, dict(found=found, missed=len(tested) - len(found), shadowed=0, jets=f"{explained:.1f}/{n_jets}",
                            loudness=ls), bases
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
    ox, oy, oz = float(O[0]), float(O[1]), float(O[2])
    t_lo = start - 5 * ev.TIME_B - ev.JET_R / C
    t_hi = start + dur + 5 * ev.TIME_B
    h, p = [], []
    for seg in jets:
        if seg.t[-1] < t_lo or seg.t[0] > t_hi:
            continue
        k, dmin = numba_closest_point(seg.xyz, ox, oy, oz)
        if dmin > ev.JET_R:
            continue
        hk = seg.t[k] + dmin / C - start
        if -5 * ev.TIME_B <= hk <= dur + 5 * ev.TIME_B:
            h.append(hk)
            p.append(float(ev.p_jet(dmin)))
    llr, explained = ev.jet_llr(ld.peaks, dur, h, p)
    return llr, len(h), explained


def near(segs, center, r):
    """Flights whose horizontal track comes within r of center (order kept)."""
    cx, cy = float(center[0]), float(center[1])
    return [s for s in segs if numba_min_horiz_dist(s.xyz, cx, cy) <= r]

