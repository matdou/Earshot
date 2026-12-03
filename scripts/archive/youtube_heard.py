"""More close passes heard on the nyc20 batch (scripts/youtube_eval.py --batch nyc20), always against the +-2 h nulls.

Three changes, each measured on its own and together (before / after):
  clock     each hour's clock is the best of the full-score clock scan (clock_scan.npy, at the old estimate) within
            +-5 min of the stated start, summed over the OTHER hours of the stream (leave one hour out); the nulls get
            the same search within +-5 min of -2 h and +2 h.
  position  a 13 x 13 grid over +-2 km around the old estimate; every detector is run at every grid point. The point
            is chosen on half of the streams (even / odd by start date) by the heard-above-chance count of
            "any detector" (heard at the true clock minus passes x null rate) and evaluated on the other half.
  detector  tonal_hi: the tonal test (earshot.locate.flight_zs, spatial contrast against a 1.5 km ring) on a
            50-1900 Hz spectrogram (4 kHz, 1 Hz bins) with source frequencies 60-800 Hz (was 250-800 Hz; main-rotor
            harmonics, tail-rotor and gearbox lines, and the 80-250 Hz Doppler lines seen in the spectrograms of the helicopters passing within 500 m);
            tonal_lo: the usual tonal test (40-450 Hz). Thresholds of both: the 95th percentile of z over the same
            passes' curves placed at wrong moments (clock +-15..55 min), i.e. a 5 % false-alarm rate at a random
            moment, per stream. loud_mid: the broadband test of youtube_eval rotor (200-1000 Hz rise, threshold at 5 %
            of random frames). "before": tonal z > 4 and loud_mid at the stated clock and the old estimate.

Steps (resumable; caches data/youtube/eval_nyc20/<id>/h<k>/heard.npz; nothing written to results/ is a coordinate):
  tests   per stream and hour: audio -> two spectrograms (in memory only), tests at the grid x {true, -2 h, +2 h}
          (leave-one-hour-out clocks), at the old estimate also the stated clocks and 8 wrong-moment clocks
  fit     cross-fitted position, before / after table -> results/youtube_nyc20/heard_before_after.json, heard_map.csv
          (contrast per grid offset and half), and the fitted position in data/youtube/cams.json (key
          nyc_spuyten_duyvil_fit; never in git)

Usage: python -I scripts/youtube_heard.py tests [--ids a,b] [--procs 4] | fit
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import youtube_eval as Y  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot import rotor  # noqa: E402
from earshot.audio import spectrogram  # noqa: E402
from earshot.config import AudioConfig  # noqa: E402

HALF, NG = 2000.0, 13
GRID = np.array([(x, y) for y in np.linspace(-HALF, HALF, NG) for x in np.linspace(-HALF, HALF, NG)])
CENTRE = int(np.argmin(np.hypot(*GRID.T)))
CFG_HI = AudioConfig(target_fs=4000, win_s=1.024, hop_s=0.5, fmin=50.0, fmax=1900.0)
# 60-800 Hz: close helicopters' Doppler lines also sit at 80-250 Hz (S76, A139, B429, R44, H60 on the nyc20 streams)
F0_HI = np.arange(60.0, 800.0, 1.0)
# the earlier band (250-800 Hz on a 250-1900 Hz spectrogram), kept for before / after comparisons
CFG_HI_OLD = AudioConfig(target_fs=4000, win_s=1.024, hop_s=0.5, fmin=250.0, fmax=1900.0)
F0_HI_OLD = np.arange(250.0, 800.0, 1.0)
CAL = (-3300.0, -2400.0, -1500.0, -900.0, 900.0, 1500.0, 2400.0, 3300.0)
EDGE = 10.0
OUT = Y.ROOT / "results/youtube_nyc20"


def loho_clocks(vid, k):
    """Leave-one-hour-out clocks of hour k: best of the full-score scan over the other hours within +-CLOCK_W of 0,
    -2 h, +2 h."""
    S = np.load(Y.WORK / vid / "clock_scan.npy")
    cs = np.arange(-Y.SCAN_W, Y.SCAN_W + 1, Y.STEP)
    tot = S.sum(1) - (S[:, k] if S.shape[1] > 1 else 0.0)
    out = {}
    for name, c0 in (("true", 0.0), ("m2h", -Y.SHIFT), ("p2h", Y.SHIFT)):
        m = np.abs(cs - c0) <= Y.CLOCK_W + 1e-6
        out[name] = float(cs[m][int(np.argmax(tot[m]))])
    return out


def base_hi(sp, lp, seg, O, start, ring=1500.0, f0=None):
    f0 = F0_HI if f0 is None else f0
    vals = [L._bright(sp, lp, seg, O + [ring * np.cos(a), ring * np.sin(a), 0.0], start, f0)[0]
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    vals = [v for v in vals if np.isfinite(v)]
    return (np.mean(vals), max(np.std(vals), L.SD_FLOOR), f0) if len(vals) >= 6 else (np.nan, np.nan, f0)


def candidates(segs, t0, dur, clock):
    a, b = t0 + clock - 600.0, t0 + clock + dur + 600.0
    return [s for s in segs if s.t[-1] >= a and s.t[0] <= b]


def passes_at(segs, O, start, dur):
    """Closest piece per aircraft with closest approach <= 3 km of O heard inside the hour: (seg, cpa, alt, slant, th)."""
    best = {}
    for seg in segs:
        h = np.hypot(*(seg.xyz[:, :2] - O[:2]).T)
        i = int(np.argmin(h))
        if h[i] > Y.CLOSE_M:
            continue
        sl = float(np.hypot(h[i], seg.xyz[i, 2] - 1.5))
        th = float(seg.t[i] + sl / L.C - start)
        if not (EDGE <= th <= dur - EDGE):
            continue
        if seg.hex not in best or h[i] < best[seg.hex][1]:
            best[seg.hex] = (seg, float(h[i]), float(seg.xyz[i, 2]), sl, th)
    return list(best.values())


def ztest(sp, lp, seg, O, start, hi, f0=None):
    tseg = L.trim(seg, O)
    if len(tseg.t) < 3:
        return np.nan
    base = base_hi(sp, lp, tseg, O, start, f0=f0) if hi else None
    zs = L.flight_zs(sp, lp, tseg, O, start, base)[0]
    return float(np.nanmax(zs)) if np.isfinite(zs).any() else np.nan


def hour_jobs(vid, k, clocks):
    """(tag, grid index, clock) of every test of hour k."""
    jobs = [(f"loho_{n}", g, c) for n, c in clocks.items() for g in range(len(GRID))]
    jobs += [(f"stated_{n}", CENTRE, c) for n, c in (("true", 0.0), ("m2h", -Y.SHIFT), ("p2h", Y.SHIFT))]
    jobs += [(f"cal{int(r)}", CENTRE, clocks["true"] + r) for r in CAL]
    return jobs


def tests_hour(vid, k, E):
    f = Y.hour_dir(vid, k) / "heard.npz"
    if f.exists():
        return
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(k * Y.PIECE), "-t", str(Y.PIECE), "-i", str(Y.AUDIO / f"{vid}.opus"),
           "-ac", "1", "-ar", "8000", "-f", "f32le", "-"]
    x8 = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).astype(np.float64)
    from scipy.signal import resample_poly
    t0 = Y.P["t_start"] + k * Y.PIECE
    # P["jets"] also holds helicopters whose type code matches the jet pattern (A139, A169, ...): class by ICAO type
    segs = [s for s in Y.P["props"] + Y.P["jets"] if Y.cls_of(s.type) != "jet"]
    clocks = loho_clocks(vid, k)
    jobs = hour_jobs(vid, k, clocks)
    rows = {}
    for band in ("lo", "hi"):  # one spectrogram at a time (the kernel caches one)
        if band == "lo":
            sp = spectrogram(resample_poly(x8, 2000, 8000).astype(np.float32), AudioConfig())
        else:
            sp = spectrogram(resample_poly(x8, 4000, 8000).astype(np.float32), CFG_HI)
        lp = np.log(np.maximum(sp.W, 1e-3))
        dur = float(sp.t[-1])
        cand = {}
        for tag, g, c in jobs:
            if c not in cand:
                cand[c] = candidates(segs, t0, dur, c)
            O = np.array([GRID[g][0], GRID[g][1], 1.5])
            start = t0 + c
            for seg, h, alt, sl, th in passes_at(cand[c], O, start, dur):
                key = (tag, g, seg.hex)
                if key not in rows:
                    i = int(np.clip((k * Y.PIECE + th) / rotor.HOP, 0, len(E["loud_mid"]) - 1))
                    rows[key] = dict(tag=tag, g=g, clock=c, hex=seg.hex, type=seg.type, cls=Y.cls_of(seg.type), cpa=h, alt=alt,
                                     slant=sl, th=th, E_mid=float(E["loud_mid"][i]), E_lo=float(E["loud_lo"][i]))
                rows[key][f"z_{band}"] = ztest(sp, lp, seg, O, start, band == "hi")
        del sp, lp
    d = pd.DataFrame(list(rows.values()))
    np.savez_compressed(f, **{c: d[c].to_numpy() for c in d.columns} if len(d) else {"empty": np.zeros(0)})
    print(vid, "hour", k, len(d), "tests", flush=True)


def tests_stream(vid):
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    E, _ = Y.rotor_timeline(vid)
    for k in range(Y.n_hours(vid)):
        tests_hour(vid, k, E)
    return vid


def cmd_tests(a):
    ids = [v for v in Y.KEEP if (not a.ids or v in a.ids) and (Y.WORK / v / "clock_scan.npy").exists()]
    with mp.get_context("fork").Pool(a.procs) as pool:
        for vid in pool.imap_unordered(tests_stream, ids):
            print(vid, "done", flush=True)


# ---------------------------------------------------------------- fit
def load_all():
    parts = []
    for i, vid in enumerate(sorted(Y.KEEP, key=lambda v: Y.starts()[v][0])):
        thr = json.load(open(Y.WORK / vid / "rotor_result.json"))["thr"]
        for k in range(Y.n_hours(vid)):
            f = Y.hour_dir(vid, k) / "heard.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            if "empty" in z:
                continue
            d = pd.DataFrame({c: z[c] for c in z.files})
            d["vid"], d["hour"], d["half"] = vid, k, i % 2
            d["thr_mid"] = thr["loud_mid"]
            parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    D["low"] = D.alt <= Y.LOW_M
    # wrong-moment thresholds of the two tonal tests, per stream (pooled if a stream has < 30 such tests)
    cal = D[D.tag.str.startswith("cal")]
    for band in ("lo", "hi"):
        pooled = float(np.nanpercentile(cal[f"z_{band}"], 95))
        thr = {v: (float(np.nanpercentile(g[f"z_{band}"], 95)) if g[f"z_{band}"].notna().sum() >= 30 else pooled)
               for v, g in cal.groupby("vid")}
        D[f"thr_{band}"] = D.vid.map(thr).fillna(pooled)
    D["tonal_lo4"] = D.z_lo > L.Z_FOUND
    D["tonal_lo"] = D.z_lo > D.thr_lo
    D["tonal_hi"] = D.z_hi > D.thr_hi
    D["loud_mid"] = D.E_mid >= D.thr_mid
    D["before_any"] = D.tonal_lo4 | D.loud_mid
    D["after_any"] = D.tonal_lo | D.tonal_hi | D.loud_mid
    D["tonal_any"] = D.tonal_lo | D.tonal_hi
    return D


DETS = ("tonal_lo4", "tonal_lo", "tonal_hi", "loud_mid", "tonal_any", "before_any", "after_any")
GROUPS = (("props", "prop"), ("helicopters", "rotor"), ("all_low", None))


def rates(D, true_tag, null_tags, det, cls=None):
    m = D.low & ((D.cls == cls) if cls else True)
    t, n = D[m & (D.tag == true_tag)], D[m & D.tag.isin(null_tags)]
    ht, hn = int(t[det].sum()), int(n[det].sum())
    nr = hn / len(n) if len(n) else np.nan
    return dict(passes=len(t), heard=ht, null=f"{hn}/{len(n)}", rate=round(ht / max(1, len(t)), 3), null_rate=round(nr, 3),
                above_chance=round(ht - len(t) * nr, 1))


def contrast_map(D, det="after_any"):
    m = D.low & D.tag.str.startswith("loho")
    t = D[m & (D.tag == "loho_true")].groupby("g")[det].agg(["sum", "size"])
    n = D[m & (D.tag != "loho_true")].groupby("g")[det].agg(["sum", "size"])
    j = t.join(n, lsuffix="_t", rsuffix="_n", how="outer").fillna(0)
    return (j["sum_t"] - j["size_t"] * j["sum_n"] / j["size_n"].clip(lower=1)).reindex(range(len(GRID))).fillna(-1e9)


def cmd_fit(a):
    Y.configure("nyc20")
    D = load_all()
    res = dict(rule=__doc__.split("Steps")[0].strip(), streams=int(D.vid.nunique()), hours=int(D.groupby("vid").hour.nunique().sum()),
               thresholds=dict(tonal_lo_median=round(float(D.groupby("vid").thr_lo.first().median()), 2),
                               tonal_hi_median=round(float(D.groupby("vid").thr_hi.first().median()), 2)))
    fits, maps = {}, []
    for h in (0, 1):
        cm = contrast_map(D[D.half == h])
        g = int(np.argmax(cm.values))
        fits[h] = g
        maps.append(pd.DataFrame(dict(half=h, dx_m=GRID[:, 0].round(), dy_m=GRID[:, 1].round(), contrast=cm.values.round(1))))
    res["position_fit"] = {f"half{h}": dict(dx_m=round(float(GRID[g][0])), dy_m=round(float(GRID[g][1])),
                                            shift_m=round(float(np.hypot(*GRID[g])))) for h, g in fits.items()}
    # evaluation on the held-out half: each half at the position fitted on the other one
    out = {}
    for name, sel, true_tag, nulls, det_of in (
            ("before: stated clock, old estimate, tonal z>4 / loud_mid", "centre", "stated_true", ("stated_m2h", "stated_p2h"), None),
            ("clock: leave-one-hour-out clock, old estimate", "centre", "loho_true", ("loho_m2h", "loho_p2h"), None),
            ("clock + position (fitted on the other half)", "fit", "loho_true", ("loho_m2h", "loho_p2h"), None)):
        x = {}
        for det in DETS:
            y = {}
            for gname, cls in GROUPS:
                acc = []
                for h in (0, 1):
                    g = CENTRE if sel == "centre" else fits[1 - h]
                    acc.append(D[(D.half == h) & (D.g == g)])
                y[gname] = rates(pd.concat(acc), true_tag, nulls, det, cls)
            x[det] = y
        out[name] = x
    res["held_out"] = out
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "heard_before_after.json", "w"), indent=1, default=float)
    pd.concat(maps).to_csv(OUT / "heard_map.csv", index=False)
    # the fitted position (both halves together) goes to cams.json only
    g_all = int(np.argmax(contrast_map(D).values))
    cams = json.load(open(Y.CAMS))
    c = cams["nyc_spuyten_duyvil"]
    dx, dy = GRID[g_all]
    cams["nyc_spuyten_duyvil_fit"] = dict(lat=round(c["lat"] + dy / 111320.0, 5),
                                          lon=round(c["lon"] + dx / (111320.0 * np.cos(np.radians(c["lat"]))), 5),
                                          radius_km=0.5, basis="scripts/youtube_heard.py fit: grid point with the most close passes "
                                                                "heard above the +-2 h null, all 20 streams (333 m grid)")
    json.dump(cams, open(Y.CAMS, "w"), indent=1)
    res["position_fit"]["all"] = dict(dx_m=round(float(dx)), dy_m=round(float(dy)), shift_m=round(float(np.hypot(dx, dy))))
    json.dump(res, open(OUT / "heard_before_after.json", "w"), indent=1, default=float)
    for name, x in out.items():
        print(name)
        for det in DETS:
            print(f"  {det:11s}", "  ".join(f"{g}: {v['heard']}/{v['passes']} ({v['rate']:.3f}, null {v['null_rate']:.3f}, +{v['above_chance']})"
                                             for g, v in x[det].items()))
    print(json.dumps(res["position_fit"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tests", "fit"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    a.ids = [x for x in a.ids.split(",") if x]
    Y.configure("nyc20")
    dict(tests=cmd_tests, fit=cmd_fit)[a.cmd](a)


if __name__ == "__main__":
    main()
