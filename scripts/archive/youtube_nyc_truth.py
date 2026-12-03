"""The nyc20 camera against its true position (user-identified, data/youtube/cams.json key nyc_spuyten_duyvil_truth,
~20-30 m): heard rates there, and how well the audio alone finds it.

All positions are offsets (m) from the old first guess (cams.json nyc_spuyten_duyvil); results/ only ever holds
offsets and errors in metres, never a coordinate.

  tests   per stream and hour (audio decoded in memory, never written): the youtube_heard tests (tonal_lo, tonal_hi,
          loud_mid) of every close pass (<= 3 km) at the leave-one-hour-out clock and its +-2 h nulls
          (youtube_heard.loho_clocks), and the repo locate statistic (earshot.locate.full_score, 40-450 Hz, the stream's
          own chance table) at the leave-one-hour-out clock and +2 h, on
            stage 1: a 200 m grid over +-1.5 km around the OLD first guess (truth not used to place anything), plus the
                     three named points (old guess, acoustic fit nyc_spuyten_duyvil_fit, truth) also at the stated
                     clocks and 8 wrong-moment clocks (thresholds: those at the old guess, as youtube_heard);
            stage 2: 50 m grids over +-150 m around each stage-1 maximum (refine: per statistic, even / odd / all).
          Cache: data/youtube/eval_nyc20/<id>/h<k>/truth{1,2}.npz
  refine  stage-1 maxima -> data/youtube/eval_nyc20/truth_refine.json (offsets)
  fit     heard tables at the three points (results/youtube_nyc20/truth_heard.json); localisation error to truth of
          the heard-vs-null contrast maximum and the summed full_score maximum, fitted on even / odd streams (by start
          date) and all 20, with the clock at +-2 h (null), and per stream (truth_locate.json, truth_locate_streams.csv)

Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_truth.py tests [--ids a,b] [--procs 4] | fit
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
import youtube_heard as H  # noqa: E402
from earshot import rotor  # noqa: E402
from earshot.audio import spectrogram  # noqa: E402
from earshot.config import AudioConfig  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402

BOX, COARSE, FINE, REFINE = 1500.0, 200.0, 50.0, 150.0
OUT = Y.ROOT / "results/youtube_nyc20"
NAMES = ("old", "fit", "truth")
REFINE_F = lambda: Y.WORK / "truth_refine.json"  # stage-2 centres (offsets only; chosen from stage-1 maxima, not from truth)


def offset(key):
    """Offset (m east, m north) of cams.json[key] from the old first guess."""
    cams = json.load(open(Y.CAMS))
    c0, c = cams["nyc_spuyten_duyvil"], cams[key]
    return np.array([(c["lon"] - c0["lon"]) * 111320.0 * np.cos(np.radians(c0["lat"])), (c["lat"] - c0["lat"]) * 111320.0])


def grid(step, half=BOX, centre=(0.0, 0.0)):
    xs = np.arange(-half, half + 1e-6, step)
    return np.array([(centre[0] + x, centre[1] + y) for y in xs for x in xs])


def named():
    return np.array([[0.0, 0.0], offset("nyc_spuyten_duyvil_fit"), offset("nyc_spuyten_duyvil_truth")])


def stage_points(stage):
    """(heard points, full_score points) of a stage. 1: coarse grid over the box; 2: FINE grids of +-REFINE around
    the stage-1 maxima (REFINE_F), heard and full_score each around their own."""
    if stage == 1:
        return grid(COARSE), grid(COARSE)
    R = json.load(open(REFINE_F()))
    u = lambda cs: np.unique(np.round(np.vstack([grid(FINE, REFINE, c) for c in cs]), 1), axis=0)
    return u(R["heard"]), u(R["full_score"])


def decode(vid, k):
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(k * Y.PIECE), "-t", str(Y.PIECE), "-i", str(Y.AUDIO / f"{vid}.opus"),
           "-ac", "1", "-ar", "8000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).astype(np.float64)


def tests_hour(vid, k, E, stage):
    f = Y.hour_dir(vid, k) / f"truth{stage}.npz"
    if f.exists():
        return
    from scipy.signal import resample_poly
    HP, LP = stage_points(stage)
    x8 = decode(vid, k)
    t0 = Y.P["t_start"] + k * Y.PIECE
    segs = [s for s in Y.P["props"] + Y.P["jets"] if Y.cls_of(s.type) != "jet"]
    clocks = H.loho_clocks(vid, k)
    jobs = [(f"loho_{n}", p, c) for n, c in clocks.items() for p in HP]
    if stage == 1:
        for p in named():
            jobs += [(f"named_loho_{n}", p, c) for n, c in clocks.items()]
            jobs += [(f"named_stated_{n}", p, c) for n, c in (("true", 0.0), ("m2h", -Y.SHIFT), ("p2h", Y.SHIFT))]
            jobs += [(f"cal{int(r)}", p, clocks["true"] + r) for r in H.CAL]
    rows = {}
    locmap = np.full((2, len(LP)), np.nan)
    for band in ("lo", "hi"):
        if band == "lo":
            sp = spectrogram(resample_poly(x8, 2000, 8000).astype(np.float32), AudioConfig())
        else:
            sp = spectrogram(resample_poly(x8, 4000, 8000).astype(np.float32), H.CFG_HI)
        lp = np.log(np.maximum(sp.W, 1e-3))
        dur = float(sp.t[-1])
        cand = {}
        for tag, p, c in jobs:
            if c not in cand:
                cand[c] = H.candidates(segs, t0, dur, c)
            O = np.array([p[0], p[1], 1.5])
            for seg, h, alt, sl, th in H.passes_at(cand[c], O, t0 + c, dur):
                key = (tag, round(p[0], 1), round(p[1], 1), seg.hex)
                if key not in rows:
                    i = int(np.clip((k * Y.PIECE + th) / rotor.HOP, 0, len(E["loud_mid"]) - 1))
                    rows[key] = dict(tag=tag, x=key[1], y=key[2], hex=seg.hex, cls=Y.cls_of(seg.type), alt=alt, slant=sl,
                                     E_mid=float(E["loud_mid"][i]))
                rows[key][f"z_{band}"] = H.ztest(sp, lp, seg, O, t0 + c, band == "hi")
        if band == "lo":  # the repo locate statistic, at the true clock and the +2 h null
            Y.P[k] = dict(sp=sp, logpow=lp, ld=Loudness.load(str(Y.hour_dir(vid, k) / "loudness.npz")), t0=t0, dur=dur,
                          pc=np.array(Y.chance(k, vid)))
            for ci, n in enumerate(("true", "p2h")):
                locmap[ci] = [Y.score((k, x, y, clocks[n])) for x, y in LP]
            del Y.P[k]
        del sp, lp
    d = pd.DataFrame(list(rows.values()))
    cols = {c: d[c].to_numpy() for c in d.columns} if len(d) else {}
    np.savez_compressed(f, locmap=locmap, locxy=LP, **cols)
    print(vid, "stage", stage, "hour", k, len(d), "tests", flush=True)


def tests_stream(job):
    vid, stage = job
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    E, _ = Y.rotor_timeline(vid)
    for k in range(Y.n_hours(vid)):
        tests_hour(vid, k, E, stage)
    return vid


def cmd_tests(a):
    ids = [v for v in Y.KEEP if (not a.ids or v in a.ids) and (Y.WORK / v / "clock_scan.npy").exists()]
    with mp.get_context("fork").Pool(a.procs, maxtasksperchild=1) as pool:
        for vid in pool.imap_unordered(tests_stream, [(v, a.stage) for v in ids]):
            print(vid, "done", flush=True)


# ---------------------------------------------------------------- fit
def load_all():
    """Test rows of both stages (one per tag, point, aircraft), and per stream the summed full_score maps
    {(x, y): [true clock, +2 h]} over the hours that have them."""
    parts, locs, half = [], {}, {}
    for i, vid in enumerate(sorted(Y.KEEP, key=lambda v: Y.starts()[v][0])):
        half[vid] = i % 2
        thr = json.load(open(Y.WORK / vid / "rotor_result.json"))["thr"]
        lm = {}
        for k in range(Y.n_hours(vid)):
            for stage in (1, 2):
                f = Y.hour_dir(vid, k) / f"truth{stage}.npz"
                if not f.exists():
                    continue
                z = np.load(f, allow_pickle=True)
                for (x, y), v in zip(np.round(z["locxy"], 1), z["locmap"].T):
                    lm.setdefault((x, y), {})[k] = v
                if "tag" in z.files:
                    d = pd.DataFrame({c: z[c] for c in z.files if c not in ("locmap", "locxy")})
                    d["vid"], d["hour"], d["half"], d["thr_mid"] = vid, k, i % 2, thr["loud_mid"]
                    parts.append(d)
        nh = max((len(v) for v in lm.values()), default=0)
        locs[vid] = {p: np.sum(list(v.values()), axis=0) for p, v in lm.items() if len(v) == nh}
    D = pd.concat(parts, ignore_index=True).drop_duplicates(["vid", "hour", "tag", "x", "y", "hex"])
    D["low"] = D.alt <= Y.LOW_M
    # thresholds from the wrong-moment clocks at the OLD guess only (as youtube_heard; the truth is not used)
    cal = D[D.tag.str.startswith("cal") & (D.x == 0) & (D.y == 0)]
    for band in ("lo", "hi"):
        pooled = float(np.nanpercentile(cal[f"z_{band}"], 95))
        thr = {v: (float(np.nanpercentile(g[f"z_{band}"], 95)) if g[f"z_{band}"].notna().sum() >= 30 else pooled)
               for v, g in cal.groupby("vid")}
        D[f"thr_{band}"] = D.vid.map(thr).fillna(pooled)
    D["tonal_lo4"] = D.z_lo > 4.0
    D["tonal_lo"] = D.z_lo > D.thr_lo
    D["tonal_hi"] = D.z_hi > D.thr_hi
    D["loud_mid"] = D.E_mid >= D.thr_mid
    D["tonal_any"] = D.tonal_lo | D.tonal_hi
    D["before_any"] = D.tonal_lo4 | D.loud_mid
    D["after_any"] = D.tonal_lo | D.tonal_hi | D.loud_mid
    return D, locs, half


def contrast(D, true_tag="loho_true", null_tags=("loho_m2h", "loho_p2h"), det="after_any", pts=None):
    """Heard above the null per point: (points [n, 2], values [n])."""
    m = D.low & D.tag.isin((true_tag,) + tuple(null_tags))
    d = D[m]
    t = d[d.tag == true_tag].groupby(["x", "y"])[det].agg(["sum", "size"])
    n = d[d.tag != true_tag].groupby(["x", "y"])[det].agg(["sum", "size"])
    j = t.join(n, lsuffix="_t", rsuffix="_n", how="outer").fillna(0)
    v = j["sum_t"] - j["size_t"] * j["sum_n"] / j["size_n"].clip(lower=1)
    P = np.array(list(v.index), float)
    if pts is not None:  # restrict to a point set
        keep = np.isin(np.round(P[:, 0], 1) * 1e5 + np.round(P[:, 1], 1), np.round(pts[:, 0], 1) * 1e5 + np.round(pts[:, 1], 1))
        P, v = P[keep], v[keep]
    return P, v.to_numpy()


def score_map(locs, vids, col=0, pts=None):
    keys = set.intersection(*[set(locs[v]) for v in vids])
    if pts is not None:
        keys &= {(round(x, 1), round(y, 1)) for x, y in pts}
    keys = sorted(keys)
    return np.array(keys, float), np.array([sum(locs[v][p][col] for v in vids) for p in keys])


def err(P, v, T):
    best = np.flatnonzero(v >= v.max() - 1e-9)  # ties: their centroid
    p = P[best].mean(0)
    return dict(dx_m=round(float(p[0])), dy_m=round(float(p[1])), error_m=round(float(np.hypot(*(p - T)))), ties=len(best))


SETS = (("even_streams", 0), ("odd_streams", 1), ("all", None))


def cmd_refine(a):
    """Stage-2 centres: the stage-1 (coarse) maxima of each statistic, per half and for all streams."""
    Y.configure("nyc20")
    D, locs, half = load_all()
    C = grid(COARSE)
    R = dict(heard=[], full_score=[])
    for name, h in SETS:
        vids = [v for v in locs if h is None or half[v] == h]
        P, v = contrast(D[D.vid.isin(vids)], pts=C)
        R["heard"].append(P[int(np.argmax(v))].tolist())
        P, v = score_map(locs, vids, pts=C)
        R["full_score"].append(P[int(np.argmax(v))].tolist())
    json.dump(R, open(REFINE_F(), "w"))
    print(R)


def cmd_fit(a):
    Y.configure("nyc20")
    D, locs, half = load_all()
    NP = named()
    T = NP[2]
    C = grid(COARSE)
    res = dict(rule=__doc__.split("Usage")[0].strip(), streams=int(D.vid.nunique()), hours=int(D.groupby("vid").hour.nunique().sum()),
               named_offsets_from_truth_m={n: round(float(np.hypot(*(NP[j] - T)))) for j, n in enumerate(NAMES)})
    tab, sl = {}, {}
    bins = [0, 500, 1000, 1500, 2000, 3000, 1e9]
    for j, n in enumerate(NAMES):
        d = D[D.tag.str.startswith("named_") & np.isclose(D.x, round(NP[j][0], 1)) & np.isclose(D.y, round(NP[j][1], 1))].copy()
        d["tag"] = d.tag.str.slice(6)
        x = {}
        for clock, tt, nt in (("stated", "stated_true", ("stated_m2h", "stated_p2h")), ("loho", "loho_true", ("loho_m2h", "loho_p2h"))):
            x[clock] = {det: {gn: H.rates(d, tt, nt, det, cls) for gn, cls in H.GROUPS} for det in H.DETS}
        tab[n] = x
        d = d[d.low]
        d["bin"] = pd.cut(d.slant, bins, right=False)
        sl[n] = [dict(slant_m=f"{int(b.left)}-{int(b.right) if b.right < 1e8 else 'inf'}",
                      **H.rates(g, "loho_true", ("loho_m2h", "loho_p2h"), "after_any"))
                 for b, g in d.groupby("bin", observed=True)]
    res["heard"], res["heard_vs_slant_after_any_loho"] = tab, sl
    json.dump(res, open(OUT / "truth_heard.json", "w"), indent=1, default=float)

    loc = dict(truth_offset_from_old_m=round(float(np.hypot(*T))),
               grid=f"stage 1: {COARSE:.0f} m over +-{BOX:.0f} m around the old guess; stage 2: {FINE:.0f} m over +-{REFINE:.0f} m around "
                    "each stage-1 maximum (per statistic, half and all; truth not used). Fit = maximum (centroid of ties) over "
                    "both stages; nulls and per-stream fits on the stage-1 grid only (stage 2 sits near the true-clock maxima)")
    for name, h in SETS:
        vids = [v for v in locs if h is None or half[v] == h]
        dd = D[D.vid.isin(vids)]
        loc[name] = dict(heard=err(*contrast(dd), T), heard_coarse=err(*contrast(dd, pts=C), T),
                         heard_null_m2h=err(*contrast(dd, "loho_m2h", ("loho_p2h",), pts=C), T),
                         heard_null_p2h=err(*contrast(dd, "loho_p2h", ("loho_m2h",), pts=C), T),
                         full_score=err(*score_map(locs, vids), T), full_score_coarse=err(*score_map(locs, vids, pts=C), T),
                         full_score_null_p2h=err(*score_map(locs, vids, 1, pts=C), T))
    per = []
    for vid in sorted(locs):
        dd = D[D.vid == vid]
        per.append(dict(id=vid, half=half[vid], heard_error_m=err(*contrast(dd, pts=C), T)["error_m"],
                        heard_null_error_m=err(*contrast(dd, "loho_p2h", ("loho_m2h",), pts=C), T)["error_m"],
                        full_score_error_m=err(*score_map(locs, [vid], pts=C), T)["error_m"],
                        full_score_null_error_m=err(*score_map(locs, [vid], 1, pts=C), T)["error_m"]))
    P = pd.DataFrame(per)
    P.to_csv(OUT / "truth_locate_streams.csv", index=False)
    loc["per_stream_coarse"] = {c: dict(median=float(P[c].median()), p25=float(P[c].quantile(.25)), p75=float(P[c].quantile(.75)),
                                        under_300m=int((P[c] < 300).sum())) for c in P.columns if c.endswith("error_m")}
    rng = np.random.default_rng(0)
    loc["random_point_median_error_m"] = round(float(np.median(np.hypot(*(rng.uniform(-BOX, BOX, (20000, 2)) - T).T))))
    json.dump(loc, open(OUT / "truth_locate.json", "w"), indent=1, default=float)
    print(json.dumps(res["named_offsets_from_truth_m"]))
    for n in NAMES:
        for clock in ("stated", "loho"):
            for det in ("before_any", "after_any"):
                print(n, clock, det, {g: (v["heard"], v["passes"], v["null_rate"], v["above_chance"]) for g, v in tab[n][clock][det].items()})
    print(json.dumps(sl))
    print(json.dumps(loc, indent=1))
    print(P.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tests", "refine", "fit"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    a = ap.parse_args()
    a.ids = [x for x in a.ids.split(",") if x]
    Y.configure("nyc20")
    dict(tests=cmd_tests, refine=cmd_refine, fit=cmd_fit)[a.cmd](a)


if __name__ == "__main__":
    main()
