"""Standard detection benchmark of the contrast detector (earshot.contrast), per detector version, on fixed data:

  nyc  6 nyc20 streams (one camera, New York; known position, clock from results/youtube_nyc20/found_gt.csv)
  a2o  every A2O hour with raw audio (data/a2o/raw, scripts/a2o_raw.py) at the 24 sensors whose exact coordinates the
       Australian Acoustic Observatory shared (data/a2o/sites_exact.json, untracked); GPS clocks

Per close low pass (earshot.contrast.passes) at the true place and clock, z of the version's test, and z at 24 wrong
clock offsets (150-900 s either side; a version with clock slack searches it around each offset too). Per dataset and
class: threshold = 95th percentile of z at the wrong offsets (5 % false alarm by construction), share of passes
detected at the true clock. Results: results/bench/detection.json (no coordinates).

--check: PASS if, for every dataset x class with >= 30 passes, v2 detects at least as much as v1 minus 2 points, and
jets in nyc reach the floor in benchmarks/detection_floor.json. Exit code 1 on FAIL.

Usage: NUMBA_NUM_THREADS=1 python -I scripts/bench_detection.py [--datasets nyc,a2o] [--versions v1,v2] [--procs 4] [--check]
"""
import argparse
import json
import multiprocessing as mp
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from earshot import contrast as CT  # noqa: E402

ROOT = HERE.parent
# A2O clock of each hour (s, ADS-B time aligned with the audio = file start + offset): found on the other hours of the
# same recording (leave one hour out), scripts/a2o_clock.py -> results/a2o_clock/loho_clocks.json; 0 if absent.
A2O_CLOCKS = ROOT / "results/a2o_clock/loho_clocks.json"
NYC = ["81zxtE82Eik", "DL7GYms_1Cw", "dpeogq3Rifs", "4x83QGldqrk", "HYJZpGmovAg", "BL8YNqKGkt0"]
WRONG = np.r_[np.linspace(150, 900, 12), -np.linspace(150, 900, 12)]
OFFS = np.r_[0.0, WRONG]
CLASSES = ("jet", "prop", "rotor")
# Experimental variants (v2 with another propeller clock search), kept so that results/bench/*_prop.json can be rerun:
# v2pK: +-K s search per propeller; v2c+K: one constant shift of K s for all propellers, no search.
for _k in (1, 2, 3, 4):
    CT.VERSIONS[f"v2p{_k}"] = {**CT.SETTINGS_V2, "prop": {**CT.SETTINGS_V2["prop"], "slack": np.arange(-_k, _k + 1e-6, 0.5)}}
# v4: v2 + the line must be present on both sides of closest approach (z >= HALF_MIN before and after, at the best
# f0 of the whole window), propellers and helicopters only
HALF_MIN = 2.0
CT.VERSIONS["v4"] = {**CT.SETTINGS_V2, **{k: {**CT.SETTINGS_V2[k], "halves": HALF_MIN} for k in ("prop", "rotor")}}
for _c in (-3, -2, -1, 1, 2, 3):
    CT.VERSIONS[f"v2c{_c:+d}"] = {**CT.SETTINGS_V2, "prop": {**CT.SETTINGS_V2["prop"], "slack": np.array([float(_c)])}}


def zs(sp, seg, O, start, cls, version):
    """z at the true clock and at the wrong offsets for one pass under one version (NaN when no window)."""
    CT.use(version)
    st = CT.SETTINGS[cls]
    w = CT._window(sp, seg, O, start, st["window"], st.get("half"))
    out = np.full(len(OFFS), np.nan)
    if w is None:
        return out
    s = sp.blurred(st["blur"]) if st.get("blur") else sp
    F0, nh = CT.f0_grid(cls, seg.type)
    sl = np.asarray(st["slack"], float)
    shifts = (OFFS[:, None] + sl[None, :]).ravel()
    Z = np.asarray(CT.contrast_z_numba(s, w[0], w[1], F0, nh, -shifts), float)  # slack s = clock -s
    with np.errstate(all="ignore"):
        zz = np.nanmax(np.where(np.isfinite(Z), Z, -np.inf), 1).reshape(len(OFFS), len(sl)).max(1)
        if st.get("halves") is not None:  # the line must be there before AND after closest approach
            tc = w[0][int(np.argmax(np.abs(np.gradient(w[1]))))]  # fastest Doppler change = closest approach
            ib = np.argmax(np.where(np.isfinite(Z), Z, -np.inf), 1)  # best f0 per shift
            ok = np.ones(len(shifts), bool)
            for m in (w[0] < tc, w[0] >= tc):
                if m.sum() < 8:
                    ok[:] = False
                    break
                Zh = np.asarray(CT.contrast_z_numba(s, w[0][m], w[1][m], F0, nh, -shifts), float)
                ok &= Zh[np.arange(len(shifts)), ib] >= st["halves"]
            zz = np.where(ok.reshape(len(OFFS), len(sl)).any(1), zz, -np.inf)
        if st.get("slope") is not None:  # the curve must beat a constant-frequency line at the same offset
            Zf = np.asarray(CT.contrast_z_numba(s, w[0], np.full_like(w[1], np.median(w[1])), F0, nh, -shifts), float)
            zf = np.nanmax(np.where(np.isfinite(Zf), Zf, -np.inf), 1).reshape(len(OFFS), len(sl)).max(1)
            zz = np.where(zz - zf >= st["slope"], zz, -np.inf)
    zz[np.isnan(zz) | (zz == np.inf)] = np.nan  # -inf (slope rule failed) stays: tested, not heard
    return zz


def load_nyc(vid, k):
    import pandas as pd
    import youtube_eval as Y
    import youtube_heard as H
    import youtube_nyc_diagnose as N
    import youtube_nyc_jets as J
    import youtube_nyc_shift as S
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    G = pd.read_csv(ROOT / "results/youtube_nyc20/found_gt.csv").set_index("id")
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    t0 = Y.P["t_start"] + k * Y.PIECE
    start = t0 + H.loho_clocks(vid, k)["true"] - S.stream_shifts()[vid] + float(G.loc[vid, "clockscan_best_s"])
    segs = H.candidates(Y.P["props"] + Y.P["jets"], t0, Y.PIECE, start - t0)
    return N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS), segs, O, start


def load_a2o(stem, clock=True):
    """Audio, ADS-B segments, microphone and start of one A2O hour; clock=False: the file clock (no correction)."""
    import subprocess
    import a2o_locate as A
    from earshot.adsb import flights, load_box
    from earshot.terrain import elevation
    ex = {s["site"]: s for s in json.load(open(A.DATA / "sites_exact.json"))["sites"]}
    site, day, _ = stem.split("_")
    meta = json.load(open(A.DATA / "audio" / stem / "piece.json"))
    lat, lon = ex[int(site)]["lat"], ex[int(site)]["lon"]
    t0 = meta["t0"]
    lo, hi = t0 - 3600.0, t0 + 3600.0 + meta["seconds"]
    segs = flights(load_box(str(A.adsb_path(day)), lat, lon, 10.0, lo, hi), lat, lon, 10.0, lo, hi,
                   ground_m=float(elevation(lat, lon)), keep=("prop", "rotor", "unknown", "jet"))
    x = np.frombuffer(subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(A.DATA / "raw" / f"{stem}.opus"), "-ac", "1",
                                      "-ar", str(CT.FS), "-f", "f32le", "-"], capture_output=True, check=True).stdout,
                      np.float32).astype(np.float64)
    clk = json.load(open(A2O_CLOCKS)).get(stem, 0.0) if clock and A2O_CLOCKS.exists() else 0.0
    return x, segs, np.array([0.0, 0.0, 1.5]), t0 + clk


def run_hour(job):
    """job = (dataset, unit, versions, classes) -> one row per close low pass of that hour."""
    ds, unit, versions, classes, far = job
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    if ds == "nyc":
        vid, k = unit.rsplit("_h", 1)
        x, segs, O, start = load_nyc(vid, int(k))
    else:
        x, segs, O, start = load_a2o(unit)
    sp = CT.Spec(x)
    del x
    rows = []
    for seg, sl, th in CT.passes(segs, O, start, float(sp.t[-1]), **(FAR if far else {})):
        cls = CT.detector_class(seg.type)
        if cls not in classes:
            continue
        rows.append(dict(dataset=ds, unit=unit, cls=cls, type=seg.type, slant=sl,
                         **{v: zs(sp, seg, O, start, cls, v).tolist() for v in versions}))
    print(ds, unit, len(rows), flush=True)
    return rows


FAR = dict(close_m=5000.0, slant_max=5000.0, alt_max=3000.0)


def jobs_for(ds, versions, classes=CLASSES, far=False):
    if ds == "nyc":
        import youtube_eval as Y
        Y.configure("nyc20")
        out = []
        for vid in NYC:
            Y.load(vid, audio=False)
            out += [("nyc", f"{vid}_h{k}", versions, classes, far) for k in range(Y.n_hours(vid))]
        return out
    import a2o_locate as A
    ex = {s["site"] for s in json.load(open(A.DATA / "sites_exact.json"))["sites"]}
    return [("a2o", f.stem, versions, classes, far) for f in sorted((A.DATA / "raw").glob("*.opus")) if int(f.stem.split("_")[0]) in ex]


BANDS = [(0, 1500), (1500, 2500), (2500, 3500), (3500, 5000)]


def summarize(rows, versions):
    out = {}
    for ds in sorted({r["dataset"] for r in rows}):
        for cls in CLASSES:
            R = [r for r in rows if r["dataset"] == ds and r["cls"] == cls]
            if not R:
                continue
            e = dict(passes=len(R), units=len({r["unit"] for r in R}))
            for v in versions:
                A = np.array([r[v] for r in R], float)
                W = A[:, 1:][~np.isnan(A[:, 1:])]  # -inf (slope rule failed) counts as a test below any threshold
                thr = float(np.percentile(W, 95)) if len(W) else np.inf
                e[v] = dict(threshold=thr, detected=float(np.mean(A[:, 0] > thr)), tested=float(np.mean(np.isfinite(A[:, 0]))))
            out[f"{ds}/{cls}"] = e
            for lo, hi in BANDS:
                Rb = [r for r in R if lo < r["slant"] <= hi]
                if len(Rb) < 10:
                    continue
                eb = dict(passes=len(Rb))
                for v in versions:
                    A = np.array([r[v] for r in Rb], float)
                    eb[v] = dict(detected=float(np.mean(A[:, 0] > e[v]["threshold"])),
                                 chance=float(np.nanmean(A[:, 1:] > e[v]["threshold"])))
                out[f"{ds}/{cls}/{lo}-{hi}m"] = eb
    return out


def check(summ):
    floor = json.load(open(ROOT / "benchmarks/detection_floor.json"))
    ok, lines = True, []
    for k, e in summ.items():
        if k.count("/") == 1 and "v1" in e and "v2" in e and e["passes"] >= floor["min_passes"]:
            d = e["v2"]["detected"] - e["v1"]["detected"]
            good = d >= -floor["max_drop"]
            ok &= good
            lines.append(f"{'PASS' if good else 'FAIL'} {k}: v1 {e['v1']['detected']:.1%} -> v2 {e['v2']['detected']:.1%} ({d:+.1%}, n={e['passes']})")
    for k, fl in floor["floors_v2"].items():
        if k in summ:
            good = summ[k]["v2"]["detected"] >= fl
            ok &= good
            lines.append(f"{'PASS' if good else 'FAIL'} {k}: v2 {summ[k]['v2']['detected']:.1%} >= floor {fl:.0%}")
    return ok, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="nyc,a2o")
    ap.add_argument("--versions", default="v1,v2")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--classes", default="jet,prop,rotor")
    ap.add_argument("--far", action="store_true", help="passes out to 5 km (slant), results also per distance band")
    a = ap.parse_args()
    versions = a.versions.split(",")
    classes = tuple(a.classes.split(","))
    jobs = sum((jobs_for(ds, versions, classes, a.far) for ds in a.datasets.split(",")), [])
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = sum(pool.map(run_hour, jobs, chunksize=1), [])
    summ = summarize(rows, versions)
    out = ROOT / "results/bench"
    out.mkdir(parents=True, exist_ok=True)
    res = dict(date=datetime.now(timezone.utc).strftime("%Y-%m-%d"), versions=versions, results=summ)
    if a.check:
        ok, lines = check(summ)
        res["check"] = dict(passed=bool(ok), lines=lines)
    tag = f"{a.versions.replace(',', '_')}_{a.classes.replace(',', '_')}{'_far' if a.far else ''}"
    json.dump(res, open(out / f"detection_{tag}.json", "w"), indent=1)
    for k, e in summ.items():
        print(k, e["passes"], "  ".join(f"{v}: {e[v]['detected']:.1%}" + (f" (thr {e[v]['threshold']:.2f})" if "threshold" in e[v]
                                                                          else f" (chance {e[v]['chance']:.1%})") for v in versions))
    if a.check:
        print("\n".join(lines))
        print("CHECK", "PASSED" if ok else "FAILED")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
