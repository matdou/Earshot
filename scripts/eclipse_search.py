"""Eclipse Soundscapes sites: find the recorder's clock and position from the audio, with contrast detector v2.

Per site (data/eclipse_pilot/sites.csv, the hour of raw audio <ESID>/<start>_1h.wav, ADS-B data/adsb_20240408_conus_
low.parquet): the volunteers' coordinates may be km off and the clock unchecked.
1. Clock: at the volunteers' position, every close low pass (within 5 km) is tested at clock offsets -1200..+1200 s
   (0.5 s); threshold per class = 95th percentile of z at offsets more than 300 s from the best; score(c) = passes
   heard. Best offset, and the best offset at least 60 s away (for the margin).
2. Position: at the best clock (+-5 s, 0.5 s), a grid of +-3 km at 500 m around the volunteers' point, then the 8
   neighbours at 250 m of the best coarse point; score = passes heard (thresholds of step 1). Best point, its distance
   from the volunteers' point, ties within 1 on the coarse grid. (The 1 h run of d428f22 used a full 250 m grid.)
Output: results/eclipse_search/per_site.csv (site_<esid>_<HOURS>h.json as each site ends), clock_<esid>.csv (offsets in s, positions as m east/north of the
volunteers' point; no coordinates).
Usage: NUMBA_NUM_THREADS=1 python -I scripts/eclipse_search.py [--procs 4] [--sites 175,231]
"""
import argparse
import multiprocessing as mp
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from earshot import contrast as CT  # noqa: E402
from earshot.adsb import flights, load_box  # noqa: E402
from earshot.terrain import elevation  # noqa: E402

ROOT = HERE.parent
DATA = ROOT / "data/eclipse_pilot"
ADSB = ROOT / "data/adsb_20240408_conus_low.parquet"
OUT = ROOT / "results/eclipse_search"
C = np.arange(-1200.0, 1200.0 + 1e-6, 0.5)
HOURS = 4  # use <start>_<HOURS>h.opus when scripts/eclipse_raw.py has fetched it, else the cached hour
FAR = dict(close_m=5000.0, slant_max=5000.0, alt_max=3000.0)


def load_eclipse(esid, gt=False):
    """One Eclipse site, for every Eclipse script: (sp, segs, t0, wav name). sp = the contrast spectrogram of the
    <start>_<HOURS>h.opus audio, stored as float16 next to it (<start>_<HOURS>h_spec.npz: decoding 4 h of Opus takes about
    a minute, loading the stored spectrogram about a second); segs = ADS-B tracks around the volunteers' point; t0 =
    the file name's start, or with gt=True the corrected start of found_gt() (then O = found_gt()[:2])."""
    import subprocess
    S = pd.read_csv(DATA / "sites.csv").set_index("esid").loc[esid]
    wav = sorted((DATA / f"ESID_{esid}").glob(f"*_{HOURS}h.opus"))[0]
    cache = wav.with_name(wav.stem + "_spec.npz")
    if cache.exists():
        z = np.load(cache)
        sp = CT.Spec.from_arrays(z["t"], z["f"], z["P"])
    else:
        x = np.frombuffer(subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-ar", str(CT.FS), "-f", "f32le", "-"],
                                         capture_output=True, check=True).stdout, np.float32).astype(np.float64)
        sp = CT.Spec(x)
        del x
        np.savez(cache, t=sp.t, f=sp.f, P=sp.P.astype(np.float16))
        sp = CT.Spec.from_arrays(sp.t, sp.f, sp.P.astype(np.float16))  # the same values as when loaded from the cache
    t0 = datetime.strptime(wav.name[:15], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    if gt:
        t0 = found_gt(esid)[2]
    lat, lon = float(S.lat), float(S.lon)
    lo, hi = t0 - 3600.0, t0 + float(sp.t[-1]) + 3600.0
    segs = flights(load_box(str(ADSB), lat, lon, 12.0, lo, hi), lat, lon, 12.0, lo, hi,
                   ground_m=float(elevation(lat, lon)), keep=("prop", "rotor", "unknown", "jet"))
    return sp, segs, t0, wav.name


def found_gt(esid):
    """The place and recording start found from the audio for an Eclipse site (results/eclipse_compare/found_gt.csv,
    written by scripts/eclipse_finegrid.py): (dx_m, dy_m, start) with start the corrected UTC start of the recording
    as a Unix timestamp. Use the microphone at O = (dx_m, dy_m, 1.5) m east/north of the volunteers' point and this start
    instead of the file name's (start = file start + clock_s, sign checked). None when the site has no found GT."""
    f = ROOT / "results/eclipse_compare/found_gt.csv"
    if not f.exists():
        return None
    g = pd.read_csv(f).set_index("esid")
    if esid not in g.index:
        return None
    st = datetime.strptime(g.start_utc[esid], "%Y-%m-%d %H:%M:%S.%f UTC").replace(tzinfo=timezone.utc).timestamp()
    return float(g.dx_m[esid]), float(g.dy_m[esid]), st


def zrow(sp, seg, O, start, cls, shifts):
    """z of one pass at each clock shift (no per-aircraft search beyond the class settings of v2)."""
    st = CT.SETTINGS[cls]
    w = CT._window(sp, seg, O, start, st["window"], st.get("half"))
    if w is None:
        return None
    s = sp.blurred(st["blur"]) if st.get("blur") else sp
    F0, nh = CT.f0_grid(cls, seg.type)
    Z = np.asarray(CT.contrast_z_numba(s, w[0], w[1], F0, nh, -shifts), float)
    with np.errstate(all="ignore"):
        return np.nanmax(np.where(np.isfinite(Z), Z, -np.inf), 1)


def site(esid):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    import soundfile as sf
    from scipy.signal import resample_poly
    if sorted((DATA / f"ESID_{esid}").glob(f"*_{HOURS}h.opus")):
        sp, segs, t0, _ = load_eclipse(esid)
    else:  # the cached hour only (before scripts/eclipse_raw.py)
        import soundfile as sf
        from scipy.signal import resample_poly
        S = pd.read_csv(DATA / "sites.csv").set_index("esid").loc[esid]
        wav = sorted((DATA / f"ESID_{esid}").glob("*_1h.wav"))[0]
        x, fs = sf.read(str(wav), dtype="float32")
        sp = CT.Spec(resample_poly(x if x.ndim == 1 else x.mean(1), CT.FS, fs).astype(np.float64))
        t0 = datetime.strptime(wav.name[:15], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
        lat, lon = float(S.lat), float(S.lon)
        lo, hi = t0 - 3600.0, t0 + float(sp.t[-1]) + 3600.0
        segs = flights(load_box(str(ADSB), lat, lon, 12.0, lo, hi), lat, lon, 12.0, lo, hi,
                       ground_m=float(elevation(lat, lon)), keep=("prop", "rotor", "unknown", "jet"))
    O0 = np.array([0.0, 0.0, 1.5])
    # 1. clock
    rows = []
    for seg, sl, th in CT.passes(segs, O0, t0, float(sp.t[-1]), **FAR):
        cls = CT.detector_class(seg.type)
        if cls in ("jet", "prop", "rotor"):
            z = zrow(sp, seg, O0, t0, cls, C)
            if z is not None:
                rows.append((cls, z))
    if not rows:
        return dict(esid=esid, passes=0)
    Z = np.array([z for _, z in rows])
    cls = np.array([c for c, _ in rows])
    best0 = np.zeros(len(C))
    thr = {}
    for it in range(2):  # thresholds from offsets far from the current best clock
        cb = C[int(np.argmax(best0))] if it else 0.0
        far = np.abs(C - cb) > 300
        thr = {c: float(np.nanpercentile(Z[cls == c][:, far][np.isfinite(Z[cls == c][:, far])], 95)) for c in set(cls)}
        best0 = sum((Z[cls == c] > thr[c]).sum(0) for c in thr)
    ib = int(np.argmax(best0))
    away = np.abs(C - C[ib]) >= 60
    pd.DataFrame({"offset_s": C, "heard": best0}).to_csv(OUT / f"clock_{esid}.csv", index=False)
    clock = float(C[ib])
    # 2. position at the best clock (+-5 s): grid of +-3 km at 500 m, then 250 m around the best coarse point
    cl = np.arange(-5.0, 5.0 + 1e-6, 0.5) + clock

    def heard_at(dx, dy):
        O = np.array([dx, dy, 1.5])
        n = np.zeros(len(cl))
        for seg, sl, th in CT.passes(segs, O, t0 + clock, float(sp.t[-1]), **FAR):
            c = CT.detector_class(seg.type)
            if c in thr:
                z = zrow(sp, seg, O, t0, c, cl)
                if z is not None:
                    n += z > thr[c]
        return n.max()

    d = np.arange(-3000.0, 3000.0 + 1e-6, 500.0)
    G = np.array([[heard_at(dx, dy) for dy in d] for dx in d])
    i, j = np.unravel_index(int(np.argmax(G)), G.shape)
    fine = {}
    for ddx in (-250.0, 0.0, 250.0):
        for ddy in (-250.0, 0.0, 250.0):
            x, y = d[i] + ddx, d[j] + ddy
            fine[(x, y)] = G[i, j] if ddx == ddy == 0 else heard_at(x, y)
    (bx, by), hb = max(fine.items(), key=lambda kv: kv[1])
    np.save(OUT / f"grid_{esid}.npy", G)
    out = dict(esid=esid, passes=len(rows), clock_s=clock, heard_at_clock=int(best0[ib]), best_60s_away=int(best0[away].max()),
               heard_at_0=int(best0[int(np.argmin(np.abs(C)))]), best_dx_m=float(bx), best_dy_m=float(by),
               best_dist_m=round(float(np.hypot(bx, by))), heard_best_point=int(hb),
               heard_volunteer_point=int(G[len(d) // 2, len(d) // 2]), ties_within_1_coarse=int((G >= G.max() - 1).sum()))
    pd.Series(out).to_json(OUT / f"site_{esid}_{HOURS}h.json")
    print(out, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--sites", default="")
    ap.add_argument("--long", action="store_true", help=f"only sites with {HOURS} h of audio fetched")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    have = sorted(int(p.parent.name.split("_")[1]) for p in DATA.glob(f"ESID_*/*_{HOURS}h.opus" if a.long else "ESID_*/*_1h.wav"))
    sites = [int(s) for s in a.sites.split(",") if s] or have
    with mp.get_context("fork").Pool(a.procs) as pool:
        res = pool.map(site, sites, chunksize=1)
    D = pd.DataFrame(res)
    D.to_csv(OUT / f"per_site_{HOURS}h.csv" if a.long else OUT / "per_site.csv", index=False)
    print(D.to_string(index=False))


if __name__ == "__main__":
    main()
