"""The three real datasets, one loader each, all returning the same thing: (sp, segs, O, start)
  sp     contrast spectrogram of the audio (earshot.contrast.Spec, 8 kHz)
  segs   ADS-B tracks around the recorder, in its local frame (m east / north / up of the reference point)
  O      microphone position in that frame (m)
  start  UTC start of the audio (Unix s) on the ADS-B clock: the clock used as ground truth

nyc      one hour of a nyc20 stream (one public railcam in New York): known position, clock found from the audio,
         frozen per hour in results/youtube_nyc20/clocks.csv (scripts/archive/youtube_nyc_clocks.py).
a2o      one A2O hour at the exact sensor position (data/a2o/sites_exact.json, untracked), GPS clock corrected per
         recording, leave one hour out (results/a2o_clock/loho_clocks.json).
eclipse  one Eclipse Soundscapes site, 4 h: the volunteers' point; with gt=True the corrected start of
         results/eclipse_compare/found_gt.csv. The spectrogram is stored next to the audio (float16, about 220 MB per
         site): decoding 4 h of Opus takes about a minute, loading the stored spectrogram about a second.
"""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from earshot import contrast as CT
from earshot.adsb import engine_class, flights, load_box
from earshot.terrain import elevation

ROOT = Path(__file__).resolve().parents[1]
KEEP = ("prop", "rotor", "unknown", "jet")
NYC = ROOT / "data/youtube"
NYC_CAM = "nyc_spuyten_duyvil"
NYC_CLOCKS = ROOT / "results/youtube_nyc20/clocks.csv"
A2O = ROOT / "data/a2o"
A2O_CLOCKS = ROOT / "results/a2o_clock/loho_clocks.json"
ECLIPSE = ROOT / "data/eclipse_pilot"
ECLIPSE_ADSB = ROOT / "data/adsb_20240408_conus_low.parquet"
ECLIPSE_HOURS = 4
# the benchmark's six nyc20 streams (scripts/bench_detection.py)
NYC_BENCH = ["81zxtE82Eik", "DL7GYms_1Cw", "dpeogq3Rifs", "4x83QGldqrk", "HYJZpGmovAg", "BL8YNqKGkt0"]


def decode(path, offset=None, duration=None):
    """Audio file (or the part from offset, duration s) -> mono float64 at the contrast test's rate."""
    cut = ["-ss", str(offset), "-t", str(duration)] if offset is not None else []
    out = subprocess.run(["ffmpeg", "-loglevel", "error", *cut, "-i", str(path), "-ac", "1", "-ar", str(CT.FS), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).astype(np.float64)


def _tracks(path, lat, lon, half_km, lo, hi):
    return flights(load_box(str(path), lat, lon, half_km, lo, hi), lat, lon, half_km, lo, hi,
                   ground_m=float(elevation(lat, lon)), keep=KEEP)


def nyc(vid, k):
    """Hour k of nyc20 stream vid: microphone at the camera's surveyed place (cams.json nyc_spuyten_duyvil_truth, as
    an offset from the reference point nyc_spuyten_duyvil, the centre of the ADS-B frame), start from clocks.csv."""
    C = pd.read_csv(NYC_CLOCKS).set_index(["id", "hour"])
    r = C.loc[(vid, k)]
    start, t_start, audio_s = float(r.start_unix), float(r.stream_start_unix), float(r.audio_s)
    cams = json.load(open(NYC / "cams.json"))
    c, ct = cams[NYC_CAM], cams[NYC_CAM + "_truth"]
    O = np.array([(ct["lon"] - c["lon"]) * 111320.0 * np.cos(np.radians(c["lat"])), (ct["lat"] - c["lat"]) * 111320.0, 1.5])
    # ADS-B: the stream's whole window, as the nyc20 evaluation fetched and cut it (youtube_eval.load, days_of)
    nh = int(min(audio_s, 10 * 3600.0 + 1) // 3600.0)
    lo, hi = t_start - 9000.0 - 2300, t_start + nh * 3600.0 + 9000.0 + 2300
    d0, d1 = t_start - 9000.0 - 2400, t_start + min(audio_s, 10 * 3600.0) + 9000.0 + 2400
    days = sorted({datetime.fromtimestamp(t, timezone.utc).strftime("%Y%m%d") for t in np.arange(d0, d1 + 1, 3600.0)})
    half = max(1000.0, 1000.0 * c["radius_km"]) / 1000.0 + 9.0
    try:
        ground = float(elevation(c["lat"], c["lon"]))
    except Exception:
        ground = 0.0
    df = pd.concat([load_box(str(NYC / "adsb" / f"adsb_{d}_{NYC_CAM}.parquet"), c["lat"], c["lon"], half, lo, hi) for d in days
                    if (NYC / "adsb" / f"adsb_{d}_{NYC_CAM}.parquet").exists()], ignore_index=True)
    segs = flights(df, c["lat"], c["lon"], half, lo, hi, ground_m=ground, keep=KEEP) if len(df) else []
    segs = [x for x in segs if engine_class(x.type) != "jet"] + [x for x in segs if engine_class(x.type) == "jet"]
    segs = [x for x in segs if x.t[-1] >= start - 600.0 and x.t[0] <= start + 3600.0 + 600.0]
    x = decode(NYC / "nyc20/audio" / f"{vid}.opus", k * 3600.0, 3600.0)
    return CT.Spec(x), segs, O, start


def nyc_hours(vid):
    """Analysed hours of a nyc20 stream (those with a frozen clock)."""
    return sorted(pd.read_csv(NYC_CLOCKS).query("id == @vid").hour.astype(int))


def a2o_hours():
    """Every A2O hour with raw audio at a sensor whose exact position A2O shared (stems <site>_<day>_<hour>)."""
    ex = {s["site"] for s in json.load(open(A2O / "sites_exact.json"))["sites"]}
    return [f.stem for f in sorted((A2O / "raw").glob("*.opus")) if int(f.stem.split("_")[0]) in ex]


def a2o(stem, clock=True):
    """One A2O hour (stem = <site>_<day>_<hour>); clock=False: the file clock, uncorrected."""
    ex = {s["site"]: s for s in json.load(open(A2O / "sites_exact.json"))["sites"]}
    site, day, _ = stem.split("_")
    meta = json.load(open(A2O / "audio" / stem / "piece.json"))
    lat, lon = ex[int(site)]["lat"], ex[int(site)]["lon"]
    t0 = meta["t0"]
    segs = _tracks(A2O / f"adsb_{day.replace('-', '')}_aus_low.parquet", lat, lon, 10.0, t0 - 3600.0, t0 + 3600.0 + meta["seconds"])
    clk = json.load(open(A2O_CLOCKS)).get(stem, 0.0) if clock and A2O_CLOCKS.exists() else 0.0
    return CT.Spec(decode(A2O / "raw" / f"{stem}.opus")), segs, np.array([0.0, 0.0, 1.5]), t0 + clk


def eclipse_audio(esid):
    """The <start>_<HOURS>h.opus file of an Eclipse site (scripts/eclipse_raw.py)."""
    return sorted((ECLIPSE / f"ESID_{esid}").glob(f"*_{ECLIPSE_HOURS}h.opus"))[0]


def eclipse_found_gt(esid):
    """(dx_m, dy_m, start) found for an Eclipse site (results/eclipse_compare/found_gt.csv, scripts/eclipse_finegrid.py),
    start = corrected UTC start (Unix s) = file start + clock_s; None when the site has none."""
    f = ROOT / "results/eclipse_compare/found_gt.csv"
    if not f.exists():
        return None
    g = pd.read_csv(f).set_index("esid")
    if esid not in g.index:
        return None
    st = datetime.strptime(g.start_utc[esid], "%Y-%m-%d %H:%M:%S.%f UTC").replace(tzinfo=timezone.utc).timestamp()
    return float(g.dx_m[esid]), float(g.dy_m[esid]), st


def eclipse(esid, gt=False):
    """One Eclipse site: at the volunteers' point and the file's start, or with gt=True at the found ground truth."""
    S = pd.read_csv(ECLIPSE / "sites.csv").set_index("esid").loc[esid]
    wav = eclipse_audio(esid)
    cache = wav.with_name(wav.stem + "_spec.npz")
    if not cache.exists():
        sp = CT.Spec(decode(wav))
        np.savez(cache, t=sp.t, f=sp.f, P=sp.P.astype(np.float16))
    z = np.load(cache)
    sp = CT.Spec.from_arrays(z["t"], z["f"], z["P"])  # always the stored values, first run or not
    start = datetime.strptime(wav.name[:15], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    O = np.array([0.0, 0.0, 1.5])
    if gt:
        dx, dy, start = eclipse_found_gt(esid)
        O = np.array([dx, dy, 1.5])
    lat, lon = float(S.lat), float(S.lon)
    segs = _tracks(ECLIPSE_ADSB, lat, lon, 12.0, start - 3600.0, start + float(sp.t[-1]) + 3600.0)
    return sp, segs, O, start


def units(ds, nyc_ids=None):
    """Units of a dataset: nyc -> "<vid>_h<k>" over nyc_ids (default NYC_BENCH), a2o -> stems (one hour each), eclipse ->
    site ids (4 h each)."""
    if ds == "nyc":
        return [f"{vid}_h{k}" for vid in (nyc_ids or NYC_BENCH) for k in nyc_hours(vid)]
    if ds == "a2o":
        return a2o_hours()
    if ds == "eclipse":  # one unit per site (4 h), at the volunteers' point and the file's clock
        return [p.parent.name.split("_")[1] for p in sorted(ECLIPSE.glob(f"ESID_*/*_{ECLIPSE_HOURS}h.opus"))]
    raise ValueError(ds)


def load(ds, unit):
    """(sp, segs, O, start) of one unit of units(ds)."""
    if ds == "nyc":
        vid, k = unit.rsplit("_h", 1)
        return nyc(vid, int(k))
    if ds == "eclipse":
        return eclipse(int(unit))
    return a2o(unit)


def bench_thresholds(version, ds="a2o"):
    """Per-class z thresholds (5 % false alarm) of a detector version measured by the standard benchmark (close passes,
    results/bench/detection_*.json without _far): the dataset's own where it has >= 30 passes of the class, else nyc's;
    inf when neither."""
    th = {}
    for f in sorted((ROOT / "results/bench").glob("detection_*.json")):
        if f.stem.endswith("_far"):
            continue
        for k, e in json.load(open(f))["results"].items():
            if version in e and k.count("/") == 1:
                d, cls = k.split("/")
                if d == ds and e["passes"] >= 30:
                    th[cls] = e[version]["threshold"]
                elif cls not in th and d == "nyc":
                    th.setdefault("_nyc_" + cls, e[version]["threshold"])
    return {c: th.get(c, th.get("_nyc_" + c, np.inf)) for c in CT.CLASSES}
