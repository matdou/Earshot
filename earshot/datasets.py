"""The three real datasets, one loader each, all returning the same thing: (sp, segs, O, start)
  sp     contrast spectrogram of the audio (earshot.contrast.Spec, 8 kHz)
  segs   ADS-B tracks around the recorder, in its local frame (m east / north / up of the reference point)
  O      microphone position in that frame (m)
  start  UTC start of the audio (Unix s) on the ADS-B clock: the clock used as ground truth

nyc      one hour of a nyc20 stream (one public railcam in New York): known position, clock found from the audio
         (results/youtube_nyc20/found_gt.csv). Helpers still live in scripts/ (youtube_eval, youtube_heard, ...).
a2o      one A2O hour at the exact sensor position (data/a2o/sites_exact.json, untracked), GPS clock corrected per
         recording, leave one hour out (results/a2o_clock/loho_clocks.json).
eclipse  one Eclipse Soundscapes site, 4 h: the volunteers' point; with gt=True the corrected start of
         results/eclipse_compare/found_gt.csv. The spectrogram is stored next to the audio (float16, about 220 MB per
         site): decoding 4 h of Opus takes about a minute, loading the stored spectrogram about a second.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from earshot import contrast as CT
from earshot.adsb import flights, load_box
from earshot.terrain import elevation

ROOT = Path(__file__).resolve().parents[1]
KEEP = ("prop", "rotor", "unknown", "jet")
A2O = ROOT / "data/a2o"
A2O_CLOCKS = ROOT / "results/a2o_clock/loho_clocks.json"
ECLIPSE = ROOT / "data/eclipse_pilot"
ECLIPSE_ADSB = ROOT / "data/adsb_20240408_conus_low.parquet"
ECLIPSE_HOURS = 4


def decode(path):
    """Audio file -> mono float64 at the contrast test's rate."""
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(CT.FS), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).astype(np.float64)


def _tracks(path, lat, lon, half_km, lo, hi):
    return flights(load_box(str(path), lat, lon, half_km, lo, hi), lat, lon, half_km, lo, hi,
                   ground_m=float(elevation(lat, lon)), keep=KEEP)


def nyc(vid, k):
    """Hour k of nyc20 stream vid."""
    sys.path.insert(0, str(ROOT / "scripts"))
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
    return CT.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS)), segs, O, start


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
