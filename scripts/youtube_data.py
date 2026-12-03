"""YouTube webcam live streams: the data steps (audio comes from scripts/youtube_sources.py).

Data (local only, never in git): batch1 = data/youtube/batch1/data/youtube/audio/<id>.opus (EarthCam archives),
nyc20 = data/youtube/nyc20/audio/<id>.opus (20 streams of one New York railcam, first <= 10 h); start_times.csv
(YouTube release_timestamp), candidates / kept.csv (titles). Camera positions in data/youtube/cams.json (never in git).

  select   keep / drop every downloaded stream with a reason (single fixed camera, daytime, adsb.lol coverage, 2023+,
           audio present) -> results/youtube_eval/selection.csv
  fetch    the adsb.lol globe_history day(s) of each kept stream, streamed (no tarball on disk) into the extractor,
           box around the camera -> data/youtube/adsb/adsb_<day>_<camera>.parquet

These files are what earshot.datasets.nyc reads (with the per-hour clocks of results/youtube_nyc20/clocks.csv).
The old detector's evaluation of these streams (prep, run, rotor, inspect, report) is scripts/archive/youtube_eval.py.

Usage: python -I scripts/youtube_data.py select|fetch [--batch nyc20] [--ids a,b]
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from earshot.adsblol import release_parts, stream_extract  # noqa: E402

YT = ROOT / "data/youtube"
AUDIO = YT / "batch1/data/youtube/audio"
CANDS = YT / "batch1/data/youtube/candidates.csv"
CAMS = YT / "cams.json"
ADSB = YT / "adsb"
WORK = YT / "eval"
OUT = ROOT / "results/youtube_eval"
MAX_H = 4  # hours of audio analysed per stream
BOX_DEG = 1.0  # half side (deg latitude) of the ADS-B box kept by fetch
CAM_KEY = {}  # stream id -> key of its camera in cams.json (default: the id itself)
BATCH = "batch1"
PIECE, SHIFT, SCAN_W, STEP, GAP, CLOSE_M = 3600.0, 7200.0, 9000.0, 16.0, 300.0, 3000.0
NGRID = 17
P = {}

# Decisions for the streams worth a look (camera, time of day, coverage, audio); every other stream is dropped by
# the title rules in `rule_drop`. Audio verdicts come from `prep` QC (levels, spectrogram pictures).
KEEP = {
    "XIe9vQkAd7Q": "Spirit Lake IA: fixed cam, 09:24-13:24 CDT, ambient audio (wind, water)",
    "f67wxtmR7Fs": "Warrenton VA: fixed cam, 08:33-12:33 EDT, quiet ambient audio",
    "eYKEpVMiLDM": "Brown County IN: fixed cam, 09:28-13:28 EDT, loud ambient audio (insects, high gain)",
    "4pyeU98QAEE": "New Orleans balcony: fixed cam, 09:32-13:32 CDT, street ambient",
    "CArHmQtW4CU": "New Orleans balcony: fixed cam, 09:56-13:56 CDT, street ambient",
    "H4LAPceXTfQ": "New Orleans balcony: fixed cam, 08:16-12:16 CDT, street ambient",
    "1BPZdy1kRnw": "Allegiant Stadium: fixed cam, 12:51-16:16 PDT, traffic ambient",
}
DROP = {
    "vTaJjIttrZU": "Greenville giraffe paddock: no audio (constant -95 dB white noise floor)",
    "CZnY66m0Xiw": "Ruidoso NM: no audio (constant -96 dB noise floor)",
    "4Kzf4gZbc60": "Scrub Island BVI: no audio (constant -95 dB noise floor)",
    "LePu-6viUX0": "Rick's Cafe Negril: no audio (constant -93 dB noise floor)",
    "JHpJvvn9hvk": "Andy Warhol FigmentCam: audio gated (1-2 s bursts every ~6 s, 58 % of seconds silent)",
    "VlY0hPrnIUg": "Greenville giraffe barn: indoor cam, audio silent (3 MB for 4 h)",
    "pFebijydkDM": "Fremont Street: audio silent (3 MB for 4 h, -91 dB)",
    "O0du5kMKHMk": "Dublin 2023-12-17: starts 21:26 local, night (and 12 h archive cap: start uncertain)",
    "THpdh5VddvA": "Mississippi bridge demolition: event, audio silent",
    "MSOomqI01uU": "Amazon rainforest Peru: no adsb.lol coverage",
    "EKG1UaTgMeE": "Amazon rainforest Peru: no adsb.lol coverage",
    "ty_9PNJG5pw": "Amazon rainforest Peru: no adsb.lol coverage",
    "jSYFZB_cHOw": "Northeast winter storm: multi-cam montage",
    "dXZmdEYpYKM": "underwater manatee cam; before 2023",
    "oQGO1s75UPo": "goat yoga: event with commentary, 64 min",
    "Izrwa8E8ozc": "hurricane watch: multi-cam, audio silent",
    "nNkSMJP0Tyg": "cherry blossom DC: audio silent (3 MB)",
    "5o59zyi7EyA": "wildfire smoke: multi-cam, audio silent (3 MB)",
    "EvGaSRT82E8": "wildfire smoke NYC: multi-cam, audio silent (3 MB)",
    "POgVGUAxNcs": "wildfire smoke NYC: multi-cam, audio silent (3 MB)",
    "AeNSAOVUbEM": "eclipse (NASA feed): not a fixed cam, audio silent",
    "tEpSiXnqS7w": "eclipse montage: multi-cam",
}
# What the audio holds, from the QC pictures (qc_spec.png, passes.png) and levels: by eye, recorded with the numbers.
AUDIO_VERDICT = {
    "XIe9vQkAd7Q": "ambient (wind, water); usable, but no prop or helicopter within 3 km in the 4 h",
    "f67wxtmR7Fs": "dead: stationary noise only (level IQR 0.2 dB); a BE58 at 543 m slant leaves no trace",
    "eYKEpVMiLDM": "loud ambient (insects, high gain); 1 close pass only",
    "4pyeU98QAEE": "street ambient with crowd / music bursts; helicopter (H60 at 177 m) audible as a broadband burst, not tonal",
    "CArHmQtW4CU": "street ambient with crowd / music bursts; helicopter (EC35) audible as a broadband burst",
    "H4LAPceXTfQ": "street ambient with crowd / music bursts",
    "1BPZdy1kRnw": "traffic ambient; EC130 tours show fenestron Doppler combs at 200-1500 Hz (outside the 40-450 Hz tonal band)",
}
DEAD = {"f67wxtmR7Fs"}  # no live microphone signal: left out of the detection fractions


def rule_drop(title, t0):
    t = title.lower()
    for pat, why in ((r"new year|nye", "New Year's Eve: night, crowd, multi-cam"), (r"webcam championship", "Webcam Championship: montage"),
                     (r"parade", "parade: event, commentary"), (r"firework|independence|4th of july|fourth of july", "fireworks: night, montage"),
                     (r"st\.? patrick", "St Patrick's Day: event, multi-cam"), (r"tribute in light", "Tribute in Light: night"),
                     (r"artemis|launch", "launch replay: commentary"), (r"hallmark", "Hallmark: rolling cams, before 2023"),
                     (r"hurricane", "hurricane coverage: before 2023 / multi-cam")):
        if re.search(pat, t):
            return why
    if datetime.fromtimestamp(t0, timezone.utc).year < 2023:
        return "before 2023: no adsb.lol globe_history"
    return "not a fixed single-camera daytime stream"


def configure(batch):
    """Point the module at a batch of streams. batch1: the EarthCam archives (KEEP / DROP above). nyc20: 20 finished
    streams of one fixed camera (EIGHTYSGUY railcam, Spuyten Duyvil, New York; first <= 10 h of each), all kept;
    ids and titles from data/youtube/channels/kept.csv (cam nyc_spuyten_duyvil), one camera entry in cams.json."""
    global AUDIO, CANDS, WORK, OUT, MAX_H, BOX_DEG, BATCH
    BATCH = batch
    if batch == "batch1":
        return
    if batch != "nyc20":
        raise SystemExit(f"unknown batch {batch}")
    AUDIO, CANDS = YT / "nyc20/audio", YT / "channels/kept.csv"
    WORK, OUT = YT / "eval_nyc20", ROOT / "results/youtube_nyc20"
    MAX_H, BOX_DEG = 10, 0.3  # the score reads +-10.5 km (+6 km margin): +-0.3 deg is ample and keeps files small
    KEEP.clear()
    DROP.clear()
    for vid in sorted(starts(), key=lambda i: starts()[i][0]):
        KEEP[vid] = "EIGHTYSGUY Spuyten Duyvil railcam: fixed cam, ambient sound (ear-checked), first <= 10 h"
        CAM_KEY[vid] = "nyc_spuyten_duyvil"
    AUDIO_VERDICT.clear()
    DEAD.clear()


def cam_of(vid):
    return cams()[CAM_KEY.get(vid, vid)]


def starts():
    """id -> (release_timestamp, stream duration s); the file is id,start_ts,duration with or without a header."""
    rows = [r for r in csv.reader(open(AUDIO / "start_times.csv")) if len(r) >= 3 and r[1].strip().isdigit()]
    return {r[0]: (int(r[1]), int(r[2])) for r in rows}


def titles():
    return {r["id"]: r["title"] for r in csv.DictReader(open(CANDS))}


def cams():
    return {k: v for k, v in json.load(open(CAMS)).items() if not k.startswith("_")}


def kept(a):
    return [i for i in KEEP if not a.ids or i in a.ids]


def audio_seconds(vid):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(AUDIO / f"{vid}.opus")],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


# ---------------------------------------------------------------- select


def days_of(vid):
    """UTC days whose traffic the stream needs: its 4 h, the clock scan and the 2 h null on both sides."""
    t0, _ = starts()[vid]
    dur = min(audio_seconds(vid), MAX_H * PIECE)
    lo, hi = t0 - SCAN_W - 2400, t0 + dur + SCAN_W + 2400
    d = [datetime.fromtimestamp(t, timezone.utc).strftime("%Y.%m.%d") for t in np.arange(lo, hi + 1, 3600.0)]
    return sorted(set(d))


def cmd_select(a):
    st, ti = starts(), titles()
    rows = []
    for vid, (t0, dur) in sorted(st.items(), key=lambda x: -x[1][0]):
        keep = vid in KEEP
        why = KEEP.get(vid) or DROP.get(vid) or rule_drop(ti.get(vid, ""), t0)
        days = ""
        if keep:
            dd = days_of(vid)
            have = [bool(release_parts(d)) for d in dd]
            days = " ".join(f"{d}{'' if h else '(missing)'}" for d, h in zip(dd, have))
            if not all(have):
                keep, why = False, why + "; adsb.lol day missing"
        rows.append(dict(id=vid, title=ti.get(vid, ""), start_utc=datetime.fromtimestamp(t0, timezone.utc).strftime("%Y-%m-%d %H:%M"),
                         stream_h=round(dur / 3600, 2), keep_candidate=keep, reason=why, adsb_days=days))
        print(vid, "KEEP" if keep else "drop", why, days, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "selection.csv", index=False)


# ---------------------------------------------------------------- fetch


def adsb_files(vid):
    # one file per (day, camera): streams of the same camera share their days
    return [ADSB / f"adsb_{d.replace('.', '')}_{CAM_KEY.get(vid, vid)}.parquet" for d in days_of(vid)]


def cmd_fetch(a):
    C = cams()
    ADSB.mkdir(parents=True, exist_ok=True)
    for vid in kept(a):
        c = C[CAM_KEY.get(vid, vid)]
        dlon = BOX_DEG / np.cos(np.radians(c["lat"]))
        bbox = f"{c['lat'] - BOX_DEG:.3f},{c['lat'] + BOX_DEG:.3f},{c['lon'] - dlon:.3f},{c['lon'] + dlon:.3f}"
        for day, f in zip(days_of(vid), adsb_files(vid)):
            if f.exists():
                continue
            tic = time.time()
            stream_extract(release_parts(day), f, bbox)
            n = len(pd.read_parquet(f, columns=["hex"]))
            print(f"{vid} {day}: {n} points in {time.time() - tic:.0f} s", flush=True)


def n_hours(vid):
    return int(min(audio_seconds(vid), MAX_H * PIECE + 1) // PIECE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "fetch"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--batch", default="batch1", choices=["batch1", "nyc20"])
    a = ap.parse_args()
    a.ids = [x for x in a.ids.split(",") if x]
    os.chdir(ROOT)
    configure(a.batch)
    dict(select=cmd_select, fetch=cmd_fetch)[a.cmd](a)


if __name__ == "__main__":
    main()
