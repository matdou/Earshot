"""Finished YouTube webcam live streams (EarthCam): are they a usable source of real flybys, with a known place and time?

Data (local only, never in git): data/youtube/batch1/data/youtube/audio/<id>.opus (mono 16 kHz, first <= 4 h of each
stream), start_times.csv (YouTube release_timestamp), candidates.csv (titles). Camera positions are estimates from
public knowledge of the EarthCam location named in the title, each with an honest uncertainty radius, in
data/youtube/cams.json (never in git). Everything written to results/ is an offset in metres, never a coordinate.

Steps (each resumable; caches under data/youtube/eval/):
  select   keep / drop every downloaded stream with a reason (single fixed camera, daytime, adsb.lol coverage, 2023+,
           audio present) -> results/youtube_eval/selection.csv
  fetch    the adsb.lol globe_history day(s) of each kept stream, streamed (no tarball on disk) into the extractor,
           box +-1 deg around the camera -> data/youtube/adsb/adsb_<day>_<id>.parquet
  prep     audio cut into whole hours: spectrogram (2 kHz, earshot.audio), loudness peaks (8 kHz), audio QC
           (level, silent share, spectrogram picture of 10 min) -> data/youtube/eval/<id>/h<k>/
  run      per stream:
           clock  score (earshot.locate.full_score, each hour's own chance table) at the estimated camera position for
                  clock offsets -2.5 h .. +2.5 h in 16 s steps (each tonal test scans +-10 s). Verify = rank of the
                  stated time (offset 0) among offsets >= 5 min away (summed over hours, and per hour); the same
                  rank at offsets +-2 h is the wrong-time null. The best offset is the measured clock.
           locate +-R box (R = the position's uncertainty, 17 x 17 grid) at the stated time, at the measured clock
                  if it differs, and at the stated time + 2 h (null). Leave one hour out (scripts/a2o_locate.py): the
                  place chosen on the other hours, ranked in the left-out hour's map; hour confirmed if rank <= 0.05,
                  stream placed if >= 3 hours and >= 3/4 of its hours confirm.
           passes predicted props / helicopters with closest approach <= 3 km of the estimate per hour, tested
                  (tonal test, z > 4) from the estimate and from the leave-one-hour-out place -> flybys.
  rotor    helicopter / broadband tests of every close pass (earshot.rotor features saved by prep): heard at the stated
           clock and at the +-2 h nulls (also with the clock searched in +-5 min), clock-scan verify and locate with the
           same nulls -> rotor_passes.csv (non-jets), rotor_summary.json
  report   results/youtube_eval/per_video.csv, flybys.csv, summary.json

  --batch nyc20: 20 streams of one New York camera (data/youtube/nyc20/audio, first <= 10 h, cams.json key
  nyc_spuyten_duyvil), results in results/youtube_nyc20/. Low disk: prep --only-ready, run --drop-spec.

  inspect  spectrogram of the closest predicted passes of each stream (by eye: is anything audible?)

Usage: python scripts/youtube_eval.py select|fetch|prep|run|rotor|inspect|report [--batch nyc20] [--ids a,b] [--procs 4]
Run Python reading the downloaded files with -I (python -I scripts/youtube_eval.py ...): they are untrusted data.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from earshot import evidence as ev  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.adsb import _load_icao_table, engine_class, flights, load_box  # noqa: E402
from earshot.audio import Spectrogram, decode, spectrogram  # noqa: E402
from earshot.config import AudioConfig  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot import rotor  # noqa: E402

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
def release_parts(day):
    """URLs of the adsb.lol globe_history archive of a day (.tar or .tar.aa, .tar.ab, ...); [] if there is none."""
    y = day[:4]
    stem = f"v{day}-planes-readsb-prod-0"
    base = f"https://github.com/adsblol/globe_history_{y}/releases/download/{stem}/{stem}"

    def ok(url):
        for att in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60):
                    return True
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return False
            except urllib.error.URLError:
                pass
            time.sleep(2 ** att)
        raise RuntimeError(f"cannot reach {url}")
    if ok(base + ".tar"):
        return [base + ".tar"]
    parts = []
    for i in range(26):
        u = f"{base}.tar.a{chr(97 + i)}"
        if not ok(u):
            break
        parts.append(u)
    return parts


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
def stream_extract(urls, out, bbox, max_alt=15000):
    """Pipe the archive parts (resuming a broken transfer with a Range request) into scripts/extract_adsblol.py."""
    fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".parquet")
    os.close(fd)
    env = dict(os.environ, BBOX=bbox, MAX_ALT=str(max_alt))
    log = open(str(out) + ".log", "w")
    try:
        with subprocess.Popen([sys.executable, "-I", str(HERE / "extract_adsblol.py"), tmp], stdin=subprocess.PIPE, env=env,
                              stdout=log, stderr=log) as proc:
            try:
                for url in urls:
                    got, att = 0, 0
                    while True:
                        try:
                            hdr = {"User-Agent": "python-urllib"} | ({"Range": f"bytes={got}-"} if got else {})
                            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                                if got and r.status != 206:
                                    raise RuntimeError("server ignored Range")
                                while chunk := r.read(1 << 20):
                                    proc.stdin.write(chunk)
                                    got += len(chunk)
                            break
                        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                            att += 1
                            if att > 8:
                                raise
                            print(f"  retry {url[-7:]} at {got} bytes: {e}", flush=True)
                            time.sleep(min(60, 2 ** att))
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"extract failed ({proc.returncode}), see {out}.log")
        os.replace(tmp, out)
    finally:
        log.close()
        if os.path.exists(tmp):
            os.unlink(tmp)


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


# ---------------------------------------------------------------- prep
def hour_dir(vid, k):
    return WORK / vid / f"h{k}"


def n_hours(vid):
    return int(min(audio_seconds(vid), MAX_H * PIECE + 1) // PIECE)


def qc_picture(x8, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal
    f, t, Z = signal.spectrogram(x8[: 600 * 8000], 8000, nperseg=2048, noverlap=1024)
    plt.figure(figsize=(12, 4))
    plt.pcolormesh(t / 60, f, 10 * np.log10(Z + 1e-14), shading="auto", vmin=np.percentile(10 * np.log10(Z + 1e-14), 5),
                   vmax=np.percentile(10 * np.log10(Z + 1e-14), 99.5))
    plt.ylim(0, 4000)
    plt.xlabel("min")
    plt.ylabel("Hz")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close()


def prep_hour(vid, k):
    d = hour_dir(vid, k)
    if (d / "piece.json").exists():
        return json.load(open(d / "piece.json"))["qc"]
    d.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(k * PIECE), "-t", str(PIECE), "-i", str(AUDIO / f"{vid}.opus"),
           "-ac", "1", "-ar", "8000", "-f", "f32le", "-"]
    x8 = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).astype(np.float64)
    from scipy.signal import resample_poly
    cfg = AudioConfig()
    x2 = resample_poly(x8, cfg.target_fs, 8000).astype(np.float32)
    spectrogram(x2, cfg).save(str(d / "spec.npz"))
    Loudness.from_audio(x8, 8000).save(str(d / "loudness.npz"))
    np.savez(d / "rotor.npz", **rotor.features(x8, 8000))
    fr = x8[: len(x8) // 8000 * 8000].reshape(-1, 8000)
    rms = np.sqrt((fr ** 2).mean(1))
    from scipy import signal
    f, pxx = signal.welch(x8, 8000, nperseg=4096)
    band = lambda lo, hi: 10 * np.log10(pxx[(f >= lo) & (f < hi)].mean() + 1e-20)
    q = dict(hour=k, rms_db=round(float(20 * np.log10(np.sqrt((x8 ** 2).mean()) + 1e-12)), 1),
             silent_share=round(float((rms < 1e-4).mean()), 3),
             db_40_450=round(band(40, 450), 1), db_450_2k=round(band(450, 2000), 1), db_2k_4k=round(band(2000, 4000), 1),
             # music / speech make the level swing second to second; wind and traffic are steadier
             level_iqr_db=round(float(np.subtract(*np.percentile(20 * np.log10(rms + 1e-9), [75, 25]))), 1))
    if k == 1:
        qc_picture(x8, WORK / vid / "qc_spec.png", vid)
    json.dump(dict(offset_s=k * PIECE, seconds=len(x8) / 8000, qc=q), open(d / "piece.json", "w"))
    print(vid, "hour", k, q, flush=True)
    return q


def cmd_prep(a):
    ids = [i for i in KEEP if not a.ids or i in a.ids]
    if a.only_ready:  # low disk: spectrograms only for streams whose ADS-B days are on disk (run can use them at once)
        ids = [i for i in ids if all(f.exists() for f in adsb_files(i))]
    jobs = [(vid, k) for vid in ids for k in range(n_hours(vid))]
    with mp.get_context("fork").Pool(a.procs) as pool:
        qs = pool.starmap(prep_hour, jobs, chunksize=1)
    for vid in ids:
        json.dump([q for (v, _), q in zip(jobs, qs) if v == vid], open(WORK / vid / "qc.json", "w"))


# ---------------------------------------------------------------- run
def load(vid, audio=True):
    from earshot.terrain import elevation
    c, (t_start, _) = cam_of(vid), starts()[vid]
    R = max(1000.0, 1000.0 * c["radius_km"])
    half = R / 1000.0 + 9.0
    try:
        ground = float(elevation(c["lat"], c["lon"]))
    except Exception:
        ground = 0.0
    nh = n_hours(vid)
    lo, hi = t_start - SCAN_W - 2300, t_start + nh * PIECE + SCAN_W + 2300
    df = pd.concat([load_box(str(f), c["lat"], c["lon"], half, lo, hi) for f in adsb_files(vid)], ignore_index=True)
    segs = flights(df, c["lat"], c["lon"], half, lo, hi, ground_m=ground, keep=("prop", "rotor", "unknown", "jet")) if len(df) else []
    props = [x for x in segs if engine_class(x.type) != "jet"]
    jets = [x for x in segs if engine_class(x.type) == "jet"]
    P.clear()
    _SEL.clear()  # keyed by (hour, clock): must not carry over from another stream
    P.update(R=R, props=props, jets=jets, t_start=t_start, n=nh,
             ps=(np.array([x.t[0] for x in props]), np.array([x.t[-1] for x in props])),
             js=(np.array([x.t[0] for x in jets]), np.array([x.t[-1] for x in jets])))
    for k in range(nh if audio else 0):
        d = hour_dir(vid, k)
        sp = Spectrogram.load(str(d / "spec.npz"))
        P[k] = dict(sp=sp, logpow=np.log(np.maximum(sp.W, 1e-3)), ld=Loudness.load(str(d / "loudness.npz")),
                    t0=t_start + k * PIECE, dur=float(sp.t[-1]))


def chance(k, vid):
    f = hour_dir(vid, k) / "chance.json"
    if not f.exists():
        p = P[k]
        json.dump(L.calibrate_chance(p["sp"], p["logpow"], P["props"], p["t0"] - 1800, p["t0"] + 1800), open(f, "w"), default=float)
    return json.load(open(f))["table"]


_SEL = {}


def _sel(k, clock):
    """Pieces overlapping hour k (+-10 min) at this clock. Segments are per stream here (P["props"], with their time
    bounds in P["ps"]); p = P[k] only gives the hour's start and length (a2o_locate keeps segments per hour instead)."""
    key = (k, round(clock, 1))
    if key not in _SEL:
        if len(_SEL) > 2000:
            _SEL.clear()
        p = P[k]
        a, b = p["t0"] + clock - 600.0, p["t0"] + clock + p["dur"] + 600.0
        pick = lambda g, s: [x for x, t0, t1 in zip(g, *s) if t1 >= a and t0 <= b]
        _SEL[key] = (pick(P["props"], P["ps"]), pick(P["jets"], P["js"]))
    return _SEL[key]


def score(job):
    k, x, y, clock = job
    p = P[k]
    props, jets = _sel(k, clock)
    return float(L.full_score(p["sp"], p["logpow"], p["ld"], props, jets, np.array([x, y, 1.5]), p["t0"] + clock, p_chance=p["pc"])[0])


def grid(R):
    xs = np.linspace(-R, R, NGRID)
    return np.array([(x, y) for y in xs for x in xs])


def loo(M, g):
    ps, places = [], []
    for k in range(len(M)):
        j = int(np.argmax(M.sum(0) - M[k]))
        ps.append(float((1 + np.sum(M[k] >= M[k, j])) / (M.shape[1] + 1)))
        places.append(g[j].tolist())
    return ps, g[int(np.argmax(M.sum(0)))].tolist(), places


def rank_at(S, cs, c, gap=GAP):
    """Rank p of the score at clock c among clocks >= gap away (permutation over wrong times)."""
    i = int(np.argmin(np.abs(cs - c)))
    other = np.abs(cs - c) >= gap
    return float((1 + np.sum(S[other] >= S[i])) / (other.sum() + 1))


CLOCK_W = 300.0  # the stated start is trusted to +-5 min (stream ingest latency); the clock is measured inside it


def window_p(tot, cs, c0):
    """Verify with the clock searched: best score within +-CLOCK_W of c0, ranked among the bests of the same search in
    windows centred >= 2 x CLOCK_W from c0 (wrong times, search included). c0 = 0 gives clock_stats' p_window; c0 = +-2 h
    is its null."""
    win = lambda c: tot[np.abs(cs - c) <= CLOCK_W + 1e-6].max()
    centres = [c for c in c0 + np.arange(-2 * SCAN_W, 2 * SCAN_W + 1, 2 * CLOCK_W)
               if abs(c - c0) >= 2 * CLOCK_W - 1e-6 and cs[0] <= c - CLOCK_W + 1e-6 and c + CLOCK_W <= cs[-1] + 1e-6]
    m0 = win(c0)
    return float((1 + sum(win(c) >= m0 for c in centres)) / (len(centres) + 1))


def clock_stats(S, cs):
    """Clock from the scan S (clocks x hours) at the estimate. Within +-CLOCK_W of the stated start the best clock is
    taken; it is tested against the same search in 2 x CLOCK_W windows centred >= 2 x CLOCK_W away (wrong times,
    search included): p_window = rank of the central window's best among all windows' bests. Verify: rank of the
    stated time (and of the +-2 h nulls) among clocks >= GAP away, summed over hours and per hour."""
    tot = S.sum(1)
    win = lambda c0: tot[np.abs(cs - c0) <= CLOCK_W + 1e-6]
    centres = [c0 for c0 in np.arange(-SCAN_W + CLOCK_W, SCAN_W - CLOCK_W + 1, 2 * CLOCK_W) if abs(c0) >= 2 * CLOCK_W - 1e-6]
    mids = np.array([win(c0).max() for c0 in centres])
    m0 = win(0.0).max()
    inw = np.abs(cs) <= CLOCK_W + 1e-6
    ig = int(np.argmax(tot))
    return dict(best_window_s=float(cs[inw][int(np.argmax(tot[inw]))]), score_window=float(m0),
                p_window=float((1 + np.sum(mids >= m0)) / (len(mids) + 1)), n_windows=len(mids),
                best_global_s=float(cs[ig]), score_global=float(tot[ig]),
                score_global_2nd_outside_5min=float(tot[np.abs(cs - cs[ig]) >= GAP].max()),
                score_0=float(tot[np.argmin(np.abs(cs))]),
                verify_p_true=rank_at(tot, cs, 0.0), verify_p_null=[rank_at(tot, cs, -SHIFT), rank_at(tot, cs, SHIFT)],
                verify_hours_true=[rank_at(S[:, k], cs, 0.0) for k in range(S.shape[1])],
                verify_hours_null=[[rank_at(S[:, k], cs, c) for k in range(S.shape[1])] for c in (-SHIFT, SHIFT)])


def kind_of(t):
    rec = _load_icao_table().get((t or "").strip().upper())
    return f"{rec[2]}{rec[1]}{rec[0]}" if rec else ""


LOUD_W = 60.0


def passes(k, O, clock, where):
    """Predicted close passes (closest approach <= CLOSE_M of the estimate, heard inside hour k at this clock), the
    tonal test of each from O, and the nearest broadband loudness peak (earshot.loudness; helicopters are broadband)
    to the predicted heard closest approach: peak_dt_s = peak time - predicted time (within +-LOUD_W, else NaN)."""
    p = P[k]
    start = p["t0"] + clock
    props, _ = _sel(k, clock)
    tested = {e[4]: e for e in L.prop_tests(p["sp"], p["logpow"], props, np.array([O[0], O[1], 1.5]), start)[0]}
    rows = []
    for seg in props:
        h = np.hypot(*seg.xyz[:, :2].T)
        i = int(np.argmin(h))
        tc = seg.t[i] - start
        if h[i] > CLOSE_M or not (0 <= tc < p["dur"]):
            continue
        e = tested.get(seg.source or seg.hex)
        slant = float(np.linalg.norm(seg.xyz[i] - np.array([O[0], O[1], 1.5])))
        dt = p["ld"].peaks - (tc + slant / L.C)
        dt = dt[np.abs(dt) <= LOUD_W]
        rows.append(dict(hour=k, where=where, slant_m=round(slant), peak_dt_s=float(dt[np.argmin(np.abs(dt))]) if len(dt) else np.nan, hex=seg.hex, type=seg.type, kind=kind_of(seg.type), cpa_from_estimate_m=round(float(h[i])),
                         alt_m=round(float(seg.xyz[i, 2])), range_m=round(float(e[2])) if e else np.nan,
                         z=round(float(e[1]), 2) if e else np.nan, found=int(e is not None and e[1] > L.Z_FOUND),
                         shift_s=float(ev.SLACK_SHIFTS[int(np.argmax(e[5]))]) if e else np.nan,
                         p_law=round(float(L.p_heard(e[2])), 3) if e else np.nan,
                         tested=int(e is not None)))
    # one row per aircraft (circling aircraft are split into pieces)
    best = {}
    for r in rows:
        if r["hex"] not in best or (r["z"] if r["z"] == r["z"] else -9) > (best[r["hex"]]["z"] if best[r["hex"]]["z"] == best[r["hex"]]["z"] else -9):
            best[r["hex"]] = r
    return list(best.values())


def run_one(vid, procs):
    f = WORK / vid / "result.json"
    if f.exists():
        return
    load(vid)
    with mp.get_context("fork").Pool(procs) as pool:
        tabs = pool.starmap(chance, [(k, vid) for k in range(P["n"])])
    for k in range(P["n"]):
        P[k]["pc"] = np.array(tabs[k])
    n = P["n"]
    res = dict(id=vid, n_hours=n, R_m=P["R"], n_props_box=len(P["props"]), n_jets_box=len(P["jets"]))
    with mp.get_context("fork").Pool(procs) as pool:
        # clock scan at the estimate
        cf = WORK / vid / "clock_scan.npy"
        cs = np.arange(-SCAN_W, SCAN_W + 1, STEP)
        if cf.exists():
            S = np.load(cf)
        else:
            S = np.array(pool.map(score, [(k, 0.0, 0.0, float(c)) for c in cs for k in range(n)], chunksize=8)).reshape(len(cs), n)
            np.save(cf, S)
        tot = S.sum(1)
        res["clock"] = clock_stats(S, cs)
        cw = res["clock"]["best_window_s"]
        fine = cw + np.arange(-8.0, 8.1, 2.0)
        v = np.array(pool.map(score, [(k, 0.0, 0.0, float(c)) for c in fine for k in range(n)])).reshape(len(fine), n).sum(1)
        cbest = float(fine[int(np.argmax(v))])
        res["clock"].update(best_s=cbest, score_best=float(v.max()))
        c = res["clock"]
        print(f"{vid} clock: best within +-{CLOCK_W:.0f} s {cbest:+.0f} s (score {v.max():.1f}, at 0: {c['score_0']:.1f}, p {c['p_window']:.3f}); "
              f"best over +-{SCAN_W / 3600:.1f} h {c['best_global_s']:+.0f} s ({c['score_global']:.1f}); "
              f"verify p {c['verify_p_true']:.3f} null " + " ".join(f"{q:.3f}" for q in c["verify_p_null"]), flush=True)
        g = grid(P["R"])
        clocks = [("true", 0.0), ("null", SHIFT)]
        if abs(cbest) > ev.TIME_SLACK and res["clock"]["p_window"] <= 0.05:
            clocks += [("measured", cbest), ("measured_null", cbest + SHIFT)]
        for name, clock in clocks:
            mf = WORK / vid / f"map_{name}.npy"
            if mf.exists():
                M = np.load(mf)
            else:
                M = np.array(pool.map(score, [(k, x, y, clock) for k in range(n) for x, y in g], chunksize=16)).reshape(n, len(g))
                np.save(mf, M)
            ps, best, places = loo(M, g)
            conf = int(sum(q <= 0.05 for q in ps))
            res[name] = dict(clock_s=clock, ranks=ps, hours_confirmed=conf, placed=bool(conf >= 3 and conf >= 0.75 * n),
                             best_offset_m=best, loo_offset_m=places, max_sum=float(M.sum(0).max()))
            print(f"{vid} locate {name} ({clock:+.0f} s): ranks " + " ".join(f"{q:.3f}" for q in ps) +
                  f"; best ({best[0]:+.0f}, {best[1]:+.0f}) m", flush=True)
    # passes: at the estimate (stated time) and at the leave-one-hour-out place of the clock in use
    use = "measured" if "measured" in res else "true"
    fl = []
    for k in range(n):
        fl += passes(k, (0.0, 0.0), 0.0, "estimate")
        if use == "measured":
            fl += passes(k, (0.0, 0.0), res["measured"]["clock_s"], "estimate_measured_clock")
        fl += passes(k, res[use]["loo_offset_m"][k], res[use]["clock_s"], "loo_place")
        fl += passes(k, (0.0, 0.0), -SHIFT, "estimate_null_m2h") + passes(k, (0.0, 0.0), SHIFT, "estimate_null_p2h")
    res["flybys"] = fl
    json.dump(res, open(f, "w"), default=float)
    h = pd.DataFrame(fl)
    if len(h):
        e = h[h["where"] == "estimate"]
        print(f"{vid}: {len(e)} close passes predicted, {int(e.found.sum())} heard at the estimate; "
              f"{int(h[h['where'] == 'loo_place'].found.sum())} at the leave-one-out place", flush=True)


def cmd_run(a):
    for vid in kept(a):
        if all(f.exists() for f in adsb_files(vid)) and (hour_dir(vid, 0) / "piece.json").exists():
            run_one(vid, a.procs)
            if a.drop_spec:  # 44 MB per hour: the later steps (report, rotor) read result.json and the small caches
                for k in range(n_hours(vid)):
                    (hour_dir(vid, k) / "spec.npz").unlink(missing_ok=True)
        else:
            print(vid, "skipped: ADS-B or audio not ready", flush=True)


def cmd_inspect(a):
    """Spectrogram (raw power, 0-1.5 kHz, 8 kHz audio) +-90 s around the closest predicted passes of each stream, with
    the predicted heard closest-approach time marked: is anything audible at all? -> data/youtube/eval/<id>/passes.png"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal
    for vid in kept(a):
        f = WORK / vid / "result.json"
        if not f.exists():
            continue
        fl = [r for r in json.load(open(f))["flybys"] if r["where"] == "estimate" and r["tested"]]
        fl = sorted(fl, key=lambda r: r["range_m"])[:6]
        if not fl:
            continue
        load(vid)
        fig, axs = plt.subplots(len(fl), 1, figsize=(10, 2.3 * len(fl)), squeeze=False)
        for ax, r in zip(axs[:, 0], fl):
            t0k = P["t_start"] + r["hour"] * PIECE
            cpa = lambda x: x.t[int(np.argmin(np.hypot(*x.xyz[:, :2].T)))]
            seg = min((x for x in P["props"] if x.hex == r["hex"] and t0k <= cpa(x) < t0k + PIECE),
                      key=lambda x: np.hypot(*x.xyz[:, :2].T).min())
            i = int(np.argmin(np.hypot(*seg.xyz[:, :2].T)))
            th = seg.t[i] + r["range_m"] / L.C - P["t_start"]
            lo = max(0.0, th - 90)
            cmd = ["ffmpeg", "-loglevel", "error", "-ss", f"{lo:.1f}", "-t", "180", "-i", str(AUDIO / f"{vid}.opus"),
                   "-ac", "1", "-ar", "8000", "-f", "f32le", "-"]
            x = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).astype(float)
            fr, t, Z = signal.spectrogram(x, 8000, nperseg=8192, noverlap=6144)
            m = fr <= 1500
            Lg = 10 * np.log10(Z[m] + 1e-16)
            ax.pcolormesh(t + lo - th, fr[m], Lg, shading="auto", vmin=np.percentile(Lg, 20), vmax=np.percentile(Lg, 99.7))
            ax.axvline(0, color="w", lw=0.8, ls="--")
            ax.set_title(f"{vid} {r['type']} slant {r['range_m']} m, alt {r['alt_m']} m, z {r['z']}", fontsize=8)
        axs[-1, 0].set_xlabel("s from predicted heard closest approach")
        plt.tight_layout()
        plt.savefig(WORK / vid / "passes.png", dpi=60)
        plt.close()
        print(vid, "passes.png", flush=True)


# ---------------------------------------------------------------- rotor (helicopter / broadband detectors)
# The tonal test looks for a falling propeller tone in 40-450 Hz; helicopters are mostly broadband (blade slap, main
# rotor thump) with an envelope modulated at the blade-passage rate. Three tests of a predicted pass, each reading the
# features saved by prep (earshot.rotor, 0.5 s frames), at the predicted heard closest approach th (+-ROTOR_W):
#   loud_<band>  rise of the band level over its local background (median 60-300 s away), bands 50-200 / 200-1000 /
#                1000-3500 Hz
#   mod          rise of the blade-passage modulation (envelope line at 9-32 Hz over the envelope spectrum)
#   loud_or_mod  either of loud_mid and mod (each at its own threshold)
# The threshold of each test is the 95th percentile of the same statistic at every frame of the stream (random times,
# no ADS-B used): a test fires by chance about 5 % of the time. Heard = fires at the stated clock; the wrong-time
# null is the same test of the passes predicted at clock -2 h and +2 h (other aircraft, same audio). Verify: the
# score sum over passes of the log likelihood ratio (heard 0.5 against chance 0.05) at every clock of the +-2.5 h
# scan; rank of the stated clock among clocks >= 5 min away, and the same rank at +-2 h (null). Locate: the same
# score on the +-R grid, leave one hour out, null at clock +2 h.
ROTOR_W, ROTOR_Q = 20.0, 95.0
DETS = ("loud_lo", "loud_mid", "loud_hi", "mod")
P1, P0 = 0.5, 0.05
LLR_HIT, LLR_MISS = np.log(P1 / P0), np.log((1 - P1) / (1 - P0))
LOW_M = 1500.0  # "low": height above the camera at closest approach


def rotor_timeline(vid):
    """Excess series E[d] (dB above the local background, max within +-ROTOR_W) on the 0.5 s grid of the whole
    stream (hour k at k * 3600 s), and the chance threshold of each test."""
    from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
    n = n_hours(vid)
    F = [np.load(hour_dir(vid, k) / "rotor.npz") for k in range(n)]
    per = int(PIECE / rotor.HOP)
    band = np.concatenate([f["band_db"][:, :per] for f in F], axis=1).astype(float)
    mod = np.concatenate([f["mod_db"][:per] for f in F]).astype(float)
    series = dict(loud_lo=band[0], loud_mid=band[1], loud_hi=band[2], mod=mod)
    w = int(ROTOR_W / rotor.HOP)
    ring = np.ones(int(2 * 300 / rotor.HOP) + 1, bool)
    c = len(ring) // 2
    ring[c - int(60 / rotor.HOP): c + int(60 / rotor.HOP) + 1] = False
    E, thr = {}, {}
    for d, x in series.items():
        sm = uniform_filter1d(x, int(4 / rotor.HOP), mode="nearest")
        # median of the ring on a 2 s sub-grid (the background moves slowly), then back to 0.5 s
        sub = 4
        base = median_filter(sm[::sub], footprint=ring[::sub], mode="nearest")
        base = np.repeat(base, sub)[: len(sm)]
        E[d] = maximum_filter1d(sm, 2 * w + 1, mode="nearest") - base
        thr[d] = float(np.percentile(E[d], ROTOR_Q))
    return E, thr


def _cpa_table(segs, O, t_start):
    """One row per aircraft (closest piece): horizontal closest approach from O, height, slant, heard time (s from the
    stated start)."""
    out = {}
    for seg in segs:
        xy = seg.xyz[:, :2] - np.asarray(O[:2])
        h = np.hypot(*xy.T)
        i = int(np.argmin(h))
        if h[i] > CLOSE_M:
            continue
        sl = float(np.hypot(h[i], seg.xyz[i, 2] - 1.5))
        th = float(seg.t[i] + sl / L.C - t_start)
        key = (seg.hex, round(th / 600))  # an aircraft passing twice more than 10 min apart counts twice
        if key not in out or h[i] < out[key][1]:
            out[key] = (seg, float(h[i]), float(seg.xyz[i, 2]), sl, th)
    return list(out.values())


def cls_of(t):
    k = kind_of(t)
    if k[:1] in ("H", "G") or engine_class(t) == "rotor":
        return "rotor"
    if engine_class(t) == "jet" or k[-1:] == "J":
        return "jet"
    if k[:1] in ("L", "A") and k[-1:] in ("P", "T"):
        return "prop"
    return "other"


def _det(E, thr, th):
    i = np.clip((np.asarray(th) / rotor.HOP).astype(int), 0, len(E["mod"]) - 1)
    hit = {d: E[d][i] >= thr[d] for d in DETS}
    hit["loud_or_mod"] = hit["loud_mid"] | hit["mod"]
    return hit, {d: E[d][i] for d in DETS}


def rotor_one(vid):
    f = WORK / vid / "rotor_result.json"
    if f.exists():
        return json.load(open(f))
    load(vid, audio=False)
    E, thr = rotor_timeline(vid)
    dur = len(E["mod"]) * rotor.HOP
    t_start, R = P["t_start"], P["R"]
    segs = P["props"] + P["jets"]
    rows = []
    tab = _cpa_table(segs, (0.0, 0.0), t_start)
    th_abs = np.array([r[4] for r in tab])
    cl = np.array([cls_of(r[0].type) for r in tab])
    low = np.array([r[2] <= LOW_M for r in tab])
    # heard at the stated clock and at the +-2 h nulls (passes predicted at that clock). Variant "searched": the clock
    # in each +-5 min window (stated, -2 h, +2 h) is the best of the full-score clock scan (clock_scan.npy), so the
    # stream's own start latency is absorbed and the nulls get the same search
    cs = np.arange(-SCAN_W, SCAN_W + 1, STEP)
    tot = np.load(WORK / vid / "clock_scan.npy").sum(1)
    wbest = lambda c0: float(cs[np.abs(cs - c0) <= CLOCK_W + 1e-6][int(np.argmax(tot[np.abs(cs - c0) <= CLOCK_W + 1e-6]))])
    for name, c, variant in [(n, c0, "stated") for n, c0 in (("true", 0.0), ("null_m2h", -SHIFT), ("null_p2h", SHIFT))] + \
                            [(n, wbest(c0), "searched") for n, c0 in (("true", 0.0), ("null_m2h", -SHIFT), ("null_p2h", SHIFT))]:
        th = th_abs - c
        m = (th >= ROTOR_W) & (th < dur - ROTOR_W)
        hit, ex = _det(E, thr, th[m])
        for j, r in enumerate(np.array(tab, dtype=object)[m]):
            seg, h, alt, sl, t = r
            rows.append(dict(id=vid, variant=variant, clock=name, clock_s=c, cls=cls_of(seg.type), type=seg.type, kind=kind_of(seg.type), low=int(alt <= LOW_M),
                             hour=int((t - c) // PIECE), cpa_m=round(h), alt_m=round(alt), slant_m=round(sl),
                             **{f"E_{d}": round(float(ex[d][j]), 2) for d in DETS}, **{f"hit_{d}": int(v[j]) for d, v in hit.items()}))
    # clock scan at the estimate: low props / rotors / other, and jets separately
    scan = {}
    for grp, sel in (("low", (cl != "jet") & low), ("jet", cl == "jet")):
        for d in DETS + ("loud_or_mod",):
            S = np.zeros(len(cs))
            for i, c in enumerate(cs):
                th = th_abs[sel] - c
                th = th[(th >= ROTOR_W) & (th < dur - ROTOR_W)]
                if len(th):
                    hit = _det(E, thr, th)[0][d]
                    S[i] = LLR_HIT * hit.sum() + LLR_MISS * (~hit).sum()
            scan[f"{grp}_{d}"] = dict(verify_p_true=rank_at(S, cs, 0.0), verify_p_null=[rank_at(S, cs, -SHIFT), rank_at(S, cs, SHIFT)],
                                      window_p_true=window_p(S, cs, 0.0), window_p_null=[window_p(S, cs, -SHIFT), window_p(S, cs, SHIFT)],
                                      best_s=float(cs[int(np.argmax(S))]), score_0=float(S[np.argmin(np.abs(cs))]))
    # locate in the +-R box: hourly score maps at the stated clock and at +2 h
    g = grid(R)
    near = [s for s in segs if np.hypot(*s.xyz[:, :2].T).min() <= CLOSE_M + R * 1.5]
    tabs = [_cpa_table(near, (x, y), t_start) for x, y in g]
    loc = {}
    nh = n_hours(vid)
    for grp in ("low", "all"):
        for d in ("loud_mid", "mod", "loud_or_mod"):
            for name, c in (("true", 0.0), ("null", SHIFT), ("strue", wbest(0.0)), ("snull", wbest(SHIFT))):
                M = np.zeros((nh, len(g)))
                for gi, tb in enumerate(tabs):
                    if grp == "low":
                        tb = [r for r in tb if r[2] <= LOW_M and cls_of(r[0].type) != "jet"]
                    th = np.array([r[4] for r in tb]) - c
                    th = th[(th >= ROTOR_W) & (th < dur - ROTOR_W)]
                    if not len(th):
                        continue
                    hit = _det(E, thr, th)[0][d]
                    k = np.minimum((th // PIECE).astype(int), nh - 1)
                    np.add.at(M[:, gi], k, np.where(hit, LLR_HIT, LLR_MISS))
                ps, best, places = loo(M, g)
                conf = int(sum(q <= 0.05 for q in ps))
                loc[f"{grp}_{d}_{name}"] = dict(ranks=ps, hours_confirmed=conf, placed=bool(conf >= 3 and conf >= 0.75 * nh),
                                                best_offset_m=best, loo_offset_m=places)
    res = dict(id=vid, thr=thr, n_hours=nh, passes=rows, scan=scan, locate=loc)
    json.dump(res, open(f, "w"), default=float)
    d = pd.DataFrame(rows)
    t = d[(d.clock == "true") & (d.variant == "stated") & (d.cls != "jet") & (d.low == 1)] if len(d) else d
    print(f"{vid}: {len(t)} low close passes; heard " + " ".join(f"{k}={int(t['hit_' + k].sum())}" for k in DETS + ("loud_or_mod",)) +
          "; verify p (low, loud_or_mod) " + f"{scan['low_loud_or_mod']['verify_p_true']:.3f}" +
          f", jets loud_mid {scan['jet_loud_mid']['verify_p_true']:.3f}; searched clock {wbest(0.0):+.0f} s", flush=True)
    return res


def cmd_rotor(a):
    ids = [v for v in kept(a) if (WORK / v / "result.json").exists()]  # needs the run step's clock scan
    ids = [v for v in ids if all((hour_dir(v, k) / "rotor.npz").exists() for k in range(n_hours(v))) and all(f.exists() for f in adsb_files(v))]
    with mp.get_context("fork").Pool(a.procs) as pool:
        res = pool.map(rotor_one, ids, chunksize=1)
    rows = [r for u in res for r in u["passes"]]
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.DataFrame(rows)
    D[D.cls != "jet"].to_csv(OUT / "rotor_passes.csv", index=False)  # jets (most rows) only in the summary: keeps the file small
    summ = dict(rule=("heard = test above its chance threshold (95th percentile of the same statistic over all frames of the "
                      f"stream) within +-{ROTOR_W:.0f} s of the predicted heard closest approach; null = passes predicted at clock -2 h / +2 h. "
                      "stated: clocks 0, -2 h, +2 h; searched: in each of these +-5 min windows the best clock of the full-score scan. "
                      f"low = <= {LOW_M:.0f} m above the camera; close = <= 3 km horizontal from the estimate."), streams=len(res))
    groups = (("low_prop", (D.cls == "prop") & (D.low == 1)), ("low_rotor", (D.cls == "rotor") & (D.low == 1)),
              ("low_other", (D.cls == "other") & (D.low == 1)), ("low_all", (D.cls != "jet") & (D.low == 1)),
              ("high_nonjet", (D.cls != "jet") & (D.low == 0)), ("jet", D.cls == "jet"))
    from scipy.stats import mannwhitneyu
    for variant in ("stated", "searched"):
        V = D.variant == variant
        hr = {}
        for grp, m in groups:
            x = {}
            for d in DETS + ("loud_or_mod",):
                t, n = D[V & m & (D.clock == "true")], D[V & m & (D.clock != "true")]
                x[d] = dict(heard=f"{int(t['hit_' + d].sum())}/{len(t)}", null=f"{int(n['hit_' + d].sum())}/{len(n)}",
                            rate=round(float(t["hit_" + d].mean()), 3) if len(t) else None,
                            null_rate=round(float(n["hit_" + d].mean()), 3) if len(n) else None)
            hr[grp] = x
        summ[f"heard_{variant}"] = hr
        # threshold-free: does the excess at the true clock exceed the excess at the +-2 h clocks? (AUC, one-sided
        # Mann-Whitney p), and the heard share by slant range
        auc, by_r = {}, {}
        for grp, m in groups:
            if grp in ("low_other", "high_nonjet"):
                continue
            x = {}
            for d in DETS:
                t, n = D[V & m & (D.clock == "true")]["E_" + d].dropna(), D[V & m & (D.clock != "true")]["E_" + d].dropna()
                if len(t) and len(n):
                    u = mannwhitneyu(t, n, alternative="greater")
                    x[d] = dict(auc=round(float(u.statistic / len(t) / len(n)), 3), p=float(f"{u.pvalue:.2g}"),
                                median_true=round(float(t.median()), 2), median_null=round(float(n.median()), 2))
            auc[grp] = x
            bands = pd.cut(D.slant_m, [0, 500, 1000, 1500, 2000, 3500])
            tt, nn = V & m & (D.clock == "true"), V & m & (D.clock != "true")
            by_r[grp] = {str(b): {d: f"{int(D[tt & (bands == b)]['hit_' + d].sum())}/{int((tt & (bands == b)).sum())}"
                                  f" (null {int(D[nn & (bands == b)]['hit_' + d].sum())}/{int((nn & (bands == b)).sum())})"
                                  for d in ("loud_mid", "mod", "loud_or_mod")} for b in bands.cat.categories}
        summ[f"auc_true_vs_null_{variant}"] = auc
        summ[f"heard_by_slant_{variant}"] = by_r
    ver, loc = {}, {}
    for key in res[0]["scan"] if res else []:
        ver[key] = dict(supported=int(sum(u["scan"][key]["verify_p_true"] <= 0.05 for u in res)),
                        null=f"{int(sum(sum(q <= 0.05 for q in u['scan'][key]['verify_p_null']) for u in res))}/{2 * len(res)}",
                        window_supported=int(sum(u["scan"][key]["window_p_true"] <= 0.05 for u in res)),
                        window_null=f"{int(sum(sum(q <= 0.05 for q in u['scan'][key]['window_p_null']) for u in res))}/{2 * len(res)}",
                        p=[round(u["scan"][key]["verify_p_true"], 3) for u in res])
    for key in sorted({k.rsplit("_", 1)[0] for k in res[0]["locate"]}) if res else []:
        for v, (tn, nn) in (("stated", ("_true", "_null")), ("searched", ("_strue", "_snull"))):
            loc[f"{key}_{v}"] = dict(placed=int(sum(u["locate"][key + tn]["placed"] for u in res)),
                                     placed_null=int(sum(u["locate"][key + nn]["placed"] for u in res)),
                                     hours=int(sum(u["locate"][key + tn]["hours_confirmed"] for u in res)),
                                     hours_null=int(sum(u["locate"][key + nn]["hours_confirmed"] for u in res)),
                                     n_hours=int(sum(u["n_hours"] for u in res)),
                                     offset_m_placed=[round(float(np.hypot(*u["locate"][key + tn]["best_offset_m"]))) for u in res
                                                      if u["locate"][key + tn]["placed"]])
    summ.update(verify=ver, locate=loc)
    json.dump(summ, open(OUT / "rotor_summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


# ---------------------------------------------------------------- report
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
LOUD_R, LOUD_HALF = 1500.0, 3.0


def loud_clock(dts):
    """Most loudness peaks in one 6 s window of (peak - predicted heard closest approach), over -60..60 s:
    (count, window centre = median of the offsets in it)."""
    d = np.asarray([x for x in dts if x == x], float)
    if not len(d):
        return 0, np.nan
    cs = np.arange(-LOUD_W, LOUD_W + 0.1, 0.5)
    k = np.array([(np.abs(d - c) <= LOUD_HALF).sum() for c in cs])
    c = cs[int(np.argmax(k))]
    return int(k.max()), float(np.median(d[np.abs(d - c) <= LOUD_HALF]))


def window_verify(vid):
    """Verify with the clock searched in +-5 min (window_p) at the stated start and at the +-2 h nulls, from the scan."""
    f = WORK / vid / "clock_scan.npy"
    if not f.exists():
        return {}
    tot, cs = np.load(f).sum(1), np.arange(-SCAN_W, SCAN_W + 1, STEP)
    return dict(verify_window_p_true=round(window_p(tot, cs, 0.0), 4),
                verify_window_p_null=" ".join(f"{window_p(tot, cs, c):.3f}" for c in (-SHIFT, SHIFT)))


def cmd_report(a):
    ti = titles()
    rows, fly = [], []
    for vid in kept(a):
        f = WORK / vid / "result.json"
        if not f.exists():
            continue
        u = json.load(open(f))
        qc = json.load(open(WORK / vid / "qc.json"))
        c = u["clock"]
        use = "measured" if "measured" in u else "true"
        fl = pd.DataFrame(u["flybys"])
        est = fl[fl["where"] == "estimate"] if len(fl) else fl
        lp = fl[fl["where"] == "loo_place"] if len(fl) else fl
        n = u["n_hours"]
        lt = est[est.slant_m <= LOUD_R] if len(est) else est
        ln = fl[fl["where"].str.startswith("estimate_null") & (fl.slant_m <= LOUD_R)] if len(fl) else fl
        kt, ct = loud_clock(lt.peak_dt_s) if len(lt) else (0, np.nan)
        kn = [loud_clock(ln[ln["where"] == w].peak_dt_s)[0] for w in ("estimate_null_m2h", "estimate_null_p2h")] if len(ln) else [0, 0]
        row = dict(id=vid, title=ti.get(vid, ""), audio=AUDIO_VERDICT.get(vid, ""), hours=n, R_box_m=u["R_m"], rms_db=round(float(np.mean([q["rms_db"] for q in qc])), 1),
                   level_iqr_db=round(float(np.mean([q["level_iqr_db"] for q in qc])), 1),
                   props_in_box=u["n_props_box"], close_passes=len(est), close_per_hour=round(len(est) / n, 2),
                   heard_at_estimate=int(est.found.sum()) if len(est) else 0, heard_at_loo_place=int(lp.found.sum()) if len(lp) else 0,
                   verify_p_true=round(c["verify_p_true"], 4), verify_p_null=" ".join(f"{q:.3f}" for q in c["verify_p_null"]),
                   **window_verify(vid),
                   verify_hours_true=int(sum(q <= 0.05 for q in c["verify_hours_true"])),
                   verify_hours_null=" ".join(str(int(sum(q <= 0.05 for q in h))) for h in c["verify_hours_null"]),
                   clock_best_s=round(c["best_s"]), clock_p_window=round(c["p_window"], 4), clock_best_global_s=round(c["best_global_s"]),
                   clock_found_shift_median_s=float(np.median(lp[lp.found == 1].shift_s)) if len(lp) and lp.found.sum() else np.nan,
                   expected_heard_at_estimate=round(float(est.p_law.sum()), 1) if len(est) else 0.0,
                   loud_passes_1500m=len(lt), loud_matched=kt, loud_offset_s=round(ct, 1) if ct == ct else np.nan,
                   loud_passes_null=" ".join(str(int((ln["where"] == w).sum())) for w in ("estimate_null_m2h", "estimate_null_p2h")) if len(ln) else "0 0",
                   loud_matched_null=" ".join(map(str, kn)),
                   locate_hours_true=u["true"]["hours_confirmed"], locate_hours_null=u["null"]["hours_confirmed"],
                   placed_true=u["true"]["placed"], placed_null=u["null"]["placed"],
                   locate_hours_measured=u.get("measured", {}).get("hours_confirmed", ""),
                   locate_hours_measured_null=u.get("measured_null", {}).get("hours_confirmed", ""),
                   placed_measured=u.get("measured", {}).get("placed", ""),
                   placed_offset_m=round(float(np.hypot(*u[use]["best_offset_m"]))),
                   placed_offset_e_m=round(u[use]["best_offset_m"][0]), placed_offset_n_m=round(u[use]["best_offset_m"][1]),
                   ranks_true=" ".join(f"{q:.3f}" for q in u["true"]["ranks"]), ranks_null=" ".join(f"{q:.3f}" for q in u["null"]["ranks"]))
        rows.append(row)
        for r in u["flybys"]:
            fly.append(dict(id=vid, **r))
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "per_video.csv", index=False)
    F = pd.DataFrame(fly)
    if len(F):
        F.drop(columns=["hex"]).round({"peak_dt_s": 1}).to_csv(OUT / "flybys.csv", index=False)
    summ = dict(rule="verify: rank of the stated time among clock offsets >= 5 min away (-2.5..+2.5 h, 16 s) at the estimated position, "
                     "p <= 0.05; null: the same rank at offsets -2 h and +2 h. locate: +-R box (R = position uncertainty), 17x17 grid, "
                     "leave one hour out, hour confirmed if rank <= 0.05, placed if >= 3 and >= 3/4 of hours; null = clock +2 h. "
                     "close pass: prop/helicopter with closest approach <= 3 km of the estimate.",
                videos=len(d))
    if len(d):
        e = F[F["where"] == "estimate"] if len(F) else F
        lpl = F[F["where"] == "loo_place"] if len(F) else F
        summ.update(hours=int(d.hours.sum()), close_passes=int(d.close_passes.sum()),
                    close_per_hour=round(float(d.close_passes.sum() / d.hours.sum()), 2),
                    heard_at_estimate=int(d.heard_at_estimate.sum()),
                    fraction_heard_at_estimate=round(float(d.heard_at_estimate.sum() / max(1, d.close_passes.sum())), 3),
                    heard_at_loo_place=int(d.heard_at_loo_place.sum()),
                    fraction_heard_at_loo_place=round(float(d.heard_at_loo_place.sum() / max(1, len(lpl))), 3),
                    live_audio=dict(videos=int((~d.id.isin(DEAD)).sum()), hours=int(d[~d.id.isin(DEAD)].hours.sum()),
                                    close_passes=int(d[~d.id.isin(DEAD)].close_passes.sum()),
                                    heard_at_estimate=int(d[~d.id.isin(DEAD)].heard_at_estimate.sum()),
                                    heard_at_loo_place=int(d[~d.id.isin(DEAD)].heard_at_loo_place.sum()),
                                    expected_rendered_law=round(float(d[~d.id.isin(DEAD)].expected_heard_at_estimate.sum()), 1)),
                    tested_close_at_estimate=int(e.tested.sum()) if len(e) else 0,
                    verify_supported_true=int((d.verify_p_true <= 0.05).sum()),
                    verify_supported_null=int(sum(sum(float(q) <= 0.05 for q in s.split()) for s in d.verify_p_null)),
                    verify_null_draws=2 * len(d),
                    verify_window_supported_true=int((d.get("verify_window_p_true", pd.Series(dtype=float)) <= 0.05).sum()),
                    verify_window_supported_null=int(sum(sum(float(q) <= 0.05 for q in str(s_).split()) for s_ in d.get("verify_window_p_null", pd.Series(dtype=str)).dropna())),
                    verify_hours_true=int(d.verify_hours_true.sum()),
                    verify_hours_null=int(sum(sum(int(q) for q in s.split()) for s in d.verify_hours_null)),
                    locate_hours_true=int(d.locate_hours_true.sum()), locate_hours_null=int(d.locate_hours_null.sum()),
                    placed_true=int(d.placed_true.sum()), placed_null=int(d.placed_null.sum()),
                    loud_passes_1500m=int(d.loud_passes_1500m.sum()), loud_matched=int(d.loud_matched.sum()),
                    loud_passes_null=int(sum(sum(int(q) for q in x.split()) for x in d.loud_passes_null)),
                    loud_matched_null=int(sum(sum(int(q) for q in x.split()) for x in d.loud_matched_null)),
                    loud_rule=f"passes with slant <= {LOUD_R:.0f} m at the estimate; matched = most loudness peaks in one {2 * LOUD_HALF:.0f} s window of "
                              "peak minus predicted heard closest approach (-60..60 s); null = same at clock -2 h and +2 h",
                    expected_heard_at_estimate_rendered_law=round(float(d.expected_heard_at_estimate.sum()), 1),
                    clock_measured={r.id: dict(offset_s=r.clock_best_s, p=r.clock_p_window) for r in d.itertuples()})
        if len(e):
            bins = [0, 1000, 2000, 3000]
            e = e.assign(band=pd.cut(e.cpa_from_estimate_m, bins))
            summ["heard_by_cpa_band_at_estimate"] = {str(k): f"{int(v.found.sum())}/{len(v)}" for k, v in e.groupby("band", observed=False)}
            summ["heard_helicopters_at_estimate"] = f"{int(e[e.kind.str.startswith('H')].found.sum())}/{int(e.kind.str.startswith('H').sum())}"
        if len(F):
            # close (<= 3 km) and low (<= LOW_M above the camera) passes by class; tonal test at the stated clock
            # (heard) and at the +-2 h clocks (null: the passes predicted there, tested against the same audio)
            G = F.assign(cls=[cls_of(t) for t in F.type], low=F.alt_m <= LOW_M)
            by = {}
            for c in ("prop", "rotor", "other", "all"):
                g = G[G.low & ((G.cls == c) if c != "all" else True)]
                t = g[g["where"] == "estimate"]
                n = g[g["where"].str.startswith("estimate_null")]
                by[c] = dict(passes=len(t), per_hour=round(len(t) / max(1, d.hours.sum()), 2), tonal_heard=int(t.found.sum()),
                             tonal_null=f"{int(n.found.sum())}/{len(n)}",
                             tonal_rate=round(float(t.found.mean()), 3) if len(t) else None,
                             tonal_null_rate=round(float(n.found.mean()), 3) if len(n) else None)
            summ["close_low_by_class"] = by
        rs = OUT / "rotor_summary.json"
        if rs.exists():
            summ["rotor_detectors"] = {g: {k: (v["heard"], v["null"]) for k, v in x.items()}
                                       for g, x in json.load(open(rs))["heard_stated"].items()}
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "fetch", "prep", "run", "rotor", "inspect", "report"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--batch", default="batch1", choices=["batch1", "nyc20"])
    ap.add_argument("--only-ready", action="store_true", help="prep: only streams whose ADS-B days are on disk")
    ap.add_argument("--drop-spec", action="store_true", help="run: delete each stream's spectrograms once its result is saved")
    a = ap.parse_args()
    a.ids = [x for x in a.ids.split(",") if x]
    os.chdir(ROOT)
    configure(a.batch)
    dict(select=cmd_select, fetch=cmd_fetch, prep=cmd_prep, run=cmd_run, rotor=cmd_rotor, inspect=cmd_inspect, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
