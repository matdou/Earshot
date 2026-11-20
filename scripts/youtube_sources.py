"""Find archived YouTube live streams from fixed cameras, and fetch their audio.

Why live streams: for a video that was live, YouTube keeps the real start
time to the second (release_timestamp), and a fixed camera does not move.
That gives a known place and a known time, the ground truth we need.

Two steps:

    # 1a. list finished streams of webcam channels (works from here)
    python scripts/youtube_sources.py channels [--preset ambient | --names @handle channel/<id>]
    # 1b. or search (per-video checks, needs a home connection)
    python scripts/youtube_sources.py search --per-query 40

    # 2. download audio (run on a home connection: YouTube blocks cloud IPs)
    python scripts/youtube_sources.py download --csv data/youtube/candidates.csv
    python scripts/youtube_sources.py download --ids NppRKQpAkmE f6fezCO3Hcc

    # 3. record streams that are live now, in hourly chunks (home connection)
    python scripts/youtube_sources.py record --ids <id> <id> --hours 24

Audio is stored as mono 16 kHz Opus at 24 kb/s (about 11 MB per hour), which
keeps everything under 8 kHz, enough for propeller and rotor tones.
Places still need checking by hand (column place_note) before use.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("data/youtube")

QUERIES = [
    "live cam with sound 24/7 city",
    "live webcam with audio city square",
    "live stream street cam with sound",
    "live cam beach with sound",
    "live cam harbor with sound",
    "live cam rooftop view with audio",
    "live cam park with sound",
    "live cam countryside with sound",
    "live cam lake with sound",
    "live nature cam with sound 24/7",
    "webcam en direct avec son",
    "live cam mit ton",
    "telecamera in diretta con audio",
    "cámara en vivo con sonido",
]

CHANNELS = ["@EarthCam", "@SkylineWebcams", "@WebcamTaxi"]
# Single fixed cameras with live ambient sound (by title), ranked by close prop and rotor passes per hour
# (scripts/rank_live_cams.py, 2026-11-20): Spuyten Duyvil NYC, Daytona Beach Halifax River, Downtown Los Angeles,
# Sydney Harbour (Balmain East), Chicago lakefront, Windsor ON. Places are in the titles or channel pages.
PRESETS = {"webcams": CHANNELS,
           "ambient": ["channel/UCfQ7C1zonlds_wjNBpDIv5w", "channel/UCCcAoE2qKUbbX5d_cuTURXw",
                       "channel/UCH0VVepamGEc7ovAEAJPmWQ", "channel/UCWJOkJUp0vgm2KOCd2DnP1Q",
                       "channel/UCKrTulUx22nWscKWpQarAOQ", "channel/UCoXwziWBBrdipTtyFcko9CA"]}

FIELDS = ["id", "title", "channel", "live_status", "start_utc", "duration_s",
          "location", "url", "place_note"]


def ytdlp_json(args: list[str]) -> dict | None:
    r = subprocess.run(["yt-dlp", "--no-warnings", "-J", *args],
                       capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    return json.loads(r.stdout)


def search(per_query: int, min_hours: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seen: dict[str, dict] = {}
    for q in QUERIES:
        # sp=EgJAAQ%3D%3D is YouTube's "Live" filter; past streams come via the plain search too
        res = ytdlp_json(["--flat-playlist", f"ytsearch{per_query}:{q}"]) or {}
        for e in res.get("entries", []):
            if e.get("id") and e["id"] not in seen:
                seen[e["id"]] = e
    rows = []
    for vid in seen:
        d = ytdlp_json(["--skip-download", f"https://www.youtube.com/watch?v={vid}"])
        if not d:
            continue
        status = d.get("live_status")
        ts = d.get("release_timestamp")
        dur = d.get("duration") or 0
        # keep finished streams (exact start, fixed length) and long uploads; skip ongoing lives
        if status != "was_live" or not ts or dur < min_hours * 3600:
            continue
        rows.append({
            "id": vid, "title": d.get("title", "")[:120], "channel": d.get("channel", ""),
            "live_status": status,
            "start_utc": dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat(),
            "duration_s": int(dur), "location": d.get("location") or "",
            "url": f"https://www.youtube.com/watch?v={vid}", "place_note": "",
        })
    rows.sort(key=lambda r: -r["duration_s"])
    f = OUT / "candidates.csv"
    with f.open("w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(seen)} videos seen, {len(rows)} finished live streams >= {min_hours} h -> {f}")


# Titles that point to montages, events, night shows or cameras without traffic data.
SKIP_WORDS = ["championship", "new year", "nye", "parade", "firework", "fourth of july",
              "4th of july", "independence day", "eclipse", "launch", "replay", "tribute",
              "storm", "hurricane", "cyclone", "flood", "wildfire", "smoke", "volcano", "eruption", "earthquake",
              "rolling cam", "around the world", "trending", "highlights", "compilation",
              "underwater", "rainforest", "amazon", "yoga", "hallmark", "demolition",
              "watering hole", "safari", "kenya", "palio"]


def keep_title(title: str) -> bool:
    t = title.lower()
    return not any(w in t for w in SKIP_WORDS)


def channels(names: list[str], per_channel: int, min_hours: float,
             max_per_channel: int | None = None, since_year: int = 2023) -> None:
    """Finished streams (was_live) of webcam channels, from the flat listing only.

    The flat listing has no start time; download() writes it from the video's
    info (release_timestamp) into start_times.csv.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in names:
        # approximate_date: the flat listing then carries a timestamp ("2 years ago"), so since_year can apply
        res = ytdlp_json(["--flat-playlist", "--playlist-end", str(per_channel),
                          "--extractor-args", "youtubetab:approximate_date",
                          f"https://www.youtube.com/{c}/streams"]) or {}
        kept = 0
        for e in res.get("entries", []):
            dur = e.get("duration") or 0
            if e.get("live_status") != "was_live" or dur < min_hours * 3600:
                continue
            if not keep_title(e.get("title") or ""):
                continue
            ts = e.get("release_timestamp") or e.get("timestamp")
            if ts and dt.datetime.fromtimestamp(ts, dt.timezone.utc).year < since_year:
                continue
            if max_per_channel and kept >= max_per_channel:
                break
            kept += 1
            rows.append({"id": e["id"], "title": (e.get("title") or "")[:120], "channel": c,
                         "live_status": "was_live", "start_utc": "", "duration_s": int(dur),
                         "location": "", "url": f"https://www.youtube.com/watch?v={e['id']}",
                         "place_note": ""})
    f = OUT / "candidates.csv"
    with f.open("w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} finished streams >= {min_hours} h, "
          f"{sum(r['duration_s'] for r in rows) / 3600:.0f} h in all -> {f}")


def fetch_one(r: dict, out: Path, max_hours: float | None) -> None:
    """Stream one video's audio straight into ffmpeg: no full-size file on disk."""
    dst = out / f"{r['id']}.opus"
    if dst.exists():
        return
    part = dst.with_suffix(".part.opus")
    # the start time (release_timestamp) is appended while the audio streams
    yt = subprocess.Popen(["yt-dlp", "--no-warnings", "-q", "-f", "bestaudio/worst", "--no-simulate",
                           "--print-to-file", "%(id)s,%(release_timestamp)s,%(duration)s",
                           str(out / "start_times.csv"), "-o", "-", r["url"]],
                          stdout=subprocess.PIPE)
    ff = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", "pipe:0", "-vn"]
    if max_hours:
        ff += ["-t", str(int(max_hours * 3600))]
    ff += ["-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "24k", str(part)]
    ok = subprocess.run(ff, stdin=yt.stdout, check=False).returncode == 0
    if max_hours:
        yt.kill()
    ok = (yt.wait() == 0 or bool(max_hours)) and ok
    if ok:
        part.rename(dst)
    else:
        part.unlink(missing_ok=True)
    print("ok:" if ok else "failed:", r["id"])


def download(csv_path: Path, max_hours: float | None, ids: list[str] | None = None,
             jobs: int = 4) -> None:
    out = OUT / "audio"
    out.mkdir(parents=True, exist_ok=True)
    if ids:
        rows = [{"id": i, "url": f"https://www.youtube.com/watch?v={i}"} for i in ids]
    else:
        rows = list(csv.DictReader(csv_path.open()))
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(lambda r: fetch_one(r, out, max_hours), rows))


def record_one(vid: str, chunk_s: int, stop_at: float | None) -> None:
    """Record one live stream into chunk_s files named by their UTC start.

    The name comes from this machine's clock (keep NTP on). YouTube plays live
    streams some seconds behind real time; the clock scan of the analysis
    estimates that delay, so it is not corrected here.
    Recording can stop and start: when the machine sleeps, the open chunk is
    closed on wake and a new one starts, so every file keeps a true start time.
    """
    d = OUT / "live" / vid
    d.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TZ": "UTC"}
    while stop_at is None or time.time() < stop_at:
        t0 = time.time()
        # bestaudio is often missing on live streams; the smallest video still carries the audio
        yt = subprocess.Popen(["yt-dlp", "--no-warnings", "-q", "-f", "bestaudio/worst", "-o", "-",
                               f"https://www.youtube.com/watch?v={vid}"], stdout=subprocess.PIPE)
        ff = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-vn",
              "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "24k",
              "-f", "segment", "-segment_time", str(chunk_s), "-segment_atclocktime", "1",
              "-segment_format", "ogg", "-reset_timestamps", "1", "-strftime", "1",
              str(d / "%Y%m%dT%H%M%SZ.opus")]
        if stop_at is not None:
            ff[-1:-1] = ["-t", str(max(1, int(stop_at - time.time())))]
        proc = subprocess.Popen(ff, stdin=yt.stdout, env=env)
        last = time.time()
        while proc.poll() is None:
            time.sleep(5)
            if time.time() - last > 30:  # the laptop slept: what follows would be mislabelled
                proc.terminate()
                break
            last = time.time()
        proc.wait()
        yt.kill()
        if time.time() - t0 < 30:  # stream down: wait before retrying
            time.sleep(120)


def record(ids: list[str], hours: float | None, chunk_s: int) -> None:
    stop_at = time.time() + hours * 3600 if hours else None
    ths = [threading.Thread(target=record_one, args=(v, chunk_s, stop_at), daemon=True) for v in ids]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--per-query", type=int, default=40)
    s.add_argument("--min-hours", type=float, default=1.0)
    c = sub.add_parser("channels")
    c.add_argument("--names", nargs="*", default=None, help="channel handles or channel/<id> paths")
    c.add_argument("--preset", choices=sorted(PRESETS), default="webcams")
    c.add_argument("--per-channel", type=int, default=500)
    c.add_argument("--min-hours", type=float, default=1.0)
    c.add_argument("--max-per-channel", type=int, default=None)
    c.add_argument("--since-year", type=int, default=2023)
    d = sub.add_parser("download")
    d.add_argument("--csv", type=Path, default=OUT / "candidates.csv")
    d.add_argument("--max-hours", type=float, default=None)
    d.add_argument("--ids", nargs="*", default=None)
    d.add_argument("--jobs", type=int, default=4)
    r = sub.add_parser("record")
    r.add_argument("--ids", nargs="+", required=True)
    r.add_argument("--hours", type=float, default=None)
    r.add_argument("--chunk", type=int, default=3600)
    a = p.parse_args()
    if a.cmd == "search":
        search(a.per_query, a.min_hours)
    elif a.cmd == "channels":
        channels(a.names or PRESETS[a.preset], a.per_channel, a.min_hours, a.max_per_channel, a.since_year)
    elif a.cmd == "record":
        record(a.ids, a.hours, a.chunk)
    else:
        download(a.csv, a.max_hours, a.ids, a.jobs)


if __name__ == "__main__":
    main()
