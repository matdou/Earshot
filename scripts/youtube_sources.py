"""Find archived YouTube live streams from fixed cameras, and fetch their audio.

Why live streams: for a video that was live, YouTube keeps the real start
time to the second (release_timestamp), and a fixed camera does not move.
That gives a known place and a known time, the ground truth we need.

Two steps:

    # 1a. list finished streams of webcam channels (works from here)
    python scripts/youtube_sources.py channels
    # 1b. or search (per-video checks, needs a home connection)
    python scripts/youtube_sources.py search --per-query 40

    # 2. download audio (run on a home connection: YouTube blocks cloud IPs)
    python scripts/youtube_sources.py download --csv data/youtube/candidates.csv

Audio is stored as mono 16 kHz Opus at 24 kb/s (about 11 MB per hour), which
keeps everything under 8 kHz, enough for propeller and rotor tones.
Places still need checking by hand (column place_note) before use.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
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
        res = ytdlp_json(["--flat-playlist", "--playlist-end", str(per_channel),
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


def download(csv_path: Path, max_hours: float | None) -> None:
    out = OUT / "audio"
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(csv_path.open()))
    for r in rows:
        dst = out / f"{r['id']}.opus"
        if dst.exists():
            continue
        tmp = out / f"{r['id']}.src"
        cmd = ["yt-dlp", "--no-warnings", "-f", "bestaudio", "--write-info-json",
               "-o", str(tmp) + ".%(ext)s", r["url"]]
        if subprocess.run(cmd).returncode != 0:
            print("failed:", r["id"])
            continue
        info = out / f"{r['id']}.src.info.json"
        if info.exists():
            meta = json.loads(info.read_text())
            ts = meta.get("release_timestamp") or meta.get("timestamp")
            with (out / "start_times.csv").open("a") as fh:
                fh.write(f"{r['id']},{ts},{meta.get('duration')}\n")
            info.unlink()
        src = next(p for p in out.glob(f"{r['id']}.src.*") if not p.name.endswith(".json"))
        ff = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src)]
        if max_hours:
            ff += ["-t", str(int(max_hours * 3600))]
        ff += ["-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "24k", str(dst)]
        subprocess.run(ff, check=False)
        src.unlink(missing_ok=True)
        print("ok:", r["id"], r["start_utc"])


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--per-query", type=int, default=40)
    s.add_argument("--min-hours", type=float, default=1.0)
    c = sub.add_parser("channels")
    c.add_argument("--names", nargs="*", default=CHANNELS)
    c.add_argument("--per-channel", type=int, default=500)
    c.add_argument("--min-hours", type=float, default=1.0)
    c.add_argument("--max-per-channel", type=int, default=None)
    c.add_argument("--since-year", type=int, default=2023)
    d = sub.add_parser("download")
    d.add_argument("--csv", type=Path, default=OUT / "candidates.csv")
    d.add_argument("--max-hours", type=float, default=None)
    a = p.parse_args()
    if a.cmd == "search":
        search(a.per_query, a.min_hours)
    elif a.cmd == "channels":
        channels(a.names, a.per_channel, a.min_hours, a.max_per_channel, a.since_year)
    else:
        download(a.csv, a.max_hours)


if __name__ == "__main__":
    main()
