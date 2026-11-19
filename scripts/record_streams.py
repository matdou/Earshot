"""Record live open-microphone streams in hourly chunks, small and timestamped.

Each chunk is mono 16 kHz Opus at 24 kb/s (about 11 MB per hour), which keeps
everything below 8 kHz, enough for propeller and rotor tones. The file name
carries the UTC start time taken from this machine's clock, so keep NTP on.

The station list comes live from the Locus Sonus soundmap. Station coordinates
are written next to the audio (data/streams/stations.json), never committed.

    python scripts/record_streams.py --list
    python scripts/record_streams.py --stations "london — stave hill" "acra — wave farm"
    python scripts/record_streams.py --all --hours 24

Runs until stopped (or for --hours). Each station runs in its own ffmpeg loop
and reconnects after drops.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

LIST_URL = "https://locusonus.org/soundmap/list/active/json/name"
OUT = Path("data/streams")


def fetch_stations() -> list[dict]:
    with urllib.request.urlopen(LIST_URL, timeout=30) as r:
        return json.load(r)


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


def record(st: dict, chunk_s: int, stop_at: float | None) -> None:
    d = OUT / slug(st["name"])
    d.mkdir(parents=True, exist_ok=True)
    while stop_at is None or time.time() < stop_at:
        start = dt.datetime.now(dt.timezone.utc)
        dur = chunk_s - (start.minute * 60 + start.second) % chunk_s  # align to the hour
        if stop_at is not None:
            dur = max(1, min(dur, int(stop_at - time.time())))
        f = d / f"{start:%Y%m%dT%H%M%SZ}.opus"
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-reconnect", "1",
               "-reconnect_streamed", "1", "-reconnect_delay_max", "30",
               "-i", st["url"], "-t", str(dur), "-ac", "1", "-ar", "16000",
               "-c:a", "libopus", "-b:a", "24k", "-application", "audio", str(f)]
        t0 = time.time()
        subprocess.run(cmd, check=False)
        if time.time() - t0 < 5:  # stream down: wait before retrying
            time.sleep(60)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--stations", nargs="*", default=[])
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--chunk", type=int, default=3600)
    a = p.parse_args()

    sts = fetch_stations()
    if a.list:
        for s in sts:
            print(f"{s['name']:<45} {s.get('country', '')}")
        return
    chosen = sts if a.all else [s for s in sts if s["name"] in a.stations]
    if not chosen:
        raise SystemExit("no station chosen (see --list)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stations.json").write_text(json.dumps(chosen, indent=1, ensure_ascii=False))
    stop_at = time.time() + a.hours * 3600 if a.hours else None
    ths = [threading.Thread(target=record, args=(s, a.chunk, stop_at), daemon=True) for s in chosen]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


if __name__ == "__main__":
    main()
