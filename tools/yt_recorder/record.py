#!/usr/bin/env python3
"""Crash-, sleep-, and Wi-Fi-resilient multi-stream YouTube Live audio recorder.

Features:
  - Runs multiple YouTube Live streams in parallel (one independent supervisor thread each).
  - Survives Wi-Fi drops, laptop sleep/wake, and stream hiccups via automatic stall detection
    (kills frozen ffmpeg if file size stops growing) + exponential-backoff reconnect.
  - Writes crash-safe Matroska audio chunks (.mka, stream-copied AAC) so sudden power loss
    never corrupts already-recorded audio.
  - Resumes cleanly across restarts without overwriting previous chunks.
  - Logs exact UTC timestamps & ffprobe durations to append-only `manifest.jsonl`, and
    optionally grabs a 1-frame JPEG (`frames/chunk_NNN.jpg`) per chunk for visual clock sync.

Usage:
  uv run python tools/yt_recorder/record.py --config tools/yt_recorder/streams.example.json --out data/youtube_live
  uv run python tools/yt_recorder/record.py --url winterpark=https://www.youtube.com/watch?v=pe4xqyzhrK8 --hours 4
  uv run python tools/yt_recorder/record.py --status data/youtube_live
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

STOP_EVENT = threading.Event()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _ytdlp_cmd() -> list[str]:
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    if shutil.which("uv"):
        return ["uv", "run", "yt-dlp"]
    raise RuntimeError("Neither `yt-dlp` nor `uv` found on PATH.")


def _resolve_stream_urls(url: str, grab_frame: bool) -> tuple[str, str | None]:
    """Use yt-dlp to fetch fresh direct audio URL (and optional video URL for frame grab)."""
    base = _ytdlp_cmd()
    # Audio-only best stream (prefer m4a/aac/opus)
    aud_proc = subprocess.run(
        [*base, "--no-warnings", "--no-playlist", "-f", "bestaudio/best", "-g", url],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    aud_url = aud_proc.stdout.strip().splitlines()[0].strip()

    vid_url: str | None = None
    if grab_frame:
        try:
            vid_proc = subprocess.run(
                [*base, "--no-warnings", "--no-playlist", "-f", "best[height<=480]/best", "-g", url],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            lines = [ln.strip() for ln in vid_proc.stdout.strip().splitlines() if ln.strip()]
            if lines:
                vid_url = lines[0]
        except Exception:
            vid_url = None
    return aud_url, vid_url


def _grab_single_frame(vid_url: str, frame_path: Path) -> bool:
    """Grab 1 JPEG frame from the live video stream for visual clock verification."""
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", vid_url, "-frames:v", "1", "-q:v", "4", str(frame_path)],
            capture_output=True,
            timeout=25,
        )
        return res.returncode == 0 and frame_path.exists() and frame_path.stat().st_size > 0
    except Exception:
        return False


def _probe_duration(path: Path) -> float:
    if not path.exists() or path.stat().st_size == 0:
        return 0.0
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return float(res.stdout.strip())
    except Exception:
        return 0.0


def _next_chunk_num(stream_dir: Path) -> int:
    max_n = 0
    if stream_dir.exists():
        for p in stream_dir.glob("chunk_*.mka"):
            m = re.match(r"chunk_(\d+)_", p.name)
            if m:
                max_n = max(max_n, int(m.group(1)))
    return max_n + 1


def _append_manifest(manifest_path: Path, entry: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
        fh.flush()


def _log(name: str, msg: str) -> None:
    ts = _utc_now().strftime("%H:%M:%S")
    print(f"[{ts} UTC] [{name}] {msg}", flush=True)


def record_stream_forever(
    name: str,
    url: str,
    out_root: Path,
    chunk_min: float = 30.0,
    stall_s: float = 45.0,
    max_hours: float | None = None,
    grab_frame: bool = True,
    start_delay_s: float = 0.0,
) -> None:
    """Supervisor loop for one YouTube Live stream: auto-reconnects on Wi-Fi/sleep/errors."""
    if start_delay_s > 0.0:
        if STOP_EVENT.wait(start_delay_s):
            return
    stream_dir = out_root / name
    stream_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = stream_dir / "manifest.jsonl"
    deadline = (time.monotonic() + max_hours * 3600.0) if max_hours else None
    chunk_s = max(60.0, chunk_min * 60.0)
    backoff_s = 5.0
    chunk_num = _next_chunk_num(stream_dir)

    _log(name, f"Started supervisor -> {stream_dir} (next chunk #{chunk_num:03d}, chunk={chunk_min:.0f}m)")

    while not STOP_EVENT.is_set():
        if deadline is not None and time.monotonic() >= deadline:
            _log(name, "Reached --hours limit; stopping cleanly.")
            break

        # 1. Resolve fresh live URL (retries with backoff if Wi-Fi is down)
        try:
            aud_url, vid_url = _resolve_stream_urls(url, grab_frame=grab_frame)
            backoff_s = 5.0
        except Exception as exc:
            _log(name, f"Stream lookup failed ({exc.__class__.__name__}); retrying in {backoff_s:.0f}s...")
            STOP_EVENT.wait(backoff_s)
            backoff_s = min(60.0, backoff_s * 1.8)
            continue

        # 2. Prepare chunk file & optional visual clock frame
        utc_start = _utc_now()
        stamp = utc_start.strftime("%Y%m%dT%H%M%SZ")
        chunk_path = stream_dir / f"chunk_{chunk_num:03d}_{stamp}.mka"
        frame_rel: str | None = None
        if grab_frame and vid_url:
            frame_path = stream_dir / "frames" / f"chunk_{chunk_num:03d}_{stamp}.jpg"
            if _grab_single_frame(vid_url, frame_path):
                frame_rel = str(frame_path.relative_to(stream_dir))

        rem_s = chunk_s if deadline is None else min(chunk_s, max(10.0, deadline - time.monotonic()))
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-rw_timeout",
            "15000000",  # 15 s socket read timeout: exit immediately on Wi-Fi drop -> fresh chunk!
            "-i",
            aud_url,
            "-t",
            f"{rem_s:.1f}",
            "-vn",
            "-c:a",
            "copy",
            "-f",
            "matroska",
            str(chunk_path),
        ]

        _log(name, f"Recording chunk #{chunk_num:03d} ({rem_s/60:.1f}m) -> {chunk_path.name}")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

        # 3. Watchdog loop: detect Wi-Fi stalls or laptop sleep hangs
        last_size = -1
        last_growth = time.monotonic()
        exit_reason = "chunk_done"

        while proc.poll() is None:
            if STOP_EVENT.is_set():
                exit_reason = "interrupted"
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break

            cur_size = chunk_path.stat().st_size if chunk_path.exists() else 0
            now_m = time.monotonic()
            if cur_size > last_size:
                last_size = cur_size
                last_growth = now_m
            elif (now_m - last_growth) > stall_s:
                exit_reason = "stalled"
                _log(name, f"No data for {stall_s:.0f}s (Wi-Fi/sleep stall) — restarting chunk...")
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            time.sleep(3.0)

        utc_end = _utc_now()
        rc = proc.returncode
        if exit_reason == "chunk_done" and rc != 0:
            exit_reason = f"ffmpeg_rc_{rc}"

        n_bytes = chunk_path.stat().st_size if chunk_path.exists() else 0
        if n_bytes < 4096:
            # Drop empty/failed stub file and back off before reconnecting
            if chunk_path.exists():
                chunk_path.unlink()
            _log(name, f"Chunk #{chunk_num:03d} empty ({exit_reason}); backing off {backoff_s:.0f}s...")
            STOP_EVENT.wait(backoff_s)
            backoff_s = min(60.0, backoff_s * 1.8)
            continue

        dur_s = _probe_duration(chunk_path)
        _append_manifest(
            manifest_path,
            {
                "chunk": chunk_num,
                "file": chunk_path.name,
                "frame": frame_rel,
                "url": url,
                "utc_start": utc_start.isoformat(),
                "utc_end": utc_end.isoformat(),
                "duration_s": round(dur_s, 2),
                "bytes": n_bytes,
                "exit_reason": exit_reason,
            },
        )
        _log(name, f"Saved chunk #{chunk_num:03d}: {dur_s/60:.1f} min, {n_bytes/1e6:.2f} MB ({exit_reason})")
        chunk_num += 1
        if exit_reason != "chunk_done" and not STOP_EVENT.is_set():
            STOP_EVENT.wait(5.0)


def show_status(out_root: Path) -> None:
    if not out_root.exists():
        print(f"No recordings found at {out_root}")
        return
    print(f"{'Stream':<22} {'Chunks':>6} {'Hours':>7} {'Size MB':>9}  {'Latest UTC End'}")
    print("-" * 72)
    for sub in sorted(p for p in out_root.iterdir() if p.is_dir()):
        mf = sub / "manifest.jsonl"
        if not mf.exists():
            continue
        rows = [json.loads(ln) for ln in mf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        tot_s = sum(r.get("duration_s", 0.0) for r in rows)
        tot_b = sum(r.get("bytes", 0) for r in rows)
        latest = rows[-1]["utc_end"] if rows else "-"
        print(f"{sub.name:<22} {len(rows):6d} {tot_s/3600:7.2f} {tot_b/1e6:9.1f}  {latest}")


def _parse_streams(config_path: Path | None, url_args: list[str]) -> dict[str, str]:
    streams: dict[str, str] = {}
    if config_path:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            streams.update({str(k): str(v) for k, v in data.items()})
        elif isinstance(data, list):
            for item in data:
                streams[str(item["name"])] = str(item["url"])
    for raw in url_args:
        if "=" in raw:
            name, url = raw.split("=", 1)
        else:
            name, url = f"stream_{len(streams) + 1}", raw
        streams[name.strip()] = url.strip()
    return streams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="JSON file mapping stream names to YouTube Live URLs")
    ap.add_argument("--url", action="append", default=[], help="Inline stream as name=https://... (repeatable)")
    ap.add_argument("--out", type=Path, default=Path("data/youtube_live"), help="Output root directory")
    ap.add_argument("--chunk-min", type=float, default=30.0, help="Minutes per crash-safe .mka chunk (default: 30)")
    ap.add_argument("--stall-s", type=float, default=45.0, help="Seconds of zero growth before reconnecting (default: 45)")
    ap.add_argument("--hours", type=float, default=None, help="Stop automatically after N hours (default: run forever)")
    ap.add_argument("--no-frame", action="store_true", help="Skip grabbing 1 JPEG clock frame per chunk")
    ap.add_argument("--keep-awake", action="store_true", help="Prevent macOS idle sleep using `caffeinate -i`")
    ap.add_argument("--status", type=Path, help="Print summary of recorded chunks in DIR and exit")
    args = ap.parse_args()

    if args.status:
        show_status(args.status)
        return

    streams = _parse_streams(args.config, args.url)
    if not streams:
        ap.error("Provide at least one stream via --config or --url name=URL (or use --status DIR).")

    def _handle_sig(signum, _frame):
        print(f"\nReceived signal {signum} — flushing active chunks cleanly...", flush=True)
        STOP_EVENT.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    caff_proc = None
    if args.keep_awake and sys.platform == "darwin" and shutil.which("caffeinate"):
        caff_proc = subprocess.Popen(["caffeinate", "-i", "-w", str(subprocess.os.getpid())])

    print(f"Launching {len(streams)} parallel YouTube Live recorder(s) -> {args.out}")
    try:
        with ThreadPoolExecutor(max_workers=len(streams)) as pool:
            futs = [
                pool.submit(
                    record_stream_forever,
                    name,
                    url,
                    args.out,
                    args.chunk_min,
                    args.stall_s,
                    args.hours,
                    not args.no_frame,
                    idx * 3.0,
                )
                for idx, (name, url) in enumerate(streams.items())
            ]
            for f in futs:
                f.result()
    finally:
        if caff_proc is not None:
            caff_proc.terminate()
    show_status(args.out)


if __name__ == "__main__":
    main()
