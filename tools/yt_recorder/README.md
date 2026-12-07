# Resilient Multi-Stream YouTube Live Recorder

Records one or more YouTube Live streams in parallel into crash-safe `.mka` audio chunks with automatic recovery from Wi-Fi drops, laptop sleep/wake, and stream hiccups.

## Quick Start

Record multiple streams from a JSON config (recommended):
```bash
uv run python tools/yt_recorder/record.py \
  --config tools/yt_recorder/streams.example.json \
  --out data/youtube_live \
  --chunk-min 30 \
  --keep-awake
```

Or pass streams inline:
```bash
uv run python tools/yt_recorder/record.py \
  --url winterpark=https://www.youtube.com/watch?v=pe4xqyzhrK8 \
  --url cam2=https://www.youtube.com/watch?v=... \
  --hours 4
```

Check captured hours and chunks at any time:
```bash
uv run python tools/yt_recorder/record.py --status data/youtube_live
```

## How it survives sleep / Wi-Fi drops
- **Crash-safe `.mka` chunks:** Matroska container with `-c:a copy` stays playable right up to the exact second power or Wi-Fi is lost.
- **Stall watchdog (`--stall-s 45`):** If a chunk stops growing for 45 s (e.g. Wi-Fi froze or Mac woke up with a dead socket), `ffmpeg` is terminated cleanly and reconnected with fresh `yt-dlp` URLs and exponential backoff (`5s -> 60s`).
- **Auto-resume:** Restarting after a reboot continues at the next `chunk_NNN_*.mka` without overwriting past files.
- **Timestamp provenance:** Appends exact `utc_start` / `utc_end` / `duration_s` to `<stream>/manifest.jsonl` and grabs 1 JPEG frame (`frames/chunk_NNN_*.jpg`) per chunk so on-screen webcam clocks can verify exact UTC.
