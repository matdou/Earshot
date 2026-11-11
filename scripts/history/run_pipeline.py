"""Run every stage on one recording: spectrogram -> events -> loudness -> blind place + time search.

Stages are content-keyed and timed; interrupted searches resume completed candidates.

Usage:
  python scripts/history/run_pipeline.py AUDIO DAY.parquet --center LAT LON --half-km 75 \
      --t-from UNIX --t-to UNIX --out OUTDIR [--truth LAT LON --true-start UNIX]

DAY.parquet comes from scripts/history/fetch_adsblol_day.sh (any day since 2023, any bounding box).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))
from earshot.audio import decode, from_file  # noqa: E402
from earshot.config import AudioConfig  # noqa: E402
from earshot.events import detect  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.runtime import StageCache, file_hash  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("day")
    ap.add_argument("--center", nargs=2, type=float, required=True)
    ap.add_argument("--half-km", type=float, default=75.0)
    ap.add_argument("--t-from", type=float, required=True)
    ap.add_argument("--t-to", type=float, required=True)
    ap.add_argument("--truth", nargs=2, type=float)
    ap.add_argument("--true-start", type=float)
    ap.add_argument("--n-events", type=int, default=6, help="strongest detected events; every pair is joined")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-cache", action="store_true", help="recompute all stages and candidate scores")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    spec = f"{a.out}/spec.npz"
    events = f"{a.out}/events.json"
    top = f"{a.out}/events_top{a.n_events}.json"
    loud = f"{a.out}/loudness.npz"
    ffmpeg_version = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout
    cache = StageCache(a.out, inputs=[a.audio], parameters={"ffmpeg": ffmpeg_version}, enabled=not a.no_cache)

    cache.artifact("spectrogram", spec, lambda: from_file(a.audio, AudioConfig()).save(spec))

    def run_events():
        from earshot.audio import Spectrogram
        ev = detect(Spectrogram.load(spec))
        json.dump([e.to_dict() for e in ev], open(events, "w"))
        print(f"       {len(ev)} candidate sweeps")
    cache.artifact("flyby events", events, run_events)

    def pick_top():
        ev = json.load(open(events))
        ev.sort(key=lambda e: -e["strength"] * np.sqrt(len(e["t"])))
        json.dump(ev[: a.n_events], open(top, "w"))
        for e in ev[: a.n_events]:
            print(f"       event at {e['t_cpa'] / 60:.2f} min, f0 {e['f0']:.1f} Hz")
    cache.artifact(f"top {a.n_events} events", top, pick_top)

    cache.artifact("broadband loudness peaks", loud, lambda: Loudness.from_audio(decode(a.audio, 8000), 8000).save(loud))

    # one blind search over every pair among the top events (pooled candidates, one verdict)
    out = f"{a.out}/blind"
    cmd = [sys.executable, "-u", f"{HERE}/blind_time_search.py", top, a.day, "--center", *map(str, a.center),
           "--half-km", str(a.half_km), "--t-from", str(a.t_from), "--t-to", str(a.t_to), "--n-events", str(a.n_events),
           "--spec", spec, "--loudness", loud, "--out", out]
    if a.truth:
        cmd += ["--truth", *map(str, a.truth)]
    if a.true_start:
        cmd += ["--true-start", str(a.true_start)]
    if a.no_cache:
        cmd += ["--no-cache"]
    search_key = {"day": file_hash(a.day), "arguments": cmd[3:]}
    cache.artifact("blind place + time search", f"{out}/blind.json",
                   lambda: subprocess.run(cmd, check=True), key=search_key)
    res = json.load(open(f"{out}/blind.json"))
    json.dump(res, open(f"{a.out}/result.json", "w"), indent=1)
    b = res["best"]
    if b is None:
        print(f"\nRESULT none  verdict {res['verdict']}")
        return
    extra = f"  err {b['err_m']:.0f} m, start err {b['start_err_s']:+.0f} s" if "err_m" in b else ""
    print(f"\nRESULT {b['lat']:.5f}, {b['lon']:.5f}  start {b['start']:.0f}  verdict {res['verdict']} "
          f"(p = {res['p_value']:.3f}, lead {res['margin']:.1f}){extra}")


if __name__ == "__main__":
    main()
