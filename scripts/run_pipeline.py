"""Run every stage on one recording: spectrogram -> events -> loudness -> blind place + time search.

Each stage writes its output under OUTDIR and is skipped if that output exists, so reruns are cheap.

Usage:
  python scripts/run_pipeline.py AUDIO DAY.parquet --center LAT LON --half-km 75 \
      --t-from UNIX --t-to UNIX --out OUTDIR [--truth LAT LON --true-start UNIX]

DAY.parquet comes from scripts/fetch_adsblol_day.sh (any day since 2023, any bounding box).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from earshot.audio import decode, from_file  # noqa: E402
from earshot.config import AudioConfig  # noqa: E402
from earshot.events import detect  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402


def stage(path, fn, label):
    if os.path.exists(path):
        print(f"[skip] {label}: {path}")
        return
    print(f"[run]  {label} ...", flush=True)
    fn()
    print(f"[done] {label}: {path}", flush=True)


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
    ap.add_argument("--n-events", type=int, default=4, help="strongest detected events; every pair is searched")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    spec = f"{a.out}/spec.npz"
    events = f"{a.out}/events.json"
    top = f"{a.out}/events_top{a.n_events}.json"
    loud = f"{a.out}/loudness.npz"

    stage(spec, lambda: from_file(a.audio, AudioConfig()).save(spec), "spectrogram (40-450 Hz, whitened)")

    def run_events():
        from earshot.audio import Spectrogram
        ev = detect(Spectrogram.load(spec))
        json.dump([e.to_dict() for e in ev], open(events, "w"))
        print(f"       {len(ev)} candidate sweeps")
    stage(events, run_events, "flyby events")

    def pick_top():
        ev = json.load(open(events))
        ev.sort(key=lambda e: -e["strength"] * np.sqrt(len(e["t"])))
        json.dump(ev[: a.n_events], open(top, "w"))
        for e in ev[: a.n_events]:
            print(f"       event at {e['t_cpa'] / 60:.2f} min, f0 {e['f0']:.1f} Hz")
    stage(top, pick_top, f"top {a.n_events} events")

    stage(loud, lambda: Loudness.from_audio(decode(a.audio, 8000), 8000).save(loud), "broadband loudness peaks")

    # blind search for every pair among the top events; pool candidates and judge once
    from itertools import combinations
    from earshot.verdict import verdict
    ev = json.load(open(top))
    pooled = []
    for i, j in combinations(range(len(ev)), 2):
        pair = f"{a.out}/pair_{i}{j}.json"
        json.dump([ev[i], ev[j]], open(pair, "w"))
        out = f"{a.out}/blind_{i}{j}"
        cmd = [sys.executable, "-u", f"{HERE}/blind_time_search.py", pair, a.day, "--center", *map(str, a.center),
               "--half-km", str(a.half_km), "--t-from", str(a.t_from), "--t-to", str(a.t_to),
               "--spec", spec, "--loudness", loud, "--out", out]
        if a.truth:
            cmd += ["--truth", *map(str, a.truth)]
        if a.true_start:
            cmd += ["--true-start", str(a.true_start)]
        if not os.path.exists(f"{out}/blind.json"):
            print(f"[run]  blind place + time search, events {i} and {j} ...", flush=True)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        res = json.load(open(f"{out}/blind.json"))
        for r in res.get("all", []):
            pooled.append(dict(r, pair=f"{i}{j}"))
    if not pooled:
        print("\nRESULT none  verdict insufficient events")
        return
    pooled.sort(key=lambda r: -r["score"])
    best = pooled[0]

    def distinct(r):
        return (np.hypot((r["lat"] - best["lat"]) * 111e3, (r["lon"] - best["lon"]) * 84e3) > 2000
                or abs(r["start"] - best["start"]) > 60)

    null = [r["score"] for r in pooled[1:] if distinct(r)]
    label, p, gap, lam = verdict(best["score"], null, n_tail=min(20, len(null)))
    summary = dict(best=best, verdict=label, p_value=p, margin=gap, n_pooled=len(pooled))
    json.dump(dict(summary, all=pooled), open(f"{a.out}/result.json", "w"), indent=1)
    extra = f"  err {best['err_m']:.0f} m, start err {best['start_err_s']:+.0f} s" if "err_m" in best else ""
    print(f"\nRESULT {best['lat']:.5f}, {best['lon']:.5f}  start {best['start']:.0f}  verdict {label} (p = {p:.3f}, "
          f"lead {gap:.1f}, pair {best['pair']}){extra}")


if __name__ == "__main__":
    main()
