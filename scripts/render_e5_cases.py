"""Re-render the e5 synthetic case recordings (wav, spec.npz, loudness.npz) without running the search.

Audio is not committed, so a new machine has only results/e5c/caseNNN_*.json. This reproduces exactly what
e5_blind_synthetic.py renders (same point, start and seed per case) and checks the rendered truth against the
committed JSON, so the null runs in negatives.py can use the cases again.

Usage: python scripts/render_e5_cases.py DAY.parquet results/e5c --cases 10 [--procs 2]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from e2_real_traffic import REGIONS  # noqa: E402
from e5_blind_synthetic import US  # noqa: E402


def render(job):
    k, day, out, day_t0, radius_km, dur = job
    rng = np.random.default_rng(1000 + k)  # identical draws to e5_blind_synthetic.py
    reg = US[k % len(US)]
    lat0, lon0, _ = REGIONS[reg]
    r, th = radius_km * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
    lat = lat0 + r * np.cos(th) / 111.0
    lon = lon0 + r * np.sin(th) / (111.0 * np.cos(np.deg2rad(lat0)))
    utc_off = -round(lon0 / 15.0) + 1
    start = day_t0 + (9 + utc_off) * 3600 + rng.uniform(0, 7 * 3600)
    case = f"{out}/case{k:03d}_{reg}"
    ref = f"{case}.json"
    kept = json.load(open(ref)) if os.path.exists(ref) else None
    if kept is not None and not os.path.exists(f"{case}.committed.json"):
        shutil.copy(ref, f"{case}.committed.json")
    wav = f"{case}.wav"
    if not os.path.exists(wav):
        subprocess.run([sys.executable, f"{HERE}/synth_recording.py", day, str(lat), str(lon), str(start), str(dur), wav,
                        "--seed", str(k)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    from earshot.audio import decode, from_file
    from earshot.loudness import Loudness
    os.makedirs(case, exist_ok=True)
    if not os.path.exists(f"{case}/spec.npz"):
        from_file(wav).save(f"{case}/spec.npz")
    if not os.path.exists(f"{case}/loudness.npz"):
        Loudness.from_audio(decode(wav, 8000), 8000).save(f"{case}/loudness.npz")
    new = json.load(open(ref))
    same = kept is None or all(new.get(x) == kept.get(x) for x in ("n_tonal", "n_jets", "start", "lat", "lon"))
    if kept is not None and same:  # keep the committed file byte for byte
        shutil.copy(f"{case}.committed.json", ref)
    os.remove(f"{case}.committed.json") if os.path.exists(f"{case}.committed.json") and same else None
    return dict(case=k, region=reg, matches_committed=same, n_tonal=new["n_tonal"], n_jets=new["n_jets"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("out")
    ap.add_argument("--cases", type=int, default=10)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--radius-km", type=float, default=15.0)
    ap.add_argument("--dur", type=float, default=1800.0)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    import pandas as pd
    day_t0 = float(np.floor(pd.read_parquet(a.day, columns=["t"]).t.median() / 86400) * 86400)
    jobs = [(k, a.day, a.out, day_t0, a.radius_km, a.dur) for k in range(a.first, a.first + a.cases)]
    with Pool(a.procs, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(render, jobs):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
