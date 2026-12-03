"""Raw audio of the cached A2O hours (data/a2o/audio/<site>_<day>_<hh>/piece.json), for tests that need the waveform
(the contrast detector). Each hour is fetched again from the public API as 5-min FLAC at 8 kHz and stored as one
Opus file (32 kbit/s, 8 kHz mono): data/a2o/raw/<site>_<day>_<hh>.opus. Resumable; data/ is never in git.

Usage: python -I scripts/a2o_raw.py [--procs 4] [--sites 253,254]
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from earshot.datasets import A2O  # noqa: E402

API = "https://api.acousticobservatory.org"
SEG = 300  # s per request (the API's media endpoint serves short pieces)
RAW = A2O / "raw"


def fetch(d):
    out = RAW / f"{d.name}.opus"
    if out.exists():
        return d.name, "cached"
    meta = json.load(open(d / "piece.json"))
    off0, rec, secs = meta["offset_s"], meta["recording"], meta["seconds"]
    with tempfile.TemporaryDirectory(dir=RAW) as tmp:
        parts = []
        for k in range(int(round(secs)) // SEG + (1 if int(round(secs)) % SEG else 0)):
            a, b = off0 + k * SEG, min(off0 + (k + 1) * SEG, off0 + secs)
            f = Path(tmp) / f"s{k:02d}.flac"
            url = f"{API}/audio_recordings/{rec}/media.flac?start_offset={a:.3f}&end_offset={b:.3f}&sample_rate=8000"
            for att in range(5):
                try:
                    subprocess.run(["curl", "-sSf", "-o", str(f), url], check=True, timeout=300)
                    break
                except Exception:
                    if att == 4:
                        return d.name, "failed"
                    time.sleep(5)
            parts.append(f)
        lst = Path(tmp) / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-ac", "1", "-ar", "8000",
                        "-c:a", "libopus", "-b:a", "32k", str(out)], check=True)
    return d.name, "fetched"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--sites", default="")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    sites = {int(x) for x in a.sites.split(",") if x}
    dirs = sorted(d for d in (A2O / "audio").iterdir() if (d / "piece.json").exists() and (not sites or int(d.name.split("_")[0]) in sites))
    with mp.Pool(a.procs) as pool:
        for name, st in pool.imap_unordered(fetch, dirs):
            print(name, st, flush=True)


if __name__ == "__main__":
    main()
