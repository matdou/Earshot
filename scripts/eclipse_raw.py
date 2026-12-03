"""Raw audio of the Eclipse Soundscapes sites, longer than the cached hour, for the contrast detector: the first N hours
of each site's daytime WAV, extracted from its Zenodo ZIP by HTTP range requests (scripts/fetch_eclipse_audio.py),
then converted to Opus 8 kHz 32 kbit/s and the WAV deleted (a 4 h WAV is about 1.4 GB, the Opus about 60 MB), one
site at a time so that the disk never holds more than one WAV.
Output: data/eclipse_pilot/ESID_<id>/<start>_<N>h.opus (never in git). Resumable.
Usage: python -I scripts/eclipse_raw.py [--hours 4] [--sites 175,231]
"""
import argparse
import io
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fetch_eclipse_audio as F  # noqa: E402

DATA = HERE.parent / "data/eclipse_pilot"


def fetch(row, hours):
    esid, name = int(row["esid"]), str(row["daytime_wav"])
    d = DATA / f"ESID_{esid}"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{name[:-4]}_{hours}h.opus"
    if out.exists():
        return "cached"
    wav = d / f"{name[:-4]}_{hours}h_tmp.wav"
    rid = int(row["zenodo_record_id"])
    day = f"{name[:4]}_{name[4:6]}_{name[6:8]}"
    with urllib.request.urlopen(urllib.request.Request(f"https://zenodo.org/api/records/{rid}", headers=F.UA), timeout=60) as r:
        key = [f["key"] for f in json.load(r)["files"] if f["key"].endswith(f"_{day}.zip")][0]
    url = f"https://zenodo.org/api/records/{rid}/files/{key}/content"
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=F.UA), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    with zipfile.ZipFile(io.BufferedReader(F.HttpRangeFile(url, size), buffer_size=65536)) as zf:
        zi = [z for z in zf.infolist() if z.filename.endswith(name) and z.file_size > 1_000_000][0]
        got = F.extract_wav_excerpt(url, size, zi, wav, max_seconds=hours * 3600)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-ac", "1", "-ar", "8000", "-c:a", "libopus", "-b:a", "32k",
                    str(out)], check=True)
    wav.unlink()
    return f"fetched {got / 3600:.2f} h"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=4)
    ap.add_argument("--sites", default="")
    a = ap.parse_args()
    S = pd.read_csv(DATA / "sites.csv")
    have = {int(p.name.split("_")[1]) for p in DATA.glob("ESID_*") if any(p.glob("*_1h.wav"))}
    want = {int(x) for x in a.sites.split(",") if x} or have
    for _, row in S[S.esid.isin(want)].iterrows():
        try:
            print(f"ESID_{int(row['esid'])}: {fetch(row, a.hours)}", flush=True)
        except Exception as e:
            print(f"ESID_{int(row['esid'])}: FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
