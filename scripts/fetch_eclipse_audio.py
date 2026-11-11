"""Fetch the first hour of each Eclipse Soundscapes pilot site's daytime recording and make its spectrogram.

The recordings are public (Zenodo, one ZIP per site and day, each WAV ~12 h, 4 GB). Only the first `--seconds` of
the daytime WAV are read, by HTTP range request into the ZIP (scripts/eclipse_pilot.py extract_wav_excerpt).
Writes data/eclipse_pilot/ESID_<id>/<wav>_1h.wav, <wav>_1h.npz (earshot.audio spectrogram) and <wav>_1h_loud.npz
(earshot.loudness), the files scripts/eclipse_heard.py, detector_hit_rate.py and eclipse_verify.py read.
Nothing here is committed (data/ is ignored).

Usage: python scripts/fetch_eclipse_audio.py [--sites 175,377,...] [--seconds 3600]
"""
import argparse
import io
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from earshot.audio import decode, from_file  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from eclipse_pilot import HttpRangeFile, extract_wav_excerpt  # noqa: E402

UA = {"User-Agent": "python-urllib"}


def fetch(row, out_dir: Path, seconds: int, tag: str = "1h"):
    esid, wav_name = int(row["esid"]), str(row["daytime_wav"])
    d = out_dir / f"ESID_{esid}"
    wav, npz, loud = d / f"{wav_name[:-4]}_{tag}.wav", d / f"{wav_name[:-4]}_{tag}.npz", d / f"{wav_name[:-4]}_{tag}_loud.npz"
    if npz.is_file() and loud.is_file():
        return "cached"
    if not wav.is_file():
        rid = int(row["zenodo_record_id"])
        day = f"{wav_name[:4]}_{wav_name[4:6]}_{wav_name[6:8]}"  # the ZIP of the recording's day: ESID_<id>_YYYY_MM_DD.zip
        with urllib.request.urlopen(urllib.request.Request(f"https://zenodo.org/api/records/{rid}", headers=UA), timeout=60) as resp:
            keys = [f["key"] for f in json.load(resp)["files"]]
        key = [k for k in keys if k.endswith(f"_{day}.zip")][0]
        url = f"https://zenodo.org/api/records/{rid}/files/{key}/content"
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60) as resp:
            zsize = int(resp.headers["Content-Length"])
        with zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url, zsize), buffer_size=65536)) as zf:
            zi = [z for z in zf.infolist() if z.filename.endswith(wav_name) and z.file_size > 1_000_000][0]
            got = extract_wav_excerpt(url, zsize, zi, wav, max_seconds=seconds)
        if got < 0.9 * seconds:
            print(f"  ESID_{esid}: only {got:.0f} s decoded", flush=True)
    from_file(str(wav)).save(str(npz))
    Loudness.from_audio(decode(str(wav), 8000), 8000).save(str(loud))
    return "fetched"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", help="comma-separated ESIDs (default: the 14 sites of results/eclipse_pilot/passes.csv)")
    ap.add_argument("--seconds", type=int, default=3600)
    ap.add_argument("--tag", default="1h", help="suffix of the files written (use e.g. 4h with --seconds 14400)")
    ap.add_argument("--out", default="data/eclipse_pilot")
    a = ap.parse_args()
    sites = pd.read_csv("results/eclipse_pilot/sites.csv")
    want = ({int(x) for x in a.sites.split(",")} if a.sites else
            {int(s.split("_")[1]) for s in pd.read_csv("results/eclipse_pilot/passes.csv").site.unique()})
    os.makedirs(a.out, exist_ok=True)
    for _, row in sites[sites.esid.isin(want)].iterrows():
        try:
            print(f"ESID_{int(row['esid'])}: {fetch(row, Path(a.out), a.seconds, a.tag)}", flush=True)
        except Exception as e:  # one site failing must not stop the others
            print(f"ESID_{int(row['esid'])}: FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
