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
import struct
import subprocess
import sys
import urllib.request
import zipfile
import zlib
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
    rid = int(row["zenodo_record_id"])
    day = f"{name[:4]}_{name[4:6]}_{name[6:8]}"
    with urllib.request.urlopen(urllib.request.Request(f"https://zenodo.org/api/records/{rid}", headers=F.UA), timeout=60) as r:
        allkeys = [f["key"] for f in json.load(r)["files"]]
    keys = [k for k in allkeys if k.endswith(".zip")]
    # pilot sites: one ZIP per day (..._<YYYY_MM_DD>.zip); later records: one ESID_<id>.zip (or ESID_<0id>.zip) for the
    # whole deployment; some records hold the WAV files themselves, unzipped
    zkey = ([k for k in keys if k.endswith(f"_{day}.zip")] or [k for k in keys if k in (f"ESID_{esid}.zip", f"ESID_{esid:03d}.zip")])
    want = 48000 * 2 * hours * 3600
    tmp = out.with_suffix(".part.opus")
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "s16le", "-ar", "48000", "-ac", "1", "-i", "pipe:0", "-ar", "8000",
                           "-c:a", "libopus", "-b:a", "32k", str(tmp)], stdin=subprocess.PIPE)
    if zkey:
        url = f"https://zenodo.org/api/records/{rid}/files/{zkey[0]}/content"
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=F.UA), timeout=60) as r:
            size = int(r.headers["Content-Length"])
        with zipfile.ZipFile(io.BufferedReader(F.HttpRangeFile(url, size), buffer_size=65536)) as zf:
            zi = [z for z in zf.infolist() if z.filename.endswith(name) and z.file_size > 1_000_000][0]
        # stream the entry: range request read in 1 MB chunks, inflated on the fly, PCM piped to ffmpeg (no WAV on disk)
        req = urllib.request.Request(url, headers={"Range": f"bytes={zi.header_offset}-{zi.header_offset + zi.compress_size + 1024}", **F.UA})
        dec = zlib.decompressobj(-15) if zi.compress_type else None
    elif name in allkeys:
        url = f"https://zenodo.org/api/records/{rid}/files/{name}/content"
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{want + 65536}", **F.UA})
        dec = None
    else:
        raise RuntimeError(f"no ZIP and no {name} in record {rid}")
    try:
        stream(req, ff, want, zkey, dec)
    except BaseException:
        ff.kill()
        ff.wait()
        tmp.unlink(missing_ok=True)
        raise
    got = stream.got
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    if got < 0.999 * want:  # the transfer stopped early (a WAV shorter than asked would be the same: never kept)
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"short transfer: {got / 96000 / 3600:.2f} h of {hours} h")
    tmp.rename(out)
    return f"fetched {got / 96000 / 3600:.2f} h"


def stream(req, ff, want, zkey, dec):
    """Read the WAV bytes of req (skipping a ZIP local header if zkey), inflate if needed, pipe PCM to ffmpeg."""
    got = 0
    with urllib.request.urlopen(req, timeout=60) as r:
        head = r.read(4096)
        if zkey:  # ZIP local file header: 30 bytes + file name + extra field
            fl, el = struct.unpack("<HH", head[26:30])
            head = head[30 + fl + el:]
        chunk, first = head, True
        while got < want and chunk:
            raw = dec.decompress(chunk) if dec else chunk
            if first and raw:
                k = raw.find(b"data")  # skip the WAV header
                raw, first = (raw[k + 8:] if k >= 0 else raw[44:]), False
            raw = raw[:want - got]
            ff.stdin.write(raw)
            got += len(raw)
            chunk = r.read(1 << 20)
    ff.stdin.close()
    stream.got = got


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
