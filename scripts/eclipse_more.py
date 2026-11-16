"""More public sites for the real-flyby data: choose Eclipse Soundscapes sites by traffic, fetch 4 h, place them.

Resumable driver, one line printed per finished unit. Stages (each skips what is done):
  candidates  the dataset's 2024-04-08 site records (Zenodo community `eclipsesoundscapes`: the site's latitude and
              longitude from the record's description, the WAV files from its file_list.csv). A site is a candidate
              when it has a continuous WAV starting 11:00-19:20 UTC on 2024-04-08 that holds at least 4 h (the ADS-B
              day ends at 24:00 UTC and the pipeline reads 38 min past the end of the hour) and is not one of the
              14 pilot sites. Ranked by ADS-B only, never by anything heard: the number of propeller aircraft and
              helicopters (every non-jet, as the score tests them) whose closest approach to the reported point is
              within CLOSE_M (slant) and falls inside the first 4 h of the WAV.
              Writes data/eclipse_more/sites.csv (with coordinates: not in git) and results/eclipse_more/candidates.csv
              (no coordinates).
  run         for the best `--n` candidates in rank order: fetch the first 4 h (HTTP range into the ZIP, streamed and
              resumed on connection resets), spectrogram and loudness, cut into 4 hour pieces, delete the WAV and the
              4 h spectrogram (the pieces hold the same), run scripts/eclipse_joint.py --site N (results in
              results/eclipse_joint as for the pilot) and apply the pilot's rule (docs/data_science.md 4.8): placed
              when the place chosen without an hour ranks in the best 5 % of that hour's map for at least 3 hours of 4.
              The next AHEAD sites are fetched while the current one is scored. Stops fetching when free space falls under
              MIN_FREE_GB. Writes results/eclipse_more/sites_run.csv.
  flybys      scripts/real_flybys.py on the pilot's 6 sites and every newly placed one (results/real_flybys/).

Usage: python scripts/eclipse_more.py candidates
       python scripts/eclipse_more.py run [--n 20] [--procs 3]
       python scripts/eclipse_more.py flybys [--procs 4]
"""
import argparse
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

UA = {"User-Agent": "python-urllib"}
COMMUNITY = "https://zenodo.org/api/communities/eclipsesoundscapes/records"
DATA = ROOT / "data" / "eclipse_more"
AUDIO = ROOT / "data" / "eclipse_pilot"  # same place as the pilot's audio: eclipse_joint.load_pieces reads it there
RES = ROOT / "results" / "eclipse_more"
DAY = ROOT / "data" / "adsb_20240408_conus_low.parquet"
SECONDS = 14400
TAG, PARTS = "4h", 4
CLOSE_M = 3000.0
START_UTC = (11 * 3600, 19 * 3600 + 20 * 60)
MIN_FREE_GB = 4.0
AHEAD = 2
PILOT_PLACED_OLD = [912, 756, 917, 910, 755, 921]  # the sites of results/real_flybys/flybys.csv before this script


def log(msg):
    print(msg, flush=True)


def get(url, timeout=120, tries=8, headers=None):
    """GET with retries and backoff (Zenodo resets connections and rate-limits)."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(headers or {})}), timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 404:
                raise
            if k == tries - 1:
                raise
            time.sleep(min(300, 10 * 2 ** k))


# ---------------------------------------------------------------- candidates

def records():
    """All 2024-04-08 records of the community, cached in data/eclipse_more/records.json."""
    f = DATA / "records.json"
    if f.exists():
        return json.load(open(f))
    out, page = [], 1
    while True:
        d = json.loads(get(f"{COMMUNITY}?size=25&page={page}&q=%222024-04-08%22&sort=newest"))
        hits = d["hits"]["hits"]
        out += [dict(id=h["id"], title=h["metadata"]["title"], description=h["metadata"].get("description", ""),
                     files=[x["key"] for x in h.get("files", [])]) for h in hits]
        if not hits or len(out) >= d["hits"]["total"]:
            break
        page += 1
        time.sleep(1.0)
    DATA.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(f, "w"))
    return out


def file_list(rid):
    f = DATA / "file_lists" / f"{rid}.csv"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(get(f"https://zenodo.org/api/records/{rid}/files/file_list.csv/content"))
        time.sleep(0.5)
    return pd.read_csv(f)


def site_list():
    """One row per site with a usable daytime WAV on 2024-04-08 (the newest record of each ESID)."""
    rows, seen = [], set()
    for r in records():
        m = re.search(r"2024-04-08.*ESID\s*#?\s*(\d+)", r["title"])
        if not m or "file_list.csv" not in r["files"]:
            continue
        esid = int(m.group(1))
        if esid in seen:
            continue
        txt = re.sub(r"<[^>]+>|&nbsp;", " ", r["description"])
        la, lo = re.search(r"Latitude:\s*(-?\d+\.\d+)", txt), re.search(r"Longitude:\s*(-?\d+\.\d+)", txt)
        if not (la and lo):
            continue
        try:
            fl = file_list(r["id"])
        except Exception as e:  # noqa: BLE001
            log(f"ESID_{esid}: no file list ({type(e).__name__})")
            continue
        seen.add(esid)
        name, notes = fl.columns[0], fl.columns[-1]
        by = [c for c in fl.columns if "Bytes" in c]
        if by:
            fl["_bytes"] = pd.to_numeric(fl[by[0]], errors="coerce")
        else:  # some lists give KB only
            fl["_bytes"] = pd.to_numeric(fl[[c for c in fl.columns if "KB" in c][0]], errors="coerce") * 1024
        size = "_bytes"
        w = fl[fl[name].astype(str).str.match(r"^20240408_\d{6}\.WAV$")].copy()
        w["start"] = [int(x[9:11]) * 3600 + int(x[11:13]) * 60 + int(x[13:15]) for x in w[name]]
        w = w[(pd.to_numeric(w[size], errors="coerce") >= 1024 + 96000 * SECONDS) & w.start.between(*START_UTC)].sort_values("start")
        if not len(w):
            continue
        x = w.iloc[0]
        zipm = re.search(r"(ESID_\S+?\.zip)", str(x[notes]))
        rows.append(dict(esid=esid, lat=float(la.group(1)), lon=float(lo.group(1)), zenodo_record_id=int(r["id"]),
                         daytime_wav=str(x[name]), wav_bytes=int(x[size]), zip_key=zipm.group(1) if zipm else ""))
    return pd.DataFrame(rows)


def close_props(table, lat, lon, t0, t1):
    """Non-jet aircraft whose closest approach to (lat, lon) is within CLOSE_M and inside [t0, t1]: (count, per hour)."""
    import pyarrow.compute as pc
    from earshot.adsb import engine_class, flights
    from earshot.terrain import elevation
    half = 5.0
    dlat = (half + 6.0) / 111.0
    dlon = dlat / np.cos(np.deg2rad(lat))
    m = pc.and_(pc.and_(pc.greater_equal(table["t"], t0 - 2300 - 60), pc.less_equal(table["t"], t1 + 2300 + 60)),
                pc.and_(pc.and_(pc.greater_equal(table["lat"], lat - dlat), pc.less_equal(table["lat"], lat + dlat)),
                        pc.and_(pc.greater_equal(table["lon"], lon - dlon), pc.less_equal(table["lon"], lon + dlon))))
    d = table.filter(m).to_pandas()
    for c in ("hex", "type", "src"):
        if c in d:
            d[c] = d[c].astype(object)
    hours = np.zeros(PARTS, int)
    if not len(d):
        return 0, hours
    segs = flights(d, lat, lon, half, t0 - 2300, t1 + 2300, ground_m=float(elevation(lat, lon)),
                   keep=("prop", "rotor", "unknown", "jet"))
    best = {}
    O = np.array([0.0, 0.0, 1.5])
    for s in segs:
        if engine_class(s.type) == "jet":
            continue
        r = np.linalg.norm(s.xyz - O, axis=1)
        i = int(np.argmin(r))
        if r[i] <= CLOSE_M and t0 + 10 <= s.t[i] <= t1 - 10 and (s.source not in best or r[i] < best[s.source][0]):
            best[s.source] = (r[i], s.t[i])
    for _, tc in best.values():
        hours[min(PARTS - 1, int((tc - t0) / ((t1 - t0) / PARTS)))] += 1
    return len(best), hours


def candidates():
    import pyarrow.parquet as pq
    RES.mkdir(parents=True, exist_ok=True)
    sl = site_list()
    pilot = {int(s.split("_")[1]) for s in pd.read_csv(ROOT / "results/eclipse_pilot/passes.csv").site.unique()}
    log(f"{len(records())} records, {len(sl)} sites with a daytime WAV of >= 4 h on 2024-04-08, {len(sl[sl.esid.isin(pilot)])} of them pilot sites")
    sl = sl[~sl.esid.isin(pilot)].reset_index(drop=True)
    table = pq.read_table(DAY, columns=["hex", "type", "t", "lat", "lon", "alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg", "src"])
    n, per = [], []
    for _, s in sl.iterrows():
        t0 = datetime.strptime(s.daytime_wav[:-4], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
        c, h = close_props(table, s.lat, s.lon, t0, t0 + SECONDS)
        n.append(c)
        per.append(h)
    sl["close_props"] = n
    sl["hours_with_close"] = [int((h > 0).sum()) for h in per]
    sl["close_by_hour"] = ["/".join(map(str, h)) for h in per]
    sl = sl.sort_values(["close_props", "hours_with_close", "esid"], ascending=[False, False, True]).reset_index(drop=True)
    sl["rank"] = np.arange(1, len(sl) + 1)
    sl.to_csv(DATA / "sites.csv", index=False)
    sl["wav_start_utc"] = [f"{w[9:11]}:{w[11:13]}" for w in sl.daytime_wav]
    sl[["rank", "esid", "zenodo_record_id", "wav_start_utc", "close_props", "close_by_hour", "hours_with_close"]].to_csv(
        RES / "candidates.csv", index=False)
    log(f"{len(sl)} candidates ranked; top 40 have {sl.close_props.head(40).min()}-{sl.close_props.max()} close props in 4 h; "
        f"{int((sl.close_props > 0).sum())} have at least one")


# ---------------------------------------------------------------- fetch

def free_gb():
    st = os.statvfs(ROOT / "data")
    return st.f_bavail * st.f_frsize / 1e9


class Tail(io.RawIOBase):
    """The last MB of the ZIP (its central directory), enough for zipfile to list the entries."""

    def __init__(self, url, size):
        self.size, self.pos = size, 0
        self.n = min(size, 4 << 20)
        self.tail = get(url, headers={"Range": f"bytes={size - self.n}-{size - 1}"})

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off, io.SEEK_END: self.size + off}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        lo = self.pos - (self.size - self.n)
        if lo < 0:
            raise OSError("read outside the cached tail")
        data = self.tail[lo:lo + len(b)]
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def stream_excerpt(url, zi, out, seconds):
    """Decompress the first `seconds` of a 48 kHz 16-bit mono WAV entry (zi: its ZipInfo, or None when the URL is
    the WAV itself), streaming the bytes by HTTP range and resuming from the last byte received after a reset.
    Returns the seconds written."""
    want = 4096 + 96000 * seconds
    if zi is None:
        pos, end, d = 0, want - 1, None
    else:
        head = get(url, headers={"Range": f"bytes={zi.header_offset}-{zi.header_offset + 29}"})
        fn, ex = struct.unpack("<HH", head[26:30])
        pos = zi.header_offset + 30 + fn + ex
        end = pos + zi.compress_size - 1
        d = zlib.decompressobj(-15) if zi.compress_type == 8 else None
    raw = bytearray()
    fails = 0
    while len(raw) < want and pos <= end:
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={pos}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                while len(raw) < want:
                    c = r.read(1 << 20)
                    if not c:
                        break
                    pos += len(c)
                    raw.extend(d.decompress(c) if d else c)
            if len(raw) < want and pos <= end:
                raise ConnectionError("stream ended early")
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            fails += 1
            if fails > 30:
                raise
            time.sleep(min(120, 5 * fails))
    if raw[:4] != b"RIFF" or struct.unpack("<HHI", raw[20:28]) != (1, 1, 48000) or struct.unpack("<H", raw[34:36])[0] != 16:
        raise ValueError("not a 48 kHz 16-bit mono PCM WAV: %r" % (struct.unpack("<HHI", raw[20:28]),))
    off = raw.find(b"data", 36)
    hdr = off + 8
    n_pcm = min(96000 * seconds, ((len(raw) - hdr) // 2) * 2)
    raw = raw[:hdr + n_pcm]
    struct.pack_into("<I", raw, 4, len(raw) - 8)
    struct.pack_into("<I", raw, hdr - 4, n_pcm)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.write_bytes(raw)
    tmp.rename(out)
    return n_pcm / 96000


def source_key(rid, row):
    """The record's file that holds the daytime WAV: the WAV itself, the ZIP the file list names, the day's ZIP, or
    the site's only ZIP."""
    files = next((r["files"] for r in records() if str(r["id"]) == str(rid)), [])
    if row.daytime_wav in files:
        return row.daytime_wav
    if isinstance(row.zip_key, str) and row.zip_key in files:
        return row.zip_key
    zips = [f for f in files if f.endswith(".zip")]
    day = [f for f in zips if f.endswith("_2024_04_08.zip")]
    return day[0] if day else zips[0] if len(zips) == 1 else None


def prepare(row):
    """Fetch, spectrogram, loudness and the 4 hour pieces of one site; deletes the WAV and the 4 h spectrogram.
    Returns a status string ('ok' or the reason it failed)."""
    import eclipse_joint as J
    from earshot.audio import decode, from_file
    from earshot.loudness import Loudness
    esid, wav_name = int(row.esid), str(row.daytime_wav)
    d = AUDIO / f"ESID_{esid}"
    work = d / f"split_{TAG}_{PARTS}"
    if (work / "ABCDEFGH"[PARTS - 1] / "piece.json").exists():
        return "ok"
    base = d / f"{wav_name[:-4]}_{TAG}"
    wav, npz, loud = Path(f"{base}.wav"), Path(f"{base}.npz"), Path(f"{base}_loud.npz")
    if not (npz.exists() and loud.exists()):
        if not wav.exists():
            rid = int(row.zenodo_record_id)
            key = source_key(rid, row)
            if key is None:
                return "failed: WAV not in the ZIP"
            url = f"https://zenodo.org/api/records/{rid}/files/{key}/content"
            if key == wav_name:  # the WAV is a file of the record
                got = stream_excerpt(url, None, wav, SECONDS)
            else:
                size = None
                for k in range(8):
                    try:
                        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60) as r:
                            size = int(r.headers["Content-Length"])
                        break
                    except urllib.error.HTTPError as e:
                        if e.code == 404:
                            return f"failed: WAV not in the ZIP ({key} not found)"
                        time.sleep(min(300, 10 * 2 ** k))
                    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                        time.sleep(min(300, 10 * 2 ** k))
                if size is None:
                    return "failed: no answer from Zenodo"
                with zipfile.ZipFile(io.BufferedReader(Tail(url, size), buffer_size=65536)) as zf:
                    zi = [z for z in zf.infolist() if z.filename.endswith(wav_name) and z.file_size > 1_000_000]
                if not zi:
                    return "failed: WAV not in the ZIP"
                got = stream_excerpt(url, zi[0], wav, SECONDS)
            if got < 0.97 * SECONDS:
                wav.unlink()
                return f"failed: only {got:.0f} s decoded"
        from_file(str(wav)).save(str(npz))
        Loudness.from_audio(decode(str(wav), 8000), 8000).save(str(loud))
    for p, off, dur in J.halves(npz, work, PARTS):
        json.dump([off, dur], open(p / "piece.json", "w"))
    wav.unlink(missing_ok=True)
    npz.unlink(missing_ok=True)
    return "ok"


# ---------------------------------------------------------------- run

def judge(esid):
    f = ROOT / "results" / "eclipse_joint" / f"ESID_{esid:04d}.json"
    if not f.exists():
        return None
    r = json.load(open(f))
    ps = [q["p"] for q in r["leave_one_out"]]
    return dict(placed=int(sum(p <= 0.05 for p in ps) >= 3), hours_passing=int(sum(p <= 0.05 for p in ps)),
                loo_p="/".join(f"{p:.3f}" for p in ps), summed_score=round(r["all"]["score"], 1),
                from_reported_m=round(r["all"]["from_reported_m"]), clock_s=r["clock_s"])


def run(n, procs):
    sl = pd.read_csv(DATA / "sites.csv").head(n)
    st_f = RES / "sites_run.csv"
    done = pd.read_csv(st_f) if st_f.exists() else pd.DataFrame(columns=["rank", "esid"])
    status = {int(r.esid): r.to_dict() for _, r in done.iterrows()}
    final = ("ok", "failed: ValueError", "failed: WAV not", "failed: only", "failed: eclipse_joint")

    def again(e):  # not tried yet, interrupted, or failed for a reason that may pass (network, disk)
        return e not in status or not str(status[e].get("status")).startswith(final) or (
            status[e]["status"] == "ok" and judge(e) is None)
    todo = [r for _, r in sl.iterrows() if again(int(r.esid))]
    pre = {}

    def bg(row):
        try:
            pre[int(row.esid)] = prepare(row)
        except Exception as e:  # noqa: BLE001  one site failing must not stop the others
            pre[int(row.esid)] = f"failed: {type(e).__name__}: {str(e)[:80]}"

    def start(row):
        if free_gb() < MIN_FREE_GB:
            pre[int(row.esid)] = f"skipped: {free_gb():.1f} GB free"
            return None
        th = threading.Thread(target=bg, args=(row,))
        th.start()
        return th

    ths = {}  # fetches run AHEAD sites ahead of the scoring (the fetch, not the scoring, is the slow part)
    for i, row in enumerate(todo):
        esid, t_start = int(row.esid), time.time()
        for j in range(i, min(len(todo), i + 1 + AHEAD)):
            if j not in ths:
                ths[j] = start(todo[j])
        if ths[i] is not None:
            ths[i].join()
        s = pre.get(esid, "failed")
        rec = dict(rank=int(row["rank"]), esid=esid, close_props=int(row.close_props), status=s)
        if s == "ok":
            if judge(esid) is None:
                lf = DATA / "logs" / f"joint_{esid}.log"
                lf.parent.mkdir(parents=True, exist_ok=True)
                with open(lf, "w") as fh:
                    rc = subprocess.call([sys.executable, str(HERE / "eclipse_joint.py"), "--site", str(esid), "--procs", str(procs)],
                                         cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
                if rc != 0:
                    rec["status"] = f"failed: eclipse_joint exit {rc}"
            j = judge(esid)
            if j:
                rec.update(j)
        status[esid] = rec
        pd.DataFrame(sorted(status.values(), key=lambda r: r["rank"])).to_csv(st_f, index=False)
        if "placed" in rec:
            log(f"ESID_{esid} (rank {rec['rank']}, {rec['close_props']} close props): {'PLACED' if rec['placed'] else 'not placed'}, "
                f"{rec['hours_passing']} hours of 4 (p {rec['loo_p']}), summed score {rec['summed_score']}, "
                f"{rec['from_reported_m']} m from the reported point; {(time.time() - t_start) / 60:.1f} min; {free_gb():.1f} GB free")
        else:
            log(f"ESID_{esid} (rank {rec['rank']}): {rec['status']}")


def flybys(procs):
    st = pd.read_csv(RES / "sites_run.csv")
    new = [int(e) for e in st[st.get("placed", pd.Series(0, index=st.index)).fillna(0) == 1].esid]
    sites = PILOT_PLACED_OLD + [e for e in new if e not in PILOT_PLACED_OLD]
    old = pd.read_csv(ROOT / "results/real_flybys/flybys.csv")
    shutil.copy(ROOT / "results/real_flybys/flybys.csv", DATA / "flybys_before.csv")
    subprocess.check_call([sys.executable, str(HERE / "real_flybys.py"), "--sites", ",".join(map(str, sites)), "--procs", str(procs)], cwd=ROOT)
    now = pd.read_csv(ROOT / "results/real_flybys/flybys.csv")
    same = now[now.site.isin(old.site.unique())][old.columns].reset_index(drop=True).equals(old)
    log(f"flybys: {len(now)} aircraft tested at {now.site.nunique()} sites, {int(now.found.sum())} found; pilot rows identical: {same}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["candidates", "run", "flybys"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    os.chdir(ROOT)
    DATA.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == "candidates":
        candidates()
    elif a.stage == "run":
        run(a.n, a.procs)
    else:
        flybys(a.procs)


if __name__ == "__main__":
    main()
