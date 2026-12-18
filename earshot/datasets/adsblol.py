"""Clean streaming ADS-B day downloader from adsb.lol GitHub releases (no local tarball stored)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import subprocess
import tarfile
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq


def fetch_adsb_boxes(
    day: str,
    boxes: list[tuple[float, float, float, float]],
    out_parquet: Path,
    max_alt_ft: float = 15000.0,
    t_lo: float | None = None,
    t_hi: float | None = None,
) -> Path:
    """Stream an adsb.lol day tarball for one or more (lat_lo, lat_hi, lon_lo, lon_hi) boxes."""
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if out_parquet.exists():
        return out_parquet

    year = day[:4]
    tag = f"v{day.replace('-', '.')}-planes-readsb-prod-0"
    api_url = f"https://api.github.com/repos/adsblol/globe_history_{year}/releases/tags/{tag}"
    with urllib.request.urlopen(urllib.request.Request(api_url, headers={"User-Agent": "Earshot"}), timeout=30) as r:
        assets = sorted(a["browser_download_url"] for a in json.load(r).get("assets", []) if ".tar." in a["name"])
    if not assets:
        raise RuntimeError(f"No adsb.lol tarball assets found for {day} ({api_url})")

    curl_cmds = "; ".join(f'curl -sL --retry 5 --retry-delay 2 --speed-limit 10000 --speed-time 30 "{u}"' for u in assets)
    proc = subprocess.Popen(f"({curl_cmds})", shell=True, stdout=subprocess.PIPE)
    assert proc.stdout is not None

    schema = pa.schema([
        ("hex", pa.string()), ("type", pa.string()), ("t", pa.float64()),
        ("lat", pa.float64()), ("lon", pa.float64()),
        ("alt_baro_ft", pa.float32()), ("alt_geom_ft", pa.float32()),
        ("gs_kt", pa.float32()), ("track_deg", pa.float32()),
    ])
    buf: dict[str, list] = {k: [] for k in schema.names}
    writer: pq.ParquetWriter | None = None
    n_pts = 0
    tmp = out_parquet.with_suffix(".parquet.tmp")

    def flush() -> None:
        nonlocal writer
        if not buf["t"]:
            return
        tbl = pa.table(buf, schema=schema)
        if writer is None:
            writer = pq.ParquetWriter(tmp, schema, compression="snappy")
        writer.write_table(tbl)
        for v in buf.values():
            v.clear()

    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|*") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                raw = f.read()
                try:
                    if raw[:2] == b"\x1f\x8b":
                        raw = gzip.decompress(raw)
                    obj = json.loads(raw)
                except Exception:
                    continue
                hx = str(obj.get("icao") or "").lower()
                ac_type = str(obj.get("t") or "")
                t0 = float(obj.get("timestamp") or 0.0)
                trace = obj.get("trace") or []
                for pt in trace:
                    if len(pt) < 4:
                        continue
                    ts = t0 + float(pt[0])
                    if t_lo is not None and ts < t_lo:
                        continue
                    if t_hi is not None and ts > t_hi:
                        continue
                    lat, lon = pt[1], pt[2]
                    if lat is None or lon is None:
                        continue
                    if not any(la0 <= lat <= la1 and lo0 <= lon <= lo1 for la0, la1, lo0, lo1 in boxes):
                        continue
                    alt_b = pt[3]
                    if alt_b == "ground":
                        alt_b = 0.0
                    elif alt_b is not None:
                        alt_b = float(alt_b)
                        if alt_b > max_alt_ft:
                            continue
                    else:
                        alt_b = float("nan")
                    alt_g = float(pt[10]) if len(pt) > 10 and isinstance(pt[10], (int, float)) else float("nan")
                    gs = float(pt[4]) if len(pt) > 4 and isinstance(pt[4], (int, float)) else float("nan")
                    trk = float(pt[5]) if len(pt) > 5 and isinstance(pt[5], (int, float)) else float("nan")
                    buf["hex"].append(hx)
                    buf["type"].append(ac_type)
                    buf["t"].append(t0 + float(pt[0]))
                    buf["lat"].append(float(lat))
                    buf["lon"].append(float(lon))
                    buf["alt_baro_ft"].append(alt_b)
                    buf["alt_geom_ft"].append(alt_g)
                    buf["gs_kt"].append(gs)
                    buf["track_deg"].append(trk)
                    n_pts += 1
                    if len(buf["t"]) >= 100_000:
                        flush()
        flush()
    finally:
        if writer is not None:
            writer.close()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    if tmp.exists():
        tmp.rename(out_parquet)
    print(f"Extracted {n_pts:,} ADS-B points for {day} -> {out_parquet}")
    return out_parquet
