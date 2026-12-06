"""Clean Australian Acoustic Observatory (A2O) data source for Earshot v2.

Private site coordinates live ONLY in `data/a2o/private_sites.json` (gitignored via `data/`).
All downloaded audio and ADS-B parquets are cached cleanly under `data/a2o/` (also gitignored).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

API = "https://api.acousticobservatory.org"
A2O_DIR = Path("data/a2o")
PRIVATE_SITES_PATH = A2O_DIR / "private_sites.json"
AUDIO_DIR = A2O_DIR / "audio"
ADSB_DIR = A2O_DIR / "adsb"
SEG_S = 300  # A2O API media endpoint chunk limit (5 min)


@dataclass(frozen=True)
class A2OSite:
    site_id: int
    region: str
    point_name: str
    point_id: str
    lat: float
    lon: float


def load_sites(path: Path = PRIVATE_SITES_PATH, site_ids: set[int] | None = None) -> list[A2OSite]:
    """Load private A2O site coordinates from gitignored JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Missing private A2O coordinates file: {path}")
    rows = json.loads(path.read_text())
    sites = [
        A2OSite(
            site_id=int(r["site_id"]),
            region=str(r["region"]),
            point_name=str(r["point_name"]),
            point_id=str(r["point_id"]),
            lat=float(r["lat"]),
            lon=float(r["lon"]),
        )
        for r in rows
    ]
    if site_ids:
        sites = [s for s in sites if s.site_id in site_ids]
    return sites


def _api_json(path: str, body: dict | None = None) -> dict:
    for attempt in range(5):
        try:
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(
                API + path,
                data=data,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Unreachable")


def list_recordings(site_id: int, day: str) -> list[dict]:
    """List A2O audio recordings for `site_id` on UTC `day` ('YYYY-MM-DD')."""
    body = {
        "filter": {
            "site_id": {"eq": site_id},
            "recorded_date": {"gteq": f"{day}T00:00:00Z", "lt": f"{day}T23:59:59Z"},
        },
        "paging": {"items": 40},
        "projection": {"include": ["id", "recorded_date", "duration_seconds"]},
    }
    recs = []
    for r in _api_json("/audio_recordings/filter", body).get("data", []):
        t0 = datetime.fromisoformat(r["recorded_date"].replace("Z", "+00:00")).timestamp()
        recs.append(dict(id=int(r["id"]), t0_utc=t0, duration_s=float(r["duration_seconds"]), recorded_date=r["recorded_date"]))
    return sorted(recs, key=lambda x: x["t0_utc"])


def fetch_audio_slice(recording_id: int, offset_s: float, duration_s: float, out_opus: Path) -> Path:
    """Download an A2O audio slice in 5-min 8 kHz FLAC chunks and cache as a single Opus file."""
    if out_opus.exists():
        return out_opus
    out_opus.parent.mkdir(parents=True, exist_ok=True)
    n_chunks = int(round(duration_s)) // SEG_S + (1 if int(round(duration_s)) % SEG_S else 0)
    with tempfile.TemporaryDirectory(dir=out_opus.parent) as tmp:
        parts = []
        for k in range(n_chunks):
            a = offset_s + k * SEG_S
            b = min(offset_s + (k + 1) * SEG_S, offset_s + duration_s)
            part = Path(tmp) / f"c{k:02d}.flac"
            url = f"{API}/audio_recordings/{recording_id}/media.flac?start_offset={a:.3f}&end_offset={b:.3f}&sample_rate=8000"
            for att in range(5):
                try:
                    subprocess.run(["curl", "-sSf", "-o", str(part), url], check=True, timeout=180)
                    break
                except Exception:
                    if att == 4:
                        raise
                    time.sleep(3)
            parts.append(part)
        lst = Path(tmp) / "concat.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
             "-ac", "1", "-ar", "8000", "-c:a", "libopus", "-b:a", "32k", str(out_opus)],
            check=True,
        )
    return out_opus


def fetch_adsb_day(day: str, sites: list[A2OSite], pad_deg: float = 0.6) -> Path:
    """Stream-extract an adsb.lol day tarball for bounding boxes around `sites` into a compact parquet."""
    ADSB_DIR.mkdir(parents=True, exist_ok=True)
    out = ADSB_DIR / f"adsb_{day.replace('-', '')}_a2o.parquet"
    if out.exists():
        return out

    year = day[:4]
    tag = f"v{day.replace('-', '.')}-planes-readsb-prod-0"
    api_url = f"https://api.github.com/repos/adsblol/globe_history_{year}/releases/tags/{tag}"
    with urllib.request.urlopen(urllib.request.Request(api_url, headers={"User-Agent": "Earshot-v2"}), timeout=30) as r:
        assets = [a["browser_download_url"] for a in json.load(r).get("assets", []) if ".tar." in a["name"]]
    if not assets:
        raise RuntimeError(f"No adsb.lol tarball assets found for {day} ({api_url})")

    # Build one tight box per region (avoids storing unrelated global points)
    by_reg: dict[str, list[A2OSite]] = {}
    for s in sites:
        by_reg.setdefault(s.region, []).append(s)
    boxes = [
        f"{min(s.lat for s in g)-pad_deg:.3f},{max(s.lat for s in g)+pad_deg:.3f},"
        f"{min(s.lon for s in g)-pad_deg:.3f},{max(s.lon for s in g)+pad_deg:.3f}"
        for g in by_reg.values()
    ]
    bbox_env = ";".join(boxes)
    curl_cmds = "; ".join(f'curl -sL "{u}"' for u in sorted(assets))
    cmd = f'({curl_cmds}) | BBOX="{bbox_env}" uv run python scripts/extract_adsblol.py "{out}"'
    subprocess.run(cmd, shell=True, check=True)
    return out
