"""Fetch a day once, verify completed downloads, and cache regional extraction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earshot.runtime import StageCache, atomic_write, file_hash


def download(url, path, expected_size=None, refresh=False):
    """Return (sha256, cache_hit). Incomplete transfers never replace a good file."""
    path = Path(path)
    receipt = path.with_name(path.name + ".download.json")
    if not refresh and path.is_file() and receipt.is_file():
        try:
            meta = json.loads(receipt.read_text())
            if (meta["url"] == url and meta["bytes"] == path.stat().st_size
                    and (expected_size is None or meta["bytes"] == expected_size)
                    and file_hash(path) == meta["sha256"]):
                return meta["sha256"], True
        except (ValueError, KeyError, OSError):
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        sha = hashlib.sha256()
        size = 0
        request = urllib.request.Request(url, headers={"User-Agent": "earshot-research"})
        with os.fdopen(fd, "wb") as target, urllib.request.urlopen(request, timeout=60) as response:
            length = response.headers.get("Content-Length")
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
                sha.update(chunk)
                size += len(chunk)
        if (length is not None and size != int(length)) or (expected_size is not None and size != expected_size):
            raise ValueError(f"Incomplete download: {url}: received {size} bytes")
        os.replace(tmp, path)
        digest = sha.hexdigest()
        atomic_write(receipt, json.dumps(dict(url=url, bytes=size, sha256=digest), indent=2).encode())
        return digest, False
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _head_size(url, tries=5):
    """Content-Length of `url` by a HEAD request; retries 5xx and network errors (GitHub's release CDN answers
    502/504 now and then). A 4xx (404 = no such part) is raised at once."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "earshot-research"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return int(r.headers.get("Content-Length", 0)) or None
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == tries - 1:
                raise
        except urllib.error.URLError:
            if attempt == tries - 1:
                raise
        time.sleep(2 ** (attempt + 1))


def probe_release(year, stem):
    """Release metadata without the GitHub API (some proxies refuse api.github.com for unattached repositories):
    the archive parts are found by their direct download URLs, .tar.aa, .tar.ab, ... until one is missing."""
    base = f"https://github.com/adsblol/globe_history_{year}/releases/download/{stem}/{stem}"
    assets = []
    for i in range(26 * 26):
        name = f"{stem}.tar.{chr(ord('a') + i // 26)}{chr(ord('a') + i % 26)}"
        url = f"{base}.tar.{name[-2:]}"
        try:
            size = _head_size(url)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                break
            raise
        assets.append(dict(name=name, size=size, browser_download_url=url))
    if not assets:
        raise ValueError(f"no archive parts found for {stem}")
    return dict(assets=assets, probed=True)


def select_assets(release, stem):
    assets = release["assets"]
    whole = [a for a in assets if a["name"] == stem + ".tar"]
    if whole:
        return whole
    parts = sorted((a for a in assets if re.fullmatch(re.escape(stem) + r"\.tar\.[a-z]{2}", a["name"])),
                   key=lambda a: a["name"])
    suffixes = [a["name"].removeprefix(stem + ".tar.") for a in parts]
    expected = [chr(ord("a") + i // 26) + chr(ord("a") + i % 26) for i in range(len(parts))]
    if not parts or suffixes != expected:
        raise ValueError("Release is missing archive parts or has an unsupported archive layout")
    return parts


def extract(parts, out, bbox, max_alt):
    out = Path(out)
    fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".parquet")
    os.close(fd)
    try:
        env = dict(os.environ, BBOX=bbox, MAX_ALT=str(max_alt))
        script = Path(__file__).with_name("extract_adsblol.py")
        with subprocess.Popen([sys.executable, str(script), tmp], stdin=subprocess.PIPE, env=env) as process:
            try:
                for part in parts:
                    with Path(part).open("rb") as source:
                        shutil.copyfileobj(source, process.stdin, length=1024 * 1024)
            finally:
                process.stdin.close()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, process.args)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("day", help="YYYY.MM.DD")
    ap.add_argument("bbox", help="lat_min,lat_max,lon_min,lon_max")
    ap.add_argument("out")
    ap.add_argument("max_alt", type=float, nargs="?", default=15000)
    ap.add_argument("--refresh", action="store_true", help="redownload and re-extract")
    a = ap.parse_args()
    time.strptime(a.day, "%Y.%m.%d")
    bounds = list(map(float, a.bbox.split(",")))
    if len(bounds) != 4 or not (-90 <= bounds[0] < bounds[1] <= 90 and -180 <= bounds[2] < bounds[3] <= 180):
        ap.error("bbox must be lat_min,lat_max,lon_min,lon_max in ascending order")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = StageCache(out.parent / (out.name + ".work"), parameters={"day": a.day, "bbox": bounds, "max_alt": a.max_alt},
                       enabled=not a.refresh)
    year = a.day.split(".")[0]
    directory = Path("data") / f"adsblol_{year}"
    stem = f"v{a.day}-planes-readsb-prod-0"
    release_path = directory / f"{a.day}.release.json"
    tic = time.perf_counter()
    try:
        _, hit = download(f"https://api.github.com/repos/adsblol/globe_history_{year}/releases/tags/{stem}",
                          release_path, refresh=a.refresh)
    except urllib.error.HTTPError as e:  # API refused (e.g. 403 through a proxy): find the parts directly
        print(f"GitHub API refused ({e.code}); probing release assets by direct URL", flush=True)
        release_path.parent.mkdir(parents=True, exist_ok=True)
        release_path.write_text(json.dumps(probe_release(year, stem)))
        hit = False
    cache.record("release metadata", tic, "cached" if hit else "done")
    assets = select_assets(json.loads(release_path.read_text()), stem)
    paths, hashes = [], []
    for asset in assets:
        path = directory / asset["name"]
        tic = time.perf_counter()
        digest, hit = download(asset["browser_download_url"], path, asset["size"], a.refresh)
        cache.record(f"download {asset['name']}", tic, "cached" if hit else "done")
        paths.append(path)
        hashes.append(digest)
    cache.artifact("extract regional tracks", out, lambda: extract(paths, out, a.bbox, a.max_alt), key=hashes)


if __name__ == "__main__":
    main()
