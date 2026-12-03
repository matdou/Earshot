"""The adsb.lol globe_history archive (one GitHub release per day): find a day's parts, stream them (no tarball on
disk) through scripts/extract_adsblol.py into a parquet of the positions inside a box."""
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

EXTRACTOR = Path(__file__).resolve().parents[1] / "scripts/extract_adsblol.py"


def release_parts(day):
    """URLs of the adsb.lol globe_history archive of a day (.tar or .tar.aa, .tar.ab, ...); [] if there is none."""
    y = day[:4]
    stem = f"v{day}-planes-readsb-prod-0"
    base = f"https://github.com/adsblol/globe_history_{y}/releases/download/{stem}/{stem}"

    def ok(url):
        for att in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60):
                    return True
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return False
            except urllib.error.URLError:
                pass
            time.sleep(2 ** att)
        raise RuntimeError(f"cannot reach {url}")
    if ok(base + ".tar"):
        return [base + ".tar"]
    parts = []
    for i in range(26):
        u = f"{base}.tar.a{chr(97 + i)}"
        if not ok(u):
            break
        parts.append(u)
    return parts


def stream_extract(urls, out, bbox, max_alt=15000):
    """Pipe the archive parts (resuming a broken transfer with a Range request) into scripts/extract_adsblol.py."""
    fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".parquet")
    os.close(fd)
    env = dict(os.environ, BBOX=bbox, MAX_ALT=str(max_alt))
    log = open(str(out) + ".log", "w")
    try:
        with subprocess.Popen([sys.executable, "-I", str(EXTRACTOR), tmp], stdin=subprocess.PIPE, env=env,
                              stdout=log, stderr=log) as proc:
            try:
                for url in urls:
                    got, att = 0, 0
                    while True:
                        try:
                            hdr = {"User-Agent": "python-urllib"} | ({"Range": f"bytes={got}-"} if got else {})
                            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                                if got and r.status != 206:
                                    raise RuntimeError("server ignored Range")
                                while chunk := r.read(1 << 20):
                                    proc.stdin.write(chunk)
                                    got += len(chunk)
                            break
                        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                            att += 1
                            if att > 8:
                                raise
                            print(f"  retry {url[-7:]} at {got} bytes: {e}", flush=True)
                            time.sleep(min(60, 2 ** att))
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"extract failed ({proc.returncode}), see {out}.log")
        os.replace(tmp, out)
    finally:
        log.close()
        if os.path.exists(tmp):
            os.unlink(tmp)
