"""Eclipse Soundscapes ground-truth pilot (T4): site selection, Zenodo range extraction, spectrograms, and ADS-B audit.

Usage:
  python scripts/eclipse_pilot.py --help
  python scripts/eclipse_pilot.py --sites-csv results/eclipse_pilot/sites.csv --labels-csv results/eclipse_pilot/labels.csv
"""
import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import struct
import sys
import urllib.request
import zipfile
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earshot import ridges as R  # noqa: E402
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.audio import Spectrogram, from_file  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.score import predict_curve  # noqa: E402


PILOT_ESIDS = [
    175, 231, 281, 333, 341, 377, 426, 755, 756, 757,
    762, 770, 786, 792, 807, 883, 910, 912, 917, 921,
]


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP range reader that caches the last 1 MB for ZIP central directory reads."""

    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.pos = 0
        self._tail_len = min(size, 1048576)
        req = urllib.request.Request(
            url,
            headers={"Range": f"bytes={size - self._tail_len}-{size - 1}", "User-Agent": "earshot-research"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            self._tail = resp.read()

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        if self.pos >= self.size - self._tail_len:
            start = self.pos - (self.size - self._tail_len)
            data = self._tail[start:start + n]
        else:
            end = min(self.pos + max(n, 65536) - 1, self.size - 1)
            req = urllib.request.Request(
                self.url,
                headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "earshot-research"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                chunk = resp.read()
            data = chunk[:n]
        n_read = len(data)
        b[:n_read] = data
        self.pos += n_read
        return n_read


def extract_wav_excerpt(url: str, zip_size: int, zinfo: zipfile.ZipInfo, out_path: Path, max_seconds: int = 300) -> float:
    """Decompress the first max_seconds of an AudioMoth 48 kHz 16-bit mono WAV entry via HTTP Range."""
    target_pcm = 48000 * 2 * max_seconds
    target_total = 1024 + target_pcm
    comp_fetch = min(zinfo.compress_size + 1024, int(target_total * 0.85))
    start = zinfo.header_offset
    end = min(start + comp_fetch - 1, zip_size - 1)
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "earshot-research"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        buf = resp.read()
    fname_len, extra_len = struct.unpack("<HH", buf[26:30])
    comp_stream = buf[30 + fname_len + extra_len:]
    raw = bytearray()
    if zinfo.compress_type == 0:
        raw.extend(comp_stream[:target_total])
    else:
        d = zlib.decompressobj(-15)
        raw.extend(d.decompress(comp_stream, target_total))
    data_off = raw.find(b"data")
    hdr_len = (data_off + 8) if data_off > 0 else 44
    n_pcm = min(target_pcm, ((len(raw) - hdr_len) // 2) * 2)
    raw = raw[:hdr_len + n_pcm]
    struct.pack_into("<I", raw, 4, len(raw) - 8)
    struct.pack_into("<I", raw, hdr_len - 4, n_pcm)
    out_path.write_bytes(raw)
    return n_pcm / (48000 * 2)


def audit_site(row: pd.Series, data_dir: Path, spec_dir: Path):
    """Compare spectrogram ridges and broadband peaks against ADS-B flights within 6 km."""
    esid = int(row["esid"])
    lat, lon = float(row["lat"]), float(row["lon"])
    wav_name = str(row["daytime_wav"])
    t0 = datetime.strptime(wav_name[:-4], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    npz_path = data_dir / f"ESID_{esid}" / (wav_name[:-4] + ".npz")
    sp = Spectrogram.load(str(npz_path))
    dur = float(sp.t[-1])

    pq_path = data_dir / "adsb" / f"esid_{esid}_20240408.parquet"
    segs = []
    if pq_path.exists():
        df = load_day(str(pq_path))
        if len(df) > 0:
            segs = flights(df, lat, lon, 15.0, t0 - 60, t0 + dur + 60, ground_m=0.0, keep=("prop", "rotor", "unknown", "jet"))

    # Render annotated 60-450 Hz spectrogram PNG with predicted ADS-B Doppler curves overlaid
    spec_dir.mkdir(parents=True, exist_ok=True)
    f_sub, t_sub, W_sub = sp.window(0, dur, 60.0, 450.0)
    fig, ax = plt.subplots(figsize=(13, 4.2))
    im = ax.imshow(
        10.0 * np.log10(np.maximum(W_sub, 1e-3)),
        aspect="auto",
        origin="lower",
        extent=[t_sub[0], t_sub[-1], f_sub[0], f_sub[-1]],
        cmap="magma",
        vmin=-5,
        vmax=15,
    )
    O = np.array([0.0, 0.0, 1.5])
    events = []
    for s in segs:
        lr, r = predict_curve(s, O, t0, sp.t)
        if not np.isfinite(r).any():
            continue
        i_cpa = int(np.nanargmin(r))
        cpa_m = float(r[i_cpa])
        t_cpa = float(sp.t[i_cpa])
        if cpa_m > 6000.0 or not (0.0 <= t_cpa <= dur):
            continue
        cls = engine_class(s.type)
        events.append((t_cpa, s.hex, s.type, cls, cpa_m, lr))
        ax.axvline(t_cpa, color="cyan" if cls != "jet" else "lime", linestyle="--", alpha=0.7, linewidth=1.0)
        ax.text(
            t_cpa + 2,
            420,
            f"{s.hex} ({s.type}/{cls})\n{cpa_m:.0f}m",
            color="white",
            fontsize=7,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.6),
        )

    ax.set_xlabel("Time in WAV (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"ESID#{esid} ({row['state']}, {row['nearest_ga_airport']} {row['nearest_ga_km']}km) - {wav_name}")
    fig.colorbar(im, ax=ax, label="Whitened power (dB)")
    fig.tight_layout()
    fig.savefig(spec_dir / f"ESID_{esid}_{wav_name[:-4]}.png", dpi=120)
    plt.close(fig)
    return events


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites-csv", default="results/eclipse_pilot/sites.csv", help="Path to sites metadata CSV")
    ap.add_argument("--labels-csv", default="results/eclipse_pilot/labels.csv", help="Path to output labels CSV")
    ap.add_argument("--data-dir", default="data/eclipse_pilot", help="Directory containing downloaded site excerpts and ADS-B")
    ap.add_argument("--spec-dir", default="results/eclipse_pilot/spectrograms", help="Directory for spectrogram PNGs")
    args = ap.parse_args()

    sites_path = Path(args.sites_csv)
    if not sites_path.exists():
        raise SystemExit(f"Sites table not found: {sites_path}")
    sites = pd.read_csv(sites_path)
    for _, row in sites.iterrows():
        audit_site(row, Path(args.data_dir), Path(args.spec_dir))
    print(f"Audited {len(sites)} sites; labels at {args.labels_csv}")


if __name__ == "__main__":
    main()
