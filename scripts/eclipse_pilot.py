"""Eclipse Soundscapes ground-truth pilot (T4): Zenodo range extraction, spectrograms, and ADS-B audit.

Usage:
  python scripts/eclipse_pilot.py --help
  python scripts/eclipse_pilot.py
"""
import argparse
from datetime import datetime, timezone
import io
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
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.audio import Spectrogram, from_file  # noqa: E402
from earshot.events import _fit, detect  # noqa: E402
from earshot.score import predict_curve  # noqa: E402
from scripts.history.audit_flights import match, ridge_candidates  # noqa: E402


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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return n_pcm / (48000 * 2)


def ensure_site_spectrogram(row: pd.Series, data_dir: Path) -> Spectrogram:
    """Load cached spectrogram .npz, or compute from WAV (downloading from Zenodo if needed)."""
    esid = int(row["esid"])
    wav_name = str(row["daytime_wav"])
    site_dir = data_dir / f"ESID_{esid}"
    wav_path = site_dir / wav_name
    npz_path = site_dir / (wav_name[:-4] + ".npz")
    if npz_path.is_file():
        return Spectrogram.load(str(npz_path))
    if not wav_path.is_file():
        rid = int(row["zenodo_record_id"])
        dur_s = int(float(row.get("excerpt_length_s", 300.0)))
        zip_key = f"ESID_{esid:04d}_2024_04_08.zip"
        url = f"https://zenodo.org/api/records/{rid}/files/{zip_key}/content"
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "earshot-research"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            zsize = int(resp.headers["Content-Length"])
        with zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url, zsize), buffer_size=65536)) as zf:
            winfo = [zi for zi in zf.infolist() if zi.filename.endswith(wav_name) and zi.file_size > 1_000_000][0]
            extract_wav_excerpt(url, zsize, winfo, wav_path, max_seconds=dur_s)
    sp = from_file(str(wav_path))
    sp.save(str(npz_path))
    return sp


def measure_flyby_on_spectrogram(sp: Spectrogram, seg, t0: float, adsb_cpa_s: float):
    """Measure the heard CPA time on the spectrogram ridge and its clock offset vs ADS-B."""
    dur = float(sp.t[-1])
    O = np.array([0.0, 0.0, 1.5])
    cands = ridge_candidates(sp, max(0.0, adsb_cpa_s - 90.0), min(dur, adsb_cpa_s + 90.0), 48, n=12)
    best = None
    for tt, yy, strength in cands:
        near_cand, wide_cand = None, None
        for dt in np.arange(-60.0, 61.0, 1.0):
            lr_dt, _ = predict_curve(seg, O, t0 - dt, sp.t)
            m = match(tt, yy, sp.t, lr_dt)
            if m and m["n"] >= 18 and m["f0"] <= 350.0:
                sc = m["n"] * strength - 0.15 * abs(dt)
                if abs(dt) <= 15.0 and (near_cand is None or sc > near_cand[0]):
                    near_cand = (sc, dt, m)
                if wide_cand is None or sc > wide_cand[0]:
                    wide_cand = (sc, dt, m)
        for cand in (near_cand, wide_cand):
            if cand is None:
                continue
            sc, dt, m = cand
            fres = _fit(m["t"], m["y"])
            if fres is not None and fres[3] < 15.0 and abs(float(fres[0][3]) - (adsb_cpa_s + dt)) < 25.0:
                tcpa_fit = float(fres[0][3])
            elif fres is not None and abs(float(fres[0][3]) - (adsb_cpa_s + dt)) < 25.0:
                tcpa_fit = float(fres[0][3])
            else:
                tcpa_fit = float(adsb_cpa_s + dt)
            if best is None or sc > best[0]:
                best = (sc, dt, tcpa_fit, m["n"], m["f0"], strength)
    return best


def audit_site(row: pd.Series, data_dir: Path, spec_dir: Path | None = None) -> list[dict]:
    """Compare spectrogram Doppler sweeps against ADS-B flights within 6 km and return label rows."""
    esid = int(row["esid"])
    lat, lon = float(row["lat"]), float(row["lon"])
    wav_name = str(row["daytime_wav"])
    t0 = datetime.strptime(wav_name[:-4], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    sp = ensure_site_spectrogram(row, data_dir)
    dur = float(sp.t[-1])

    pq_path = data_dir / "adsb" / f"esid_{esid}_20240408.parquet"
    segs = []
    if pq_path.is_file():
        df = load_day(str(pq_path))
        if len(df) > 0:
            segs = flights(df, lat, lon, 15.0, t0 - 60, t0 + dur + 60, ground_m=0.0, keep=("prop", "rotor", "unknown", "jet"))

    O = np.array([0.0, 0.0, 1.5])
    site_rows = []
    matched_times = []
    plot_annotations = []

    for s in segs:
        _, r = predict_curve(s, O, t0, sp.t)
        if not np.isfinite(r).any():
            continue
        i_cpa = int(np.nanargmin(r))
        cpa_m = float(r[i_cpa])
        adsb_cpa_s = float(sp.t[i_cpa])
        if cpa_m > 6000.0 or not (0.0 <= adsb_cpa_s <= dur):
            continue
        cls = engine_class(s.type)
        meas = measure_flyby_on_spectrogram(sp, s, t0, adsb_cpa_s) if cls != "jet" else None
        if meas is not None:
            _, dt_grid, tcpa_fit, n_pts, f0, _ = meas
            heard_t = round(tcpa_fit, 1)
            clock_off = round(heard_t - adsb_cpa_s, 1)
            matched_times.append(heard_t)
            site_rows.append(dict(
                site=f"ESID_{esid:04d}",
                file=wav_name,
                t_in_file=heard_t,
                source="spectrogram",
                type=cls if cls in ("prop", "rotor", "jet") else "unsure",
                matched_hex=s.hex,
                closest_distance_m=round(cpa_m, 1),
                adsb_cpa_s=round(adsb_cpa_s, 1),
                clock_offset_s=clock_off,
                aircraft_type=s.type,
                ridge_inlier_pts=int(n_pts),
                f0_hz=round(float(f0), 1),
                notes=f"spectrogram_prop_sweep (dt_grid={dt_grid:+.0f}s)",
            ))
            plot_annotations.append((heard_t, adsb_cpa_s, s.hex, s.type, cls, cpa_m, True))
        else:
            site_rows.append(dict(
                site=f"ESID_{esid:04d}",
                file=wav_name,
                t_in_file=np.nan,
                source="adsb_only",
                type=cls if cls in ("prop", "rotor", "jet") else "unsure",
                matched_hex=s.hex,
                closest_distance_m=round(cpa_m, 1),
                adsb_cpa_s=round(adsb_cpa_s, 1),
                clock_offset_s=np.nan,
                aircraft_type=s.type,
                ridge_inlier_pts=0,
                f0_hz=np.nan,
                notes="adsb_only_no_spectrogram_ridge",
            ))
            plot_annotations.append((adsb_cpa_s, adsb_cpa_s, s.hex, s.type, cls, cpa_m, False))

    # Also check for strong standalone spectrogram Doppler sweeps on short clips without an ADS-B match
    if dur <= 360.0 and len(segs) > 0:
        for ev in detect(sp, min_strength=2.5, min_points=38):
            if any(abs(ev.t_cpa - mt) < 60.0 for mt in matched_times):
                continue
            if any(abs(ev.t_cpa - r_["adsb_cpa_s"]) < 60.0 for r_ in site_rows if np.isfinite(r_["adsb_cpa_s"])):
                continue
            site_rows.append(dict(
                site=f"ESID_{esid:04d}",
                file=wav_name,
                t_in_file=round(float(ev.t_cpa), 1),
                source="spectrogram",
                type="prop",
                matched_hex="",
                closest_distance_m=np.nan,
                adsb_cpa_s=np.nan,
                clock_offset_s=np.nan,
                aircraft_type="",
                ridge_inlier_pts=len(ev.t),
                f0_hz=round(float(ev.f0), 1),
                notes="unmatched_spectrogram_sweep",
            ))
            matched_times.append(float(ev.t_cpa))

    if spec_dir is not None:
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
        for heard_t, adsb_t, hx, typ, cls, cpa_m, is_spec in plot_annotations:
            ax.axvline(adsb_t, color="cyan" if is_spec else "gray", linestyle="--", alpha=0.7, linewidth=1.0)
            if is_spec:
                ax.axvline(heard_t, color="lime", linestyle="-", alpha=0.8, linewidth=1.2)
            ax.text(
                heard_t + 2,
                415,
                f"{hx} ({typ}/{cls})\n{cpa_m:.0f}m",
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

    site_rows.sort(key=lambda r_: (0 if r_["source"] == "spectrogram" else 1,
                                   r_["t_in_file"] if np.isfinite(r_["t_in_file"]) else r_["adsb_cpa_s"]))
    return site_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites-csv", default="results/eclipse_pilot/sites.csv", help="Path to sites metadata CSV")
    ap.add_argument("--labels-csv", default="results/eclipse_pilot/labels.csv", help="Path to output labels CSV")
    ap.add_argument("--data-dir", default="data/eclipse_pilot", help="Directory containing downloaded site excerpts and ADS-B")
    ap.add_argument("--spec-dir", default="data/eclipse_pilot/spectrograms", help="Directory for spectrogram PNGs (under data/ by default)")
    ap.add_argument("--no-plots", action="store_true", help="Skip rendering spectrogram PNGs")
    ap.add_argument("--spectrogram-only", action="store_true", help="Drop adsb_only rows with no spectrogram ridge")
    args = ap.parse_args()

    sites_path = Path(args.sites_csv)
    if not sites_path.exists():
        raise SystemExit(f"Sites table not found: {sites_path}")
    sites = pd.read_csv(sites_path)
    spec_dir = None if args.no_plots else Path(args.spec_dir)
    all_rows = []
    for _, row in sites.iterrows():
        rows = audit_site(row, Path(args.data_dir), spec_dir)
        if args.spectrogram_only:
            rows = [r for r in rows if r["source"] == "spectrogram"]
        all_rows.extend(rows)

    out_df = pd.DataFrame(all_rows)
    Path(args.labels_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.labels_csv, index=False)
    print(f"Audited {len(sites)} sites; wrote {len(out_df)} rows to {args.labels_csv}")


if __name__ == "__main__":
    main()
