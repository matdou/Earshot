"""General end-to-end acoustic localization for ANY audio recording + ADS-B parquet.

Auto-reads UTC start time from ffprobe metadata (if not supplied), classifies ICAO aircraft
types into prop/rotor/jet, runs a rigid-comb clock check, and localizes the microphone on
a real street map (CartoDB Voyager tiles).

Usage:
  uv run python -m experiments.locate_audio \
      --audio data/manhattan/audio/manhattan_street.m4a \
      --adsb data/manhattan/adsb/adsb_20261107_nyc.parquet \
      --lat 40.8148 --lon -73.9595 --name manhattan_street
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from earshot.core.audio import FS, Spectrogram, decode_audio, make_spectrogram
from .bench import OUT_DIR
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan
from earshot.core.tracks import load_tracks

FAST_CFG = {
    "prop":  dict(nperseg=4096, hop=2048, nfft=4096, window=25.0, n_harm=8, f_lo=50.0,  f_hi=300.0),
    "rotor": dict(nperseg=4096, hop=2048, nfft=4096, window=25.0, n_harm=6, f_lo=60.0,  f_hi=400.0),
    "jet":   dict(nperseg=512,  hop=256,  nfft=512,  window=12.0, n_harm=1, f_lo=300.0, f_hi=3000.0),
}

ROTOR_PREFIXES = ("B06", "B206", "B407", "B412", "B429", "B430", "B505", "S76", "S92", "S70", "H60",
                  "H47", "NH90", "A109", "A119", "A139", "A169", "A189", "AS50", "AS55", "AS65", "EC20",
                  "EC30", "EC35", "EC45", "EC55", "H125", "H130", "H135", "H145", "H160", "R22", "R44",
                  "R66", "MD52", "MD60", "MD90", "UH1", "UH60", "BK17", "EXPL")
PROP_PREFIXES = ("C15", "C17", "C18", "C20", "C21", "C72", "C82", "C31", "C34", "C40", "C41", "C42",
                 "C130", "C30J", "P28", "P32", "P68", "PA", "SR20", "SR22", "DA20", "DA40", "DA42", "DA62",
                 "DV20", "BE20", "BE30", "BE33", "BE35", "BE36", "BE55", "BE58", "BE9L", "M20", "TBM",
                 "PC12", "B350", "DH8", "DHC", "AT4", "AT7", "SF34", "SW4", "AP22", "EUPA", "RV", "CIRR",
                 "SLG", "COL", "G58", "P46T", "P180",
                 "BL17", "BL8", "S22T", "ULAC", "B190", "E120", "KODI", "C140", "C170",
                 "C162", "C177", "AA5", "TEX2", "J3", "CH7", "AC50", "AC90", "AEST",
                 "MU2", "PAY", "P06T", "P208")


def classify_type(ac_type: str) -> str:
    t = (ac_type or "").upper().strip()
    if t.startswith(ROTOR_PREFIXES):
        return "rotor"
    if t.startswith(PROP_PREFIXES):
        return "prop"
    return "jet"


def probe_audio(path: Path) -> tuple[float, float]:
    """Return (start_unix_utc, duration_s) from ffprobe metadata."""
    raw = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
        capture_output=True, check=True, text=True,
    ).stdout
    fmt = json.loads(raw)["format"]
    dur = float(fmt["duration"])
    ct = fmt.get("tags", {}).get("creation_time", "")
    start_utc = datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp() if ct else 0.0
    return start_utc, dur


def _medsub_spec(audio: np.ndarray, cfg: dict) -> Spectrogram:
    s = make_spectrogram(audio, fs=FS, nperseg=cfg["nperseg"], hop=cfg["hop"], nfft=cfg["nfft"])
    lp = np.ascontiguousarray(s.logpow - np.median(s.logpow, axis=0, keepdims=True), dtype=np.float32)
    return Spectrogram(s.t, s.f, lp)


def fetch_basemap(lat_min: float, lat_max: float, lon_min: float, lon_max: float, zoom: int = 13) -> tuple[np.ndarray, list[float]]:
    """Fetch and stitch CartoDB Voyager street-map tiles covering [lon_min, lon_max, lat_min, lat_max]."""
    def deg2tile(lat: float, lon: float, z: int) -> tuple[int, int]:
        n = 2 ** z
        x = int((lon + 180.0) / 360.0 * n)
        lat_r = math.radians(lat)
        y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
        return x, y

    def tile2deg(x: int, y: int, z: int) -> tuple[float, float]:
        n = 2 ** z
        lon = x / n * 360.0 - 180.0
        lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
        return lat, lon

    x0, y0 = deg2tile(lat_max, lon_min, zoom)
    x1, y1 = deg2tile(lat_min, lon_max, zoom)
    canvas = Image.new("RGB", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256), (235, 235, 235))
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            url = f"https://tile.openstreetmap.org/{zoom}/{tx}/{ty}.png"
            req = urllib.request.Request(url, headers={"User-Agent": "EarshotResearch/2.0 (Columbia Univ)"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                tile = Image.open(BytesIO(resp.read())).convert("RGB")
            canvas.paste(tile, ((tx - x0) * 256, (ty - y0) * 256))
    lat_top, lon_left = tile2deg(x0, y0, zoom)
    lat_bot, lon_right = tile2deg(x1 + 1, y1 + 1, zoom)
    return np.asarray(canvas), [lon_left, lon_right, lat_bot, lat_top]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--adsb", nargs="+", required=True)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--start-utc", type=float, default=0.0, help="Override start unix UTC (0 = read ffprobe)")
    ap.add_argument("--name", default="recording")
    ap.add_argument("--half-km", type=float, default=1.8, help="Half-width of 2D search box (km)")
    ap.add_argument("--grid", type=int, default=7)
    ap.add_argument("--max-slant-m", type=float, default=2600.0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = Path(args.audio)
    t_all0 = time.perf_counter()

    start_utc, dur_s = probe_audio(audio_path)
    if args.start_utc > 0:
        start_utc = args.start_utc
    dt_str = datetime.fromtimestamp(start_utc, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"Audio: {audio_path.name} | start={dt_str} | duration={dur_s:.1f} s ({dur_s/60:.1f} min)")

    # 1. Decode audio & build 3 per-class spectrograms
    audio = decode_audio(audio_path, offset_s=0.0, duration_s=dur_s, fs=FS)
    specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in FAST_CFG.items()}

    # 2. Load ADS-B tracks near (lat, lon) during [start_utc - 120, start_utc + dur_s + 120]
    mic0 = np.array([0.0, 0.0, 10.0])
    all_tracks = load_tracks(args.adsb, args.lat, args.lon, start_utc - 120.0, start_utc + dur_s + 120.0, radius_km=5.0)
    passes = []
    for tr in all_tracks:
        slant_m, alt_m, t_cpa_utc = tr.cpa(mic0)
        t_cpa_rel = (t_cpa_utc + slant_m / 343.0) - start_utc
        if slant_m <= args.max_slant_m and 20.0 <= t_cpa_rel <= dur_s - 20.0:
            passes.append((classify_type(tr.aircraft_type), tr, slant_m, t_cpa_rel))
    passes.sort(key=lambda x: x[2])
    t_prep = time.perf_counter() - t_all0
    print(f"Found {len(passes)} nearby passes (< {args.max_slant_m:.0f} m) in {t_prep:.2f} s: "
          + ", ".join(f"{k}={sum(p[0]==k for p in passes)}" for k in ("prop", "rotor", "jet")))

    # 3. Rigid-comb clock check at true position (dt in [-60, +60] s, 0.5 s step)
    shifts_clk = np.arange(-60.0, 60.01, 0.5)
    zero_i = int(np.argmin(np.abs(shifts_clk)))
    off_clk = np.abs(shifts_clk) > 10.0
    per_pass = []
    z_comb_clk = np.zeros(len(shifts_clk), dtype=np.float64)
    for cls, tr, slant_m, t_cpa_rel in passes:
        cfg = FAST_CFG[cls]
        spec = specs[cls]
        fidx, ratio, slant = predict_doppler(tr, mic0, start_utc, spec.t, window_half_s=cfg["window"])
        if len(fidx) < 10:
            continue
        zs, f0s = time_scan(spec, fidx, ratio, shifts_clk, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
        med = float(np.nanmedian(zs))
        z_comb_clk += zs - med
        kb = int(np.argmax(zs))
        per_pass.append(dict(
            cls=cls, tr=tr, slant_m=slant_m, t_cpa=float(spec.t[fidx[int(np.argmin(slant))]]),
            spec=spec, fidx=fidx, ratio=ratio, zs=zs,
            z0=float(zs[zero_i]), dz0=float(zs[zero_i] - med),
            best_dt=float(shifts_clk[kb]), z_max=float(zs[kb]),
            f0_at_0=float(f0s[zero_i]), f0_at_best=float(f0s[kb]),
        ))

    kc = int(np.argmax(z_comb_clk))
    dt_clk = float(shifts_clk[kc])
    snr_clk = (float(z_comb_clk[kc]) - float(np.mean(z_comb_clk[off_clk]))) / max(float(np.std(z_comb_clk[off_clk])), 1e-9)
    print(f"\n=== RIGID COMB CLOCK CHECK ({len(per_pass)} passes, dt in ±60s) ===")
    print(f"  Peak: dt = {dt_clk:+.1f} s | Z_comb = {z_comb_clk[kc]:.1f} ({snr_clk:.1f}σ)")
    for p in sorted(per_pass, key=lambda x: -x["dz0"])[:12]:
        print(f"    {p['cls']:5s} {p['tr'].aircraft_type:4s} ({p['tr'].hex}) {p['slant_m']:5.0f}m @ t={p['t_cpa']/60:4.1f}m | "
              f"z0={p['z0']:5.1f} (dz0={p['dz0']:+5.1f}), best_dt={p['best_dt']:+5.1f}s (z={p['z_max']:5.1f})")

    # 4. 2D Spatial Localization Grid around (lat, lon)
    shifts_2d = np.arange(-30.0, 30.01, 1.0)
    z0_2d = int(np.argmin(np.abs(shifts_2d)))
    xs = np.linspace(-args.half_km * 1000.0, args.half_km * 1000.0, args.grid)
    ys = np.linspace(-args.half_km * 1000.0, args.half_km * 1000.0, args.grid)
    Z_blind = np.zeros((args.grid, args.grid))
    Z_zero = np.zeros((args.grid, args.grid))
    dt_map = np.zeros((args.grid, args.grid))

    t_grid0 = time.perf_counter()
    for iy, y_m in enumerate(ys):
        for ix, x_m in enumerate(xs):
            mic = np.array([x_m, y_m, 10.0])
            z_sum = np.zeros(len(shifts_2d))
            for p in per_pass:
                cfg = FAST_CFG[p["cls"]]
                spec = specs[p["cls"]]
                fidx, ratio, _ = predict_doppler(p["tr"], mic, start_utc, spec.t, window_half_s=cfg["window"])
                if len(fidx) < 10:
                    continue
                zs, _ = time_scan(spec, fidx, ratio, shifts_2d, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                z_sum += zs - float(np.nanmedian(zs))
            k = int(np.argmax(z_sum))
            Z_blind[iy, ix] = float(z_sum[k])
            Z_zero[iy, ix] = float(z_sum[z0_2d])
            dt_map[iy, ix] = float(shifts_2d[k])

    wall_grid = time.perf_counter() - t_grid0
    total_wall = time.perf_counter() - t_all0
    by, bx = np.unravel_index(int(np.argmax(Z_blind)), Z_blind.shape)
    zy, zx = np.unravel_index(int(np.argmax(Z_zero)), Z_zero.shape)
    m_per_lat = 111132.0
    m_per_lon = 111320.0 * math.cos(math.radians(args.lat))
    est_lat_b, est_lon_b = args.lat + ys[by] / m_per_lat, args.lon + xs[bx] / m_per_lon
    est_lat_z, est_lon_z = args.lat + ys[zy] / m_per_lat, args.lon + xs[zx] / m_per_lon
    err_b = float(np.hypot(xs[bx], ys[by]))
    err_z = float(np.hypot(xs[zx], ys[zy]))

    print(f"\n=== 2D LOCALIZATION ON MANHATTAN ({args.grid}x{args.grid} pts, ±{args.half_km} km) ===")
    print(f"  Timing      : {total_wall:.1f} s total (prep {t_prep:.1f} s, grid {wall_grid:.1f} s = {wall_grid/(args.grid**2):.2f} s/pt)")
    print(f"  Blind clock : ({est_lat_b:.5f}, {est_lon_b:.5f}) | dx={xs[bx]:+.0f}m, dy={ys[by]:+.0f}m, dt={dt_map[by,bx]:+.0f}s, Z={Z_blind[by,bx]:.1f} -> err={err_b:.0f} m")
    print(f"  Known clock : ({est_lat_z:.5f}, {est_lon_z:.5f}) | dx={xs[zx]:+.0f}m, dy={ys[zy]:+.0f}m, dt=0s, Z={Z_zero[zy,zx]:.1f} -> err={err_z:.0f} m")

    # 5. Plot on real Manhattan street map (CartoDB Voyager) + comb curve
    lons = args.lon + xs / m_per_lon
    lats = args.lat + ys / m_per_lat
    pad_lon = (lons[-1] - lons[0]) * 0.12
    pad_lat = (lats[-1] - lats[0]) * 0.12
    bm_img, bm_ext = fetch_basemap(lats[0] - pad_lat, lats[-1] + pad_lat, lons[0] - pad_lon, lons[-1] + pad_lon, zoom=13)

    fig, (ax_m1, ax_m2, ax_c) = plt.subplots(1, 3, figsize=(17.2, 5.6), dpi=160, gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
    for ax, Z, elon, elat, err_m, ttl in [
        (ax_m1, Z_blind, est_lon_b, est_lat_b, err_b, f"Blind Clock (dt={dt_map[by,bx]:+.0f}s)\nError = {err_b:.0f} m"),
        (ax_m2, Z_zero,  est_lon_z, est_lat_z, err_z, f"Known Clock (dt=0s)\nError = {err_z:.0f} m"),
    ]:
        ax.imshow(bm_img, extent=bm_ext, aspect="auto", zorder=1)
        hm = ax.imshow(
            Z, origin="lower", extent=[lons[0], lons[-1], lats[0], lats[-1]],
            cmap="magma", alpha=0.58, interpolation="bilinear", zorder=2,
        )
        ax.contour(lons, lats, Z, levels=6, colors="white", linewidths=0.7, alpha=0.7, zorder=3)
        for p in per_pass:
            tr_lons = args.lon + p["tr"].xyz[:, 0] / m_per_lon
            tr_lats = args.lat + p["tr"].xyz[:, 1] / m_per_lat
            ax.plot(tr_lons, tr_lats, color="#00f5ff", lw=0.6, alpha=0.35, zorder=3)
        ax.scatter([args.lon], [args.lat], marker="*", s=240, color="#ffffff", edgecolors="#000", lw=1.0, zorder=5, label="True location")
        ax.scatter([elon], [elat], marker="X", s=130, color="#76ff03", edgecolors="#000", lw=1.0, zorder=6, label=f"Acoustic peak ({err_m:.0f} m)")
        ax.set_xlim(lons[0] - pad_lon, lons[-1] + pad_lon)
        ax.set_ylim(lats[0] - pad_lat, lats[-1] + pad_lat)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(ttl, fontweight="bold", fontsize=10.5)
        ax.legend(loc="upper right", fontsize=8.0, facecolor="#111", edgecolor="#888", framealpha=0.82, labelcolor="white")
        fig.colorbar(hm, ax=ax, label="Comb Z", fraction=0.046, pad=0.03)

    ax_c.plot(shifts_clk, z_comb_clk, color="#1f4e79", lw=1.6)
    ax_c.axvline(0.0, color="#d62728", ls="--", lw=1.3, label="Metadata creation_time (dt=0)")
    ax_c.scatter([dt_clk], [z_comb_clk[kc]], color="#d62728", s=60, zorder=5, label=f"Peak dt={dt_clk:+.1f}s ({snr_clk:.1f}σ)")
    ax_c.set_xlim(-60, 60)
    ax_c.set_xlabel("Time shift dt (s)")
    ax_c.set_ylabel("Rigid Comb Score Σ (z_i − med_i)")
    ax_c.set_title(f"Rigid Comb Clock Lock ({len(per_pass)} passes)", fontweight="bold", fontsize=10.5)
    ax_c.grid(True, ls=":", alpha=0.6)
    ax_c.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(f"Manhattan Acoustic Localization — {audio_path.name} ({dt_str}, {dur_s/60:.1f} min, {len(per_pass)} passes)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_map = OUT_DIR / f"manhattan_{args.name}.png"
    fig.savefig(out_map, dpi=160)
    plt.close(fig)

    # 6. Plot top 6 strongest passes (color magma spectrogram + CPA + predicted Doppler)
    top_p = sorted(per_pass, key=lambda x: -x["dz0"])[:6]
    if top_p:
        fig2, axes2 = plt.subplots(len(top_p), 2, figsize=(13.5, 2.7 * len(top_p)), gridspec_kw={"width_ratios": [1.65, 1.0]}, dpi=160, squeeze=False)
        for row, p in enumerate(top_p):
            ax_s, ax_z = axes2[row]
            spec, fidx, ratio = p["spec"], p["fidx"], p["ratio"]
            nh = FAST_CFG[p["cls"]]["n_harm"]
            t_sub = spec.t[fidx]
            f_top = 1500.0 if p["cls"] == "jet" else 600.0
            fmask = (spec.f >= 40.0) & (spec.f <= f_top)
            sub = spec.logpow[fidx][:, fmask].T
            ax_s.imshow(sub, origin="lower", aspect="auto", cmap="magma",
                        extent=[t_sub[0], t_sub[-1], spec.f[fmask][0], spec.f[fmask][-1]],
                        vmin=np.percentile(sub, 10), vmax=np.percentile(sub, 99.5))
            ax_s.axvline(p["t_cpa"], color="#ffffff", ls="-.", lw=1.3, alpha=0.9, label="Closest pass (CPA)")
            for h in range(1, nh + 1):
                ax_s.plot(t_sub, h * p["f0_at_0"] * ratio, "--", color="#00f5ff", lw=1.3, alpha=0.95,
                          label="Predicted at dt=0" if h == 1 else None)
            ax_s.set_xlim(t_sub[0], t_sub[-1])
            ax_s.set_ylim(40.0, f_top)
            ax_s.set_ylabel("Freq (Hz)")
            ax_s.set_title(f"[{p['cls'].upper()}] {p['tr'].aircraft_type} ({p['tr'].hex}, {p['slant_m']:.0f}m) — z0={p['z0']:.1f}, best_dt={p['best_dt']:+.1f}s",
                           fontweight="bold", fontsize=9.6)
            leg = ax_s.legend(loc="upper right", fontsize=7.8, facecolor="#111", edgecolor="#888", framealpha=0.78)
            for txt in leg.get_texts():
                txt.set_color("white")
            ax_z.plot(shifts_clk, p["zs"], color="#1f4e79", lw=1.5)
            ax_z.axvline(0.0, color="#d62728", ls="--", lw=1.3, label=f"dt=0 (z={p['z0']:.1f})")
            ax_z.scatter([p["best_dt"]], [p["z_max"]], color="#00aa44", s=50, zorder=5, label=f"peak {p['best_dt']:+.1f}s")
            ax_z.set_xlim(-60, 60)
            ax_z.set_ylabel("Contrast z")
            ax_z.grid(True, ls=":", alpha=0.6)
            ax_z.legend(loc="upper right", fontsize=7.8)
            if row == len(top_p) - 1:
                ax_s.set_xlabel("Audio time (s)")
                ax_z.set_xlabel("Time shift dt (s)")
        fig2.suptitle(f"Top Heard Aircraft in {audio_path.name} (Morningside Heights)", fontsize=12.2, fontweight="bold", y=0.995)
        fig2.tight_layout(rect=[0, 0, 1, 0.975])
        out_p = OUT_DIR / f"passes_{args.name}.png"
        fig2.savefig(out_p, dpi=160)
        plt.close(fig2)
        print(f"Saved -> {out_map} and {out_p}")
    else:
        print(f"Saved -> {out_map}")


if __name__ == "__main__":
    main()
