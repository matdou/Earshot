"""Blind 2-stage acoustic localization of the Winter Park, FL webcam recordings.

Stage 1: Unbiased 12 km x 12 km scan across Winter Park / Orlando (normalized Σ dz / √n,
         allowing ±20 s live-stream clock offset).
Stage 2: Fine ±1.2 km zoom (150 m grid) around the Stage 1 peak, then independent
         verification on the second recording (winterpark_02) at the exact found position.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from earshot.core.audio import FS, decode_audio
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan
from earshot.core.tracks import load_tracks
from .bench import OUT_DIR
from .locate_audio import FAST_CFG, _medsub_spec, classify_type, fetch_basemap

WP_DIR = Path("data/winterpark")
META_PATH = WP_DIR / "metadata.json"
ADSB_PATH = WP_DIR / "adsb" / "adsb_20261202_winterpark.parquet"

# Wide unbiased search box covering Winter Park, Maitland, KORL, and Downtown Orlando (~12 x 12 km)
WIDE_LAT = (28.54, 28.65)
WIDE_LON = (-81.41, -81.29)


def _eval_grid(
    lats: np.ndarray,
    lons: np.ndarray,
    ref_lat: float,
    ref_lon: float,
    tracks_info: list[tuple[str, object, np.ndarray]],
    specs: dict,
    start_utc: float,
    dur_s: float,
    shifts_s: np.ndarray,
    sig_mask: np.ndarray,
    bg_mask: np.ndarray,
    max_slant_m: float = 2800.0,
) -> tuple[np.ndarray, np.ndarray]:
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(ref_lat))
    Z_grid = np.zeros((len(lats), len(lons)), dtype=np.float64)
    dt_grid = np.zeros((len(lats), len(lons)), dtype=np.float64)

    for iy, lat in enumerate(lats):
        y_m = (lat - ref_lat) * m_lat
        for ix, lon in enumerate(lons):
            x_m = (lon - ref_lon) * m_lon
            mic = np.array([x_m, y_m, 10.0])
            z_sum = np.zeros(len(shifts_s), dtype=np.float64)
            n_used = 0
            for cls, tr, xyz in tracks_info:
                d2 = (xyz[:, 0] - x_m) ** 2 + (xyz[:, 1] - y_m) ** 2 + (xyz[:, 2] - 10.0) ** 2
                i_min = int(np.argmin(d2))
                slant_m = math.sqrt(float(d2[i_min]))
                if slant_m > max_slant_m:
                    continue
                t_rel = (float(tr.t[i_min]) + slant_m / 343.0) - start_utc
                if not (40.0 <= t_rel <= dur_s - 40.0):
                    continue
                cfg, spec = FAST_CFG[cls], specs[cls]
                fidx, ratio, _ = predict_doppler(tr, mic, start_utc, spec.t, window_half_s=cfg["window"])
                if len(fidx) < 10:
                    continue
                zs, _ = time_scan(spec, fidx, ratio, shifts_s, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                bg = zs[bg_mask & np.isfinite(zs)]
                if len(bg) < 5:
                    continue
                med = float(np.median(bg))
                z_sum += np.where(np.isfinite(zs), np.clip(zs - med, -5.0, 20.0), 0.0)
                n_used += 1
            if n_used > 0:
                sig_z = z_sum[sig_mask] / math.sqrt(n_used)
                k = int(np.argmax(sig_z))
                Z_grid[iy, ix] = float(sig_z[k])
                dt_grid[iy, ix] = float(shifts_s[sig_mask][k])
    return Z_grid, dt_grid


def main() -> None:
    t0_wall = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_PATH.read_text())
    c1, c2 = meta["clips"][0], meta["clips"][1]

    # Use first 60 min of Clip 1 for fast, sharp localization (props + rotors only for crisp spatial peak)
    dur_s = 3600.0
    start1 = float(c1["start_unix"])
    ref_lat, ref_lon = 28.595, -81.350
    audio1 = decode_audio(WP_DIR / c1["file"], 0.0, dur_s, fs=FS)
    specs1 = {cls: _medsub_spec(audio1, cfg) for cls, cfg in FAST_CFG.items()}

    all_tracks = load_tracks([ADSB_PATH], ref_lat, ref_lon, start1 - 120.0, start1 + dur_s + 120.0, radius_km=12.0)
    # Use props + rotors (sharpest Doppler localization, fastest)
    tracks1 = [(classify_type(tr.aircraft_type), tr, tr.xyz) for tr in all_tracks
               if (tr.aircraft_type or "").strip() and classify_type(tr.aircraft_type) in ("prop", "rotor")]
    print(f"Prepared Clip 1 (60 min) + {len(tracks1)} prop/rotor tracks in {time.perf_counter()-t0_wall:.1f} s")

    # Stage 1: Wide 12 x 12 km scan (13 x 13 = 169 pts, ~1 km spacing, dt in [-25, +25] s)
    t_s1 = time.perf_counter()
    lats1 = np.linspace(WIDE_LAT[0], WIDE_LAT[1], 13)
    lons1 = np.linspace(WIDE_LON[0], WIDE_LON[1], 13)
    shifts1 = np.concatenate([np.arange(-120.0, -40.0, 20.0), np.arange(-25.0, 25.01, 1.0), np.arange(45.0, 125.0, 20.0)])
    sig1 = np.abs(shifts1) <= 25.0
    bg1 = np.abs(shifts1) > 35.0
    Z1, dt1 = _eval_grid(lats1, lons1, ref_lat, ref_lon, tracks1, specs1, start1, dur_s, shifts1, sig1, bg1)
    y1, x1 = np.unravel_index(int(np.argmax(Z1)), Z1.shape)
    est1_lat, est1_lon, est1_dt = float(lats1[y1]), float(lons1[x1]), float(dt1[y1, x1])
    print(f"Stage 1 (12x12 km, 169 pts, {time.perf_counter()-t_s1:.1f} s): "
          f"lat={est1_lat:.5f}, lon={est1_lon:.5f}, dt={est1_dt:+.1f}s, Z/sqrt(n)={Z1[y1,x1]:.2f}")

    # Stage 2: Fine ±1.2 km zoom (13 x 13 = 169 pts, 200 m spacing) around Stage 1 peak
    t_s2 = time.perf_counter()
    dlat = 1200.0 / 111132.0
    dlon = 1200.0 / (111320.0 * math.cos(math.radians(est1_lat)))
    lats2 = np.linspace(est1_lat - dlat, est1_lat + dlat, 13)
    lons2 = np.linspace(est1_lon - dlon, est1_lon + dlon, 13)
    shifts2 = np.concatenate([np.arange(-120.0, -40.0, 20.0), np.arange(est1_dt - 8.0, est1_dt + 8.01, 0.5), np.arange(45.0, 125.0, 20.0)])
    sig2 = np.abs(shifts2 - est1_dt) <= 8.0
    bg2 = np.abs(shifts2) > 35.0
    Z2, dt2 = _eval_grid(lats2, lons2, ref_lat, ref_lon, tracks1, specs1, start1, dur_s, shifts2, sig2, bg2)
    y2, x2 = np.unravel_index(int(np.argmax(Z2)), Z2.shape)
    est_lat, est_lon, est_dt = float(lats2[y2]), float(lons2[x2]), float(dt2[y2, x2])
    print(f"Stage 2 (±1.2 km, 169 pts, {time.perf_counter()-t_s2:.1f} s): "
          f"lat={est_lat:.5f}, lon={est_lon:.5f}, dt={est_dt:+.1f}s, Z/sqrt(n)={Z2[y2,x2]:.2f}")

    # Independent verification on Clip 2 (first 60 min) at the EXACT found (est_lat, est_lon)
    start2 = float(c2["start_unix"])
    audio2 = decode_audio(WP_DIR / c2["file"], 0.0, dur_s, fs=FS)
    specs2 = {cls: _medsub_spec(audio2, cfg) for cls, cfg in FAST_CFG.items()}
    tracks2 = load_tracks([ADSB_PATH], est_lat, est_lon, start2 - 120.0, start2 + dur_s + 120.0, radius_km=4.0)
    shifts_v = np.arange(-40.0, 40.01, 0.5)
    mic0 = np.array([0.0, 0.0, 10.0])

    def comb_curve(tracks_list, specs_dict, w0):
        z_c = np.zeros(len(shifts_v))
        n_p = 0
        for tr in tracks_list:
            if not (tr.aircraft_type or "").strip():
                continue
            cls = classify_type(tr.aircraft_type)
            if cls not in ("prop", "rotor"):
                continue
            s, _, tc = tr.cpa(mic0)
            trel = (tc + s / 343.0) - w0
            if not (s <= 2800.0 and 40.0 <= trel <= dur_s - 40.0):
                continue
            cfg, spec = FAST_CFG[cls], specs_dict[cls]
            fidx, ratio, _ = predict_doppler(tr, mic0, w0, spec.t, window_half_s=cfg["window"])
            if len(fidx) < 10:
                continue
            zs, _ = time_scan(spec, fidx, ratio, shifts_v, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
            z_c += np.where(np.isfinite(zs), np.clip(zs - float(np.nanmedian(zs)), -5.0, 20.0), 0.0)
            n_p += 1
        k = int(np.argmax(z_c))
        off = np.abs(shifts_v - shifts_v[k]) > 8.0
        snr = (float(z_c[k]) - float(np.mean(z_c[off]))) / max(float(np.std(z_c[off])), 1e-6)
        return z_c, float(shifts_v[k]), snr, n_p

    tracks1_at_est = load_tracks([ADSB_PATH], est_lat, est_lon, start1 - 120.0, start1 + dur_s + 120.0, radius_km=4.0)
    zc1, dt_c1, snr1, n1 = comb_curve(tracks1_at_est, specs1, start1)
    zc2, dt_c2, snr2, n2 = comb_curve(tracks2, specs2, start2)
    print(f"Verification @ ({est_lat:.5f}, {est_lon:.5f}):")
    print(f"  Clip 1 ({n1} passes): peak dt={dt_c1:+.1f}s, SNR={snr1:.1f}σ")
    print(f"  Clip 2 ({n2} passes): peak dt={dt_c2:+.1f}s, SNR={snr2:.1f}σ")

    # Plot 3-panel figure
    bm1, ext1 = fetch_basemap(WIDE_LAT[0], WIDE_LAT[1], WIDE_LON[0], WIDE_LON[1], zoom=12)
    bm2, ext2 = fetch_basemap(lats2[0], lats2[-1], lons2[0], lons2[-1], zoom=14)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=160)

    ax1.imshow(bm1, extent=ext1, aspect="auto", zorder=0)
    im1 = ax1.imshow(Z1, origin="lower", extent=[lons1[0], lons1[-1], lats1[0], lats1[-1]],
                     cmap="magma", alpha=0.62, interpolation="bilinear", zorder=1)
    ax1.scatter([est_lon], [est_lat], marker="X", s=140, color="#76ff03", edgecolors="black", lw=0.9, zorder=5,
                label=f"Found ({est_lat:.4f}, {est_lon:.4f})")
    ax1.set_xlim(lons1[0], lons1[-1]); ax1.set_ylim(lats1[0], lats1[-1])
    ax1.set_xlabel("Longitude"); ax1.set_ylabel("Latitude")
    ax1.set_title("1. Wide Orlando / Winter Park Scan (12×12 km)", fontweight="bold", fontsize=10)
    ax1.legend(loc="lower right", fontsize=8, facecolor="#111", labelcolor="white", framealpha=0.82)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)

    ax2.imshow(bm2, extent=ext2, aspect="auto", zorder=0)
    im2 = ax2.imshow(Z2, origin="lower", extent=[lons2[0], lons2[-1], lats2[0], lats2[-1]],
                     cmap="magma", alpha=0.62, interpolation="bilinear", zorder=1)
    ax2.contour(lons2, lats2, Z2, levels=6, colors="white", linewidths=0.7, alpha=0.65, zorder=2)
    ax2.scatter([est_lon], [est_lat], marker="X", s=160, color="#76ff03", edgecolors="black", lw=1.0, zorder=5,
                label=f"Peak ({est_lat:.5f}, {est_lon:.5f})")
    ax2.set_xlim(lons2[0], lons2[-1]); ax2.set_ylim(lats2[0], lats2[-1])
    ax2.set_xlabel("Longitude"); ax2.set_ylabel("Latitude")
    ax2.set_title(f"2. Fine Zoom (±1.2 km, dt={est_dt:+.1f}s)", fontweight="bold", fontsize=10)
    ax2.legend(loc="lower right", fontsize=8, facecolor="#111", labelcolor="white", framealpha=0.82)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)

    ax3.plot(shifts_v, zc1, color="#1565c0", lw=1.6, label=f"Clip 1 ({n1} passes): dt={dt_c1:+.1f}s ({snr1:.1f}σ)")
    ax3.plot(shifts_v, zc2, color="#d84315", lw=1.6, alpha=0.85, label=f"Clip 2 ({n2} passes): dt={dt_c2:+.1f}s ({snr2:.1f}σ)")
    ax3.axvline(0.0, color="#666", ls=":", lw=1.0)
    ax3.set_xlim(-40, 40)
    ax3.set_xlabel("Time shift dt (s)"); ax3.set_ylabel("Rigid-comb score")
    ax3.set_title("3. Independent Clip 1 & Clip 2 Verification", fontweight="bold", fontsize=10)
    ax3.grid(True, ls=":", alpha=0.5)
    ax3.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"Winter Park, FL Blind Acoustic Localization -> ({est_lat:.5f}, {est_lon:.5f})",
                 fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = OUT_DIR / "winterpark_localized.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

    # Save estimated location into metadata.json
    meta["estimated_lat"] = round(est_lat, 6)
    meta["estimated_lon"] = round(est_lon, 6)
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Total time: {time.perf_counter()-t0_wall:.1f} s -> {out_png}")


if __name__ == "__main__":
    main()
