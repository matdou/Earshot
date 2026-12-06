"""Honest, non-centered 2-stage Coarse -> Fine acoustic search over ALL of Manhattan.

Zero prior knowledge of Morningside Heights:
  - Fixed bounding box covering all of Manhattan: lat [40.70, 40.88], lon [-74.02, -73.92]
  - At each candidate (lat, lon), scores ONLY the aircraft that actually passed < 2.6 km of that spot.
  - Stage 1 (Coarse): whole Manhattan
  - Stage 2 (Fine):   zooms around Stage 1's winning peak at 50 m / 100 m resolution
  - Ground truth (40.814806, -73.959519) is ONLY used at the very end to measure error in meters.

Usage:
  uv run python -m experiments.search_manhattan
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from earshot.core.audio import FS, decode_audio
from .bench import OUT_DIR
from earshot.core.doppler import predict_doppler
from .locate_audio import FAST_CFG, _medsub_spec, classify_type, fetch_basemap, probe_audio
from earshot.core.score import time_scan
from earshot.core.tracks import load_tracks
from earshot.datasets.nyc import MANHATTAN_ADSB, MANHATTAN_AUDIO, MANHATTAN_CLIP

# Fixed whole-Manhattan box (Battery Park to Inwood, Hudson to East River)
MANHATTAN_LAT = (40.70, 40.88)
MANHATTAN_LON = (-74.02, -73.92)
TRUE_LAT = MANHATTAN_CLIP.lat
TRUE_LON = MANHATTAN_CLIP.lon


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return float(math.hypot((lat2 - lat1) * m_lat, (lon2 - lon1) * m_lon))


def eval_grid(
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
    max_slant_m: float = 2600.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Evaluate rigid-comb score Z_comb across a (lat, lon) grid using tracks passing < max_slant_m of each point."""
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(ref_lat))
    Z_grid = np.full((len(lats), len(lons)), np.nan, dtype=np.float64)
    dt_grid = np.zeros((len(lats), len(lons)), dtype=np.float64)
    n_evals = 0

    for iy, lat in enumerate(lats):
        y_m = (lat - ref_lat) * m_lat
        for ix, lon in enumerate(lons):
            x_m = (lon - ref_lon) * m_lon
            mic = np.array([x_m, y_m, 10.0])
            z_sum = np.zeros(len(shifts_s), dtype=np.float64)
            n_used = 0
            for cls, tr, xyz in tracks_info:
                # Fast vectorized CPA pre-filter before calling predict_doppler
                d2 = np.sum((xyz - mic) ** 2, axis=1)
                kmin = int(np.argmin(d2))
                slant_m = math.sqrt(float(d2[kmin]))
                if slant_m > max_slant_m:
                    continue
                t_cpa_rel = (float(tr.t[kmin]) + slant_m / 343.0) - start_utc
                if not (20.0 <= t_cpa_rel <= dur_s - 20.0):
                    continue
                cfg = FAST_CFG[cls]
                spec = specs[cls]
                fidx, ratio, _ = predict_doppler(tr, mic, start_utc, spec.t, window_half_s=cfg["window"])
                if len(fidx) < 10:
                    continue
                zs, _ = time_scan(spec, fidx, ratio, shifts_s, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                bg_vals = zs[bg_mask]
                bg_vals = bg_vals[np.isfinite(bg_vals)]
                if len(bg_vals) < 3:
                    continue
                med = float(np.median(bg_vals))
                z_sum += np.where(np.isfinite(zs), zs - med, 0.0)
                n_used += 1
                n_evals += 1
            if n_used > 0:
                sig_z = z_sum[sig_mask] / math.sqrt(n_used)
                k_best = int(np.argmax(sig_z))
                Z_grid[iy, ix] = float(sig_z[k_best])
                dt_grid[iy, ix] = float(shifts_s[sig_mask][k_best])
            else:
                Z_grid[iy, ix] = 0.0
    return Z_grid, dt_grid, n_evals


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", default=str(MANHATTAN_AUDIO))
    ap.add_argument("--adsb", nargs="+", default=[str(MANHATTAN_ADSB)])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = Path(args.audio)
    t_all0 = time.perf_counter()

    start_utc, dur_s = probe_audio(audio_path)
    dt_str = datetime.fromtimestamp(start_utc, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    audio = decode_audio(audio_path, offset_s=0.0, duration_s=dur_s, fs=FS)
    specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in FAST_CFG.items()}

    # Load ALL tracks across the entire Manhattan area (centered on Midtown, not on the true site)
    ref_lat, ref_lon = 40.79, -73.97
    all_tracks = load_tracks(args.adsb, ref_lat, ref_lon, start_utc - 120.0, start_utc + dur_s + 120.0, radius_km=16.0)
    tracks_info = [(classify_type(tr.aircraft_type), tr, tr.xyz) for tr in all_tracks]
    t_prep = time.perf_counter() - t_all0
    print(f"Prepared {audio_path.name} ({dt_str}, {dur_s/60:.1f} min) + {len(tracks_info)} Manhattan-area tracks in {t_prep:.2f} s.")

    # --- MODE 1: Known-clock (dt in ±2 s, 0.5 s step + off-time background shifts for unbiased median) ---
    bg_shifts = np.array([-60, -50, -40, -30, -20, 20, 30, 40, 50, 60], dtype=np.float64)
    sig_known = np.arange(-2.0, 2.01, 0.5)
    shifts_k = np.sort(np.concatenate([bg_shifts, sig_known]))
    sig_mask_k = np.abs(shifts_k) <= 2.01
    bg_mask_k = np.abs(shifts_k) >= 15.0

    # Stage 1A: Whole Manhattan at ~550 m spacing (36 x 16 = 576 pts)
    t0 = time.perf_counter()
    lats_c1 = np.linspace(MANHATTAN_LAT[0], MANHATTAN_LAT[1], 36)
    lons_c1 = np.linspace(MANHATTAN_LON[0], MANHATTAN_LON[1], 16)
    Z_c1, dt_c1, ev_c1 = eval_grid(lats_c1, lons_c1, ref_lat, ref_lon, tracks_info, specs, start_utc, dur_s, shifts_k, sig_mask_k, bg_mask_k)
    iy1, ix1 = np.unravel_index(int(np.nanargmax(Z_c1)), Z_c1.shape)
    lat_c1, lon_c1 = float(lats_c1[iy1]), float(lons_c1[ix1])
    t_c1 = time.perf_counter() - t0
    print(f"[Known-clock Stage 1: Whole Manhattan 36x16=576 pts]  peak=({lat_c1:.5f}, {lon_c1:.5f}), Z={Z_c1[iy1,ix1]:.1f}, "
          f"dt={dt_c1[iy1,ix1]:+.1f}s | err={haversine_m(lat_c1, lon_c1, TRUE_LAT, TRUE_LON):.0f} m | {t_c1:.1f} s ({ev_c1} track evals)", flush=True)

    # Stage 2A: Fine 50 m zoom (±450 m, 19x19 = 361 pts) around Stage 1's winning peak
    t0 = time.perf_counter()
    dlat_f = 450.0 / 111132.0
    dlon_f = 450.0 / (111320.0 * math.cos(math.radians(lat_c1)))
    lats_f1 = np.linspace(lat_c1 - dlat_f, lat_c1 + dlat_f, 19)
    lons_f1 = np.linspace(lon_c1 - dlon_f, lon_c1 + dlon_f, 19)
    Z_f1, dt_f1, ev_f1 = eval_grid(lats_f1, lons_f1, ref_lat, ref_lon, tracks_info, specs, start_utc, dur_s, shifts_k, sig_mask_k, bg_mask_k)
    iyf1, ixf1 = np.unravel_index(int(np.nanargmax(Z_f1)), Z_f1.shape)
    lat_f1, lon_f1 = float(lats_f1[iyf1]), float(lons_f1[ixf1])
    err_known = haversine_m(lat_f1, lon_f1, TRUE_LAT, TRUE_LON)
    t_f1 = time.perf_counter() - t0
    print(f"[Known-clock Stage 2: Fine 50m zoom 19x19=361 pts]    peak=({lat_f1:.5f}, {lon_f1:.5f}), Z={Z_f1[iyf1,ixf1]:.1f}, "
          f"dt={dt_f1[iyf1,ixf1]:+.1f}s | FINAL err={err_known:.0f} m | {t_f1:.1f} s ({ev_f1} track evals)")

    # --- MODE 2: Blind-clock (dt in ±15 s, 1 s step + off-time background shifts) ---
    sig_blind = np.arange(-15.0, 15.01, 1.0)
    shifts_b = np.sort(np.concatenate([bg_shifts, sig_blind]))
    sig_mask_b = np.abs(shifts_b) <= 15.01
    bg_mask_b = np.abs(shifts_b) >= 19.0

    # Stage 1B: Whole Manhattan at ~750 m spacing (27 x 12 = 324 pts)
    t0 = time.perf_counter()
    lats_c2 = np.linspace(MANHATTAN_LAT[0], MANHATTAN_LAT[1], 27)
    lons_c2 = np.linspace(MANHATTAN_LON[0], MANHATTAN_LON[1], 12)
    Z_c2, dt_c2, ev_c2 = eval_grid(lats_c2, lons_c2, ref_lat, ref_lon, tracks_info, specs, start_utc, dur_s, shifts_b, sig_mask_b, bg_mask_b)
    iy2, ix2 = np.unravel_index(int(np.nanargmax(Z_c2)), Z_c2.shape)
    lat_c2, lon_c2 = float(lats_c2[iy2]), float(lons_c2[ix2])
    t_c2 = time.perf_counter() - t0
    print(f"[Blind-clock Stage 1: Whole Manhattan 27x12=324 pts]  peak=({lat_c2:.5f}, {lon_c2:.5f}), Z={Z_c2[iy2,ix2]:.1f}, "
          f"dt={dt_c2[iy2,ix2]:+.1f}s | err={haversine_m(lat_c2, lon_c2, TRUE_LAT, TRUE_LON):.0f} m | {t_c2:.1f} s ({ev_c2} track evals)")

    # Stage 2B: Fine 100 m zoom (±900 m, 19x19 = 361 pts) around Stage 1B's winning peak
    t0 = time.perf_counter()
    dlat_b = 900.0 / 111132.0
    dlon_b = 900.0 / (111320.0 * math.cos(math.radians(lat_c2)))
    lats_f2 = np.linspace(lat_c2 - dlat_b, lat_c2 + dlat_b, 19)
    lons_f2 = np.linspace(lon_c2 - dlon_b, lon_c2 + dlon_b, 19)
    Z_f2, dt_f2, ev_f2 = eval_grid(lats_f2, lons_f2, ref_lat, ref_lon, tracks_info, specs, start_utc, dur_s, shifts_b, sig_mask_b, bg_mask_b)
    iyf2, ixf2 = np.unravel_index(int(np.nanargmax(Z_f2)), Z_f2.shape)
    lat_f2, lon_f2 = float(lats_f2[iyf2]), float(lons_f2[ixf2])
    err_blind = haversine_m(lat_f2, lon_f2, TRUE_LAT, TRUE_LON)
    t_f2 = time.perf_counter() - t0
    print(f"[Blind-clock Stage 2: Fine 100m zoom 19x19=361 pts]   peak=({lat_f2:.5f}, {lon_f2:.5f}), Z={Z_f2[iyf2,ixf2]:.1f}, "
          f"dt={dt_f2[iyf2,ixf2]:+.1f}s | FINAL err={err_blind:.0f} m | {t_f2:.1f} s ({ev_f2} track evals)")

    total_wall = time.perf_counter() - t_all0
    print(f"\nTOTAL whole-Manhattan search runtime: {total_wall:.1f} s ({ev_c1+ev_f1+ev_c2+ev_f2} total track evaluations).")

    # --- Plot 3 panels: (1) Whole Manhattan heatmap, (2) Fine 50m Known-clock zoom, (3) Fine 100m Blind-clock zoom ---
    bm_full, ext_full = fetch_basemap(MANHATTAN_LAT[0], MANHATTAN_LAT[1], MANHATTAN_LON[0], MANHATTAN_LON[1], zoom=12)
    bm_z1, ext_z1 = fetch_basemap(lats_f1[0], lats_f1[-1], lons_f1[0], lons_f1[-1], zoom=15)
    bm_z2, ext_z2 = fetch_basemap(lats_f2[0], lats_f2[-1], lons_f2[0], lons_f2[-1], zoom=14)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 6.2), dpi=160)

    # Panel 1: Whole Manhattan
    ax1.imshow(bm_full, extent=ext_full, aspect="auto", zorder=1)
    h1 = ax1.imshow(Z_c1, origin="lower", extent=[lons_c1[0], lons_c1[-1], lats_c1[0], lats_c1[-1]],
                    cmap="magma", alpha=0.58, interpolation="bilinear", vmin=0, zorder=2)
    ax1.scatter([TRUE_LON], [TRUE_LAT], marker="*", s=240, color="#fff", edgecolors="#000", lw=1.0, zorder=5, label="Real GPS (truth)")
    ax1.scatter([lon_f1], [lat_f1], marker="X", s=130, color="#76ff03", edgecolors="#000", lw=1.0, zorder=6, label=f"Found ({err_known:.0f} m)")
    ax1.set_xlim(MANHATTAN_LON)
    ax1.set_ylim(MANHATTAN_LAT)
    ax1.set_title(f"1. Whole-Manhattan Scan (20×8.5 km)\nUnbiased 550 m grid (Σ dz / √n) — err {err_known:.0f} m", fontweight="bold", fontsize=10.0)
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.legend(loc="lower right", fontsize=8.3, facecolor="#111", edgecolor="#888", framealpha=0.82, labelcolor="white")
    fig.colorbar(h1, ax=ax1, label="Comb Z / √n", fraction=0.046, pad=0.03)

    # Panel 2: Stage 2 Known-clock 50 m zoom
    ax2.imshow(bm_z1, extent=ext_z1, aspect="auto", zorder=1)
    h2 = ax2.imshow(Z_f1, origin="lower", extent=[lons_f1[0], lons_f1[-1], lats_f1[0], lats_f1[-1]],
                    cmap="magma", alpha=0.55, interpolation="bilinear", zorder=2)
    ax2.contour(lons_f1, lats_f1, Z_f1, levels=6, colors="white", linewidths=0.7, alpha=0.7, zorder=3)
    ax2.scatter([TRUE_LON], [TRUE_LAT], marker="*", s=260, color="#fff", edgecolors="#000", lw=1.0, zorder=5, label="Real GPS (truth)")
    ax2.scatter([lon_f1], [lat_f1], marker="X", s=140, color="#76ff03", edgecolors="#000", lw=1.0, zorder=6, label=f"Acoustic peak ({err_known:.0f} m)")
    ax2.set_xlim(lons_f1[0], lons_f1[-1])
    ax2.set_ylim(lats_f1[0], lats_f1[-1])
    ax2.set_title(f"2. Stage-2 Fine 50 m Zoom (Known Clock)\nPeak dt={dt_f1[iyf1,ixf1]:+.1f}s — Error = {err_known:.0f} m", fontweight="bold", fontsize=10.2)
    ax2.set_xlabel("Longitude")
    ax2.legend(loc="upper right", fontsize=8.3, facecolor="#111", edgecolor="#888", framealpha=0.82, labelcolor="white")
    fig.colorbar(h2, ax=ax2, label="Comb Z", fraction=0.046, pad=0.03)

    # Panel 3: Stage 2 Blind-clock 100 m zoom
    ax3.imshow(bm_z2, extent=ext_z2, aspect="auto", zorder=1)
    h3 = ax3.imshow(Z_f2, origin="lower", extent=[lons_f2[0], lons_f2[-1], lats_f2[0], lats_f2[-1]],
                    cmap="magma", alpha=0.55, interpolation="bilinear", zorder=2)
    ax3.contour(lons_f2, lats_f2, Z_f2, levels=6, colors="white", linewidths=0.7, alpha=0.7, zorder=3)
    ax3.scatter([TRUE_LON], [TRUE_LAT], marker="*", s=260, color="#fff", edgecolors="#000", lw=1.0, zorder=5, label="Real GPS (truth)")
    ax3.scatter([lon_f2], [lat_f2], marker="X", s=140, color="#76ff03", edgecolors="#000", lw=1.0, zorder=6, label=f"Acoustic peak ({err_blind:.0f} m)")
    ax3.set_xlim(lons_f2[0], lons_f2[-1])
    ax3.set_ylim(lats_f2[0], lats_f2[-1])
    ax3.set_title(f"3. Stage-2 Fine 100 m Zoom (Blind Clock ±15s)\nPeak dt={dt_f2[iyf2,ixf2]:+.1f}s — Error = {err_blind:.0f} m", fontweight="bold", fontsize=10.2)
    ax3.set_xlabel("Longitude")
    ax3.legend(loc="upper right", fontsize=8.3, facecolor="#111", edgecolor="#888", framealpha=0.82, labelcolor="white")
    fig.colorbar(h3, ax=ax3, label="Comb Z", fraction=0.046, pad=0.03)

    fig.suptitle(f"Unbiased Whole-Manhattan Search (Normalized Σ dz / √n) — {audio_path.name} ({dt_str}, {dur_s/60:.1f} min)",
                 fontsize=12.6, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = OUT_DIR / "manhattan_whole_search_norm.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
