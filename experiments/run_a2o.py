"""Clean A2O runner using v2/core + v2/datasets/a2o (private sites from gitignored data/a2o/).

Steps:
  1. Load private site(s) from data/a2o/private_sites.json (never committed).
  2. Ensure the day's A2O ADS-B parquet exists in data/a2o/adsb/.
  3. Find the busiest 1-hour recording window with nearby aircraft (< 3 km slant).
  4. Fetch that 1-hour audio slice from api.acousticobservatory.org (cached in data/a2o/audio/).
  5. Run v2/core rigid-comb clock check + 2D spatial localization around the site.

Usage:
  uv run python -m experiments.run_a2o --site 137 --day 2025-07-15
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from earshot.core.audio import FS, decode_audio
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan
from earshot.core.tracks import load_tracks
from earshot.datasets.a2o import AUDIO_DIR, fetch_adsb_day, fetch_audio_slice, list_recordings, load_sites
from .bench import OUT_DIR
from .locate_audio import FAST_CFG, _medsub_spec, classify_type, fetch_basemap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", type=int, default=137, help="A2O site_id (e.g. 137=Townsville, 253=Samford)")
    ap.add_argument("--day", default="2025-07-15", help="UTC date YYYY-MM-DD")
    ap.add_argument("--max-slant-m", type=float, default=3000.0)
    ap.add_argument("--half-km", type=float, default=1.5)
    ap.add_argument("--grid", type=int, default=7)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all0 = time.perf_counter()

    # 1. Load private site (gitignored) & ADS-B parquet
    all_sites = load_sites()
    site = next(s for s in all_sites if s.site_id == args.site)
    adsb_path = fetch_adsb_day(args.day, all_sites)

    # 2. List recordings on this UTC day and pick the busiest 1-hour window
    recs = list_recordings(site.site_id, args.day)
    if not recs:
        raise RuntimeError(f"No A2O recordings for site {site.site_id} on {args.day}")

    t_min = min(r["t0_utc"] for r in recs) - 120.0
    t_max = max(r["t0_utc"] + r["duration_s"] for r in recs) + 120.0
    mic0 = np.array([0.0, 0.0, 2.0])
    all_tracks = load_tracks([adsb_path], site.lat, site.lon, t_min, t_max, radius_km=6.0)

    # Rank each 1-hour slice inside available recordings by number of close passes (< max_slant_m)
    best_win = None
    for r in recs:
        n_hrs = max(1, int(r["duration_s"] // 3600))
        for h in range(n_hrs):
            w0 = r["t0_utc"] + h * 3600.0
            w1 = w0 + min(3600.0, r["duration_s"] - h * 3600.0)
            c_passes = []
            for tr in all_tracks:
                slant, _, tc = tr.cpa(mic0)
                trel = (tc + slant / 343.0) - w0
                if slant <= args.max_slant_m and 30.0 <= trel <= (w1 - w0 - 30.0):
                    c_passes.append((classify_type(tr.aircraft_type), tr, slant, trel))
            if best_win is None or len(c_passes) > len(best_win[4]):
                best_win = (r["id"], h * 3600.0, w1 - w0, w0, c_passes)

    rec_id, off_s, dur_s, win_start_utc, passes = best_win
    passes.sort(key=lambda x: x[2])
    dt_str = datetime.fromtimestamp(win_start_utc, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"Site {site.site_id} ({site.region} {site.point_name}) | busiest hour: {dt_str} ({dur_s/60:.0f} min) "
          f"| {len(passes)} passes < {args.max_slant_m:.0f} m (" +
          ", ".join(f"{k}={sum(p[0]==k for p in passes)}" for k in ("prop", "rotor", "jet")) + ")")

    # 3. Fetch & decode 1-hour audio, build 3 per-class spectrograms
    out_opus = AUDIO_DIR / f"site{site.site_id}_{args.day.replace('-', '')}_{int(win_start_utc)}.opus"
    fetch_audio_slice(rec_id, off_s, dur_s, out_opus)
    audio = decode_audio(out_opus, offset_s=0.0, duration_s=dur_s, fs=FS)
    specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in FAST_CFG.items()}
    t_prep = time.perf_counter() - t_all0

    # 4. Rigid-comb clock check at site (dt in ±30 s, 0.5 s step)
    shifts_clk = np.arange(-30.0, 30.01, 0.5)
    zero_i = int(np.argmin(np.abs(shifts_clk)))
    off_clk = np.abs(shifts_clk) > 8.0
    z_comb = np.zeros(len(shifts_clk))
    per_pass = []
    for cls, tr, slant_m, _ in passes:
        cfg, spec = FAST_CFG[cls], specs[cls]
        fidx, ratio, slant = predict_doppler(tr, mic0, win_start_utc, spec.t, window_half_s=cfg["window"])
        if len(fidx) < 10:
            continue
        zs, f0s = time_scan(spec, fidx, ratio, shifts_clk, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
        med = float(np.nanmedian(zs))
        z_comb += np.where(np.isfinite(zs), zs - med, 0.0)
        kb = int(np.argmax(zs))
        per_pass.append(dict(
            cls=cls, tr=tr, slant_m=slant_m, t_cpa=float(spec.t[fidx[int(np.argmin(slant))]]),
            spec=spec, fidx=fidx, ratio=ratio, zs=zs,
            z0=float(zs[zero_i]), dz0=float(zs[zero_i] - med),
            best_dt=float(shifts_clk[kb]), z_max=float(zs[kb]),
            f0_at_0=float(f0s[zero_i]),
        ))

    kc = int(np.argmax(z_comb))
    dt_clk = float(shifts_clk[kc])
    snr_clk = (float(z_comb[kc]) - float(np.mean(z_comb[off_clk]))) / max(float(np.std(z_comb[off_clk])), 1e-9)
    print(f"\n=== A2O RIGID-COMB CLOCK CHECK (Site {site.site_id}, {len(per_pass)} passes) ===")
    print(f"  Peak: dt = {dt_clk:+.1f} s | Z_comb = {z_comb[kc]:.1f} ({snr_clk:.1f}σ)")
    for p in sorted(per_pass, key=lambda x: -x["dz0"])[:10]:
        print(f"    {p['cls']:5s} {p['tr'].aircraft_type:4s} ({p['tr'].hex}) {p['slant_m']:5.0f}m @ t={p['t_cpa']/60:4.1f}m | "
              f"z0={p['z0']:5.1f} (dz0={p['dz0']:+5.1f}), best_dt={p['best_dt']:+5.1f}s")

    # 5. 2D Spatial Localization (±half_km, grid x grid, relative offsets only — no private lat/lon printed)
    shifts_2d = np.arange(-25.0, 25.01, 1.0)
    z0_2d = int(np.argmin(np.abs(shifts_2d)))
    xs = np.linspace(-args.half_km * 1000.0, args.half_km * 1000.0, args.grid)
    ys = np.linspace(-args.half_km * 1000.0, args.half_km * 1000.0, args.grid)
    Z_blind = np.zeros((args.grid, args.grid))
    Z_zero = np.zeros((args.grid, args.grid))
    dt_map = np.zeros((args.grid, args.grid))

    t_grid0 = time.perf_counter()
    for iy, y_m in enumerate(ys):
        for ix, x_m in enumerate(xs):
            mic = np.array([x_m, y_m, 2.0])
            z_sum = np.zeros(len(shifts_2d))
            for p in per_pass:
                cfg, spec = FAST_CFG[p["cls"]], specs[p["cls"]]
                fidx, ratio, _ = predict_doppler(p["tr"], mic, win_start_utc, spec.t, window_half_s=cfg["window"])
                if len(fidx) < 10:
                    continue
                zs, _ = time_scan(spec, fidx, ratio, shifts_2d, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                z_sum += np.where(np.isfinite(zs), zs - float(np.nanmedian(zs)), 0.0)
            k = int(np.argmax(z_sum))
            Z_blind[iy, ix] = float(z_sum[k])
            Z_zero[iy, ix] = float(z_sum[z0_2d])
            dt_map[iy, ix] = float(shifts_2d[k])

    wall_grid = time.perf_counter() - t_grid0
    total_wall = time.perf_counter() - t_all0
    by, bx = np.unravel_index(int(np.argmax(Z_blind)), Z_blind.shape)
    zy, zx = np.unravel_index(int(np.argmax(Z_zero)), Z_zero.shape)
    err_b = float(np.hypot(xs[bx], ys[by]))
    err_z = float(np.hypot(xs[zx], ys[zy]))

    print(f"\n=== A2O 2D LOCALIZATION (Site {site.site_id} — {site.region} {site.point_name}, {args.grid}x{args.grid} pts) ===")
    print(f"  Timing      : {total_wall:.1f} s total (prep {t_prep:.1f} s, grid {wall_grid:.1f} s = {wall_grid/(args.grid**2):.2f} s/pt)")
    print(f"  Blind clock : dx={xs[bx]:+.0f}m, dy={ys[by]:+.0f}m, dt={dt_map[by,bx]:+.0f}s, Z={Z_blind[by,bx]:.1f} -> error = {err_b:.0f} m")
    print(f"  Known clock : dx={xs[zx]:+.0f}m, dy={ys[zy]:+.0f}m, dt=0s, Z={Z_zero[zy,zx]:.1f} -> error = {err_z:.0f} m")

    # 6. Plot relative ENU heatmap (no private lat/lon exposed on axes) + comb curve
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=160)
    ext = [xs[0] / 1000.0, xs[-1] / 1000.0, ys[0] / 1000.0, ys[-1] / 1000.0]
    for ax, Z, px, py, err_m, ttl in [
        (ax1, Z_blind, xs[bx], ys[by], err_b, f"Blind Clock (dt={dt_map[by,bx]:+.0f}s)\nError = {err_b:.0f} m"),
        (ax2, Z_zero,  xs[zx], ys[zy], err_z, f"Known Clock (dt=0s)\nError = {err_z:.0f} m"),
    ]:
        im = ax.imshow(Z, origin="lower", extent=ext, cmap="magma", interpolation="bilinear")
        ax.contour(xs / 1000.0, ys / 1000.0, Z, levels=6, colors="white", linewidths=0.6, alpha=0.55)
        for p in per_pass:
            ax.plot(p["tr"].xyz[:, 0] / 1000.0, p["tr"].xyz[:, 1] / 1000.0, color="#00f5ff", lw=0.55, alpha=0.3)
        ax.scatter([0.0], [0.0], marker="*", s=220, color="#fff", edgecolors="#000", lw=0.9, zorder=5, label="True sensor (0, 0)")
        ax.scatter([px / 1000.0], [py / 1000.0], marker="X", s=120, color="#76ff03", edgecolors="#000", lw=0.9, zorder=6, label=f"Estimated ({err_m:.0f} m)")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel("East offset (km)")
        ax.set_ylabel("North offset (km)")
        ax.set_title(ttl, fontweight="bold", fontsize=10.5)
        ax.legend(loc="upper right", fontsize=8.0, facecolor="#111", edgecolor="#888", framealpha=0.8, labelcolor="white")
        fig.colorbar(im, ax=ax, label="Comb Z", fraction=0.046, pad=0.03)

    ax3.plot(shifts_clk, z_comb, color="#1f4e79", lw=1.6)
    ax3.axvline(0.0, color="#d62728", ls="--", lw=1.3, label="GPS clock (dt=0)")
    ax3.scatter([dt_clk], [z_comb[kc]], color="#d62728", s=55, zorder=5, label=f"Peak dt={dt_clk:+.1f}s ({snr_clk:.1f}σ)")
    ax3.set_xlim(-30, 30)
    ax3.set_xlabel("Time shift dt (s)")
    ax3.set_ylabel("Comb score Σ (z_i − med_i)")
    ax3.set_title(f"Rigid Comb Clock Lock ({len(per_pass)} passes)", fontweight="bold", fontsize=10.5)
    ax3.grid(True, ls=":", alpha=0.6)
    ax3.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(f"A2O Site {site.site_id} ({site.region} {site.point_name}) — {dt_str} ({len(per_pass)} passes)",
                 fontsize=12.4, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = OUT_DIR / f"a2o_site{site.site_id}_{args.day.replace('-', '')}.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Saved -> {out_png}")


if __name__ == "__main__":
    main()
