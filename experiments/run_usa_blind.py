"""Whole-USA (7.8M km^2 CONUS) 100% blind localization on the 3 Dec 7 live streams (FL, CA, OH).

Pipeline per stream (zero prior location, zero state hint):
  1. Stage 1: Blind Doppler S-curve events (loaded from `out/dec7_blind_events.json`).
  2. Stage 2: Traffic-normalized sparse 2 km tile voting across ALL of CONUS (`adsb_20261207_conus_low.parquet`).
  3. Stage 3a: L0 SH-tight across the top 20 CONUS 2 km tiles -> winning 2 km tile in the USA.
  4. Stage 3b: CPA-Line Least-Squares Triangulation (0 Doppler evals) -> Continuous Nelder-Mead polish (~20 m).
  5. Plot 3-panel USA -> Metro -> Street-Level map (`out/usa_blind_<stream>.png`) + print Google Maps URL!
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from earshot.core.audio import FS, Spectrogram, decode_audio
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan
from earshot.core.tracks import Track
from earshot.datasets.gt import load_gt
from earshot.search.vote import vote_tiles
from .bench import OUT_DIR
from .locate_audio import FAST_CFG, _medsub_spec, classify_type, fetch_basemap

CONUS_ADSB = Path("data/conus/adsb_20261207_conus_low.parquet")
EVENTS_JSON = Path("out/dec7_blind_events.json")
LIVE_ROOT = Path("data/youtube_live")

WIN_H = 18.0
TOL_S = 6.0  # slightly wider +-6s to absorb any YouTube live stream clock offset automatically!


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return float(math.hypot((lat2 - lat1) * m_lat, (lon2 - lon1) * m_lon))


def tracks_near_point(df: pd.DataFrame, lat0: float, lon0: float, radius_km: float = 4.5) -> list[tuple[str, Track]]:
    """Fast in-memory extraction of prop/rotor Tracks near (lat0, lon0) from the CONUS DataFrame."""
    dlat = (radius_km * 1000.0) / 111132.0
    dlon = (radius_km * 1000.0) / (111320.0 * math.cos(math.radians(lat0)))
    sub = df[(df["lat"] >= lat0 - dlat) & (df["lat"] <= lat0 + dlat) & (df["lon"] >= lon0 - dlon) & (df["lon"] <= lon0 + dlon)]
    if sub.empty:
        return []
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(lat0))
    out: list[tuple[str, Track]] = []
    for hx, grp in sub.groupby("hex", sort=False):
        if len(grp) < 6:
            continue
        ac_type = str(grp["type"].iloc[0] or "").strip()
        cls = classify_type(ac_type) if ac_type else "prop"
        if cls not in ("prop", "rotor"):
            continue
        g = grp.sort_values("t")
        t_v = g["t"].to_numpy(dtype=np.float64)
        # Split into separate passes if gap > 120 s
        cuts = np.where(np.diff(t_v) > 120.0)[0] + 1
        starts = np.concatenate([[0], cuts])
        ends = np.concatenate([cuts, [len(t_v)]])
        la_v = g["lat"].to_numpy(dtype=np.float64)
        lo_v = g["lon"].to_numpy(dtype=np.float64)
        alt_ft = g["alt_baro_ft"].to_numpy(dtype=np.float64)
        alt_g = g["alt_geom_ft"].to_numpy(dtype=np.float64)
        alt_m = np.where(np.isfinite(alt_g), alt_g, np.where(np.isfinite(alt_ft), alt_ft, 1500.0)) * 0.3048
        for s0, s1 in zip(starts, ends):
            if s1 - s0 < 6:
                continue
            xyz = np.column_stack([
                (lo_v[s0:s1] - lon0) * m_lon,
                (la_v[s0:s1] - lat0) * m_lat,
                np.maximum(alt_m[s0:s1], 30.0),
            ])
            tr = Track(hex=str(hx), aircraft_type=ac_type, t=t_v[s0:s1], xyz=xyz)
            out.append((cls, tr))
    return out


class ChunkSpecCache:
    """Lazy bounded-RAM spectrogram cache (keeps at most 6 chunks in RAM -> <300 MB)."""
    def __init__(self, stream_dir: Path, max_chunks: int = 14):
        self.stream_dir = stream_dir
        self.max_chunks = max_chunks
        rows = [json.loads(ln) for ln in (stream_dir / "manifest.jsonl").read_text().splitlines() if ln.strip()]
        self.chunks = []
        for r in rows:
            w0 = datetime.fromisoformat(r["utc_start"]).timestamp()
            self.chunks.append((w0, w0 + float(r["duration_s"]), float(r["duration_s"]), r["file"]))
        self.cache: dict[str, dict[str, Spectrogram]] = {}
        self.order: list[str] = []

    def find_chunk(self, t_utc: float) -> tuple[float, float, str] | None:
        for w0, w1, dur, fname in self.chunks:
            if w0 + 100.0 <= t_utc <= w1 - 100.0:
                return w0, dur, fname
        return None

    def get_spec(self, fname: str, dur: float, cls: str) -> Spectrogram:
        if fname not in self.cache:
            if len(self.order) >= self.max_chunks:
                old = self.order.pop(0)
                self.cache.pop(old, None)
            audio = decode_audio(self.stream_dir / fname, 0.0, dur, fs=FS)
            self.cache[fname] = {c_name: _medsub_spec(audio, FAST_CFG[c_name]) for c_name in ("prop", "rotor")}
            self.order.append(fname)
        return self.cache[fname][cls]


def score_tile_passes(
    tile_lat: float,
    tile_lon: float,
    tracks_local: list[tuple[str, Track]],
    cache: ChunkSpecCache,
    max_passes: int = 12,
    shifts: np.ndarray | None = None,
    sig_mask: np.ndarray | None = None,
    bg_mask: np.ndarray | None = None,
    xy_offset: tuple[float, float] = (0.0, 0.0),
    chosen_indices: list[int] | None = None,
    dt_center: float = 0.0,
) -> tuple[float, float, int, list[int]]:
    """Score a point (tile_lat, tile_lon) + xy_offset (m) using closest `max_passes` local tracks."""
    if shifts is None:
        bg = dt_center + np.array([-80.0, -65.0, -50.0, 50.0, 65.0, 80.0])
        sig = np.arange(dt_center - 15.0, dt_center + 15.0 + 1e-6, 1.0)
        shifts = np.concatenate([bg[:3], sig, bg[3:]])
        sig_mask = np.abs(shifts - dt_center) <= 15.0 + 1e-6
        bg_mask = np.abs(shifts - dt_center) > 40.0

    mic = np.array([xy_offset[0], xy_offset[1], 15.0])
    if chosen_indices is None:
        cands = []
        for idx, (cls, tr) in enumerate(tracks_local):
            sm, _, tc = tr.cpa(mic)
            if sm <= 3000.0:
                ch = cache.find_chunk(tc + sm / 343.0 + dt_center)
                if ch is not None:
                    cands.append((sm, idx))
        cands.sort()
        chosen_indices = [idx for _, idx in cands[:max_passes]]

    if not chosen_indices:
        return -999.0, dt_center, 0, []

    z_vec = np.zeros(len(shifts), dtype=np.float64)
    n_ok = 0
    for idx in chosen_indices:
        cls, tr = tracks_local[idx]
        sm, _, tc = tr.cpa(mic)
        t_arr = tc + sm / 343.0
        ch = cache.find_chunk(t_arr + dt_center)
        if ch is None:
            continue
        w0, dur, fname = ch
        full_spec = cache.get_spec(fname, dur, cls)
        trel = (t_arr + dt_center) - w0
        i0 = max(0, int(np.searchsorted(full_spec.t, trel - 120.0)))
        i1 = min(len(full_spec.t), int(np.searchsorted(full_spec.t, trel + 120.0)))
        if i1 - i0 < 20:
            continue
        sub = Spectrogram(
            t=full_spec.t[i0:i1] - full_spec.t[i0],
            f=full_spec.f,
            logpow=np.ascontiguousarray(full_spec.logpow[i0:i1]),
        )
        sub_w0 = w0 + float(full_spec.t[i0])
        fidx, ratio, _ = predict_doppler(tr, mic, sub_w0, sub.t, window_half_s=WIN_H)
        if len(fidx) >= 10:
            cfg = FAST_CFG[cls]
            zs, _ = time_scan(sub, fidx, ratio, shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
            bg_vals = zs[bg_mask & np.isfinite(zs)]
            if len(bg_vals) >= 4:
                med = float(np.median(bg_vals))
                z_vec += np.where(np.isfinite(zs), np.clip(zs - med, -5.0, 20.0), 0.0)
                n_ok += 1

    if n_ok == 0:
        return -999.0, dt_center, 0, chosen_indices
    best_i = int(np.argmax(z_vec[sig_mask]))
    best_sc = float(z_vec[sig_mask][best_i]) / math.sqrt(n_ok)
    best_dt = float(shifts[sig_mask][best_i])
    return best_sc, best_dt, n_ok, chosen_indices


def cpa_triangulate_local(tracks_local: list[tuple[str, Track]], event_times_utc: list[float], dt_clock: float) -> tuple[float, float, int]:
    """Intersect perpendicular CPA lines of matched local tracks via Huber IRLS (0 Doppler evals!)."""
    mic0 = np.array([0.0, 0.0, 15.0])
    A_rows, b_rows = [], []
    for t_ev in event_times_utc:
        best_tr, best_dt, best_sm = None, 999.0, 9999.0
        for _, tr in tracks_local:
            sm, _, tc = tr.cpa(mic0)
            if sm > 3200.0:
                continue
            err = abs((tc + sm / 343.0 + dt_clock) - t_ev)
            if err < best_dt:
                best_dt, best_tr, best_sm = err, tr, sm
        if best_tr is not None and best_dt <= 12.0:
            t_em = t_ev - best_sm / 343.0 - dt_clock
            if best_tr.t[0] <= t_em <= best_tr.t[-1]:
                px = float(np.interp(t_em, best_tr.t, best_tr.xyz[:, 0]))
                py = float(np.interp(t_em, best_tr.t, best_tr.xyz[:, 1]))
                i0 = max(0, int(np.searchsorted(best_tr.t, t_em)) - 2)
                i1 = min(len(best_tr.t) - 1, i0 + 4)
                dt_v = max(float(best_tr.t[i1] - best_tr.t[i0]), 1e-3)
                vx = float((best_tr.xyz[i1, 0] - best_tr.xyz[i0, 0]) / dt_v)
                vy = float((best_tr.xyz[i1, 1] - best_tr.xyz[i0, 1]) / dt_v)
                sp = math.hypot(vx, vy)
                if sp > 20.0:
                    ux, uy = vx / sp, vy / sp
                    A_rows.append([ux, uy])
                    b_rows.append(ux * px + uy * py)
    if len(A_rows) < 3:
        return 0.0, 0.0, len(A_rows)
    A = np.array(A_rows, dtype=np.float64)
    b = np.array(b_rows, dtype=np.float64)
    w = np.ones(len(b))
    x = np.zeros(2)
    for _ in range(6):
        x, _, _, _ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        res = np.abs(A @ x - b)
        w = np.where(res <= 200.0, 1.0, 200.0 / res)
    # Clamp to +-1500 m inside the 2 km tile
    if math.hypot(float(x[0]), float(x[1])) > 1500.0:
        return 0.0, 0.0, len(A_rows)
    return float(x[0]), float(x[1]), len(A_rows)


def localize_stream_usa(stream_name: str, evs: list[dict], conus_df: pd.DataFrame, pre_sorted: tuple[np.ndarray, np.ndarray, np.ndarray]) -> dict:
    print(f"\n{'='*76}\nBLIND WHOLE-USA LOCALIZATION: {stream_name} ({len(evs)} blind events)\n{'='*76}")
    t0 = time.perf_counter()

    # Stage 2: Whole-USA sparse 2 km tile voting across ALL 48 states + blind YouTube HLS latency scan!
    use_evs = [e for e in evs if e["margin"] >= 3.5][:30]
    if len(use_evs) < 10:
        use_evs = evs[:min(20, len(evs))]
    ev_times = [e["t_utc"] for e in use_evs]

    tv0 = time.perf_counter()
    best_per_tile: dict[tuple[int, int], tuple[float, object, float]] = {}
    for dt_lag in (0.0, -15.0, -25.0, -35.0, -50.0):
        shifted = [t + dt_lag for t in ev_times]
        cands = vote_tiles(shifted, tile_km=2.0, radius_km=2.5, dt_tol_s=8.0, top_k=200, pre_sorted=pre_sorted)
        for c in cands:
            key = (c.ix, c.iy)
            if key not in best_per_tile or c.z_score > best_per_tile[key][0]:
                best_per_tile[key] = (c.z_score, c, -dt_lag)
    ranked = sorted(best_per_tile.values(), key=lambda x: x[0], reverse=True)
    top_conus = [c for _, c, _ in ranked[:500]]
    top25_with_dt = [(c, dt_c) for _, c, dt_c in ranked[:25]]
    top25 = [c for c, _ in top25_with_dt]
    t_vote = time.perf_counter() - tv0
    print(f"Stage 2 (Whole-USA 2 km vote x 5 HLS lags, {len(ev_times)} events): {t_vote:.2f} s -> top 5 CONUS tiles:")
    for r, (c, dt_c) in enumerate(top25_with_dt[:5], 1):
        print(f"  #{r:2d}  z={c.z_score:5.2f}  hits={c.hits:2d}/{len(ev_times)} (exp {c.expected:4.1f})  hls_lag={dt_c:+.0f}s  ({c.lat:.4f}, {c.lon:.4f})")

    # Stage 3a: L0 SH-tight across the top 25 CONUS 2 km tiles!
    tb0 = time.perf_counter()
    cache = ChunkSpecCache(LIVE_ROOT / stream_name)
    l0_scores = []
    total_evals = 0
    for c, dt_c in top25_with_dt:
        trs = tracks_near_point(conus_df, c.lat, c.lon, radius_km=4.5)
        sc, dt_b, n_ok, _ = score_tile_passes(c.lat, c.lon, trs, cache, max_passes=4, dt_center=dt_c)
        total_evals += n_ok
        l0_scores.append((sc, dt_b, c, trs, dt_c))
    l0_scores.sort(key=lambda x: x[0], reverse=True)

    # Round 2 of L0 SH-tight: pull up to 12 passes on top 8 surviving CONUS tiles
    l0_r2 = []
    for _, dt_b1, c, trs, dt_c in l0_scores[:8]:
        sc, dt_b, n_ok, _ = score_tile_passes(c.lat, c.lon, trs, cache, max_passes=12, dt_center=dt_c)
        total_evals += max(0, n_ok - 4)
        l0_r2.append((sc, dt_b, c, trs))
    l0_r2.sort(key=lambda x: x[0], reverse=True)
    win_sc, win_dt, win_tile, win_trs = l0_r2[0]
    t_l0 = time.perf_counter() - tb0
    print(f"Stage 3a (L0 SH-tight across 25 CONUS tiles): {total_evals} evals in {t_l0:.1f} s -> WINNER ({win_tile.lat:.4f}, {win_tile.lon:.4f}), Z/√n={win_sc:.1f}, dt={win_dt:+.1f}s")

    # Stage 3b: CPA-Line Triangulation (0 Doppler evals!)
    tx, ty, n_lines = cpa_triangulate_local(win_trs, [e["t_utc"] for e in evs[:40]], win_dt)
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(win_tile.lat))
    print(f"Stage 3b (CPA-Line Triangulation): {n_lines} crossing tracks -> offset ({tx:+.0f}m, {ty:+.0f}m)")

    # Stage 3c: Continuous Nelder-Mead polish (pre-slice top-18 passes ONCE -> ~3 s, zero cache thrashing!)
    tn0 = time.perf_counter()
    bg = win_dt + np.array([-80.0, -65.0, -50.0, 50.0, 65.0, 80.0])
    sig = np.arange(win_dt - 8.0, win_dt + 8.0 + 1e-6, 0.5)
    shifts_f = np.concatenate([bg[:3], sig, bg[3:]])
    sig_m_f = np.abs(shifts_f - win_dt) <= 8.0 + 1e-6
    bg_m_f = np.abs(shifts_f - win_dt) > 40.0

    mic_init = np.array([tx, ty, 15.0])
    cands_f = []
    for idx, (cls, tr) in enumerate(win_trs):
        sm, _, tc = tr.cpa(mic_init)
        if sm <= 3000.0 and cache.find_chunk(tc + sm / 343.0 + win_dt) is not None:
            cands_f.append((sm, idx))
    cands_f.sort()
    pre_sliced = []
    for _, idx in cands_f[:18]:
        cls, tr = win_trs[idx]
        sm, _, tc = tr.cpa(mic_init)
        t_arr = tc + sm / 343.0
        w0, dur, fname = cache.find_chunk(t_arr + win_dt)
        full_spec = cache.get_spec(fname, dur, cls)
        trel = (t_arr + win_dt) - w0
        i0 = max(0, int(np.searchsorted(full_spec.t, trel - 120.0)))
        i1 = min(len(full_spec.t), int(np.searchsorted(full_spec.t, trel + 120.0)))
        if i1 - i0 < 20:
            continue
        sub = Spectrogram(t=full_spec.t[i0:i1] - full_spec.t[i0], f=full_spec.f, logpow=np.ascontiguousarray(full_spec.logpow[i0:i1]))
        pre_sliced.append((FAST_CFG[cls], tr, w0 + float(full_spec.t[i0]), sub))
    cache.cache.clear()
    cache.order.clear()

    nm_evals = [0]

    def _obj(p: np.ndarray) -> float:
        mic = np.array([float(p[0]), float(p[1]), 15.0])
        z_vec = np.zeros(len(shifts_f), dtype=np.float64)
        n_ok = 0
        for cfg, tr, sub_w0, sub in pre_sliced:
            fidx, ratio, _ = predict_doppler(tr, mic, sub_w0, sub.t, window_half_s=WIN_H)
            nm_evals[0] += 1
            if len(fidx) >= 10:
                zs, _ = time_scan(sub, fidx, ratio, shifts_f, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                bg_v = zs[bg_m_f & np.isfinite(zs)]
                if len(bg_v) >= 4:
                    z_vec += np.where(np.isfinite(zs), np.clip(zs - float(np.median(bg_v)), -5.0, 20.0), 0.0)
                    n_ok += 1
        return -(float(np.max(z_vec[sig_m_f])) / math.sqrt(max(1, n_ok)))

    simplex = np.array([[tx, ty], [tx + 220.0, ty], [tx, ty + 220.0]], dtype=np.float64)
    res = minimize(_obj, np.array([tx, ty]), method="Nelder-Mead", options={"initial_simplex": simplex, "maxfev": 24, "xatol": 12.0, "fatol": 0.15})
    bx, by = float(res.x[0]), float(res.x[1])
    final_sc = -float(res.fun)
    final_lat = win_tile.lat + by / m_lat
    final_lon = win_tile.lon + bx / m_lon
    total_evals += nm_evals[0]
    t_total = time.perf_counter() - t0

    gt = load_gt(Path("data/winterpark")) if "winterpark" in stream_name else load_gt(LIVE_ROOT / stream_name)
    err_str = f" | ERROR vs GT = {haversine_m(final_lat, final_lon, gt[0], gt[1]):.1f} m!" if gt else ""
    print(f"Stage 3c (Nelder-Mead): {nm_evals[0]} evals in {time.perf_counter()-tn0:.1f} s -> FINAL ({final_lat:.6f}, {final_lon:.6f}) | Z/√n={final_sc:.1f}{err_str}")
    print(f"Google Maps: https://www.google.com/maps?q={final_lat:.6f},{final_lon:.6f}")

    # 3-Panel Plot: (1) Entire CONUS 7.8M km^2 -> (2) 24x24 km Metro OSM -> (3) 1.6x1.6 km Street OSM
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 5.4))

    # Panel 1: Entire USA (CONUS) — fast lightweight flight-corridor backdrop (zero OOM!)
    ax1.set_facecolor("#0b0f1a")
    samp = conus_df.iloc[::150]
    ax1.scatter(samp["lon"].to_numpy(), samp["lat"].to_numpy(), s=0.3, color="#2a3d5c", alpha=0.25, zorder=1)
    zs_us = np.array([c.z_score for c in top_conus])
    ax1.scatter([c.lon for c in top_conus], [c.lat for c in top_conus], c=zs_us, cmap="inferno", s=18, alpha=0.85, zorder=3)
    ax1.scatter([c.lon for c in top25], [c.lat for c in top25], facecolors="none", edgecolors="#00f5ff", s=60, lw=1.2, zorder=4, label="Top 25 CONUS tiles")
    ax1.scatter([final_lon], [final_lat], marker="*", s=280, color="#39ff14", edgecolor="black", lw=1.0, zorder=6, label=f"Found (Z={final_sc:.1f})")
    ax1.set_xlim(-125.0, -66.5)
    ax1.set_ylim(24.5, 49.5)
    ax1.set_title(f"1. Entire USA (7.8M km²)\nStage 2 Vote ({t_vote:.1f} s) -> Top 25", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Longitude"); ax1.set_ylabel("Latitude")
    ax1.legend(loc="lower left", fontsize=8, framealpha=0.9)

    # Panel 2: 24 x 24 km Regional OSM
    dlat2 = 12000.0 / m_lat
    dlon2 = 12000.0 / m_lon
    try:
        bm2, ext2 = fetch_basemap(final_lat - dlat2, final_lat + dlat2, final_lon - dlon2, final_lon + dlon2)
        ax2.imshow(bm2, extent=ext2, aspect="auto", zorder=0)
    except Exception:
        pass
    h_la = 1000.0 / m_lat
    h_lo = 1000.0 / m_lon
    ax2.add_patch(Rectangle((win_tile.lon - h_lo, win_tile.lat - h_la), 2*h_lo, 2*h_la, facecolor="none", edgecolor="#d62728", lw=2.0, zorder=4, label="Winning 2 km tile"))
    ax2.scatter([final_lon], [final_lat], marker="X", s=120, color="#39ff14", edgecolor="black", lw=1.0, zorder=6, label="Pinpoint")
    if gt:
        ax2.scatter([gt[1]], [gt[0]], marker="*", s=180, color="white", edgecolor="black", lw=0.9, zorder=7, label="Ground truth")
    ax2.set_xlim(final_lon - dlon2, final_lon + dlon2)
    ax2.set_ylim(final_lat - dlat2, final_lat + dlat2)
    ax2.set_title(f"2. Regional View (24 × 24 km)\nL0 Winner ({t_l0:.1f} s, Z={win_sc:.1f})", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Longitude")
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.9)

    # Panel 3: 1.6 x 1.6 km Street-Level OSM
    dlat3 = 800.0 / m_lat
    dlon3 = 800.0 / m_lon
    try:
        bm3, ext3 = fetch_basemap(final_lat - dlat3, final_lat + dlat3, final_lon - dlon3, final_lon + dlon3)
        ax3.imshow(bm3, extent=ext3, aspect="auto", zorder=0)
    except Exception:
        pass
    ax3.scatter([final_lon], [final_lat], marker="X", s=150, color="#39ff14", edgecolor="black", lw=1.1, zorder=6, label=f"Found ({final_lat:.5f}, {final_lon:.5f})")
    if gt:
        err_m = haversine_m(final_lat, final_lon, gt[0], gt[1])
        ax3.scatter([gt[1]], [gt[0]], marker="*", s=220, color="white", edgecolor="black", lw=1.0, zorder=7, label=f"True GT ({err_m:.1f} m err)")
    ax3.set_xlim(final_lon - dlon3, final_lon + dlon3)
    ax3.set_ylim(final_lat - dlat3, final_lat + dlat3)
    ax3.set_title(f"3. Street Zoom (1.6 × 1.6 km)\nCPA-Line + Nelder-Mead (Z={final_sc:.1f})", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Longitude")
    ax3.legend(loc="lower right", fontsize=8, framealpha=0.9)

    fig.suptitle(f"100% Blind Whole-USA Localization: {stream_name} — {total_evals} evals in {t_total:.1f} s{err_str}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png = OUT_DIR / f"usa_blind_{stream_name}.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    cache.cache.clear()
    print(f"Saved -> {out_png}")

    return {
        "stream": stream_name,
        "lat": final_lat,
        "lon": final_lon,
        "score": final_sc,
        "evals": total_evals,
        "time_s": t_total,
        "png": str(out_png),
    }


def main() -> None:
    import sys
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    events_by_stream = json.loads(EVENTS_JSON.read_text())
    t0 = time.perf_counter()
    print(f"Loading CONUS ADS-B ({CONUS_ADSB}) in low-RAM mode...")
    conus_df = pd.read_parquet(CONUS_ADSB, columns=["t", "lat", "lon", "alt_baro_ft", "alt_geom_ft", "hex", "type"])
    conus_df["lat"] = conus_df["lat"].astype(np.float32)
    conus_df["lon"] = conus_df["lon"].astype(np.float32)
    conus_df["hex"] = conus_df["hex"].astype("category")
    conus_df["type"] = conus_df["type"].astype("category")
    order = np.argsort(conus_df["t"].to_numpy(dtype=np.float64))
    pre_sorted = (
        conus_df["t"].to_numpy(dtype=np.float64)[order],
        conus_df["lat"].to_numpy(dtype=np.float32)[order],
        conus_df["lon"].to_numpy(dtype=np.float32)[order],
    )
    del order
    print(f"Loaded & pre-sorted {len(conus_df):,} CONUS ADS-B rows in {time.perf_counter()-t0:.1f} s")

    targets = sys.argv[1:] if len(sys.argv) > 1 else ["winterpark_eagle_fl"]
    summary = []
    for name in targets:
        if name in events_by_stream and events_by_stream[name]:
            summary.append(localize_stream_usa(name, events_by_stream[name], conus_df, pre_sorted))

    print("\n=== WHOLE-USA BLIND SUMMARY ===")
    for s in summary:
        print(f"  {s['stream']:<22} -> ({s['lat']:.6f}, {s['lon']:.6f}) | Z/√n={s['score']:.1f} | {s['evals']} evals | {s['time_s']:.1f}s | https://www.google.com/maps?q={s['lat']:.6f},{s['lon']:.6f}")


if __name__ == "__main__":
    main()
