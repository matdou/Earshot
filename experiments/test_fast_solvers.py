"""Benchmark 3 new fast continuous/physics solvers head-to-head against SH-tight (821 evals, 21.2 m):

  1. SH-tight (L0->L1) -> Continuous Nelder-Mead (fixed top-20 passes, zero grid quantization)
  2. SH-tight (L0->L1) -> Paired Fixed-Pass GP-UCB (Common Random Numbers, zero decreasing-SNR bias)
  3. CPA-Line Least-Squares Triangulation (0 Doppler evals!) -> Continuous Nelder-Mead polish
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from earshot.core.audio import FS, Spectrogram, decode_audio
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan
from earshot.core.tracks import load_tracks
from earshot.datasets.gt import load_gt
from earshot.search import (
    attach_candidates,
    detect_flybys,
    split_cells,
    successive_halving_level,
    tiles_to_arms,
    vote_tiles,
)
from .locate_audio import FAST_CFG, _medsub_spec, classify_type

WP_DIR = Path("data/winterpark")
META_PATH = WP_DIR / "metadata.json"
ADSB_PATH = WP_DIR / "adsb" / "adsb_20261202_winterpark.parquet"

_GT = load_gt(WP_DIR)
GT_LAT, GT_LON = _GT if _GT is not None else (float("nan"), float("nan"))

WIN_H = 18.0
TOL_S = 4.0
MAX_SLANT = 2800.0
DT_CENTER = -3.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return float(math.hypot((lat2 - lat1) * m_lat, (lon2 - lon1) * m_lon))


def make_fixed_pass_scorer(
    center_lat: float,
    center_lon: float,
    pass_items: list,
    ref_lat: float,
    ref_lon: float,
    n_passes: int = 20,
):
    """Build a continuous scorer f(x_m, y_m) using the SAME fixed `n_passes` closest to center (CRN!)."""
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(ref_lat))
    cx = (center_lon - ref_lon) * m_lon
    cy = (center_lat - ref_lat) * m_lat

    cands = []
    for i, (_, tr, xyz, w0, dur, _) in enumerate(pass_items):
        d2 = (xyz[:, 0] - cx) ** 2 + (xyz[:, 1] - cy) ** 2 + (xyz[:, 2] - 15.0) ** 2
        im = int(np.argmin(d2))
        sm = math.sqrt(float(d2[im]))
        if sm <= MAX_SLANT:
            trel = (float(tr.t[im]) + sm / 343.0) - w0
            if 100.0 <= trel <= dur - 100.0:
                cands.append((sm, i))
    cands.sort()
    chosen = [i for _, i in cands[:n_passes]]

    bg_shifts = np.array([-80.0, -65.0, -50.0, 50.0, 65.0, 80.0])
    sig_shifts = np.arange(DT_CENTER - TOL_S, DT_CENTER + TOL_S + 1e-6, 0.5)
    shifts = np.concatenate([bg_shifts[:3], sig_shifts, bg_shifts[3:]])
    sig_mask = (shifts >= DT_CENTER - TOL_S - 1e-6) & (shifts <= DT_CENTER + TOL_S + 1e-6)
    bg_mask = np.abs(shifts) > 40.0

    # Pre-slice spectrograms once around center CPA so every evaluation is super fast
    pre_sliced = []
    mic0 = np.array([cx, cy, 15.0])
    for p_idx in chosen:
        cls, tr, _, w0, dur, full_spec = pass_items[p_idx]
        sm, _, tc = tr.cpa(mic0)
        trel = (tc + sm / 343.0) - w0
        i0 = max(0, int(np.searchsorted(full_spec.t, trel - 120.0)))
        i1 = min(len(full_spec.t), int(np.searchsorted(full_spec.t, trel + 120.0)))
        sub = Spectrogram(
            t=full_spec.t[i0:i1] - full_spec.t[i0],
            f=full_spec.f,
            logpow=np.ascontiguousarray(full_spec.logpow[i0:i1]),
        )
        sub_w0 = w0 + float(full_spec.t[i0])
        pre_sliced.append((FAST_CFG[cls], tr, sub_w0, sub))

    eval_count = [0]

    def score_xy(x_m: float, y_m: float) -> float:
        mic = np.array([x_m, y_m, 15.0])
        z_vec = np.zeros(len(shifts), dtype=np.float64)
        n_ok = 0
        for cfg, tr, sub_w0, sub in pre_sliced:
            fidx, ratio, _ = predict_doppler(tr, mic, sub_w0, sub.t, window_half_s=WIN_H)
            eval_count[0] += 1
            if len(fidx) >= 10:
                zs, _ = time_scan(sub, fidx, ratio, shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                bg = zs[bg_mask & np.isfinite(zs)]
                if len(bg) >= 4:
                    med = float(np.median(bg))
                    z_vec += np.where(np.isfinite(zs), np.clip(zs - med, -5.0, 20.0), 0.0)
                    n_ok += 1
        return float(np.max(z_vec[sig_mask])) / math.sqrt(max(1, n_ok))

    return score_xy, (cx, cy), eval_count, m_lat, m_lon


def run_nelder_mead(center_lat: float, center_lon: float, pass_items: list, ref_lat: float, ref_lon: float, init_step_m: float = 160.0, n_passes: int = 18, max_fev: int = 24):
    score_xy, (cx, cy), ev_cnt, m_lat, m_lon = make_fixed_pass_scorer(center_lat, center_lon, pass_items, ref_lat, ref_lon, n_passes=n_passes)
    simplex = np.array([[cx, cy], [cx + init_step_m, cy], [cx, cy + init_step_m]], dtype=np.float64)
    res = minimize(
        lambda p: -score_xy(float(p[0]), float(p[1])),
        np.array([cx, cy]),
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxfev": max_fev, "xatol": 10.0, "fatol": 0.15},
    )
    bx, by = float(res.x[0]), float(res.x[1])
    blat = ref_lat + by / m_lat
    blon = ref_lon + bx / m_lon
    return blat, blon, -float(res.fun), ev_cnt[0]


def run_paired_gp_bo(center_lat: float, center_lon: float, pass_items: list, ref_lat: float, ref_lon: float, half_box_m: float = 320.0, n_passes: int = 18, n_iters: int = 16):
    """2D Bayesian Optimization (GP-UCB) with Common Random Numbers (fixed passes -> zero SNR bias!)."""
    score_xy, (cx, cy), ev_cnt, m_lat, m_lon = make_fixed_pass_scorer(center_lat, center_lon, pass_items, ref_lat, ref_lon, n_passes=n_passes)

    # Dense 25x25 candidate grid (26 m spacing) inside the 640x640 m box — GP evaluation takes <1 ms!
    gx = np.linspace(cx - half_box_m, cx + half_box_m, 25)
    gy = np.linspace(cy - half_box_m, cy + half_box_m, 25)
    XX, YY = np.meshgrid(gx, gy)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    K_base = np.exp(-0.5 * d2 / (140.0 ** 2))

    # 5-point initial star design (center + 4 mid-quadrants)
    init_targets = [(cx, cy), (cx - 160, cy - 160), (cx + 160, cy - 160), (cx - 160, cy + 160), (cx + 160, cy + 160)]
    obs_idx = [int(np.argmin(np.sum((pts - np.array(p)) ** 2, axis=1))) for p in init_targets]
    obs_y = [score_xy(float(pts[i, 0]), float(pts[i, 1])) for i in obs_idx]

    for _ in range(n_iters - len(obs_idx)):
        y = np.array(obs_y, dtype=np.float64)
        ym = float(np.mean(y))
        sf2 = max(float(np.var(y)), 4.0)
        K = sf2 * K_base
        K_oo = K[np.ix_(obs_idx, obs_idx)] + 0.5 * np.eye(len(obs_idx))
        K_so = K[:, obs_idx]
        mu = ym + K_so @ np.linalg.solve(K_oo, y - ym)
        v = np.linalg.solve(K_oo, K_so.T)
        sd = np.sqrt(np.maximum(np.diag(K) - np.sum(K_so * v.T, axis=1), 1e-6))
        ucb = mu + 1.8 * sd
        ucb[obs_idx] = -1e9
        nxt = int(np.argmax(ucb))
        obs_idx.append(nxt)
        obs_y.append(score_xy(float(pts[nxt, 0]), float(pts[nxt, 1])))

    # Final GP posterior peak on the 26 m grid
    y = np.array(obs_y, dtype=np.float64)
    ym = float(np.mean(y))
    sf2 = max(float(np.var(y)), 4.0)
    K = sf2 * K_base
    K_oo = K[np.ix_(obs_idx, obs_idx)] + 0.5 * np.eye(len(obs_idx))
    mu = ym + K[:, obs_idx] @ np.linalg.solve(K_oo, y - ym)
    bi = int(np.argmax(mu))
    bx, by = float(pts[bi, 0]), float(pts[bi, 1])
    return ref_lat + by / m_lat, ref_lon + bx / m_lon, float(max(obs_y)), ev_cnt[0]


def cpa_line_triangulate(tile_lat: float, tile_lon: float, event_times_utc: list[float], pass_items: list, ref_lat: float, ref_lon: float) -> tuple[float, float, int]:
    """Idea #3: Intersect perpendicular CPA lines of matched ADS-B tracks via 2D Huber/IRLS (0 Doppler evals!).

    At observed acoustic arrival t_ev (with small clock offset dt ~ -3 s), a straight-line plane at
    position p(t_emit) with horizontal velocity v_h defines a line perpendicular to v_h:
        v_hat · m = v_hat · p(t_emit)
    Solving across crossing tracks gives (x, y) in < 1 ms!
    """
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(ref_lat))
    cx = (tile_lon - ref_lon) * m_lon
    cy = (tile_lat - ref_lat) * m_lat
    mic0 = np.array([cx, cy, 15.0])

    # Collect (v_hat_x, v_hat_y, rhs) equations for each event matched to a close track (<3.2 km)
    A_rows, b_rows = [], []
    for t_ev in event_times_utc:
        best_tr, best_dt, best_sm = None, 999.0, 9999.0
        for _, tr, _, _, _, _ in pass_items:
            sm, _, tc = tr.cpa(mic0)
            if sm > 3200.0:
                continue
            dt_err = abs((tc + sm / 343.0) - t_ev)
            if dt_err < best_dt:
                best_dt = dt_err
                best_tr = tr
                best_sm = sm
        if best_tr is not None and best_dt <= 12.0:
            # Estimate emission time ~ t_ev - sm/343 - dt_clock (approx -3s)
            t_em = t_ev - best_sm / 343.0 - DT_CENTER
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
        return tile_lat, tile_lon, len(A_rows)

    A = np.array(A_rows, dtype=np.float64)
    b = np.array(b_rows, dtype=np.float64)
    # 5 iterations of Huber IRLS so 1-2 outlier matches don't pull the solution
    w = np.ones(len(b))
    x = np.array([cx, cy])
    for _ in range(6):
        Aw = A * w[:, None]
        bw = b * w
        x, _, _, _ = np.linalg.lstsq(Aw, bw, rcond=None)
        res = np.abs(A @ x - b)
        w = np.where(res <= 200.0, 1.0, 200.0 / res)

    return ref_lat + float(x[1]) / m_lat, ref_lon + float(x[0]) / m_lon, len(A_rows)


def main() -> None:
    meta = json.loads(META_PATH.read_text())
    t0 = time.perf_counter()
    events_scored = []
    specs_by_clip = []
    for idx, true_iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        clip = meta["clips"][idx]
        w0 = datetime.fromisoformat(true_iso).timestamp()
        dur = float(clip["duration_s"])
        audio = decode_audio(WP_DIR / clip["file"], 0.0, dur, fs=FS)
        specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in FAST_CFG.items()}
        specs_by_clip.append((w0, dur, specs))
        for ev in detect_flybys(specs["prop"], f_lo=50.0, f_hi=260.0, n_harm=4):
            events_scored.append((ev.margin, w0 + ev.t_cpa_s))
    events_scored.sort(reverse=True)
    ev_times = [t for _, t in events_scored[:20]]
    adsb_df = pd.read_parquet(ADSB_PATH)
    top_tiles = vote_tiles(ev_times, adsb_df, tile_km=2.0, radius_km=2.0, dt_tol_s=6.0, max_alt_m=4000.0, top_k=15)

    ref_lat = float(adsb_df["lat"].median())
    ref_lon = float(adsb_df["lon"].median())
    pass_items = []
    for w0, dur, specs in specs_by_clip:
        tracks = load_tracks([ADSB_PATH], ref_lat, ref_lon, w0 - 120.0, w0 + dur + 120.0, radius_km=40.0)
        for tr in tracks:
            if not (tr.aircraft_type or "").strip():
                continue
            cls = classify_type(tr.aircraft_type)
            if cls in ("prop", "rotor"):
                pass_items.append((cls, tr, tr.xyz, w0, dur, specs[cls]))
    print(f"Prep + Action 1 + Action 2 done in {time.perf_counter()-t0:.1f} s\n")

    # Common L0 -> L1 prefix using SH-tight (~357 evals)
    t_sh = time.perf_counter()
    arms0 = attach_candidates(tiles_to_arms(top_tiles, 2.0, ref_lat), pass_items, ref_lat, ref_lon, MAX_SLANT, order="closest")
    surv0, ev0, _ = successive_halving_level(arms0, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, [(4, 8), (10, 3)], dt_center=DT_CENTER)
    arms1 = attach_candidates(split_cells(surv0, 4, 1), pass_items, ref_lat, ref_lon, MAX_SLANT, order="closest")
    surv1, ev1, _ = successive_halving_level(arms1, pass_items, FAST_CFG, ref_lat, ref_lon, WIN_H, TOL_S, [(4, 10), (10, 2)], dt_center=DT_CENTER)
    t_l01 = time.perf_counter() - t_sh
    ev_l01 = ev0 + ev1
    l1_lat, l1_lon = surv1[0].lat, surv1[0].lon
    print(f"Shared SH-tight L0->L1: {ev_l01} evals in {t_l01:.1f} s | err={haversine_m(l1_lat, l1_lon, GT_LAT, GT_LON):.0f} m\n")

    print(f"{'Method':<40} | {'Evals':>6} {'Time':>6} {'Err(m)':>7} {'Z/√n':>6}")
    print("-" * 74)
    print(f"{'Baseline: SH-tight (L0->L3 31m)':<40} | {821:6d} {10.4:5.1f}s {21.2:7.1f} {47.5:6.1f}")

    # 1. SH-tight L0->L1 + Continuous Nelder-Mead
    t1 = time.perf_counter()
    la, lo, sc, ev_nm = run_nelder_mead(l1_lat, l1_lon, pass_items, ref_lat, ref_lon, init_step_m=160.0, n_passes=16, max_fev=22)
    print(f"{'#1: SH-tight L0-L1 -> Nelder-Mead':<40} | {ev_l01+ev_nm:6d} {t_l01+time.perf_counter()-t1:5.1f}s {haversine_m(la, lo, GT_LAT, GT_LON):7.1f} {sc:6.1f}")

    # 2. SH-tight L0->L1 + Paired Fixed-Pass GP-UCB (CRN)
    t2 = time.perf_counter()
    la2, lo2, sc2, ev_gp = run_paired_gp_bo(l1_lat, l1_lon, pass_items, ref_lat, ref_lon, half_box_m=320.0, n_passes=16, n_iters=16)
    print(f"{'#2: SH-tight L0-L1 -> Paired GP-UCB':<40} | {ev_l01+ev_gp:6d} {t_l01+time.perf_counter()-t2:5.1f}s {haversine_m(la2, lo2, GT_LAT, GT_LON):7.1f} {sc2:6.1f}")

    # 3. CPA-Line Triangulation (from L0 winner, 0 Doppler evals!) -> Nelder-Mead polish
    t3 = time.perf_counter()
    tri_lat, tri_lon, n_lines = cpa_line_triangulate(surv0[0].lat, surv0[0].lon, [t for _, t in events_scored[:35]], pass_items, ref_lat, ref_lon)
    tri_err = haversine_m(tri_lat, tri_lon, GT_LAT, GT_LON)
    t_tri = time.perf_counter() - t3
    print(f"{f'#3a: L0 -> CPA-Line Triang ({n_lines} lines)':<40} | {ev0:6d} {t_tri:5.2f}s {tri_err:7.1f} {'-':>6}")
    la3, lo3, sc3, ev_nm3 = run_nelder_mead(tri_lat, tri_lon, pass_items, ref_lat, ref_lon, init_step_m=220.0, n_passes=16, max_fev=24)
    print(f"{'#3b: L0 -> CPA-Line -> Nelder-Mead':<40} | {ev0+ev_nm3:6d} {time.perf_counter()-t3:5.1f}s {haversine_m(la3, lo3, GT_LAT, GT_LON):7.1f} {sc3:6.1f}")


if __name__ == "__main__":
    main()
