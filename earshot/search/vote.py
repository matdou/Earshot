"""Action 2: Sparse tile voting (blind flyby timestamps + ADS-B -> candidate 2 km tiles).

For each detected flyby timestamp t_i (UTC), paints a `radius_km` footprint around every
airborne low-altitude aircraft onto a sparse `tile_km` grid, counts unique event hits per
tile, and normalizes against each tile's background traffic occupancy rate p_tile via a
binomial z-score so busy airport approaches don't win by sheer traffic volume.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd


@dataclass
class TileCandidate:
    ix: int
    iy: int
    lat: float
    lon: float
    hits: int
    expected: float
    z_score: float


def _tiles_hit_at_time(
    t_arr: np.ndarray,
    lat_arr: np.ndarray,
    lon_arr: np.ndarray,
    t_query: float,
    dt_tol_s: float,
    dlat_tile: float,
    dlon_tile: float,
    r_lat: int,
    r_lon: int,
) -> set[tuple[int, int]]:
    """Return unique (ix, iy) tiles within radius of any aircraft in [t_query - dt_tol_s, t_query + dt_tol_s]."""
    i0 = int(np.searchsorted(t_arr, t_query - dt_tol_s, side="left"))
    i1 = int(np.searchsorted(t_arr, t_query + dt_tol_s, side="right"))
    if i1 <= i0:
        return set()
    # Deduplicate to unique aircraft tile centers first (super fast)
    iy0 = np.floor(lat_arr[i0:i1] / dlat_tile).astype(np.int64)
    ix0 = np.floor(lon_arr[i0:i1] / dlon_tile).astype(np.int64)
    centers = set(zip(ix0.tolist(), iy0.tolist()))
    hit: set[tuple[int, int]] = set()
    r2 = max(r_lat, r_lon) ** 2 + 0.25
    for cx, cy in centers:
        for dx in range(-r_lon, r_lon + 1):
            for dy in range(-r_lat, r_lat + 1):
                if dx * dx + dy * dy <= r2:
                    hit.add((cx + dx, cy + dy))
    return hit


def vote_tiles(
    event_times_utc: list[float],
    adsb_df: pd.DataFrame | None = None,
    tile_km: float = 2.0,
    radius_km: float = 3.0,
    dt_tol_s: float = 12.0,
    max_alt_m: float = 4000.0,
    n_bg_samples: int = 120,
    top_k: int | None = 20,
    pre_sorted: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[TileCandidate]:
    """Rank sparse `tile_km` tiles by time-of-day-matched binomial z-score over `event_times_utc`."""
    if not event_times_utc:
        return []

    if pre_sorted is not None:
        t_arr, lat_arr, lon_arr = pre_sorted
        if len(t_arr) == 0:
            return []
    else:
        if adsb_df is None or adsb_df.empty:
            return []
        df = adsb_df
        if "alt_m" in df.columns:
            df = df[df["alt_m"] <= max_alt_m]
        elif "alt_baro_ft" in df.columns:
            df = df[df["alt_baro_ft"] * 0.3048 <= max_alt_m]
        elif "alt_baro" in df.columns:
            df = df[df["alt_baro"] * 0.3048 <= max_alt_m]
        if df.empty:
            return []
        order = np.argsort(df["t"].to_numpy(dtype=np.float64))
        t_arr = df["t"].to_numpy(dtype=np.float64)[order]
        lat_arr = df["lat"].to_numpy(dtype=np.float32)[order]
        lon_arr = df["lon"].to_numpy(dtype=np.float32)[order]

    ref_lat = float(np.median(lat_arr[::max(1, len(lat_arr) // 10000)]))
    dlat_tile = (tile_km * 1000.0) / 111132.0
    dlon_tile = (tile_km * 1000.0) / (111320.0 * math.cos(math.radians(ref_lat)))
    r_lat = max(1, int(round(radius_km / tile_km)))
    r_lon = r_lat

    # 1. Count unique event hits per tile
    hits: dict[tuple[int, int], int] = {}
    for t_ev in event_times_utc:
        for tile in _tiles_hit_at_time(t_arr, lat_arr, lon_arr, t_ev, dt_tol_s, dlat_tile, dlon_tile, r_lat, r_lon):
            hits[tile] = hits.get(tile, 0) + 1

    if not hits:
        return []

    # 2. Estimate time-of-day-matched background occupancy p_tile right around each event (+-3, 6, 9 min)
    bg_offsets = (-540.0, -360.0, -180.0, 180.0, 360.0, 540.0)
    bg_times = [t_ev + off for t_ev in event_times_utc for off in bg_offsets]
    n_bg = len(bg_times)
    bg_hits: dict[tuple[int, int], int] = {}
    for t_bg in bg_times:
        for tile in _tiles_hit_at_time(t_arr, lat_arr, lon_arr, t_bg, dt_tol_s, dlat_tile, dlon_tile, r_lat, r_lon):
            if tile in hits:
                bg_hits[tile] = bg_hits.get(tile, 0) + 1

    # 3. Binomial z-score: (hits - K * p) / sqrt(K * p * (1 - p) + 0.5)
    k_ev = len(event_times_utc)
    cands: list[TileCandidate] = []
    for (ix, iy), h in hits.items():
        p = (bg_hits.get((ix, iy), 0) + 0.5) / (n_bg + 1.0)
        exp_h = k_ev * p
        z = (h - exp_h) / math.sqrt(k_ev * p * (1.0 - p) + 0.5)
        cands.append(
            TileCandidate(
                ix=ix,
                iy=iy,
                lat=(iy + 0.5) * dlat_tile,
                lon=(ix + 0.5) * dlon_tile,
                hits=h,
                expected=exp_h,
                z_score=z,
            )
        )
    cands.sort(key=lambda c: c.z_score, reverse=True)
    return cands if top_k is None else cands[:top_k]
