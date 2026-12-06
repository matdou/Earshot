"""Step 2: Load archived ADS-B tracks into local East-North-Up (metres) coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

M_PER_DEG_LAT = 111_320.0
FT_TO_M = 0.3048


@dataclass(frozen=True)
class Track:
    hex: str
    aircraft_type: str
    t: np.ndarray   # Unix timestamps (s), shape (n,)
    xyz: np.ndarray # local East, North, Up (m relative to mic), shape (n, 3)

    def cpa(self, mic_xyz: np.ndarray) -> tuple[float, float, float]:
        """Return (min_slant_m, alt_m, t_cpa_unix) at closest point of approach."""
        d = np.linalg.norm(self.xyz - mic_xyz, axis=1)
        k = int(np.argmin(d))
        return float(d[k]), float(self.xyz[k, 2]), float(self.t[k])


def load_tracks(
    parquet_paths: str | Path | list[str | Path],
    ref_lat: float,
    ref_lon: float,
    t_start: float,
    t_end: float,
    radius_km: float = 8.0,
    ground_m: float = 0.0,
    max_gap_s: float = 30.0,
) -> list[Track]:
    """Read ADS-B positions from one or more daily parquets in a box/time window, split into Track passes."""
    paths = [parquet_paths] if isinstance(parquet_paths, (str, Path)) else list(parquet_paths)
    dlat = radius_km / 111.32
    dlon = radius_km / (111.32 * np.cos(np.radians(ref_lat)))
    filters = [
        ("t", ">=", t_start),
        ("t", "<=", t_end),
        ("lat", ">=", ref_lat - dlat),
        ("lat", "<=", ref_lat + dlat),
        ("lon", ">=", ref_lon - dlon),
        ("lon", "<=", ref_lon + dlon),
    ]
    cols = ["hex", "type", "t", "lat", "lon", "alt_geom_ft", "alt_baro_ft"]
    frames = [pq.read_table(str(p), columns=cols, filters=filters).to_pandas() for p in paths if Path(p).exists()]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        return []

    df["alt_ft"] = df["alt_geom_ft"].fillna(df["alt_baro_ft"])
    df = df.dropna(subset=["t", "lat", "lon", "alt_ft"]).sort_values(["hex", "t"])
    df = df.drop_duplicates(subset=["hex", "t"])

    cos_lat = np.cos(np.radians(ref_lat))
    tracks: list[Track] = []
    for hex_id, grp in df.groupby("hex", observed=True):
        t = grp["t"].to_numpy(dtype=np.float64)
        if len(t) < 5:
            continue
        x = (grp["lon"].to_numpy(dtype=np.float64) - ref_lon) * M_PER_DEG_LAT * cos_lat
        y = (grp["lat"].to_numpy(dtype=np.float64) - ref_lat) * M_PER_DEG_LAT
        z = np.maximum(grp["alt_ft"].to_numpy(dtype=np.float64) * FT_TO_M - ground_m, 10.0)
        xyz = np.column_stack([x, y, z])
        typ = str(grp["type"].dropna().iloc[0]) if grp["type"].notna().any() else "UNK"

        # Split whenever there is a gap > max_gap_s (separate passes by the same aircraft)
        splits = np.where(np.diff(t) > max_gap_s)[0] + 1
        for idx in np.split(np.arange(len(t)), splits):
            if len(idx) >= 5:
                tracks.append(Track(hex=str(hex_id), aircraft_type=typ, t=t[idx], xyz=xyz[idx]))
    return tracks
