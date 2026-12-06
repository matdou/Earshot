"""Build and load a cached, stratified NYC benchmark (default: 45 passes = 15 prop, 15 rotor, 15 jet).

Each pass is cached once as 100 s of raw 8 kHz mono float32 audio + its ADS-B Track (t, xyz),
so spectrogram binning and detector ablations run in a few seconds on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.audio import FS, decode_audio
from ..core.tracks import Track, load_tracks

CAM_LAT = 40.876903
CAM_LON = -73.917781
MIC_XYZ = np.array([0.0, 0.0, 1.5])
STREAM_ID = "81zxtE82Eik"
AUDIO_PATH = Path("data/youtube/audio") / f"{STREAM_ID}.opus"
ADSB_PATHS = [
    Path("data/youtube/adsb/adsb_20251021_nyc.parquet"),
    Path("data/youtube/adsb/adsb_20251022_nyc.parquet"),
]
CLOCKS_CSV = Path("results/youtube_nyc20/clocks.csv")
PASSES_CSV = Path("results/youtube_nyc20/contrast_passes.csv")
CACHE_DIR = Path("v2/cache/nyc_all")
CLIP_HALF_S = 50.0


@dataclass(frozen=True)
class PassClip:
    clip_id: str
    cls: str
    aircraft_type: str
    hex: str
    hour: int
    slant_m: float
    alt_m: float
    clip_start_utc: float
    audio: np.ndarray
    track: Track


def _select_passes(n_per_class: int | None = None) -> list[tuple[str, int, str, float]]:
    """Select passes from 81zxtE82Eik: all true passes when n_per_class is None, else stratified per class."""
    df = pd.read_csv(PASSES_CSV)
    sub = df[(df["id"] == STREAM_ID) & (df["tag"] == "true")].copy()
    if n_per_class is None or n_per_class <= 0:
        sub = sub.sort_values(["hour", "t_video_s"])
        return [(str(r["cls"]), int(r["hour"]), str(r["hex"]), float(r["t_video_s"])) for _, r in sub.iterrows()]

    chosen: list[tuple[str, int, str, float]] = []
    for cls in ("prop", "rotor", "jet"):
        c = sub[sub["cls"] == cls].sort_values(["heard_contrast", "z_contrast"], ascending=[False, False])
        if len(c) <= n_per_class:
            pick = c
        else:
            idx = np.linspace(0, min(len(c) - 1, max(n_per_class * 2, len(c) // 2)), n_per_class, dtype=int)
            pick = c.iloc[np.unique(idx)]
        for _, row in pick.iterrows():
            chosen.append((cls, int(row["hour"]), str(row["hex"]), float(row["t_video_s"])))
    return chosen


def build_or_load_bench(n_per_class: int | None = None) -> list[PassClip]:
    """Build the cached NYC benchmark once (decoding each hour once), then load in <1 s."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    clocks = pd.read_csv(CLOCKS_CSV).set_index(["id", "hour"])
    selected = _select_passes(n_per_class=n_per_class)

    needed = [
        (cls, hour, hex_id, t_vid, CACHE_DIR / f"{cls}_{hex_id}_h{hour}_{int(round(t_vid))}.npz")
        for cls, hour, hex_id, t_vid in selected
    ]
    missing = [x for x in needed if not x[4].exists() and not x[4].with_suffix(".skip").exists()]
    if missing:
        t_min = float(clocks.loc[STREAM_ID, "start_unix"].min()) - 300.0
        t_max = float(clocks.loc[STREAM_ID, "start_unix"].max()) + 3900.0
        all_tracks = load_tracks(ADSB_PATHS, CAM_LAT, CAM_LON, t_min, t_max, radius_km=6.0)
        by_hex: dict[str, list[Track]] = {}
        for tr in all_tracks:
            by_hex.setdefault(tr.hex, []).append(tr)

        # Decode each needed hour once (fast: ~10 ffmpeg calls instead of 286)
        by_hour: dict[int, list[tuple[str, int, str, float, Path]]] = {}
        for item in missing:
            by_hour.setdefault(item[1], []).append(item)

        pad_s = 60.0
        n_cached = 0
        for hour, items in sorted(by_hour.items()):
            hour_start_utc = float(clocks.loc[(STREAM_ID, hour), "start_unix"])
            buf_offset = max(0.0, hour * 3600.0 - pad_s)
            buf_audio = decode_audio(AUDIO_PATH, offset_s=buf_offset, duration_s=3600.0 + 2 * pad_s, fs=FS)
            for cls, _, hex_id, t_vid, npz_path in items:
                t_cpa_approx_utc = hour_start_utc + (t_vid - hour * 3600.0)
                matches = by_hex.get(hex_id, [])
                if not matches:
                    npz_path.with_suffix(".skip").touch()
                    continue
                tr = min(matches, key=lambda s: abs(s.cpa(MIC_XYZ)[2] - t_cpa_approx_utc))
                slant_m, alt_m, t_cpa_utc = tr.cpa(MIC_XYZ)
                t_cpa_rec_utc = t_cpa_utc + slant_m / 343.0
                clip_start_utc = t_cpa_rec_utc - CLIP_HALF_S
                offset_in_file = hour * 3600.0 + (clip_start_utc - hour_start_utc)
                i0 = int(round((offset_in_file - buf_offset) * FS))
                i1 = i0 + int(round(2.0 * CLIP_HALF_S * FS))
                if i0 < 0 or i1 > len(buf_audio):
                    npz_path.with_suffix(".skip").touch()
                    continue
                audio = buf_audio[i0:i1]
                np.savez(
                    npz_path,
                    cls=cls, aircraft_type=tr.aircraft_type, hex=tr.hex, hour=hour,
                    slant_m=slant_m, alt_m=alt_m, clip_start_utc=clip_start_utc,
                    audio=audio, t=tr.t, xyz=tr.xyz,
                )
                n_cached += 1
        print(f"  Cached {n_cached} new clips across {len(by_hour)} hours -> {CACHE_DIR}", flush=True)

    clips: list[PassClip] = []
    for cls, hour, hex_id, t_vid, npz_path in needed:
        if not npz_path.exists():
            continue
        d = np.load(npz_path, allow_pickle=False)
        clips.append(PassClip(
            clip_id=npz_path.stem,
            cls=str(d["cls"]),
            aircraft_type=str(d["aircraft_type"]),
            hex=str(d["hex"]),
            hour=int(d["hour"]),
            slant_m=float(d["slant_m"]),
            alt_m=float(d["alt_m"]),
            clip_start_utc=float(d["clip_start_utc"]),
            audio=d["audio"],
            track=Track(str(d["hex"]), str(d["aircraft_type"]), d["t"], d["xyz"]),
        ))
    return clips
