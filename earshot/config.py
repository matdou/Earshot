"""All tunable parameters, one dataclass per pipeline stage.

Defaults marked [dopplertrack] are borrowed from mjshiggins/dopplertrack (MIT) as working
assumptions to get each stage running; they are hard margins today and meant to be replaced by
probabilistic terms (see docs/plan.md, ideas 2, 7, 8).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AudioConfig:
    target_fs: int = 2000  # Hz after decimation; tones of interest are below ~450 Hz
    win_s: float = 2.048  # STFT window (~0.5 Hz resolution)
    hop_s: float = 0.5
    fmin: float = 40.0  # [dopplertrack] whitened band 40-450 Hz
    fmax: float = 450.0
    channel: str = "mean"  # "mean", "left", "right"


@dataclass
class DetectConfig:
    band: tuple = (60.0, 300.0)  # [dopplertrack] detection band
    window_s: float = 110.0  # sliding window for straight-pass fits ([dopplertrack] used ~110 s)
    step_s: float = 20.0
    v_grid: tuple = (40.0, 140.0, 10.0)  # m/s: min, max, step
    d_grid: tuple = (500.0, 8000.0)  # m, log-spaced
    n_d: int = 24
    harmonics: tuple = (1, 2)
    top: int = 12
    min_sep_s: float = 60.0


@dataclass
class AdsbConfig:
    max_alt_ft: float = 15000.0
    max_gap_s: float = 20.0
    drop_jets: bool = True  # [dopplertrack] drops known jets; we use a type list (adsb.engine_class)


@dataclass
class GateConfig:
    """Hard margins (to be replaced by likelihood terms)."""
    v_tol: float = 0.25  # fractional speed tolerance vs the straight-pass fit
    d_tol: float = 0.35  # fractional slant-distance tolerance
    dt_tol_s: float = 6.0  # [dopplertrack] +-6 s on the inter-event offset
    f0_tol: float = 0.05  # [dopplertrack] +-5 % on f0 consistency
    silence_km: float = 6.0  # [dopplertrack] no other prop flight within 6 km between events
    r_max_m: float = 9000.0


@dataclass
class ScoreConfig:
    kind: str = "brightness"  # "brightness" ([dopplertrack] default) or "llr" (earshot.search)
    curve_halfwidth_hz: float = 0.6
    shift_s: tuple = (-4.0, 4.0, 0.5)  # time shifts absorbing measurement error
    f0_scale: tuple = (0.97, 1.03, 0.0025)


@dataclass
class SearchConfig:
    lattice_m: tuple = (1000.0, 200.0, 50.0)  # [dopplertrack] 1 km -> 200 m -> 50 m
    top_pairs: int = 200


@dataclass
class RunConfig:
    """Everything that defines one localization run: recording, day, region."""
    audio_path: str = ""
    day: str = ""  # YYYY-MM-DD (UTC day of the ADS-B archive)
    bbox: tuple = (24.0, 50.0, -125.0, -66.0)  # lat_min, lat_max, lon_min, lon_max
    start_utc: float | None = None  # unix time of first sample if known
    audio: AudioConfig = field(default_factory=AudioConfig)
    detect: DetectConfig = field(default_factory=DetectConfig)
    adsb: AdsbConfig = field(default_factory=AdsbConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
