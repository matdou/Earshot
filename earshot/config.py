"""Tunable parameters of the spectrogram (earshot.audio) and of the ADS-B track loading (earshot.adsb).

Defaults marked [dopplertrack] are borrowed from mjshiggins/dopplertrack (MIT).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AudioConfig:
    target_fs: int = 2000  # Hz after decimation; tones of interest are below ~450 Hz
    win_s: float = 2.048  # STFT window (~0.5 Hz resolution)
    hop_s: float = 0.5
    fmin: float = 40.0  # [dopplertrack] whitened band 40-450 Hz
    fmax: float = 450.0
    channel: str = "mean"  # "mean", "left", "right"


@dataclass
class AdsbConfig:
    max_alt_ft: float = 15000.0
    max_gap_s: float = 20.0
    drop_jets: bool = True  # [dopplertrack] drops known jets; we use a type list (adsb.engine_class)

