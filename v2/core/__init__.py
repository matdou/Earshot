"""Earshot v2 core library — pure, general Doppler acoustic detection & scoring."""
from .audio import FS, HOP, NPERSEG, Spectrogram, decode_audio, make_spectrogram
from .doppler import SOUND_SPEED, predict_doppler
from .score import log_f0_grid, time_scan
from .tracks import Track, load_tracks

__all__ = [
    "FS", "HOP", "NPERSEG", "SOUND_SPEED",
    "Spectrogram", "Track",
    "decode_audio", "make_spectrogram",
    "load_tracks", "predict_doppler",
    "log_f0_grid", "time_scan",
]
