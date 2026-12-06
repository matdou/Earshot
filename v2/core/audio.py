"""Step 1: Decode audio and compute a log-power spectrogram."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
from scipy import signal

FS = 8000      # Hz (covers up to 4 kHz: props, helicopters, and jet tones)
NPERSEG = 2048 # ~3.9 Hz frequency resolution
HOP = 1024     # 0.128 s frame step


@dataclass(frozen=True)
class Spectrogram:
    t: np.ndarray      # frame times in seconds from slice start, shape (n_t,)
    f: np.ndarray      # frequency bins in Hz, shape (n_f,)
    logpow: np.ndarray # log power spectrogram, shape (n_t, n_f), time-major float32

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])

    @property
    def df(self) -> float:
        return float(self.f[1] - self.f[0])


def decode_audio(path: str | Path, offset_s: float = 0.0, duration_s: float = 3600.0, fs: int = FS) -> np.ndarray:
    """Decode a slice of any audio file (opus, wav, mp4, ...) to mono float32 via ffmpeg."""
    cmd = [
        "ffmpeg", "-loglevel", "error",
        "-ss", str(offset_s), "-t", str(duration_s),
        "-i", str(path),
        "-ac", "1", "-ar", str(fs), "-f", "f32le", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def make_spectrogram(
    audio: np.ndarray,
    fs: int = FS,
    nperseg: int = NPERSEG,
    hop: int = HOP,
    nfft: int | None = None,
) -> Spectrogram:
    """Compute a time-major log-power spectrogram S[t, f]."""
    f, t, pxx = signal.spectrogram(
        audio, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg - hop, nfft=nfft, mode="psd",
    )
    logpow = np.log(np.maximum(pxx.T, 1e-12)).astype(np.float32)
    return Spectrogram(t=t.astype(np.float64), f=f.astype(np.float64), logpow=np.ascontiguousarray(logpow))
