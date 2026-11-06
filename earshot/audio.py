"""Stage 1: decode any audio/video with ffmpeg, compute a whitened high-resolution spectrogram."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np
from scipy import signal

from .config import AudioConfig


def decode(path: str, fs: int, channel: str = "mean") -> np.ndarray:
    """Decode to float32 mono at fs (ffmpeg's resampler includes the anti-alias filter)."""
    pan = {"mean": [], "left": ["-af", "pan=mono|c0=c0"], "right": ["-af", "pan=mono|c0=c1"]}[channel]
    cmd = ["ffmpeg", "-loglevel", "error", "-i", path, *pan, "-ac", "1", "-ar", str(fs), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


@dataclass
class Spectrogram:
    f: np.ndarray  # Hz
    t: np.ndarray  # s from first sample (frame centres)
    P: np.ndarray  # raw power (freq x time)
    W: np.ndarray  # whitened power: P / per-bin median over time

    def save(self, path):
        np.savez_compressed(path, f=self.f, t=self.t, P=self.P.astype(np.float32), W=self.W.astype(np.float32))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["f"], d["t"], d["P"], d["W"])

    def band(self, f0, f1):
        m = (self.f >= f0) & (self.f <= f1)
        return self.f[m], self.W[m]

    def window(self, t0, t1, f0, f1):
        mt = (self.t >= t0) & (self.t <= t1)
        mf = (self.f >= f0) & (self.f <= f1)
        return self.f[mf], self.t[mt], self.W[np.ix_(mf, mt)]


def spectrogram(x: np.ndarray, cfg: AudioConfig) -> Spectrogram:
    fs = cfg.target_fs
    nper = int(round(cfg.win_s * fs))
    hop = int(round(cfg.hop_s * fs))
    f, t, Z = signal.stft(x, fs, window="hann", nperseg=nper, noverlap=nper - hop, boundary=None, padded=False)
    m = (f >= cfg.fmin) & (f <= cfg.fmax)
    P = (np.abs(Z[m]) ** 2).astype(np.float32)
    med = np.median(P, axis=1, keepdims=True) + 1e-20
    return Spectrogram(f[m], t, P, P / med)


def from_file(path: str, cfg: AudioConfig = AudioConfig()) -> Spectrogram:
    return spectrogram(decode(path, cfg.target_fs, cfg.channel), cfg)
