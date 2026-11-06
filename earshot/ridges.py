"""Tonal ridge extraction: whitened STFT, log-frequency harmonic stacking, Viterbi tracking."""
from __future__ import annotations

import numpy as np
from scipy import signal


def spectrogram(x, fs, win_s=0.75, hop_s=0.25):
    nper = int(2 ** np.round(np.log2(win_s * fs)))
    hop = int(hop_s * fs)
    f, t, Z = signal.stft(x, fs, window="hann", nperseg=nper, noverlap=nper - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    return f, t, P


def whiten(P, axis_time=1, ref=None):
    """Divide each frequency band by its median power (over time, or over a reference
    noise spectrogram), then by a local spectral median so broadband rumble is removed."""
    med_t = np.median(P if ref is None else ref, axis=axis_time, keepdims=True) + 1e-20
    W = P / med_t
    # remove broadband transients: normalise each frame by its median across 31 neighbouring bins
    from scipy.ndimage import median_filter
    loc = median_filter(W, size=(31, 1), mode="nearest") + 1e-12
    return W / loc


def to_logf(f, W, fmin=40.0, fmax=2000.0, bins_per_octave=96):
    """Resample a spectrogram on a log-frequency axis (cents grid)."""
    n_oct = np.log2(fmax / fmin)
    lf = fmin * 2 ** (np.arange(int(n_oct * bins_per_octave)) / bins_per_octave)
    out = np.empty((len(lf), W.shape[1]))
    for j in range(W.shape[1]):
        out[:, j] = np.interp(lf, f, W[:, j])
    return lf, out


def harmonic_stack(lf, L, harmonics=(1, 2, 3, 4), bins_per_octave=96):
    """Sum log-frequency spectrogram copies shifted by log2(n): an enhanced map indexed by the
    candidate fundamental. Uses log of whitened power so one loud harmonic does not dominate."""
    G = np.zeros_like(L)
    lg = np.log(np.maximum(L, 1e-3))
    for n in harmonics:
        s = int(round(np.log2(n) * bins_per_octave))
        if s == 0:
            G += lg
        else:
            G[:-s] += lg[s:]
            G[-s:] += np.log(1e-3)
    return G / len(harmonics)


def viterbi_ridge(S, max_jump):
    """Best path through score map S (freq x time) with |delta bin| <= max_jump per frame."""
    nf, nt = S.shape
    acc = S[:, 0].copy()
    back = np.zeros((nf, nt), dtype=np.int32)
    offs = np.arange(-max_jump, max_jump + 1)
    for j in range(1, nt):
        cand = np.full((len(offs), nf), -np.inf)
        for k, o in enumerate(offs):
            if o >= 0:
                cand[k, o:] = acc[: nf - o] if o > 0 else acc
            else:
                cand[k, :o] = acc[-o:]
        # small penalty on jumps to prefer smooth ridges
        cand -= 0.05 * np.abs(offs)[:, None]
        k = np.argmax(cand, 0)
        back[:, j] = np.arange(nf) - offs[k]
        acc = cand[k, np.arange(nf)] + S[:, j]
    path = np.zeros(nt, dtype=np.int32)
    path[-1] = int(np.argmax(acc))
    for j in range(nt - 1, 0, -1):
        path[j - 1] = back[path[j], j]
    return path, float(acc.max())


def refine_peak(lf, L, path):
    """Parabolic interpolation in log-frequency around the ridge bins."""
    out = np.empty(len(path))
    for j, i in enumerate(path):
        if 0 < i < len(lf) - 1:
            a, b, c = np.log(np.maximum(L[i - 1:i + 2, j], 1e-12))
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if den < 0 else 0.0
            d = float(np.clip(d, -0.5, 0.5))
        else:
            d = 0.0
        out[j] = np.log(lf[i]) + d * (np.log(lf[1]) - np.log(lf[0]))
    return out


def flyby_logf(t, a, v, d, t0, c=343.0):
    """Constant-velocity straight flyby, ignoring retarded-time shift of t0 (fine for fitting shape)."""
    s = v * (t - t0)
    return a - np.log1p(-(v / c) * (-s) / np.sqrt(d * d + s * s))
