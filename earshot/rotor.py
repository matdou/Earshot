"""Helicopter and broadband tests at a predicted pass time (the tonal test of earshot.locate is built for
propeller tones and misses most helicopters).

Features are computed once per audio piece (`features`, 8 kHz mono) on a 0.5 s grid:
  band_db  level (dB) in BANDS, 0.5 s frames
  mod_db   blade-passage modulation: spectrum of the envelope of the MOD_BAND band in 4 s windows (hop 0.5 s), averaged
           over MOD_AVG windows; peak in MOD_F (main-rotor blade passage, 2-5 blades x 290-530 rpm = 10-30 Hz) over the
           median of the envelope spectrum in MOD_REF (dB). Broadband noise has a flat envelope spectrum (about 6-7 dB
           for this peak / median), a rotor adds a line at the blade-passage rate.
  mod_f    frequency (Hz) of that peak

Tests of one predicted pass (heard closest approach at `th`, seconds into the piece):
  excess(x, th)  max of the series within +-w of th minus its median 60-300 s away on both sides (local background).
The same functions are evaluated at wrong clocks to measure how often they fire by chance.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

HOP = 0.5
BANDS = ((50.0, 200.0), (200.0, 1000.0), (1000.0, 3500.0))
MOD_BAND = (300.0, 3000.0)
MOD_FS = 200.0
MOD_WIN = 4.0
MOD_F = (9.0, 32.0)
MOD_REF = (4.0, 64.0)
MOD_AVG = 5


def band_levels(x, fs, bands=BANDS, hop=HOP):
    n = int(hop * fs)
    frames = len(x) // n
    out = []
    for lo, hi in bands:
        y = sosfiltfilt(butter(4, (lo, min(hi, 0.45 * fs)), btype="band", fs=fs, output="sos"), x)
        out.append(10 * np.log10((y[: frames * n].reshape(frames, n) ** 2).mean(1) + 1e-12))
    return np.array(out, np.float32)


def modulation(x, fs, band=MOD_BAND, hop=HOP, win=MOD_WIN, avg=MOD_AVG, f_line=MOD_F, f_ref=MOD_REF):
    """(mod_db, mod_f) on the 0.5 s grid of band_levels (frame i centred at (i + 0.5) * hop)."""
    y = sosfiltfilt(butter(4, band, btype="band", fs=fs, output="sos"), x)
    env = sosfiltfilt(butter(4, 0.4 * MOD_FS, btype="low", fs=fs, output="sos"), np.abs(y))
    q = int(fs // MOD_FS)
    env = env[::q]
    efs = fs / q
    nw, nh = int(win * efs), int(hop * efs)
    frames = int(len(x) // int(hop * fs))
    # window centred on each 0.5 s frame
    pad = np.pad(env, (nw // 2, nw))
    idx = (np.arange(frames) * nh + nh // 2)[:, None] + np.arange(nw)[None, :]
    seg = pad[idx]
    seg = seg - seg.mean(1, keepdims=True)
    nfft = 4 * nw
    S = np.abs(np.fft.rfft(seg * np.hanning(nw), nfft, axis=1)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / efs)
    if avg > 1:
        S = uniform_filter1d(S, avg, axis=0, mode="nearest")
    line = (f >= f_line[0]) & (f <= f_line[1])
    ref = (f >= f_ref[0]) & (f <= f_ref[1])
    j = np.argmax(S[:, line], axis=1)
    peak = S[:, line][np.arange(frames), j]
    med = np.median(S[:, ref], axis=1)
    return (10 * np.log10(peak / np.maximum(med, 1e-30))).astype(np.float32), f[line][j].astype(np.float32)


def features(x, fs):
    md, mf = modulation(x, fs)
    return dict(band_db=band_levels(x, fs), mod_db=md, mod_f=mf, hop=np.float32(HOP))


def excess(series, th, w=20.0, near=60.0, far=300.0, hop=HOP, smooth_s=4.0):
    """Peak of `series` (smoothed over smooth_s) within +-w s of th, minus the median at near..far s on both sides.
    th may be an array; NaN where the window is not inside the series."""
    s = uniform_filter1d(np.asarray(series, float), max(1, int(smooth_s / hop)), mode="nearest") if smooth_s else np.asarray(series, float)
    t = (np.arange(len(s)) + 0.5) * hop
    th = np.atleast_1d(np.asarray(th, float))
    out = np.full(len(th), np.nan)
    for k, c in enumerate(th):
        if not (t[0] <= c <= t[-1]):
            continue
        i0, i1 = np.searchsorted(t, [c - w, c + w])
        b0, b1, b2, b3 = np.searchsorted(t, [c - far, c - near, c + near, c + far])
        base = np.concatenate([s[b0:b1], s[b2:b3]])
        if i1 <= i0 or len(base) < 60:
            continue
        out[k] = s[i0:i1].max() - np.median(base)
    return out
