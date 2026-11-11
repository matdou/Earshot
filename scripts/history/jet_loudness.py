"""Do jets leave a usable loudness signature? Broadband level vs predicted closest approach.

At a microphone position and start time: compute the broadband level envelope (band-limited RMS in
dB, smoothed), detect peaks, and test whether peaks line up with the predicted heard closest
approach of each jet passing within R. Control: the same test with the predictions shifted by random
offsets (how often a peak lands near a random time).

Usage: python scripts/history/jet_loudness.py AUDIO DAY.parquet LAT LON ELEV START_UNIX [--band 300 3000]
"""
import argparse
import os
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.audio import decode  # noqa: E402
from earshot.score import predict_curve  # noqa: E402


def envelope(x, fs, band, hop=0.5, smooth_s=6.0):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, band, btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)
    n = int(hop * fs)
    frames = len(y) // n
    p = (y[: frames * n].reshape(frames, n) ** 2).mean(1)
    db = 10 * np.log10(p + 1e-12)
    db = uniform_filter1d(db, int(smooth_s / hop))
    t = (np.arange(frames) + 0.5) * hop
    return t, db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("day")
    ap.add_argument("lat", type=float)
    ap.add_argument("lon", type=float)
    ap.add_argument("elev", type=float)
    ap.add_argument("start", type=float)
    ap.add_argument("--band", nargs=2, type=float, default=(300.0, 3000.0))
    ap.add_argument("--r-max", type=float, default=6000.0)
    ap.add_argument("--tol", type=float, default=10.0)
    a = ap.parse_args()
    fs = 8000
    x = decode(a.audio, fs)
    t, db = envelope(x, fs, a.band)
    # peaks that stand out from the local background (2-min rolling median)
    base = uniform_filter1d(np.sort(np.lib.stride_tricks.sliding_window_view(np.pad(db, 120, mode="edge"), 241), axis=1)[:, 120], 1)
    prom = db - base
    pk, _ = find_peaks(prom, height=3.0, distance=int(20 / 0.5))
    peaks = t[pk]
    print(f"broadband peaks (> 3 dB over local median): {len(peaks)} in {t[-1] / 60:.0f} min")
    df = load_day(a.day)
    segs = flights(df, a.lat, a.lon, 15.0, a.start - 120, a.start + t[-1] + 60, ground_m=a.elev,
                   keep=("jet", "prop", "rotor", "unknown"))
    O = np.array([0.0, 0.0, 1.5])
    rng = np.random.default_rng(0)
    rows = []
    for s in segs:
        _, r = predict_curve(s, O, a.start, t)
        if not np.isfinite(r).any() or np.nanmin(r) > a.r_max:
            continue
        i = int(np.nanargmin(r))
        h = t[i]
        hit = bool(np.any(np.abs(peaks - h) < a.tol))
        rows.append((engine_class(s.type), s.type, float(np.nanmin(r)), h, hit, float(prom[i])))
    for cls in ("jet", "prop", "rotor"):
        sub = [z for z in rows if z[0] == cls]
        if not sub:
            continue
        hits = sum(z[4] for z in sub)
        # chance: probability a random time lies within tol of a peak
        chance = np.mean([np.any(np.abs(peaks - u) < a.tol) for u in rng.uniform(0, t[-1], 5000)])
        near = [z for z in sub if z[2] < 3000]
        print(f"{cls:5s}: {len(sub):3d} within {a.r_max / 1000:.0f} km, {hits} at a loudness peak (chance {chance:.2f}); "
              f"within 3 km: {sum(z[4] for z in near)}/{len(near)}; mean level at predicted CPA "
              f"{np.mean([z[5] for z in sub]):+.1f} dB")
    print("\nclosest jets:")
    for z in sorted([z for z in rows if z[0] == "jet"], key=lambda z: z[2])[:15]:
        print(f"  {z[1]:5s} CPA {z[2]:5.0f} m at {z[3] / 60:5.1f} min  level {z[5]:+5.1f} dB  {'PEAK' if z[4] else ''}")


if __name__ == "__main__":
    main()
