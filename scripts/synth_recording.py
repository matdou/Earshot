"""Render a synthetic outdoor recording from real ADS-B traffic, for blind tests of the full pipeline.

Sources (all from the day's ADS-B tracks around the chosen point):
  - prop / rotor / unknown: tonal blade-pass fundamental + 2 harmonics, exact Doppler (with wind and
    true sound speed), slow rpm random walk, amplitude ~ 1/r, audible to r_tone;
  - jets: broadband (300-3000 Hz) noise with power ~ 1/r^2 within r_jet;
background: real outdoor no-aircraft clips (AeroSonicDB) looped, plus a little white noise;
clutter: occasional road-vehicle tones sweeping fast at close range.
The generator is deliberately different from the solver (true c and wind, rpm drift, harmonics,
amplitude, clutter), so the test is not an inverse crime.

Usage: python scripts/synth_recording.py DAY.parquet LAT LON START_UNIX DUR_S OUT.wav [--seed N]
Writes OUT.wav (8 kHz) and OUT.json (truth and what was rendered).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from earshot.adsb import blade_pass_range, engine_class, flights, load_day  # noqa: E402
from earshot.physics import received_log_ratio, sound_speed  # noqa: E402
from earshot.terrain import elevation  # noqa: E402

FS = 8000


def background(n, rng, clip_level_db=-6.0, xfade_s=2.0):
    """Continuous outdoor-like background: pink noise with slow level drift (minutes), plus real
    no-aircraft clips (AeroSonicDB) blended in with crossfades so there are no seams."""
    # pink noise by 1/f shaping in the frequency domain
    spec = np.fft.rfft(rng.normal(size=n))
    f = np.fft.rfftfreq(n, 1 / FS)
    spec /= np.sqrt(np.maximum(f, 20.0))
    pink = np.fft.irfft(spec, n)
    pink /= np.std(pink)
    level = 10 ** (np.interp(np.arange(n), np.linspace(0, n, 12), rng.normal(0, 1.5, 12)) / 20)
    x = pink * level
    clips = sorted(glob.glob("data/aerosonicdb/audio/0/*.wav"))
    xf = int(xfade_s * FS)
    pos, g = 0, 10 ** (clip_level_db / 20)
    while pos < n:
        y, fs = sf.read(clips[rng.integers(len(clips))], dtype="float64")
        if y.ndim > 1:
            y = y.mean(1)
        y = resample_poly(y, FS, fs)
        y = y / (np.std(y) + 1e-9)
        w = np.ones(len(y))
        w[:xf] = np.linspace(0, 1, xf)
        w[-xf:] = np.linspace(1, 0, xf)
        end = min(n, pos + len(y))
        x[pos:end] += g * (y * w)[: end - pos]
        pos += len(y) - xf
    return x + 0.05 * rng.normal(size=n)


def tone_track(seg, O, t_audio, c, W):
    te = np.arange(seg.t[0], seg.t[-1], 0.25)
    S = np.stack([np.interp(te, seg.t, seg.xyz[:, k]) for k in range(3)], 1)
    tr, lr = received_log_ratio(S, te, O, c, W)
    r = np.linalg.norm(S - O, axis=1)
    lr_a = np.interp(t_audio, tr[0], lr[0], left=np.nan, right=np.nan)
    r_a = np.interp(t_audio, tr[0], r, left=np.nan, right=np.nan)
    return lr_a, r_a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("lat", type=float)
    ap.add_argument("lon", type=float)
    ap.add_argument("start", type=float)
    ap.add_argument("dur", type=float)
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--r-tone", type=float, default=6000.0)
    ap.add_argument("--r-jet", type=float, default=4000.0)
    ap.add_argument("--tone-snr-db", type=float, default=32.0,
                    help="tone level setting; 32 gives roughly 30 dB ridge over the whitened median at 1 km, the low "
                         "end of real flybys on the Oyster Bay recording (King Air 29 dB, PC-12 44 dB at 1 km)")
    ap.add_argument("--no-filter", action="store_true", help="disable pushdown filters and load entire day parquet")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    n = int(a.dur * FS)
    t_audio = a.start + np.arange(n) / FS
    ground = float(elevation(a.lat, a.lon))
    if a.no_filter:
        df = load_day(a.day)
    else:
        # Pushdown filters for pyarrow: only read the local geographic bounding box and 30-min window,
        # reducing memory usage from ~3.2 GB to ~60 MB.
        # Note: segments_in_box queries half_km (15 km) + margin_km (6 km) = 21 km, and t0 - 60s, t1 + 60s (start - 360s).
        # Using 22.0 km and 400 s makes the filter a strict superset, guaranteeing bit-for-bit parity with load_day.
        dlat = 22.0 / 111.0
        dlon = 22.0 / (111.0 * np.cos(np.deg2rad(a.lat)))
        filters = [
            ("t", ">=", a.start - 400),
            ("t", "<=", a.start + a.dur + 400),
            ("lat", ">=", a.lat - dlat),
            ("lat", "<=", a.lat + dlat),
            ("lon", ">=", a.lon - dlon),
            ("lon", "<=", a.lon + dlon),
        ]
        try:
            df = pd.read_parquet(a.day, filters=filters)
        except Exception:
            df = load_day(a.day)
    segs = flights(df, a.lat, a.lon, 15.0, a.start - 300, a.start + a.dur + 300, ground_m=ground,
                   keep=("prop", "rotor", "unknown", "jet"))
    temp = rng.uniform(5, 32)
    c = sound_speed(temp)
    wd = rng.uniform(0, 2 * np.pi)
    W = rng.uniform(0, 6) * np.array([np.cos(wd), np.sin(wd), 0.0])
    O = np.array([0.0, 0.0, 1.5])
    x = background(n, rng)
    # background power per Hz near 100 Hz sets the tone amplitude scale
    bg_per_hz = np.var(x) / (FS / 2)
    rendered = []
    for s in segs:
        if np.linalg.norm(s.xyz - O, axis=1).min() > max(a.r_tone, a.r_jet):
            continue
        cls = engine_class(s.type)
        sub = slice(None, None, 8)  # compute geometry at 1 kHz, interpolate to audio rate
        lr, r = tone_track(s, O, t_audio[sub], c, W)
        if not np.isfinite(r).any():
            continue
        lr = np.interp(np.arange(n), np.arange(n)[sub], np.nan_to_num(lr, nan=0.0))
        r = np.interp(np.arange(n), np.arange(n)[sub], np.nan_to_num(r, nan=1e9))
        if cls == "jet":
            if r.min() > a.r_jet:
                continue
            env = (1000.0 / np.maximum(r, 200.0)) ** 2 * (r < a.r_jet)
            sos = butter(4, (300, 3000), btype="band", fs=FS, output="sos")
            noise = sosfiltfilt(sos, rng.normal(size=n))
            x += np.sqrt(env) * noise * np.std(x) * 10 ** (rng.uniform(5, 15) / 20)
            rendered.append(dict(hex=s.hex, type=s.type, cls=cls, rmin=float(r.min())))
        else:
            if r.min() > a.r_tone:
                continue
            rng_bp = blade_pass_range(s.type) or (70.0, 160.0)
            f0 = rng.uniform(*rng_bp)
            drift = np.cumsum(rng.normal(0, 2e-4 / np.sqrt(FS), n))  # rpm random walk, 2e-4 per sqrt(s)
            phase = 2 * np.pi * np.cumsum(f0 * np.exp(lr + drift)) / FS
            amp = np.sqrt(2 * bg_per_hz * 10 ** (a.tone_snr_db / 10)) * (1000.0 / np.maximum(r, 100.0)) * (r < a.r_tone)
            for h, g in ((1, 1.0), (2, 0.6), (3, 0.35)):
                if f0 * h * 1.3 < FS / 2:
                    x += g * amp * np.sin(h * phase + rng.uniform(0, 6.28))
            rendered.append(dict(hex=s.hex, type=s.type, cls=cls, rmin=float(r.min()), f0=float(f0)))
    # road-vehicle clutter
    for _ in range(rng.poisson(a.dur / 300)):
        tc, v, off, f0 = rng.uniform(0, a.dur), rng.uniform(10, 30), rng.uniform(15, 80), rng.uniform(60, 250)
        tt = np.arange(n) / FS - tc
        sv = v * tt
        lr = -np.log1p(-(v / c) * (-sv) / np.sqrt(off ** 2 + sv ** 2))
        amp = np.sqrt(2 * bg_per_hz * 10 ** 1.2) * (100.0 / np.sqrt(off ** 2 + sv ** 2)) * (np.abs(tt) < 25)
        x += amp * np.sin(2 * np.pi * np.cumsum(f0 * np.exp(lr)) / FS)
    x = x / (np.abs(x).max() + 1e-9) * 0.9
    sf.write(a.out, x.astype(np.float32), FS)
    truth = dict(lat=a.lat, lon=a.lon, start=a.start, dur=a.dur, ground_m=ground, temp_c=temp, wind=W[:2].tolist(),
                 rendered=rendered, n_tonal=sum(r_["cls"] != "jet" for r_ in rendered),
                 n_jets=sum(r_["cls"] == "jet" for r_ in rendered))
    json.dump(truth, open(a.out.rsplit(".", 1)[0] + ".json", "w"), indent=1)
    print(f"rendered {truth['n_tonal']} tonal flybys, {truth['n_jets']} jets; T {temp:.0f} C, wind {np.linalg.norm(W):.1f} m/s")


if __name__ == "__main__":
    main()
