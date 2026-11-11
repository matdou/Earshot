"""Small synthetic builders shared by tests."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from earshot.audio import Spectrogram
from earshot.loudness import Loudness
from earshot.physics import predict_log_freq, straight_track
from earshot.traffic import Segment


def straight_segment(hex_, type_, t0, heading_deg, offset_m, alt_m, v, duration=400.0):
    """Straight, level flight passing `offset_m` from the origin at time t0 + duration/2."""
    t = np.arange(0, duration)
    a = np.deg2rad(heading_deg)
    s = v * (t - duration / 2)
    x = s * np.sin(a) + offset_m * np.cos(a)
    y = s * np.cos(a) - offset_m * np.sin(a)
    return Segment(hex_, type_, t0 + t, np.stack([x, y, np.full_like(t, alt_m, dtype=float)], 1), "adsb_icao")


def fixture():
    rng = np.random.default_rng(2026)
    f, t = np.arange(40., 450., .5), np.arange(0., 300., .5)
    W = rng.exponential(1., (len(f), len(t)))
    start = 1e9
    props = []
    for i, (cpa, speed, distance, f0) in enumerate(((90, 60, 700, 80), (220, 85, 1300, 100))):
        te, xyz = straight_track(speed, 500., distance, 800., dt=1.)
        if i:
            xyz[:, [0, 1]] = xyz[:, [1, 0]]
        seg = Segment(str(i), "C172", start + cpa + te, xyz, "adsb_icao")
        props.append(seg)
        lr = predict_log_freq(xyz, seg.t, np.array([0., 0., 1.5]), start + t)[0]
        for h in (1, 2):
            good = np.isfinite(lr)
            fi = np.rint((h * f0 * np.exp(lr[good]) - f[0]) / .5).astype(int)
            ti = np.where(good)[0]
            inside = (fi >= 0) & (fi < len(f))
            W[fi[inside], ti[inside]] += 12.
    sp = Spectrogram(f, t, W, W)
    # No jets are used; full_score still exercises the loudness interface.
    ld = Loudness(t, np.zeros_like(t), np.array([]))
    candidates = [(0., 0., 0.), (3000., 0., 0.), (-3000., 0., 0.),
                  (0., 3000., 0.), (0., -3000., 0.), (0., 0., 90.), (0., 0., -90.)]
    return sp, ld, props, start, candidates


def write_fixture(out):
    """Materialize the same case for real search CLI smoke tests (no network)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sp, ld, props, start, _ = fixture()
    sp.save(out / "spec.npz")
    ld.save(out / "loudness.npz")
    frames, events = [], []
    lat0, lon0 = 40., -73.
    for i, seg in enumerate(props):
        frames.append(pd.DataFrame(dict(
            hex=seg.hex, type=seg.type, t=seg.t,
            lat=lat0 + np.rad2deg(seg.xyz[:, 1] / 6371000.),
            lon=lon0 + np.rad2deg(seg.xyz[:, 0] / (6371000. * np.cos(np.deg2rad(lat0)))),
            alt_baro_ft=seg.xyz[:, 2] / .3048, alt_geom_ft=seg.xyz[:, 2] / .3048, src="adsb_icao")))
        cpa, f0 = ((90., 80.), (220., 100.))[i]
        t = np.arange(cpa - 40, cpa + 41)
        lr = predict_log_freq(seg.xyz, seg.t, np.array([0., 0., 1.5]), start + t)[0]
        events.append(dict(t=t.tolist(), y=(np.log(f0) + lr).tolist(), t_cpa=cpa + 3,
                           t_cpa_sd=1., f0=f0, rms=.003, strength=10.))
    pd.concat(frames).to_parquet(out / "day.parquet", index=False)
    (out / "events.json").write_text(json.dumps(events))
    return start

