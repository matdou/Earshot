import numpy as np

from earshot.search import SearchConfig, locate
from earshot.sim import SimConfig, perturb_catalog, simulate
from earshot.traffic import Segment


def _flight(hd, off, h, v, t0, name):
    t = np.arange(0, 400.0)
    a = np.deg2rad(hd)
    s = v * (t - 200)
    x = s * np.sin(a) + off * np.cos(a)
    y = s * np.cos(a) - off * np.sin(a)
    return Segment(name, "C172", t0 + t, np.stack([x, y, np.full_like(t, h)], 1), "adsb")


def test_two_crossing_flights_locate_within_200m():
    rng = np.random.default_rng(3)
    segs = [_flight(90, 700, 500, 55, 1e9, "a"), _flight(20, -900, 700, 65, 1e9 + 60, "b")]
    O = np.array([0.0, 0.0, 1.5])
    cfg = SimConfig(p_detect=1.0, clutter_per_min=0.0, q_missing=0.0, wind_max=0.0, temp_c=(20, 20))
    rec = simulate(segs, O, 1e9 + 40, 1e9 + 400, cfg, rng)
    assert len(rec.curves) == 2
    out = locate(rec.curves, perturb_catalog(segs, cfg, rng), 1e9 + 40, 1e9 + 400, 8000.0, SearchConfig())
    assert np.linalg.norm(out["xy"] - O[:2]) < 200
