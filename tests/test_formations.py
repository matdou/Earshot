import numpy as np

from earshot.traffic import Segment, mark_formations


def seg(hx, t0, y_off, n=300):
    t = np.arange(t0, t0 + n, 1.0)
    xyz = np.stack([(t - t0) * 50.0, np.full(n, y_off), np.full(n, 400.0)], 1)
    return Segment(hx, "P51", t, xyz, "adsb")


def test_formation_shares_one_source():
    segs = mark_formations([seg("a", 0, 0.0), seg("b", 0, 100.0), seg("c", 0, 3000.0), seg("d", 1000, 0.0)])
    src = {s.hex: s.source for s in segs}
    assert src["a"] == src["b"]           # 100 m apart, same time: one sound source
    assert src["c"] not in (src["a"],)    # 3 km apart: separate
    assert src["d"] == "d"                # same path, no common time: separate


def test_pieces_of_one_aircraft_keep_its_hex():
    segs = mark_formations([seg("a", 0, 0.0), seg("a", 400, 0.0)])
    assert {s.source for s in segs} == {"a"}


def test_cessna_retractables_are_props():
    from earshot.adsb import engine_class
    assert engine_class("C72R") == "prop" and engine_class("C77R") == "prop"   # 172RG / 177RG (were "jet")
    assert engine_class("C750") == "jet" and engine_class("C700") == "jet"     # Citation X / Longitude
