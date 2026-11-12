"""Small synthetic builders shared by tests."""
import numpy as np

from earshot.traffic import Segment


def straight_segment(hex_, type_, t0, heading_deg, offset_m, alt_m, v, duration=400.0):
    """Straight, level flight passing `offset_m` from the origin at time t0 + duration/2."""
    t = np.arange(0, duration)
    a = np.deg2rad(heading_deg)
    s = v * (t - duration / 2)
    x = s * np.sin(a) + offset_m * np.cos(a)
    y = s * np.cos(a) - offset_m * np.sin(a)
    return Segment(hex_, type_, t0 + t, np.stack([x, y, np.full_like(t, alt_m, dtype=float)], 1), "adsb_icao")

