"""Stage 2: ADS-B day archive -> flight segments in a local frame, with an engine-class filter.

The archive is produced by scripts/extract_adsblol.py (adsb.lol globe_history, any day).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import AdsbConfig
from .traffic import segments_in_box

# ICAO type designators of jets (prefix patterns). Everything else (pistons, turboprops,
# helicopters, unknown) is kept: propeller and rotor tones are what the method hears best.
# Rough working list; replace with ICAO Doc 8643 engine classes when that source is available.
_JET = re.compile(
    r"^(A3\d\w|A2\d\w|A1\d\w|BCS\d|B7\d\w|B3[789]M|B73\d|E1[3-9]\d|E2\d\d|E75\w|E290|CRJ\w|MD\d\w|DC\d\w|"
    r"C25\w|C5\d\w|C6\d\w|C7\d\w|LJ\d\w|GLF\w|GL\d\w|GLEX|FA\d\w|F2TH|F900|CL\d\d|E5\dP|E55P|"
    r"PC24|HDJT|SF50|EA50|PRM1|BE40|H25\w|G280|GALX|ASTR|WW24|J328|CONC|A748|B52$|C17$|K35\w)"
)


def engine_class(type_code: str) -> str:
    t = (type_code or "").upper()
    if not t:
        return "unknown"
    if _JET.match(t):
        return "jet"
    if re.match(r"^(R22|R44|R66|EC\d\d|H\d\d\w|AS\d\d|B06|B407|B412|B429|S76|S92|A109|A119|A139|AW\d\d\d|EXPL|UH\d+|MD\d\d)", t):
        return "rotor"
    return "prop"


def load_day(path: str, bbox=None) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if bbox is not None:
        la0, la1, lo0, lo1 = bbox
        df = df[df.lat.between(la0, la1) & df.lon.between(lo0, lo1)]
    return df


def flights(df, lat0, lon0, half_km, t0, t1, cfg: AdsbConfig = AdsbConfig(), ground_m=0.0,
            keep=("prop", "rotor", "unknown")):
    segs = segments_in_box(df, lat0, lon0, half_km, t0, t1, ground_m=ground_m, max_gap=cfg.max_gap_s)
    if cfg.drop_jets:
        segs = [s for s in segs if engine_class(s.type) in keep]
    return segs
