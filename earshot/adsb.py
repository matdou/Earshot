"""Stage 2: ADS-B day archive -> flight segments in a local frame, with an engine-class filter.

The archive is produced by scripts/extract_adsblol.py (adsb.lol globe_history, any day).
"""
from __future__ import annotations

import csv
import os
import re

import numpy as np
import pandas as pd

from .config import AdsbConfig
from .traffic import mark_formations, segments_in_box

# ICAO type designators of jets (prefix patterns). Everything else (pistons, turboprops,
# helicopters, unknown) is kept: propeller and rotor tones are what the method hears best.
# Rough working list; replace with ICAO Doc 8643 engine classes when that source is available.
_JET = re.compile(
    r"^(A3\d\w|A2\d\w|A1\d\w|BCS\d|B7\d\w|B3[789]M|B73\d|E1[3-9]\d|E2\d\d|E75\w|E290|CRJ\w|MD\d\w|DC\d\w|"
    r"C25\w|C5\d\w|C6\d\w|C7[05]0|LJ\d\w|GLF\w|GL\d\w|GLEX|FA\d\w|F2TH|F900|CL\d\d|E5\dP|E55P|"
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


_ICAO_TABLE: dict[str, tuple[str, str, str, str]] | None = None


def _load_icao_table() -> dict[str, tuple[str, str, str, str]]:
    global _ICAO_TABLE
    if _ICAO_TABLE is None:
        p = os.path.join(os.path.dirname(__file__), "data", "icao_types.csv")
        table = {}
        if os.path.exists(p):
            with open(p, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    table[r["designator"].strip().upper()] = (
                        r["engine_type"].strip().upper(),
                        r["engine_count"].strip(),
                        r["class"].strip().upper(),
                        r["source"].strip(),
                    )
        _ICAO_TABLE = table
    return _ICAO_TABLE


def icao_description(type_code: str) -> str:
    """ICAO Doc 8643 description of a type designator (e.g. L2J: landplane, 2 engines, jet); "" if unknown."""
    rec = _load_icao_table().get((type_code or "").strip().upper())
    return f"{rec[2]}{rec[1]}{rec[0]}" if rec else ""


def engine_class_8643(type_code: str) -> str:
    """Classify aircraft as 'jet', 'prop', 'rotor', or 'unknown' using ICAO Doc 8643.

    Does not replace engine_class (which is frozen for v6.2 scoring).
    """
    t = (type_code or "").strip().upper()
    if not t:
        return "unknown"
    table = _load_icao_table()
    rec = table.get(t)
    if rec is None:
        return "unknown"
    engine_type, engine_count, cls, _ = rec
    if cls in ("H", "G"):
        return "rotor"
    if engine_type in ("J", "R"):
        return "jet"
    if engine_type in ("P", "T", "E"):
        return "prop"
    return "unknown"


def load_day(path: str, bbox=None) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if bbox is not None:
        la0, la1, lo0, lo1 = bbox
        df = df[df.lat.between(la0, la1) & df.lon.between(lo0, lo1)]
    return df


def load_box(path: str, lat0, lon0, half_km, t0, t1, margin_km=6.0) -> pd.DataFrame:
    """The rows of a day archive that `flights` / `segments_in_box` use for this box and window, read one
    parquet row group at a time (a CONUS day is ~4 GB as one table; this keeps well under 1 GB). Same cut as
    segments_in_box (box + margin, window +-60 s), so the flight segments are the same as from load_day."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    dlat = (half_km + margin_km) / 111.0
    dlon = dlat / np.cos(np.deg2rad(lat0))
    f = pq.ParquetFile(path)
    parts = []
    for i in range(f.metadata.num_row_groups):
        tb = f.read_row_group(i)
        m = pc.and_(pc.and_(pc.greater_equal(tb["t"], t0 - 60), pc.less_equal(tb["t"], t1 + 60)),
                    pc.and_(pc.and_(pc.greater_equal(tb["lat"], lat0 - dlat), pc.less_equal(tb["lat"], lat0 + dlat)),
                            pc.and_(pc.greater_equal(tb["lon"], lon0 - dlon), pc.less_equal(tb["lon"], lon0 + dlon))))
        tb = tb.filter(m)
        if tb.num_rows:
            d = tb.to_pandas()
            for c in ("hex", "type", "src"):  # plain strings: row groups have different dictionaries
                if c in d:
                    d[c] = d[c].astype(object)
            parts.append(d)
    if not parts:
        return f.schema_arrow.empty_table().to_pandas()
    return pd.concat(parts, ignore_index=True)


def flights(df, lat0, lon0, half_km, t0, t1, cfg: AdsbConfig = AdsbConfig(), ground_m=0.0,
            keep=("prop", "rotor", "unknown")):
    segs = segments_in_box(df, lat0, lon0, half_km, t0, t1, ground_m=ground_m, max_gap=cfg.max_gap_s)
    if cfg.drop_jets:
        segs = [s for s in segs if engine_class(s.type) in keep]
    return mark_formations(segs)


# Propeller blade-pass ranges (Hz) by ICAO type: blades x rpm / 60, rpm range for cruise/approach.
# Working values from published type data, rounded; extend as needed. Types not listed get no
# constraint. Multi-variant types (e.g. 2- or 3-blade options) take the union.
_BPF = {
    "C150": (2, 2000, 2750), "C152": (2, 2000, 2550), "C172": (2, 2000, 2700), "C72R": (2, 2000, 2700),
    "C177": (2, 2000, 2700), "C182": ((2, 3), 2000, 2450), "C82R": ((2, 3), 2000, 2450), "C206": ((2, 3), 2100, 2700),
    "C210": ((2, 3), 2100, 2700), "C208": ((3, 4), 1600, 1900), "C310": (2, 2100, 2700), "C340": (3, 2100, 2700),
    "P28A": (2, 2000, 2700), "P28B": (2, 2000, 2700), "P28R": (2, 2000, 2700), "PA32": ((2, 3), 2100, 2700),
    "PA34": ((2, 3), 2100, 2600), "PA44": (2, 2100, 2700), "PA46": ((2, 3, 4, 5), 1700, 2575), "PA30": (2, 2100, 2700),
    "PA31": ((2, 3), 2000, 2575), "SR20": ((2, 3), 2300, 2700), "SR22": ((2, 3), 2300, 2700), "SR2T": (3, 2300, 2500),
    "DA40": (3, 2000, 2700), "DA42": (3, 1900, 2300), "DA62": (3, 1900, 2300), "M20P": ((2, 3), 2200, 2700),
    "M20T": ((2, 3), 2200, 2700), "BE35": ((2, 3), 2200, 2700), "BE36": ((2, 3), 2200, 2700), "BE55": (2, 2200, 2700),
    "BE58": ((2, 3), 2200, 2700), "BE9L": ((3, 4), 1700, 2200), "BE20": ((3, 4), 1700, 2000), "BE30": (4, 1500, 1700),
    "B350": (4, 1500, 1700), "PC12": ((4, 5), 1550, 1700), "TBM7": (4, 2000, 2000), "TBM8": (4, 2000, 2000),
    "TBM9": (5, 2000, 2000), "KODI": (4, 1700, 1900), "DHC6": (3, 2000, 2200), "DH8D": (6, 850, 1020),
    "DH8A": (4, 1050, 1210), "AT72": (6, 1000, 1200), "AT76": (6, 820, 1000), "SF34": (4, 1300, 1400),
}


def blade_pass_range(type_code: str):
    """(f_min, f_max) Hz of the blade-pass fundamental for a known propeller type, else None."""
    v = _BPF.get((type_code or "").upper())
    if v is None:
        return None
    blades, lo, hi = v
    blades = blades if isinstance(blades, tuple) else (blades,)
    return min(blades) * lo / 60.0, max(blades) * hi / 60.0
