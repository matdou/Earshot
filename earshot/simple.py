"""Find a flight's predicted Doppler curve anywhere in a recording, with the existing contrast detector.

The detector itself is earshot.contrast (version v2.1: f0 range by aircraft type, harmonics, window around closest
approach, jet blur, local contrast z). This module only adds the search over the whole recording: the predicted
curve at point O is moved to every moment of the recording (0.5 s steps) and scored with contrast.z_at -> best
moment, its z, how much it stands out of the other moments (peak), the z at the moment the ADS-B clock predicts
(with the class rules), and the run time.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import contrast as CT

STEP = 0.5  # s between tested moments


@dataclass
class Match:
    z: float            # contrast z at the best moment of the recording (free search)
    peak: float         # (z - median over moments) / robust sd over moments
    t_found: float      # recording time of closest approach at the best moment
    t_expected: float   # recording time of closest approach from the ADS-B clock
    z_adsb: float       # z at the ADS-B moment, with the class rules (contrast.z_at); -inf = a rule failed
    f0: float           # emitted frequency of the best match at the ADS-B moment (Hz)
    seconds: float

    @property
    def dt(self):
        return self.t_found - self.t_expected


def cpa_time(sp, seg, O, start, cls):
    """Recording time of closest approach as heard at O (fastest Doppler change in the class window), or None."""
    st = CT.SETTINGS[cls]
    w = CT._window(sp, seg, np.asarray(O, float), start, st["window"], st.get("half"))
    if w is None:
        return None
    tw, r = w
    return float(tw[int(np.argmax(np.abs(np.gradient(r))))])


def find(sp, seg, O, start, cls=None):
    """Search the curve of `seg` heard at O over the whole recording. None if the pass has no window."""
    t0 = time.perf_counter()
    O = np.asarray(O, float)
    cls = CT.detector_class(seg.type) if cls is None else cls
    tc = cpa_time(sp, seg, O, start, cls)
    if tc is None:
        return None
    offsets = np.arange(-tc + 30.0, float(sp.t[-1]) - tc - 30.0, STEP)  # curve centre anywhere in the recording
    z = CT.z_at(sp, seg, O, start, cls, offsets, rules=False)
    if z is None or not np.isfinite(z).any():
        return None
    z = np.where(np.isfinite(z), z, np.nan)
    k = int(np.nanargmax(z))
    med = float(np.nanmedian(z))
    mad = float(np.nanmedian(np.abs(z - med))) * 1.4826 + 1e-9
    z0 = float(CT.z_at(sp, seg, O, start, cls, [0.0])[0])
    f0 = CT.contrast(sp, seg, O, start, cls)[1]
    return Match(z=float(z[k]), peak=(float(z[k]) - med) / mad, t_found=tc + float(offsets[k]), t_expected=tc,
                 z_adsb=z0, f0=f0, seconds=time.perf_counter() - t0)
