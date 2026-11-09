"""The per-region flight pre-filter in tbd_search.local_search must never change a score."""
import os
import sys
from types import SimpleNamespace

import numpy as np

from earshot.loudness import Loudness
from helpers import straight_segment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import tbd_search as ts  # noqa: E402


def test_prefilter_keeps_every_flight_that_can_score():
    rng = np.random.default_rng(0)
    t0 = 1e9
    sp = SimpleNamespace(f=np.arange(40.0, 450.0, 0.5), t=np.arange(0.0, 600.0, 0.5))
    logpow = rng.normal(size=(len(sp.f), len(sp.t)))
    ld = Loudness(np.arange(0.0, 600.0, 0.5), np.zeros(1200), np.array([100.0, 300.0]))
    # flights passing at increasing offsets from the region centre, props and jets
    props = [straight_segment(f"p{i}", "C172", t0 + 200, 0.0, d, 500, 60.0) for i, d in enumerate(range(0, 20000, 1500))]
    jets = [straight_segment(f"j{i}", "B738", t0 + 250, 0.0, d, 800, 120.0) for i, d in enumerate(range(0, 15000, 700))]
    center = np.array([0.0, 0.0])
    reach = float(np.hypot(ts.DENSE_HALF, ts.DENSE_HALF)) + 1000.0
    fp, fj = ts.near(props, center, reach + 9000.0), ts.near(jets, center, reach + ts.ev.JET_R)
    assert len(fp) < len(props) and len(fj) < len(jets)
    for O in ([0.0, 0.0], [ts.DENSE_HALF, ts.DENSE_HALF], [-ts.DENSE_HALF - 400, ts.DENSE_HALF + 400], [1000.0, -2000.0]):
        O = np.array([O[0], O[1], 1.5])
        a = ts.full_score(sp, logpow, ld, props, jets, O, t0)
        b = ts.full_score(sp, logpow, ld, fp, fj, O, t0)
        assert a[0] == b[0] and a[1] == b[1]
