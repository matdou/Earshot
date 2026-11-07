import numpy as np

from earshot.search import SearchConfig, curve_llr, predict
from earshot.sim import Curve
from helpers import straight_segment

CELL = np.array([[0.0, 0.0, 1.5]])


def _curve(seg, tone_drift=0.0, c=343.0, wind=(0.0, 0.0), sigma=0.002):
    tq = np.arange(seg.t[0] + 120, seg.t[0] + 280.0)
    lr, _, _ = predict(seg, CELL, tq, c, wind)
    tn = (tq - tq.mean()) / ((tq.max() - tq.min()) / 2)
    y = lr[0] + np.log(110.0) + tone_drift * tn
    return Curve(tq, y, np.full(len(tq), sigma), seg.hex)


def test_true_cell_beats_wrong_cell():
    seg = straight_segment("a", "C172", 1e9, 90, 600, 500, 55.0)
    cv = _curve(seg)
    cells = np.array([[0.0, 0.0, 1.5], [0.0, 800.0, 1.5]])
    llr = curve_llr(cv, seg, cells, SearchConfig(p=0, r_max=9000), 0.0)
    assert llr[0] > llr[1]


def test_rpm_drift_needs_freedom_and_prior_is_between():
    seg = straight_segment("a", "C172", 1e9, 90, 600, 500, 55.0)
    cv = _curve(seg, tone_drift=0.01)  # 1 % linear drift over the pass
    l0 = curve_llr(cv, seg, CELL, SearchConfig(p=0, r_max=9000), 0.0)[0]
    l2 = curve_llr(cv, seg, CELL, SearchConfig(p=2, r_max=9000), 0.0)[0]
    lt = curve_llr(cv, seg, CELL, SearchConfig(p=2, rpm_tau=0.003, r_max=9000), 0.0)[0]
    assert l2 > l0
    assert l0 < lt < l2 + 1e-6


def test_fitting_the_right_atmosphere_helps():
    seg = straight_segment("a", "C172", 1e9, 90, 600, 500, 55.0)
    cv = _curve(seg, c=350.0, wind=(6.0, 0.0))
    wrong = curve_llr(cv, seg, CELL, SearchConfig(p=0, r_max=9000), 0.0)[0]
    right = curve_llr(cv, seg, CELL, SearchConfig(p=0, r_max=9000, c=350.0, wind=(6.0, 0.0)), 0.0)[0]
    assert right > wrong


def test_type_penalty_rejects_impossible_tone():
    seg = straight_segment("a", "C172", 1e9, 90, 600, 500, 55.0)  # blade pass 67-90 Hz (+-15 %: 57-104)
    cv = _curve(seg)
    cv.y = cv.y + np.log(400.0 / 110.0)  # 400 Hz: above the 3rd harmonic's range (170-310 Hz)
    ok = _curve(seg)
    ok.y = ok.y + np.log(240.0 / 110.0)  # 240 Hz = 3 x 80 Hz: plausible, no penalty
    assert np.isclose(curve_llr(ok, seg, CELL, SearchConfig(p=0, r_max=9000), 0.0)[0],
                      curve_llr(ok, seg, CELL, SearchConfig(p=0, r_max=9000, type_penalty=20.0), 0.0)[0])
    base = curve_llr(cv, seg, CELL, SearchConfig(p=0, r_max=9000), 0.0)[0]
    pen = curve_llr(cv, seg, CELL, SearchConfig(p=0, r_max=9000, type_penalty=20.0), 0.0)[0]
    assert np.isclose(base - pen, 20.0)
