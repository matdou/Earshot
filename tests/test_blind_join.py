import numpy as np

from blind_time_search import cpa_table, join
from helpers import straight_segment


def test_candidate_batches_preserve_scores():
    from types import SimpleNamespace
    from blind_time_search import cheap_scores
    from earshot.search import SearchConfig
    from earshot.physics import predict_log_freq

    start = 1e9
    segs = [straight_segment("A", "C172", start, 90, 700, 500, 55.),
            straight_segment("B", "C172", start + 150, 20, -1500, 900, 80.)]
    grid = np.array([[0., 0.], [1000., 1000.]])
    candidates = np.array([[i % 2, 0, 1, start + i] for i in range(7)])
    events = []
    for seg, cpa in zip(segs, (200., 350.)):
        t = np.arange(cpa - 30, cpa + 30)
        lr = predict_log_freq(seg.xyz, seg.t, np.array([0., 0., 1.5]), start + t)[0]
        events.append(dict(t=t, y=lr + np.log(80.), rms=.003))
    args = (events[0], events[1], segs, grid, SearchConfig(), SimpleNamespace(sigma=.01), 20.)
    whole = cheap_scores(candidates, *args)
    batched = sum((cheap_scores(candidates[i:i + 2], *args) for i in range(0, len(candidates), 2)), [])
    np.testing.assert_allclose(whole, batched, atol=1e-12, rtol=0)


def test_join_recovers_flight_pair_and_start():
    start = 1e9
    # two flights heard ~400 s apart at the origin, plus a distractor far away
    a = straight_segment("A", "C172", start + 100, 90, 700, 500, 55.0)
    b = straight_segment("B", "PC12", start + 500, 20, -1500, 900, 80.0)
    far = straight_segment("Z", "C172", start + 300, 0, 40000, 600, 55.0)
    segs = [a, b, far]
    xs = np.arange(-5000, 5001, 1000.0)
    X, Y = np.meshgrid(xs, xs)
    grid = np.stack([X.ravel(), Y.ravel()], 1)
    table = cpa_table(segs, grid, 9000.0)
    O = np.array([0, 0, 1.5])
    hA = a.t[np.argmin(np.linalg.norm(a.xyz - O, axis=1))] + np.hypot(700, 500) / 343.0
    hB = b.t[np.argmin(np.linalg.norm(b.xyz - O, axis=1))] + np.hypot(1500, 900) / 343.0
    tA, tB = 300.0, 300.0 + (hB - hA)  # event times in the recording
    cand = join(table, tA, tB, 20.0, start - 3600, start + 3600)
    centre = np.where((grid[:, 0] == 0) & (grid[:, 1] == 0))[0][0]
    hits = cand[(cand[:, 0] == centre) & (cand[:, 1] == 0) & (cand[:, 2] == 1)]
    assert len(hits) >= 1
    assert np.min(np.abs(hits[:, 3] - (hA - tA))) < 15.0
