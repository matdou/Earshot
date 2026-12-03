"""Verify (is the stated start time right?) on the nyc20 batch at the TRUE camera position, with the contrast detector
(earshot.contrast, per-class settings) in place of the legacy spatial-ring tonal test.

Per stream and hour (audio decoded in memory, 8 kHz): clock offsets -2.5 h .. +2.5 h in 300 s steps from the stated
start (no clock correction; each test searches its own -4..+4 s slack). At each offset, every close (< 1.5 km slant)
low (<= 1.5 km) pass of a prop, rotor or jet is tested (earshot.contrast.tests). Threshold per stream and class: 95th
percentile of z over the tests at offsets >= 300 s from 0 (5 % false alarm). Score per offset = sum over hours of
earshot.contrast.score (+ earshot.locate.jet_score, the loudness term, in the "with loudness" variant).
Verify = rank of offset 0 among offsets >= 300 s away, p <= 0.05; null = the same rank at -2 h and +2 h.
(Legacy, results/youtube_nyc20/summary.json: 16 s steps, full_score, at the old position estimate.)
Output: results/youtube_nyc20/verify_contrast.csv, verify_contrast.json.

Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_verify.py [--procs 4] [--ids a,b]
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import youtube_eval as Y  # noqa: E402
import youtube_heard as H  # noqa: E402
import youtube_nyc_diagnose as N  # noqa: E402
import youtube_nyc_jets as J  # noqa: E402
from earshot import contrast as CT  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402

STEP_S, GAP = 300.0, 300.0
CS = np.arange(-Y.SCAN_W, Y.SCAN_W + 1, STEP_S)


def rank_at(S, c):
    i = int(np.argmin(np.abs(CS - c)))
    other = np.abs(CS - c) >= GAP
    return float((1 + np.sum(S[other] >= S[i])) / (other.sum() + 1))


def stream(vid):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    segs = Y.P["props"] + Y.P["jets"]
    rows, loud = [], np.zeros(len(CS))
    for k in range(Y.n_hours(vid)):
        t0 = Y.P["t_start"] + k * Y.PIECE
        sp = CT.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
        ld = Loudness.load(str(Y.hour_dir(vid, k) / "loudness.npz"))
        for j, c in enumerate(CS):
            cand = H.candidates(segs, t0, Y.PIECE, c)
            for e in CT.tests(sp, cand, O, t0 + c):
                rows.append(dict(id=vid, hour=k, clock=c, cls=e["cls"], z=e["z"]))
            loud[j] += L.jet_score(ld, [s for s in cand if CT.detector_class(s.type) == "jet"], O, t0 + c)[0]
        del sp
    print(vid, len(rows), flush=True)
    return rows, loud


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    Y.configure("nyc20")
    ids = [x for x in a.ids.split(",") if x] or list(Y.KEEP)
    with mp.get_context("fork").Pool(a.procs) as pool:
        res = pool.map(stream, ids, chunksize=1)
    out = []
    for vid, (rows, loud) in zip(ids, res):
        D = pd.DataFrame(rows)
        wrong = D[np.abs(D.clock) >= GAP]
        thr = {c: CT.threshold(g.z) for c, g in wrong.groupby("cls")}
        D["heard"] = [np.isfinite(z) and z > thr.get(c, np.inf) for z, c in zip(D.z, D.cls)]
        D["llr"] = [float(CT.llr(h, c)) for h, c in zip(D.heard, D.cls)]
        S = D.groupby("clock").llr.sum().reindex(CS, fill_value=0.0).to_numpy()
        r = dict(id=vid, thr={c: round(v, 2) for c, v in thr.items()})
        for name, tot in (("tonal", S), ("with_loudness", S + loud)):
            r[f"p_{name}"] = rank_at(tot, 0.0)
            r[f"p_null_{name}"] = [rank_at(tot, -Y.SHIFT), rank_at(tot, Y.SHIFT)]
        out.append(r)
    T = pd.DataFrame(out)
    summ = dict(rule=__doc__, streams=len(T))
    for name in ("tonal", "with_loudness"):
        summ[name] = dict(verified=int((T[f"p_{name}"] <= 0.05).sum()),
                          null=f"{int(sum(sum(q <= 0.05 for q in v) for v in T[f'p_null_{name}']))}/{2 * len(T)}")
    T.drop(columns=["thr"]).to_csv(H.OUT / "verify_contrast.csv", index=False)
    json.dump(dict(**summ, per_stream=out), open(H.OUT / "verify_contrast.json", "w"), indent=1, default=float)
    print(T.to_string())
    print(json.dumps({k: v for k, v in summ.items() if k != "rule"}, indent=1))


if __name__ == "__main__":
    main()
