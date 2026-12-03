"""Do the jet settings (short window around closest approach + frequency blur) help propellers and helicopters?

For every close low propeller or helicopter pass at the stream clock (found_gt.csv), the contrast z with the class's
own f0 grid and harmonics (earshot.contrast.f0_grid) for: window = the class default (helicopters: fixed +-40 s;
propellers: distance window) or frames within W s of closest approach (W = 20, 12, 6), x Gaussian frequency blur of
0, 1, 2 or 3 bins (3.9 Hz each); at the clock and at 24 wrong offsets (150-900 s). Thresholds per class and variant:
95th percentile of z at the wrong offsets, all streams pooled (few passes per stream). Reported: share detected per
class and variant, overall and per stream.
Output: results/youtube_nyc20/classtune.csv (per class x variant x stream, plus "all").
Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_classtune.py --ids a,b,c --procs 3
"""
import argparse
import itertools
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
import youtube_nyc_shift as S  # noqa: E402
import youtube_nyc_jettune as T  # noqa: E402
from earshot import contrast as CT  # noqa: E402

ROOT = HERE.parents[1]
WINDOWS = ["default", 20.0, 12.0, 6.0]
BLURS = [0, 1, 2, 3]
CLASSES = ("prop", "rotor")


def stream(vid):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    G = pd.read_csv(ROOT / "results/youtube_nyc20/found_gt.csv").set_index("id")
    sh = S.stream_shifts()[vid]
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    rows = []
    for k in range(Y.n_hours(vid)):
        t0 = Y.P["t_start"] + k * Y.PIECE
        cc = H.loho_clocks(vid, k)["true"] - sh + float(G.loc[vid, "clockscan_best_s"])
        start = t0 + cc
        sp0 = CT.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
        sps = {b: T.blurred(sp0, b) for b in BLURS}
        for seg, cpa, alt, slant, th in H.passes_at(H.candidates(Y.P["props"], t0, Y.PIECE, cc), O, start, Y.PIECE):
            cls = Y.cls_of(seg.type)
            if slant > 1500.0 or alt > 1500.0 or cls not in CLASSES:
                continue
            w = CT._window(sp0, seg, O, start, CT.SETTINGS[cls]["window"])
            if w is None:
                continue
            F0, nh = CT.f0_grid(cls, seg.type)
            for win, b in itertools.product(WINDOWS, BLURS):
                tw, rr = w
                if win != "default":
                    m = np.abs(tw - th) <= win
                    tw, rr = tw[m], rr[m]
                if len(tw) < 8:
                    zz = np.full(len(T.SL), np.nan)
                else:
                    z = np.asarray(CT.contrast_z_numba(sps[b], tw, rr, F0, nh, -T.SL), float)
                    zz = np.nanmax(np.where(np.isfinite(z), z, -np.inf), 1)
                rows.append(dict(id=vid, cls=cls, type=seg.type, hex=seg.hex, window=str(win), blur_bins=b, z=zz[0], wrong=zz[1:]))
        print(vid, "hour", k, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = sum(pool.map(stream, a.ids.split(","), chunksize=1), [])
    D = pd.DataFrame(rows)
    out = []
    for (cls, win, b), x in D.groupby(["cls", "window", "blur_bins"]):
        W = np.concatenate([np.asarray(v, float) for v in x.wrong])
        thr = float(np.nanpercentile(W[np.isfinite(W)], 95))
        det = x.z > thr
        out.append(dict(cls=cls, window=win, blur_bins=b, id="all", passes=len(x), threshold=thr, detected=float(det.mean())))
        for v, y in x.assign(det=det).groupby("id"):
            out.append(dict(cls=cls, window=win, blur_bins=b, id=v, passes=len(y), threshold=thr, detected=float(y.det.mean())))
    R = pd.DataFrame(out)
    R.to_csv(ROOT / "results/youtube_nyc20/classtune.csv", index=False)
    A = R[R.id == "all"]
    for cls in CLASSES:
        print(A[A.cls == cls].sort_values("detected", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
