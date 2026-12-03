"""Quick tuning of the jet test on existing audio: window length x f0 band x frequency blur, one stream at a time.

For every close low jet pass at the stream clock (found_gt.csv), contrast z (one line) for each variant at the clock
and at 24 wrong offsets (150-900 s either side). Threshold per variant and stream: 95th percentile of z at the wrong
offsets (so the false-alarm rate is 5 % by construction on this stream); reported: share of jets detected.
Tune on one stream, then check the chosen variant on others (--ids a,b,c).
  window: frames within W s of closest approach (W = 6, 12, 20) or the default distance window ("full")
  band:   f0 300-2000 Hz or 300-3800 Hz
  blur:   Gaussian blur of the log spectrogram over frequency, sigma 0 or 2 bins (~8 Hz)
Output: results/youtube_nyc20/jettune.csv (one row per stream x variant).
Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_jettune.py --ids 81zxtE82Eik,dpeogq3Rifs,DL7GYms_1Cw
"""
import argparse
import copy
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import youtube_eval as Y  # noqa: E402
import youtube_heard as H  # noqa: E402
import youtube_nyc_diagnose as N  # noqa: E402
import youtube_nyc_jets as J  # noqa: E402
import youtube_nyc_shift as S  # noqa: E402
from earshot import contrast as CT  # noqa: E402

ROOT = HERE.parents[1]
WINDOWS = ["full", 20.0, 12.0, 6.0]
BANDS = {"2000": CT.grid(300.0, 2000.0), "3800": CT.grid(300.0, 3800.0)}
BLURS = [0, 2]
WRONG = np.r_[np.linspace(150, 900, 12), -np.linspace(150, 900, 12)]
SL = np.r_[0.0, WRONG]


def blurred(sp, sigma):
    if sigma == 0:
        return sp
    s = copy.copy(sp)
    s.P = ndimage.gaussian_filter1d(sp.P, sigma, axis=1).astype(np.float32)
    s.C = np.concatenate([np.zeros((len(s.t), 1), np.float32), np.cumsum(s.P, 1, dtype=np.float32)], 1)
    return s


def stream(vid, G):
    Y.load(vid, audio=False)
    sh = S.stream_shifts()[vid]
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    Z = {v: [] for v in itertools.product(WINDOWS, BANDS, BLURS)}
    types = []
    for k in range(Y.n_hours(vid)):
        t0 = Y.P["t_start"] + k * Y.PIECE
        cc = H.loho_clocks(vid, k)["true"] - sh + float(G.loc[vid, "clockscan_best_s"])
        start = t0 + cc
        sp0 = CT.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
        sps = {b: blurred(sp0, b) for b in BLURS}
        for seg, cpa, alt, slant, th in H.passes_at(H.candidates(Y.P["jets"], t0, Y.PIECE, cc), O, start, Y.PIECE):
            if slant > 1500.0 or alt > 1500.0 or Y.cls_of(seg.type) != "jet":
                continue
            w = CT._window(sp0, seg, O, start, CT.SETTINGS["jet"]["window"])
            if w is None:
                continue
            types.append(seg.type)
            for (win, band, b) in Z:
                tw, rr = w
                if win != "full":
                    m = np.abs(tw - th) <= win
                    tw, rr = tw[m], rr[m]
                if len(tw) < 8:
                    Z[(win, band, b)].append(np.full(len(SL), np.nan))
                    continue
                z = np.asarray(CT.contrast_z_numba(sps[b], tw, rr, BANDS[band], 1, -SL), float)
                with np.errstate(all="ignore"):
                    Z[(win, band, b)].append(np.nanmax(np.where(np.isfinite(z), z, -np.inf), 1))
        print(vid, "hour", k, len(types), flush=True)
    rows = []
    for (win, band, b), L in Z.items():
        A = np.array(L)
        A[~np.isfinite(A)] = np.nan
        thr = np.nanpercentile(A[:, 1:], 95)
        det = A[:, 0] > thr
        r = dict(id=vid, window=win, band=band, blur_bins=b, passes=len(A), threshold=float(thr), detected=float(np.mean(det)))
        for t in ("A321", "B738", "E75L", "CRJ9", "BCS3"):
            m = np.array(types) == t
            r[f"det_{t}"] = float(det[m].mean()) if m.any() else np.nan
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="81zxtE82Eik")
    a = ap.parse_args()
    Y.configure("nyc20")
    G = pd.read_csv(ROOT / "results/youtube_nyc20/found_gt.csv").set_index("id")
    out = ROOT / "results/youtube_nyc20/jettune.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    rows = []
    for v in a.ids.split(","):
        rows += stream(v, G)
    D = pd.concat([old[~old.id.isin(a.ids.split(","))] if len(old) else old, pd.DataFrame(rows)])
    D.to_csv(out, index=False)
    print(D.sort_values(["id", "detected"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
