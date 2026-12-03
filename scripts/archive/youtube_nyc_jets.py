"""Clock check from low close jets on the nyc20 batch: one clear tonal ridge per pass, its time residual at a camera
position.

For every jet (ICAO class) whose closest approach to the camera position is under SLANT_M slant and ALT_M high, inside
an hour at the stream's leave-one-hour-out clock (youtube_heard.loho_clocks): a 4 kHz spectrogram of +-60 s around
the predicted heard closest approach (2048-point windows, 0.064 s hop, each bin minus its median over the window), the
mean power along the predicted Doppler curve f0 x ratio(t) for f0 in 300-2000 Hz and the curve read `shift` s
earlier (-20..20 s), points within +-40 s of closest approach. z = (best - median over f0) / sd over f0 at the best
(f0, shift). The same with the audio window moved -2 h and +2 h (null). A pass is kept when z > Z_MIN and z exceeds
both nulls by Z_MARGIN; its residual is the best shift (positive: the sound arrives later than predicted).

Position: --pos truth|fit|old (cams.json keys; offsets only in results). Audio decoded in memory only.
Output: results/youtube_nyc20/jet_residuals_<pos>.csv (one row per pass tested) and a per-stream summary printed.

Usage: python -I scripts/youtube_nyc_jets.py [--pos truth] [--procs 4] [--case 81zxtE82Eik:7:a9966f]
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import youtube_eval as Y  # noqa: E402
import youtube_heard as H  # noqa: E402
import youtube_nyc_diagnose as N  # noqa: E402
import youtube_nyc_truth as T  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.score import predict_curve  # noqa: E402

SLANT_M, ALT_M, Z_MIN, Z_MARGIN, FS, HALF_W, USE_W = 1500.0, 1500.0, 4.0, 1.0, 4000, 60.0, 40.0
F0 = np.arange(300.0, 2000.0, 1.0)
SH = np.arange(-20.0, 20.1, 1.0)
KEYS = dict(truth="nyc_spuyten_duyvil_truth", fit="nyc_spuyten_duyvil_fit")


def pos_offset(pos):
    return np.zeros(2) if pos == "old" else T.offset(KEYS[pos])


def ridge(vid, a, seg, O, start, th):
    """(z, f0, shift, bright per shift) for the audio window starting at stream second a (centre = th)."""
    x = N.decode(vid, a, a + 2 * HALF_W, FS)
    if len(x) < FS * 2 * HALF_W * 0.9:
        return None
    f, t, Z = signal.spectrogram(x, FS, nperseg=2048, noverlap=1792)
    t = t - HALF_W
    P = 10 * np.log10(Z + 1e-14)
    P -= np.median(P, 1, keepdims=True)
    tw = th + np.arange(-USE_W, USE_W + 1e-6, 0.25)
    ti = np.clip(np.searchsorted(t, tw - th), 0, len(t) - 1)
    best = []
    for s in SH:
        rr = np.exp(predict_curve(seg, O, start, tw - s, c=L.C)[0])
        ok = np.isfinite(rr)
        fi = np.rint(F0[:, None] * rr[None, ok] / (f[1] - f[0])).astype(int)
        inb = fi < len(f) - 1
        v = np.where(inb, P[np.clip(fi, 0, len(f) - 1), ti[ok][None, :]], np.nan)
        b = np.nanmean(v, 1)
        b[inb.sum(1) < 0.8 * ok.sum()] = np.nan
        best.append(b)
    B = np.array(best)  # shifts x f0
    if not np.isfinite(B).any():
        return None
    i, j = np.unravel_index(np.nanargmax(B), B.shape)
    z = (B[i, j] - np.nanmedian(B[i])) / np.nanstd(B[i])
    return float(z), float(F0[j]), float(SH[i]), np.nanmax(B, 1)


def jets_stream(job):
    vid, pos = job
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    off = pos_offset(pos)
    O = np.array([off[0], off[1], 1.5])
    rows = []
    for k in range(Y.n_hours(vid)):
        c = H.loho_clocks(vid, k)["true"]
        start = Y.P["t_start"] + k * Y.PIECE + c
        jets = [s for s in Y.P["jets"] + Y.P["props"] if Y.cls_of(s.type) == "jet"]
        for seg, h, alt, sl, th in H.passes_at(H.candidates(jets, start - c, Y.PIECE, c), O, start, Y.PIECE):
            if sl > SLANT_M or alt > ALT_M:
                continue
            r = dict(id=vid, hour=k, hex=seg.hex, type=seg.type, slant_m=round(sl), alt_m=round(alt), clock_s=c, th_s=round(th, 1))
            for name, d in (("", 0.0), ("_m2h", -Y.SHIFT), ("_p2h", Y.SHIFT)):
                a = k * Y.PIECE + th - HALF_W + d
                q = ridge(vid, a, seg, O, start, th) if 0 <= a and a + 2 * HALF_W <= Y.n_hours(vid) * Y.PIECE else None
                r[f"z{name}"] = round(q[0], 2) if q else np.nan
                if not name and q:
                    r["f0_hz"], r["shift_s"] = q[1], q[2]
            rows.append(r)
    return rows


def case(spec, pos):
    vid, k, hexid = spec.split(":")
    k = int(k)
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    c = H.loho_clocks(vid, k)["true"]
    start = Y.P["t_start"] + k * Y.PIECE + c
    out = {}
    for p in pos:
        off = pos_offset(p)
        O = np.array([off[0], off[1], 1.5])
        segs = [s for s in Y.P["jets"] + Y.P["props"] if s.hex == hexid]
        seg, h, alt, sl, th = H.passes_at(H.candidates(segs, start - c, Y.PIECE, c), O, start, Y.PIECE)[0]
        q = ridge(vid, k * Y.PIECE + th - HALF_W, seg, O, start, th)
        out[p] = dict(clock_s=c, cpa_m=round(h), slant_m=round(sl), alt_m=round(alt), th_s=round(th, 1), z=round(q[0], 2), f0_hz=q[1], shift_s=q[2])
        print(p, out[p], "bright by shift", dict(zip(SH[::2], np.round(q[3][::2], 2))), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="truth", choices=["truth", "fit", "old"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--case", default="")
    a = ap.parse_args()
    Y.configure("nyc20")
    if a.case:
        case(a.case, ("old", "fit", "truth"))
        return
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = sum(pool.map(jets_stream, [(v, a.pos) for v in Y.KEEP]), [])
    D = pd.DataFrame(rows)
    D.to_csv(T.OUT / f"jet_residuals_{a.pos}.csv", index=False)
    D["kept"] = (D.z > Z_MIN) & (D.z > D[["z_m2h", "z_p2h"]].max(1).fillna(-np.inf) + Z_MARGIN)
    K = D[D.kept]
    print(f"{len(D)} low close jet passes, {len(K)} kept; shift median {K.shift_s.median():+.1f} s, sd {K.shift_s.std():.1f} s, "
          f"IQR {K.shift_s.quantile(.25):+.1f}..{K.shift_s.quantile(.75):+.1f} s")
    print(K.groupby("id").shift_s.agg(["size", "median", "std", "min", "max"]).to_string())


if __name__ == "__main__":
    main()
