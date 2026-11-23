"""Unified local-contrast tonal test on the nyc20 batch (all classes, one function), at the TRUE camera position and the
corrected stream clock of youtube_nyc_shift (loho clock - per-stream jet residual).

Per pass: predicted Doppler ratio r(t) at the true position; frames where slant < max(1500 m, 2 x CPA slant). Per f0
candidate and clock slack s (-4..+4 s, 0.5 s step): on = mean log power along h*f0*r(t+s) (nearest bin, 8 kHz
spectrogram, 3.9 Hz bins, 0.128 s hop, per-bin median removed), off = mean log power at the same frames in the bands
+-[d/2, d] around each harmonic, d = min(60 Hz, 0.45 f0) (never reaching the next harmonic). Per-frame contrast
c = on - off; statistic per (f0, s) = mean(c) / sd(c) * sqrt(n frames); z_contrast = max over (f0, s).
f0 grids (2 % log steps): jets one line 300-2000 Hz; props blade pass (earshot.adsb.blade_pass_range) +-15 %, 6
harmonics (unknown type: 40-300 Hz); rotors and others 60-800 Hz, 3 harmonics.
Threshold per stream and class: 95th percentile of z_contrast at 8 wrong moments (5 % false alarm; pooled per class
if < 30). Heard = z_contrast > thr or loud_mid. Above chance via the +-2 h nulls.
Output: results/youtube_nyc20/contrast_passes.csv, contrast_summary.json. Audio decoded in memory only.

Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_contrast.py [--procs 4] [--ids a,b]
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import youtube_eval as Y  # noqa: E402
import youtube_heard as H  # noqa: E402
import youtube_nyc_diagnose as N  # noqa: E402
import youtube_nyc_jets as J  # noqa: E402
import youtube_nyc_shift as S  # noqa: E402
from earshot import adsb  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.score import predict_curve  # noqa: E402

FS, NPER, HOP = 8000, 2048, 1024
SHIFTS = np.arange(-4.0, 4.0 + 1e-6, 0.5)
STEP = 1.02


def grid(lo, hi):
    return lo * STEP ** np.arange(int(np.log(hi / lo) / np.log(STEP)) + 1)


def f0_grid(cls, typ):
    if cls == "jet":
        return grid(300.0, 2000.0), 1
    if cls == "prop":
        b = adsb.blade_pass_range(typ)
        return (grid(b[0] / 1.15, b[1] * 1.15) if b else grid(40.0, 300.0)), 6
    return grid(60.0, 800.0), 3


class Spec:
    def __init__(self, x):
        f, t, Z = signal.spectrogram(x, FS, nperseg=NPER, noverlap=NPER - HOP)
        P = np.log(Z.T.astype(np.float32) + 1e-14)
        P -= np.median(P, 0, keepdims=True)
        self.t, self.df, self.P = t, f[1] - f[0], P
        self.C = np.concatenate([np.zeros((len(t), 1), np.float32), np.cumsum(P, 1, dtype=np.float32)], 1)
        self.nf = P.shape[1]


def contrast(sp, seg, O, start, cls):
    """(z, f0, shift) of the local-contrast tonal test, NaN if fewer than 8 usable frames."""
    tseg = L.trim(seg, O, half=600.0)
    if len(tseg.t) < 3:
        return np.nan, np.nan, np.nan
    dt = sp.t[1] - sp.t[0]
    tw = sp.t[(sp.t > (tseg.t[0] - start) - 5) & (sp.t < (tseg.t[-1] - start) + 15)]
    if len(tw) < 8:
        return np.nan, np.nan, np.nan
    lr, rng = predict_curve(tseg, O, start, tw, c=L.C)
    ok = np.isfinite(lr) & np.isfinite(rng)
    if ok.sum() < 8:
        return np.nan, np.nan, np.nan
    lim = max(1500.0, 2 * float(np.nanmin(rng)))
    ok &= rng < lim
    tw, r = tw[ok], np.exp(lr[ok])
    if len(tw) < 8:
        return np.nan, np.nan, np.nan
    F0, nh = f0_grid(cls, seg.type)
    hh = np.arange(1, nh + 1)
    best = (-np.inf, np.nan, np.nan)
    for s in SHIFTS:
        ti = np.rint((tw + s - sp.t[0]) / dt).astype(int)
        m = (ti >= 0) & (ti < len(sp.t))
        if m.sum() < 8:
            continue
        ti_, r_ = ti[m], r[m]
        fr = F0[:, None, None] * hh[None, :, None] * r_[None, None, :]  # G x H x T
        d = np.minimum(60.0, 0.45 * F0)[:, None, None]
        fb = fr / sp.df
        lo1, lo2 = np.rint(fb - d / sp.df).astype(int), np.rint(fb - d / 2 / sp.df).astype(int)
        hi1, hi2 = np.rint(fb + d / 2 / sp.df).astype(int), np.rint(fb + d / sp.df).astype(int)
        valid = (lo1 >= 1) & (hi2 < sp.nf - 1)
        fi = np.clip(np.rint(fb).astype(int), 0, sp.nf - 1)
        lo1, lo2, hi1, hi2 = (np.clip(a, 0, sp.nf - 1) for a in (lo1, lo2, hi1, hi2))
        T = ti_[None, None, :]
        on = sp.P[T, fi]
        offs = (sp.C[T, lo2 + 1] - sp.C[T, lo1] + sp.C[T, hi2 + 1] - sp.C[T, hi1]) / np.maximum(lo2 - lo1 + hi2 - hi1 + 2, 1)
        c = np.where(valid, on - offs, np.nan)
        cf = np.nanmean(c, 1)  # G x T (mean over harmonics)
        n = np.isfinite(cf).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.nanmean(cf, 1) / np.maximum(np.nanstd(cf, 1), 1e-3) * np.sqrt(n)
        z[n < max(8, 0.6 * len(ti_))] = np.nan
        if np.isfinite(z).any():
            j = int(np.nanargmax(z))
            if z[j] > best[0]:
                best = (float(z[j]), float(F0[j]), float(s))
    return best if np.isfinite(best[0]) else (np.nan, np.nan, np.nan)


def stream(job):
    vid, sh = job
    from earshot import rotor
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    E, _ = Y.rotor_timeline(vid)
    thr_mid = json.load(open(Y.WORK / vid / "rotor_result.json"))["thr"]["loud_mid"]
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    segs = Y.P["props"] + Y.P["jets"]
    rows = []
    for k in range(Y.n_hours(vid)):
        c = H.loho_clocks(vid, k)
        t0 = Y.P["t_start"] + k * Y.PIECE
        clocks = [("true", c["true"] - sh), ("m2h", c["m2h"] - sh), ("p2h", c["p2h"] - sh)]
        clocks += [(f"cal{int(q)}", c["true"] - sh + q) for q in H.CAL]
        sel = {}
        for tag, cc in clocks:
            for seg, h, alt, sl, th in H.passes_at(H.candidates(segs, t0, Y.PIECE, cc), O, t0 + cc, Y.PIECE):
                if sl < S.SLANT and alt <= Y.LOW_M:
                    sel[(seg.hex, tag)] = (seg, alt, sl, th, t0 + cc)
        if not sel:
            continue
        sp = Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, FS))
        for (hx, tag), (seg, alt, sl, th, start) in sel.items():
            cls = Y.cls_of(seg.type)
            z, f0, s = contrast(sp, seg, O, start, cls)
            i = int(np.clip((k * Y.PIECE + th) / rotor.HOP, 0, len(E["loud_mid"]) - 1))
            rows.append(dict(id=vid, hour=k, hex=hx, type=seg.type, cls=cls, tag=tag, shift_s=sh, slant_m=round(sl),
                             alt_m=round(alt), th_s=round(th, 1), t_video_s=round(k * Y.PIECE + th, 1), z_contrast=z,
                             f0_contrast=f0, shift_contrast=s, loud_mid=bool(E["loud_mid"][i] >= thr_mid)))
        del sp
    print(vid, sh, len(rows), flush=True)
    return rows


def thresholds(D):
    cal = D[D.tag.str.startswith("cal")]
    D["thr_contrast"] = np.nan
    for cls, g in cal.groupby("cls"):
        pooled = float(np.nanpercentile(g.z_contrast, 95))
        thr = {v: (float(np.nanpercentile(q.z_contrast, 95)) if q.z_contrast.notna().sum() >= 30 else pooled) for v, q in g.groupby("id")}
        m = D.cls == cls
        D.loc[m, "thr_contrast"] = D.loc[m, "id"].map(thr).fillna(pooled)
    D["heard_contrast"] = (D.z_contrast > D.thr_contrast).fillna(False) | D.loud_mid
    D["heard_contrast_tonal"] = (D.z_contrast > D.thr_contrast).fillna(False)
    return D


def counts(D, det):
    out = {}
    for c in sorted(D.cls.unique()) + ["all"]:
        q = D[(D.cls == c) if c != "all" else np.ones(len(D), bool)]
        t, n = q[q.tag == "true"], q[q.tag.isin(["m2h", "p2h"])]
        nr = float(n[det].mean()) if len(n) else np.nan
        out[c] = dict(passes=len(t), heard=int(t[det].sum()), null=f"{int(n[det].sum())}/{len(n)}", null_rate=round(nr, 3),
                      above_chance=round(float(t[det].sum() - len(t) * nr), 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    Y.configure("nyc20")
    sh = S.stream_shifts()
    ids = [x for x in a.ids.split(",") if x]
    jobs = [(v, s) for v, s in sh.items() if not ids or v in ids]
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = sum(pool.map(stream, jobs, chunksize=1), [])
    D = thresholds(pd.DataFrame(rows))
    D[~D.tag.str.startswith("cal")].to_csv(H.OUT / "contrast_passes.csv", index=False)
    res = dict(rule=__doc__, thresholds_median={c: round(float(g.groupby("id").thr_contrast.first().median()), 2)
                                                for c, g in D.groupby("cls")},
               heard={"contrast or loud_mid": counts(D, "heard_contrast"), "contrast only": counts(D, "heard_contrast_tonal")})
    json.dump(res, open(H.OUT / "contrast_summary.json", "w"), indent=1, default=float)
    print(json.dumps(res["heard"], indent=1), json.dumps(res["thresholds_median"]))


if __name__ == "__main__":
    main()
