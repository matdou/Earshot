"""Ablation of the local-contrast tonal test (youtube_nyc_contrast) on the nyc20 batch, true position, corrected clock.

Factors (1 = as in youtube_nyc_contrast, 0 = older choice):
 A local contrast: 1 = per-frame on-curve minus off-band +-[d/2, d], mean/sd*sqrt(n), max over f0;
                   0 = mean on-curve log power per f0, z = (best - median over f0) / sd over f0 (jet_z / ztest style).
 B distance window: 1 = frames with slant < max(1500 m, 2 x CPA slant); 0 = fixed +-40 s around CPA.
 C clock slack: 1 = max over shift -4..+4 s (0.5 s); 0 = shift 0.
All 8 variants from one decode per hour; the same max is taken at wrong moments and nulls. Threshold per stream and class
= 95th percentile at the 8 wrong moments (pooled per class if < 30). Heard = tonal only (loud_mid OR-ed in a 2nd table
for 000 and 111). Output: results/youtube_nyc20/ablation_contrast.csv, ablation_contrast.json.

Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_ablation.py [--procs 4] [--ids a,b]
"""
import argparse
import itertools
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
import youtube_nyc_contrast as K  # noqa: E402
import youtube_nyc_diagnose as N  # noqa: E402
import youtube_nyc_jets as J  # noqa: E402
import youtube_nyc_shift as S  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.score import predict_curve  # noqa: E402

COMBOS = ["".join(p) for p in itertools.product("01", repeat=3)]
FIX_W = 40.0


def variants(sp, seg, O, start, cls):
    """{combo: z} for the 8 ablation variants (NaN if not enough frames)."""
    out = {c: np.nan for c in COMBOS}
    tseg = L.trim(seg, O, half=600.0)
    if len(tseg.t) < 3:
        return out
    dt = sp.t[1] - sp.t[0]
    tw0 = sp.t[(sp.t > (tseg.t[0] - start) - 45) & (sp.t < (tseg.t[-1] - start) + 45)]
    if len(tw0) < 8:
        return out
    lr, rng = predict_curve(tseg, O, start, tw0, c=L.C)
    ok0 = np.isfinite(lr) & np.isfinite(rng)
    if ok0.sum() < 8:
        return out
    tc = tw0[ok0][int(np.nanargmin(np.where(ok0, rng, np.inf)[ok0]))]
    lim = max(1500.0, 2 * float(np.nanmin(rng[ok0])))
    win = {"1": ok0 & (rng < lim) & (tw0 > (tseg.t[0] - start) - 5) & (tw0 < (tseg.t[-1] - start) + 15),
           "0": ok0 & (np.abs(tw0 - tc) <= FIX_W)}
    F0, nh = K.f0_grid(cls, seg.type)
    hh = np.arange(1, nh + 1)
    d = np.minimum(60.0, 0.45 * F0)[:, None, None]
    for b, okb in win.items():
        tw, r = tw0[okb], np.exp(lr[okb])
        if len(tw) < 8:
            continue
        best = {("1", "1"): -np.inf, ("1", "0"): np.nan, ("0", "1"): -np.inf, ("0", "0"): np.nan}
        for s in K.SHIFTS:
            ti = np.rint((tw + s - sp.t[0]) / dt).astype(int)
            m = (ti >= 0) & (ti < len(sp.t))
            if m.sum() < 8:
                continue
            ti_, r_ = ti[m], r[m]
            fb = F0[:, None, None] * hh[None, :, None] * r_[None, None, :] / sp.df
            lo1, lo2 = np.rint(fb - d / sp.df).astype(int), np.rint(fb - d / 2 / sp.df).astype(int)
            hi1, hi2 = np.rint(fb + d / 2 / sp.df).astype(int), np.rint(fb + d / sp.df).astype(int)
            valid = (lo1 >= 1) & (hi2 < sp.nf - 1)
            fi = np.clip(np.rint(fb).astype(int), 0, sp.nf - 1)
            lo1, lo2, hi1, hi2 = (np.clip(a, 0, sp.nf - 1) for a in (lo1, lo2, hi1, hi2))
            T = ti_[None, None, :]
            on = sp.P[T, fi]
            offs = (sp.C[T, lo2 + 1] - sp.C[T, lo1] + sp.C[T, hi2 + 1] - sp.C[T, hi1]) / np.maximum(lo2 - lo1 + hi2 - hi1 + 2, 1)
            nmin = max(8, 0.6 * len(ti_))
            with np.errstate(invalid="ignore", divide="ignore"):
                cf = np.nanmean(np.where(valid, on - offs, np.nan), 1)
                n = np.isfinite(cf).sum(1)
                zA = np.nanmean(cf, 1) / np.maximum(np.nanstd(cf, 1), 1e-3) * np.sqrt(n)
                zA[n < nmin] = np.nan
                of = np.nanmean(np.where(valid, on, np.nan), 1)
                bv = np.nanmean(of, 1)
                bv[np.isfinite(of).sum(1) < nmin] = np.nan
                zO = (np.nanmax(bv) - np.nanmedian(bv)) / np.nanstd(bv) if np.isfinite(bv).sum() >= 3 else np.nan
                zA = np.nanmax(zA) if np.isfinite(zA).any() else np.nan
            for a, z in (("1", zA), ("0", zO)):
                if np.isfinite(z):
                    best[(a, "1")] = max(best[(a, "1")], float(z))
                    if s == 0:
                        best[(a, "0")] = float(z)
        for (a, c), z in best.items():
            out[a + b + c] = z if np.isfinite(z) else np.nan
    return out



def stream(job):
    vid, sh = job
    from earshot import rotor
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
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
        sp = K.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, K.FS))
        for (hx, tag), (seg, alt, sl, th, start) in sel.items():
            cls = Y.cls_of(seg.type)
            z = variants(sp, seg, O, start, cls)
            i = int(np.clip((k * Y.PIECE + th) / rotor.HOP, 0, len(E["loud_mid"]) - 1))
            rows.append(dict(id=vid, hour=k, hex=hx, type=seg.type, cls=cls, tag=tag, slant_m=round(sl), alt_m=round(alt),
                             th_s=round(th, 1), loud_mid=bool(E["loud_mid"][i] >= thr_mid), **{f"z{c}": v for c, v in z.items()}))
        del sp
    print(vid, len(rows), flush=True)
    return rows


def thresholds(D, col):
    cal = D[D.tag.str.startswith("cal")]
    thr = pd.Series(np.nan, index=D.index)
    for cls, g in cal.groupby("cls"):
        pooled = float(np.nanpercentile(g[col], 95))
        t = {v: (float(np.nanpercentile(q[col], 95)) if q[col].notna().sum() >= 30 else pooled) for v, q in g.groupby("id")}
        m = D.cls == cls
        thr[m] = D.loc[m, "id"].map(t).fillna(pooled)
    return (D[col] > thr).fillna(False)


def table(D, det, combo):
    out = []
    for c in ["rotor", "prop", "jet", "all"]:
        q = D if c == "all" else D[D.cls == c]
        t, n = q[q.tag == "true"], q[q.tag.isin(["m2h", "p2h"])]
        nr = float(n[det].mean())
        out.append(dict(combo=combo, A=combo[0], B=combo[1], C=combo[2], cls=c, passes=len(t), heard=int(t[det].sum()),
                        null_rate=round(nr, 3), above_chance=round(float(t[det].sum() - len(t) * nr), 1)))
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
        D = pd.DataFrame(sum(pool.map(stream, jobs, chunksize=1), []))
    rows, rows_lm = [], []
    for c in COMBOS:
        D[f"h{c}"] = thresholds(D, f"z{c}")
        rows += table(D, f"h{c}", c)
        if c in ("000", "111"):
            D[f"hl{c}"] = D[f"h{c}"] | D.loud_mid
            rows_lm += table(D, f"hl{c}", c)
    T = pd.DataFrame(rows)
    T.to_csv(H.OUT / "ablation_contrast.csv", index=False)
    D[~D.tag.str.startswith("cal")].to_csv(Y.WORK / "ablation_contrast_passes.csv", index=False)
    json.dump(dict(rule=__doc__, tonal_only=rows, with_loud_mid=rows_lm), open(H.OUT / "ablation_contrast.json", "w"), indent=1)
    print(T.pivot(index="combo", columns="cls", values="above_chance").to_string())
    print(pd.DataFrame(rows_lm).to_string())


if __name__ == "__main__":
    main()
