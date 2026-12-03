"""Confusion table (TP / FP / TN / FN) of the local-contrast tonal test on one nyc20 stream, with per-flight clock
slack +-1 s and +-4 s.

Positive run: the true camera position at the corrected clock (leave-one-hour-out - per-stream jet residual, as
archive/youtube_nyc_jointfit). Every close low pass (slant <= 1.5 km, altitude <= 1.5 km) is tested; its label comes from a
human annotation file (--labels, json {hex_thvideo: "pos" | "neg" | "unsure"}, untracked, under data/youtube/).
Unlabelled passes are reported but not scored.
Negative run: the same audio with the ADS-B one hour later (+3600 s), and the camera placed at the best point of a
+-R m square around the truth (step G): the point with the most heard passes (ties: highest sum of z), chosen per
slack. Every pass heard there is a false positive, every other one a true negative.
heard = z > the per-class threshold of that slack (95 % of wrong moments, from contrast_passes / _loho1).

Output: --out DIR/passes.csv, summary.json (offsets in m, no coordinates).
Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_confusion.py --id 81zxtE82Eik --labels FILE --out DIR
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
import youtube_nyc_shift as S  # noqa: E402
from earshot import contrast as CT  # noqa: E402

CL = np.arange(-4.0, 4.0 + 1e-6, 0.5)
SLACKS = {1: np.abs(CL) <= 1.0 + 1e-6, 4: np.ones(len(CL), bool)}
THR = {1: {"jet": 6.22, "prop": 11.49, "rotor": 13.37, "other": 11.49},
       4: {"jet": 7.0, "prop": 12.66, "rotor": 14.19, "other": 12.26}}
WRONG_S = 3600.0


def zgrid(sp, seg, O, start, pts):
    """z over (point, clock offset) for one pass, NaN where no window."""
    cls = Y.cls_of(seg.type)
    win = CT.SETTINGS.get(cls, CT.SETTINGS["other"])["window"]
    F0, nh = CT.f0_grid(cls, seg.type)
    G = np.full((len(pts), len(CL)), np.nan)
    for i, (dx, dy) in enumerate(pts):
        w = CT._window(sp, seg, O + [dx, dy, 0.0], start, win)
        if w is None:
            continue
        Z = CT.contrast_z_numba(sp, w[0], w[1], F0, nh, CL)
        with np.errstate(all="ignore"):
            G[i] = np.nanmax(np.where(np.isfinite(Z), Z, -np.inf), 1)
    G[~np.isfinite(G)] = np.nan
    return G


def best_at(sp, seg, O, start, m):
    """(z, f0, clock shift) of one pass at one point, over the clock offsets in mask m."""
    cls = Y.cls_of(seg.type)
    win = CT.SETTINGS.get(cls, CT.SETTINGS["other"])["window"]
    F0, nh = CT.f0_grid(cls, seg.type)
    w = CT._window(sp, seg, O, start, win)
    if w is None:
        return np.nan, np.nan, np.nan
    Z = np.asarray(CT.contrast_z_numba(sp, w[0], w[1], F0, nh, CL[m]), float)
    if not np.isfinite(Z).any():
        return np.nan, np.nan, np.nan
    i, j = np.unravel_index(np.nanargmax(Z), Z.shape)
    return float(Z[i, j]), float(F0[j]), float(CL[m][i])


def close(segs, O, start):
    out = []
    for seg, cpa, alt, slant, th in H.passes_at(segs, O, start, Y.PIECE):
        if slant <= 1500.0 and alt <= 1500.0:
            out.append((seg, slant, th))
    return out


def hour(job):
    vid, k, sh, R, G = job
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    off = J.pos_offset("truth")
    O0 = np.array([off[0], off[1], 1.5])
    t0 = Y.P["t_start"] + k * Y.PIECE
    cc = H.loho_clocks(vid, k)["true"] - sh
    segs = Y.P["props"] + Y.P["jets"]
    sp = CT.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
    rows = []
    # positive run
    start = t0 + cc
    for seg, slant, th in close(H.candidates(segs, t0, Y.PIECE, cc), O0, start):
        Z = zgrid(sp, seg, O0, start, [(0.0, 0.0)])[0]
        f01, f04 = best_at(sp, seg, O0, start, SLACKS[1])[1], best_at(sp, seg, O0, start, SLACKS[4])[1]
        rows.append(dict(f0_1=f01, f0_4=f04, run="true", hour=k, hex=seg.hex, cls=Y.cls_of(seg.type), slant_m=round(slant),
                         th_video_s=round(k * Y.PIECE + th, 1), dx=0, dy=0,
                         **{f"z{s}": float(np.nanmax(Z[m])) if np.isfinite(Z[m]).any() else np.nan for s, m in SLACKS.items()},
                         **{f"shift{s}": float(CL[m][np.nanargmax(Z[m])]) if np.isfinite(Z[m]).any() else np.nan
                            for s, m in SLACKS.items()}))
    # negative run: ADS-B one hour later, best point of the square
    d = np.arange(-R, R + 1e-6, G)
    pts = [(x, y) for x in d for y in d]
    startw = start + WRONG_S
    cand = H.candidates(segs, t0, Y.PIECE, cc + WRONG_S)
    tests = []  # (seg, Zgrid) for every pass close to any point
    seen = set()
    for dx, dy in pts[:: max(1, len(pts) // 25)] + [(R, R), (-R, -R), (R, -R), (-R, R)]:
        for seg, *_ in close(cand, O0 + [dx, dy, 0.0], startw):
            if seg.hex not in seen:
                seen.add(seg.hex)
                tests.append((seg, zgrid(sp, seg, O0, startw, pts)))
    for s, m in SLACKS.items():
        if not tests:
            break
        Zs = np.array([np.nanmax(np.where(np.isfinite(Zg[:, m]), Zg[:, m], -np.inf), 1) for _, Zg in tests])
        thr = np.array([THR[s].get(Y.cls_of(seg.type), THR[s]["other"]) for seg, _ in tests])[:, None]
        # a pass counts at a point only if it is a close low pass there
        ok = np.zeros_like(Zs, bool)
        for i, (dx, dy) in enumerate(pts):
            hx = {seg.hex for seg, *_ in close(cand, O0 + [dx, dy, 0.0], startw)}
            ok[:, i] = [seg.hex in hx for seg, _ in tests]
        Zs = np.where(ok & np.isfinite(Zs), Zs, -np.inf)
        nh = (Zs > thr).sum(0)
        sz = np.where(np.isfinite(Zs), Zs, 0).sum(0)
        b = int(np.lexsort((sz, nh))[-1])
        Ob = O0 + [pts[b][0], pts[b][1], 0.0]
        info = {sg.hex: (sl, th) for sg, sl, th in close(cand, Ob, startw)}
        for (seg, _), o in zip(tests, ok[:, b]):
            if o:
                z, f0, shf = best_at(sp, seg, Ob, startw, m)
                rows.append(dict(run=f"wrong{s}", hour=k, hex=seg.hex, cls=Y.cls_of(seg.type), dx=pts[b][0], dy=pts[b][1],
                                 slant_m=round(info[seg.hex][0]), th_video_s=round(k * Y.PIECE + info[seg.hex][1], 1),
                                 **{f"z{s}": z, f"f0_{s}": f0, f"shift{s}": shf}))
    del sp
    print(vid, k, len(rows), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="81zxtE82Eik")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--R", type=float, default=1000.0)
    ap.add_argument("--G", type=float, default=100.0)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    Y.configure("nyc20")
    Y.load(a.id, audio=False)
    sh = S.stream_shifts()[a.id]
    jobs = [(a.id, k, sh, a.R, a.G) for k in range(Y.n_hours(a.id))]
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = sum(pool.map(hour, jobs, chunksize=1), [])
    df = pd.DataFrame(rows)
    lab = json.load(open(a.labels))
    T = df[df.run == "true"].copy()

    def label(r):
        c = [v for key, v in lab.items() if key.split("_")[0] == r.hex and abs(float(key.split("_")[1]) - r.th_video_s) < 60]
        return c[0] if c else ""
    T["label"] = T.apply(label, axis=1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = {}
    for s in SLACKS:
        T[f"heard{s}"] = T[f"z{s}"] > T.cls.map(THR[s])
        L = T[T.label.isin(["pos", "neg"])]
        W = df[df.run == f"wrong{s}"]
        W_heard = W[f"z{s}"] > W.cls.map(THR[s])
        summ[f"slack_{s}s"] = dict(
            TP=int((L[f"heard{s}"] & (L.label == "pos")).sum()), FN=int((~L[f"heard{s}"] & (L.label == "pos")).sum()),
            FP_labelled=int((L[f"heard{s}"] & (L.label == "neg")).sum()), TN_labelled=int((~L[f"heard{s}"] & (L.label == "neg")).sum()),
            unsure_heard=int(T[(T.label == "unsure")][f"heard{s}"].sum()), unlabelled=int((T.label == "").sum()),
            wrong_FP=int(W_heard.sum()), wrong_TN=int((~W_heard).sum()),
            wrong_best_offsets_m=sorted({(int(x), int(y)) for x, y in zip(W.dx, W.dy)}))
    pd.concat([T, df[df.run != "true"]]).to_csv(out / "passes.csv", index=False)
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
