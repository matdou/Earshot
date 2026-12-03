"""Clock scan at the true camera position with NO per-flight slack: one clock offset c for every aircraft, scanned over
+-SPAN s (step 0.5 s) around the corrected clock (leave-one-hour-out - per-stream jet residual), for one nyc20 stream.

Per hour and block of 60 s (block start B), the windows of the close low passes (slant <= 1.5 km, alt <= 1.5 km) at
clock B are computed once and the contrast z (earshot.contrast, max over the class f0 grid) is evaluated at
c = B + s, s in [-30, 30) s; each (pass, c) comes from exactly one block.
Thresholds (slack 0): per class, the 95th percentile of z over all (pass, c) with |c| > 120 s (wrong clocks).
Score of c = number of passes heard (z > threshold) at c; reported for one hour and for all hours (same c), with the
best and second best c (second best >= 5 s from the best), and the TP / FN / FP / TN table at the best c against the
human labels (--labels, untracked). Chance = mean heard per hour at |c| > 120 s.

Cache: data/youtube/eval_nyc20/<id>/h<k>/clockscan.npz. Output: --out DIR/summary.json, score.csv, passes_best.csv.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_clockscan.py --labels FILE --out DIR [--id ..] [--span 10800]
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

STEP, BLK = 0.5, 60.0
SL = np.arange(-BLK / 2, BLK / 2, STEP)


def hour(job):
    vid, k, sh, span = job
    f = Y.hour_dir(vid, k) / f"clockscan_{int(span)}.npz"
    if f.exists():
        return f
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    t0 = Y.P["t_start"] + k * Y.PIECE
    cc = H.loho_clocks(vid, k)["true"] - sh
    segs = Y.P["props"] + Y.P["jets"]
    sp = CT.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
    C = np.arange(-span, span, STEP)
    keys, Z = {}, []  # (hex, cls, th) -> row
    for B in np.arange(-span + BLK / 2, span, BLK):
        start = t0 + cc + B
        for seg, cpa, alt, slant, th in H.passes_at(H.candidates(segs, t0, Y.PIECE, cc + B), O, start, Y.PIECE):
            if slant > 1500.0 or alt > 1500.0:
                continue
            cls = Y.cls_of(seg.type)
            win = CT.SETTINGS.get(cls, CT.SETTINGS["other"])["window"]
            w = CT._window(sp, seg, O, start, win)
            if w is None:
                continue
            F0, nh = CT.f0_grid(cls, seg.type)
            z = np.asarray(CT.contrast_z_numba(sp, w[0], w[1], F0, nh, -SL), float)  # slack s means clock B - s
            with np.errstate(all="ignore"):
                z = np.nanmax(np.where(np.isfinite(z), z, -np.inf), 1)
            key = (seg.hex, cls, round(float(seg.t[0])))
            if key not in keys:
                keys[key] = len(Z)
                Z.append(np.full(len(C), np.nan, np.float32))
            i0 = int(round((B - BLK / 2 + span) / STEP))
            Z[keys[key]][i0:i0 + len(SL)] = np.where(np.isfinite(z), z, np.nan)
    del sp
    np.savez_compressed(f, Z=np.array(Z, np.float32).reshape(-1, len(C)), C=C, hex=np.array([x[0] for x in keys], str),
                        cls=np.array([x[1] for x in keys], str))
    print(vid, k, len(Z), "passes", flush=True)
    return f


def best2(sc, C, gap=5.0):
    i = int(np.argmax(sc))
    m = np.abs(C - C[i]) >= gap
    j = int(np.flatnonzero(m)[np.argmax(sc[m])])
    return dict(best_c=float(C[i]), best=float(sc[i]), second_c=float(C[j]), second=float(sc[j]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="81zxtE82Eik")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--span", type=float, default=10800.0)
    ap.add_argument("--hour", type=int, default=6, help="the single hour reported alone")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    Y.configure("nyc20")
    Y.load(a.id, audio=False)
    sh = S.stream_shifts()[a.id]
    nh = Y.n_hours(a.id)
    with mp.get_context("fork").Pool(a.procs) as pool:
        files = pool.map(hour, [(a.id, k, sh, a.span) for k in range(nh)], chunksize=1)
    R = [np.load(f) for f in files]
    C = R[0]["C"]
    far = np.abs(C) > 120.0
    thr = {}
    for cl in sorted({c for r in R for c in r["cls"]}):
        v = np.concatenate([r["Z"][r["cls"] == cl][:, far].ravel() for r in R])
        v = v[np.isfinite(v)]
        thr[cl] = float(np.percentile(v, 95)) if len(v) > 100 else np.inf
    heard = [np.nan_to_num(r["Z"], nan=-np.inf) > np.array([thr[c] for c in r["cls"]])[:, None] for r in R]
    score_h = np.array([h.sum(0) for h in heard])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tot = score_h.sum(0)
    summ = dict(thresholds_slack0=thr, step_s=STEP, span_s=a.span,
                one_hour=dict(hour=a.hour, **best2(score_h[a.hour].astype(float), C),
                              chance=float(score_h[a.hour][far].mean())),
                all_hours=dict(**best2(tot.astype(float), C), chance=float(tot[far].mean())))
    pd.DataFrame({"c_s": C, "all_hours": tot, **{f"h{k}": score_h[k] for k in range(nh)}}).to_csv(out / "score.csv", index=False)
    # confusion at the best clock of all hours, slack 0
    cb = summ["all_hours"]["best_c"]
    ib = int(np.argmin(np.abs(C - cb)))
    lab = json.load(open(a.labels))
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    segs = Y.P["props"] + Y.P["jets"]
    rows = []
    for k in range(nh):
        t0 = Y.P["t_start"] + k * Y.PIECE
        cc = H.loho_clocks(a.id, k)["true"] - sh + cb
        idx = {hx: i for i, hx in enumerate(R[k]["hex"])}
        for seg, cpa, alt, slant, th in H.passes_at(H.candidates(segs, t0, Y.PIECE, cc), O, t0 + cc, Y.PIECE):
            if slant > 1500.0 or alt > 1500.0 or seg.hex not in idx:
                continue
            i = idx[seg.hex]
            z = float(R[k]["Z"][i, ib])
            tv = k * Y.PIECE + th
            cand = [v for key, v in lab.items() if key.split("_")[0] == seg.hex and abs(float(key.split("_")[1]) - tv) < 60]
            rows.append(dict(hour=k, hex=seg.hex, cls=R[k]["cls"][i], th_video_s=round(tv, 1), z0=z,
                             heard0=bool(z > thr[R[k]["cls"][i]]), label=cand[0] if cand else ""))
    P = pd.DataFrame(rows)
    P.to_csv(out / "passes_best.csv", index=False)
    L = P[P.label.isin(["pos", "neg"])]
    summ["confusion_at_best_c"] = dict(
        c_s=cb, TP=int((L.heard0 & (L.label == "pos")).sum()), FN=int((~L.heard0 & (L.label == "pos")).sum()),
        FP=int((L.heard0 & (L.label == "neg")).sum()), TN=int((~L.heard0 & (L.label == "neg")).sum()),
        heard_all=int(P.heard0.sum()), passes_all=len(P))
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
