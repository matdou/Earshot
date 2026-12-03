"""Joint position + clock fit of the nyc20 camera from the local-contrast tonal test (earshot.contrast): how well does
the audio alone pin where and when?

Per stream and hour (audio decoded in memory, 8 kHz): for every selected pass, the contrast z (max over the class f0
grid, per-class window: earshot.contrast.SETTINGS) at every point of a grid of +-600 m (50 m step) around the true
position (cams.json nyc_spuyten_duyvil_truth) x every clock offset -10..+10 s (0.5 s) on top of the corrected clock
of youtube_nyc_contrast (leave-one-hour-out clock - per-stream jet residual), i.e. contrast_z_numba with the slack
array = the clock grid (no extra slack). A point where a pass has no usable window (or z NaN) gets that pass's own
minimum over the grid (no credit; the pass is kept, and the number of filled points is reported).
Score of a point = sum over selected passes of z.

Pass selection (youtube_nyc_contrast, contrast_passes.csv, tonal heard only, never loud_mid):
  S1 "truth":    heard at truth (tag true). Biased towards truth: a pass is chosen because its noise or line peaks there.
  S2 "oldguess": heard from the old first guess (tag true_oldguess, 300 m from truth), truth-blind; biased towards the
                 old guess instead, so a fit that still lands at the building is not an artefact of the selection.
Thresholds are per stream and class from wrong moments (all hours); no hour is used to pick its own threshold.

Fit (offsets in m east / north of truth, clock in s; no coordinates written):
  per stream: argmax over (x, y, clock); leave-one-hour-out: the same with each hour left out (spread of the
  position and clock), and the clock at the truth point from the other hours (--> loho_clocks.json for
  youtube_nyc_contrast --clocks, as an offset added to the recording start, i.e. minus the clock above: an hour's
  clock never uses its own audio). clock_s > 0: the sound arrives later than predicted.
  pooled: sum over streams of (max over each stream's own clock), argmax over (x, y).
Cache: data/youtube/eval_nyc20/<id>/h<k>/jointfit.npz. Output: results/youtube_nyc20/jointfit.json, jointfit_streams.csv,
loho_clocks.json.

Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_jointfit.py grid [--procs 4] [--ids a,b] | fit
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

D = np.arange(-600.0, 600.0 + 1e-6, 50.0)
CL = np.arange(-10.0, 10.0 + 1e-6, 0.5)
SELS = {"truth": "true", "oldguess": "true_oldguess"}
cache = lambda vid, k: Y.hour_dir(vid, k) / "jointfit.npz"  # noqa: E731


def hour(job):
    vid, k, sh, force = job
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    f = cache(vid, k)
    if f.exists() and not force:
        return vid, k, int(len(np.load(f)["hex"]))
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    P = pd.read_csv(H.OUT / "contrast_passes.csv")
    P = P[(P.id == vid) & (P.hour == k) & P.tag.isin(list(SELS.values())) & P.heard_contrast]
    off = J.pos_offset("truth")
    O0 = np.array([off[0], off[1], 1.5])
    t0 = Y.P["t_start"] + k * Y.PIECE
    cc = H.loho_clocks(vid, k)["true"] - sh
    start = t0 + cc
    segs = Y.P["props"] + Y.P["jets"]
    near = {s.hex: s for s, *_ in H.passes_at(H.candidates(segs, t0, Y.PIECE, cc), O0, start, Y.PIECE)}
    hexes = sorted(set(P.hex))
    A, keep, cls_, nmiss = [], [], [], []
    if hexes:
        sp = CT.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
        for hx in hexes:
            seg = near.get(hx)
            if seg is None:
                continue
            cls = Y.cls_of(seg.type)
            win = CT.SETTINGS.get(cls, CT.SETTINGS["other"])["window"]
            F0, nh = CT.f0_grid(cls, seg.type)
            G = np.full((len(D), len(D), len(CL)), np.nan, np.float32)
            for i, dx in enumerate(D):
                for j, dy in enumerate(D):
                    w = CT._window(sp, seg, O0 + [dx, dy, 0.0], start, win)
                    if w is None:
                        continue
                    Z = CT.contrast_z_numba(sp, w[0], w[1], F0, nh, CL)
                    with np.errstate(all="ignore"):
                        G[i, j] = np.nanmax(np.where(np.isfinite(Z), Z, -np.inf), 1)
            G[~np.isfinite(G)] = np.nan
            if not np.isfinite(G).any():
                continue
            nmiss.append(int((~np.isfinite(G)).sum()))
            G[~np.isfinite(G)] = np.nanmin(G)
            A.append(G)
            keep.append(hx)
            cls_.append(cls)
        del sp
    sel = {name: np.array([((P.hex == hx) & (P.tag == tag)).any() for hx in keep], bool) for name, tag in SELS.items()}
    np.savez_compressed(f, A=np.array(A, np.float32).reshape(-1, len(D), len(D), len(CL)), hex=np.array(keep, str),
                        cls=np.array(cls_, str), nmiss=np.array(nmiss, int), wanted=len(hexes), **{f"sel_{n}": v for n, v in sel.items()})
    print(vid, k, len(hexes), "wanted", len(keep), "kept", flush=True)
    return vid, k, len(keep)


def best(T):
    i, j, s = np.unravel_index(int(np.argmax(T)), T.shape)
    return dict(dx_m=float(D[i]), dy_m=float(D[j]), dist_m=round(float(np.hypot(D[i], D[j])), 1), clock_s=float(CL[s]),
                gain_vs_truth_0s=round(float(T[i, j, s] - T[len(D) // 2, len(D) // 2, len(CL) // 2]), 2))


def fit(ids=None):
    Y.configure("nyc20")
    sh = S.stream_shifts()
    c0 = len(D) // 2
    rows, pooled, clocks, stats = [], {n: np.zeros((len(D), len(D))) for n in SELS}, {}, {}
    for vid in (ids or list(Y.KEEP)):
        Y.load(vid, audio=False)
        per = {n: {} for n in SELS}
        for k in range(Y.n_hours(vid)):
            f = cache(vid, k)
            if not f.exists():
                continue
            z = np.load(f)
            stats["wanted"] = stats.get("wanted", 0) + int(z["wanted"])
            stats["kept"] = stats.get("kept", 0) + len(z["hex"])
            stats["filled_points"] = stats.get("filled_points", 0) + int(z["nmiss"].sum())
            stats["points"] = stats.get("points", 0) + int(z["A"][..., 0].size)
            for n in SELS:
                m = z[f"sel_{n}"]
                per[n][k] = (z["A"][m].sum(0) if m.any() else np.zeros((len(D), len(D), len(CL))), int(m.sum()))
        for n in SELS:
            if not per[n]:
                continue
            T = sum(v[0] for v in per[n].values())
            npass = sum(v[1] for v in per[n].values())
            r = dict(id=vid, sel=n, passes=npass, hours=len(per[n]), jet_shift_s=sh[vid], **best(T))
            loo = []
            for k in per[n]:
                Lk = T - per[n][k][0]
                b = best(Lk)
                loo.append(b)
                if n == "truth":
                    # as a start-time offset: the sound read s later (slack +s) is the recording start moved by -s
                    clocks.setdefault(vid, {})[str(k)] = -float(CL[int(np.argmax(Lk[c0, c0]))]) if Lk[c0, c0].max() > 0 else 0.0
            if loo:
                X = np.array([[b["dx_m"], b["dy_m"], b["clock_s"]] for b in loo])
                r.update(loo_dist_median_m=round(float(np.median(np.hypot(X[:, 0], X[:, 1]))), 1),
                         loo_dist_max_m=round(float(np.hypot(X[:, 0], X[:, 1]).max()), 1),
                         loo_pos_sd_m=round(float(np.sqrt(X[:, 0].var() + X[:, 1].var())), 1),
                         loo_clock_min_s=float(X[:, 2].min()), loo_clock_max_s=float(X[:, 2].max()),
                         clock_at_truth_s=float(CL[int(np.argmax(T[c0, c0]))]))
            rows.append(r)
            pooled[n] += T.max(2)
    R = pd.DataFrame(rows)
    out = dict(rule=__doc__, grid_m=[float(D[0]), float(D[-1]), 50.0], clock_s=[float(CL[0]), float(CL[-1]), 0.5], passes=stats)
    for n in SELS:
        q = R[R.sel == n]
        Pm = pooled[n]
        i, j = np.unravel_index(int(np.argmax(Pm)), Pm.shape)
        out[n] = dict(streams=len(q), passes=int(q.passes.sum()),
                      pooled=dict(dx_m=float(D[i]), dy_m=float(D[j]), dist_m=round(float(np.hypot(D[i], D[j])), 1),
                                  gain_vs_truth=round(float(Pm[i, j] - Pm[c0, c0]), 2)),
                      per_stream_dist_median_m=round(float(q.dist_m.median()), 1),
                      per_stream_under_100m=int((q.dist_m <= 100).sum()), per_stream_under_200m=int((q.dist_m <= 200).sum()),
                      per_stream_at_grid_edge=int(((q.dx_m.abs() == D[-1]) | (q.dy_m.abs() == D[-1])).sum()),
                      clock_median_s=float(q.clock_s.median()))
    R.to_csv(H.OUT / "jointfit_streams.csv", index=False)
    json.dump(out, open(H.OUT / "jointfit.json", "w"), indent=1, default=float)
    json.dump(clocks, open(H.OUT / "loho_clocks.json", "w"), indent=1)
    print(R.to_string())
    print(json.dumps({k: v for k, v in out.items() if k != "rule"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["grid", "fit"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--ids", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="jobs in reverse order (a second worker on the same cache)")
    a = ap.parse_args()
    Y.configure("nyc20")
    if a.mode == "fit":
        return fit([x for x in a.ids.split(",") if x] or None)
    sh = S.stream_shifts()
    ids = [x for x in a.ids.split(",") if x] or list(Y.KEEP)
    jobs = []
    for v in ids:
        Y.load(v, audio=False)
        jobs += [(v, k, sh[v], a.force) for k in range(Y.n_hours(v))]
    with mp.get_context("fork").Pool(a.procs) as pool:
        pool.map(hour, jobs[::-1] if a.reverse else jobs, chunksize=1)


if __name__ == "__main__":
    main()
