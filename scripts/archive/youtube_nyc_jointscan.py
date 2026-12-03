"""Joint position + clock search with NO per-flight slack, at the right time and one hour off, for one nyc20 stream.

Grid: +-R m (step G) around the true position x clock offsets -W..+W s (0.5 s) on top of the corrected clock
(leave-one-hour-out - per-stream jet residual); the negative run adds 3600 s to the ADS-B time. Every close low pass
(slant <= 1.5 km, alt <= 1.5 km) at any grid point is tested (earshot.contrast, max over the class f0 grid, the clock
offset applied to every aircraft alike). Thresholds: slack-0, per class, from youtube_nyc_clockscan (--thr, its
summary.json). Score of (point, clock) = number of passes heard there, summed over hours (one point and one clock for
the whole stream). Reports best and second best (second >= 150 m or >= 5 s away) and chance.

Output: --out DIR/summary.json, grid_<run>.npy (score [x, y, clock]). Offsets in m, no coordinates.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_jointscan.py --thr CLOCKSCAN/summary.json --out DIR
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import youtube_eval as Y  # noqa: E402
import youtube_heard as H  # noqa: E402
import youtube_nyc_diagnose as N  # noqa: E402
import youtube_nyc_jets as J  # noqa: E402
import youtube_nyc_shift as S  # noqa: E402
from earshot import contrast as CT  # noqa: E402
from youtube_nyc_confusion import close  # noqa: E402

A = {}


def hour(job):
    vid, k, sh, extra = job
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    R, G, W, thr = A["R"], A["G"], A["W"], A["thr"]
    CL = np.arange(-W, W + 1e-6, 0.5)
    d = np.arange(-R, R + 1e-6, G)
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    off = J.pos_offset("truth")
    O0 = np.array([off[0], off[1], 1.5])
    t0 = Y.P["t_start"] + k * Y.PIECE
    start = t0 + H.loho_clocks(vid, k)["true"] - sh + extra
    cand = H.candidates(Y.P["props"] + Y.P["jets"], t0, Y.PIECE, start - t0)
    sp = CT.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
    score = np.zeros((len(d), len(d), len(CL)), np.int32)
    tested = {}
    for i, dx in enumerate(d):
        for j, dy in enumerate(d):
            O = O0 + [dx, dy, 0.0]
            for seg, *_ in close(cand, O, start):
                cls = Y.cls_of(seg.type)
                win = CT.SETTINGS.get(cls, CT.SETTINGS["other"])["window"]
                w = CT._window(sp, seg, O, start, win)
                if w is None:
                    continue
                F0, nh = CT.f0_grid(cls, seg.type)
                Z = np.asarray(CT.contrast_z_numba(sp, w[0], w[1], F0, nh, -CL), float)  # slack s = clock -s
                with np.errstate(all="ignore"):
                    z = np.nanmax(np.where(np.isfinite(Z), Z, -np.inf), 1)
                score[i, j] += z > thr.get(cls, thr.get("other", max(thr.values())))
                tested[seg.hex] = 1
    del sp
    print(vid, k, "extra", extra, len(tested), "passes", flush=True)
    return score


def best2(sc, d, CL):
    i = np.unravel_index(np.argmax(sc), sc.shape)
    X, Yy, C = np.meshgrid(d, d, CL, indexing="ij")
    far = (np.hypot(X - d[i[0]], Yy - d[i[1]]) >= 150) | (np.abs(C - CL[i[2]]) >= 5)
    j = np.unravel_index(np.argmax(np.where(far, sc, -1)), sc.shape)
    f = lambda t: dict(dx_m=float(d[t[0]]), dy_m=float(d[t[1]]), clock_s=float(CL[t[2]]), heard=int(sc[t]))  # noqa: E731
    return dict(best=f(i), second=f(j), mean=float(sc.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="81zxtE82Eik")
    ap.add_argument("--thr", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--R", type=float, default=600.0)
    ap.add_argument("--G", type=float, default=50.0)
    ap.add_argument("--W", type=float, default=10.0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--shifts", default="0,3600", help="ADS-B shifts (s) to run; 0 is the right time")
    a = ap.parse_args()
    A.update(R=a.R, G=a.G, W=a.W, thr=json.load(open(a.thr))["thresholds_slack0"])
    Y.configure("nyc20")
    Y.load(a.id, audio=False)
    sh = S.stream_shifts()[a.id]
    nh = Y.n_hours(a.id)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.arange(-a.R, a.R + 1e-6, a.G)
    CL = np.arange(-a.W, a.W + 1e-6, 0.5)
    summ = dict(grid=dict(R=a.R, G=a.G, W=a.W), thresholds_slack0=A["thr"])
    for extra in [float(x) for x in a.shifts.split(",")]:
        run = "true" if extra == 0 else f"shift{int(extra)}"
        with mp.get_context("fork").Pool(a.procs) as pool:
            per = pool.map(hour, [(a.id, k, sh, extra) for k in range(nh)], chunksize=1)
        sc = np.sum(per, 0)
        np.save(out / f"grid_{run}.npy", sc)
        summ[run] = best2(sc, d, CL)
        summ[run]["truth_point_best_clock"] = int(sc[len(d) // 2, len(d) // 2].max())
        json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
