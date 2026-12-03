"""How many harmonics should the propeller and helicopter tests sum? Fixed 1, 2, 3, 6, or the best of {1, 2, 3, 6}.

Class default window and f0 grid, no blur; contrast z at the stream clock and at 24 wrong offsets (150-900 s), for
each number of harmonics (earshot.contrast sums the first nh harmonics with equal weight). "adaptive" = max over
nh in {1, 2, 3, 6} of z, taken the same way at the wrong offsets. Thresholds per class and variant: 95th percentile at
the wrong offsets, all streams pooled. Reported: share detected per class and variant, and for the adaptive variant
which nh wins among detected passes.
Output: results/youtube_nyc20/harmonics.csv (per class x variant), harmonics_passes.csv (z per pass and nh).
Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_harmonics.py --ids a,b,c --procs 3
"""
import argparse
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
from earshot.nnumber import n_number  # noqa: E402

ROOT = HERE.parents[1]
NH = [1, 2, 3, 6]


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
        sp = CT.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
        for seg, cpa, alt, slant, th in H.passes_at(H.candidates(Y.P["props"], t0, Y.PIECE, cc), O, start, Y.PIECE):
            cls = Y.cls_of(seg.type)
            if slant > 1500.0 or alt > 1500.0 or cls not in ("prop", "rotor"):
                continue
            w = CT._window(sp, seg, O, start, CT.SETTINGS[cls]["window"])
            if w is None:
                continue
            F0, _ = CT.f0_grid(cls, seg.type)
            r = dict(id=vid, cls=cls, type=seg.type, hex=seg.hex, registration=n_number(seg.hex), slant_m=round(slant),
                     t_video_s=round(k * Y.PIECE + th, 1))
            for nh in NH:
                z = np.asarray(CT.contrast_z_numba(sp, w[0], w[1], F0, nh, -T.SL), float)
                zz = np.nanmax(np.where(np.isfinite(z), z, -np.inf), 1)
                r[f"z{nh}"] = float(zz[0])
                r[f"w{nh}"] = zz[1:]
            rows.append(r)
        print(vid, "hour", k, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    with mp.get_context("fork").Pool(a.procs) as pool:
        D = pd.DataFrame(sum(pool.map(stream, a.ids.split(","), chunksize=1), []))
    D["zA"] = D[[f"z{n}" for n in NH]].max(1)
    D["wA"] = [np.nanmax(np.vstack([r[f"w{n}"] for n in NH]), 0) for _, r in D.iterrows()]
    D["best_nh"] = D[[f"z{n}" for n in NH]].values.argmax(1)
    D["best_nh"] = [NH[i] for i in D.best_nh]
    out = []
    for cls, x in D.groupby("cls"):
        for v in [str(n) for n in NH] + ["A"]:
            W = np.concatenate([np.asarray(u, float) for u in x[f"w{v}"]])
            thr = float(np.nanpercentile(W[np.isfinite(W)], 95))
            det = x[f"z{v}"] > thr
            row = dict(cls=cls, variant="adaptive" if v == "A" else f"nh={v}", passes=len(x), threshold=thr, detected=float(det.mean()))
            if v == "A":
                for n in NH:
                    row[f"winner_nh{n}"] = float((x.best_nh[det] == n).mean()) if det.any() else np.nan
            out.append(row)
    R = pd.DataFrame(out)
    R.to_csv(ROOT / "results/youtube_nyc20/harmonics.csv", index=False)
    D.drop(columns=[c for c in D.columns if c.startswith("w")]).to_csv(ROOT / "results/youtube_nyc20/harmonics_passes.csv", index=False)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
