"""Jet window that scales with the pass: W = k x tau, tau = slant distance at closest approach / ground speed (the time
over which the Doppler shift changes most), compared with fixed windows, and the best frequency blur.

One stream at the stream clock; f0 300-3800 Hz, one line; threshold per variant = 95th percentile of z at 24 wrong
offsets (150-900 s), all jets of the stream pooled. Variants: fixed W in {4, 6, 8} s and k in {0.2, 0.35, 0.5, 0.75}
(W clipped to 3-30 s), x blur sigma in {1, 2, 3, 4} bins (3.9 Hz per bin).
Output: results/youtube_nyc20/jetwindow.csv (one row per stream x variant).
Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_jetwindow.py --id 81zxtE82Eik
"""
import argparse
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
WINS = [("fixed", 4.0), ("fixed", 6.0), ("fixed", 8.0), ("tau", 0.2), ("tau", 0.35), ("tau", 0.5), ("tau", 0.75)]
BLURS = [1, 2, 3, 4]
F0 = CT.grid(300.0, 3800.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="81zxtE82Eik")
    a = ap.parse_args()
    Y.configure("nyc20")
    Y.load(a.id, audio=False)
    G = pd.read_csv(ROOT / "results/youtube_nyc20/found_gt.csv").set_index("id")
    sh = S.stream_shifts()[a.id]
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    Z = {(w, b): [] for w in WINS for b in BLURS}
    taus = []
    for k in range(Y.n_hours(a.id)):
        t0 = Y.P["t_start"] + k * Y.PIECE
        cc = H.loho_clocks(a.id, k)["true"] - sh + float(G.loc[a.id, "clockscan_best_s"])
        start = t0 + cc
        sp0 = CT.Spec(N.decode(a.id, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
        sps = {b: T.blurred(sp0, b) for b in BLURS}
        for seg, cpa, alt, slant, th in H.passes_at(H.candidates(Y.P["jets"], t0, Y.PIECE, cc), O, start, Y.PIECE):
            if slant > 1500.0 or alt > 1500.0 or Y.cls_of(seg.type) != "jet":
                continue
            w = CT._window(sp0, seg, O, start, CT.SETTINGS["jet"]["window"])
            if w is None:
                continue
            i = int(np.argmin(np.linalg.norm(seg.xyz[:, :2] - O[:2], axis=1)))
            j0, j1 = max(i - 3, 0), min(i + 3, len(seg.t) - 1)
            gs = np.linalg.norm(seg.xyz[j1, :2] - seg.xyz[j0, :2]) / max(seg.t[j1] - seg.t[j0], 1e-3)
            tau = slant / max(gs, 30.0)
            taus.append(tau)
            for (kind, v) in WINS:
                W = v if kind == "fixed" else float(np.clip(v * tau, 3.0, 30.0))
                m = np.abs(w[0] - th) <= W
                for b in BLURS:
                    if m.sum() < 8:
                        Z[((kind, v), b)].append(np.full(len(T.SL), np.nan))
                        continue
                    z = np.asarray(CT.contrast_z_numba(sps[b], w[0][m], w[1][m], F0, 1, -T.SL), float)
                    with np.errstate(all="ignore"):
                        Z[((kind, v), b)].append(np.nanmax(np.where(np.isfinite(z), z, -np.inf), 1))
        print("hour", k, len(taus), flush=True)
    rows = []
    for ((kind, v), b), L in Z.items():
        A = np.array(L)
        A[~np.isfinite(A)] = np.nan
        thr = np.nanpercentile(A[:, 1:], 95)
        rows.append(dict(id=a.id, window=kind, value=v, blur_bins=b, passes=len(A), tau_median_s=float(np.median(taus)),
                         threshold=float(thr), detected=float(np.mean(A[:, 0] > thr))))
    out = ROOT / "results/youtube_nyc20/jetwindow.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    D = pd.concat([old[old.id != a.id] if len(old) else old, pd.DataFrame(rows)])
    D.to_csv(out, index=False)
    print(pd.DataFrame(rows).sort_values("detected", ascending=False).head(8).to_string(index=False))


if __name__ == "__main__":
    main()
