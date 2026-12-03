"""Are 'invisible' jet types (B738, A321...) a limit of the f0 search band? One nyc20 stream, true position, one clock.

For every close low jet pass at the stream clock (results/youtube_nyc20/found_gt.csv), the contrast z
(earshot.contrast) is computed with the usual f0 band 300-2000 Hz (one line), with 300-3800 Hz, and with 3 harmonics of
f0 = 100-1300 Hz, and with 300-3800 Hz on the frames within 12 s of closest approach only (8 kHz audio,
Nyquist 4 kHz), at the clock and at 24 wrong offsets (150-900 s either side, same frames shifted). Threshold per band:
95th percentile of z at the wrong offsets (jets of this stream). Reported per ICAO type: share detected in each band,
and where the best f0 lands.
Output: results/youtube_nyc20/jetband_<id>.csv (one row per pass), jetband_<id>.json.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_jetband.py --id 81zxtE82Eik
"""
import argparse
import json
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
from earshot.nnumber import n_number  # noqa: E402

ROOT = HERE.parents[1]
BANDS = {"300-2000": (CT.grid(300.0, 2000.0), 1), "300-3800": (CT.grid(300.0, 3800.0), 1),
         "h3_100-1300": (CT.grid(100.0, 1300.0), 3),
         "short12_300-3800": (CT.grid(300.0, 3800.0), 1)}  # (f0 grid, harmonics); short12: frames within 12 s of CPA
WRONG = np.r_[np.linspace(150, 900, 12), -np.linspace(150, 900, 12)]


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
    SL = np.r_[0.0, WRONG]
    rows = []
    for k in range(Y.n_hours(a.id)):
        t0 = Y.P["t_start"] + k * Y.PIECE
        cc = H.loho_clocks(a.id, k)["true"] - sh + float(G.loc[a.id, "clockscan_best_s"])
        start = t0 + cc
        sp = CT.Spec(N.decode(a.id, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
        for seg, cpa, alt, slant, th in H.passes_at(H.candidates(Y.P["jets"], t0, Y.PIECE, cc), O, start, Y.PIECE):
            if slant > 1500.0 or alt > 1500.0 or Y.cls_of(seg.type) != "jet":
                continue
            w = CT._window(sp, seg, O, start, CT.SETTINGS["jet"]["window"])
            if w is None:
                continue
            r = dict(hour=k, hex=seg.hex, registration=n_number(seg.hex), type=seg.type, slant_m=round(slant),
                     t_video_s=round(k * Y.PIECE + th, 1))
            for name, (F0, nh) in BANDS.items():
                tw, rr = w
                if name.startswith("short12"):
                    m = np.abs(tw - th) <= 12.0
                    tw, rr = tw[m], rr[m]
                Z = np.asarray(CT.contrast_z_numba(sp, tw, rr, F0, nh, -SL), float)  # (offsets, f0)
                with np.errstate(all="ignore"):
                    zmax = np.nanmax(np.where(np.isfinite(Z), Z, -np.inf), 1)
                r[f"z_{name}"] = float(zmax[0])
                r[f"f0_{name}"] = float(F0[int(np.nanargmax(np.where(np.isfinite(Z[0]), Z[0], -np.inf)))]) if np.isfinite(Z[0]).any() else np.nan
                r[f"wrong_{name}"] = zmax[1:][np.isfinite(zmax[1:])].tolist()
            rows.append(r)
        del sp
        print("hour", k, len(rows), flush=True)
    D = pd.DataFrame(rows)
    out = {"id": a.id, "passes": len(D), "bands": {}}
    for name in BANDS:
        thr = float(np.percentile(np.concatenate([np.array(x) for x in D[f"wrong_{name}"] if len(x)]), 95))
        D[f"det_{name}"] = D[f"z_{name}"] > thr
        out["bands"][name] = dict(threshold=thr, detected=float(D[f"det_{name}"].mean()))
    out["by_type"] = {t: dict(passes=len(x), **{f"det_{n}": round(float(x[f"det_{n}"].mean()), 3) for n in BANDS},
                              median_f0_wide=float(x["f0_300-3800"].median()),
                              share_f0_above_2000=round(float((x.loc[x["det_300-3800"], "f0_300-3800"] > 2000).mean()), 3)
                              if x["det_300-3800"].any() else None)
                      for t, x in D.groupby("type") if len(x) >= 5}
    D.drop(columns=[c for c in D.columns if c.startswith("wrong_")]).to_csv(ROOT / f"results/youtube_nyc20/jetband_{a.id}.csv", index=False)
    json.dump(out, open(ROOT / f"results/youtube_nyc20/jetband_{a.id}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
