"""Jet test with an f0 band per aircraft type, learned on other streams.

Training (--train csv,csv): per-pass results of the tuned jet test (frames within 6 s of closest approach, f0
300-3800 Hz, 8 Hz frequency blur) on other streams. For each ICAO type with >= 5 detected passes there, the band is
[10th percentile / 1.1, 90th percentile x 1.1] of the detected passes' best f0; other types keep 300-3800 Hz.
Test (--id): the same tuned test on this stream, once with the wide band and once with the type bands, at the clock
and at 24 wrong offsets. Threshold per variant: 95th percentile of z at the wrong offsets, all jets of the stream
pooled. Reported: share detected overall and per type, for both variants.
Output: results/youtube_nyc20/jettype_<id>.csv (one row per pass), jettype_<id>.json.
Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_jettype.py --id 81zxtE82Eik --train a.csv,b.csv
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
import youtube_nyc_jettune as T  # noqa: E402
from earshot import contrast as CT  # noqa: E402
from earshot.nnumber import n_number  # noqa: E402

ROOT = HERE.parents[1]
WIDE = (300.0, 3800.0)


def bands(train):
    D = pd.concat([pd.read_csv(f) for f in train])
    D = D[D.detected]
    out = {}
    for t, x in D.groupby("type"):
        if len(x) >= 5:
            lo, hi = np.percentile(x.f0, 10) / 1.1, np.percentile(x.f0, 90) * 1.1
            out[t] = (float(max(lo, WIDE[0])), float(min(hi, WIDE[1])), int(len(x)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="81zxtE82Eik")
    ap.add_argument("--train", required=True)
    a = ap.parse_args()
    B = bands(a.train.split(","))
    Y.configure("nyc20")
    Y.load(a.id, audio=False)
    G = pd.read_csv(ROOT / "results/youtube_nyc20/found_gt.csv").set_index("id")
    sh = S.stream_shifts()[a.id]
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    rows = []
    for k in range(Y.n_hours(a.id)):
        t0 = Y.P["t_start"] + k * Y.PIECE
        cc = H.loho_clocks(a.id, k)["true"] - sh + float(G.loc[a.id, "clockscan_best_s"])
        start = t0 + cc
        sp = T.blurred(CT.Spec(N.decode(a.id, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS)), 2)
        for seg, cpa, alt, slant, th in H.passes_at(H.candidates(Y.P["jets"], t0, Y.PIECE, cc), O, start, Y.PIECE):
            if slant > 1500.0 or alt > 1500.0 or Y.cls_of(seg.type) != "jet":
                continue
            w = CT._window(sp, seg, O, start, CT.SETTINGS["jet"]["window"])
            if w is None:
                continue
            m = np.abs(w[0] - th) <= 6.0
            if m.sum() < 8:
                continue
            r = dict(hour=k, hex=seg.hex, registration=n_number(seg.hex), type=seg.type, slant_m=round(slant),
                     t_video_s=round(k * Y.PIECE + th, 1), typed_band=seg.type in B)
            for name, (lo, hi) in (("wide", WIDE), ("type", B.get(seg.type, (*WIDE, 0))[:2])):
                F0 = CT.grid(lo, hi)
                z = np.asarray(CT.contrast_z_numba(sp, w[0][m], w[1][m], F0, 1, -T.SL), float)
                with np.errstate(all="ignore"):
                    zz = np.nanmax(np.where(np.isfinite(z), z, -np.inf), 1)
                r[f"z_{name}"] = float(zz[0])
                r[f"wrong_{name}"] = zz[1:].tolist()
            rows.append(r)
        del sp
        print("hour", k, len(rows), flush=True)
    D = pd.DataFrame(rows)
    res = dict(id=a.id, bands={t: dict(lo_hz=v[0], hi_hz=v[1], train_detected=v[2]) for t, v in B.items()}, variants={})
    for name in ("wide", "type"):
        W = np.concatenate([np.array(x, float) for x in D[f"wrong_{name}"]])
        thr = float(np.nanpercentile(W[np.isfinite(W)], 95))
        D[f"det_{name}"] = D[f"z_{name}"] > thr
        res["variants"][name] = dict(threshold=thr, detected=float(D[f"det_{name}"].mean()),
                                     false_alarm_at_wrong=float(np.mean(W[np.isfinite(W)] > thr)))
    res["by_type"] = {t: dict(passes=len(x), typed_band=bool(x.typed_band.iloc[0]), wide=round(float(x.det_wide.mean()), 3),
                              type=round(float(x.det_type.mean()), 3)) for t, x in D.groupby("type") if len(x) >= 5}
    D.drop(columns=[c for c in D.columns if c.startswith("wrong_")]).to_csv(ROOT / f"results/youtube_nyc20/jettype_{a.id}.csv", index=False)
    json.dump(res, open(ROOT / f"results/youtube_nyc20/jettype_{a.id}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
