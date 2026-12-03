"""Heard count on the nyc20 batch at the TRUE camera position, before vs after a per-stream clock correction.

Correction (on top of the leave-one-hour-out clock, youtube_heard.loho_clocks): the median jet residual of the stream
(results/youtube_nyc20/jet_residuals_truth.csv, kept passes: z > 4 and > both +-2 h nulls + 1) where it has >= 3
kept passes, else -2 s. Positive residual = sound later than predicted, so start -> start - residual.

Passes: low (alt <= Y.LOW_M) close (slant < 1.5 km) props / rotors (tonal_lo / tonal_hi, youtube_heard.ztest) and jets
(youtube_nyc_jets ridge z at the fixed shift). Heard (props / rotors): tonal_lo, tonal_hi (60-800 Hz; 250-800 Hz kept as
"old") above the per-stream 95th percentile of z at 8 wrong moments (5 % false alarm), or loud_mid (youtube_heard);
jets: z > 4. Counts above chance use the +-2 h nulls (passes x null rate), at the corrected clock.
Output: results/youtube_nyc20/shift_passes.csv (offsets-free rows), shift_summary.json. Audio decoded in memory only.

Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_shift.py [--procs 4]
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
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import youtube_eval as Y  # noqa: E402
import youtube_heard as H  # noqa: E402
import youtube_nyc_diagnose as N  # noqa: E402
import youtube_nyc_jets as J  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.score import predict_curve  # noqa: E402

SLANT, ZH, DEFAULT = 1500.0, 4.0, -2.0


def stream_shifts():
    D = pd.read_csv(H.OUT / "jet_residuals_truth.csv")
    K = D[(D.z > J.Z_MIN) & (D.z > D[["z_m2h", "z_p2h"]].max(1).fillna(-np.inf) + J.Z_MARGIN)]
    g = K.groupby("id").shift_s.agg(["size", "median"])
    return {v: (float(g.loc[v, "median"]) if v in g.index and g.loc[v, "size"] >= 3 else DEFAULT) for v in Y.KEEP}


def jet_z(x, seg, O, start, th):
    """Ridge z of youtube_nyc_jets at shift 0 for an audio window x (centre = th)."""
    f, t, Z = signal.spectrogram(x, J.FS, nperseg=2048, noverlap=1792)
    t = t - J.HALF_W
    P = 10 * np.log10(Z + 1e-14)
    P -= np.median(P, 1, keepdims=True)
    tw = th + np.arange(-J.USE_W, J.USE_W + 1e-6, 0.25)
    ti = np.clip(np.searchsorted(t, tw - th), 0, len(t) - 1)
    rr = np.exp(predict_curve(seg, O, start, tw, c=L.C)[0])
    ok = np.isfinite(rr)
    fi = np.rint(J.F0[:, None] * rr[None, ok] / (f[1] - f[0])).astype(int)
    inb = fi < len(f) - 1
    b = np.nanmean(np.where(inb, P[np.clip(fi, 0, len(f) - 1), ti[ok][None, :]], np.nan), 1)
    b[inb.sum(1) < 0.8 * ok.sum()] = np.nan
    if not np.isfinite(b).any():
        return np.nan, np.nan
    j = int(np.nanargmax(b))
    return float((b[j] - np.nanmedian(b)) / np.nanstd(b)), float(J.F0[j])


CAL = H.CAL  # wrong-moment offsets (s) for the tonal thresholds


def stream(job):
    vid, sh = job
    from scipy.signal import resample_poly
    from earshot import rotor
    from earshot.audio import spectrogram
    from earshot.config import AudioConfig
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
        sel = {}
        clocks = [("before", "true", c["true"]), ("after", "true", c["true"] - sh),
                  ("after", "m2h", c["m2h"] - sh), ("after", "p2h", c["p2h"] - sh)]
        clocks += [("after", f"cal{int(r)}", c["true"] - sh + r) for r in CAL]
        for name, tag, cc in clocks:
            for seg, h, alt, sl, th in H.passes_at(H.candidates(segs, t0, Y.PIECE, cc), O, t0 + cc, Y.PIECE):
                if sl < SLANT and alt <= Y.LOW_M and not (tag.startswith("cal") and Y.cls_of(seg.type) == "jet"):
                    sel[(seg.hex, name, tag)] = (seg, alt, sl, th, t0 + cc)
        if not sel:
            continue
        x8 = N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, 8000)
        sps = {}
        for b_, cfg in (("lo", AudioConfig()), ("hi", H.CFG_HI), ("hi_old", H.CFG_HI_OLD)):
            sp = spectrogram(resample_poly(x8, cfg.target_fs, 8000).astype(np.float32), cfg)
            sps[b_] = (sp, np.log(np.maximum(sp.W, 1e-3)))
        x4 = resample_poly(x8, 1, 2)
        for (hx, name, tag), (seg, alt, sl, th, start) in sel.items():
            cls = Y.cls_of(seg.type)
            r = dict(id=vid, hour=k, hex=hx, type=seg.type, cls=cls, which=name, tag=tag, shift_s=sh, slant_m=round(sl),
                     alt_m=round(alt), th_s=round(th, 1), t_video_s=round(k * Y.PIECE + th, 1))
            if cls == "jet":
                a = int((th - J.HALF_W) * J.FS)
                w = x4[max(0, a):a + int(2 * J.HALF_W * J.FS)]
                r["z"], r["f0_hz"] = jet_z(w, seg, O, start, th) if a >= 0 and len(w) == int(2 * J.HALF_W * J.FS) else (np.nan, np.nan)
            else:
                r["z_lo"] = H.ztest(*sps["lo"], seg, O, start, False)
                r["z_hi"] = H.ztest(*sps["hi"], seg, O, start, True)
                r["z_hi_old"] = H.ztest(*sps["hi_old"], seg, O, start, True, f0=H.F0_HI_OLD)
                r["z_old"] = np.nanmax([r["z_lo"], r["z_hi_old"], -99])
                r["z"] = np.nanmax([r["z_lo"], r["z_hi"], -99])
                i = int(np.clip((k * Y.PIECE + th) / rotor.HOP, 0, len(E["loud_mid"]) - 1))
                r["loud_mid"] = bool(E["loud_mid"][i] >= thr_mid)
            rows.append(r)
    print(vid, sh, len(rows), flush=True)
    return rows


def detectors(D):
    """Per-stream 95th-percentile thresholds (wrong moments, props + rotors; pooled if < 30) and the heard flags."""
    cal = D[D.tag.str.startswith("cal")]
    for b in ("lo", "hi", "hi_old"):
        pooled = float(np.nanpercentile(cal[f"z_{b}"], 95))
        thr = {v: (float(np.nanpercentile(g[f"z_{b}"], 95)) if g[f"z_{b}"].notna().sum() >= 30 else pooled) for v, g in cal.groupby("id")}
        D[f"thr_{b}"] = D.id.map(thr).fillna(pooled)
    jet = D.cls == "jet"
    lm = D.loud_mid.fillna(False).astype(bool)
    D["heard_z4"] = D.z > ZH  # the earlier rule (tonal z > 4 with the 250-800 Hz band for "old")
    D["heard_old"] = np.where(jet, D.z > ZH, (D.z_old > ZH))
    D["heard_new"] = np.where(jet, D.z > ZH, (D.z_lo > D.thr_lo) | (D.z_hi > D.thr_hi) | lm)
    D["heard_oldband_thr"] = np.where(jet, D.z > ZH, (D.z_lo > D.thr_lo) | (D.z_hi_old > D.thr_hi_old) | lm)
    return D


def counts(D, which, det):
    out = {}
    for c in sorted(D.cls.unique()) + ["all"]:
        q = D[(D.which == which) & ((D.cls == c) if c != "all" else True)]
        t, n = q[q.tag == "true"], q[q.tag.isin(["m2h", "p2h"])]
        nr = float(n[det].mean()) if len(n) else np.nan
        out[c] = dict(passes=len(t), heard=int(t[det].sum()), null=f"{int(n[det].sum())}/{len(n)}", null_rate=round(nr, 3),
                      above_chance=round(float(t[det].sum() - len(t) * nr), 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    Y.configure("nyc20")
    S = stream_shifts()
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = sum(pool.map(stream, list(S.items())), [])
    D = detectors(pd.DataFrame(rows))
    D[~D.tag.str.startswith("cal")].to_csv(H.OUT / "shift_passes.csv", index=False)
    res = dict(rule=__doc__, shifts_s=S, thresholds_median={b: round(float(D.groupby("id")[f"thr_{b}"].first().median()), 2)
                                                           for b in ("lo", "hi", "hi_old")}, heard={})
    # nulls (+-2 h) exist only at the corrected clock ("after"); "before" clock rows give raw counts only
    for det, lab in (("heard_old", "old: z>4, rotor band 250-800 Hz, no loud_mid"),
                     ("heard_oldband_thr", "thresholded tonal (5 % FA) + loud_mid, rotor band 250-800 Hz"),
                     ("heard_new", "new: thresholded tonal (5 % FA) + loud_mid, rotor band 60-800 Hz")):
        res["heard"][lab] = counts(D, "after", det)
    res["heard_before_clock_z4_raw"] = {c: int(D[(D.which == "before") & (D.tag == "true") & (D.cls == c)].heard_old.sum())
                                        for c in sorted(D.cls.unique())}
    json.dump(res, open(H.OUT / "shift_summary.json", "w"), indent=1, default=float)
    print(json.dumps(res["heard"], indent=1), json.dumps(res["thresholds_median"]))


if __name__ == "__main__":
    main()
