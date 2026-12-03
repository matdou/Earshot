"""Unified local-contrast tonal test on the nyc20 batch (all classes, one function), at the TRUE camera position and the
corrected stream clock of youtube_nyc_shift (loho clock - per-stream jet residual).

The test itself is earshot.contrast (per-class settings: jets, props, others: frames where slant < max(1500 m,
2 x CPA slant); rotors: fixed +-40 s around closest approach; see youtube_nyc_ablation). Per pass: predicted Doppler
ratio r(t) at the true position on those frames. Per f0
candidate and clock slack s (-4..+4 s, 0.5 s step): on = mean log power along h*f0*r(t+s) (nearest bin, 8 kHz
spectrogram, 3.9 Hz bins, 0.128 s hop, per-bin median removed), off = mean log power at the same frames in the bands
+-[d/2, d] around each harmonic, d = min(60 Hz, 0.45 f0) (never reaching the next harmonic). Per-frame contrast
c = on - off; statistic per (f0, s) = mean(c) / sd(c) * sqrt(n frames); z_contrast = max over (f0, s).
f0 grids (2 % log steps): jets one line 300-2000 Hz; props blade pass (earshot.adsb.blade_pass_range) +-15 %, 6
harmonics (unknown type: 40-300 Hz); rotors and others 60-800 Hz, 3 harmonics.
Threshold per stream and class: 95th percentile of z_contrast at 8 wrong moments (5 % false alarm; pooled per class
if < 30). Heard = z_contrast > thr (tonal only). loud_mid (broadband band-level rise, youtube_heard) is NOT counted as
heard: loud-only "detections" are flat 60 s blocks unrelated to the aircraft; it is kept as a separate column and
reported separately. Above chance via the +-2 h nulls.
Also tested (tag "true_oldguess"): the passes at the stated clock seen from the old first guess (cams.json
nyc_spuyten_duyvil), a truth-blind pass selection for youtube_nyc_jointfit; not part of any count.
--clocks: per-(stream, hour) clock offsets (s, on top of the corrected clock; youtube_nyc_jointfit leave-one-hour-out
json) with --slack S: the slack searched is -S..+S (0.5 s); thresholds and nulls use the identical procedure.
Output: results/youtube_nyc20/contrast_passes[<suffix>].csv, contrast_summary[<suffix>].json. Audio decoded in memory only.

Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_contrast.py [--procs 4] [--ids a,b] [--clocks f.json --slack 1 --suffix _loho1]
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

FS = CT.FS
Spec = CT.Spec
f0_grid = CT.f0_grid
SHIFTS = CT.SLACK
O_OLD = np.array([0.0, 0.0, 1.5])  # old first guess (offsets are from it)


def contrast(sp, seg, O, start, cls, slack=None):
    """(z, f0, shift): the core test (earshot.contrast, per-class window and slack)."""
    return CT.contrast(sp, seg, O, start, cls, slack=slack)


def stream(job):
    vid, sh, extra, slack = job[:4]
    hours = job[4] if len(job) > 4 else None
    from earshot import rotor
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    E, _ = Y.rotor_timeline(vid)
    thr_mid = json.load(open(Y.WORK / vid / "rotor_result.json"))["thr"]["loud_mid"]
    off = J.pos_offset("truth")
    O = np.array([off[0], off[1], 1.5])
    segs = Y.P["props"] + Y.P["jets"]
    rows = []
    for k in range(Y.n_hours(vid)):
        if hours is not None and k not in hours:
            continue
        c = H.loho_clocks(vid, k)
        e = extra.get(str(k), 0.0) if extra is not None else 0.0
        if extra is not None and str(k) not in extra:
            continue  # no leave-one-hour-out clock for this hour
        t0 = Y.P["t_start"] + k * Y.PIECE
        clocks = [("true", c["true"] - sh + e), ("m2h", c["m2h"] - sh + e), ("p2h", c["p2h"] - sh + e)]
        clocks += [(f"cal{int(q)}", c["true"] - sh + e + q) for q in H.CAL]
        sel = {}
        for tag, cc in clocks:
            for seg, h, alt, sl, th in H.passes_at(H.candidates(segs, t0, Y.PIECE, cc), O, t0 + cc, Y.PIECE):
                if sl < S.SLANT and alt <= Y.LOW_M:
                    sel[(seg.hex, tag)] = (seg, alt, sl, th, t0 + cc, O)
        if extra is None:  # truth-blind selection for the joint fit: the same test seen from the old first guess
            cc = c["true"] - sh
            for seg, h, alt, sl, th in H.passes_at(H.candidates(segs, t0, Y.PIECE, cc), O_OLD, t0 + cc, Y.PIECE):
                if sl < S.SLANT and alt <= Y.LOW_M:
                    sel[(seg.hex, "true_oldguess")] = (seg, alt, sl, th, t0 + cc, O_OLD)
        if not sel:
            continue
        sp = Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, FS))
        for (hx, tag), (seg, alt, sl, th, start, Ot) in sel.items():
            cls = Y.cls_of(seg.type)
            z, f0, s = contrast(sp, seg, Ot, start, cls, slack)
            i = int(np.clip((k * Y.PIECE + th) / rotor.HOP, 0, len(E["loud_mid"]) - 1))
            rows.append(dict(id=vid, hour=k, hex=hx, type=seg.type, cls=cls, tag=tag, shift_s=sh, slant_m=round(sl),
                             alt_m=round(alt), th_s=round(th, 1), t_video_s=round(k * Y.PIECE + th, 1), clock_extra_s=e, z_contrast=z,
                             f0_contrast=f0, shift_contrast=s, loud_mid=bool(E["loud_mid"][i] >= thr_mid)))
        del sp
    print(vid, sh, len(rows), flush=True)
    return rows


def thresholds(D):
    cal = D[D.tag.str.startswith("cal")]
    D["thr_contrast"] = np.nan
    for cls, g in cal.groupby("cls"):
        pooled = float(np.nanpercentile(g.z_contrast, 95))
        thr = {v: (float(np.nanpercentile(q.z_contrast, 95)) if q.z_contrast.notna().sum() >= 30 else pooled) for v, q in g.groupby("id")}
        m = D.cls == cls
        D.loc[m, "thr_contrast"] = D.loc[m, "id"].map(thr).fillna(pooled)
    D["heard_contrast"] = (D.z_contrast > D.thr_contrast).fillna(False)  # heard = tonal only
    D["loud_mid"] = D.loud_mid.astype(bool)
    D["heard_or_loud"] = D.heard_contrast | D.loud_mid  # reference only (not heard)
    D["loud_only"] = D.loud_mid & ~D.heard_contrast
    return D


def counts(D, det):
    out = {}
    for c in sorted(D.cls.unique()) + ["all"]:
        q = D[(D.cls == c) if c != "all" else np.ones(len(D), bool)]
        t, n = q[q.tag == "true"], q[q.tag.isin(["m2h", "p2h"])]
        nr = float(n[det].mean()) if len(n) else np.nan
        out[c] = dict(passes=len(t), heard=int(t[det].sum()), null=f"{int(n[det].sum())}/{len(n)}", null_rate=round(nr, 3),
                      above_chance=round(float(t[det].sum() - len(t) * nr), 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--ids", default="")
    ap.add_argument("--clocks", default="", help="json {id: {hour: extra clock s}} (leave-one-hour-out)")
    ap.add_argument("--slack", type=float, default=None, help="slack half-width (s) with --clocks")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    Y.configure("nyc20")
    sh = S.stream_shifts()
    ids = [x for x in a.ids.split(",") if x]
    clk = json.load(open(a.clocks)) if a.clocks else None
    slack = np.arange(-a.slack, a.slack + 1e-6, 0.5) if a.slack is not None else None
    jobs = [(v, s, (clk.get(v, {}) if clk is not None else None), slack) for v, s in sh.items() if not ids or v in ids]
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = sum(pool.map(stream, jobs, chunksize=1), [])
    D = thresholds(pd.DataFrame(rows))
    D[~D.tag.str.startswith("cal")].to_csv(H.OUT / f"contrast_passes{a.suffix}.csv", index=False)
    res = dict(rule=__doc__, slack_s=None if slack is None else [float(slack[0]), float(slack[-1])], clocks=a.clocks or None,
               thresholds_median={c: round(float(g.groupby("id").thr_contrast.first().median()), 2) for c, g in D.groupby("cls")},
               heard={"tonal (heard)": counts(D, "heard_contrast"), "loud_mid (not heard, reference)": counts(D, "loud_mid"),
                      "loud_mid only, no tonal (reference)": counts(D, "loud_only"),
                      "tonal or loud_mid (old rule, reference)": counts(D, "heard_or_loud")})
    json.dump(res, open(H.OUT / f"contrast_summary{a.suffix}.json", "w"), indent=1, default=float)
    print(json.dumps(res["heard"], indent=1), json.dumps(res["thresholds_median"]))


if __name__ == "__main__":
    main()
