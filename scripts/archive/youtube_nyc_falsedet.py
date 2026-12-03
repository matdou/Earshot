"""False detections of the local-contrast tonal test (earshot.contrast) on the nyc20 batch: where do 'heard' passes at a
wrong place and / or a wrong time come from, and which remedies remove them at what cost in true detections?

Per stream and hour (audio decoded in memory, 8 kHz), hypotheses (O, clock):
  truth / right time            the reference (true detections)
  truth / wrong time            +-2 h and the 8 wrong moments of youtube_nyc_contrast (H.CAL)
  wrong place / right time      1, 3, 8 km from truth in 8 directions, and 8 random places (uniform in 1-8 km, seeded)
  wrong place / wrong time      the same places at +-2 h
(the ADS-B box of youtube_eval.load reaches ~10 km from the first guess, so 8 km is the farthest ring with full
coverage; +-1 day is not available: ADS-B is loaded only +-3.2 h around each stream).
Clock: the corrected clock of youtube_nyc_contrast (leave-one-hour-out - per-stream jet residual). Every close (< 1.5 km
slant) low (<= 1.5 km) pass at the hypothesis is tested; heard = z > the stream/class threshold of
results/youtube_nyc20/contrast_passes.csv (tonal only). For the tests that are heard:
  z_flat        the same test with the Doppler ratio held at its median (a constant-frequency line, same frames)
  persist       per harmonic of the best f0: the mean contrast of the fixed frequency bin over 30-330 s before and after
                the window, relative to the mean contrast along the curve (ratio), and its z
  transient     share of the positive per-frame contrast carried by the top 10 % frames
  other         another real aircraft (heard at truth at the right time, contrast_passes) whose curve at truth lies
                within 10 Hz of the tested curve (any harmonic pair) on >= 50 % of the shared frames; "own" if it is the
                tested aircraft itself (its real sound, wrong geometry)
Cause (first that applies): own / other aircraft, stationary line (persist ratio >= 0.5 and z >= 3; "harmonic" when
only a harmonic >= 2 carries it), broadband transient (share >= 0.5), noise.
Remedies (vetoes on top of the threshold; slack variants re-threshold on the wrong moments): stationary veto, slope
(z - z_flat >= 1), transient veto, cross-aircraft exclusion (another heard test of the same hypothesis whose curve
matches; the lower z is dropped), clock slack +-1 s and 0 s.
Output (--out): tests.csv (one row per test), summary.json. Audio decoded in memory only; no coordinates written.

Usage: NUMBA_NUM_THREADS=1 python -I scripts/youtube_nyc_falsedet.py --out DIR [--ids 81zxtE82Eik] [--procs 4]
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
from earshot.score import predict_curve  # noqa: E402

RINGS = (1000.0, 3000.0, 8000.0)
DIRS = np.arange(8) * 45.0
MATCH_HZ, MATCH_FRAC = 10.0, 0.5
PERSIST_OUT = (30.0, 330.0)


def places(seed=0):
    out = [("truth", 0.0, 0.0)]
    for r in RINGS:
        for a in DIRS:
            out.append((f"r{int(r / 1000)}k_{int(a)}", r * np.sin(np.radians(a)), r * np.cos(np.radians(a))))
    g = np.random.default_rng(seed)
    for i in range(8):
        r, a = g.uniform(1000.0, 8000.0), g.uniform(0, 2 * np.pi)
        out.append((f"rand{i}", r * np.sin(a), r * np.cos(a)))
    return out


def hypotheses():
    hy = []
    for name, dx, dy in places():
        times = [("0", 0.0), ("m2h", -Y.SHIFT), ("p2h", Y.SHIFT)]
        if name == "truth":
            times += [(f"cal{int(q)}", q) for q in H.CAL]
        for tn, dt in times:
            hy.append((name, dx, dy, tn, dt))
    return hy


def frame_contrast(sp, tw, r, f0, nh, s):
    """Per-frame contrast per harmonic (frames x nh, NaN where invalid) along h f0 r(t + s); frame indices."""
    dt = sp.t[1] - sp.t[0]
    ti = np.rint((tw + s - sp.t[0]) / dt).astype(int)
    m = (ti >= 0) & (ti < len(sp.t))
    ti, r = ti[m], r[m]
    d = min(60.0, 0.45 * f0)
    C = np.full((len(ti), nh), np.nan)
    for h in range(nh):
        fb = f0 * (h + 1) * r / sp.df
        lo1, lo2 = np.rint(fb - d / sp.df).astype(int), np.rint(fb - d / 2 / sp.df).astype(int)
        hi1, hi2 = np.rint(fb + d / 2 / sp.df).astype(int), np.rint(fb + d / sp.df).astype(int)
        ok = (lo1 >= 1) & (hi2 < sp.nf - 1)
        fi = np.clip(np.rint(fb).astype(int), 0, sp.nf - 1)
        lo1, lo2, hi1, hi2 = (np.clip(a, 0, sp.nf - 1) for a in (lo1, lo2, hi1, hi2))
        off = (sp.C[ti, lo2 + 1] - sp.C[ti, lo1] + sp.C[ti, hi2 + 1] - sp.C[ti, hi1]) / np.maximum(lo2 - lo1 + hi2 - hi1 + 2, 1)
        C[:, h] = np.where(ok, sp.P[ti, fi] - off, np.nan)
    return C, ti, r


def persistence(sp, ti, r, f0, nh, c_in):
    """(ratio, z) per harmonic: fixed-bin contrast at the median curve frequency outside the window vs along the curve."""
    dt = sp.t[1] - sp.t[0]
    a, b = ti.min(), ti.max()
    w0, w1 = int(PERSIST_OUT[0] / dt), int(PERSIST_OUT[1] / dt)
    idx = np.r_[np.arange(a - w1, a - w0), np.arange(b + w0, b + w1)]
    idx = idx[(idx >= 0) & (idx < len(sp.t))]
    out = []
    for h in range(nh):
        if len(idx) < 50 or not np.isfinite(c_in[:, h]).any():
            out.append((np.nan, np.nan))
            continue
        rm = float(np.median(r))
        C, _, _ = frame_contrast(sp, sp.t[idx] - 0.0, np.full(len(idx), rm), f0 * (h + 1), 1, 0.0)
        c = C[:, 0]
        c = c[np.isfinite(c)]
        mi = float(np.nanmean(c_in[:, h]))
        if len(c) < 50 or mi <= 0:
            out.append((np.nan, np.nan))
            continue
        z = float(c.mean() / max(c.std(), 1e-3) * np.sqrt(np.isfinite(c_in[:, h]).sum()))
        out.append((float(c.mean() / mi), z))
    return out


def track(seg, O, start, tw, s, f0, nh):
    lr, _ = predict_curve(seg, O, start, tw + s, c=CT.C)
    return f0 * np.arange(1, nh + 1)[None, :] * np.exp(lr)[:, None]


def on_times(tB, B, tA):
    """Track B (frames tB) read at times tA (NaN outside)."""
    out = np.full((len(tA), B.shape[1]), np.nan)
    for j in range(B.shape[1]):
        ok = np.isfinite(B[:, j])
        if ok.sum() >= 2:
            out[:, j] = np.interp(tA, tB[ok], B[ok, j], left=np.nan, right=np.nan)
    return out


def tracks_match(A, B):
    """Any harmonic pair within MATCH_HZ on >= MATCH_FRAC of the frames where both are finite."""
    for i in range(A.shape[1]):
        for j in range(B.shape[1]):
            ok = np.isfinite(A[:, i]) & np.isfinite(B[:, j])
            if ok.sum() >= 8 and np.mean(np.abs(A[ok, i] - B[ok, j]) < MATCH_HZ) >= MATCH_FRAC:
                return True
    return False


def stream(job):
    vid, hours = job
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    sh = S.stream_shifts()[vid]
    CP = pd.read_csv(H.OUT / "contrast_passes.csv")
    CP = CP[CP.id == vid]
    thr = CP[CP.tag == "true"].groupby("cls").thr_contrast.first().to_dict()
    off = J.pos_offset("truth")
    OT = np.array([off[0], off[1], 1.5])
    segs = Y.P["props"] + Y.P["jets"]
    HY = hypotheses()
    rows = []
    for k in range(Y.n_hours(vid)):
        if hours and k not in hours:
            continue
        t0 = Y.P["t_start"] + k * Y.PIECE
        c0 = H.loho_clocks(vid, k)["true"] - sh
        sp = CT.Spec(N.decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, CT.FS))
        # real heard passes at truth, right time (for the "other aircraft" cause)
        real = []
        rh = CP[(CP.hour == k) & (CP.tag == "true") & CP.heard_contrast]
        near = {s.hex: s for s, *_ in H.passes_at(H.candidates(segs, t0, Y.PIECE, c0), OT, t0 + c0, Y.PIECE)}
        for _, q in rh.iterrows():
            if q.hex in near:
                real.append((q.hex, near[q.hex], float(q.f0_contrast), float(q.shift_contrast), CT.f0_grid(q.cls, q.type)[1]))
        for name, dx, dy, tn, dt in HY:
            O = OT + [dx, dy, 0.0]
            cc = c0 + dt
            start = t0 + cc
            tests = []
            for seg, h, alt, sl, th in H.passes_at(H.candidates(segs, t0, Y.PIECE, cc), O, start, Y.PIECE):
                if sl >= S.SLANT or alt > Y.LOW_M:
                    continue
                cls = Y.cls_of(seg.type)
                st = CT.SETTINGS.get(cls, CT.SETTINGS["other"])
                w = CT._window(sp, seg, O, start, st["window"])
                r = dict(id=vid, hour=k, place=name, dx=dx, dy=dy, time=tn, hex=seg.hex, type=seg.type, cls=cls,
                         slant_m=round(sl), alt_m=round(alt), th_s=round(th, 1), thr=thr.get(cls, np.nan))
                if w is None:
                    r.update(z=np.nan)
                    rows.append(r)
                    continue
                tw, rr = w
                F0, nh = CT.f0_grid(cls, seg.type)
                Z = CT.contrast_z_numba(sp, tw, rr, F0, nh, CT.SLACK)
                if not np.isfinite(Z).any():
                    r.update(z=np.nan)
                    rows.append(r)
                    continue
                i, j = np.unravel_index(int(np.nanargmax(Z)), Z.shape)
                z1 = np.nanmax(Z[np.abs(CT.SLACK) <= 1.0 + 1e-9])
                z0 = np.nanmax(Z[np.abs(CT.SLACK) < 1e-9])
                r.update(z=float(Z[i, j]), f0=float(F0[j]), shift=float(CT.SLACK[i]), z_s1=float(z1), z_s0=float(z0))
                heard = r["z"] > r["thr"]
                if heard or (np.isfinite(z1) and z1 > r["thr"] - 3):
                    f0, s = r["f0"], r["shift"]
                    Zf = CT.contrast_z_numba(sp, tw, np.full(len(rr), float(np.median(rr))), F0, nh, CT.SLACK)
                    r["z_flat"] = float(np.nanmax(Zf)) if np.isfinite(Zf).any() else np.nan
                    Cf, ti, r_ = frame_contrast(sp, tw, rr, f0, nh, s)
                    cm = np.nanmean(Cf, 1)
                    pos = np.clip(cm[np.isfinite(cm)], 0, None)
                    r["transient"] = float(np.sort(pos)[::-1][:max(1, len(pos) // 10)].sum() / max(pos.sum(), 1e-9))
                    pr = persistence(sp, ti, r_, f0, nh, Cf)
                    stat = [(h_ + 1) for h_, (ra, zz) in enumerate(pr) if np.isfinite(ra) and ra >= 0.5 and zz >= 3]
                    r["persist_ratio"] = float(np.nanmax([p[0] for p in pr] + [-np.inf]))
                    r["stat_harm"] = ",".join(map(str, stat))
                    A = track(seg, O, start, tw, s, f0, nh)
                    own = other = False
                    for hx, sg, f0r, sr, nhr in real:
                        if not np.isfinite(f0r):
                            continue
                        B = track(sg, OT, t0 + c0, tw, sr, f0r, nhr)
                        if tracks_match(A, B):
                            own |= hx == seg.hex
                            other |= hx != seg.hex
                    r["own"], r["other"] = own, other
                    tests.append((r, A, tw))
                rows.append(r)
            # cross-aircraft exclusion inside the hypothesis: heard tests whose curves match, the lower z dropped
            hd = [x for x in tests if x[0]["z"] > x[0]["thr"]]
            for r, A, tA in hd:
                r["xexcl"] = any(q["z"] > r["z"] and tracks_match(A, on_times(tB, B, tA)) for q, B, tB in hd if q is not r)
        del sp
        print(vid, k, len(rows), flush=True)
    return rows


def cause(r):
    if r.get("own") is True:
        return "own aircraft (wrong geometry)"
    if r.get("other") is True:
        return "other aircraft"
    sh = str(r.get("stat_harm") or "")
    if sh and sh != "nan":
        hs = [int(x) for x in sh.split(",")]
        return "stationary line" if 1 in hs or r["cls"] == "jet" else "harmonic of stationary line"
    if r.get("transient", 0) >= 0.5:
        return "broadband transient"
    return "noise"


def summarise(D):
    D["cond"] = np.where(D.place == "truth", np.where(D.time == "0", "truth_right", "truth_wrongtime"),
                         np.where(D.time == "0", "wrongplace_right", "wrongplace_wrongtime"))
    D.loc[(D.place == "truth") & D.time.isin(["m2h", "p2h"]), "cond"] = "truth_pm2h"
    D["ring"] = D.place.str.extract(r"^(r\d+k|rand)")[0].fillna("truth")
    D["heard"] = (D.z > D.thr).fillna(False)
    H_ = D[D.heard].copy()
    H_["cause"] = [cause(r) for r in H_.to_dict("records")]
    D.loc[H_.index, "cause"] = H_.cause
    # slack variants: thresholds from the wrong moments at truth with the same max (5 % FA), per class
    cal = D[(D.place == "truth") & D.time.str.startswith("cal")]
    for v in ("z_s1", "z_s0"):
        t = {c: float(np.nanpercentile(g[v], 95)) for c, g in cal.groupby("cls")}
        D[f"heard_{v}"] = (D[v] > D.cls.map(t)).fillna(False)
    veto = dict(
        stationary=D.stat_harm.fillna("").astype(str).str.len().gt(0) & D.stat_harm.astype(str).ne("nan"),
        slope=(D.z - D.z_flat) < 1.0,
        transient=D.transient.fillna(0) >= 0.5,
        cross=D.xexcl.fillna(False).astype(bool),
    )
    dets = {"base": D.heard}
    for n, m in veto.items():
        dets[f"veto_{n}"] = D.heard & ~m.fillna(False)
    dets["veto_all4"] = D.heard & ~(veto["stationary"] | veto["slope"] | veto["transient"] | veto["cross"]).fillna(False)
    dets["slack_1s"] = D.heard_z_s1
    dets["slack_0s"] = D.heard_z_s0
    conds = ["truth_right", "truth_pm2h", "truth_wrongtime", "wrongplace_right", "wrongplace_wrongtime"]
    rem = {}
    for n, d in dets.items():
        row = {}
        for c in conds:
            m = D.cond == c
            row[c] = dict(tests=int(m.sum()), heard=int(d[m].sum()), rate=round(float(d[m].mean()), 4) if m.any() else None)
        nr = row["truth_pm2h"]["rate"] or 0.0
        row["above_chance_vs_pm2h"] = round(row["truth_right"]["heard"] - row["truth_right"]["tests"] * nr, 1)
        rem[n] = row
    false = H_[H_.place.ne("truth") | H_.time.ne("0")]
    shares = {}
    for c, g in false.groupby(D.cond):
        shares[c] = g.cause.value_counts().to_dict()
    shares["all false"] = false.cause.value_counts().to_dict()
    shares["true (truth, right time)"] = H_[(H_.place == "truth") & (H_.time == "0")].cause.value_counts().to_dict()
    byclass = {c: g.cause.value_counts().to_dict() for c, g in false.groupby("cls")}
    rates = D.groupby(["cond", "ring"]).heard.agg(["size", "mean"]).round(4).reset_index().to_dict("records")
    return D, dict(rule=__doc__, false_causes=shares, false_causes_by_class=byclass, heard_rate_by_condition=rates, remedies=rem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--hours", default="")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    Y.configure("nyc20")
    ids = [x for x in a.ids.split(",") if x] or list(Y.KEEP)
    hours = [int(x) for x in a.hours.split(",") if x]
    jobs = []
    for v in ids:
        Y.load(v, audio=False)
        jobs += [(v, [k]) for k in range(Y.n_hours(v)) if not hours or k in hours]
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = sum(pool.map(stream, jobs, chunksize=1), [])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D, summ = summarise(pd.DataFrame(rows))
    D.drop(columns=["dx", "dy"]).to_csv(out / "tests.csv", index=False)
    json.dump(summ, open(out / "summary.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("rule", "heard_rate_by_condition")}, indent=1, default=float))


if __name__ == "__main__":
    main()
