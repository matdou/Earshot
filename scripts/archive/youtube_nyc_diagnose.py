"""Why the nyc20 railcam hears few of its predicted close passes: tests of each candidate cause against the +-2 h nulls.

Passes are those of scripts/youtube_heard.py (leave-one-hour-out clocks, low <= 1,500 m, "heard" = after_any), at the
old estimate and at the fitted grid point (both halves together). For every pass, true clock and nulls alike, this adds
  bg_lo/mid/hi   band level (earshot.rotor bands) 30-120 s either side of the pass, minus the stream median (dB):
                 the masking background; bg_lo high = trains / road rumble (railcam)
  pump_db        sd of the 200-1000 Hz level over +-60 s, 2 s frames (level pumping / AGC, gusts)
  az_deg         azimuth of the closest approach seen from the camera (0 = north, 90 = east)
  gap_s          longest ADS-B sample gap within +-30 s of the closest approach
  hour_local     local time of day
and, for passes within 800 m slant, a timing scan of the tonal test (z at shifts -60..+60 s, both spectrograms):
  best_shift_s   shift with the highest z; a ridge displaced from the prediction shows as |best_shift| large with z high.
Also: audio length vs stream wall time per stream, silent share, codec band levels (from prep's piece.json).

Steps (cache data/youtube/eval_nyc20/<id>/diag.pkl; results/youtube_nyc20/diagnosis.json has no coordinates):
  collect [--procs 4]   per stream features (decodes audio for the timing scan)
  stats                 rates by bin, true vs null -> diagnosis.json
  figs --out DIR        spectrogram grids (never in git)
"""
import argparse
import json
import multiprocessing as mp
import pickle
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]  # scripts/, repo root
import youtube_eval as Y  # noqa: E402
import youtube_heard as H  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.score import predict_curve  # noqa: E402

GFIT = int(np.argmin(np.hypot(H.GRID[:, 0] - 0.0, H.GRID[:, 1] + 333.0)))
TAGS = ("true", "m2h", "p2h")
NEAR = 800.0
SHIFTS = np.arange(-60.0, 61.0, 2.0)
NY = ZoneInfo("America/New_York")


def decode(vid, a, b, fs):
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(max(0.0, a)), "-t", str(b - max(0.0, a)), "-i", str(Y.AUDIO / f"{vid}.opus"),
           "-ac", "1", "-ar", str(fs), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).astype(np.float64)


def collect(vid):
    f = Y.WORK / vid / "diag.pkl"
    if f.exists():
        return vid
    from scipy.signal import resample_poly
    from earshot import rotor
    from earshot.audio import spectrogram
    from earshot.config import AudioConfig
    Y.configure("nyc20")
    Y.load(vid, audio=False)
    segs = [s for s in Y.P["props"] + Y.P["jets"] if Y.cls_of(s.type) != "jet"]
    n = Y.n_hours(vid)
    band = np.concatenate([np.load(Y.hour_dir(vid, k) / "rotor.npz")["band_db"][:, :int(Y.PIECE / rotor.HOP)] for k in range(n)], 1)
    med = np.median(band, 1)
    rows, keep = [], {}
    for k in range(n):
        clocks = H.loho_clocks(vid, k)
        t0 = Y.P["t_start"] + k * Y.PIECE
        x8 = None
        sps = {}
        for tag in TAGS:
            c = clocks[tag]
            start = t0 + c
            cand = H.candidates(segs, t0, Y.PIECE, c)
            for g in (H.CENTRE, GFIT):
                O = np.array([H.GRID[g][0], H.GRID[g][1], 1.5])
                for seg, h, alt, sl, th in H.passes_at(cand, O, start, Y.PIECE):
                    if alt > Y.LOW_M:
                        continue
                    i = int((k * Y.PIECE + th) / rotor.HOP)
                    w = lambda a, b: band[:, max(0, i + int(a / rotor.HOP)):max(0, i + int(b / rotor.HOP))]
                    bg = np.median(np.concatenate([w(-120, -30), w(30, 120)], 1), 1) - med
                    mid = w(-60, 60)[1]
                    pump = float(np.std(mid[: len(mid) // 4 * 4].reshape(-1, 4).mean(1))) if len(mid) >= 8 else np.nan
                    j = int(np.argmin(np.hypot(*(seg.xyz[:, :2] - O[:2]).T)))
                    near_t = np.abs(seg.t - seg.t[j]) <= 30
                    gap = float(np.diff(seg.t[near_t]).max()) if near_t.sum() > 1 else 60.0
                    dx, dy = seg.xyz[j, :2] - O[:2]
                    r = dict(vid=vid, hour=k, tag=f"loho_{tag}", g=g, hex=seg.hex, bg_lo=bg[0], bg_mid=bg[1], bg_hi=bg[2], pump_db=pump,
                             az_deg=float(np.degrees(np.arctan2(dx, dy)) % 360), gap_s=gap,
                             hour_local=datetime.fromtimestamp(start + th, timezone.utc).astimezone(NY).hour)
                    if sl <= NEAR and g == GFIT:
                        if x8 is None:
                            x8 = decode(vid, k * Y.PIECE, (k + 1) * Y.PIECE, 8000)
                            for b_, cfg in (("lo", AudioConfig()), ("hi", H.CFG_HI)):
                                sp = spectrogram(resample_poly(x8, cfg.target_fs, 8000).astype(np.float32), cfg)
                                sps[b_] = (sp, np.log(np.maximum(sp.W, 1e-3)))
                        tseg = L.trim(seg, O)
                        for b_, (sp, lp) in sps.items():
                            base = H.base_hi(sp, lp, tseg, O, start) if b_ == "hi" else None
                            zs = L.flight_zs(sp, lp, tseg, O, start, base, shifts=SHIFTS)[0] if len(tseg.t) >= 3 else np.full(len(SHIFTS), np.nan)
                            ok = np.isfinite(zs).any()
                            r[f"zmax_{b_}"] = float(np.nanmax(zs)) if ok else np.nan
                            r[f"shift_{b_}"] = float(SHIFTS[int(np.nanargmax(zs))]) if ok else np.nan
                            r[f"z0_{b_}"] = float(zs[len(SHIFTS) // 2])
                        keep[(k, f"loho_{tag}", seg.hex)] = dict(t=seg.t, xyz=seg.xyz, type=seg.type, start=start, O=O, th=th,
                                                                 off=k * Y.PIECE)
                    rows.append(r)
    pickle.dump(dict(rows=rows, keep=keep), open(f, "wb"))
    print(vid, len(rows), flush=True)
    return vid


def cmd_collect(a):
    ids = [v for v in Y.KEEP if (Y.WORK / v / "clock_scan.npy").exists()]
    with mp.get_context("fork").Pool(a.procs) as pool:
        for v in pool.imap_unordered(collect, ids):
            pass


def table():
    D = H.load_all()
    D = D[D.low & D.tag.isin([f"loho_{t}" for t in TAGS]) & D.g.isin([H.CENTRE, GFIT])]
    X = pd.DataFrame([r for v in Y.KEEP if (Y.WORK / v / "diag.pkl").exists()
                      for r in pickle.load(open(Y.WORK / v / "diag.pkl", "rb"))["rows"]])
    D = D.merge(X, on=["vid", "hour", "tag", "g", "hex"], how="left")
    D["null"] = D.tag != "loho_true"
    return D


def by(D, col, bins, det="after_any"):
    out = []
    cut = pd.cut(D[col], bins) if bins is not None else D[col]
    for b, g in D.groupby(cut, observed=True):
        t, n = g[~g.null], g[g.null]
        if len(t) < 5:
            continue
        rt, rn = t[det].mean(), (n[det].mean() if len(n) else np.nan)
        out.append(dict(bin=str(b), passes=len(t), heard=int(t[det].sum()), rate=round(rt, 3), null_n=len(n), null_rate=round(rn, 3),
                        above_chance=round(rt - rn, 3)))
    return out


def cmd_stats(a):
    D = table()
    F = D[D.g == GFIT]
    res = dict(rule=__doc__.split("Steps")[0].strip(), heard_def="after_any (tonal_lo | tonal_hi | loud_mid), low passes, "
               "leave-one-hour-out clocks; 'rate' = true clock, 'null_rate' = same bin at -2 / +2 h", fitted_vs_estimate={})
    for name, g in (("estimate", H.CENTRE), ("fitted", GFIT)):
        res["fitted_vs_estimate"][name] = by(D[D.g == g], "slant", [0, 400, 800, 1500, 2500, 3500])
    res["by_slant_m"] = by(F, "slant", [0, 300, 500, 800, 1200, 2000, 3500])
    res["by_alt_m"] = by(F, "alt", [0, 200, 350, 500, 800, 1500])
    res["by_cls"] = by(F, "cls", None)
    near = F[F.slant <= NEAR]
    res["near_800m"] = dict(
        by_cls=by(near, "cls", None), by_az_deg=by(near, "az_deg", [0, 90, 180, 270, 360]),
        by_bg_lo_db=by(near, "bg_lo", [-30, -2, 0, 2, 5, 40]), by_bg_mid_db=by(near, "bg_mid", [-30, -2, 0, 2, 5, 40]),
        by_pump_db=by(near, "pump_db", [0, 1, 2, 3, 5, 40]), by_hour_local=by(near, "hour_local", [0, 9, 12, 15, 18, 24]),
        by_gap_s=by(near, "gap_s", [0, 2, 5, 10, 61]), by_type=by(near[near.type.isin(near[~near.null].type.value_counts().index[:8])], "type", None),
        by_stream=by(near, "vid", None))
    # train noise: lo band > +5 dB over the stream median around the pass
    for name, m in (("bg_lo_gt5dB", near.bg_lo > 5), ("bg_lo_le5dB", near.bg_lo <= 5)):
        res["near_800m"][f"train_{name}_share_true"] = round(float(m[~near.null].mean()), 3)
    # timing scan: is the ridge displaced? |best shift| for confident detections, true vs null
    s = near.copy()
    s["zbest"] = s[["zmax_lo", "zmax_hi"]].max(axis=1)
    s["shift"] = np.where(s.zmax_lo >= s.zmax_hi, s.shift_lo, s.shift_hi)
    s["z0"] = s[["z0_lo", "z0_hi"]].max(axis=1)
    tim = {}
    for nm, g in (("true", s[~s.null]), ("null", s[s.null])):
        strong = g[g.zbest > 6]
        tim[nm] = dict(passes=len(g), strong_z6=len(strong), strong_rate=round(len(strong) / max(1, len(g)), 3),
                       strong_abs_shift_median_s=round(float(strong["shift"].abs().median()), 1) if len(strong) else None,
                       strong_within_10s=int((strong["shift"].abs() <= 10).sum()),
                       strong_offset_gt20s=int((strong["shift"].abs() > 20).sum()),
                       offset_gt20s_not_heard=int(((strong["shift"].abs() > 20) & ~strong.after_any).sum()))
    res["near_800m"]["timing_scan_pm60s"] = tim
    # streams: audio length vs wall time, silence, codec bands
    st = []
    for v in Y.KEEP:
        qc = [json.load(open(Y.hour_dir(v, k) / "piece.json"))["qc"] for k in range(Y.n_hours(v))]
        st.append(dict(vid=v, audio_minus_wall_s=round(Y.audio_seconds(v) - Y.starts()[v][1], 1),
                       silent_share=round(float(np.mean([q["silent_share"] for q in qc])), 4),
                       db_40_450=round(float(np.median([q["db_40_450"] for q in qc])), 1),
                       db_450_2k=round(float(np.median([q["db_450_2k"] for q in qc])), 1),
                       db_2k_4k=round(float(np.median([q["db_2k_4k"] for q in qc])), 1),
                       level_iqr_db=round(float(np.median([q["level_iqr_db"] for q in qc])), 1)))
    pv = pd.read_csv(Y.OUT / "per_video.csv").set_index("id")
    for r in st:
        r["clock_best_s"] = float(pv.clock_best_s.get(r["vid"], np.nan))
        g = near[(near.vid == r["vid"]) & ~near.null]
        r["near_heard"] = f"{int(g.after_any.sum())}/{len(g)}"
    res["streams"] = st
    S = pd.DataFrame(st)
    res["streams_summary"] = dict(audio_minus_wall_s_median=float(S.audio_minus_wall_s.median()),
                                  audio_minus_wall_s_range=[float(S.audio_minus_wall_s.min()), float(S.audio_minus_wall_s.max())],
                                  silent_share_max=float(S.silent_share.max()), clock_best_s_abs_median=float(S.clock_best_s.abs().median()))
    Y.OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Y.OUT / "diagnosis.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rule", "streams")}, indent=1, default=float))


# ---------------------------------------------------------------- figures
def panel(ax, vid, kp, row, label):
    from scipy import signal
    from earshot.adsb import blade_pass_range
    from earshot.traffic import Segment
    fs = 4000
    a = kp["off"] + kp["th"] - 60
    x = decode(vid, a, a + 120, fs)
    f, t, Z = signal.spectrogram(x, fs, nperseg=2048, noverlap=1792)
    t = t - 60
    P = 10 * np.log10(Z + 1e-14)
    P = P - np.median(P, 1, keepdims=True)
    ax.pcolormesh(t, f, P, shading="auto", cmap="magma", vmin=0, vmax=np.percentile(P[f < 2000], 99.7))
    seg = Segment(row.hex, kp["type"], kp["t"], kp["xyz"], None, None)
    tq = kp["th"] + np.linspace(-60, 60, 241)
    lr, _ = predict_curve(seg, kp["O"], kp["start"], tq, c=L.C)
    ratio = np.exp(lr)
    # source frequency: the f0 whose curve is brightest in this window (prop: blade-pass harmonics; rotor: 250-800 Hz line)
    rng = blade_pass_range(kp["type"]) if row.cls == "prop" else None
    f0s = np.arange(rng[0] * 0.85, rng[1] * 1.15, 0.5) if rng else np.arange(250.0, 800.0, 1.0)
    ok = np.isfinite(ratio)
    ti = np.clip(np.searchsorted(t, tq[ok] - kp["th"]), 0, len(t) - 1)
    best = max(f0s, key=lambda f0: np.mean(P[np.clip((f0 * ratio[ok] / (f[1] - f[0])).astype(int), 0, len(f) - 1), ti]))
    nh = 6 if rng else 2
    for hn in range(1, nh + 1):
        if best * hn < 2000:
            ax.plot(tq - kp["th"], best * hn * ratio, "--", color="cyan", lw=0.6)
    ax.axvline(0, color="w", lw=0.8, ls=":")
    ax.set_ylim(0, 2000)
    ax.set_title(f"{label}{row.type}  slant {row.slant:.0f} m  alt {row.alt:.0f} m\nz_lo {row.z_lo:.1f} z_hi {row.z_hi:.1f}"
                 + (f"  best shift {row['shift']:+.0f} s (z {row.zbest:.1f})" if np.isfinite(row.get("zbest", np.nan)) else ""), fontsize=7)
    ax.tick_params(labelsize=6)
    return best


def cmd_figs(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = table()
    s = D[(D.g == GFIT) & (D.tag == "loho_true") & (D.slant <= NEAR)].copy()
    s["zbest"] = s[["zmax_lo", "zmax_hi"]].max(axis=1)
    s["shift"] = np.where(s.zmax_lo >= s.zmax_hi, s.shift_lo, s.shift_hi)
    keeps = {v: pickle.load(open(Y.WORK / v / "diag.pkl", "rb"))["keep"] for v in s.vid.unique()}
    sets = {
        "a_not_heard": s[~s.after_any & (s.zbest.fillna(0) < 5)].sort_values("slant").groupby("cls").head(4).head(6),
        "b_heard": s[s.after_any & (s.z_lo.fillna(0).clip(lower=s.z_hi.fillna(0)) > 6)].sort_values("slant").groupby("cls").head(3).head(6),
        "c_offset": s[(s["shift"].abs() > 20) & (s.zbest > 7)].sort_values("zbest", ascending=False).head(4),
    }
    caps = []
    for name, sel in sets.items():
        if not len(sel):
            caps.append(f"{name}.png: no case")
            continue
        n = len(sel)
        fig, axs = plt.subplots(2, 3 if n > 4 else 2, figsize=(11 if n > 4 else 8, 6.5), squeeze=False)
        for ax in axs.flat[n:]:
            ax.axis("off")
        for j, (ax, (_, r)) in enumerate(zip(axs.flat, sel.iterrows())):
            kp = keeps[r.vid][(r.hour, r.tag, r.hex)]
            f0 = panel(ax, r.vid, kp, r, f"{chr(65 + j)}. ")
            caps.append(f"{name}.png {chr(65 + j)}: {r.type} ({r.cls}) slant {r.slant:.0f} m alt {r.alt:.0f} m, z_lo {r.z_lo:.1f} z_hi {r.z_hi:.1f}, "
                        f"heard={bool(r.after_any)}, best timing shift {r['shift']:+.0f} s at z {r.zbest:.1f}, fitted f0 {f0:.0f} Hz, "
                        f"background lo {r.bg_lo:+.1f} dB mid {r.bg_mid:+.1f} dB vs stream median")
        for ax in axs[:, 0]:
            ax.set_ylabel("Hz", fontsize=7)
        for ax in axs[-1]:
            ax.set_xlabel("s from predicted closest approach", fontsize=7)
        fig.suptitle({"a_not_heard": "Close passes NOT heard (dashed: predicted Doppler curves, dotted: predicted CPA)",
                      "b_heard": "Close passes heard", "c_offset": "Strong ridge away from the predicted time"}[name], fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=150)
        plt.close(fig)
    (out / "captions.txt").write_text("Spectrograms 0-2 kHz, 120 s around the predicted closest approach (heard time), level "
                                      "relative to the window median per frequency. Fitted camera position, leave-one-hour-out clock.\n"
                                      + "\n".join(caps) + "\n")
    print("\n".join(caps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "stats", "figs"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    Y.configure("nyc20")
    dict(collect=cmd_collect, stats=cmd_stats, figs=cmd_figs)[a.cmd](a)


if __name__ == "__main__":
    main()
