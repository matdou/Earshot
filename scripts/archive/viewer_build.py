"""Build a self-contained HTML viewer for one stream: rolling spectrogram + predicted Doppler curves + map of aircraft.

Usage: python -I scripts/viewer_build.py 81zxtE82Eik --hours 6,7 --out /path/to/outdir [--batch nyc20]
       (--hours all builds every hour of the stream; ~2 MB of PNG per hour.)
Output (never commit it): index.html (copied from scripts/archive/viewer/index.html), data.json, tiles/{lin,log}_<t0>.png, audio/<t0>.mp4 (AAC in an mp4 container; --audio, default on).

data.json fields:
  vid, t_start (UTC of video second 0), hours [..], tile_s, tile_cols_per_s, f_max, f_min_log, tiles [{t0, lin, log}]
  flights: list, one per (hex, hour) piece:
    hex, type, cls (rotor/prop/jet/unknown), callsign (null: not in the ADS-B parquet), hour,
    clock_s (stream clock used: video t -> UTC = t_start + t + clock_s: leave-one-hour-out clock - stream jet shift),
    z (z_contrast of contrast_passes.csv, scripts/archive/youtube_nyc_contrast.py), thr (its per-stream/class threshold),
    slant_m, alt_m, th_video_s (predicted CPA heard time, video s), f0_hz (contrast best f0, null if none),
    best_shift_s (contrast best clock slack, s; the curve is already drawn shifted by it),
    heard (z_contrast > thr; tonal only), loud_mid (broadband rise; not counted as heard), cause (diagnosed cause of a
    false 'heard', wrong-place/time viewer only), in_csv (pass evaluated in contrast_passes.csv),
    track: {t: video s (heard-time, i.e. emission + range/c), x, y: m east/north of camera, alt: m above camera, gs: m/s}
    curve: {t: video s (1 s step, incl. best_shift_s), r: Doppler ratio f_received/f_emitted (3 decimals)} -- only within 4 km
"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/archive"), str(ROOT / "scripts"), str(ROOT)]
import youtube_eval as Y, youtube_heard as H, youtube_nyc_diagnose as N, youtube_nyc_jets as J  # noqa: E402
from earshot import locate as L  # noqa: E402
from earshot.adsb import engine_class_8643  # noqa: E402
from earshot.score import predict_curve  # noqa: E402
from scipy import signal  # noqa: E402
from PIL import Image  # noqa: E402
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402,E401

FS, TILE, CPS, FMAX, FMIN_LOG, NROW = 4000, 600, 2, 2000.0, 20.0, 320
SHOW_M, CURVE_M, QCOL = 3500.0, 4000.0, 24


def tiles(vid, a, b, out):
    res = []
    for t0 in range(int(a), int(b), TILE):
        x = N.decode(vid, t0, t0 + TILE, FS)
        if len(x) < FS * 10:
            continue
        f, t, Z = signal.spectrogram(x, FS, nperseg=2048, noverlap=2048 - 500)
        P = 10 * np.log10(Z + 1e-14); P -= np.median(P, 1, keepdims=True)
        n = int(TILE * CPS); ti = np.clip((t * CPS).astype(int), 0, n - 1)
        G = np.full((len(f), n), -np.inf)
        np.maximum.at(G.T, ti, P.T)
        G[:, np.isinf(G).all(0)] = 0
        vmax = np.percentile(G[f < FMAX], 99.7)
        for kind, fr in (("lin", np.linspace(0, FMAX, NROW)), ("log", np.geomspace(FMIN_LOG, FMAX, NROW))):
            idx = np.clip(np.searchsorted(f, fr), 0, len(f) - 1)
            im = G[idx][::-1]
            rgb = (plt.get_cmap("magma")(np.clip(im / vmax, 0, 1))[..., :3] * 255).astype(np.uint8)
            Image.fromarray(rgb).quantize(QCOL, dither=Image.Dither.NONE).save(out / "tiles" / f"{kind}_{t0}.png", optimize=True)
        res.append(dict(t0=t0, lin=f"tiles/lin_{t0}.png", log=f"tiles/log_{t0}.png"))
        print("tile", t0, flush=True)
    return res


def audio_chunks(vid, a, b, out, kbps=48):
    """AAC mono chunks audio/<t0>.mp4 (mp4 container), same -ss origin as the spectrogram tiles (N.decode), so t0 = video second."""
    import subprocess
    (out / "audio").mkdir(exist_ok=True); res = []
    for t0 in range(int(a), int(b), TILE):
        f = out / "audio" / f"{t0}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t0), "-t", str(TILE), "-i", str(Y.AUDIO / f"{vid}.opus"),
                        "-vn", "-ac", "1", "-ar", "24000", "-c:a", "aac", "-b:a", f"{kbps}k", "-movflags", "+faststart", "-f", "mp4", str(f)], check=True)
        assert f.stat().st_size < 15e6, f
        res.append(dict(t0=t0, src=f"audio/{t0}.mp4")); print("audio", t0, f.stat().st_size, flush=True)
    return res


def build_flights(vid, hours, O, rows, clock_of):
    """Flight entries (see module doc) of the stream's loaded ADS-B (Y.load) seen from O (m, offsets frame), the
    stream clock of hour k = clock_of(k) (video t -> UTC = t_start + t + clock). rows: DataFrame indexed by
    (hour, hex) with z_contrast, thr_contrast, f0_contrast, shift_contrast, cls, heard_contrast, t_video_s and
    optional loud_mid, cause (one per tested pass)."""
    segs = list(Y.P["props"] + Y.P["jets"]); jets = {id(s) for s in Y.P["jets"]}
    ts = Y.P["t_start"]; flights = []
    fl = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 2)  # noqa: E731
    for k in hours:
        c = clock_of(k); t0 = ts + k * Y.PIECE; start = t0 + c
        lo, hi = k * Y.PIECE, (k + 1) * Y.PIECE
        for s in H.candidates(segs, t0, Y.PIECE, c):
            rel = s.xyz - O; h = np.hypot(rel[:, 0], rel[:, 1])
            if h.min() > SHOW_M:
                continue
            row = rows.loc[(k, s.hex)] if (k, s.hex) in rows.index else None
            if row is not None and isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            rng = np.linalg.norm(rel, axis=1)
            if row is not None:  # the row belongs to this piece only if its CPA heard time matches
                ic = int(np.argmin(h)); tcp = s.t[ic] + rng[ic] / L.C - ts - c
                if abs(tcp - row.t_video_s) > 120:
                    row = None
            tv = s.t + rng / L.C - ts - c  # heard time in video seconds
            m = (tv >= lo - 60) & (tv <= hi + 60) & (h <= SHOW_M + 1500)
            if m.sum() < 2:
                continue
            g = np.r_[0, np.cumsum(np.diff(tv[m]) >= 1.0)]  # subsample to >= 1 s
            keep = np.r_[True, np.diff(g) > 0]
            tt, rr = tv[m][keep], rel[m][keep]
            dt = np.gradient(s.t[m][keep]) if keep.sum() > 1 else np.ones(1)
            gs = np.hypot(np.gradient(rr[:, 0]), np.gradient(rr[:, 1])) / np.maximum(dt, 1e-3) if len(tt) > 1 else np.zeros(1)
            tq = np.arange(max(lo, tt[0]), min(hi, tt[-1]), 1.0) - k * Y.PIECE
            ratio, r = predict_curve(s, O, start, tq, c=L.C) if len(tq) else (np.array([]), np.array([]))
            ratio = np.exp(ratio); ok = np.isfinite(ratio) & (r <= CURVE_M)
            bs = float(row.shift_contrast) if row is not None and np.isfinite(row.shift_contrast) else 0.0
            cls = row.cls if row is not None else ("jet" if id(s) in jets else engine_class_8643(s.type))
            i = int(np.argmin(rng)); sl = float(rng[i])
            get = lambda name: (row[name] if row is not None and name in row.index else None)  # noqa: E731
            lm, cause = get("loud_mid"), get("cause")
            flights.append(dict(
                hex=s.hex, type=s.type, cls=cls, callsign=None, hour=k, clock_s=round(c, 2),
                z=fl(row.z_contrast) if row is not None else None, thr=fl(row.thr_contrast) if row is not None else None,
                best_shift_s=bs, slant_m=round(sl), alt_m=round(float(rel[i, 2])),
                th_video_s=round(float(tv[i]), 1), f0_hz=fl(row.f0_contrast) if row is not None else None,
                heard=bool(row is not None and row.heard_contrast), loud_mid=None if lm is None else bool(lm),
                cause=None if cause is None or (isinstance(cause, float) and not np.isfinite(cause)) else str(cause),
                in_csv=row is not None,
                track=dict(t=np.round(tt, 1).tolist(), x=np.round(rr[:, 0]).astype(int).tolist(),
                           y=np.round(rr[:, 1]).astype(int).tolist(), alt=np.round(rr[:, 2]).astype(int).tolist(),
                           gs=np.round(gs, 1).tolist()),
                curve=dict(t=np.round(tq[ok] + k * Y.PIECE + bs, 2).tolist(), r=np.round(ratio[ok], 4).tolist())))
        print("hour", k, "flights", sum(f["hour"] == k for f in flights), flush=True)
    return flights


def write(out, vid, hours, flights, notiles=False, audio=True, **extra):
    a0, b0 = min(hours) * Y.PIECE, (max(hours) + 1) * Y.PIECE
    tl = [] if notiles else tiles(vid, a0, b0, out)
    au = audio_chunks(vid, a0, b0, out) if audio else []
    data = dict(vid=vid, t_start=Y.P["t_start"], hours=hours, t_min=a0, t_max=b0, tile_s=TILE, tile_cols_per_s=CPS, f_max=FMAX,
                f_min_log=FMIN_LOG, tiles=tl, audio=au, flights=flights, **extra)
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    # also embed as data.js so index.html works from file:// without a server
    (out / "data.js").write_text("window.VIEWER_DATA=" + json.dumps(data, separators=(",", ":")) + ";")
    shutil.copy(ROOT / "scripts/archive/viewer/index.html", out / "index.html")
    print("wrote", out, len(flights), "flights", len(tl), "tiles")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vid"); ap.add_argument("--hours", default="6,7"); ap.add_argument("--out", required=True)
    ap.add_argument("--batch", default="nyc20"); ap.add_argument("--no-tiles", action="store_true")
    ap.add_argument("--audio", action=argparse.BooleanOptionalAction, default=True, help="write audio/<t0>.mp4 chunks")
    ap.add_argument("--passes", default="contrast_passes.csv")
    a = ap.parse_args()
    Y.configure(a.batch); vid = a.vid
    Y.load(vid, audio=False)
    hours = list(range(Y.n_hours(vid))) if a.hours == "all" else [int(h) for h in a.hours.split(",")]
    out = Path(a.out); (out / "tiles").mkdir(parents=True, exist_ok=True)
    off = J.pos_offset("truth"); O = np.array([off[0], off[1], 1.5])
    D = pd.read_csv(H.OUT / a.passes); D = D[(D.id == vid) & (D.tag == "true")].set_index(["hour", "hex"])
    import youtube_nyc_shift as S
    sh = S.stream_shifts()[vid]
    flights = build_flights(vid, hours, O, D, lambda k: H.loho_clocks(vid, k)["true"] - sh)
    write(out, vid, hours, flights, a.no_tiles, a.audio)


if __name__ == "__main__":
    main()
