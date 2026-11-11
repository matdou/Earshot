"""Ground truth check on AeroSonicDB: predicted Doppler curves from real ADS-B tracks vs. the tones
in real recordings, and tailoring of the forward model to that ground truth.

For every aircraft clip at one site on the days that have ADS-B:
  1. find the aircraft's track (ICAO hex) around the clip time;
  2. trace tonal ridges in the 20 s clip;
  3. for each assumption set (altitude source, terrain, clip-start offset within the 60 s
     recording), predict the curve at the published site and measure how well the best ridge follows
     it (inlier points within 0.6 %, residual after a free f0 and drift).
Then fit the microphone position itself on a grid around the published site (the published point is
deliberately approximate).

Usage: python scripts/history/gt_aerosonic.py SITE_ID ADSB.parquet [ADSB.parquet ...] --out DIR
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot import ridges as R  # noqa: E402
from earshot.adsb import engine_class  # noqa: E402
from earshot.audio import decode, spectrogram  # noqa: E402
from earshot.config import AudioConfig  # noqa: E402
from earshot.physics import received_log_ratio  # noqa: E402
from earshot.terrain import elevation  # noqa: E402
from earshot.traffic import FT, project  # noqa: E402

ROOT = "data/aerosonicdb"
RIDGES = {}  # clip file -> traced ridges
AUDIO = AudioConfig(target_fs=4000, win_s=1.024, hop_s=0.25, fmin=40, fmax=1500)
TOL = 0.006
TZ_CANDIDATES_H = (9.5, 10.5, 0.0)  # ACST, ACDT, UTC


def clip_ridges(path, n=6):
    sp = spectrogram(decode(path, AUDIO.target_fs), AUDIO)
    f, t, W = sp.f, sp.t, sp.W
    lf, L = R.to_logf(f, W, 45, 1400, 96)
    G = np.log(np.maximum(L, 1e-3))
    out = []
    for _ in range(n):
        path_, _ = R.viterbi_ridge(G, max_jump=4)
        val = G[path_, np.arange(len(path_))]
        for o in range(-3, 4):
            G[np.clip(path_ + o, 0, len(lf) - 1), np.arange(len(path_))] = -7
        on = val > 1.0
        if on.sum() >= 12:
            out.append((t[on], R.refine_peak(lf, L, path_)[on]))
    return out


def track(df, hexid, t0, t1):
    g = df[(df.hex == hexid) & (df.t >= t0) & (df.t <= t1)].sort_values("t")
    g = g[~g.t.duplicated()]
    return g if len(g) >= 4 else None


def predict(g, lat0, lon0, mic_xy, mic_z, alt_col, t_query, c=343.0):
    x, y = project(g.lat.to_numpy(), g.lon.to_numpy(), lat0, lon0)
    alt = g[alt_col].to_numpy(float)
    if alt_col == "alt_geom_ft":
        alt = np.where(np.isfinite(alt), alt, g.alt_baro_ft.to_numpy(float))
    te = np.arange(g.t.iloc[0], g.t.iloc[-1], 0.25)
    S = np.stack([np.interp(te, g.t, x), np.interp(te, g.t, y), np.interp(te, g.t, alt * FT)], 1)
    O = np.array([mic_xy[0], mic_xy[1], mic_z])
    tr, lr = received_log_ratio(S, te, O, c)
    rng = np.linalg.norm(S - O, axis=1)
    return np.interp(t_query, tr[0], lr[0], left=np.nan, right=np.nan), np.interp(t_query, tr[0], rng, left=np.nan, right=np.nan)


def match(tt, yy, pred):
    ok = np.isfinite(pred)
    if ok.sum() < 10:
        return 0, np.nan
    res = yy[ok] - pred[ok]
    ts = tt[ok] - tt[ok].mean()
    c = np.array([np.median(res), 0.0])
    for _ in range(4):
        r = res - (c[0] + c[1] * ts)
        inl = np.abs(r) < TOL
        if inl.sum() < 6:
            return 0, np.nan
        A = np.stack([np.ones(inl.sum()), ts[inl]], 1)
        c, *_ = np.linalg.lstsq(A, res[inl], rcond=None)
    r = res - (c[0] + c[1] * ts)
    inl = np.abs(r) < TOL
    return int(inl.sum()), float(np.sqrt(np.mean(r[inl] ** 2)))


def best_match(ridges, g, lat0, lon0, mic_xy, mic_z, alt_col, t_trig, offsets):
    """Best (inliers, rms, offset) over clip-start offsets and ridges."""
    best = (0, np.nan, np.nan, np.nan)
    for off in offsets:
        for tt, yy in ridges:
            pred, rng = predict(g, lat0, lon0, mic_xy, mic_z, alt_col, t_trig + off + tt)
            n, rms = match(tt, yy, pred)
            if n > best[0]:
                best = (n, rms, off, float(np.nanmin(rng)) if np.isfinite(rng).any() else np.nan)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site", type=int)
    ap.add_argument("adsb", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    txt = open(f"{ROOT}/locations.json").read().strip()
    loc = json.loads(txt if txt.endswith("}\n}") or txt.count("{") == txt.count("}") else txt + "\n}")[str(a.site)]
    lat0, lon0 = loc["lattitude"], loc["longitude"]
    ground = float(elevation(lat0, lon0))
    meta = pd.read_csv(f"{ROOT}/sample_meta.csv")
    files = {os.path.basename(f): f for f in glob.glob(f"{ROOT}/audio/*/*.wav")}
    df = pd.concat([pd.read_parquet(p) for p in a.adsb], ignore_index=True)
    df["hex"] = df["hex"].astype(str).str.lower()
    days = sorted({pd.Timestamp(t, unit="s").strftime("%Y-%m-%d") for t in [df.t.median()]} |
                  {os.path.basename(p)[5:13] for p in a.adsb})
    clips = meta[(meta["class"] == 1) & (meta.location_id == a.site)].copy()
    clips["day"] = clips.date.str.replace("-", "")
    clips = clips[clips.day.isin([d.replace("-", "") for d in days])]
    print(f"site {a.site} at {lat0}, {lon0}, terrain {ground:.0f} m; {len(clips)} aircraft clips on days {days}")

    # 1) which clock are the file times in? (aircraft must be near the site at the clip time)
    tz_votes = {}
    for _, c in clips.head(30).iterrows():
        loc_t = pd.Timestamp(f"{c.date} {c.time.replace('-', ':')}")
        for tz in TZ_CANDIDATES_H:
            t_utc = (loc_t - pd.Timedelta(hours=tz)).timestamp()
            g = track(df, str(c.hex_id).lower(), t_utc - 60, t_utc + 120)
            if g is None:
                continue
            x, y = project(g.lat.to_numpy(), g.lon.to_numpy(), lat0, lon0)
            if np.hypot(x, y).min() < 6000:
                tz_votes[tz] = tz_votes.get(tz, 0) + 1
    tz = max(tz_votes, key=tz_votes.get) if tz_votes else 9.5
    print("clock votes (hours ahead of UTC):", tz_votes, "-> using", tz)

    rows = []
    offsets = np.arange(0, 41, 2.0)
    for _, c in clips.iterrows():
        fn = files.get(c.filename)
        if fn is None:
            continue
        t_trig = (pd.Timestamp(f"{c.date} {c.time.replace('-', ':')}") - pd.Timedelta(hours=tz)).timestamp()
        g = track(df, str(c.hex_id).lower(), t_trig - 120, t_trig + 180)
        if g is None:
            rows.append(dict(file=c.filename, engtype=c.engtype, status="no_track"))
            continue
        ridges = clip_ridges(fn)
        RIDGES[c.filename] = ridges
        row = dict(file=c.filename, engtype=c.engtype, type=c.typedesig, cls=engine_class(c.typedesig),
                   alt_meta_ft=c.altitude, status="ok", n_ridges=len(ridges), src=str(g.src.iloc[0]))
        for alt_col in ("alt_baro_ft", "alt_geom_ft"):
            for zname, mic_z in (("terrain", ground + 1.5), ("sea", 1.5)):
                n, rms, off, rmin = best_match(ridges, g, lat0, lon0, (0.0, 0.0), mic_z, alt_col, t_trig, offsets)
                row[f"n_{alt_col[:-3]}_{zname}"] = n
                row[f"rms_{alt_col[:-3]}_{zname}"] = rms
                row[f"off_{alt_col[:-3]}_{zname}"] = off
                row["rmin_m"] = rmin
        # control: same ridges against the track 90 s earlier (wrong time)
        n_ctrl, *_ = best_match(ridges, g, lat0, lon0, (0.0, 0.0), ground + 1.5, "alt_baro_ft", t_trig - 90, offsets)
        row["n_control"] = n_ctrl
        rows.append(row)
        print(f"{c.filename[:30]} {c.typedesig:5s} rmin {row.get('rmin_m', np.nan):6.0f}  inliers baro/terrain {row['n_alt_baro_terrain']:3d} "
              f"geom/terrain {row['n_alt_geom_terrain']:3d} baro/sea {row['n_alt_baro_sea']:3d}  control {n_ctrl:3d}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(f"{a.out}/clips.csv", index=False)

    # 2) microphone position fit: total inliers on a grid around the published point
    ok = res[(res.status == "ok") & (res.n_alt_baro_terrain >= 15)]
    print(f"\nmatched clips (>= 15 inlier frames): {len(ok)} of {len(res)}")
    grid = [(float(dx), float(dy)) for dx in np.arange(-3000, 3001, 500) for dy in np.arange(-3000, 3001, 500)]
    score = np.zeros(len(grid))
    for _, r in ok.iterrows():
        c = clips[clips.filename == r.file].iloc[0]
        t_trig = (pd.Timestamp(f"{c.date} {c.time.replace('-', ':')}") - pd.Timedelta(hours=tz)).timestamp()
        g = track(df, str(c.hex_id).lower(), t_trig - 120, t_trig + 180)
        ridges = RIDGES[r.file]
        offs = r.off_alt_baro_terrain + np.array([-2.0, 0.0, 2.0])
        for k, (dx, dy) in enumerate(grid):
            score[k] += best_match(ridges, g, lat0, lon0, (dx, dy), ground + 1.5, "alt_baro_ft", t_trig, offs)[0]
    k = int(np.argmax(score))
    print(f"best microphone offset from the published point: east {grid[k][0]:+.0f} m, north {grid[k][1]:+.0f} m "
          f"(score {score[k]:.0f} vs {score[grid.index((0.0, 0.0))]:.0f} at the published point)")
    json.dump(dict(tz=tz, n_clips=int(len(res)), n_matched=int(len(ok)), grid=[list(map(float, g_)) for g_ in grid],
                   score=score.tolist(), best=list(map(float, grid[k]))), open(f"{a.out}/fit.json", "w"))


if __name__ == "__main__":
    main()
