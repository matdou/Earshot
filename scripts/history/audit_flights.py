"""Which aircraft that passed the microphone can actually be heard, and what can be measured?

For every flight (all engine classes) within R of a known microphone position during the
recording: predict its Doppler curve from ADS-B, trace ridges near its heard closest approach in
a low band (40-450 Hz) and a high band (200-3500 Hz), and test whether a ridge follows the
predicted curve (log-frequency residual after removing a constant f0 and a slow drift).
If heard, fit a straight pass to the matched ridge points and compare speed, slant distance and
CPA time with ADS-B.

Usage: python scripts/history/audit_flights.py AUDIO DAY.parquet LAT LON ELEV START_UNIX OUTDIR
"""
import json
import os
import sys

import numpy as np
from scipy.ndimage import median_filter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot import ridges as R  # noqa: E402
from earshot.adsb import engine_class, flights, load_day  # noqa: E402
from earshot.audio import Spectrogram, decode, spectrogram  # noqa: E402
from earshot.config import AudioConfig  # noqa: E402
from earshot.events import _fit  # noqa: E402
from earshot.score import predict_curve  # noqa: E402

R_MAX = 12000.0
BANDS = {
    "low": (AudioConfig(target_fs=2000, win_s=2.048, hop_s=0.5, fmin=40, fmax=450), 48),
    "high": (AudioConfig(target_fs=8000, win_s=0.512, hop_s=0.25, fmin=200, fmax=3500), 48),
}
TOL = 0.006  # log-frequency tolerance for a ridge point to count as on the predicted curve


def ridge_candidates(sp: Spectrogram, a, b, bpo, n=8):
    f, t, W = sp.window(a, b, sp.f[0], sp.f[-1])
    if len(t) < 20:
        return []
    lf, L = R.to_logf(f, W, f[0] * 1.02, f[-1] * 0.98, bpo)
    G = np.log(np.maximum(L, 1e-3))
    k = int(20.0 / (t[1] - t[0])) | 1
    G = G - median_filter(G, size=(1, k), mode="nearest")
    out = []
    for _ in range(n):
        path, _ = R.viterbi_ridge(G, max_jump=3)
        val = G[path, np.arange(len(path))]
        for o in range(-3, 4):
            G[np.clip(path + o, 0, len(lf) - 1), np.arange(len(path))] = -7
        on = val > 1.5
        if on.sum() >= 15:
            out.append((t[on], R.refine_peak(lf, L, path)[on], float(val[on].mean())))
    return out


def match(tt, yy, t_rec, lr):
    """Inlier points of a ridge on the predicted curve, with f0 and a linear drift profiled out."""
    pred = np.interp(tt, t_rec, lr, left=np.nan, right=np.nan)
    ok = np.isfinite(pred)
    if ok.sum() < 15:
        return None
    tt, yy, pred = tt[ok], yy[ok], pred[ok]
    res = yy - pred
    # robust: start from the median offset (no drift), then refit offset + drift on inliers
    c = np.array([np.median(res), 0.0])
    best = None
    for _ in range(4):
        r = res - (c[0] + c[1] * (tt - tt.mean()))
        best = np.abs(r) < TOL
        if best.sum() < 10:
            return None
        A = np.stack([np.ones(best.sum()), tt[best] - tt.mean()], 1)
        c, *_ = np.linalg.lstsq(A, res[best], rcond=None)
    return dict(n=int(best.sum()), frac=float(best.mean()), f0=float(np.exp(c[0])), t=tt[best], y=yy[best])


def main():
    audio, day, lat, lon, elev, start, outdir = sys.argv[1:8]
    lat, lon, elev, start = float(lat), float(lon), float(elev), float(start)
    os.makedirs(outdir, exist_ok=True)
    specs = {}
    for name, (cfg, _) in BANDS.items():
        cache = f"{outdir}/spec_{name}.npz"
        if os.path.exists(cache):
            specs[name] = Spectrogram.load(cache)
        else:
            specs[name] = spectrogram(decode(audio, cfg.target_fs), cfg)
            specs[name].save(cache)
    dur = specs["low"].t[-1]
    df = load_day(day)
    segs = flights(df, lat, lon, 15.0, start - 120, start + dur + 60, ground_m=elev, keep=("prop", "rotor", "unknown", "jet"))
    O = np.array([0.0, 0.0, 1.5])
    rows = []
    for s in segs:
        best = None
        null_n = 0
        for name, (cfg, bpo) in BANDS.items():
            sp = specs[name]
            lr, r = predict_curve(s, O, start, sp.t)
            if not np.isfinite(r).any() or np.nanmin(r) > R_MAX:
                continue
            i = int(np.nanargmin(r))
            h = sp.t[i]
            cands = ridge_candidates(sp, h - 90, h + 90, bpo)
            for tt, yy, strength in cands:
                m = match(tt, yy, sp.t, lr)
                if m and (best is None or m["n"] > best[1]["n"]):
                    best = (name, m, strength, h, float(np.nanmin(r)))
            # control: the same ridges against the curve shifted by +-45 s (wrong timing)
            for dt in (-45.0, 45.0):
                lr_s, _ = predict_curve(s, O, start + dt, sp.t)
                for tt, yy, _ in cands:
                    m = match(tt, yy, sp.t, lr_s)
                    if m:
                        null_n = max(null_n, m["n"])
        lr, r = predict_curve(s, O, start, specs["low"].t)
        if not np.isfinite(r).any() or np.nanmin(r) > R_MAX:
            continue
        i = int(np.nanargmin(r))
        # ADS-B truth at CPA: speed from the track, slant distance, altitude above ground
        k = int(np.argmin(np.linalg.norm(s.xyz - O, axis=1)))
        v_true = float(np.linalg.norm(s.xyz[min(k + 1, len(s.t) - 1)] - s.xyz[max(k - 1, 0)]) / max(1.0, s.t[min(k + 1, len(s.t) - 1)] - s.t[max(k - 1, 0)]))
        row = dict(hex=s.hex, type=s.type, cls=engine_class(s.type), cpa_m=float(np.nanmin(r)), alt_m=float(s.xyz[k, 2]),
                   v_true=v_true, heard_cpa_s=float(specs["low"].t[i]))
        heard = best is not None and best[1]["n"] >= 25 and best[1]["n"] > 1.5 * null_n
        row["heard"] = bool(heard)
        row["null_n"] = int(null_n)
        if best is not None:
            name, m, strength, h, _ = best
            row.update(band=name, n_match=m["n"], frac=round(m["frac"], 2), f0=round(m["f0"], 1), strength=round(strength, 2))
            if heard:
                fit = _fit(m["t"], m["y"])
                if fit is not None:
                    p, rms = fit[0], fit[1]
                    row.update(v_fit=float(p[1]), d_fit=float(p[2]), tcpa_fit_s=float(p[3]), fit_rms=rms)
        rows.append(row)
    rows.sort(key=lambda z: z["heard_cpa_s"])
    json.dump(rows, open(f"{outdir}/audit.json", "w"), indent=1)
    print(f"{'type':5s} {'class':6s} {'CPA m':>6s} {'alt m':>6s} {'v m/s':>5s} {'t min':>6s} | heard band  pts  f0     | v_fit d_fit  dt_cpa")
    for z in rows:
        line = f"{z['type']:5s} {z['cls']:6s} {z['cpa_m']:6.0f} {z['alt_m']:6.0f} {z['v_true']:5.0f} {z['heard_cpa_s'] / 60:6.2f} | "
        line += f"{'YES' if z['heard'] else 'no ':3s}   {z.get('band', '-'):5s} {z.get('n_match', 0):4d}/{z['null_n']:<4d} {z.get('f0', float('nan')):7.1f}"
        if "v_fit" in z:
            line += f" | {z['v_fit']:5.0f} {z['d_fit']:6.0f} {z['tcpa_fit_s'] - z['heard_cpa_s']:+6.1f}"
        print(line)


if __name__ == "__main__":
    main()
