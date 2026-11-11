"""E3: can Doppler ridges be measured in real aircraft audio, and how precisely?

AeroSonicDB (Adelaide): 642 ADS-B-triggered aircraft clips (20 s), 1,248 no-aircraft clips.
For each clip: whitened log-frequency spectrogram -> harmonic stack -> Viterbi ridge ->
constant-velocity flyby fit. Outputs ridge strength (for a detection ROC against silence clips),
residual scatter sigma(log f), fitted (v, d) and the ADS-B altitude for comparison.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.optimize import curve_fit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from earshot import ridges as R  # noqa: E402

ROOT = "data/aerosonicdb"
BPO = 96
FMIN, FMAX = 40.0, 2000.0


def load(fn):
    x, fs = sf.read(fn, dtype="float64")
    if x.ndim > 1:
        x = x.mean(1)
    return x, fs


def analyse(x, fs, ref_med=None, harmonics=(1, 2, 3, 4)):
    f, t, P = R.spectrogram(x, fs)
    W = R.whiten(P, ref=None if ref_med is None else ref_med)
    lf, L = R.to_logf(f, W, FMIN, FMAX, BPO)
    G = R.harmonic_stack(lf, L, harmonics, BPO) if len(harmonics) > 1 else np.log(np.maximum(L, 1e-3))
    path, score = R.viterbi_ridge(G, max_jump=3)
    strength = float(np.mean(G[path, np.arange(len(path))]))
    # refine on the harmonic with most power along the path
    best_n, best_p = 1, -np.inf
    for n in harmonics:
        s = int(round(np.log2(n) * BPO))
        idx = path + s
        if idx.max() >= len(lf):
            continue
        pw = np.mean(np.log(np.maximum(L[idx, np.arange(len(path))], 1e-3)))
        if pw > best_p:
            best_n, best_p = n, pw
    idx = path + int(round(np.log2(best_n) * BPO))
    y = R.refine_peak(lf, L, idx)
    return t, y, strength, best_n


def fit_flyby(t, y):
    best = None
    for t0 in np.linspace(t.min(), t.max(), 7):
        for v in (40.0, 70.0):
            for d in (200.0, 800.0, 2000.0):
                try:
                    p, _ = curve_fit(R.flyby_logf, t, y, p0=[np.median(y), v, d, t0],
                                     bounds=([np.log(20), 15, 30, t.min() - 40], [np.log(5000), 150, 8000, t.max() + 40]),
                                     maxfev=4000)
                except Exception:
                    continue
                r = y - R.flyby_logf(t, *p)
                s = float(np.sqrt(np.mean(r ** 2)))
                if best is None or s < best[1]:
                    best = (p, s)
    return best


def main():
    meta = pd.read_csv(f"{ROOT}/sample_meta.csv")
    files = {os.path.basename(f): f for f in glob.glob(f"{ROOT}/audio/*/*.wav")}
    meta = meta[meta.filename.isin(files)]
    rows = []
    for k, r in enumerate(meta.itertuples()):
        x, fs = load(files[r.filename])
        t, y, strength, n = analyse(x, fs)
        _, _, strength1, _ = analyse(x, fs, harmonics=(1,))
        row = dict(file=r.filename, cls=0, strength=strength,
                   strength_single=strength1, loc=int(r.location_id), harmonic=n)
        row["cls"] = int(meta.loc[r.Index, "class"])
        row["engtype"] = meta.loc[r.Index, "engtype"] if row["cls"] else "none"
        row["alt_ft"] = float(r.altitude)
        if row["cls"] == 1:
            # smooth-curve residual: robust to the model being wrong
            fb = fit_flyby(t, y)
            if fb is not None:
                p, s = fb
                row.update(fit_rms=s, f0=float(np.exp(p[0])), v=float(p[1]), d=float(p[2]), t0=float(p[3]))
            # model-free scatter: residual about a 5-point running median (frame-to-frame jitter)
            from scipy.ndimage import median_filter
            row["jitter"] = float(np.median(np.abs(y - median_filter(y, 9, mode="nearest"))) * 1.4826)
            row["swing"] = float(np.percentile(y, 95) - np.percentile(y, 5))
            row["fmed"] = float(np.exp(np.median(y)))
        rows.append(row)
        if k % 200 == 0:
            print(k, flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/e3_real_audio.csv", index=False)

    # summary
    from sklearn.metrics import roc_auc_score  # noqa
    summ = {}
    for col in ["strength", "strength_single"]:
        for loc in [0, 1, 2, "all"]:
            d = df if loc == "all" else df[df["loc"] == loc]
            if d.cls.nunique() == 2:
                summ[f"auc_{col}_loc{loc}"] = float(roc_auc_score(d.cls, d[col]))
    a = df[df.cls == 1]
    sil = df[df.cls == 0]
    thr = float(np.percentile(sil.strength, 95))
    summ["thr_5pct_FA"] = thr
    summ["recall_at_5pct_FA"] = {k: float((g.strength > thr).mean()) for k, g in a.groupby("engtype")}
    det = a[a.strength > thr]
    summ["jitter_median_logf"] = {k: float(g.jitter.median()) for k, g in det.groupby("engtype")}
    summ["fit_rms_median_logf"] = {k: float(g.fit_rms.median()) for k, g in det.groupby("engtype")}
    summ["swing_median_logf"] = {k: float(g.swing.median()) for k, g in det.groupby("engtype")}
    det = det.assign(alt_m=det.alt_ft * 0.3048)
    summ["d_over_alt_median_by_loc"] = {int(k): float((g.d / g.alt_m.clip(lower=30)).median()) for k, g in det.groupby("loc")}
    summ["frac_d_ge_0.7alt_loc0"] = float(((det[det["loc"] == 0].d) >= 0.7 * det[det["loc"] == 0].alt_m).mean())
    summ["v_median_by_engtype"] = {k: float(g.v.median()) for k, g in det.groupby("engtype")}
    json.dump(summ, open("results/e3_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
