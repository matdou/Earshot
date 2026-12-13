"""Measure the empirical radial Doppler spatial profile from 0 km to 10 km for 3 Doppler window lengths.

Directly tests the tail-widening hypothesis across all audible prop/rotor passes in Winter Park Dec 2 (2 hours):
  - Core only (±10 s)
  - Standard (±25 s)
  - Wide tails (±60 s)
Across radial offsets [0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0 km] (averaged over 4 cardinal directions).
Caches exact results to `out/tail_wall_10km.json`.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np

from earshot.core.audio import FS, decode_audio
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan
from earshot.core.tracks import load_tracks
from earshot.datasets.gt import load_gt
from .bench import OUT_DIR
from .locate_audio import FAST_CFG, _medsub_spec, classify_type
from .report_eval import CTRL_OFFSETS

OUT_JSON = OUT_DIR / "tail_wall_10km.json"
RADII_KM = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
WINDOWS = [("Core (±10 s)", 10.0), ("Standard (±25 s)", 25.0), ("Wide tails (±60 s)", 60.0)]


def run_tail_wall(force: bool = False) -> dict:
    if OUT_JSON.exists() and not force:
        return json.loads(OUT_JSON.read_text())

    t0 = time.perf_counter()
    wp_dir = Path("data/winterpark")
    gt = load_gt(wp_dir)
    assert gt is not None
    meta = json.loads((wp_dir / "metadata.json").read_text())
    wp_adsb = wp_dir / "adsb" / "adsb_20261202_winterpark.parquet"
    mic0 = np.array([0.0, 0.0, 15.0])
    all_shifts = np.concatenate([[0.0], CTRL_OFFSETS])

    # Load 2 hours of Winter Park audio & select all clean audible prop/rotor passes (<= 2.5 km at true mic)
    pass_pool = []
    for idx, true_iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        w0 = datetime.fromisoformat(true_iso).timestamp()
        audio = decode_audio(wp_dir / meta["clips"][idx]["file"], 0.0, 3600.0, fs=FS)
        specs = {cls: _medsub_spec(audio, FAST_CFG[cls]) for cls in ("prop", "rotor")}
        tracks = load_tracks([wp_adsb], gt[0], gt[1], w0 - 120.0, w0 + 3720.0, radius_km=14.0)
        for tr in tracks:
            cls = classify_type(tr.aircraft_type)
            if cls not in ("prop", "rotor"):
                continue
            d = np.linalg.norm(tr.xyz - mic0[None, :], axis=1)
            k = int(np.argmin(d))
            tc = float(tr.t[k])
            if float(d[k]) <= 2500.0 and (w0 + 80.0) <= tc <= (w0 + 3520.0):
                # Keep passes that are genuinely heard at true position so the decay curve measures spatial loss cleanly
                cfg, spec = FAST_CFG[cls], specs[cls]
                fidx, ratio, _ = predict_doppler(tr, mic0, w0, spec.t, window_half_s=25.0)
                if len(fidx) < 12:
                    continue
                zs, _ = time_scan(spec, fidx, ratio, all_shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                ok = np.isfinite(zs[1:])
                if np.isfinite(zs[0]) and ok.sum() >= 10:
                    snr0 = (float(zs[0]) - float(np.median(zs[1:][ok]))) / max(float(np.std(zs[1:][ok])), 1e-6)
                    if snr0 >= 2.0:
                        pass_pool.append((cls, tr, w0, spec))

    print(f"Selected {len(pass_pool)} audible prop/rotor passes across 2h Winter Park for 0–10 km tail wall.")

    profiles = {}
    for w_lbl, win_s in WINDOWS:
        mean_snr = []
        se_snr = []
        for r_km in RADII_KM:
            r_m = r_km * 1000.0
            offs = [(0.0, 0.0)] if r_km == 0.0 else [(r_m, 0.0), (-r_m, 0.0), (0.0, r_m), (0.0, -r_m)]
            snrs = []
            for cls, tr, w0, spec in pass_pool:
                cfg = FAST_CFG[cls]
                for dx, dy in offs:
                    mic_p = mic0 + np.array([dx, dy, 0.0])
                    fidx, ratio, _ = predict_doppler(tr, mic_p, w0, spec.t, window_half_s=win_s)
                    if len(fidx) < 10:
                        continue
                    zs, _ = time_scan(spec, fidx, ratio, all_shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                    ok = np.isfinite(zs[1:])
                    if np.isfinite(zs[0]) and ok.sum() >= 10:
                        med = float(np.median(zs[1:][ok]))
                        sd = max(float(np.std(zs[1:][ok])), 1e-6)
                        snrs.append((float(zs[0]) - med) / sd)
            arr = np.array(snrs, dtype=float)
            mean_snr.append(round(float(arr.mean()), 3))
            se_snr.append(round(float(arr.std() / math.sqrt(max(len(arr), 1))), 3))
        peak = max(mean_snr[0], 1e-6)
        profiles[w_lbl] = {
            "win_s": win_s,
            "mean_snr": mean_snr,
            "se_snr": se_snr,
            "norm": [round(v / peak, 3) for v in mean_snr],
        }
        print(f"  {w_lbl:<20}: 0km={mean_snr[0]:.2f}, 0.5km={mean_snr[2]:.2f}, 1km={mean_snr[3]:.2f}, 2km={mean_snr[5]:.2f}, 4km={mean_snr[7]:.2f}, 7km={mean_snr[9]:.2f}, 10km={mean_snr[10]:.2f}")

    out = {"n_passes": len(pass_pool), "radii_km": RADII_KM, "profiles": profiles}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {OUT_JSON} in {time.perf_counter()-t0:.1f} s")
    return out


if __name__ == "__main__":
    run_tail_wall(force=True)
