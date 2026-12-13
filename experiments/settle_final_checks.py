"""Settle the 4 final referee checks before writing up the ORCS E4200 detection & decision sections:

1. Zero-detection clips check:
   - Verify whether any active clip (n_passes >= 1) was dropped (none were; only 0-pass chunks were absent).
   - Check why sparse clips had 0/14 zero-detection clips (clock-locking vs genuine high p_hat).
   - Re-cut NYC (10h) + Winter Park Dec 2 (2h) into pure fixed 10-minute windows (NO per-window clock lock)
     to measure unbiased observed vs predicted P(zero detections) under Indep vs Random-Intercept.
2. `is_night` CV & within-WinterPark check:
   - Check which environments contain night passes.
   - Run `log(dist) + type + is_night` through the exact 9-fold LORO CV (Logit & Random-Intercept)
     and strictly within Winter Park.
3. Flatness scaling check (`+1.04` vs `+0.42 / +0.19`):
   - Verify exact pooled vs within-site standard deviations of `flatness_db` (pure standardization scaling!).
4. Why the naive likelihood failed — test BOTH candidates:
   - Candidate A: Assumed false-match rate q = 0.01 vs calibrated q = 0.0621 on the 432 time-decoy shifts.
   - Candidate B: Place decoys at 0.5, 1.0, 2.0, 5.0 km offsets (NYC 3h + Winter Park Dec 2 2h) —
     measure false-match rate & Binomial vs Beta-Binomial clustering (rho_place, dispersion ratio).
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import expit

from earshot.core.audio import FS, decode_audio
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan
from earshot.core.tracks import load_tracks
from earshot.datasets.gt import load_gt
from .bench import OUT_DIR
from .dataset import ADSB_PATHS, AUDIO_PATH, CAM_LAT, CAM_LON, CLOCKS_CSV, MIC_XYZ, STREAM_ID
from .fit_detection_models import (
    PASSES_CSV,
    _auc_score,
    fit_logit,
    fit_random_intercept_logit,
)
from .locate_audio import FAST_CFG, _medsub_spec, classify_type
from .report_eval import CTRL_OFFSETS
from .verify_detection_checks import (
    DECOY_CSV,
    _add_recording_and_night,
    _clip_marg_ll_logit,
    _clip_marg_ll_re,
    fit_binom_vs_betabinom,
)


def main() -> None:
    t0 = time.perf_counter()
    df = _add_recording_and_night(pd.read_csv(PASSES_CSV))
    y = df["heard"].to_numpy(dtype=float)
    ld = df["log_dist"].to_numpy(dtype=float)
    is_rotor = (df["cls"] == "rotor").to_numpy(dtype=float)
    is_jet = (df["cls"] == "jet").to_numpy(dtype=float)
    is_night = df["is_night"].to_numpy(dtype=float)
    flat_raw = df["flatness_db"].to_numpy(dtype=float)
    ones = np.ones(len(df), dtype=float)
    rec_groups = sorted(df["rec_group"].unique())
    gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
    z_n, w_n = math.sqrt(2.0) * gh_x, gh_w / math.sqrt(math.pi)

    # =========================================================================
    # 1. Flatness scaling check (+1.04 vs +0.42 / +0.19)
    # =========================================================================
    print("=== 1. FLATNESS STANDARDIZATION CHECK (+1.04 vs +0.42 / +0.19) ===")
    sd_all = float(flat_raw.std())
    print(f"  Pooled std(flatness_db) = {sd_all:.3f} dB")
    for env_nm in ("NYC", "WinterPark", "A2O"):
        sub = df["env"].to_numpy() == env_nm
        sd_s = float(flat_raw[sub].std())
        print(f"  {env_nm:<12} std(flatness_db) = {sd_s:.3f} dB  (ratio pooled/within = {sd_all/max(sd_s,1e-6):.2f}x)")
    # Fit FE using RAW flatness_db (unstandardized, per 1 dB) so units match identically!
    is_a2o = (df["env"] == "A2O").to_numpy(dtype=float)
    is_wp = (df["env"] == "WinterPark").to_numpy(dtype=float)
    is_man = (df["env"] == "Manhattan").to_numpy(dtype=float)
    m_fe_raw = fit_logit(np.column_stack([ones, ld, is_rotor, is_jet, flat_raw, is_a2o, is_wp, is_man]), y)
    print(f"  Per 1 dB (RAW flatness_db) with Env FE : beta = {m_fe_raw['beta'][4]:+.3f} (SE={m_fe_raw['se'][4]:.3f})")
    for env_nm in ("NYC", "WinterPark", "A2O"):
        sub = df["env"].to_numpy() == env_nm
        ms = fit_logit(np.column_stack([np.ones(sub.sum()), ld[sub], is_rotor[sub], is_jet[sub], flat_raw[sub]]), y[sub])
        print(f"  Per 1 dB (RAW flatness_db) within {env_nm:<10}: beta = {ms['beta'][4]:+.3f} (SE={ms['se'][4]:.3f})")

    # =========================================================================
    # 2. `is_night` distribution, within-WinterPark check, and 9-fold LORO CV
    # =========================================================================
    print("\n=== 2. `is_night` DISTRIBUTION, WITHIN-SITE & 9-FOLD LORO CV ===")
    print("  Night passes by env:")
    for env_nm, g in df.groupby("env"):
        print(f"    {env_nm:<12}: {int(g['is_night'].sum()):3d} night / {len(g):3d} total passes")

    sub_wp = df["env"].to_numpy() == "WinterPark"
    m_wp_n = fit_logit(np.column_stack([np.ones(sub_wp.sum()), ld[sub_wp], is_rotor[sub_wp], is_jet[sub_wp], is_night[sub_wp]]), y[sub_wp])
    print(f"  Within-WinterPark only (n={sub_wp.sum()}): beta_night = {m_wp_n['beta'][4]:+.3f} (SE={m_wp_n['se'][4]:.3f}, z={m_wp_n['beta'][4]/m_wp_n['se'][4]:+.2f})")

    # 9-fold LORO CV for: (a) dist+type, (b) dist+type+is_night
    for tag, use_night in [("dist + type (no night)", False), ("dist + type + is_night", True)]:
        oof_l, oof_r = np.zeros(len(df)), np.zeros(len(df))
        ll_l, ll_r = 0.0, 0.0
        for rg in rec_groups:
            te_m = df["rec_group"].to_numpy() == rg
            tr_m = ~te_m
            cols_tr = [ones[tr_m], ld[tr_m], is_rotor[tr_m], is_jet[tr_m]] + ([is_night[tr_m]] if use_night else [])
            cols_te = [ones[te_m], ld[te_m], is_rotor[te_m], is_jet[te_m]] + ([is_night[te_m]] if use_night else [])
            X_tr, X_te = np.column_stack(cols_tr), np.column_stack(cols_te)
            _, c_tr = np.unique(df["clip_id"].to_numpy()[tr_m], return_inverse=True)
            _, c_te = np.unique(df["clip_id"].to_numpy()[te_m], return_inverse=True)
            ml = fit_logit(X_tr, y[tr_m])
            mr = fit_random_intercept_logit(X_tr, y[tr_m], c_tr, n_quad=21)
            oof_l[te_m] = expit(np.clip(X_te @ ml["beta"], -30.0, 30.0))
            oof_r[te_m] = np.sum(w_n[None, :] * expit(np.clip((X_te @ mr["beta"])[:, None] + mr["sigma_u"] * z_n[None, :], -30.0, 30.0)), axis=1)
            ll_l += _clip_marg_ll_logit(X_te, y[te_m], ml["beta"])
            r_ll, _ = _clip_marg_ll_re(X_te, y[te_m], c_te, mr)
            ll_r += r_ll
        print(f"  LORO [{tag:<22}] | Logit: Clip-LL={ll_l:7.2f}, AUC={_auc_score(y, oof_l):.3f}, Brier={np.mean((y-oof_l)**2):.3f}")
        print(f"  LORO [{tag:<22}] | RE   : Clip-LL={ll_r:7.2f}, AUC={_auc_score(y, oof_r):.3f}, Brier={np.mean((y-oof_r)**2):.3f}")

    # =========================================================================
    # 3. Zero-detection clips: check sparse clips & pure fixed 10-min time windows
    # =========================================================================
    print("\n=== 3. ZERO-DETECTION CLIPS CHECK (SPARSE CLIPS & PURE 10-MIN WINDOWS) ===")
    # Inspect the 14 sparse clips (n <= 5) in our dataset
    sp_clips = []
    for cid, g in df.groupby("clip_id"):
        if len(g) <= 5:
            sp_clips.append((cid, g["env"].iloc[0], len(g), int(g["heard"].sum()), float(g["dt_lock"].iloc[0]), float(g["slant_km"].mean())))
    print(f"  Sparse clips (n<=5, count={len(sp_clips)}): mean slant_km={np.mean([x[5] for x in sp_clips]):.2f} km, lock_clock used on {sum(x[1]!='NYC' for x in sp_clips)}/{len(sp_clips)}")

    # Pure time-cut 10-minute sub-clips on NYC (all 10 hours = 60 x 10-min windows, lock_clock=False!)
    # Use the pass-level `t_cpa`? Wait: we didn't store t_cpa in CSV, so let's quickly map passes from NYC 10h
    # Actually, let's check Candidate A first (from cached decoy CSV), then score NYC 3h + WP 2h for BOTH
    # pure 10-min windows (no clock lock!) AND Place Decoys (0.5, 1, 2, 5 km)!

    # =========================================================================
    # 4A. Candidate A: Naive likelihood with q=0.01 vs calibrated q=0.0621 on Time Decoys
    # =========================================================================
    print("\n=== 4A. CANDIDATE A: NAIVE LIKELIHOOD q=0.01 vs q=0.0621 ON 432 TIME DECOYS ===")
    ddf = pd.read_csv(DECOY_CSV)
    # Use mean true detection probability p_bar = 0.37 (overall rate) to compute exact LLR per clip-shift
    p_bar = float(y.mean())
    for q in (0.01, 0.02, 0.05, 0.0621):
        n_a = ddf["n_passes"].to_numpy(dtype=float)
        k_a = ddf["n_false"].to_numpy(dtype=float)
        llr = k_a * math.log(p_bar / q) + (n_a - k_a) * math.log((1.0 - p_bar) / (1.0 - q))
        # Classic LLR threshold: > 0 (favors H1 over H0), > 2.3 (10:1), > 4.6 (100:1)
        print(
            f"  q = {q:6.4f} | mean decoy LLR = {llr.mean():+6.2f} | "
            f"P(LLR > 0) = {100*np.mean(llr > 0):5.1f}% | "
            f"P(LLR > 2.3 [10:1]) = {100*np.mean(llr > 2.3):5.1f}% | "
            f"P(LLR > 4.6 [100:1]) = {100*np.mean(llr > 4.6):5.1f}%"
        )

    # =========================================================================
    # 4B. Candidate B: Place-Decoy Clustering (0.5, 1.0, 2.0, 5.0 km) + Pure 10-min Windows!
    # =========================================================================
    print("\n=== 4B. CANDIDATE B: PLACE DECOYS (0.5, 1, 2, 5 km) + PURE 10-MIN WINDOWS ===")
    t_pd = time.perf_counter()
    cdf = pd.read_csv(CLOCKS_CSV)
    sub_nyc = cdf[cdf["id"] == STREAM_ID].sort_values("hour").iloc[:3]
    nyc_tracks = load_tracks(ADSB_PATHS, CAM_LAT, CAM_LON, float(sub_nyc["start_unix"].min()) - 120.0, float(sub_nyc["start_unix"].max()) + 3720.0, radius_km=11.0)

    wp_dir = Path("data/winterpark")
    gt_wp = load_gt(wp_dir)
    meta_wp = json.loads((wp_dir / "metadata.json").read_text())
    wp_adsb = wp_dir / "adsb" / "adsb_20261202_winterpark.parquet"

    all_shifts = np.concatenate([[0.0], CTRL_OFFSETS])
    # Fit clean out-of-sample-style dist+type RE model for 10-min P(zero) calibration
    X_dt = np.column_stack([ones, ld, is_rotor, is_jet])
    _, c_all = np.unique(df["clip_id"].to_numpy(), return_inverse=True)
    m_dt_l = fit_logit(X_dt, y)
    m_dt_re = fit_random_intercept_logit(X_dt, y, c_all, n_quad=21)

    # Load 5 full hours (NYC h0-h2 + WP Dec2 c1-c2) once and build specs once per hour!
    clips_data = []
    for _, cr in sub_nyc.iterrows():
        h, w0 = int(cr["hour"]), float(cr["start_unix"])
        audio = decode_audio(AUDIO_PATH, offset_s=h * 3600.0, duration_s=3600.0, fs=FS)
        specs = {cls: _medsub_spec(audio, FAST_CFG[cls]) for cls in ("prop", "rotor", "jet")}
        clips_data.append((f"nyc_h{h}", w0, 3600.0, nyc_tracks, MIC_XYZ, specs))

    for idx, true_iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        w0 = datetime.fromisoformat(true_iso).timestamp()
        audio = decode_audio(wp_dir / meta_wp["clips"][idx]["file"], offset_s=0.0, duration_s=3600.0, fs=FS)
        specs = {cls: _medsub_spec(audio, FAST_CFG[cls]) for cls in ("prop", "rotor", "jet")}
        tracks_wp = load_tracks([wp_adsb], gt_wp[0], gt_wp[1], w0 - 120.0, w0 + 3720.0, radius_km=11.0)
        clips_data.append((f"wp_c{idx+1}", w0, 3600.0, tracks_wp, np.array([0.0, 0.0, 15.0]), specs))

    # First: Pure fixed 10-minute windows (5 hours = 30 x 10-min windows, NO per-window clock lock!)
    win_rows = []
    for cname, w0, dur, tracks, mic, specs in clips_data:
        # Score each pass at true position & fixed w0 (no clock lock!)
        pass_list = []
        for tr in tracks:
            d = np.linalg.norm(tr.xyz - mic[None, :], axis=1)
            k = int(np.argmin(d))
            tc = float(tr.t[k])
            if float(d[k]) <= 5000.0 and (w0 + 20.0) <= tc <= (w0 + dur - 20.0):
                cls = classify_type(tr.aircraft_type)
                cfg, spec = FAST_CFG[cls], specs[cls]
                fidx, ratio, _ = predict_doppler(tr, mic, w0, spec.t, window_half_s=cfg["window"])
                if len(fidx) < 10:
                    continue
                zs, _ = time_scan(spec, fidx, ratio, all_shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                z0, ctrl = float(zs[0]), zs[1:]
                ok = np.isfinite(ctrl)
                if not np.isfinite(z0) or ok.sum() < 8:
                    continue
                med, sd = float(np.median(ctrl[ok])), max(float(np.std(ctrl[ok])), 1e-6)
                heard = int(z0 > float(np.percentile(ctrl[ok], 95)) and (z0 - med) / sd >= 2.0)
                pass_list.append((tc - w0, float(d[k]) / 1000.0, cls, heard))
        # Slice purely by fixed 10-minute boundaries (0-600, 600-1200, ..., 3000-3600)
        for b in range(6):
            sub_p = [p for p in pass_list if b * 600.0 <= p[0] < (b + 1) * 600.0]
            if not sub_p:
                continue
            n_p = len(sub_p)
            k_h = sum(p[3] for p in sub_p)
            Xv = np.array([[1.0, math.log(max(p[1], 0.05)), float(p[2] == "rotor"), float(p[2] == "jet")] for p in sub_p])
            p_ind = expit(Xv @ m_dt_l["beta"])
            p0_ind = float(np.prod(1.0 - p_ind))
            eta_re = Xv @ m_dt_re["beta"]
            p0_re = float(np.sum(w_n * np.prod(1.0 - expit(eta_re[:, None] + m_dt_re["sigma_u"] * z_n[None, :]), axis=0)))
            win_rows.append(dict(clip=f"{cname}_m{b}", n_passes=n_p, k_heard=k_h, is_zero=int(k_h == 0), p0_ind=p0_ind, p0_re=p0_re))

    wdf = pd.DataFrame(win_rows)
    w_sp = wdf[wdf["n_passes"] <= 5]
    print(f"\n  Pure fixed 10-min windows (NO clock-lock, {len(wdf)} non-empty windows across 5h):")
    print(f"    All 10-min ({len(wdf):2d} wins, mean n={wdf['n_passes'].mean():.1f}): obs P(zero)={100*wdf['is_zero'].mean():5.1f}% | Indep={100*wdf['p0_ind'].mean():5.1f}% | RE={100*wdf['p0_re'].mean():5.1f}%")
    if len(w_sp) > 0:
        print(f"    Sparse n<=5 ({len(w_sp):2d} wins, mean n={w_sp['n_passes'].mean():.1f}): obs P(zero)={100*w_sp['is_zero'].mean():5.1f}% | Indep={100*w_sp['p0_ind'].mean():5.1f}% | RE={100*w_sp['p0_re'].mean():5.1f}%")

    # Second: Place Decoys at 0.5, 1.0, 2.0, 5.0 km (4 cardinal directions = 4 decoys per distance x 5 clips = 20 decoy-clips per distance!)
    print("\n  Place-Decoy False-Match Rate & Beta-Binomial Clustering (5 hours x 4 cardinal directions = 20 decoys/radius):")
    for r_km in (0.5, 1.0, 2.0, 5.0):
        r_m = r_km * 1000.0
        n_list, k_list = [], []
        for cname, w0, dur, tracks, mic, specs in clips_data:
            for dx, dy in [(r_m, 0.0), (-r_m, 0.0), (0.0, r_m), (0.0, -r_m)]:
                mic_dec = mic + np.array([dx, dy, 0.0])
                n_p, k_h = 0, 0
                for tr in tracks:
                    d = np.linalg.norm(tr.xyz - mic_dec[None, :], axis=1)
                    k = int(np.argmin(d))
                    tc = float(tr.t[k])
                    if float(d[k]) <= 5000.0 and (w0 + 20.0) <= tc <= (w0 + dur - 20.0):
                        cls = classify_type(tr.aircraft_type)
                        cfg, spec = FAST_CFG[cls], specs[cls]
                        fidx, ratio, _ = predict_doppler(tr, mic_dec, w0, spec.t, window_half_s=cfg["window"])
                        if len(fidx) < 10:
                            continue
                        zs, _ = time_scan(spec, fidx, ratio, all_shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                        z0, ctrl = float(zs[0]), zs[1:]
                        ok = np.isfinite(ctrl)
                        if not np.isfinite(z0) or ok.sum() < 8:
                            continue
                        med, sd = float(np.median(ctrl[ok])), max(float(np.std(ctrl[ok])), 1e-6)
                        n_p += 1
                        if z0 > float(np.percentile(ctrl[ok], 95)) and (z0 - med) / sd >= 2.0:
                            k_h += 1
                if n_p >= 3:
                    n_list.append(n_p)
                    k_list.append(k_h)
        bb = fit_binom_vs_betabinom(np.array(n_list, dtype=float), np.array(k_list, dtype=float))
        print(
            f"    Offset {r_km:3.1f} km ({len(n_list):2d} decoy clips, {int(sum(n_list)):4d} passes) | "
            f"match rate={100*bb['p_bin']:5.1f}% | disp={bb['disp_ratio']:4.2f}x | "
            f"rho_place={bb['rho_bb']:.4f} | LRT={bb['lrt']:5.2f} (p={bb['p_val']:.4g})"
        )

    print(f"\nPlace-decoy & 10-min window checks took {time.perf_counter()-t_pd:.1f} s (total: {time.perf_counter()-t0:.1f} s)")


if __name__ == "__main__":
    main()
