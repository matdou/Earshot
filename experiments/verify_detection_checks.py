"""Follow-up statistical verification checks for the ORCS E4200 Detection Models.

Runs 4 fast checks on the cached 987-pass dataset (`out/detection_passes_full.csv`):
  1. Within-site flatness check: refit `log(dist) + type + flatness_z` with site/environment fixed effects.
  2. Clean 13% class & Nighttime check: inspect Class 2 clips in K=2 mixture, add local `is_night` indicator,
     and test whether clip random-intercept sigma_u survives.
  3. Leave-One-Recording-Out (LORO) CV: compare Logit vs K=2 Mixture vs Random-Intercept on held-out
     clip-level log-likelihood, out-of-fold AUC, Brier, calibration, and predicted vs observed clip counts
     & P(zero detections) on sparse clips.
  4. Optional (`--decoys`): null-side false-match clustering test (Binomial vs Beta-Binomial on off-time
     decoy shifts) to test whether noise bursts trigger correlated false matches within a clip.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, expit, gammaln, logsumexp
from scipy.stats import chi2

from .bench import OUT_DIR
from .fit_detection_models import (
    PASSES_CSV,
    _auc_score,
    fit_clip_mixture_logit,
    fit_logit,
    fit_random_intercept_logit,
)

DECOY_CSV = OUT_DIR / "decoy_null_clustering.csv"


def _add_recording_and_night(df: pd.DataFrame) -> pd.DataFrame:
    """Attach recording-session fold ID and local solar hour / is_night (22:00-06:00 local)."""
    df = df.copy()
    # Map each clip_id to its UTC start timestamp and approximate longitude (for local solar time)
    # NYC: lon -73.9 (UTC-4 EDT in Oct), Manhattan: -74.0 (UTC-5 EST in Nov),
    # WinterPark: -81.3 (UTC-5 EST in Dec), A2O Townsville/Aroona: +146.8/+138.6 (UTC+10/+9.5)
    cdf = pd.read_csv("data/youtube/clocks.csv")
    nyc_hours = {f"nyc_h{int(r['hour'])}": float(r["start_unix"]) for _, r in cdf[cdf["id"] == "81zxtE82Eik"].iterrows()}

    wp7_times: dict[str, float] = {}
    m_p = Path("data/youtube_live/winterpark_eagle_fl/manifest.jsonl")
    if m_p.exists():
        for line in m_p.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                wp7_times[f"wp_dec7_ch{int(e['chunk']):02d}"] = datetime.fromisoformat(e["utc_start"]).timestamp()

    rec_group = []
    local_hour = []
    for cid, env, sg in zip(df["clip_id"], df["env"], df["site_group"]):
        if cid.startswith("nyc_"):
            rec_group.append("NYC_Oct21")
            ts = nyc_hours.get(cid, 0.0)
            utc_h = (ts % 86400.0) / 3600.0
            local_hour.append((utc_h - 4.0) % 24.0)
        elif cid == "manhattan_street":
            rec_group.append("Manhattan_Nov7")
            local_hour.append(9.2)  # 14:12 UTC = 09:12 EST
        elif cid.startswith("wp_dec2"):
            rec_group.append("WP_Dec2")
            local_hour.append(13.6 if cid.endswith("c1") else 15.1)  # 18:34 / 20:05 UTC = 13:34 / 15:05 EST
        elif cid.startswith("wp_dec7"):
            rec_group.append("WP_Dec7")
            ts = wp7_times.get(cid, 0.0)
            utc_h = (ts % 86400.0) / 3600.0
            local_hour.append((utc_h - 5.0) % 24.0)
        elif cid.startswith("a2o_"):
            rec_group.append(sg)  # A2O_Townsville_137, A2O_Aroona_427, etc.
            ts = float(cid.split("_")[-1])
            utc_h = (ts % 86400.0) / 3600.0
            tz_off = 10.0 if "townsville" in cid else 9.5
            local_hour.append((utc_h + tz_off) % 24.0)
        else:
            rec_group.append(env)
            local_hour.append(12.0)

    df["rec_group"] = rec_group
    df["local_hour"] = local_hour
    df["is_night"] = ((df["local_hour"] >= 22.0) | (df["local_hour"] < 6.0)).astype(int)
    return df


def _clip_marg_ll_logit(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    z = np.clip(X @ beta, -30.0, 30.0)
    return float(np.sum(y * z - np.log1p(np.exp(z))))


def _clip_marg_ll_mixture(X_cov: np.ndarray, y: np.ndarray, clip_idx: np.ndarray, m_mix: dict) -> tuple[float, np.ndarray]:
    """Held-out clip-level marginal log-likelihood and per-clip P(zero detections) under K=2 mixture."""
    pi, alpha, beta = m_mix["pi"], m_mix["alpha"], m_mix["beta"]
    K = len(pi)
    eb = X_cov @ beta
    clips = np.unique(clip_idx)
    tot_ll = 0.0
    p_zero = np.zeros(len(clips))
    for j, c in enumerate(clips):
        m = clip_idx == c
        log_comp = np.zeros(K)
        pz_c = 0.0
        for k_i in range(K):
            z = np.clip(alpha[k_i] + eb[m], -25.0, 25.0)
            log_comp[k_i] = math.log(max(pi[k_i], 1e-12)) + float(np.sum(y[m] * z - np.log1p(np.exp(z))))
            pz_c += pi[k_i] * float(np.prod(1.0 - expit(z)))
        tot_ll += float(logsumexp(log_comp))
        p_zero[j] = pz_c
    return tot_ll, p_zero


def _clip_marg_ll_re(X: np.ndarray, y: np.ndarray, clip_idx: np.ndarray, m_re: dict, n_quad: int = 21) -> tuple[float, np.ndarray]:
    """Held-out clip-level marginal log-likelihood and per-clip P(zero detections) under random intercept."""
    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
    z_n = math.sqrt(2.0) * gh_x
    w_n = gh_w / math.sqrt(math.pi)
    log_w = np.log(w_n)
    eta = X @ m_re["beta"]
    sigma = m_re["sigma_u"]
    clips = np.unique(clip_idx)
    tot_ll = 0.0
    p_zero = np.zeros(len(clips))
    for j, c in enumerate(clips):
        m = clip_idx == c
        z_mat = np.clip(eta[m, None] + sigma * z_n[None, :], -30.0, 30.0)
        ll_mat = y[m, None] * z_mat - np.log1p(np.exp(z_mat))
        tot_ll += float(logsumexp(log_w + np.sum(ll_mat, axis=0)))
        p_zero[j] = float(np.sum(w_n * np.prod(1.0 - expit(z_mat), axis=0)))
    return tot_ll, p_zero


def run_decoy_null_test(force: bool = False) -> pd.DataFrame:
    """Measure false-match clustering on 24 off-time control shifts per pass (Binomial vs Beta-Binomial).

    For each pass i in clip j, `_score_hour` evaluates 24 off-time control shifts.
    Treating each control shift s as a decoy pass against the remaining 23 controls (exact same threshold:
    z_s > 95th pct of other 23 AND snr >= 2.0) gives a 24-replicate null-side false-match matrix per clip!
    """
    if DECOY_CSV.exists() and not force:
        return pd.read_csv(DECOY_CSV)

    from earshot.core.audio import FS, decode_audio
    from earshot.core.doppler import predict_doppler
    from earshot.core.score import time_scan
    from earshot.core.tracks import load_tracks
    from earshot.datasets.a2o import ADSB_DIR, AUDIO_DIR, load_sites
    from earshot.datasets.gt import load_gt
    from .dataset import ADSB_PATHS, AUDIO_PATH, CAM_LAT, CAM_LON, CLOCKS_CSV, MIC_XYZ, STREAM_ID
    from .locate_audio import FAST_CFG, _medsub_spec, classify_type
    from .report_eval import CTRL_OFFSETS

    t0 = time.perf_counter()
    print("\nRunning decoy null-clustering pass (24 off-time shifts/pass across NYC 10h + A2O 8h + WP Dec2 2h + WP Dec7)...")
    all_shifts = np.concatenate([[0.0], CTRL_OFFSETS])
    n_ctrl = len(CTRL_OFFSETS)
    rows: list[dict] = []

    def score_clip_decoys(env: str, cid: str, audio: np.ndarray, w0: float, tracks, mic: np.ndarray) -> None:
        dur = len(audio) / FS
        c_passes = []
        for tr in tracks:
            d = np.linalg.norm(tr.xyz - mic[None, :], axis=1)
            k = int(np.argmin(d))
            tc = float(tr.t[k])
            if float(d[k]) <= 5000.0 and (w0 + 20.0) <= tc <= (w0 + dur - 20.0):
                cls = classify_type(tr.aircraft_type)
                c_passes.append((cls, tr))
        if len(c_passes) < 3:
            return
        specs = {cls: _medsub_spec(audio, FAST_CFG[cls]) for cls in {c for c, _ in c_passes}}
        # Matrix of decoy hits & valid mask: (n_passes, n_ctrl)
        hits_list = []
        valid_list = []
        for cls, tr in c_passes:
            cfg, spec = FAST_CFG[cls], specs[cls]
            fidx, ratio, _ = predict_doppler(tr, mic, w0, spec.t, window_half_s=cfg["window"])
            if len(fidx) < 10:
                continue
            zs, _ = time_scan(spec, fidx, ratio, all_shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
            ctrl = zs[1:]
            if np.isfinite(ctrl).sum() < 12:
                continue
            row_hits = np.zeros(n_ctrl, dtype=int)
            row_valid = np.zeros(n_ctrl, dtype=int)
            for s in range(n_ctrl):
                if not np.isfinite(ctrl[s]):
                    continue
                others = np.delete(ctrl, s)
                ok = np.isfinite(others)
                if ok.sum() < 8:
                    continue
                row_valid[s] = 1
                med = float(np.median(others[ok]))
                sd = max(float(np.std(others[ok])), 1e-6)
                snr = (float(ctrl[s]) - med) / sd
                if float(ctrl[s]) > float(np.percentile(others[ok], 95)) and snr >= 2.0:
                    row_hits[s] = 1
            hits_list.append(row_hits)
            valid_list.append(row_valid)
        if len(hits_list) < 3:
            return
        H = np.asarray(hits_list, dtype=int)      # (n_passes, n_ctrl)
        V = np.asarray(valid_list, dtype=int)     # (n_passes, n_ctrl)
        # Record per-decoy-shift count using ONLY scorable passes (excludes off-edge NaN shifts!)
        for s in range(n_ctrl):
            n_scorable = int(V[:, s].sum())
            if n_scorable >= 3:
                rows.append(dict(env=env, clip_id=cid, shift_idx=s, shift_s=float(CTRL_OFFSETS[s]), n_passes=n_scorable, n_false=int(H[:, s].sum())))

    # 1. NYC (all 10 hours)
    cdf = pd.read_csv(CLOCKS_CSV)
    sub = cdf[cdf["id"] == STREAM_ID].sort_values("hour")
    nyc_tracks = load_tracks(ADSB_PATHS, CAM_LAT, CAM_LON, float(sub["start_unix"].min()) - 120.0, float(sub["start_unix"].max()) + 3720.0, radius_km=6.0)
    for _, cr in sub.iterrows():
        h, w0 = int(cr["hour"]), float(cr["start_unix"])
        audio = decode_audio(AUDIO_PATH, offset_s=h * 3600.0, duration_s=3600.0, fs=FS)
        if len(audio) >= 60 * FS:
            score_clip_decoys("NYC", f"nyc_h{h}", audio, w0, nyc_tracks, MIC_XYZ)

    # 2. A2O (8 hours)
    sites = load_sites()
    adsb_a2o = ADSB_DIR / "adsb_20250715_a2o.parquet"
    mic0 = np.array([0.0, 0.0, 2.0])
    for opus in sorted(AUDIO_DIR.glob("site*_20250715_*.opus")):
        parts = opus.stem.split("_")
        sid, w0 = int(parts[0].replace("site", "")), float(parts[2])
        site = next(s for s in sites if s.site_id == sid)
        tracks = load_tracks([adsb_a2o], site.lat, site.lon, w0 - 120.0, w0 + 3720.0, radius_km=6.0)
        audio = decode_audio(opus, offset_s=0.0, duration_s=3600.0, fs=FS)
        score_clip_decoys("A2O", f"a2o_{site.region.split()[0].lower()}_{sid}_{int(w0)}", audio, w0, tracks, mic0)

    # 3. Winter Park Dec 2 (2 hours)
    wp_dir = Path("data/winterpark")
    gt = load_gt(wp_dir)
    if gt is not None and (wp_dir / "metadata.json").exists():
        meta = json.loads((wp_dir / "metadata.json").read_text())
        wp_adsb = wp_dir / "adsb" / "adsb_20261202_winterpark.parquet"
        mic_wp = np.array([0.0, 0.0, 15.0])
        for idx, true_iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
            w0 = datetime.fromisoformat(true_iso).timestamp()
            audio = decode_audio(wp_dir / meta["clips"][idx]["file"], offset_s=0.0, duration_s=3600.0, fs=FS)
            tracks = load_tracks([wp_adsb], gt[0], gt[1], w0 - 120.0, w0 + 3720.0, radius_km=6.0)
            score_clip_decoys("WinterPark", f"wp_dec2_c{idx+1}", audio, w0, tracks, mic_wp)

    ddf = pd.DataFrame(rows)
    ddf.to_csv(DECOY_CSV, index=False)
    print(f"Built decoy null table ({len(ddf)} clip-shifts across {ddf['clip_id'].nunique()} clips) in {time.perf_counter()-t0:.1f} s -> {DECOY_CSV}")
    return ddf


def fit_binom_vs_betabinom(n_arr: np.ndarray, k_arr: np.ndarray) -> dict:
    """Fit Binomial(n, p) vs Beta-Binomial(n, alpha, beta) via exact MLE and return rho + boundary LRT."""
    p_hat = float(k_arr.sum() / n_arr.sum())
    ll_bin = float(np.sum(
        gammaln(n_arr + 1) - gammaln(k_arr + 1) - gammaln(n_arr - k_arr + 1)
        + k_arr * math.log(max(p_hat, 1e-12)) + (n_arr - k_arr) * math.log(max(1.0 - p_hat, 1e-12))
    ))

    # Parameterize Beta-Binomial by logit(p) and log(rho / (1 - rho)) where alpha+beta = (1-rho)/rho
    def nll_bb(theta: np.ndarray) -> float:
        p = float(expit(np.clip(theta[0], -12.0, 12.0)))
        rho = float(expit(np.clip(theta[1], -12.0, 8.0)))
        M = (1.0 - rho) / max(rho, 1e-9)
        a, b = p * M, (1.0 - p) * M
        ll = np.sum(
            gammaln(n_arr + 1) - gammaln(k_arr + 1) - gammaln(n_arr - k_arr + 1)
            + betaln(k_arr + a, n_arr - k_arr + b) - betaln(a, b)
        )
        return -float(ll)

    best = None
    lp0 = math.log(max(p_hat, 1e-6) / max(1.0 - p_hat, 1e-6))
    for lr0 in (-6.0, -3.5, -2.0):
        res = minimize(nll_bb, np.array([lp0, lr0]), method="Nelder-Mead", options={"maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res
    ll_bb = -float(best.fun)
    p_bb = float(expit(best.x[0]))
    rho_bb = float(expit(best.x[1]))
    lrt = max(0.0, 2.0 * (ll_bb - ll_bin))
    p_val = 0.5 * float(chi2.sf(lrt, df=1)) if lrt > 1e-9 else 1.0
    # Empirical variance ratio (dispersion factor)
    exp_var = float(np.mean(n_arr * p_hat * (1.0 - p_hat)))
    obs_var = float(np.mean((k_arr - n_arr * p_hat) ** 2))
    return {
        "p_bin": p_hat, "ll_bin": ll_bin, "p_bb": p_bb, "rho_bb": rho_bb, "ll_bb": ll_bb,
        "lrt": lrt, "p_val": p_val, "disp_ratio": obs_var / max(exp_var, 1e-9),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoys", action="store_true", help="Also run decoy null-clustering Beta-Binomial test")
    args = ap.parse_args()

    t0 = time.perf_counter()
    df = _add_recording_and_night(pd.read_csv(PASSES_CSV))
    y = df["heard"].to_numpy(dtype=float)
    ld = df["log_dist"].to_numpy(dtype=float)
    is_rotor = (df["cls"] == "rotor").to_numpy(dtype=float)
    is_jet = (df["cls"] == "jet").to_numpy(dtype=float)
    flat_raw = df["flatness_db"].to_numpy(dtype=float)
    flat_z = (flat_raw - flat_raw.mean()) / flat_raw.std()
    is_night = df["is_night"].to_numpy(dtype=float)
    ones = np.ones(len(df), dtype=float)
    clips, clip_idx = np.unique(df["clip_id"].to_numpy(), return_inverse=True)

    # =========================================================================
    # CHECK 4: Within-site flatness check (with Environment Fixed Effects)
    # =========================================================================
    print("=== CHECK 1 (WITHIN-SITE FLATNESS): ADDING ENVIRONMENT FIXED EFFECTS ===")
    is_a2o = (df["env"] == "A2O").to_numpy(dtype=float)
    is_wp = (df["env"] == "WinterPark").to_numpy(dtype=float)
    is_man = (df["env"] == "Manhattan").to_numpy(dtype=float)
    X_fe = np.column_stack([ones, ld, is_rotor, is_jet, flat_z, is_a2o, is_wp, is_man])
    names_fe = ["intercept(NYC)", "log(dist)", "is_rotor", "is_jet", "flatness_z", "FE_A2O", "FE_WinterPark", "FE_Manhattan"]
    m_fe = fit_logit(X_fe, y)
    print(f"  Logit + Env Fixed Effects: LL={m_fe['ll']:.2f} | AIC={m_fe['aic']:.2f}")
    for nm, b, se in zip(names_fe, m_fe["beta"], m_fe["se"]):
        print(f"    {nm:<16}: {b:+7.3f}  (SE = {se:.3f}, z = {b/se:+5.2f})")

    # Also check flatness_z strictly WITHIN NYC (10 hours) and WITHIN Winter Park (26 clips)
    for env_nm in ("NYC", "WinterPark"):
        sub = df["env"].to_numpy() == env_nm
        fz_s = (flat_raw[sub] - flat_raw[sub].mean()) / max(flat_raw[sub].std(), 1e-6)
        Xs = np.column_stack([np.ones(sub.sum()), ld[sub], is_rotor[sub], is_jet[sub], fz_s])
        ms = fit_logit(Xs, y[sub])
        print(f"  Within-{env_nm:<10} only (n={sub.sum():3d}): beta_flatness = {ms['beta'][4]:+.3f} (SE={ms['se'][4]:.3f}, z={ms['beta'][4]/ms['se'][4]:+.2f})")

    # =========================================================================
    # CHECK 3: What is the "clean 13%" class? Does sigma_u survive `is_night`?
    # =========================================================================
    print("\n=== CHECK 2 (CLEAN 13% CLASS & NIGHTTIME INDICATOR) ===")
    X_cov = np.column_stack([ld, is_rotor, is_jet, flat_z])
    m_mix = fit_clip_mixture_logit(X_cov, y, clip_idx, K=2)
    resp2 = m_mix["resp"][:, 1]
    print("  Top clips in K=2 Mixture 'Clean Class' (posterior P(class 2 | y_j) > 0.25):")
    for j in np.argsort(-resp2):
        if resp2[j] < 0.25:
            break
        g = df[df["clip_id"] == clips[j]]
        print(f"    {clips[j]:<30} | P(c2)={resp2[j]:.2f} | env={g['env'].iloc[0]:<10} | local_h={g['local_hour'].iloc[0]:4.1f} | night={g['is_night'].iloc[0]} | n={len(g):2d} | heard={g['heard'].sum():2d} ({100*g['heard'].mean():3.0f}%)")

    X_base = np.column_stack([ones, ld, is_rotor, is_jet, flat_z])
    X_night = np.column_stack([ones, ld, is_rotor, is_jet, flat_z, is_night])
    m_base_l = fit_logit(X_base, y)
    m_night_l = fit_logit(X_night, y)
    m_base_re = fit_random_intercept_logit(X_base, y, clip_idx, n_quad=21)
    m_night_re = fit_random_intercept_logit(X_night, y, clip_idx, n_quad=21)
    lrt_n = max(0.0, 2.0 * (m_night_re["ll"] - m_night_l["ll"]))
    p_n = 0.5 * float(chi2.sf(lrt_n, df=1)) if lrt_n > 1e-9 else 1.0
    print(f"\n  Adding `is_night` (22:00-06:00 local, n_night={int(is_night.sum())}/{len(df)} passes):")
    print(f"    Logit + is_night : beta_night = {m_night_l['beta'][5]:+.3f} (SE={m_night_l['se'][5]:.3f}, z={m_night_l['beta'][5]/m_night_l['se'][5]:+.2f}) | LL={m_night_l['ll']:.2f} vs base {m_base_l['ll']:.2f}")
    print(f"    RE without night : sigma_u = {m_base_re['sigma_u']:.3f} | ICC = {100*m_base_re['icc']:.1f}% | LL={m_base_re['ll']:.2f}")
    print(f"    RE WITH is_night : sigma_u = {m_night_re['sigma_u']:.3f} | ICC = {100*m_night_re['icc']:.1f}% | LL={m_night_re['ll']:.2f} | LRT={lrt_n:.2f} (p={p_n:.4g})")

    # =========================================================================
    # CHECK 2 & 5: Leave-One-Recording-Out (LORO) CV — Mixture vs Random Intercept + Calibration
    # =========================================================================
    print("\n=== CHECK 3 (LEAVE-ONE-RECORDING-OUT CV: LOGIT vs MIXTURE vs RANDOM INTERCEPT) ===")
    rec_groups = sorted(df["rec_group"].unique())
    print(f"  Folds ({len(rec_groups)} recording sessions): {', '.join(rec_groups)}")

    oof_p_logit = np.zeros(len(df))
    oof_p_mix = np.zeros(len(df))
    oof_p_re = np.zeros(len(df))
    ll_oof = {"Logit": 0.0, "Mixture_K2": 0.0, "RandomIntercept": 0.0}
    clip_eval_rows = []

    gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
    z_n, w_n = math.sqrt(2.0) * gh_x, gh_w / math.sqrt(math.pi)

    for rg in rec_groups:
        te_m = df["rec_group"].to_numpy() == rg
        tr_m = ~te_m
        # Standardize flatness_db strictly on training fold
        fm, fs_ = float(flat_raw[tr_m].mean()), max(float(flat_raw[tr_m].std()), 1e-6)
        fz_tr = (flat_raw[tr_m] - fm) / fs_
        fz_te = (flat_raw[te_m] - fm) / fs_

        X_tr = np.column_stack([ones[tr_m], ld[tr_m], is_rotor[tr_m], is_jet[tr_m], fz_tr])
        X_te = np.column_stack([ones[te_m], ld[te_m], is_rotor[te_m], is_jet[te_m], fz_te])
        Xc_tr = X_tr[:, 1:]
        Xc_te = X_te[:, 1:]
        _, c_tr = np.unique(df["clip_id"].to_numpy()[tr_m], return_inverse=True)
        c_te_names, c_te = np.unique(df["clip_id"].to_numpy()[te_m], return_inverse=True)

        ml = fit_logit(X_tr, y[tr_m])
        mm = fit_clip_mixture_logit(Xc_tr, y[tr_m], c_tr, K=2, n_restarts=5)
        mr = fit_random_intercept_logit(X_tr, y[tr_m], c_tr, n_quad=21)

        # Out-of-fold pass-level marginal predictions
        pl_te = expit(np.clip(X_te @ ml["beta"], -30.0, 30.0))
        eb_te = Xc_te @ mm["beta"]
        pm_te = sum(mm["pi"][k] * expit(np.clip(mm["alpha"][k] + eb_te, -25.0, 25.0)) for k in range(2))
        pr_te = np.sum(w_n[None, :] * expit(np.clip((X_te @ mr["beta"])[:, None] + mr["sigma_u"] * z_n[None, :], -30.0, 30.0)), axis=1)

        oof_p_logit[te_m] = pl_te
        oof_p_mix[te_m] = pm_te
        oof_p_re[te_m] = pr_te

        # Held-out clip-level marginal log-likelihoods
        ll_l = _clip_marg_ll_logit(X_te, y[te_m], ml["beta"])
        ll_m, pz_m = _clip_marg_ll_mixture(Xc_te, y[te_m], c_te, mm)
        ll_r, pz_r = _clip_marg_ll_re(X_te, y[te_m], c_te, mr)
        ll_oof["Logit"] += ll_l
        ll_oof["Mixture_K2"] += ll_m
        ll_oof["RandomIntercept"] += ll_r

        for j, cname in enumerate(c_te_names):
            cm = c_te == j
            obs_k = int(y[te_m][cm].sum())
            n_p = int(cm.sum())
            pz_ind = float(np.prod(1.0 - pl_te[cm]))
            clip_eval_rows.append(dict(
                clip_id=cname, rec_group=rg, n_passes=n_p, obs_k=obs_k, obs_zero=int(obs_k == 0),
                exp_k_logit=float(pl_te[cm].sum()), exp_k_mix=float(pm_te[cm].sum()), exp_k_re=float(pr_te[cm].sum()),
                p0_indep=pz_ind, p0_mix=float(pz_m[j]), p0_re=float(pz_r[j]),
            ))

    cdf_ev = pd.DataFrame(clip_eval_rows)
    print("\n  Held-Out LORO Performance (45 clips, 9 recording folds):")
    for name, ph, ll_v, col_k in [
        ("Logit (Indep)", oof_p_logit, ll_oof["Logit"], "exp_k_logit"),
        ("Mixture (K=2)", oof_p_mix, ll_oof["Mixture_K2"], "exp_k_mix"),
        ("Random-Intercept", oof_p_re, ll_oof["RandomIntercept"], "exp_k_re"),
    ]:
        mae_k = float(np.mean(np.abs(cdf_ev["obs_k"] - cdf_ev[col_k])))
        rmse_k = float(np.sqrt(np.mean((cdf_ev["obs_k"] - cdf_ev[col_k]) ** 2)))
        print(f"    {name:<18} | OOF Clip-LL={ll_v:8.2f} | OOF AUC={_auc_score(y, ph):.3f} | Brier={np.mean((y-ph)**2):.3f} | Clip MAE={mae_k:.2f} | Clip RMSE={rmse_k:.2f}")

    sparse = cdf_ev[cdf_ev["n_passes"] <= 5]
    print(f"\n  P(zero detections) comparison:")
    print(f"    All 45 clips     (obs={100*cdf_ev['obs_zero'].mean():4.1f}%) | Indep={100*cdf_ev['p0_indep'].mean():4.1f}% | Mix={100*cdf_ev['p0_mix'].mean():4.1f}% | RE={100*cdf_ev['p0_re'].mean():4.1f}%")
    print(f"    Sparse n<=5 ({len(sparse):2d} clips, obs={100*sparse['obs_zero'].mean():4.1f}%) | Indep={100*sparse['p0_indep'].mean():4.1f}% | Mix={100*sparse['p0_mix'].mean():4.1f}% | RE={100*sparse['p0_re'].mean():4.1f}%")

    # Bonus LORO check WITHOUT flatness_z (since Check 1 caught Simpson's paradox on flatness_z!)
    oof_nf_l, oof_nf_r = np.zeros(len(df)), np.zeros(len(df))
    ll_nf = {"Logit_noFlat": 0.0, "RE_noFlat": 0.0}
    for rg in rec_groups:
        te_m = df["rec_group"].to_numpy() == rg
        tr_m = ~te_m
        X_tr = np.column_stack([ones[tr_m], ld[tr_m], is_rotor[tr_m], is_jet[tr_m]])
        X_te = np.column_stack([ones[te_m], ld[te_m], is_rotor[te_m], is_jet[te_m]])
        _, c_tr = np.unique(df["clip_id"].to_numpy()[tr_m], return_inverse=True)
        _, c_te = np.unique(df["clip_id"].to_numpy()[te_m], return_inverse=True)
        ml = fit_logit(X_tr, y[tr_m])
        mr = fit_random_intercept_logit(X_tr, y[tr_m], c_tr, n_quad=21)
        oof_nf_l[te_m] = expit(np.clip(X_te @ ml["beta"], -30.0, 30.0))
        oof_nf_r[te_m] = np.sum(w_n[None, :] * expit(np.clip((X_te @ mr["beta"])[:, None] + mr["sigma_u"] * z_n[None, :], -30.0, 30.0)), axis=1)
        ll_nf["Logit_noFlat"] += _clip_marg_ll_logit(X_te, y[te_m], ml["beta"])
        ll_r_nf, _ = _clip_marg_ll_re(X_te, y[te_m], c_te, mr)
        ll_nf["RE_noFlat"] += ll_r_nf
    print("\n  Held-Out LORO WITHOUT flatness_z (`log(dist) + type` only — avoiding Simpson's paradox):")
    print(f"    Logit (no flat)    | OOF Clip-LL={ll_nf['Logit_noFlat']:8.2f} | OOF AUC={_auc_score(y, oof_nf_l):.3f} | Brier={np.mean((y-oof_nf_l)**2):.3f}")
    print(f"    RE (no flat)       | OOF Clip-LL={ll_nf['RE_noFlat']:8.2f} | OOF AUC={_auc_score(y, oof_nf_r):.3f} | Brier={np.mean((y-oof_nf_r)**2):.3f}")

    # =========================================================================
    # CHECK 1B: Optional Decoy Null-Clustering Test (Binomial vs Beta-Binomial)
    # =========================================================================
    bb_res = None
    ddf = None
    if args.decoys or DECOY_CSV.exists():
        ddf = run_decoy_null_test(force=args.decoys and not DECOY_CSV.exists())
        print("\n=== CHECK 4 (NULL-SIDE FALSE-MATCH CLUSTERING ON 24 OFF-TIME DECOYS) ===")
        bb_res = fit_binom_vs_betabinom(ddf["n_passes"].to_numpy(dtype=float), ddf["n_false"].to_numpy(dtype=float))
        print(f"  All clip-shifts ({len(ddf)} shifts across {ddf['clip_id'].nunique()} clips):")
        print(f"    False-match rate p0 = {100*bb_res['p_bin']:.2f}% | Dispersion ratio (obs/Binom var) = {bb_res['disp_ratio']:.2f}x")
        print(f"    Binomial LL={bb_res['ll_bin']:.2f} vs Beta-Binomial LL={bb_res['ll_bb']:.2f} | rho_null = {bb_res['rho_bb']:.4f} | LRT = {bb_res['lrt']:.2f} (boundary p = {bb_res['p_val']:.4g})")
        # Also aggregate per clip (pooling all 24 shifts per clip) to separate clip-level vs burst-level clustering
        clip_agg = ddf.groupby("clip_id").agg(n_tot=("n_passes", "sum"), k_tot=("n_false", "sum")).reset_index()
        bb_clip = fit_binom_vs_betabinom(clip_agg["n_tot"].to_numpy(dtype=float), clip_agg["k_tot"].to_numpy(dtype=float))
        print(f"  Aggregated by clip ({len(clip_agg)} clips): rho_clip_null = {bb_clip['rho_bb']:.4f} | LRT = {bb_clip['lrt']:.2f} (p = {bb_clip['p_val']:.4g})")

    # =========================================================================
    # 3-Panel Verification Plot (Calibration, Clip Counts, Null Clustering)
    # =========================================================================
    n_panels = 3 if bb_res is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.6 * n_panels, 4.8))
    ax1, ax2 = axes[0], axes[1]

    # Panel 1: Out-of-Fold Calibration Plot (decile bins)
    bins = np.linspace(0.0, 1.0, 9)
    for lbl, ph, col, mk in [("Logit (Indep)", oof_p_logit, "#1f77b4", "o"), ("Random-Intercept", oof_p_re, "#d62728", "s")]:
        bx, by = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (ph >= lo) & (ph < hi)
            if m.sum() >= 10:
                bx.append(float(ph[m].mean()))
                by.append(float(y[m].mean()))
        ax1.plot(bx, by, f"-{mk}", color=col, lw=2.0, ms=6, label=f"{lbl} (AUC={_auc_score(y, ph):.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect calibration")
    ax1.set_xlabel("Out-of-Fold Predicted P(detected)")
    ax1.set_ylabel("Observed Detection Rate")
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax1.set_title("1. Leave-One-Recording-Out Calibration", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Observed vs Predicted Detections per Clip (OOF)
    ax2.scatter(cdf_ev["exp_k_re"], cdf_ev["obs_k"], c="#d62728", alpha=0.8, s=42, edgecolor="black", lw=0.5, label="Clip (OOF Random-Intercept)")
    lim = max(float(cdf_ev["obs_k"].max()), float(cdf_ev["exp_k_re"].max())) + 3
    ax2.plot([0, lim], [0, lim], "k--", lw=1.0, alpha=0.6, label="Observed = Expected")
    ax2.set_xlabel("Out-of-Fold Expected Detections E[K_j]")
    ax2.set_ylabel("Observed Detections K_j")
    ax2.set_xlim(0, lim); ax2.set_ylim(0, lim)
    ax2.set_title("2. Held-Out Clip Detections (45 Clips)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Panel 3: Null-side false-match clustering (if run)
    if bb_res is not None and ddf is not None:
        ax3 = axes[2]
        # Show observed false-match rate distribution across high-traffic clip-shifts (n >= 10) vs Binomial expectation
        hi = ddf[ddf["n_passes"] >= 10]
        rates = hi["n_false"] / hi["n_passes"]
        ax3.hist(100 * rates, bins=np.linspace(0, 25, 20), density=True, color="#ff7f0e", alpha=0.75, edgecolor="black", lw=0.5, label="Observed decoy shifts")
        ax3.axvline(100 * bb_res["p_bin"], color="black", ls="--", lw=1.4, label=f"Mean p0 = {100*bb_res['p_bin']:.2f}%")
        ax3.set_xlabel("False-Match Rate in Decoy Clip-Shift (%)")
        ax3.set_ylabel("Density")
        ax3.set_title(f"3. Null Clustering (ρ_null={bb_res['rho_bb']:.3f}, disp={bb_res['disp_ratio']:.2f}x)", fontsize=10, fontweight="bold")
        ax3.legend(loc="upper right", fontsize=8)
        ax3.grid(True, alpha=0.3)

    fig.suptitle("Verification Checks: LORO Calibration, Clip Counts & Null-Side Clustering", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png = OUT_DIR / "detection_checks.png"
    fig.savefig(out_png, dpi=150)
    print(f"\nSaved -> {out_png} (total runtime: {time.perf_counter()-t0:.1f} s)")


if __name__ == "__main__":
    main()
