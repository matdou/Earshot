"""ORCS E4200 Detection-Probability Modeling Hierarchy (Observed -> Discrete Mixture -> Continuous Random Effects).

Expanded multi-site dataset using ALL local recordings with ground-truth positions + ADS-B:
  - NYC Railcam (81zxtE82Eik, Oct 21-22, 2025): all 10 hours (10 clips)
  - Manhattan Street (Nov 7, 2026): 20-min street clip (1 clip)
  - A2O Australia (Jul 15, 2025): 8 hours across 5 microphones (Townsville 137/138/140, Aroona 427/429)
  - Winter Park, FL (Dec 2, 2026): 2 x 1-hour clips
  - Winter Park, FL (Dec 7, 2026): 26 x 30-min clips (13 hours across night/morning/day)

For aircraft pass i in clip j:
  1. Observed heterogeneity (covariate logit):
       p_ij = logistic(b0 + b_d * log(dist_ij) + b_type(ij) + b_N * noise_j)
     Compares raw dBFS floor vs gain-invariant audio noise metrics (spectral flatness, dynamic range, band tilt),
     plus `type` vs `speed` collinearity and `noise` vs site dummies.
  2. Unobserved clip-level heterogeneity (K=2 finite mixture / latent-class logit via EM):
       P(y_j | X_j) = sum_{k=1}^2 pi_k * prod_{i in j} p_ij^(k)^y_ij (1 - p_ij^(k))^(1 - y_ij)
  3. Continuous unobserved heterogeneity (clip random-intercept logit via 21-pt Gauss-Hermite quadrature):
       u_j ~ N(0, sigma_u^2),  p_ij(u_j) = logistic(b0 + u_j + x_ij^T b)
"""
from __future__ import annotations

from datetime import datetime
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
from scipy.special import expit, logsumexp
from scipy.stats import chi2

from earshot.core.audio import FS, decode_audio, make_spectrogram
from earshot.core.tracks import load_tracks
from earshot.datasets.a2o import ADSB_DIR, AUDIO_DIR, load_sites
from earshot.datasets.gt import load_gt
from earshot.datasets.nyc import MANHATTAN_ADSB, MANHATTAN_AUDIO, MANHATTAN_CLIP
from .bench import OUT_DIR
from .dataset import ADSB_PATHS, AUDIO_PATH, CAM_LAT, CAM_LON, CLOCKS_CSV, MIC_XYZ, STREAM_ID
from .report_eval import _score_hour

PASSES_CSV = OUT_DIR / "detection_passes_full.csv"
MODELS_OUT = OUT_DIR / "detection_models_summary.json"


def clip_audio_features(audio: np.ndarray) -> dict[str, float]:
    """Extract raw + gain-invariant background noise features from a clip's spectrogram.

    - noise_db: 25th pct of 50-400 Hz power in raw dBFS (gain-dependent baseline)
    - flatness_db: median 50-400 Hz Wiener spectral flatness in dB (0 = pure white noise, <0 = tonal; GAIN-INVARIANT)
    - dyn_range_db: P90 - P10 temporal spread of 50-400 Hz band power in dB (GAIN-INVARIANT)
    - band_tilt_db: 25th-pct(50-400 Hz) - 25th-pct(1500-3500 Hz) in dB (low-freq rumble vs high-freq floor; GAIN-INVARIANT)
    """
    spec = make_spectrogram(audio, fs=FS, nperseg=2048, hop=1024)
    c_db = 10.0 / math.log(10.0)
    m_lo = (spec.f >= 50.0) & (spec.f <= 400.0)
    m_hi = (spec.f >= 1500.0) & (spec.f <= 3500.0)

    lp_lo = spec.logpow[:, m_lo]  # (T, F_lo), natural log PSD
    band_lo_db_t = c_db * np.mean(lp_lo, axis=1)
    noise_db = float(np.percentile(band_lo_db_t, 25))
    dyn_range_db = float(np.percentile(band_lo_db_t, 90) - np.percentile(band_lo_db_t, 10))

    # Spectral flatness per frame: mean(log P) - log(mean(P)), converted to dB
    log_arith_mean = logsumexp(lp_lo, axis=1) - math.log(lp_lo.shape[1])
    flatness_db_t = c_db * (np.mean(lp_lo, axis=1) - log_arith_mean)
    flatness_db = float(np.median(flatness_db_t))

    band_hi_db_t = c_db * np.mean(spec.logpow[:, m_hi], axis=1)
    band_tilt_db = float(np.percentile(band_lo_db_t, 25) - np.percentile(band_hi_db_t, 25))

    return {
        "noise_db": noise_db,
        "flatness_db": flatness_db,
        "dyn_range_db": dyn_range_db,
        "band_tilt_db": band_tilt_db,
    }


def _add_rows(rows: list[dict], p_rows: list[dict], clip_id: str, site_group: str, feats: dict[str, float]) -> None:
    for r in p_rows:
        r["clip_id"] = clip_id
        r["site_group"] = site_group
        r.update(feats)
        rows.append(r)


def build_pass_dataset(force: bool = False) -> pd.DataFrame:
    """Build (or load cached) pass-level table across ALL local multi-site recordings."""
    if PASSES_CSV.exists() and not force:
        return pd.read_csv(PASSES_CSV)

    t0 = time.perf_counter()
    rows: list[dict] = []

    # 1. NYC Railcam (81zxtE82Eik): ALL 10 full hours
    print("Scoring NYC Railcam (10 hours)...")
    cdf = pd.read_csv(CLOCKS_CSV)
    sub = cdf[cdf["id"] == STREAM_ID].sort_values("hour")
    t0_nyc = float(sub["start_unix"].min()) - 120.0
    t1_nyc = float(sub["start_unix"].max()) + 3720.0
    nyc_tracks = load_tracks(ADSB_PATHS, CAM_LAT, CAM_LON, t0_nyc, t1_nyc, radius_km=6.0)
    for _, cr in sub.iterrows():
        h = int(cr["hour"])
        w0 = float(cr["start_unix"])
        audio = decode_audio(AUDIO_PATH, offset_s=h * 3600.0, duration_s=3600.0, fs=FS)
        if len(audio) < 60 * FS:
            continue
        feats = clip_audio_features(audio)
        cid = f"nyc_h{h}"
        p_rows, _ = _score_hour("NYC", cid, audio, w0, nyc_tracks, MIC_XYZ, lock_clock=False)
        _add_rows(rows, p_rows, cid, "NYC_Railcam", feats)

    # 2. Manhattan Street Clip (20 min, 2026-11-07 14:12:04 UTC)
    if MANHATTAN_AUDIO.exists() and MANHATTAN_ADSB.exists():
        print("Scoring Manhattan Street clip (20 min)...")
        w0_m = datetime.fromisoformat("2026-11-07T14:12:04+00:00").timestamp()
        audio_m = decode_audio(MANHATTAN_AUDIO, offset_s=0.0, duration_s=1500.0, fs=FS)
        feats_m = clip_audio_features(audio_m)
        m_tracks = load_tracks([MANHATTAN_ADSB], MANHATTAN_CLIP.lat, MANHATTAN_CLIP.lon, w0_m - 120.0, w0_m + len(audio_m) / FS + 120.0, radius_km=6.0)
        p_rows, _ = _score_hour("Manhattan", "manhattan_street", audio_m, w0_m, m_tracks, MANHATTAN_CLIP.mic_xyz, lock_clock=True)
        _add_rows(rows, p_rows, "manhattan_street", "Manhattan_Street", feats_m)

    # 3. A2O Australia (8 cached 1-hour clips across 5 sites: Townsville 137/138/140 + Aroona 427/429)
    print("Scoring A2O Australia (8 hours across 5 sites)...")
    sites = load_sites()
    adsb_a2o = ADSB_DIR / "adsb_20250715_a2o.parquet"
    mic0 = np.array([0.0, 0.0, 2.0])
    for opus in sorted(AUDIO_DIR.glob("site*_20250715_*.opus")):
        parts = opus.stem.split("_")
        sid = int(parts[0].replace("site", ""))
        w0 = float(parts[2])
        site = next(s for s in sites if s.site_id == sid)
        tracks = load_tracks([adsb_a2o], site.lat, site.lon, w0 - 120.0, w0 + 3720.0, radius_km=6.0)
        audio = decode_audio(opus, offset_s=0.0, duration_s=3600.0, fs=FS)
        feats = clip_audio_features(audio)
        reg = site.region.split()[0]
        cid = f"a2o_{reg.lower()}_{sid}_{int(w0)}"
        p_rows, _ = _score_hour("A2O", cid, audio, w0, tracks, mic0, lock_clock=True)
        _add_rows(rows, p_rows, cid, f"A2O_{reg}_{sid}", feats)

    # 4. Winter Park, FL (Dec 2, 2026: 2 x 1-hour clips)
    wp_dir = Path("data/winterpark")
    gt = load_gt(wp_dir)
    if gt is not None and (wp_dir / "metadata.json").exists():
        print("Scoring Winter Park Dec 2 (2 hours)...")
        meta = json.loads((wp_dir / "metadata.json").read_text())
        wp_adsb = wp_dir / "adsb" / "adsb_20261202_winterpark.parquet"
        mic_wp = np.array([0.0, 0.0, 15.0])
        for idx, true_iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
            clip = meta["clips"][idx]
            w0 = datetime.fromisoformat(true_iso).timestamp()
            audio = decode_audio(wp_dir / clip["file"], offset_s=0.0, duration_s=3600.0, fs=FS)
            feats = clip_audio_features(audio)
            tracks = load_tracks([wp_adsb], gt[0], gt[1], w0 - 120.0, w0 + 3720.0, radius_km=6.0)
            cid = f"wp_dec2_c{idx+1}"
            p_rows, _ = _score_hour("WinterPark", cid, audio, w0, tracks, mic_wp, lock_clock=True)
            _add_rows(rows, p_rows, cid, "WinterPark_FL", feats)

    # 5. Winter Park, FL (Dec 7, 2026: 26 x 30-min chunks via CONUS ADS-B)
    wp7_dir = Path("data/youtube_live/winterpark_eagle_fl")
    conus_dec7 = Path("data/conus/adsb_20261207_conus_low.parquet")
    manifest_p = wp7_dir / "manifest.jsonl"
    if gt is not None and manifest_p.exists() and conus_dec7.exists():
        print("Scoring Winter Park Dec 7 (30-min chunks via CONUS ADS-B)...")
        entries = [json.loads(line) for line in manifest_p.read_text().splitlines() if line.strip()]
        entries = [e for e in entries if e.get("exit_reason") == "chunk_done" and (wp7_dir / e["file"]).exists()]
        t_min = min(datetime.fromisoformat(e["utc_start"]).timestamp() for e in entries) - 120.0
        t_max = max(datetime.fromisoformat(e["utc_start"]).timestamp() + float(e["duration_s"]) for e in entries) + 120.0
        # Load local Winter Park slice from CONUS parquet ONCE (fast!)
        wp7_tracks = load_tracks([conus_dec7], gt[0], gt[1], t_min, t_max, radius_km=6.0)
        mic_wp = np.array([0.0, 0.0, 15.0])
        for e in entries:
            # YouTube HLS lag on Dec 7 was ~+22 s (lock_clock=True refines within +-20 s around w0)
            w0 = datetime.fromisoformat(e["utc_start"]).timestamp() - 22.0
            dur = float(e["duration_s"])
            audio = decode_audio(wp7_dir / e["file"], offset_s=0.0, duration_s=dur, fs=FS)
            if len(audio) < 60 * FS:
                continue
            feats = clip_audio_features(audio)
            cid = f"wp_dec7_ch{int(e['chunk']):02d}"
            p_rows, _ = _score_hour("WinterPark", cid, audio, w0, wp7_tracks, mic_wp, lock_clock=True)
            _add_rows(rows, p_rows, cid, "WinterPark_FL", feats)

    df = pd.DataFrame(rows)
    df["slant_km"] = df["slant_m"] / 1000.0
    df["speed_mps"] = df["gs_ms"]
    df["log_dist"] = np.log(np.maximum(df["slant_km"].to_numpy(dtype=float), 0.05))
    df["heard"] = df["heard"].astype(int)
    PASSES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PASSES_CSV, index=False)
    print(f"\nBuilt expanded pass dataset ({len(df)} passes across {df['clip_id'].nunique()} clips, {df['site_group'].nunique()} mics) in {time.perf_counter()-t0:.1f} s -> {PASSES_CSV}")
    return df


# ---------------------------------------------------------------------------
# Statistical Models (MLE, EM Finite Mixture, Gauss-Hermite Random Intercept)
# ---------------------------------------------------------------------------

def fit_logit(X: np.ndarray, y: np.ndarray) -> dict:
    def nll(b):
        z = np.clip(X @ b, -30.0, 30.0)
        return float(np.sum(np.log1p(np.exp(z)) - y * z))

    def grad(b):
        p = expit(np.clip(X @ b, -30.0, 30.0))
        return X.T @ (p - y)

    res = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    b = res.x
    p = expit(np.clip(X @ b, -30.0, 30.0))
    W = np.clip(p * (1.0 - p), 1e-9, None)
    H = (X.T * W) @ X + 1e-9 * np.eye(X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    ll = -nll(b)
    k, n = X.shape[1], len(y)
    return {"beta": b, "se": se, "ll": ll, "k": k, "aic": 2 * k - 2 * ll, "bic": k * math.log(n) - 2 * ll, "p_hat": p}


def _auc_score(y: np.ndarray, p: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def fit_clip_mixture_logit(X_cov: np.ndarray, y: np.ndarray, clip_idx: np.ndarray, K: int = 2, n_restarts: int = 8) -> dict:
    """K-class clip-level finite mixture logit via EM (with L2 regularization on class intercepts to prevent +/-inf separation)."""
    n, d = X_cov.shape
    clips = np.unique(clip_idx)
    J = len(clips)
    clip_masks = [clip_idx == c for c in clips]
    X_base = np.column_stack([np.ones(n), X_cov])
    base = fit_logit(X_base, y)

    best: dict | None = None
    rng = np.random.default_rng(42)
    for r in range(n_restarts):
        pi = np.full(K, 1.0 / K)
        if r == 0:
            alpha = base["beta"][0] + np.linspace(-1.0, 1.0, K)
        else:
            alpha = base["beta"][0] + rng.normal(0.0, 1.2, size=K)
        beta = base["beta"][1:].copy()
        prev_ll = -1e18

        for _ in range(120):
            eta_base = X_cov @ beta
            log_resp = np.zeros((J, K))
            for k_i in range(K):
                z = np.clip(alpha[k_i] + eta_base, -25.0, 25.0)
                ll_i = y * z - np.log1p(np.exp(z))
                for j, m in enumerate(clip_masks):
                    log_resp[j, k_i] = math.log(max(pi[k_i], 1e-12)) + float(np.sum(ll_i[m]))
            lse = logsumexp(log_resp, axis=1, keepdims=True)
            ll = float(np.sum(lse))
            resp = np.exp(log_resp - lse)

            pi = np.clip(np.mean(resp, axis=0), 1e-4, 1.0)
            pi /= pi.sum()
            w_obs = resp[clip_idx]

            def q_neg(theta: np.ndarray) -> float:
                a_k, b_v = theta[:K], theta[K:]
                eb = X_cov @ b_v
                val = 0.0
                for k_i in range(K):
                    z = np.clip(a_k[k_i] + eb, -25.0, 25.0)
                    val += float(np.sum(w_obs[:, k_i] * (np.log1p(np.exp(z)) - y * z)))
                # tiny ridge on class intercepts (1e-3) to keep empty-tail classes finite
                return val + 1e-3 * float(np.sum((a_k - base["beta"][0]) ** 2))

            def q_grad(theta: np.ndarray) -> np.ndarray:
                a_k, b_v = theta[:K], theta[K:]
                eb = X_cov @ b_v
                ga = np.zeros(K)
                gb = np.zeros(d)
                for k_i in range(K):
                    p_k = expit(np.clip(a_k[k_i] + eb, -25.0, 25.0))
                    err = w_obs[:, k_i] * (p_k - y)
                    ga[k_i] = float(np.sum(err)) + 2e-3 * (a_k[k_i] - base["beta"][0])
                    gb += X_cov.T @ err
                return np.concatenate([ga, gb])

            res = minimize(q_neg, np.concatenate([alpha, beta]), jac=q_grad, method="BFGS")
            alpha, beta = res.x[:K], res.x[K:]
            if abs(ll - prev_ll) < 1e-6:
                break
            prev_ll = ll

        order = np.argsort(alpha)
        alpha, pi, resp = alpha[order], pi[order], resp[:, order]
        eta_base = X_cov @ beta
        p_marg = sum(pi[k_i] * expit(np.clip(alpha[k_i] + eta_base, -25.0, 25.0)) for k_i in range(K))
        k_params = (K - 1) + K + d
        cand = {
            "pi": pi, "alpha": alpha, "beta": beta, "resp": resp, "ll": ll, "k": k_params,
            "aic": 2 * k_params - 2 * ll, "bic": k_params * math.log(n) - 2 * ll, "p_hat": p_marg,
        }
        if best is None or cand["ll"] > best["ll"]:
            best = cand
    assert best is not None
    return best


def fit_random_intercept_logit(X: np.ndarray, y: np.ndarray, group_idx: np.ndarray, n_quad: int = 21) -> dict:
    """Continuous random-intercept logit via exact 21-point Gauss-Hermite quadrature."""
    n, d = X.shape
    groups = np.unique(group_idx)
    J = len(groups)
    masks = [group_idx == g for g in groups]

    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
    z_nodes = math.sqrt(2.0) * gh_x
    log_w = np.log(gh_w / math.sqrt(math.pi))
    base = fit_logit(X, y)

    def neg_marg_ll(theta: np.ndarray) -> float:
        b = theta[:d]
        sigma = math.exp(float(np.clip(theta[d], -8.0, 2.5)))
        eta = X @ b
        z_mat = np.clip(eta[:, None] + sigma * z_nodes[None, :], -30.0, 30.0)
        ll_mat = y[:, None] * z_mat - np.log1p(np.exp(z_mat))
        tot = 0.0
        for m in masks:
            tot += float(logsumexp(log_w + np.sum(ll_mat[m, :], axis=0)))
        return -tot

    best_res = None
    for log_s0 in (-2.0, -0.5, 0.2):
        res = minimize(neg_marg_ll, np.concatenate([base["beta"], [log_s0]]), method="BFGS")
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    b = best_res.x[:d]
    sigma = math.exp(float(np.clip(best_res.x[d], -8.0, 2.5)))
    ll = -float(best_res.fun)
    k = d + 1

    eta = X @ b
    z_mat = np.clip(eta[:, None] + sigma * z_nodes[None, :], -30.0, 30.0)
    ll_mat = y[:, None] * z_mat - np.log1p(np.exp(z_mat))
    u_eb = np.zeros(J)
    for j, m in enumerate(masks):
        log_post = log_w + np.sum(ll_mat[m, :], axis=0)
        post = np.exp(log_post - logsumexp(log_post))
        u_eb[j] = float(np.sum(post * (sigma * z_nodes)))

    p_marg = np.sum(np.exp(log_w)[None, :] * expit(z_mat), axis=1)
    icc = (sigma ** 2) / (sigma ** 2 + (math.pi ** 2) / 3.0)
    return {
        "beta": b, "sigma_u": sigma, "icc": icc, "u_eb": u_eb, "groups": groups,
        "ll": ll, "k": k, "aic": 2 * k - 2 * ll, "bic": k * math.log(n) - 2 * ll, "p_hat": p_marg,
    }


def _std(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    m, s = float(np.mean(arr)), max(float(np.std(arr)), 1e-6)
    return (arr - m) / s, m, s


def main() -> None:
    t0 = time.perf_counter()
    df = build_pass_dataset(force=False)

    print("\n=== DATASET INVENTORY BY SITE / ENVIRONMENT ===")
    for env, g in df.groupby("env", sort=False):
        print(
            f"  {env:<12} | clips={g['clip_id'].nunique():2d} | mics={g['site_group'].nunique()} | "
            f"passes={len(g):4d} | heard={g['heard'].sum():3d} ({100*g['heard'].mean():4.1f}%) | "
            f"noise_dB={g['noise_db'].mean():6.1f} | flat_dB={g['flatness_db'].mean():5.2f} | "
            f"dynR_dB={g['dyn_range_db'].mean():4.1f} | tilt_dB={g['band_tilt_db'].mean():+5.1f}"
        )

    y = df["heard"].to_numpy(dtype=float)
    ld = df["log_dist"].to_numpy(dtype=float)
    is_rotor = (df["cls"] == "rotor").to_numpy(dtype=float)
    is_jet = (df["cls"] == "jet").to_numpy(dtype=float)
    sp_z, _, _ = _std(df["speed_mps"].to_numpy(dtype=float))
    n_db_z, _, _ = _std(df["noise_db"].to_numpy(dtype=float))
    flat_z, _, _ = _std(df["flatness_db"].to_numpy(dtype=float))
    dyn_z, _, _ = _std(df["dyn_range_db"].to_numpy(dtype=float))
    tilt_z, _, _ = _std(df["band_tilt_db"].to_numpy(dtype=float))
    ones = np.ones(len(df), dtype=float)

    clips, clip_idx = np.unique(df["clip_id"].to_numpy(), return_inverse=True)

    # Stage 1: Compare audio noise metrics (raw dBFS vs gain-invariant flatness/dyn_range/tilt) & speed vs type
    print(f"\n=== STAGE 1: OBSERVED HETEROGENEITY (N = {len(df)} passes, {len(clips)} clips, {df['site_group'].nunique()} mics) ===")
    specs = {
        "0. Null": (ones[:, None], ["intercept"]),
        "1a. Dist + Type (no noise)": (np.column_stack([ones, ld, is_rotor, is_jet]), ["intercept", "log(dist)", "is_rotor", "is_jet"]),
        "1b. Dist + Type + raw noise_dB": (np.column_stack([ones, ld, is_rotor, is_jet, n_db_z]), ["intercept", "log(dist)", "is_rotor", "is_jet", "noise_dB_z"]),
        "1c. Dist + Type + flatness (GI)": (np.column_stack([ones, ld, is_rotor, is_jet, flat_z]), ["intercept", "log(dist)", "is_rotor", "is_jet", "flatness_z"]),
        "1d. Dist + Type + dyn_range (GI)": (np.column_stack([ones, ld, is_rotor, is_jet, dyn_z]), ["intercept", "log(dist)", "is_rotor", "is_jet", "dyn_range_z"]),
        "1e. Dist + Type + band_tilt (GI)": (np.column_stack([ones, ld, is_rotor, is_jet, tilt_z]), ["intercept", "log(dist)", "is_rotor", "is_jet", "band_tilt_z"]),
        "1f. Dist + Speed + best_noise": (np.column_stack([ones, ld, sp_z, dyn_z]), ["intercept", "log(dist)", "speed_z", "dyn_range_z"]),
        "1g. Dist + Type + Speed + best": (np.column_stack([ones, ld, is_rotor, is_jet, sp_z, dyn_z]), ["intercept", "log(dist)", "is_rotor", "is_jet", "speed_z", "dyn_range_z"]),
    }
    res_s1 = {}
    for lbl, (X, names) in specs.items():
        m = fit_logit(X, y)
        m["names"] = names
        m["auc"] = _auc_score(y, m["p_hat"])
        m["brier"] = float(np.mean((y - m["p_hat"]) ** 2))
        res_s1[lbl] = m
        print(f"\n  [{lbl}] LL={m['ll']:.2f} | AIC={m['aic']:.2f} | BIC={m['bic']:.2f} | AUC={m['auc']:.3f} | Brier={m['brier']:.3f}")
        for nm, b, se in zip(names, m["beta"], m["se"]):
            print(f"    {nm:<14}: {b:+7.3f}  (SE = {se:.3f}, z = {b/se:+5.2f})")

    corr_sp_jet = float(np.corrcoef(df["speed_mps"].to_numpy(dtype=float), is_jet)[0, 1])
    print(f"\n  Collinearity check: corr(speed_mps, is_jet) = {corr_sp_jet:+.3f}")

    # Pick the best gain-invariant noise feature by AIC for Stage 2 & Stage 3
    noise_candidates = [
        ("noise_dB_z", "1b. Dist + Type + raw noise_dB", n_db_z),
        ("flatness_z", "1c. Dist + Type + flatness (GI)", flat_z),
        ("dyn_range_z", "1d. Dist + Type + dyn_range (GI)", dyn_z),
        ("band_tilt_z", "1e. Dist + Type + band_tilt (GI)", tilt_z),
    ]
    best_n_name, best_s1_key, best_n_vec = min(noise_candidates, key=lambda t: res_s1[t[1]]["aic"])
    print(f"\n  --> Best audio noise covariate by AIC: {best_n_name} ({best_s1_key}, AIC={res_s1[best_s1_key]['aic']:.2f})")

    X_best = np.column_stack([ones, ld, is_rotor, is_jet, best_n_vec])
    X_cov_best = np.column_stack([ld, is_rotor, is_jet, best_n_vec])
    cov_names = ["log(dist)", "is_rotor", "is_jet", best_n_name]
    m_base = res_s1[best_s1_key]

    # Stage 2: Finite Clip-Level Mixture (K=2)
    m_mix = fit_clip_mixture_logit(X_cov_best, y, clip_idx, K=2)
    m_mix["auc"] = _auc_score(y, m_mix["p_hat"])
    m_mix["brier"] = float(np.mean((y - m_mix["p_hat"]) ** 2))
    print(f"\n=== STAGE 2: FINITE CLIP-LEVEL MIXTURE (K=2 Latent-Class Logit on {len(clips)} clips) ===")
    print(f"  LL={m_mix['ll']:.2f} | AIC={m_mix['aic']:.2f} | BIC={m_mix['bic']:.2f} | AUC={m_mix['auc']:.3f} | Brier={m_mix['brier']:.3f}")
    print(f"  Mixing weights  : pi = [{m_mix['pi'][0]:.3f}, {m_mix['pi'][1]:.3f}]")
    print(f"  Class intercepts: alpha = [{m_mix['alpha'][0]:+.3f}, {m_mix['alpha'][1]:+.3f}]  (gap = {m_mix['alpha'][1]-m_mix['alpha'][0]:.3f} log-odds)")
    for nm, b in zip(cov_names, m_mix["beta"]):
        print(f"    {nm:<14}: {b:+7.3f}")

    # Stage 3: Continuous Clip Random-Intercept Logit (21-pt Gauss-Hermite)
    m_re = fit_random_intercept_logit(X_best, y, clip_idx, n_quad=21)
    m_re["auc"] = _auc_score(y, m_re["p_hat"])
    m_re["brier"] = float(np.mean((y - m_re["p_hat"]) ** 2))
    lrt = max(0.0, 2.0 * (m_re["ll"] - m_base["ll"]))
    p_lrt = 0.5 * float(chi2.sf(lrt, df=1)) if lrt > 1e-9 else 1.0
    print(f"\n=== STAGE 3: CONTINUOUS CLIP RANDOM-INTERCEPT LOGIT (21-pt Gauss-Hermite, {len(clips)} clips) ===")
    print(f"  LL={m_re['ll']:.2f} | AIC={m_re['aic']:.2f} | BIC={m_re['bic']:.2f} | AUC={m_re['auc']:.3f} | Brier={m_re['brier']:.3f}")
    print(f"  Clip random-effect std: sigma_u = {m_re['sigma_u']:.3f} | ICC = {100*m_re['icc']:.1f}% | LRT = {lrt:.2f} (boundary p = {p_lrt:.4g})")
    for nm, b in zip(["intercept"] + cov_names, m_re["beta"]):
        print(f"    {nm:<14}: {b:+7.3f}")

    # Stage 4: Leave-One-Environment-Out Cross-Validation (NYC / A2O / WinterPark)
    print("\n=== LEAVE-ONE-ENVIRONMENT-OUT GENERALIZATION (No Site Dummies!) ===")
    for hold_env in ("NYC", "A2O", "WinterPark"):
        tr_m = df["env"].to_numpy() != hold_env
        te_m = ~tr_m
        if te_m.sum() == 0:
            continue
        # Re-standardize noise feature on train only
        n_raw = df[best_n_name.replace("_z", "").replace("noise_dB", "noise_db").replace("flatness", "flatness_db").replace("dyn_range", "dyn_range_db").replace("band_tilt", "band_tilt_db")].to_numpy(dtype=float)
        nm_tr, ns_tr = float(n_raw[tr_m].mean()), max(float(n_raw[tr_m].std()), 1e-6)
        nz_tr = (n_raw[tr_m] - nm_tr) / ns_tr
        nz_te = (n_raw[te_m] - nm_tr) / ns_tr
        X_tr = np.column_stack([ones[tr_m], ld[tr_m], is_rotor[tr_m], is_jet[tr_m], nz_tr])
        X_te = np.column_stack([ones[te_m], ld[te_m], is_rotor[te_m], is_jet[te_m], nz_te])
        m_cv = fit_logit(X_tr, y[tr_m])
        p_te = expit(np.clip(X_te @ m_cv["beta"], -30.0, 30.0))
        print(f"  Hold out {hold_env:<10} (n={te_m.sum():3d}) | obs={100*y[te_m].mean():4.1f}% | pred={100*p_te.mean():4.1f}% | AUC={_auc_score(y[te_m], p_te):.3f} | Brier={np.mean((y[te_m]-p_te)**2):.3f}")

    # Summary Table
    print("\n=== FULL ORCS E4200 MODEL PROGRESSION SUMMARY ===")
    print(f"{'Model':<34} | {'k':>2} | {'LL':>8} | {'AIC':>7} | {'BIC':>7} | {'AUC':>5} | {'Brier':>5}")
    print("-" * 82)
    rows_tbl = [
        ("0. Null (constant p)", res_s1["0. Null"]),
        ("1a. Dist + Type (no noise)", res_s1["1a. Dist + Type (no noise)"]),
        ("1b. Dist + Type + raw noise_dB", res_s1["1b. Dist + Type + raw noise_dB"]),
        (f"1*. Dist + Type + {best_n_name}", m_base),
        ("1f. Dist + Speed + dyn_range", res_s1["1f. Dist + Speed + best_noise"]),
        ("2. Clip Finite Mixture (K=2)", m_mix),
        ("3. Clip Random-Intercept (GH)", m_re),
    ]
    for lbl, m in rows_tbl:
        print(f"{lbl:<34} | {m['k']:2d} | {m['ll']:8.2f} | {m['aic']:7.2f} | {m['bic']:7.2f} | {m['auc']:5.3f} | {m['brier']:5.3f}")

    # 3-Panel Diagnostic Plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 5.2))

    # Panel 1: AIC / BIC hierarchy
    p1_labels = ["Null", "Dist+Type\n(no noise)", f"Dist+Type\n+{best_n_name.replace('_z','')}", "2-Class\nMixture", "Random\nIntercept"]
    p1_models = [res_s1["0. Null"], res_s1["1a. Dist + Type (no noise)"], m_base, m_mix, m_re]
    x_pos = np.arange(len(p1_labels))
    w = 0.36
    ax1.bar(x_pos - w / 2, [m["aic"] for m in p1_models], width=w, color="#1f77b4", label="AIC (lower = better)")
    ax1.bar(x_pos + w / 2, [m["bic"] for m in p1_models], width=w, color="#ff7f0e", label="BIC (lower = better)")
    for i, m in enumerate(p1_models):
        ax1.text(i - w / 2, m["aic"] + 8, f"{m['aic']:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax1.text(i + w / 2, m["bic"] + 8, f"{m['bic']:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(p1_labels, fontsize=8.5)
    ax1.set_ylabel("Information Criterion")
    ax1.set_title("1. ORCS Model Hierarchy (AIC / BIC)", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    # Panel 2: Predicted P(detected) vs distance, type, and +/-1 SD audio noise
    d_grid = np.linspace(0.25, 5.0, 200)
    b_re = m_re["beta"]
    # Marginalize over random effect u ~ N(0, sigma_u^2)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
    z_n, w_n = math.sqrt(2.0) * gh_x, gh_w / math.sqrt(math.pi)
    for cls_nm, ir, ij, col in [("Prop", 0.0, 0.0, "#2ca02c"), ("Rotor", 1.0, 0.0, "#ff7f0e"), ("Jet", 0.0, 1.0, "#d62728")]:
        eta_lo = b_re[0] + b_re[1] * np.log(d_grid) + b_re[2] * ir + b_re[3] * ij + b_re[4] * (-1.0)
        eta_hi = b_re[0] + b_re[1] * np.log(d_grid) + b_re[2] * ir + b_re[3] * ij + b_re[4] * (+1.0)
        p_lo = np.sum(w_n[None, :] * expit(eta_lo[:, None] + m_re["sigma_u"] * z_n[None, :]), axis=1)
        p_hi = np.sum(w_n[None, :] * expit(eta_hi[:, None] + m_re["sigma_u"] * z_n[None, :]), axis=1)
        ax2.plot(d_grid, p_lo, "-", color=col, lw=2.0, label=f"{cls_nm} (-1 SD)")
        ax2.plot(d_grid, p_hi, "--", color=col, lw=1.6, alpha=0.8, label=f"{cls_nm} (+1 SD)")
    ax2.set_xlabel("Closest Slant Distance (km)")
    ax2.set_ylabel("Marginal P(detected)")
    ax2.set_ylim(-0.03, 1.03)
    ax2.set_title(f"2. Detection Curve (Distance × Type × {best_n_name})", fontsize=10, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax2.grid(True, alpha=0.3)

    # Panel 3: Distribution of Empirical Bayes Clip Random Intercepts u_j by Environment
    env_by_clip = [df[df["clip_id"] == c]["env"].iloc[0] for c in clips]
    env_order = ["A2O", "NYC", "Manhattan", "WinterPark"]
    env_colors = {"A2O": "#2ca02c", "NYC": "#d62728", "Manhattan": "#9467bd", "WinterPark": "#1f77b4"}
    u_eb = m_re["u_eb"]
    ord_c = np.argsort(u_eb)
    y_c = np.arange(len(clips))
    cols_c = [env_colors.get(env_by_clip[i], "#7f7f7f") for i in ord_c]
    ax3.barh(y_c, u_eb[ord_c], color=cols_c, alpha=0.88, height=0.8)
    ax3.axvline(0.0, color="black", lw=0.9, ls="--")
    # Legend patches for environments
    from matplotlib.patches import Patch
    patches = [Patch(color=env_colors[e], label=e) for e in env_order if e in env_by_clip]
    ax3.legend(handles=patches, loc="lower right", fontsize=8)
    ax3.set_yticks([])
    ax3.set_ylabel(f"{len(clips)} Clips (sorted by u_j)")
    ax3.set_xlabel("Empirical Bayes Clip Random Intercept u_j (log-odds)")
    ax3.set_title(f"3. Unobserved Clip Heterogeneity (σ_u={m_re['sigma_u']:.2f}, ICC={100*m_re['icc']:.1f}%)", fontsize=9.8, fontweight="bold")
    ax3.grid(axis="x", alpha=0.3)

    fig.suptitle(f"Expanded Multi-Site Detection Choice Models (N={len(df)} passes, {len(clips)} clips, {df['site_group'].nunique()} mics)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png = OUT_DIR / "detection_heterogeneity_models.png"
    fig.savefig(out_png, dpi=150)
    print(f"\nSaved -> {out_png} (total runtime: {time.perf_counter()-t0:.1f} s)")


if __name__ == "__main__":
    main()
