"""Part 2: Verification Decision Layer (Clip-Level Random-Intercept LLR, Power Curves & Real-Data Evaluation).

Uses the fitted Part 1 model (`log(dist_km) + type + u_j`, sigma_u = 0.429, q = 0.0621) to make three-way
Support / Inconclusive / Contradict decisions on claimed recordings:
  LLR_j = log P(y_j | H1: Random-Intercept Logit) - log P(y_j | H0: independent Bernoulli(q=0.0621))
    LLR_j >= +T  -> SUPPORT
    LLR_j <= -T  -> CONTRADICT
    otherwise    -> INCONCLUSIVE

Evaluates:
  1. Out-of-fold LLR on all 39 true unlocked clips (7-fold LORO CV).
  2. Out-of-fold LLR on 360 real wrong-time decoy clips (24 shifts x 15 full-hour clips) and
     80 real wrong-place decoy clips (0.5, 1.0, 2.0, 5.0 km x 4 directions x 5 full-hour clips),
     comparing All passes (<= 5 km) vs Close passes (<= 2.5 km) and naive q=0.01 vs calibrated q=0.0621.
  3. Monte Carlo power & minimum recording length curves under H1 (True) and H0 (Fake), showing
     how clip correlation (sigma_u = 0.43, DEFF ~ 2.2) changes false-contradict risk and power vs naive independence.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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
from scipy.special import expit, logsumexp

from .bench import OUT_DIR
from .fit_detection_models import fit_logit, fit_random_intercept_logit
from .refit_unlocked import UNLOCKED_CSV

DECISION_DECOYS_CSV = OUT_DIR / "decision_decoys_passes.csv"
FIGS_DIR = Path("report/figs")
Q_NULL = 0.0739  # Exact scorable wrong-time false-match rate (970 / 13,121 across 360 unlocked clip-shifts)


# ---------------------------------------------------------------------------
# 1. Parallel pass-level decoy builder (360 time decoys + 80 place decoys)
# ---------------------------------------------------------------------------

def _score_one_hour_decoys(task: dict) -> list[dict]:
    """Worker function: score 24 time-decoy shifts (and optionally 16 place-decoy clips) for one full hour."""
    from earshot.core.audio import FS, decode_audio
    from earshot.core.doppler import predict_doppler
    from earshot.core.score import time_scan
    from earshot.core.tracks import load_tracks
    from .locate_audio import FAST_CFG, _medsub_spec, classify_type
    from .report_eval import CTRL_OFFSETS

    cid = task["clip_id"]
    rec_group = task["rec_group"]
    env = task["env"]
    w0 = float(task["w0"])
    audio_path = Path(task["audio_path"])
    offset_s = float(task["offset_s"])
    adsb_paths = [Path(p) for p in task["adsb_paths"]]
    lat, lon = float(task["lat"]), float(task["lon"])
    mic = np.array(task["mic"], dtype=float)
    do_place = bool(task["do_place"])

    audio = decode_audio(audio_path, offset_s=offset_s, duration_s=3600.0, fs=FS)
    specs = {cls: _medsub_spec(audio, FAST_CFG[cls]) for cls in ("prop", "rotor", "jet")}
    tracks = load_tracks(adsb_paths, lat, lon, w0 - 120.0, w0 + 3720.0, radius_km=11.0 if do_place else 6.0)
    all_shifts = np.concatenate([[0.0], CTRL_OFFSETS])
    n_ctrl = len(CTRL_OFFSETS)
    out: list[dict] = []

    # A. 24 Time-decoy shifts at true position (leave-one-out against remaining 23 controls)
    for tr in tracks:
        d = np.linalg.norm(tr.xyz - mic[None, :], axis=1)
        k = int(np.argmin(d))
        tc = float(tr.t[k])
        if float(d[k]) <= 5000.0 and (w0 + 20.0) <= tc <= (w0 + 3580.0):
            cls = classify_type(tr.aircraft_type)
            cfg, spec = FAST_CFG[cls], specs[cls]
            fidx, ratio, _ = predict_doppler(tr, mic, w0, spec.t, window_half_s=cfg["window"])
            if len(fidx) < 10:
                continue
            zs, _ = time_scan(spec, fidx, ratio, all_shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
            ctrl = zs[1:]
            if np.isfinite(ctrl).sum() < 12:
                continue
            slant_km = float(d[k]) / 1000.0
            for s in range(n_ctrl):
                if not np.isfinite(ctrl[s]):
                    continue
                others = np.delete(ctrl, s)
                ok = np.isfinite(others)
                if ok.sum() < 8:
                    continue
                med = float(np.median(others[ok]))
                sd = max(float(np.std(others[ok])), 1e-6)
                heard = int(float(ctrl[s]) > float(np.percentile(others[ok], 95)) and (float(ctrl[s]) - med) / sd >= 2.0)
                out.append(dict(
                    decoy_kind="time", offset_km=-1.0, decoy_id=f"{cid}_t{s:02d}",
                    clip_id=cid, rec_group=rec_group, env=env, cls=cls, slant_km=slant_km, heard=heard,
                ))

    # B. Place decoys at 0.5, 1.0, 2.0, 5.0 km x 4 cardinal directions
    if do_place:
        for r_km in (0.5, 1.0, 2.0, 5.0):
            r_m = r_km * 1000.0
            for d_lbl, (dx, dy) in [("E", (r_m, 0.0)), ("W", (-r_m, 0.0)), ("N", (0.0, r_m)), ("S", (0.0, -r_m))]:
                mic_p = mic + np.array([dx, dy, 0.0])
                for tr in tracks:
                    d = np.linalg.norm(tr.xyz - mic_p[None, :], axis=1)
                    k = int(np.argmin(d))
                    tc = float(tr.t[k])
                    if float(d[k]) <= 5000.0 and (w0 + 20.0) <= tc <= (w0 + 3580.0):
                        cls = classify_type(tr.aircraft_type)
                        cfg, spec = FAST_CFG[cls], specs[cls]
                        fidx, ratio, _ = predict_doppler(tr, mic_p, w0, spec.t, window_half_s=cfg["window"])
                        if len(fidx) < 10:
                            continue
                        zs, _ = time_scan(spec, fidx, ratio, all_shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
                        z0, ctrl = float(zs[0]), zs[1:]
                        ok = np.isfinite(ctrl)
                        if not np.isfinite(z0) or ok.sum() < 8:
                            continue
                        med, sd = float(np.median(ctrl[ok])), max(float(np.std(ctrl[ok])), 1e-6)
                        heard = int(z0 > float(np.percentile(ctrl[ok], 95)) and (z0 - med) / sd >= 2.0)
                        out.append(dict(
                            decoy_kind="place", offset_km=r_km, decoy_id=f"{cid}_p{r_km:.1f}_{d_lbl}",
                            clip_id=cid, rec_group=rec_group, env=env, cls=cls, slant_km=float(d[k]) / 1000.0, heard=heard,
                        ))
    return out


def build_decoy_pass_cache(force: bool = False) -> pd.DataFrame:
    if DECISION_DECOYS_CSV.exists() and not force:
        return pd.read_csv(DECISION_DECOYS_CSV)

    from earshot.datasets.a2o import ADSB_DIR, AUDIO_DIR, load_sites
    from earshot.datasets.gt import load_gt
    from .dataset import ADSB_PATHS, AUDIO_PATH, CAM_LAT, CAM_LON, CLOCKS_CSV, MIC_XYZ, STREAM_ID

    t0 = time.perf_counter()
    tasks: list[dict] = []

    # 1. NYC Railcam (10 hours; place decoys on h0..h2)
    cdf = pd.read_csv(CLOCKS_CSV)
    sub_nyc = cdf[cdf["id"] == STREAM_ID].sort_values("hour")
    for _, cr in sub_nyc.iterrows():
        h = int(cr["hour"])
        tasks.append(dict(
            clip_id=f"nyc_h{h}", rec_group="NYC_Oct21", env="NYC", w0=float(cr["start_unix"]),
            audio_path=str(AUDIO_PATH), offset_s=h * 3600.0, adsb_paths=[str(p) for p in ADSB_PATHS],
            lat=CAM_LAT, lon=CAM_LON, mic=MIC_XYZ.tolist(), do_place=(h < 3),
        ))

    # 2. Winter Park Dec 2 (2 hours; place decoys on both)
    wp_dir = Path("data/winterpark")
    gt_wp = load_gt(wp_dir)
    meta_wp = json.loads((wp_dir / "metadata.json").read_text())
    wp_adsb = wp_dir / "adsb" / "adsb_20261202_winterpark.parquet"
    for idx, iso in [(0, "2026-12-02T18:34:11+00:00"), (1, "2026-12-02T20:05:11+00:00")]:
        tasks.append(dict(
            clip_id=f"wp_dec2_c{idx+1}", rec_group="WP_Dec2", env="WinterPark",
            w0=datetime.fromisoformat(iso).timestamp(),
            audio_path=str(wp_dir / meta_wp["clips"][idx]["file"]), offset_s=0.0,
            adsb_paths=[str(wp_adsb)], lat=gt_wp[0], lon=gt_wp[1], mic=[0.0, 0.0, 15.0], do_place=True,
        ))

    # 3. A2O Townsville pm (3 unlocked hours, calibrated from am: +11s, +3s, +7s)
    sites = load_sites()
    adsb_a2o = ADSB_DIR / "adsb_20250715_a2o.parquet"
    for sid, dt_dev in [(137, 11.0), (138, 3.0), (140, 7.0)]:
        paths = sorted(AUDIO_DIR.glob(f"site{sid}_20250715_*.opus"))
        if len(paths) < 2:
            continue
        site = next(s for s in sites if s.site_id == sid)
        w0_2 = float(paths[1].stem.split("_")[2]) + dt_dev
        tasks.append(dict(
            clip_id=f"a2o_townsville_{sid}_pm", rec_group=f"A2O_Townsville_{sid}", env="A2O", w0=w0_2,
            audio_path=str(paths[1]), offset_s=0.0, adsb_paths=[str(adsb_a2o)],
            lat=site.lat, lon=site.lon, mic=[0.0, 0.0, 2.0], do_place=False,
        ))

    print(f"Scoring pass-level decoys across {len(tasks)} full hours (4 workers)...")
    all_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_score_one_hour_decoys, tasks):
            all_rows.extend(res)

    ddf = pd.DataFrame(all_rows)
    ddf["log_dist"] = np.log(np.maximum(ddf["slant_km"].to_numpy(dtype=float), 0.05))
    DECISION_DECOYS_CSV.parent.mkdir(parents=True, exist_ok=True)
    ddf.to_csv(DECISION_DECOYS_CSV, index=False)
    n_t = ddf[ddf["decoy_kind"] == "time"]["decoy_id"].nunique()
    n_p = ddf[ddf["decoy_kind"] == "place"]["decoy_id"].nunique()
    print(f"Built pass-level decoy cache ({len(ddf)} rows: {n_t} time decoys, {n_p} place decoys) in {time.perf_counter()-t0:.1f} s -> {DECISION_DECOYS_CSV}")
    return ddf


# ---------------------------------------------------------------------------
# 2. Exact Clip-Level LLR Scoring Functions
# ---------------------------------------------------------------------------

def _make_X(df: pd.DataFrame) -> np.ndarray:
    ld = df["log_dist"].to_numpy(dtype=float)
    ir = (df["cls"] == "rotor").to_numpy(dtype=float)
    ij = (df["cls"] == "jet").to_numpy(dtype=float)
    return np.column_stack([np.ones(len(df)), ld, ir, ij])


def clip_llr_re(X: np.ndarray, y: np.ndarray, beta: np.ndarray, sigma_u: float, q: float = Q_NULL, n_quad: int = 21) -> float:
    """Exact clip-level LLR = log P(y | H1: Random-Intercept Logit) - log P(y | H0: iid Bernoulli(q))."""
    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
    z_n = math.sqrt(2.0) * gh_x
    log_w = np.log(gh_w / math.sqrt(math.pi))
    eta = X @ beta
    z_mat = np.clip(eta[:, None] + sigma_u * z_n[None, :], -30.0, 30.0)
    ll_mat = y[:, None] * z_mat - np.log1p(np.exp(z_mat))
    ll_h1 = float(logsumexp(log_w + np.sum(ll_mat, axis=0)))
    ll_h0 = float(np.sum(y * math.log(q) + (1.0 - y) * math.log(1.0 - q)))
    return ll_h1 - ll_h0


def clip_llr_indep(X: np.ndarray, y: np.ndarray, beta: np.ndarray, q: float = Q_NULL) -> float:
    """Naive independent clip-level LLR (sigma_u = 0)."""
    z = np.clip(X @ beta, -30.0, 30.0)
    ll_h1 = float(np.sum(y * z - np.log1p(np.exp(z))))
    ll_h0 = float(np.sum(y * math.log(q) + (1.0 - y) * math.log(1.0 - q)))
    return ll_h1 - ll_h0


def summarize_decisions(llrs: np.ndarray, T: float) -> tuple[float, float, float]:
    sup = 100.0 * float(np.mean(llrs >= T))
    con = 100.0 * float(np.mean(llrs <= -T))
    inc = 100.0 - sup - con
    return sup, inc, con


# ---------------------------------------------------------------------------
# 3. Monte Carlo Power & Minimum Recording Length Simulation
# ---------------------------------------------------------------------------

def run_power_simulation(
    X_pool: np.ndarray, beta_re: np.ndarray, sigma_u: float, beta_ind: np.ndarray,
    n_grid: list[int], T_list: list[float], n_sim: int = 3000, seed: int = 42,
) -> pd.DataFrame:
    """Simulate realistic clips under H1 (True, with clip correlation sigma_u) and H0 (Fake, q=0.0621)."""
    rng = np.random.default_rng(seed)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
    z_n = math.sqrt(2.0) * gh_x
    log_w = np.log(gh_w / math.sqrt(math.pi))
    eta_pool_re = X_pool @ beta_re
    eta_pool_ind = X_pool @ beta_ind
    lq1, lq0 = math.log(Q_NULL), math.log(1.0 - Q_NULL)

    rows = []
    for n in n_grid:
        idx = rng.integers(0, len(X_pool), size=(n_sim, n))
        eta_re = eta_pool_re[idx]    # (S, n)
        eta_ind = eta_pool_ind[idx]  # (S, n)

        # Simulate TRUE clips (H1): draw clip random effect u_j ~ N(0, sigma_u^2)
        u_sim = rng.normal(0.0, sigma_u, size=(n_sim, 1))
        p_true = expit(np.clip(eta_re + u_sim, -30.0, 30.0))
        y_h1 = (rng.random((n_sim, n)) < p_true).astype(float)

        # Simulate FAKE clips (H0): iid Bernoulli(q = 0.0621)
        y_h0 = (rng.random((n_sim, n)) < Q_NULL).astype(float)

        def batch_llr_re(y_mat: np.ndarray) -> np.ndarray:
            # (S, n, Q) -> sum over n -> logsumexp over Q
            z_3 = np.clip(eta_re[:, :, None] + sigma_u * z_n[None, None, :], -30.0, 30.0)
            ll_q = np.sum(y_mat[:, :, None] * z_3 - np.log1p(np.exp(z_3)), axis=1)  # (S, Q)
            ll_h1 = logsumexp(log_w[None, :] + ll_q, axis=1)
            ll_h0 = np.sum(y_mat * lq1 + (1.0 - y_mat) * lq0, axis=1)
            return ll_h1 - ll_h0

        def batch_llr_ind(y_mat: np.ndarray) -> np.ndarray:
            z = np.clip(eta_ind, -30.0, 30.0)
            ll_h1 = np.sum(y_mat * z - np.log1p(np.exp(z)), axis=1)
            ll_h0 = np.sum(y_mat * lq1 + (1.0 - y_mat) * lq0, axis=1)
            return ll_h1 - ll_h0

        llr_h1_re = batch_llr_re(y_h1)
        llr_h0_re = batch_llr_re(y_h0)
        llr_h1_ind = batch_llr_ind(y_h1)
        llr_h0_ind = batch_llr_ind(y_h0)

        for T in T_list:
            rows.append(dict(
                n=n, T=T,
                h1_sup_re=100.0 * float(np.mean(llr_h1_re >= T)),
                h1_fcon_re=100.0 * float(np.mean(llr_h1_re <= -T)),
                h0_con_re=100.0 * float(np.mean(llr_h0_re <= -T)),
                h0_fsup_re=100.0 * float(np.mean(llr_h0_re >= T)),
                h1_sup_ind=100.0 * float(np.mean(llr_h1_ind >= T)),
                h1_fcon_ind=100.0 * float(np.mean(llr_h1_ind <= -T)),
                h0_con_ind=100.0 * float(np.mean(llr_h0_ind <= -T)),
                h0_fsup_ind=100.0 * float(np.mean(llr_h0_ind >= T)),
            ))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild-decoys", action="store_true", help="Re-score pass-level time & place decoys from audio")
    args = ap.parse_args()

    t0 = time.perf_counter()
    df_true = pd.read_csv(UNLOCKED_CSV)
    ddf = build_decoy_pass_cache(force=args.rebuild_decoys)

    # Fit full model & 7-fold LORO models (strictly out-of-fold for every recording group!)
    X_all = _make_X(df_true)
    y_all = df_true["heard"].to_numpy(dtype=float)
    _, c_all = np.unique(df_true["clip_id"].to_numpy(), return_inverse=True)
    m_full_ind = fit_logit(X_all, y_all)
    m_full_re = fit_random_intercept_logit(X_all, y_all, c_all, n_quad=21)

    rec_groups = sorted(df_true["rec_group"].unique())
    fold_models: dict[str, tuple[dict, dict]] = {}
    for rg in rec_groups:
        tr_m = df_true["rec_group"].to_numpy() != rg
        _, c_tr = np.unique(df_true["clip_id"].to_numpy()[tr_m], return_inverse=True)
        fold_models[rg] = (
            fit_logit(X_all[tr_m], y_all[tr_m]),
            fit_random_intercept_logit(X_all[tr_m], y_all[tr_m], c_tr, n_quad=21),
        )

    # -------------------------------------------------------------------------
    # A. Evaluate Real Data (39 true clips, 360 time decoys, 80 place decoys)
    # -------------------------------------------------------------------------
    def score_group_table(df_in: pd.DataFrame, id_col: str, max_km: float = 5.0) -> pd.DataFrame:
        sub = df_in[df_in["slant_km"] <= max_km]
        recs = []
        for gid, g in sub.groupby(id_col, sort=False):
            rg = g["rec_group"].iloc[0]
            ml, mr = fold_models.get(rg, (m_full_ind, m_full_re))
            Xg = _make_X(g)
            yg = g["heard"].to_numpy(dtype=float)
            recs.append(dict(
                id=gid, n=len(g), k=int(yg.sum()),
                llr_re=clip_llr_re(Xg, yg, mr["beta"], mr["sigma_u"], q=Q_NULL),
                llr_ind=clip_llr_indep(Xg, yg, ml["beta"], q=Q_NULL),
                llr_q01=clip_llr_indep(Xg, yg, ml["beta"], q=0.01),
            ))
        return pd.DataFrame(recs)

    T_20 = math.log(20.0)   # ~2.996 (20:1 odds)
    T_100 = math.log(100.0) # ~4.605 (100:1 odds)

    for max_km, tag in [(5.0, "ALL PASSES (<= 5 km)"), (2.5, "CLOSE PASSES FILTER (<= 2.5 km)")]:
        print(f"\n================ REAL-DATA DECISION EVALUATION: {tag} ================")
        t_res = score_group_table(df_true, "clip_id", max_km=max_km)
        td_res = score_group_table(ddf[ddf["decoy_kind"] == "time"], "decoy_id", max_km=max_km)

        for T_lbl, T_val in [("20:1 (T=3.0)", T_20), ("100:1 (T=4.6)", T_100)]:
            print(f"\n  Threshold {T_lbl} — Out-of-Fold Random-Intercept LLR (q = {Q_NULL:.4f}):")
            print(f"    {'Dataset':<22} | {'Clips':>5} | {'Med LLR':>8} | {'SUPPORT':>8} | {'INCONC':>8} | {'CONTRADICT':>10}")
            print("    " + "-" * 74)
            for lbl, rdf in [("True clips (all)", t_res), ("True clips (n>=10)", t_res[t_res["n"] >= 10]), ("Wrong-time decoys", td_res)]:
                s, inc, c = summarize_decisions(rdf["llr_re"].to_numpy(), T_val)
                print(f"    {lbl:<22} | {len(rdf):5d} | {rdf['llr_re'].median():+8.2f} | {s:7.1f}% | {inc:7.1f}% | {c:9.1f}%")
            for r_km in (0.5, 1.0, 2.0, 5.0):
                p_sub = ddf[(ddf["decoy_kind"] == "place") & (np.isclose(ddf["offset_km"], r_km))]
                pr = score_group_table(p_sub, "decoy_id", max_km=max_km)
                s, inc, c = summarize_decisions(pr["llr_re"].to_numpy(), T_val)
                print(f"    {f'Place decoy ({r_km:.1f} km)':<22} | {len(pr):5d} | {pr['llr_re'].median():+8.2f} | {s:7.1f}% | {inc:7.1f}% | {c:9.1f}%")

        if max_km == 5.0:
            # Show comparison vs naive q=0.01 on wrong-time decoys & vs naive indep on true clips
            s_q01, _, _ = summarize_decisions(td_res["llr_q01"].to_numpy(), T_100)
            s_q62, _, c_q62 = summarize_decisions(td_res["llr_re"].to_numpy(), T_100)
            _, _, fc_ind = summarize_decisions(t_res["llr_ind"].to_numpy(), T_100)
            _, _, fc_re = summarize_decisions(t_res["llr_re"].to_numpy(), T_100)
            print(f"\n  Calibration Check at 100:1 (T=4.6):")
            print(f"    Wrong-time False Support : naive q=0.01 -> {s_q01:.1f}%  vs  calibrated RE (q={Q_NULL:.4f}) -> {s_q62:.1f}% (Contradicted: {c_q62:.1f}%)")
            print(f"    True-clip False Contradict: naive indep -> {fc_ind:.1f}%  vs  Random-Intercept RE -> {fc_re:.1f}%")
            t_res_main, td_res_main = t_res, td_res

    # -------------------------------------------------------------------------
    # B. Monte Carlo Power & Minimum Recording Length Simulation
    # -------------------------------------------------------------------------
    n_grid = [2, 4, 6, 8, 10, 15, 20, 30, 40, 60]
    pw = run_power_simulation(X_all, m_full_re["beta"], m_full_re["sigma_u"], m_full_ind["beta"], n_grid, [T_20, T_100], n_sim=4000)

    print("\n================ MONTE CARLO POWER CURVES (4,000 clips / n) ================")
    for T_lbl, T_val in [("20:1 (T=3.0)", T_20), ("100:1 (T=4.6)", T_100)]:
        sub = pw[np.isclose(pw["T"], T_val)]
        print(f"\n  Threshold {T_lbl} — True H1 (sigma_u={m_full_re['sigma_u']:.2f}) vs Fake H0 (q={Q_NULL:.4f}):")
        print(f"    {'n passes':>8} | {'RE: P(Sup|H1)':>13} | {'RE: P(FCon|H1)':>14} | {'RE: P(Con|H0)':>13} | {'RE: P(FSup|H0)':>14} | {'Ind: P(FCon|H1)':>15}")
        print("    " + "-" * 90)
        for _, r in sub.iterrows():
            print(f"    {int(r['n']):8d} | {r['h1_sup_re']:12.1f}% | {r['h1_fcon_re']:13.2f}% | {r['h0_con_re']:12.1f}% | {r['h0_fsup_re']:13.2f}% | {r['h1_fcon_ind']:14.2f}%")

    # -------------------------------------------------------------------------
    # C. Generate 2 Clean Page-Width Figures for Report Part 2
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.2,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 4 (7.6 x 3.2 in): Power curves (H1 Support & H0 Contradict) + False-Contradict comparison (Indep vs RE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    p100 = pw[np.isclose(pw["T"], T_100)]
    p20 = pw[np.isclose(pw["T"], T_20)]
    ax1.plot(p100["n"], p100["h1_sup_re"], "o-", color="#1b9e77", lw=2.0, ms=4.5, label="Support True (100:1)")
    ax1.plot(p100["n"], p100["h0_con_re"], "s-", color="#c0392b", lw=2.0, ms=4.5, label="Contradict Fake (100:1)")
    ax1.plot(p20["n"], p20["h1_sup_re"], "o--", color="#1b9e77", lw=1.4, ms=3.5, alpha=0.65, label="Support True (20:1)")
    ax1.plot(p20["n"], p20["h0_con_re"], "s--", color="#c0392b", lw=1.4, ms=3.5, alpha=0.65, label="Contradict Fake (20:1)")
    ax1.axhline(80, color="gray", ls=":", lw=1.0)
    ax1.set_xlabel("Aircraft Passes per Clip (n)")
    ax1.set_ylabel("Decision Power (%)")
    ax1.set_ylim(0, 103)
    ax1.set_title("Verification Power vs. Number of Passes")
    ax1.legend(frameon=False, loc="lower right")
    ax1.grid(True, alpha=0.25)

    # Panel 2: False-contradict rate on true clips: Naive Independent LLR vs Random-Intercept LLR
    ax2.plot(p100["n"], p100["h1_fcon_ind"], "o--", color="#d95f02", lw=2.0, ms=4.5, label="Naive Indep LLR (100:1)")
    ax2.plot(p100["n"], p100["h1_fcon_re"], "s-", color="#2b6cb0", lw=2.2, ms=4.5, label="Random-Intercept LLR (100:1)")
    ax2.plot(p20["n"], p20["h1_fcon_ind"], "o:", color="#d95f02", lw=1.4, ms=3.5, alpha=0.65, label="Naive Indep LLR (20:1)")
    ax2.plot(p20["n"], p20["h1_fcon_re"], "s:", color="#2b6cb0", lw=1.4, ms=3.5, alpha=0.65, label="Random-Intercept LLR (20:1)")
    ax2.set_xlabel("Aircraft Passes per Clip (n)")
    ax2.set_ylabel("False-Contradict Rate on True Clips (%)")
    ax2.set_ylim(0, max(5.0, float(p20["h1_fcon_ind"].max()) * 1.15))
    ax2.set_title("Why Clip Correlation Protects True Clips")
    ax2.legend(frameon=False, loc="upper left")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGS_DIR / "fig4_power_curves.png", dpi=220)
    plt.close(fig)

    # Figure 5 (7.8 x 3.3 in): Real-data stacked Support / Inconclusive / Contradict bars (100:1) for <=5 km vs <=2.5 km
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.3))
    for ax, max_km, title in [(ax1, 5.0, "Real Clips at 100:1 (All Passes ≤ 5 km)"), (ax2, 2.5, "Real Clips at 100:1 (Close Filter ≤ 2.5 km)")]:
        tr_r = score_group_table(df_true, "clip_id", max_km=max_km)
        td_r = score_group_table(ddf[ddf["decoy_kind"] == "time"], "decoy_id", max_km=max_km)
        cats = [("True\n(n≥10)", tr_r[tr_r["n"] >= 10])]
        for r_km in (0.5, 1.0, 2.0, 5.0):
            ps = ddf[(ddf["decoy_kind"] == "place") & (np.isclose(ddf["offset_km"], r_km))]
            cats.append((f"{r_km:.1f} km", score_group_table(ps, "decoy_id", max_km=max_km)))
        cats.append(("Wrong\nTime", td_r))

        lbls = [c[0] for c in cats]
        sups, incs, cons = [], [], []
        for _, rdf in cats:
            s, inc, c = summarize_decisions(rdf["llr_re"].to_numpy(), T_100)
            sups.append(s); incs.append(inc); cons.append(c)
        xp = np.arange(len(lbls))
        ax.bar(xp, sups, width=0.6, color="#1b9e77", label="Support")
        ax.bar(xp, incs, width=0.6, bottom=sups, color="#cccccc", label="Inconclusive")
        ax.bar(xp, cons, width=0.6, bottom=np.array(sups) + np.array(incs), color="#c0392b", label="Contradict")
        ax.set_xticks(xp)
        ax.set_xticklabels(lbls, fontsize=8.5)
        ax.set_ylabel("Share of Clips (%)")
        ax.set_ylim(0, 105)
        ax.set_title(title)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2.0)
    fig.savefig(FIGS_DIR / "fig5_decision_eval.png", dpi=220)
    plt.close(fig)

    print(f"\nSaved figures -> {FIGS_DIR / 'fig4_power_curves.png'} & {FIGS_DIR / 'fig5_decision_eval.png'}")
    print(f"Total runtime: {time.perf_counter()-t0:.1f} s")


if __name__ == "__main__":
    main()
