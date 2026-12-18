"""Newsroom Decision Simulation (10,000 claims) + 200-Site US CONUS NBD Recording-Length Bridge.

Combines:
  1. Part 1 & Part 2 calibrated Random-Intercept model (sigma_u = 0.429, q = 0.0739 scorable null rate)
  2. Explicit newsroom decision costs (C_FS = 20 for publishing a fake, C_FC = 10 for killing a real clip,
     C_E = 1 for escalating to 30-min human analyst review; Escalate Everything = 1.00 cost/claim)
  3. 200-site US CONUS NBD flight-count distribution (`out/fresh_report_models.json`: r = 0.407, alpha = 0.180
     per 30 min) integrated against our exact calibrated 100:1 / 20:1 power curves to compute recording
     length in minutes for a typical US location vs busy urban / suburban sites!

Caches exact JSON summary to `out/newsroom_nbd_summary.json`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logsumexp

from .bench import OUT_DIR
from .decision_layer import Q_NULL, _make_X, run_power_simulation
from .fit_detection_models import fit_logit, fit_random_intercept_logit
from .refit_unlocked import UNLOCKED_CSV

OUT_JSON = OUT_DIR / "newsroom_nbd_summary.json"


def run_all(
    n_claims: int = 10000,
    fake_share: float = 0.30,
    hrs_per_review: float = 0.50,
    c_fs: float = 20.0,
    c_fc: float = 10.0,
    c_e: float = 1.0,
    seed: int = 2026,
) -> dict:
    t0 = time.perf_counter()
    df = pd.read_csv(UNLOCKED_CSV)
    X_all = _make_X(df)
    y_all = df["heard"].to_numpy(dtype=float)
    _, c_all = np.unique(df["clip_id"].to_numpy(), return_inverse=True)
    m_ind = fit_logit(X_all, y_all)
    m_re = fit_random_intercept_logit(X_all, y_all, c_all, n_quad=21)

    clip_sizes_all = df.groupby("clip_id").size().to_numpy()
    clip_sizes_1hr = clip_sizes_all[clip_sizes_all >= 10]

    gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
    z_n = math.sqrt(2.0) * gh_x
    log_w = np.log(gh_w / math.sqrt(math.pi))
    eta_re_pool = X_all @ m_re["beta"]
    eta_ind_pool = X_all @ m_ind["beta"]

    T_100 = math.log(100.0)
    T_20 = math.log(20.0)

    # -------------------------------------------------------------------------
    # 1. 10,000-claim Newsroom Triage Simulation (reported per 1,000 claims)
    # -------------------------------------------------------------------------
    newsroom_out = {}
    for key, scen_lbl, size_pool in [
        ("1hr", f"1-hour monitoring clips (n>=10, mean n={clip_sizes_1hr.mean():.1f})", clip_sizes_1hr),
        ("mixed", f"Mixed clip lengths (all {len(clip_sizes_all)} clips, mean n={clip_sizes_all.mean():.1f})", clip_sizes_all),
    ]:
        rng = np.random.default_rng(seed)
        is_fake = rng.random(n_claims) < fake_share
        ns = rng.choice(size_pool, size=n_claims, replace=True)
        llr_naive = np.zeros(n_claims)
        llr_re = np.zeros(n_claims)

        for i in range(n_claims):
            n = int(ns[i])
            idx = rng.integers(0, len(X_all), size=n)
            er, ei = eta_re_pool[idx], eta_ind_pool[idx]
            if is_fake[i]:
                yi = (rng.random(n) < Q_NULL).astype(float)
            else:
                u_j = float(rng.normal(0.0, m_re["sigma_u"]))
                yi = (rng.random(n) < expit(np.clip(er + u_j, -30.0, 30.0))).astype(float)

            ll1_ind = float(np.sum(yi * ei - np.log1p(np.exp(np.clip(ei, -30.0, 30.0)))))
            ll0_q01 = float(np.sum(yi * math.log(0.01) + (1.0 - yi) * math.log(0.99)))
            llr_naive[i] = ll1_ind - ll0_q01

            z_mat = np.clip(er[:, None] + m_re["sigma_u"] * z_n[None, :], -30.0, 30.0)
            ll1_re = float(logsumexp(log_w + np.sum(yi[:, None] * z_mat - np.log1p(np.exp(z_mat)), axis=0)))
            ll0_cal = float(np.sum(yi * math.log(Q_NULL) + (1.0 - yi) * math.log(1.0 - Q_NULL)))
            llr_re[i] = ll1_re - ll0_cal

        print(f"\n=== NEWSROOM TRIAGE ({n_claims:,} simulated claims, reported per 1,000 | q={Q_NULL:.4f}) ===")
        print(f"    Scenario: {scen_lbl} | Fake share = {100*fake_share:.0f}% | Costs: FS={c_fs:.0f}, FC={c_fc:.0f}, Esc={c_e:.0f}")
        print(f"    {'Policy':<34} | {'Auto':>6} | {'Hrs/1k':>6} | {'FS/1k':>6} | {'FC/1k':>6} | {'Cost/clm':>8}")
        print("    " + "-" * 82)
        pi_true = 1.0 - fake_share
        t_sup_bayes = math.log((c_fs / c_e - 1.0) * (1.0 - pi_true) / pi_true)
        t_con_bayes = -math.log((c_fc / c_e - 1.0) * pi_true / (1.0 - pi_true))
        rows = []
        for pname, dec in [
            ("1. Escalate everything", np.zeros(n_claims, dtype=int)),
            ("2a. Naive (Indep, q=0.01, Bayes)", np.where(llr_naive >= t_sup_bayes, 1, np.where(llr_naive <= t_con_bayes, -1, 0))),
            ("2. Naive (Indep, q=0.01, 100:1)", np.where(llr_naive >= T_100, 1, np.where(llr_naive <= -T_100, -1, 0))),
            ("3. Ours (RE, q=0.074, Bayes)", np.where(llr_re >= t_sup_bayes, 1, np.where(llr_re <= t_con_bayes, -1, 0))),
            ("3a. Ours (RE, q=0.074, 100:1)", np.where(llr_re >= T_100, 1, np.where(llr_re <= -T_100, -1, 0))),
            ("3b. Ours (RE, q=0.074, 20:1)", np.where(llr_re >= T_20, 1, np.where(llr_re <= -T_20, -1, 0))),
            ("4. Oracle (perfect)", np.where(is_fake, -1, 1)),
        ]:
            esc_r = float(np.mean(dec == 0))
            auto_r = 1.0 - esc_r
            fs_r = float(np.mean((dec == 1) & is_fake))
            fc_r = float(np.mean((dec == -1) & (~is_fake)))
            cost = c_e * esc_r + c_fs * fs_r + c_fc * fc_r
            hrs_1k = 1000.0 * esc_r * hrs_per_review
            rec = dict(
                policy=pname, auto_pct=round(100 * auto_r, 1), hrs_per_1k=round(hrs_1k, 1),
                fs_per_1k=round(1000 * fs_r, 1), fc_per_1k=round(1000 * fc_r, 1),
                cost_per_claim=round(cost, 3),
            )
            rows.append(rec)
            print(f"    {pname:<34} | {rec['auto_pct']:5.1f}% | {rec['hrs_per_1k']:6.1f} | {rec['fs_per_1k']:6.1f} | {rec['fc_per_1k']:6.1f} | {rec['cost_per_claim']:8.3f}")
        newsroom_out[key] = rows

    # -------------------------------------------------------------------------
    # 2. 200-Site US CONUS NBD Recording-Length Bridge (Lecture 5 -> Part 2!)
    # -------------------------------------------------------------------------
    fm = json.loads((OUT_DIR / "fresh_report_models.json").read_text())
    r_nbd = float(fm["counts"]["nbd"]["r"])
    a_nbd = float(fm["counts"]["nbd"]["alpha"])
    # Simulate dense power grid n = 0..80 for smooth interpolation
    n_grid = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80]
    pw_df = run_power_simulation(X_all, m_re["beta"], m_re["sigma_u"], m_ind["beta"], n_grid, [T_20, T_100], n_sim=3000, seed=7)

    ns_full = np.arange(0, 601)
    def interp_power(T_val: float, col: str) -> np.ndarray:
        sub = pw_df[np.isclose(pw_df["T"], T_val)]
        xs = np.concatenate([[0], sub["n"].to_numpy()])
        ys = np.concatenate([[0.0], sub[col].to_numpy() / 100.0])
        return np.interp(ns_full, xs, ys)

    p_sup_100 = interp_power(T_100, "h1_sup_re")
    p_con_100 = interp_power(T_100, "h0_con_re")
    p_sup_20 = interp_power(T_20, "h1_sup_re")

    mins = np.arange(1, 241)
    # Typical US place: N(L) ~ NBD(r, alpha * 30 / L)
    # Busy NYC (~45 passes/hr = 0.75/min), Suburban Winter Park (~20 passes/hr = 0.333/min)
    nbd_sup_100, nbd_con_100, nbd_sup_20, nbd_zero = [], [], [], []
    nyc_sup_100, wp_sup_100 = [], []
    for L in mins:
        a_L = a_nbd * 30.0 / L
        pmf_nbd = stats.nbinom.pmf(ns_full, r_nbd, a_L / (a_L + 1.0))
        nbd_sup_100.append(float(pmf_nbd @ p_sup_100))
        nbd_con_100.append(float(pmf_nbd @ p_con_100))
        nbd_sup_20.append(float(pmf_nbd @ p_sup_20))
        nbd_zero.append(float(pmf_nbd[0]))
        nyc_sup_100.append(float(stats.poisson.pmf(ns_full, (45.0 / 60.0) * L) @ p_sup_100))
        wp_sup_100.append(float(stats.poisson.pmf(ns_full, (20.0 / 60.0) * L) @ p_sup_100))

    def first_min(arr: list[float], thr: float) -> int | None:
        a = np.asarray(arr)
        hits = np.flatnonzero(a >= thr)
        return int(mins[hits[0]]) if len(hits) else None

    rec_len_out = {
        "nbd_r": round(r_nbd, 4),
        "nbd_alpha_30m": round(a_nbd, 4),
        "nyc_45hr_sup100_50pct_min": first_min(nyc_sup_100, 0.5),
        "nyc_45hr_sup100_80pct_min": first_min(nyc_sup_100, 0.8),
        "suburb_20hr_sup100_50pct_min": first_min(wp_sup_100, 0.5),
        "suburb_20hr_sup100_80pct_min": first_min(wp_sup_100, 0.8),
        "us_nbd_sup100_at_min": {str(L): round(100 * nbd_sup_100[L - 1], 1) for L in (15, 30, 60, 120, 240)},
        "us_nbd_sup20_at_min": {str(L): round(100 * nbd_sup_20[L - 1], 1) for L in (15, 30, 60, 120, 240)},
        "us_nbd_zero_flyby_pct": {str(L): round(100 * nbd_zero[L - 1], 1) for L in (15, 30, 60, 120, 240)},
        "minutes": mins.tolist(),
        "nyc_sup100_curve": [round(100 * v, 2) for v in nyc_sup_100],
        "suburb_sup100_curve": [round(100 * v, 2) for v in wp_sup_100],
        "us_nbd_sup100_curve": [round(100 * v, 2) for v in nbd_sup_100],
        "us_nbd_sup20_curve": [round(100 * v, 2) for v in nbd_sup_20],
    }
    print("\n=== 200-SITE US CONUS NBD RECORDING-LENGTH BRIDGE (100:1 Support Power) ===")
    print(f"  Busy urban (45/hr) : 50% at {rec_len_out['nyc_45hr_sup100_50pct_min']} min | 80% at {rec_len_out['nyc_45hr_sup100_80pct_min']} min")
    print(f"  Suburban (20/hr)   : 50% at {rec_len_out['suburb_20hr_sup100_50pct_min']} min | 80% at {rec_len_out['suburb_20hr_sup100_80pct_min']} min")
    print(f"  Typical US (NBD)   : 100:1 Support = {rec_len_out['us_nbd_sup100_at_min']} | 20:1 = {rec_len_out['us_nbd_sup20_at_min']}")
    print(f"  Typical US P(N=0)  : {rec_len_out['us_nbd_zero_flyby_pct']}")

    out = {"q_null": Q_NULL, "newsroom": newsroom_out, "record_length": rec_len_out}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON} in {time.perf_counter()-t0:.1f} s")
    return out


if __name__ == "__main__":
    run_all()
