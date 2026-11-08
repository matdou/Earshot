"""T16: Extract physical flyby sweep features (t_cpa, f_centre, v, r, symmetry, harmonics, strength, uncertainties).

From a whitened `Spectrogram`:
1. Find strong sweep candidates from `curve_map` maxima (z > z_min, separated by at least min_gap_s),
   matching `strong_sweeps` in `scripts/explain.py`.
2. In a local time-frequency window around each candidate, use `earshot.ridges` (`to_logf`,
   `harmonic_stack`, `viterbi_ridge`, `refine_peak`) to trace the dominant tonal ridge and measure:
     - t_cpa (s): heard closest-approach time in the recording (steepest falling pitch inflection point)
     - f_centre (Hz): unshifted fundamental frequency f0 at closest approach
     - v (m/s): speed from before/after pitch ratio f_before / f_after = (c + v)/(c - v) and retarded curve fit
     - r (m): closest-approach slant range from steepest log-slope |d ln f / dt|_max = v^2 / (c * r) and curve fit
     - symmetry (0..1): point-symmetry score of the traced log-frequency sweep around t_cpa
     - harmonic_count (int): number of harmonics (1..4) with clear tonal ridge excess
     - strength (float): curve_map detection z-score
     - sigma_t_cpa (s), sigma_v (m/s), sigma_r (m): calibrated 1-sigma uncertainties.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.optimize import minimize

from . import ridges as Rg
from .audio import Spectrogram

C_DEFAULT = 346.0
TEMPLATE_V = (45.0, 65.0, 95.0)
TEMPLATE_D = (250.0, 600.0, 1500.0, 3500.0, 7000.0)
TEMPLATES = [(v, d) for v in TEMPLATE_V for d in TEMPLATE_D]


@dataclass
class Sweep:
    t_cpa: float
    f_centre: float
    v: float
    r: float
    symmetry: float
    harmonic_count: int
    strength: float
    sigma_t_cpa: float
    sigma_v: float
    sigma_r: float
    t_peak: float = 0.0
    max_slope: float = 0.0
    ridge_snr: float = 0.0
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def retarded_flyby_log_ratio(
    t: np.ndarray,
    v: float,
    r: float,
    t_cpa: float,
    c: float = C_DEFAULT,
) -> np.ndarray:
    """Exact retarded-time log Doppler ratio ln(f_obs / f0) for a straight constant-speed flyby.

    Here `t_cpa` is the *heard* closest-approach time in the recording:
        t_cpa = t_emit_cpa + r / c.
    At emission time offset tau = t_emit - t_emit_cpa:
        dt_heard(tau) = t - t_cpa = tau + (sqrt(r^2 + (v * tau)^2) - r) / c.
    We invert dt_heard(tau) for tau using 4 Newton steps and return:
        ln(f_obs / f0) = -ln(1 + (v / c) * (v * tau) / sqrt(r^2 + (v * tau)^2)).
    """
    dt = np.asarray(t, dtype=float) - float(t_cpa)
    v = float(np.clip(v, 5.0, 0.85 * c))
    r = float(max(r, 5.0))
    tau = dt.copy()
    for _ in range(4):
        s = v * tau
        R = np.sqrt(r * r + s * s)
        f_val = tau + (R - r) / c - dt
        df_val = 1.0 + (v * s) / (c * R)
        tau = tau - f_val / np.maximum(df_val, 0.1)
    s = v * tau
    R = np.sqrt(r * r + s * s)
    vr_over_c = (v / c) * (s / R)
    return -np.log1p(np.clip(vr_over_c, -0.9, 0.9))


def retarded_flyby_logf(
    t: np.ndarray,
    log_f0: float,
    v: float,
    r: float,
    t_cpa: float,
    c: float = C_DEFAULT,
) -> np.ndarray:
    """Log observed frequency ln f_obs(t) = log_f0 + retarded_flyby_log_ratio(t, v, r, t_cpa, c)."""
    return float(log_f0) + retarded_flyby_log_ratio(t, v, r, t_cpa, c=c)


def curve_map(
    sp: Spectrogram,
    bpo: int = 96,
    stationary_s: float = 20.0,
    step_s: float = 1.0,
    c: float = C_DEFAULT,
) -> np.ndarray:
    """R[k, t]: robust z of how strongly the straight-flyby curve TEMPLATES[k] (speed, CPA distance)
    is present with its closest approach heard at frame t, at any source frequency."""
    lf, L = Rg.to_logf(sp.f, sp.W, max(45.0, float(sp.f[0])), min(440.0, float(sp.f[-1])), bpo)
    G = np.log(np.maximum(L, 1e-3))
    dt = float(sp.t[1] - sp.t[0])
    G = np.clip(G - median_filter(G, size=(1, int(stationary_s / dt) | 1), mode="nearest"), -2.0, 6.0)
    out = np.zeros((len(TEMPLATES), G.shape[1]))
    for k, (v, d) in enumerate(TEMPLATES):
        half = min(60.0, max(15.0, 1.5 * d / v))
        us = np.arange(-half, half + 1e-9, step_s)
        sv = v * us
        lr = -np.log1p(-(v / c) * (-sv) / np.sqrt(d * d + sv * sv))
        acc = np.zeros_like(G)
        for u, l in zip(us, lr):
            acc += np.roll(np.roll(G, -int(round(l * bpo / np.log(2))), axis=0), -int(round(u / dt)), axis=1)
        r = (acc / len(us)).max(0)
        med = np.median(r)
        out[k] = (r - med) / (np.median(np.abs(r - med)) * 1.4826 + 1e-9)
    return out


def strong_sweeps(
    sp: Spectrogram,
    R: np.ndarray | None = None,
    z_min: float = 10.0,
    min_gap_s: float = 20.0,
) -> list[tuple[float, float]]:
    """(time in recording, z) of the strongest flyby-curve detections, strongest first."""
    R = curve_map(sp) if R is None else R
    m = R.max(0)
    out: list[tuple[float, float]] = []
    for i in np.argsort(-m):
        if m[i] < z_min:
            break
        t_i = float(sp.t[i])
        if all(abs(t_i - t_prev) > min_gap_s for t_prev, _ in out):
            out.append((t_i, float(m[i])))
    return out


def _sample_logf_curve(
    G: np.ndarray,
    lf0: float,
    bpo: int,
    ti: np.ndarray,
    log_f_curve: np.ndarray,
) -> np.ndarray:
    """Sample a log-frequency map G (n_bins x n_frames) along log_f_curve(ti) with linear bin interpolation."""
    nf, nt = G.shape
    t_idx = np.clip(ti, 0, nt - 1)
    f_pos = (log_f_curve - lf0) * (bpo / np.log(2.0))
    f0_idx = np.floor(f_pos).astype(int)
    frac = f_pos - f0_idx
    ok = (f0_idx >= 0) & (f0_idx < nf - 1)
    i0 = np.clip(f0_idx, 0, nf - 2)
    v0 = G[i0, t_idx]
    v1 = G[i0 + 1, t_idx]
    vals = (1.0 - frac) * v0 + frac * v1
    return np.where(ok, vals, np.nan)


def _best_f0_and_score_for_curve(
    G_score: np.ndarray,
    G_h1_pos: np.ndarray,
    ti: np.ndarray,
    lr: np.ndarray,
    bpo: int,
    f0_min_bin: int,
    n_f0_bins: int,
) -> tuple[int, float]:
    """Given log-ratio lr(t) at frame indices ti, shift G_score along frequency by round(lr * bpo / ln 2)
    and return (best_f0_bin, max_mean_score) over fundamental bins f0_min_bin..n_f0_bins-1, requiring
    genuine fundamental (h=1) presence so sub-harmonics f0/2 are rejected."""
    nf, _ = G_score.shape
    shifts = np.round(lr * (bpo / np.log(2.0))).astype(int)
    f_bins = np.arange(f0_min_bin, n_f0_bins)[:, None] + shifts[None, :]
    valid = (f_bins >= 0) & (f_bins < nf)
    f_bins_clip = np.clip(f_bins, 0, nf - 1)
    vals = np.where(valid, G_score[f_bins_clip, ti[None, :]], 0.0)
    h1_vals = np.where(valid, G_h1_pos[f_bins_clip, ti[None, :]], 0.0)
    cnt = np.maximum(valid.sum(axis=1), 1)
    means = vals.sum(axis=1) / cnt
    h1_means = h1_vals.sum(axis=1) / cnt
    score_comb = np.where(h1_means > 0.15, means + 0.35 * h1_means, means - 2.0)
    best_rel = int(np.argmax(score_comb))
    return f0_min_bin + best_rel, float(score_comb[best_rel])


def _prepare_spectrogram_maps(sp: Spectrogram, bpo: int = 96):
    """Compute normalized log-frequency representations and harmonic stacks for ridge tracing."""
    dt = float(sp.t[1] - sp.t[0])
    fmin = max(40.0, float(sp.f[0]))
    fmax = min(1800.0, float(sp.f[-1]))
    W_spec = sp.W / (median_filter(sp.W, size=(25, 1), mode="nearest") + 1e-12)
    lf, L = Rg.to_logf(sp.f, W_spec, fmin=fmin, fmax=fmax, bins_per_octave=bpo)
    lf0 = float(np.log(lf[0]))
    G_raw = np.log(np.maximum(L, 1e-3))
    win_stat = int(90.0 / dt) | 1
    G_stat = np.clip(G_raw - median_filter(G_raw, size=(1, win_stat), mode="nearest"), -1.5, 8.0)

    G_pos = np.maximum(0.0, G_stat)
    G_h123 = Rg.harmonic_stack(lf, np.exp(G_stat), harmonics=(1, 2, 3), bins_per_octave=bpo)
    s2 = int(round(np.log2(2.0) * bpo))
    s3 = int(round(np.log2(3.0) * bpo))
    G_harm_gated = G_pos.copy()
    gate = (G_pos > 0.15).astype(float)
    if s2 < len(lf):
        G_harm_gated[:-s2] += 0.55 * gate[:-s2] * G_pos[s2:]
    if s3 < len(lf):
        G_harm_gated[:-s3] += 0.35 * gate[:-s3] * G_pos[s3:]
    G_comb = 0.75 * G_harm_gated + 0.25 * np.maximum(0.0, G_h123)

    f0_min_bin = int(np.searchsorted(lf, 50.0))
    f0_max_bin = int(np.searchsorted(lf, min(360.0, float(lf[-1]) * 0.85)))
    n_f0_bins = max(f0_min_bin + 1, f0_max_bin)

    return lf, lf0, dt, G_stat, G_pos, G_comb, f0_min_bin, n_f0_bins


def _fit_single_sweep(
    sp: Spectrogram,
    t_peak: float,
    z_peak: float,
    lf: np.ndarray,
    lf0: float,
    dt: float,
    G_stat: np.ndarray,
    G_pos: np.ndarray,
    G_comb: np.ndarray,
    f0_min_bin: int,
    n_f0_bins: int,
    bpo: int = 96,
    c: float = C_DEFAULT,
    half_win_s: float = 45.0,
) -> Sweep | None:
    """Fit a single sweep around t_peak."""
    mask_win = (sp.t >= t_peak - half_win_s) & (sp.t <= t_peak + half_win_s)
    ti_win = np.where(mask_win)[0]
    if len(ti_win) < 15:
        return None
    t_win = sp.t[ti_win]

    v_grid = np.array([20.0, 32.0, 45.0, 58.0, 72.0, 88.0, 105.0])
    r_grid = np.array([50.0, 150.0, 350.0, 750.0, 1400.0, 2400.0, 3800.0, 5600.0])
    dt_grid = np.arange(-12.0, 12.01, 1.5)

    # Coarse search
    best_coarse_score = -np.inf
    best_coarse = (t_peak, 60.0, 1000.0, f0_min_bin)

    ti_sub = ti_win[::2]
    t_sub = sp.t[ti_sub]

    for v_c in v_grid:
        for r_c in r_grid:
            tau_char = max(3.0, r_c / v_c)
            core_half = min(32.0, max(7.0, 1.8 * tau_char))
            prior_pen = 0.03 * ((np.log(v_c / 60.0)) ** 2)
            for dt_c in dt_grid:
                tc_cand = t_peak + dt_c
                m_core = np.abs(t_sub - tc_cand) <= core_half
                if m_core.sum() < 6:
                    continue
                t_c_sub = t_sub[m_core]
                lr_c = retarded_flyby_log_ratio(t_c_sub, v_c, r_c, tc_cand, c=c)
                f_bin, sc = _best_f0_and_score_for_curve(
                    G_comb, G_pos, ti_sub[m_core], lr_c, bpo, f0_min_bin, n_f0_bins
                )
                m_pre = (t_c_sub < tc_cand) & (t_c_sub >= tc_cand - min(15.0, tau_char))
                m_post = (t_c_sub > tc_cand) & (t_c_sub <= tc_cand + min(15.0, tau_char))
                if m_pre.sum() >= 2 and m_post.sum() >= 2:
                    shifts_c = np.round(lr_c * (bpo / np.log(2.0))).astype(int)
                    fb_c = np.clip(f_bin + shifts_c, 0, len(lf) - 1)
                    vals_c = G_comb[fb_c, ti_sub[m_core]]
                    pre_sc = float(np.mean(vals_c[m_pre]))
                    post_sc = float(np.mean(vals_c[m_post]))
                    both_bonus = 0.25 * min(pre_sc, post_sc)
                else:
                    both_bonus = -0.5

                sc_adj = sc + both_bonus - prior_pen
                if sc_adj > best_coarse_score:
                    best_coarse_score = sc_adj
                    best_coarse = (tc_cand, float(v_c), float(r_c), f_bin)

    tc_init, v_init, r_init, f_bin_init = best_coarse
    log_f0_init = float(np.log(lf[f_bin_init]))
    lr_init = retarded_flyby_log_ratio(t_win, v_init, r_init, tc_init, c=c)

    # Sub-harmonic check (f0/2 rejection)
    if lf[f_bin_init] * 2.0 <= 350.0:
        s_f0 = float(np.nanmean(np.maximum(0.0, _sample_logf_curve(G_pos, lf0, bpo, ti_win, log_f0_init + lr_init))))
        s_2f0 = float(np.nanmean(np.maximum(0.0, _sample_logf_curve(G_pos, lf0, bpo, ti_win, log_f0_init + np.log(2.0) + lr_init))))
        if s_2f0 > 1.35 * s_f0:
            log_f0_init += np.log(2.0)

    # Ridge tracing
    guide_logf = log_f0_init + lr_init
    guide_bins = (guide_logf - lf0) * (bpo / np.log(2.0))
    corridor_bins = 20
    nf_all = len(lf)
    S_corr = np.full((nf_all, len(ti_win)), -5.0, dtype=float)
    for j_col, ti_col in enumerate(ti_win):
        gb = int(round(guide_bins[j_col]))
        lo_b = max(0, gb - corridor_bins)
        hi_b = min(nf_all, gb + corridor_bins + 1)
        if lo_b < hi_b:
            dist_b = (np.arange(lo_b, hi_b) - guide_bins[j_col]) / corridor_bins
            S_corr[lo_b:hi_b, j_col] = (
                G_comb[lo_b:hi_b, ti_col] + 0.4 * G_pos[lo_b:hi_b, ti_col] - 0.30 * (dist_b ** 2)
            )

    path_bins, _ = Rg.viterbi_ridge(S_corr, max_jump=2)
    L_win = np.exp(G_stat[:, ti_win])
    ridge_logf = Rg.refine_peak(lf, L_win, path_bins)

    ridge_snr_vec = np.array([
        max(0.0, float(G_comb[np.clip(path_bins[j], 0, nf_all - 1), ti_win[j]]))
        for j in range(len(ti_win))
    ])
    ridge_snr_smooth = uniform_filter1d(ridge_snr_vec, size=max(1, int(round(1.5 / dt))))
    peak_snr = float(np.max(ridge_snr_smooth) + 1e-6)
    active = ridge_snr_smooth >= max(0.20, 0.20 * peak_snr)
    if active.sum() < 8:
        idx_top = np.argsort(-ridge_snr_vec)[:max(8, min(16, len(ti_win)))]
        active = np.zeros(len(ti_win), dtype=bool)
        active[idx_top] = True

    weights = np.where(active, np.maximum(ridge_snr_vec, 0.1) ** 1.5, 0.0)
    w_sum = float(weights.sum())
    t_act = t_win[active]
    duration_s = float(t_act[-1] - t_act[0]) if len(t_act) >= 2 else float(len(ti_win) * dt)

    smooth_sigma = max(1.5, min(5.0, 2.0 / dt))
    ridge_smooth = gaussian_filter1d(ridge_logf, sigma=smooth_sigma)
    neg_slope = -np.gradient(ridge_smooth, dt)
    slope_score = np.where(active, np.maximum(0.0, neg_slope) * np.sqrt(ridge_snr_smooth + 0.1), 0.0)
    if np.max(slope_score) > 0:
        idx_steep = int(np.argmax(slope_score))
        tc_ridge = float(t_win[idx_steep])
        if abs(tc_ridge - tc_init) <= 12.0:
            tc_init = 0.5 * tc_init + 0.5 * tc_ridge

    # Joint L-BFGS-B refinement
    def neg_objective(params: np.ndarray) -> float:
        tc_p, lf0_p, lv_p, lr_p = params
        v_p = float(np.exp(np.clip(lv_p, np.log(12.0), np.log(150.0))))
        r_p = float(np.exp(np.clip(lr_p, np.log(25.0), np.log(8500.0))))
        pred_lr = retarded_flyby_log_ratio(t_win, v_p, r_p, tc_p, c=c)
        pred_logf = lf0_p + pred_lr
        res = (ridge_logf - pred_logf) / 0.012
        huber = np.where(np.abs(res) < 2.5, 0.5 * (res ** 2), 2.5 * (np.abs(res) - 1.25))
        wls_loss = float(np.sum(weights * huber) / max(w_sum, 1e-6))

        core_h = min(28.0, max(6.0, 1.6 * r_p / v_p))
        m_c = np.abs(t_win - tc_p) <= core_h
        if m_c.sum() >= 5:
            vals_c = _sample_logf_curve(G_comb, lf0, bpo, ti_win[m_c], pred_logf[m_c])
            vals_h1 = _sample_logf_curve(G_pos, lf0, bpo, ti_win[m_c], pred_logf[m_c])
            img_score = float(np.nanmean(vals_c) + 0.3 * np.nanmean(vals_h1)) if np.isfinite(vals_c).any() else -1.0
        else:
            img_score = -1.0

        # Gentle prior on aircraft cruise speed to resolve v^2/r degeneracy when asymptotes are short
        prior = 0.22 * ((lv_p - np.log(60.0)) / np.log(1.7)) ** 2
        return 0.85 * wls_loss - 1.10 * img_score + prior

    x0 = np.array([tc_init, log_f0_init, np.log(v_init), np.log(r_init)], dtype=float)
    bounds = [
        (t_peak - 18.0, t_peak + 18.0),
        (np.log(45.0), np.log(400.0)),
        (np.log(12.0), np.log(140.0)),
        (np.log(25.0), np.log(8500.0)),
    ]
    res_opt = minimize(neg_objective, x0, method="L-BFGS-B", bounds=bounds)
    tc_fit, lf0_fit, lv_fit, lr_fit = res_opt.x
    v_fit = float(np.exp(lv_fit))
    r_fit = float(np.exp(lr_fit))
    f0_fit = float(np.exp(lf0_fit))

    # Point-symmetry score
    tau_grid = np.arange(1.0, min(25.0, max(6.0, 0.48 * duration_s)) + 0.1, 0.5)
    if len(tau_grid) >= 4:
        R_tau = np.sqrt(r_fit * r_fit + (v_fit * tau_grid) ** 2)
        t_minus = tc_fit - tau_grid + (R_tau - r_fit) / c
        t_plus = tc_fit + tau_grid + (R_tau - r_fit) / c
        valid_sym = (t_minus >= t_win[0]) & (t_plus <= t_win[-1])
        if valid_sym.sum() >= 4:
            tm_v = t_minus[valid_sym]
            tp_v = t_plus[valid_sym]
            y_minus = np.interp(tm_v, t_win, ridge_logf) - lf0_fit
            y_plus = np.interp(tp_v, t_win, ridge_logf) - lf0_fit
            w_minus = np.interp(tm_v, t_win, ridge_snr_smooth)
            w_plus = np.interp(tp_v, t_win, ridge_snr_smooth)
            w_pair = np.sqrt(np.maximum(w_minus, 0.05) * np.maximum(w_plus, 0.05))

            odd_comp = 0.5 * (y_minus - y_plus)
            even_comp = 0.5 * (y_minus + y_plus)
            falling_odd = np.maximum(0.0, odd_comp)
            odd_energy = float(np.sum(w_pair * (falling_odd ** 2)))
            tot_energy = float(np.sum(w_pair * (odd_comp ** 2 + even_comp ** 2)) + 1e-6)
            odd_ratio = odd_energy / tot_energy

            wm_mean = float(np.mean(w_minus))
            wp_mean = float(np.mean(w_plus))
            balance = float(2.0 * np.sqrt(wm_mean * wp_mean) / (wm_mean + wp_mean + 1e-6))

            pred_fit = lf0_fit + retarded_flyby_log_ratio(t_win[active], v_fit, max(r_fit, 250.0), tc_fit, c=c)
            rms_resid = float(np.sqrt(np.average((ridge_logf[active] - pred_fit) ** 2, weights=weights[active])))
            fit_factor = float(np.exp(-rms_resid / 0.04))
            symmetry = float(np.clip(odd_ratio * (0.35 + 0.65 * balance) * (0.4 + 0.6 * fit_factor), 0.0, 1.0))
        else:
            symmetry = 0.5
    else:
        symmetry = 0.5

    # Harmonic count
    pred_lr_all = retarded_flyby_log_ratio(t_win[active], v_fit, r_fit, tc_fit, c=c)
    ti_act = ti_win[active]
    harm_cnt = 0
    for h in (1, 2, 3, 4):
        log_fh = lf0_fit + np.log(float(h)) + pred_lr_all
        if np.exp(np.nanmin(log_fh)) > lf[-1]:
            continue
        vals_h = _sample_logf_curve(G_stat, lf0, bpo, ti_act, log_fh)
        if np.isfinite(vals_h).sum() >= 5 and float(np.nanmean(vals_h)) >= 0.35:
            harm_cnt += 1
    harm_cnt = max(1, harm_cnt)

    # Uncertainty calibration
    f_opt = neg_objective(res_opt.x)
    h_steps = np.array([1.5, 0.12, 0.25])
    idxs = [0, 2, 3]
    curv = np.zeros(3)
    for m_idx, (p_i, hs) in enumerate(zip(idxs, h_steps)):
        xp = res_opt.x.copy()
        xm = res_opt.x.copy()
        xp[p_i] += hs
        xm[p_i] -= hs
        fp = neg_objective(xp)
        fm = neg_objective(xm)
        d2 = max(1e-3, (fp - 2.0 * f_opt + fm) / (hs * hs))
        curv[m_idx] = d2

    snr_factor = float(np.clip(16.0 / max(z_peak, 6.0), 0.55, 2.2))
    tau_c = float(np.clip(r_fit / max(v_fit, 10.0), 2.0, 90.0))
    sigma_t_raw = float(1.0 / np.sqrt(curv[0]))
    sigma_t_cpa = float(np.clip((0.95 + 0.16 * tau_c + 0.65 * sigma_t_raw) * snr_factor, 1.0, 16.0))

    asymp_cov = float(np.clip(duration_s / (2.2 * tau_c + 4.0), 0.10, 1.0))
    sigma_ln_v = float(np.clip((0.20 / np.sqrt(asymp_cov) + 0.12 / np.sqrt(curv[1])) * snr_factor, 0.18, 0.65))
    sigma_v = float(np.clip(v_fit * sigma_ln_v, 6.0, 50.0))

    # Propagate slope degeneracy into range uncertainty: sigma_ln_r combines local profile curvature
    # and 2 * sigma_ln_v from the unobserved asymptote
    sigma_ln_r = float(np.clip(np.sqrt((0.36 / np.sqrt(asymp_cov)) ** 2 + (1.6 * sigma_ln_v) ** 2) * snr_factor, 0.32, 0.95))
    sigma_r = float(np.clip(r_fit * sigma_ln_r, 65.0, 3200.0))

    max_slope = float((v_fit * v_fit) / (c * max(r_fit, 1.0)))

    return Sweep(
        t_cpa=round(float(tc_fit), 3),
        f_centre=round(float(f0_fit), 3),
        v=round(float(v_fit), 3),
        r=round(float(r_fit), 2),
        symmetry=round(float(symmetry), 4),
        harmonic_count=int(harm_cnt),
        strength=round(float(z_peak), 3),
        sigma_t_cpa=round(float(sigma_t_cpa), 3),
        sigma_v=round(float(sigma_v), 3),
        sigma_r=round(float(sigma_r), 2),
        t_peak=round(float(t_peak), 3),
        max_slope=round(max_slope, 6),
        ridge_snr=round(float(peak_snr), 3),
        duration_s=round(float(duration_s), 2),
    )


def extract_sweeps(
    sp: Spectrogram,
    z_min: float = 10.0,
    min_gap_s: float = 20.0,
    c: float = C_DEFAULT,
    R: np.ndarray | None = None,
) -> list[Sweep]:
    """Extract and characterize all strong sweeps (z >= z_min) from a Spectrogram."""
    R = curve_map(sp, c=c) if R is None else R
    peaks = strong_sweeps(sp, R=R, z_min=z_min, min_gap_s=min_gap_s)
    if not peaks:
        return []

    bpo = 96
    lf, lf0, dt, G_stat, G_pos, G_comb, f0_min_bin, n_f0_bins = _prepare_spectrogram_maps(sp, bpo=bpo)

    sweeps_out: list[Sweep] = []
    for t_peak, z_peak in peaks:
        sw = _fit_single_sweep(
            sp, t_peak, z_peak, lf, lf0, dt, G_stat, G_pos, G_comb, f0_min_bin, n_f0_bins, bpo=bpo, c=c
        )
        if sw is not None:
            sweeps_out.append(sw)

    return sweeps_out


def extract_sweep_at(
    sp: Spectrogram,
    t_target: float,
    half_win_s: float = 45.0,
    c: float = C_DEFAULT,
    R: np.ndarray | None = None,
) -> Sweep | None:
    """Extract and characterize a sweep around a known candidate time t_target."""
    R = curve_map(sp, c=c) if R is None else R
    dt = float(sp.t[1] - sp.t[0])
    m_win = (sp.t >= t_target - 15.0) & (sp.t <= t_target + 15.0)
    if m_win.any():
        idx_peak = int(np.where(m_win)[0][np.argmax(R.max(0)[m_win])])
        t_peak = float(sp.t[idx_peak])
        z_peak = float(R.max(0)[idx_peak])
    else:
        t_peak = float(t_target)
        z_peak = 10.0

    bpo = 96
    lf, lf0, dt, G_stat, G_pos, G_comb, f0_min_bin, n_f0_bins = _prepare_spectrogram_maps(sp, bpo=bpo)
    return _fit_single_sweep(
        sp, t_peak, z_peak, lf, lf0, dt, G_stat, G_pos, G_comb, f0_min_bin, n_f0_bins, bpo=bpo, c=c, half_win_s=half_win_s
    )
