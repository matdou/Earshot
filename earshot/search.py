"""Direct Doppler positioning with soft association, a clutter floor and missed-detection terms.

Score of a microphone hypothesis x (known recording time):
    S(x) = sum_i max(0, max_j LLR_ij(x)) + sum_{j audible at x, unmatched} log(1 - Pd)
LLR_ij compares "curve i is flight j heard at x" (Gaussian residuals after profiling a smooth
polynomial source tone of degree p) against "curve i is clutter" (residual spread sigma_c).
Coarse levels inflate the noise (tempering) so the true basin is wider than the grid step.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adsb import blade_pass_range

C_MODEL = 343.0


@dataclass
class SearchConfig:
    p: int = 2  # degree of the log-f0 polynomial profiled out per curve
    sigma_c: float = 0.03  # spread of an unrelated curve about a prediction (log f)
    r_max: float = 5000.0  # m, max slant range considered audible by the model
    r_pd: float = 2000.0  # m, flights passing closer than this are "expected to be heard"
    pd_model: float = 0.5
    levels: tuple = ((200.0, 0.02), (40.0, 0.004), (8.0, 0.0))  # (grid step m, tempering sigma)
    n_modes: int = 25
    mode_sep: float = 1500.0
    mic_z: float = 1.5
    min_cover: float = 0.9
    assoc_penalty: float = 0.0  # weight on log(#flights that could explain a curve at a cell): Occam factor
    c: float = C_MODEL  # sound speed (m/s), a recording-level nuisance
    wind: tuple = (0.0, 0.0)  # uniform horizontal wind (east, north) m/s, recording-level nuisance
    type_penalty: float = 0.0  # LLR penalty when the curve's tone is impossible for the flight's type
    type_tol: float = 0.15  # fractional tolerance on the type's blade-pass range
    rpm_tau_phase: tuple | None = None  # (cruise, manoeuvre): rpm prior chosen per flight from ADS-B
    # vertical speed and speed change during the curve; overrides rpm_tau when set
    rpm_tau: float | None = None  # if set: Gaussian prior std on the non-constant rpm coefficients
    # (log f0 drift per half-span of the curve) instead of profiling them freely


def _interp_xyz(seg, te):
    i = np.clip(np.floor(te - seg.t[0]).astype(int), 0, len(seg.t) - 2)
    fr = (te - seg.t[0]) - i
    P0, P1 = seg.xyz[i], seg.xyz[i + 1]
    return P0 + (P1 - P0) * fr[..., None], (P1 - P0)


def predict(seg, cells, tq, c=C_MODEL, wind=(0.0, 0.0)):
    """log(f_obs/f0) for microphones `cells` (m, 3) at reception times tq (n,).
    Wind enters as an effective sound speed c + n.W along the wave normal n (source -> mic).
    Returns (m, n) array and a validity mask."""
    W = np.array([wind[0], wind[1], 0.0])
    tqm = np.broadcast_to(tq, (len(cells), np.shape(tq)[-1])).astype(float)  # (n,) or per-cell (m, n)
    te = tqm.copy()
    for _ in range(3):
        S, _ = _interp_xyz(seg, te)
        D = cells[:, None, :] - S
        r = np.linalg.norm(D, axis=-1)
        ceff = c + (D @ W) / np.maximum(r, 1.0)
        te = tqm - r / ceff
    S, V = _interp_xyz(seg, te)
    D = cells[:, None, :] - S
    r = np.linalg.norm(D, axis=-1)
    vr = (V * D).sum(-1) / np.maximum(r, 1.0)
    ceff = c + (D @ W) / np.maximum(r, 1.0)
    lr = -np.log1p(-np.clip(vr / ceff, -0.9, 0.9))
    valid = (te >= seg.t[0]) & (te <= seg.t[-1])
    return lr, valid, r


def _proj(tq, p):
    tn = (tq - tq.mean()) / max(1.0, (tq.max() - tq.min()) / 2)
    A = np.stack([tn ** k for k in range(p + 1)], 1)
    Q, _ = np.linalg.qr(A)
    return Q


def _basis(tq, p):
    tn = (tq - tq.mean()) / max(1.0, (tq.max() - tq.min()) / 2)
    return np.stack([tn ** k for k in range(p + 1)], 1)


def curve_llr(curve, seg, cells, cfg: SearchConfig, temper):
    """Log-likelihood ratio (curve from this flight at each cell vs clutter). The source tone
    log f0(t) = A c is either profiled freely (rpm_tau None) or under a Gaussian prior
    N(0, rpm_tau^2) on every coefficient but the constant."""
    tq, y = curve.t, curve.y
    lr, valid, r = predict(seg, cells, tq, cfg.c, cfg.wind)
    tau = cfg.rpm_tau
    if cfg.rpm_tau_phase is not None:
        tau = cfg.rpm_tau_phase[1] if manoeuvring(seg, tq.min() - 30, tq.max()) else cfg.rpm_tau_phase[0]
    cover = valid.mean(1)
    sig = np.sqrt(curve.sigma ** 2 + temper ** 2)
    w2 = 1.0 / sig ** 2
    A = _basis(tq, cfg.p)
    res = y[None, :] - lr
    if tau is None:
        P = np.zeros((cfg.p + 1, cfg.p + 1))
        P[0, 0] = 1e-12
        occam = 0.5 * (cfg.p + 1) * np.log(len(tq))
    else:
        P = np.diag([1e-12] + [1.0 / tau ** 2] * cfg.p)
        # Occam factor of a Gaussian prior: 0.5 log det(I + prior cov x data precision), constant offset aside
        H = A.T @ (A * w2[:, None])
        occam = 0.5 * np.log(len(tq)) + 0.5 * np.linalg.slogdet(np.eye(cfg.p) + H[1:, 1:] * tau ** 2)[1]
    M = np.linalg.inv(A.T @ (A * w2[:, None]) + P)
    B = (res * w2[None, :]) @ A
    chi2 = (res ** 2 * w2[None, :]).sum(1) - np.einsum("mk,kl,ml->m", B, M, B)
    gain = np.log(cfg.sigma_c / sig).sum()
    llr = gain - 0.5 * chi2 - occam
    if cfg.type_penalty > 0:
        rng = blade_pass_range(seg.type)
        if rng is not None:
            f0 = np.exp((B @ M)[:, 0])  # fitted rest-frame tone (constant coefficient)
            ok = np.zeros(len(f0), bool)
            for h in (1, 2, 3):
                ok |= (f0 / h >= rng[0] * (1 - cfg.type_tol)) & (f0 / h <= rng[1] * (1 + cfg.type_tol))
            llr[~ok] -= cfg.type_penalty
    bad = (cover < cfg.min_cover) | (np.nanmin(np.where(valid, r, np.inf), 1) > cfg.r_max)
    llr[bad] = -np.inf
    return llr


def manoeuvring(seg, t0, t1, vs_max=2.5, dv_max=0.08):
    """True if the flight climbs/descends faster than vs_max (m/s) or changes speed by more than
    dv_max (fraction) between t0 and t1, according to its ADS-B track."""
    m = (seg.t >= t0) & (seg.t <= t1)
    if m.sum() < 5:
        return False
    xyz, t = seg.xyz[m], seg.t[m]
    vs = np.abs(np.diff(xyz[:, 2])) / np.maximum(np.diff(t), 1e-3)
    sp = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)
    return bool(np.median(vs) > vs_max or (np.percentile(sp, 90) - np.percentile(sp, 10)) > dv_max * np.median(sp))


def _cells_near(seg, tq, grid_xy, r_max):
    """Indices of grid cells within r_max (horizontally) of the flight during tq (+-15 s)."""
    m = (seg.t >= tq.min() - 20) & (seg.t <= tq.max() + 5)
    if m.sum() == 0:
        return np.zeros(0, int)
    P = seg.xyz[m][::3, :2]
    lo, hi = P.min(0) - r_max, P.max(0) + r_max
    idx = np.where((grid_xy[:, 0] >= lo[0]) & (grid_xy[:, 0] <= hi[0]) & (grid_xy[:, 1] >= lo[1]) & (grid_xy[:, 1] <= hi[1]))[0]
    if len(idx) == 0:
        return idx
    d = np.full(len(idx), np.inf)
    for k in range(0, len(P), 64):
        d = np.minimum(d, np.linalg.norm(grid_xy[idx, None, :] - P[None, k:k + 64], axis=-1).min(1))
    return idx[d < r_max]


def score_cells(rec_curves, catalog, grid_xy, t0, t1, cfg: SearchConfig, temper, return_parts=False):
    m = len(grid_xy)
    cells = np.concatenate([grid_xy, np.full((m, 1), cfg.mic_z)], 1)
    best = np.zeros((len(rec_curves), m))
    best_j = np.full((len(rec_curves), m), -1)
    n_cand = np.zeros((len(rec_curves), m))
    for i, cv in enumerate(rec_curves):
        for j, seg in enumerate(catalog):
            if seg.t[0] > cv.t.max() or seg.t[-1] < cv.t.min() - 20:
                continue
            idx = _cells_near(seg, cv.t, grid_xy, cfg.r_max)
            if len(idx) == 0:
                continue
            for a in range(0, len(idx), 4000):
                ii = idx[a:a + 4000]
                l = curve_llr(cv, seg, cells[ii], cfg, temper)
                n_cand[i, ii] += np.isfinite(l)
                upd = l > best[i, ii]
                best[i, ii[upd]] = l[upd]
                best_j[i, ii[upd]] = j
    if cfg.assoc_penalty > 0:
        # soft association with a uniform prior over the flights that could explain each curve
        best = np.maximum(0.0, best - cfg.assoc_penalty * np.log(np.maximum(1.0, n_cand)))
    total = best.sum(0)
    # missed detections: flights that pass close during the recording but explain no curve
    pen = np.log(1 - cfg.pd_model)
    tq_all = np.arange(t0, t1, 5.0)
    for j, seg in enumerate(catalog):
        if seg.t[0] > t1 or seg.t[-1] < t0:
            continue
        mm = (seg.t >= t0) & (seg.t <= t1)
        P = seg.xyz[mm][::5]
        P = P[P[:, 2] > 60]
        if len(P) == 0:
            continue
        lo, hi = P[:, :2].min(0) - cfg.r_pd, P[:, :2].max(0) + cfg.r_pd
        idx = np.where((grid_xy[:, 0] >= lo[0]) & (grid_xy[:, 0] <= hi[0]) & (grid_xy[:, 1] >= lo[1]) & (grid_xy[:, 1] <= hi[1]))[0]
        if len(idx) == 0:
            continue
        dmin = np.full(len(idx), np.inf)
        for k in range(0, len(P), 64):
            dd = np.linalg.norm(cells[idx, None, :] - P[None, k:k + 64], axis=-1).min(1)
            dmin = np.minimum(dmin, dd)
        aud = idx[dmin < cfg.r_pd]
        if len(aud) == 0:
            continue
        matched = (best_j[:, aud] == j).any(0)
        total[aud[~matched]] += pen
    del tq_all
    if return_parts:
        return total, best, best_j
    return total


def grid_box(cx, cy, half, step):
    xs = np.arange(cx - half, cx + half + step / 2, step)
    ys = np.arange(cy - half, cy + half + step / 2, step)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel()], 1)


def top_modes(grid, s, k, sep):
    order = np.argsort(-s)
    out = []
    for i in order:
        if not np.isfinite(s[i]):
            break
        if all(np.linalg.norm(grid[i] - grid[o]) > sep for o in out):
            out.append(i)
            if len(out) >= k:
                break
    return out


def locate(curves, catalog, t0, t1, half_box, cfg: SearchConfig, center=(0.0, 0.0), probe=None):
    """Coarse-to-fine search over a square region. Returns best (x, y), its score, the list of
    final modes, and (optionally) the final-level score at a probe location (e.g. the truth)."""
    if not curves:
        return None
    step0, temp0 = cfg.levels[0]
    g = grid_box(center[0], center[1], half_box, step0)
    s = score_cells(curves, catalog, g, t0, t1, cfg, temp0)
    modes = [(g[i], s[i]) for i in top_modes(g, s, cfg.n_modes, cfg.mode_sep)]
    for lvl, (step, temp) in enumerate(cfg.levels[1:], 1):
        prev_step = cfg.levels[lvl - 1][0]
        new = []
        for xy, _ in modes:
            gl = grid_box(xy[0], xy[1], 2.5 * prev_step, step)
            sl = score_cells(curves, catalog, gl, t0, t1, cfg, temp)
            i = int(np.argmax(sl))
            new.append((gl[i], sl[i]))
        new.sort(key=lambda z: -z[1])
        modes = new[: max(5, cfg.n_modes // (2 * lvl))]
    best_xy, best_s = modes[0]
    out = dict(xy=best_xy, score=float(best_s), modes=[(m[0].tolist(), float(m[1])) for m in modes],
               coarse_max=float(np.max(s)))
    if probe is not None:
        step, temp = cfg.levels[-1]
        gl = grid_box(probe[0], probe[1], 30.0, step)
        sl = score_cells(curves, catalog, gl, t0, t1, cfg, temp)
        out["probe_score"] = float(sl.max())
        # coarse-level truth score: does the truth survive the first level?
        gp = np.array([[probe[0], probe[1]]])
        out["probe_coarse"] = float(score_cells(curves, catalog, gp, t0, t1, cfg, temp0)[0])
        out["coarse_rank_thr"] = float(sorted(s)[-cfg.n_modes]) if len(s) >= cfg.n_modes else float(np.min(s))
    return out
