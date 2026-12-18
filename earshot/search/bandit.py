"""Action 3: Hierarchical Zooming Bandit (candidate 2 km tiles -> ~30-100 m pinpoint via earshot/core).

Supports two formal Best-Arm Identification (BAI) strategies per zoom level:
  1. Successive Halving (SH)  — fixed-budget halving rounds (Karnin et al. 2013)
  2. LUCB                     — adaptive Lower/Upper Confidence Bound stopping (Kalyanakrishnan et al. 2012)

And two pass-sampling policies:
  - "closest" : sort each cell's candidate passes closest-first (highest SNR first)
  - "random"  : i.i.d. random permutation of candidate passes (textbook stochastic BAI)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar
import math
import numpy as np

from earshot.core.audio import Spectrogram
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan
from .vote import TileCandidate


@dataclass
class CellArm:
    lat: float
    lon: float
    half_lat: float
    half_lon: float
    level: int
    candidates: list[int] = field(default_factory=list)
    z_vec: np.ndarray | None = None          # coherent sum Σ dz_i(dt)
    z_sq_vec: np.ndarray | None = None       # sum of squares Σ dz_i(dt)^2 (for empirical variance in LUCB)
    n_pulls: int = 0
    best_dt: float = 0.0
    score: float = -999.0
    n0: ClassVar[float] = 0.0  # shrinkage: score = max_dt(sum dz) / sqrt(n + n0)

    def comb_score(self, sig_mask: np.ndarray) -> float:
        """Coherent rigid-comb statistic: max_dt(Σ dz(dt)) / sqrt(n)."""
        if self.n_pulls == 0 or self.z_vec is None:
            return -999.0
        self.score = float(np.max(self.z_vec[sig_mask])) / math.sqrt(self.n_pulls + self.n0)
        return self.score

    def mean_and_std(self, sig_mask: np.ndarray) -> tuple[float, float]:
        """Per-pull mean and empirical std at this arm's peak shift (used by LUCB)."""
        if self.n_pulls == 0 or self.z_vec is None or self.z_sq_vec is None:
            return -999.0, 10.0
        sig_z = self.z_vec[sig_mask]
        idx = int(np.argmax(sig_z))
        mean = float(sig_z[idx]) / self.n_pulls
        sig_sq = self.z_sq_vec[sig_mask]
        var = max(float(sig_sq[idx]) / self.n_pulls - mean * mean, 0.25)
        return mean, math.sqrt(var)


def tiles_to_arms(tiles: list[TileCandidate], tile_km: float = 2.0, ref_lat: float | None = None) -> list[CellArm]:
    """Convert Action 2 TileCandidates into Action 3 starting CellArms."""
    if not tiles:
        return []
    rl = ref_lat if ref_lat is not None else float(np.median([t.lat for t in tiles]))
    h_lat = (tile_km * 500.0) / 111132.0
    h_lon = (tile_km * 500.0) / (111320.0 * math.cos(math.radians(rl)))
    return [CellArm(t.lat, t.lon, h_lat, h_lon, level=0) for t in tiles]


def attach_candidates(
    arms: list[CellArm],
    pass_items: list,
    ref_lat: float,
    ref_lon: float,
    max_slant_m: float,
    order: str = "closest",
    seed: int = 0,
) -> list[CellArm]:
    """Attach candidate aircraft passes (< max_slant_m) to each arm; drop empty arms."""
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(ref_lat))
    rng = np.random.default_rng(seed)
    active: list[CellArm] = []
    for arm in arms:
        x_m = (arm.lon - ref_lon) * m_lon
        y_m = (arm.lat - ref_lat) * m_lat
        cands = []
        for i, (_, tr, xyz, w0, dur, _) in enumerate(pass_items):
            d2 = (xyz[:, 0] - x_m) ** 2 + (xyz[:, 1] - y_m) ** 2 + (xyz[:, 2] - 15.0) ** 2
            i_min = int(np.argmin(d2))
            sm = math.sqrt(float(d2[i_min]))
            if sm <= max_slant_m:
                trel = (float(tr.t[i_min]) + sm / 343.0) - w0
                if 100.0 <= trel <= dur - 100.0:
                    cands.append((sm, i))
        if cands:
            if order == "random":
                perm = rng.permutation(len(cands))
                arm.candidates = [cands[j][1] for j in perm]
            else:
                cands.sort()
                arm.candidates = [i for _, i in cands]
            active.append(arm)
    return active


def pull_cell(
    arm: CellArm,
    n_new: int,
    pass_items: list,
    cfg_by_cls: dict,
    ref_lat: float,
    ref_lon: float,
    mode: str,
    shifts: np.ndarray,
    sig_mask: np.ndarray,
    bg_mask: np.ndarray,
) -> int:
    """Evaluate up to `n_new` additional aircraft passes for `arm` and update its coherent comb."""
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(ref_lat))
    mic = np.array([(arm.lon - ref_lon) * m_lon, (arm.lat - ref_lat) * m_lat, 15.0])

    if arm.z_vec is None or len(arm.z_vec) != len(shifts):
        arm.z_vec = np.zeros(len(shifts), dtype=np.float64)
        arm.z_sq_vec = np.zeros(len(shifts), dtype=np.float64)

    done = 0
    while arm.n_pulls < len(arm.candidates) and done < n_new:
        p_idx = arm.candidates[arm.n_pulls]
        cls, tr, _, w0, dur, full_spec = pass_items[p_idx]
        cfg = cfg_by_cls[cls]

        sm, _, tc = tr.cpa(mic)
        trel = (tc + sm / 343.0) - w0
        if not (100.0 <= trel <= dur - 100.0):
            arm.n_pulls += 1
            done += 1
            continue
        pad = max(120.0, float(np.max(np.abs(shifts))) + 40.0)
        i0 = max(0, int(np.searchsorted(full_spec.t, trel - pad)))
        i1 = min(len(full_spec.t), int(np.searchsorted(full_spec.t, trel + pad)))
        sub_spec = Spectrogram(
            t=full_spec.t[i0:i1] - full_spec.t[i0],
            f=full_spec.f,
            logpow=np.ascontiguousarray(full_spec.logpow[i0:i1]),
        )
        sub_w0 = w0 + float(full_spec.t[i0])

        win_h = float(mode) if isinstance(mode, (int, float)) else (25.0 if mode == "std" else 12.5)
        fidx, ratio, _ = predict_doppler(tr, mic, sub_w0, sub_spec.t, window_half_s=win_h)
        if len(fidx) >= 10:
            zs, _ = time_scan(sub_spec, fidx, ratio, shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
            bg = zs[bg_mask & np.isfinite(zs)]
            if len(bg) >= 4:
                med = float(np.median(bg))
                dz = np.where(np.isfinite(zs), np.clip(zs - med, -5.0, 20.0), 0.0)
                arm.z_vec += dz
                arm.z_sq_vec += dz * dz
        arm.n_pulls += 1
        done += 1
    if arm.n_pulls > 0:
        arm.best_dt = float(shifts[sig_mask][int(np.argmax(arm.z_vec[sig_mask]))])
        arm.comb_score(sig_mask)
    return done


def _make_shifts(dt_center: float, tol_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    step = 1.0 if tol_s >= 4.0 else 0.5
    sig_shifts = np.arange(dt_center - tol_s, dt_center + tol_s + 1e-6, step)
    if abs(dt_center) + tol_s <= 40.0:
        bg_shifts = np.array([-80.0, -65.0, -50.0, 50.0, 65.0, 80.0])
        shifts = np.concatenate([bg_shifts[:3], sig_shifts, bg_shifts[3:]])
        sig_mask = (shifts >= dt_center - tol_s - 1e-6) & (shifts <= dt_center + tol_s + 1e-6)
        bg_mask = np.abs(shifts) > 40.0
        return shifts, sig_mask, bg_mask
    # Wide or high-lag HLS windows: keep background shifts strictly outside [dt_center - tol_s, dt_center + tol_s]
    bg_lo = dt_center - tol_s - np.array([45.0, 30.0, 15.0])
    bg_hi = dt_center + tol_s + np.array([15.0, 30.0, 45.0])
    shifts = np.concatenate([bg_lo, sig_shifts, bg_hi])
    sig_mask = np.zeros(len(shifts), dtype=bool)
    sig_mask[3 : 3 + len(sig_shifts)] = True
    bg_mask = ~sig_mask
    return shifts, sig_mask, bg_mask


def successive_halving_level(
    arms: list[CellArm],
    pass_items: list,
    cfg_by_cls: dict,
    ref_lat: float,
    ref_lon: float,
    mode: str,
    tol_s: float,
    rounds: list[tuple[int, int]],
    dt_center: float = -3.0,
) -> tuple[list[CellArm], int, np.ndarray]:
    """Run fixed-budget Successive Halving on `arms`, returning (survivors, total_evals, sig_mask)."""
    shifts, sig_mask, bg_mask = _make_shifts(dt_center, tol_s)
    pool = list(arms)
    total_evals = 0
    for target_pulls, keep_k in rounds:
        for arm in pool:
            need = max(0, target_pulls - arm.n_pulls)
            if need > 0:
                total_evals += pull_cell(arm, need, pass_items, cfg_by_cls, ref_lat, ref_lon, mode, shifts, sig_mask, bg_mask)
        pool.sort(key=lambda a: a.comb_score(sig_mask), reverse=True)
        pool = pool[:min(keep_k, len(pool))]
    return pool, total_evals, sig_mask


def lucb_level(
    arms: list[CellArm],
    pass_items: list,
    cfg_by_cls: dict,
    ref_lat: float,
    ref_lon: float,
    mode: str,
    tol_s: float,
    keep_k: int,
    init_pulls: int = 4,
    max_evals: int = 500,
    max_pulls_per_arm: int = 40,
    beta: float = 1.0,
    dt_center: float = -3.0,
) -> tuple[list[CellArm], int, np.ndarray]:
    """Run Top-K LUCB (Lower/Upper Confidence Bound) Best-Arm Identification on `arms`.

    Each round:
      - Ranks arms by empirical per-pass mean reward mu_a at their peak shift.
      - Computes empirical confidence radius r_a = beta * std_a * sqrt(log(2 * K * t) / n_a).
      - Picks h_t = argmin_{a in Top-k} LCB(a) and l_t = argmax_{a not in Top-k} UCB(a).
      - Stops early as soon as LCB(h_t) > UCB(l_t) (top-k separated with high confidence!)
        or when `max_evals` is reached.
    """
    shifts, sig_mask, bg_mask = _make_shifts(dt_center, tol_s)
    pool = list(arms)
    if not pool:
        return [], 0, sig_mask
    keep_k = min(keep_k, len(pool))
    total_evals = 0

    # Initial exploration: pull every arm `init_pulls` times
    for arm in pool:
        total_evals += pull_cell(arm, init_pulls, pass_items, cfg_by_cls, ref_lat, ref_lon, mode, shifts, sig_mask, bg_mask)

    n_arms = len(pool)
    batch = 2  # pull 2 passes at a time to keep overhead low
    while total_evals < max_evals:
        t = max(2, total_evals)
        log_term = math.log(2.0 * n_arms * t)
        stats = []
        for a in pool:
            mu, sd = a.mean_and_std(sig_mask)
            rad = beta * sd * math.sqrt(log_term / max(1, a.n_pulls))
            stats.append((mu, mu - rad, mu + rad, a))
        stats.sort(key=lambda x: x[0], reverse=True)

        if keep_k >= n_arms:
            break

        top_set = stats[:keep_k]
        bot_set = stats[keep_k:]

        # Worst-LCB arm inside Top-k, and best-UCB challenger outside Top-k
        h_lcb, h_arm = min((x[1], x[3]) for x in top_set)
        l_ucb, l_arm = max((x[2], x[3]) for x in bot_set)

        # Early stopping: Top-k is statistically separated from all challengers!
        if h_lcb > l_ucb:
            break

        pulled_any = False
        for target in (h_arm, l_arm):
            if target.n_pulls < min(max_pulls_per_arm, len(target.candidates)) and total_evals < max_evals:
                got = pull_cell(target, batch, pass_items, cfg_by_cls, ref_lat, ref_lon, mode, shifts, sig_mask, bg_mask)
                total_evals += got
                pulled_any = pulled_any or (got > 0)
        if not pulled_any:
            break

    # Final ranking by coherent comb score (consistent with SH)
    for a in pool:
        a.comb_score(sig_mask)
    pool.sort(key=lambda a: a.score, reverse=True)
    return pool[:keep_k], total_evals, sig_mask


def split_cells(parents: list[CellArm], sub_n: int, next_level: int) -> list[CellArm]:
    """Split each parent cell into sub_n x sub_n child cells."""
    children: list[CellArm] = []
    for p in parents:
        h_lat = p.half_lat / sub_n
        h_lon = p.half_lon / sub_n
        lats = np.linspace(p.lat - p.half_lat + h_lat, p.lat + p.half_lat - h_lat, sub_n)
        lons = np.linspace(p.lon - p.half_lon + h_lon, p.lon + p.half_lon - h_lon, sub_n)
        for la in lats:
            for lo in lons:
                children.append(CellArm(float(la), float(lo), h_lat, h_lon, next_level))
    return children


def ts_level(
    arms: list[CellArm],
    pass_items: list,
    cfg_by_cls: dict,
    ref_lat: float,
    ref_lon: float,
    mode: str | float,
    tol_s: float,
    keep_k: int,
    init_pulls: int = 4,
    max_evals: int = 350,
    max_pulls_per_arm: int = 40,
    top_two: bool = False,
    dt_center: float = -3.0,
    seed: int = 0,
) -> tuple[list[CellArm], int, np.ndarray]:
    """Standard Thompson Sampling (`top_two=False`) or Top-Two Thompson Sampling (`top_two=True`, Russo 2016)."""
    shifts, sig_mask, bg_mask = _make_shifts(dt_center, tol_s)
    pool = list(arms)
    if not pool:
        return [], 0, sig_mask
    keep_k = min(keep_k, len(pool))
    rng = np.random.default_rng(seed)
    total_evals = 0

    for arm in pool:
        total_evals += pull_cell(arm, init_pulls, pass_items, cfg_by_cls, ref_lat, ref_lon, mode, shifts, sig_mask, bg_mask)

    batch = 2
    while total_evals < max_evals:
        elig = [a for a in pool if a.n_pulls < min(max_pulls_per_arm, len(a.candidates))]
        if not elig:
            break
        # Draw posterior sample ~ N(mu_a, std_a^2 / n_a) for each eligible arm
        draws = np.empty(len(elig), dtype=np.float64)
        for i, a in enumerate(elig):
            mu, sd = a.mean_and_std(sig_mask)
            draws[i] = rng.normal(mu, sd / math.sqrt(max(1, a.n_pulls)))
        order = np.argsort(draws)[::-1]
        if top_two and len(elig) >= 2 and rng.random() < 0.5:
            target = elig[int(order[1])]
        else:
            target = elig[int(order[0])]
        got = pull_cell(target, batch, pass_items, cfg_by_cls, ref_lat, ref_lon, mode, shifts, sig_mask, bg_mask)
        total_evals += got
        if got == 0:
            break

    for a in pool:
        a.comb_score(sig_mask)
    pool.sort(key=lambda a: a.score, reverse=True)
    return pool[:keep_k], total_evals, sig_mask


def exhaustive_level(
    arms: list[CellArm],
    pass_items: list,
    cfg_by_cls: dict,
    ref_lat: float,
    ref_lon: float,
    mode: str | float,
    tol_s: float,
    keep_k: int = 1,
    max_pulls_per_arm: int = 40,
    dt_center: float = -3.0,
) -> tuple[list[CellArm], int, np.ndarray]:
    """Deterministic exhaustive evaluation on a small final grid (e.g. L3 = 31 m cells)."""
    shifts, sig_mask, bg_mask = _make_shifts(dt_center, tol_s)
    pool = list(arms)
    if not pool:
        return [], 0, sig_mask
    total_evals = 0
    for arm in pool:
        need = max(0, min(max_pulls_per_arm, len(arm.candidates)) - arm.n_pulls)
        if need > 0:
            total_evals += pull_cell(arm, need, pass_items, cfg_by_cls, ref_lat, ref_lon, mode, shifts, sig_mask, bg_mask)
        arm.comb_score(sig_mask)
    pool.sort(key=lambda a: a.score, reverse=True)
    return pool[:min(keep_k, len(pool))], total_evals, sig_mask


def gp_ucb_level(
    arms: list[CellArm],
    pass_items: list,
    cfg_by_cls: dict,
    ref_lat: float,
    ref_lon: float,
    mode: str | float,
    tol_s: float,
    keep_k: int = 1,
    init_pulls: int = 2,
    max_evals: int = 320,
    max_pulls_per_arm: int = 40,
    lengthscale_m: float = 90.0,
    beta: float = 1.5,
    dt_center: float = -3.0,
) -> tuple[list[CellArm], int, np.ndarray]:
    """Spatial Gaussian Process UCB (Srinivas et al. 2010) using 2D cell adjacency (RBF kernel).

    Pulling one cell updates the GP posterior mean and uncertainty of all neighboring cells
    within `lengthscale_m`, concentrating evaluations smoothly around the spatial peak.
    """
    shifts, sig_mask, bg_mask = _make_shifts(dt_center, tol_s)
    pool = list(arms)
    if not pool:
        return [], 0, sig_mask
    keep_k = min(keep_k, len(pool))
    n = len(pool)

    # 2D coordinates in meters for spatial RBF kernel K_ij = exp(-||x_i - x_j||^2 / (2 l^2))
    m_lat = 111132.0
    m_lon = 111320.0 * math.cos(math.radians(ref_lat))
    xy = np.array([[(a.lon - ref_lon) * m_lon, (a.lat - ref_lat) * m_lat] for a in pool], dtype=np.float64)
    d2 = np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=-1)
    K_base = np.exp(-0.5 * d2 / (lengthscale_m ** 2))

    # Light initial sweep so every cell has a noisy anchor (or seed subset if budget is tiny)
    total_evals = 0
    for arm in pool:
        if total_evals >= max_evals:
            break
        total_evals += pull_cell(arm, init_pulls, pass_items, cfg_by_cls, ref_lat, ref_lon, mode, shifts, sig_mask, bg_mask)

    batch = 2
    post_mu = np.zeros(n, dtype=np.float64)

    def _fit_gp() -> tuple[np.ndarray, np.ndarray]:
        obs = [i for i, a in enumerate(pool) if a.n_pulls > 0]
        if not obs:
            return np.zeros(n), np.ones(n)
        y = np.array([pool[i].mean_and_std(sig_mask)[0] for i in obs], dtype=np.float64)
        s = np.array([pool[i].mean_and_std(sig_mask)[1] for i in obs], dtype=np.float64)
        n_p = np.array([pool[i].n_pulls for i in obs], dtype=np.float64)
        y_mean = float(np.mean(y))
        sig_f2 = max(float(np.var(y)), 1.0)
        K = sig_f2 * K_base
        K_oo = K[np.ix_(obs, obs)] + np.diag((s * s) / n_p + 1e-4)
        K_so = K[:, obs]
        alpha = np.linalg.solve(K_oo, y - y_mean)
        mu = y_mean + K_so @ alpha
        v = np.linalg.solve(K_oo, K_so.T)
        var = np.maximum(np.diag(K) - np.sum(K_so * v.T, axis=1), 1e-6)
        return mu, np.sqrt(var)

    while total_evals < max_evals:
        post_mu, post_sd = _fit_gp()
        ucb = post_mu + beta * post_sd
        elig = [i for i, a in enumerate(pool) if a.n_pulls < min(max_pulls_per_arm, len(a.candidates))]
        if not elig:
            break
        best_i = max(elig, key=lambda i: float(ucb[i]))
        got = pull_cell(pool[best_i], batch, pass_items, cfg_by_cls, ref_lat, ref_lon, mode, shifts, sig_mask, bg_mask)
        total_evals += got
        if got == 0:
            break

    post_mu, _ = _fit_gp()
    for i, a in enumerate(pool):
        a.comb_score(sig_mask)
    order = sorted(range(n), key=lambda i: float(post_mu[i]), reverse=True)
    return [pool[i] for i in order[:keep_k]], total_evals, sig_mask
