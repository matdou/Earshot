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

    def comb_score(self, sig_mask: np.ndarray) -> float:
        """Coherent rigid-comb statistic: max_dt(Σ dz(dt)) / sqrt(n)."""
        if self.n_pulls == 0 or self.z_vec is None:
            return -999.0
        self.score = float(np.max(self.z_vec[sig_mask])) / math.sqrt(self.n_pulls)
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
        i0 = max(0, int(np.searchsorted(full_spec.t, trel - 120.0)))
        i1 = min(len(full_spec.t), int(np.searchsorted(full_spec.t, trel + 120.0)))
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
    bg_shifts = np.array([-80.0, -65.0, -50.0, 50.0, 65.0, 80.0])
    step = 1.0 if tol_s >= 4.0 else 0.5
    sig_shifts = np.arange(dt_center - tol_s, dt_center + tol_s + 1e-6, step)
    shifts = np.concatenate([bg_shifts[:3], sig_shifts, bg_shifts[3:]])
    sig_mask = (shifts >= dt_center - tol_s - 1e-6) & (shifts <= dt_center + tol_s + 1e-6)
    bg_mask = np.abs(shifts) > 40.0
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
