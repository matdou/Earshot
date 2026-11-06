"""Simulate the ridge measurements a microphone would produce from real ADS-B traffic.

The generator is deliberately richer than the inference model (no "inverse crime"):
true sound speed and wind differ from the model's, the source tone drifts (random walk plus
occasional power steps), audibility range varies per flight, some aircraft are not in the ADS-B
catalog, the catalog trajectories carry position/altitude/time biases, and road-vehicle clutter
curves are added.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .physics import received_log_ratio, sound_speed
from .traffic import Segment


@dataclass
class SimConfig:
    r_aud: float = 3000.0  # nominal slant range over which a tone is measurable (m)
    r_aud_spread: float = 0.4  # per-flight multiplicative spread (uniform +-)
    p_detect: float = 0.8  # probability an audible flyby is detected at all
    min_span: float = 12.0  # s of contiguous audible track needed for a curve
    sigma0: float = 1e-3  # log-frequency noise at 1 km
    rpm_rw: float = 2e-4  # random-walk std of log f0 per sqrt(s)
    p_step: float = 0.2  # probability of one power change (step in log f0) per curve
    step_size: float = 0.01
    temp_c: tuple = (5.0, 35.0)  # true air temperature range
    wind_max: float = 8.0  # m/s, uniform horizontal wind
    q_missing: float = 0.15  # fraction of audible aircraft absent from the ADS-B catalog
    clutter_per_min: float = 0.3  # road-vehicle curves per minute
    pos_bias: float = 15.0  # m, per-flight catalog horizontal bias
    alt_bias: float = 25.0  # m, per-flight catalog altitude bias (baro/datum/DEM)
    time_bias: float = 0.3  # s, per-flight catalog timestamp bias
    min_agl: float = 60.0


@dataclass
class Curve:
    t: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    source: str  # hex or 'clutter'


@dataclass
class Recording:
    O: np.ndarray
    t0: float
    t1: float
    curves: list
    audible_hex: list = field(default_factory=list)
    temp_c: float = 20.0
    wind: np.ndarray = None


def _upsample(seg: Segment, dt=0.25):
    te = np.arange(seg.t[0], seg.t[-1], dt)
    S = np.stack([np.interp(te, seg.t, seg.xyz[:, k]) for k in range(3)], 1)
    return te, S


def _tone(rng, n, dt, cfg):
    lf = np.cumsum(rng.normal(0, cfg.rpm_rw * np.sqrt(dt), n))
    if rng.random() < cfg.p_step:
        k = rng.integers(n)
        lf[k:] += rng.choice([-1, 1]) * cfg.step_size
    return lf + np.log(rng.uniform(70, 400))


def simulate(segs, O, t0, t1, cfg: SimConfig, rng):
    temp = rng.uniform(*cfg.temp_c)
    c = sound_speed(temp)
    wd = rng.uniform(0, 2 * np.pi)
    W = rng.uniform(0, cfg.wind_max) * np.array([np.cos(wd), np.sin(wd), 0.0])
    curves, audible = [], []
    tq_all = np.arange(np.ceil(t0), np.floor(t1) + 1)
    for seg in segs:
        if seg.t[-1] < t0 - 30 or seg.t[0] > t1:
            continue
        d_h = np.linalg.norm(seg.xyz[:, :2] - O[:2], axis=1).min()
        if d_h > cfg.r_aud * (1 + cfg.r_aud_spread):
            continue
        te, S = _upsample(seg)
        tr, lr = received_log_ratio(S, te, O, c, W)
        tr, lr = tr[0], lr[0]
        rng_slant = np.linalg.norm(S - O, axis=1)
        agl = S[:, 2] - O[2]
        r_i = cfg.r_aud * rng.uniform(1 - cfg.r_aud_spread, 1 + cfg.r_aud_spread)
        ok = (rng_slant < r_i) & (agl > cfg.min_agl)
        if not ok.any():
            continue
        m = (tq_all >= tr[ok].min()) & (tq_all <= tr[ok].max())
        tq = tq_all[m]
        if len(tq) < cfg.min_span:
            continue
        audible.append(seg.hex)
        if rng.random() > cfg.p_detect:
            continue
        lri = np.interp(tq, tr, lr)
        r_at = np.interp(tq, tr, rng_slant)
        te_q = np.interp(tq, tr, te)
        tone = _tone(rng, len(tq), 1.0, cfg)
        sig = cfg.sigma0 * np.maximum(1.0, r_at / 1000.0)
        y = tone + lri + rng.normal(0, sig)
        del te_q
        curves.append(Curve(tq, y, sig, seg.hex))
    # road-vehicle clutter: close, fast-sweeping curves
    n_cl = rng.poisson(cfg.clutter_per_min * (t1 - t0) / 60.0)
    for _ in range(n_cl):
        v = rng.uniform(10, 30)
        off = rng.uniform(10, 150)
        tc = rng.uniform(t0, t1)
        tq = tq_all[np.abs(tq_all - tc) < rng.uniform(8, 25)]
        if len(tq) < cfg.min_span:
            continue
        s = v * (tq - tc)
        lr = -np.log1p(-(v / c) * (-s) / np.sqrt(off ** 2 + s ** 2))
        sig = np.full(len(tq), cfg.sigma0 * 2)
        y = _tone(rng, len(tq), 1.0, cfg) + lr + rng.normal(0, sig)
        curves.append(Curve(tq, y, sig, "clutter"))
    return Recording(O, t0, t1, curves, audible, temp, W)


def perturb_catalog(segs, cfg: SimConfig, rng, drop_hex=()):
    """ADS-B as the solver sees it: biased trajectories, some aircraft missing."""
    out = []
    drop_hex = set(drop_hex)
    for s in segs:
        if s.hex in drop_hex:
            continue
        b = np.array([rng.normal(0, cfg.pos_bias), rng.normal(0, cfg.pos_bias), rng.normal(0, cfg.alt_bias)])
        out.append(Segment(s.hex, s.type, s.t + rng.normal(0, cfg.time_bias), s.xyz + b, s.src))
    return out
