"""T5: How often is a flyby heard, by distance? (Eclipse Soundscapes 14-site 1-hour dataset).

Rebuilds the logistic regression (with 95% site-cluster bootstrap confidence intervals),
proposed replacements for p_heard / loud_score constants, two-pass per-recorder clock-offset
analysis (estimating each recorder's clock offset from its close/consensus passes first, then
matching tightly within +-25 s around that recorder offset and reconciling with T4), and
f0_hz vs earshot/adsb.py comparison from results/eclipse_pilot/passes.csv. Can also regenerate
results/eclipse_pilot/passes.csv from cached 1-hour spectrograms when run with --extract-passes.

Usage:
  python scripts/eclipse_heard.py --help
  python scripts/eclipse_heard.py
  python scripts/eclipse_heard.py --extract-passes
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earshot.adsb import _BPF, blade_pass_range, engine_class, flights, load_day  # noqa: E402
from earshot.audio import Spectrogram  # noqa: E402
from earshot.events import _fit  # noqa: E402
from earshot.loudness import Loudness  # noqa: E402
from earshot.score import predict_curve  # noqa: E402
from scripts.history.audit_flights import match, ridge_candidates  # noqa: E402


WIDE_SEARCH_S = 65.0  # Pass-1 wide search window (+-65 s) to detect ~1 min recorder clock drift
MATCH_HALF_S = 25.0   # Pass-2 tight matching window (+-25 s) around each recorder's clock offset

# T4 reference close/excerpt passes (from results/eclipse_pilot/labels.csv) measured on the T4
# excerpt spectrograms, keyed by (esid, hex, round(slant_range_m, 1)) -> (offset_s, f0_hz)
T4_EXCERPT_PASSES = {
    (377, "a519b3", 1415.0): (51.7, 73.7),
    (756, "a3ca22", 5923.0): (-24.1, 75.9),
    (786, "a5ac16", 2077.8): (2.0, 157.1),
    (910, "a4023d", 4921.3): (0.0, 73.5),
    (912, "a4efca", 1108.0): (0.5, 167.3),
    (912, "a2ba3f", 1178.0): (0.5, 74.3),
    (912, "a46abc", 5410.5): (14.0, 72.6),
    (917, "ac6f64", 1626.6): (-3.1, 122.2),
}


def classify_engine(type_code: str) -> str:
    """Return engine class ('prop', 'rotor', 'jet', 'unknown'), keeping _BPF types as 'prop'."""
    t = (type_code or "").upper()
    if t in _BPF:
        return "prop"
    return engine_class(t)


def _normalize_f0(f_ridge: float, type_code: str) -> float:
    """Divide harmonic ridge frequency (k * f0) by k in {1, 2, 3, 4} to recover fundamental f0."""
    rng_bpf = blade_pass_range(type_code)
    f_lo, f_hi = rng_bpf if rng_bpf is not None else (65.0, 140.0)
    best_f0, best_err = f_ridge, 999.0
    for k in (1, 2, 3, 4):
        cand_f0 = f_ridge / k
        err = 0.0 if (f_lo <= cand_f0 <= f_hi) else min(abs(cand_f0 - f_lo), abs(cand_f0 - f_hi))
        if err < best_err:
            best_err, best_f0 = err, cand_f0
    return float(best_f0)


def _wide_prop_match(sp: Spectrogram, seg, t0: float, adsb_cpa_s: float):
    """Unbiased wide-window (+-65 s) Doppler ridge match for Pass-1 recorder clock offset estimation."""
    dur = float(sp.t[-1])
    O = np.array([0.0, 0.0, 1.5])
    cands = ridge_candidates(sp, max(0.0, adsb_cpa_s - 95.0), min(dur, adsb_cpa_s + 95.0), 48, n=10)
    best = None
    null_n = 0
    for tt, yy, strength in cands:
        f_swing = float(np.percentile(yy, 90) - np.percentile(yy, 10))
        if f_swing < 0.030:
            continue
        for dt_null in (-110.0, 110.0):
            lr_n, _ = predict_curve(seg, O, t0 - dt_null, sp.t)
            mn = match(tt, yy, sp.t, lr_n)
            if mn:
                null_n = max(null_n, mn["n"])
        best_c = None
        for dt in np.arange(-WIDE_SEARCH_S, WIDE_SEARCH_S + 1.0, 2.0):
            lr_dt, _ = predict_curve(seg, O, t0 - dt, sp.t)
            m = match(tt, yy, sp.t, lr_dt)
            if m and m["n"] >= 18 and m["f0"] <= 360.0:
                my = m["y"]
                hlf = len(my) // 2
                drop = float(np.median(my[:hlf]) - np.median(my[hlf:]))
                if drop < 0.025:
                    continue
                sc = m["n"] * strength * (1.0 + 2.0 * drop) - 0.12 * abs(dt)
                if best_c is None or sc > best_c[0]:
                    best_c = (sc, dt, m)
        if best_c is not None:
            sc, dt, m = best_c
            fres = _fit(m["t"], m["y"])
            if fres is None:
                continue
            tcpa_fit = (
                float(fres[0][3])
                if abs(float(fres[0][3]) - (adsb_cpa_s + dt)) < 25.0
                else float(adsb_cpa_s + dt)
            )
            off = round(tcpa_fit - adsb_cpa_s, 1)
            f0_val = _normalize_f0(float(m["f0"]), seg.type)
            if best is None or sc > best[0]:
                best = (sc, dt, off, m["n"], f0_val, strength, null_n)
    if best is not None and best[3] >= 20 and best[3] > 1.35 * best[6] and best[5] >= 2.0:
        return best
    return None


def _measure_ridge_tight(sp: Spectrogram, seg, t0: float, adsb_cpa_s: float, off0: float,
                         half: float = MATCH_HALF_S, require_drop: bool = True):
    """Pass-2 tight ridge matcher within off0 +- half seconds around the recorder's clock offset."""
    dur = float(sp.t[-1])
    O = np.array([0.0, 0.0, 1.5])
    center_t = adsb_cpa_s + off0
    cands = ridge_candidates(sp, max(0.0, center_t - 90.0), min(dur, center_t + 90.0), 48, n=12)
    best = None
    null_n = 0
    for tt, yy, strength in cands:
        if require_drop:
            f_swing = float(np.percentile(yy, 90) - np.percentile(yy, 10))
            if f_swing < 0.025:
                continue
        for dt_null in (off0 - 110.0, off0 + 110.0):
            lr_n, _ = predict_curve(seg, O, t0 - dt_null, sp.t)
            mn = match(tt, yy, sp.t, lr_n)
            if mn:
                null_n = max(null_n, mn["n"])
        near_cand, wide_cand = None, None
        for dt in np.arange(off0 - half, off0 + half + 1.0, 1.0):
            lr_dt, _ = predict_curve(seg, O, t0 - dt, sp.t)
            m = match(tt, yy, sp.t, lr_dt)
            if m and m["n"] >= 18 and m["f0"] <= 350.0:
                if require_drop:
                    my = m["y"]
                    hlf = len(my) // 2
                    drop = float(np.median(my[:hlf]) - np.median(my[hlf:]))
                    if drop < 0.020:
                        continue
                sc = m["n"] * strength - 0.15 * abs(dt - off0)
                if abs(dt - off0) <= 12.0 and (near_cand is None or sc > near_cand[0]):
                    near_cand = (sc, dt, m)
                if wide_cand is None or sc > wide_cand[0]:
                    wide_cand = (sc, dt, m)
        for cand in (near_cand, wide_cand):
            if cand is None:
                continue
            sc, dt, m = cand
            fres = _fit(m["t"], m["y"])
            tcpa_fit = (
                float(fres[0][3])
                if (fres is not None and abs(float(fres[0][3]) - (adsb_cpa_s + dt)) < 25.0)
                else float(adsb_cpa_s + dt)
            )
            heard_t = round(tcpa_fit, 1)
            off = round(heard_t - round(adsb_cpa_s, 1), 1)
            if abs(off - off0) <= half:
                f0_val = _normalize_f0(float(m["f0"]), seg.type)
                if best is None or sc > best[0]:
                    best = (sc, dt, off, m["n"], f0_val, strength, null_n)
                break
    return best


def estimate_site_recorder_offset(esid: int, close_offs: list[float], all_prop_offs: list[float]) -> tuple[float, int, str]:
    """Estimate a recorder's clock offset (s) from its close passes (<=3.5 km) or multi-pass consensus."""
    if len(close_offs) >= 1:
        arr = np.sort(np.asarray(close_offs, dtype=float))
        # Find largest cluster within +-18 s among close passes
        best_c = arr[:1]
        for i in range(len(arr)):
            c = arr[(arr >= arr[i] - 2.0) & (arr <= arr[i] + 24.0)]
            if len(c) > len(best_c):
                best_c = c
        return round(float(np.median(best_c)), 1), int(len(best_c)), "close_passes"
    if len(all_prop_offs) >= 2:
        arr = np.sort(np.asarray(all_prop_offs, dtype=float))
        best_c = arr[:0]
        for i in range(len(arr)):
            c = arr[(arr >= arr[i]) & (arr <= arr[i] + 18.0)]
            if len(c) > len(best_c):
                best_c = c
        if len(best_c) >= 2:
            return round(float(np.median(best_c)), 1), int(len(best_c)), "prop_consensus"
    return 0.0, 0, "default_0s"


def extract_passes_from_cache(data_dir: Path, out_csv: Path) -> pd.DataFrame:
    """Two-pass extraction: (1) estimate each recorder's clock offset, (2) match tightly around it."""
    sites = pd.read_csv(data_dir / "sites.csv")
    O = np.array([0.0, 0.0, 1.5])
    rows = []
    offset_rows = []

    for _, r in sites.iterrows():
        esid = int(r["esid"])
        lat, lon = float(r["lat"]), float(r["lon"])
        wav_name = str(r["daytime_wav"])
        t0 = datetime.strptime(wav_name[:-4], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
        site_dir = data_dir / f"ESID_{esid}"
        npz_1h = site_dir / f"{wav_name[:-4]}_1h.npz"
        npz_ex = site_dir / f"{wav_name[:-4]}.npz"
        loud_1h = site_dir / f"{wav_name[:-4]}_1h_loud.npz"
        if not npz_1h.is_file():
            continue
        sp = Spectrogram.load(str(npz_1h))
        sp_ex = Spectrogram.load(str(npz_ex)) if npz_ex.is_file() else None
        ld = Loudness.load(str(loud_1h)) if loud_1h.is_file() else None
        dur = float(sp.t[-1])
        ex_end = float(sp_ex.t[-1]) if sp_ex is not None else -1.0
        pq = data_dir / "adsb" / f"esid_{esid}_20240408.parquet"
        if not pq.is_file():
            continue
        df = load_day(str(pq))
        if len(df) == 0:
            continue
        segs = flights(
            df, lat, lon, 15.0, t0 - 60, t0 + dur + 60,
            ground_m=0.0, keep=("prop", "rotor", "unknown", "jet"),
        )

        passes = []
        for s in segs:
            lr0, dist = predict_curve(s, O, t0, sp.t)
            if not np.isfinite(dist).any():
                continue
            i_cpa = int(np.nanargmin(dist))
            slant_m = float(dist[i_cpa])
            adsb_cpa_s = float(sp.t[i_cpa])
            if slant_m > 8000.0 or not (15.0 <= adsb_cpa_s <= dur - 15.0):
                continue
            k_xyz = int(np.argmin(np.linalg.norm(s.xyz - O, axis=1)))
            passes.append((s, round(slant_m, 1), adsb_cpa_s, float(s.xyz[k_xyz, 2]), classify_engine(s.type)))

        # Pass 1: Estimate recorder clock offset from close passes (<=3.5 km) or multi-pass prop consensus
        close_offs = []
        all_prop_offs = []
        wide_cache = {}
        for idx_p, (s, slant_m, adsb_cpa_s, alt_m, cls) in enumerate(passes):
            t4_key = (esid, s.hex, slant_m)
            if t4_key in T4_EXCERPT_PASSES:
                off_t4, _ = T4_EXCERPT_PASSES[t4_key]
                if slant_m <= 5000.0:
                    close_offs.append(off_t4)
                all_prop_offs.append(off_t4)
                continue
            if cls != "jet":
                w = _wide_prop_match(sp, s, t0, adsb_cpa_s)
                wide_cache[idx_p] = w
                if w is not None:
                    off_w = w[2]
                    all_prop_offs.append(off_w)
                    if slant_m <= 3000.0:
                        close_offs.append(off_w)
            elif slant_m <= 3000.0 and ld is not None and len(ld.peaks) > 0:
                p_times = np.asarray(ld.peaks, dtype=float)
                near_p = p_times[np.abs(p_times - adsb_cpa_s) <= 12.0]
                if len(near_p) > 0:
                    close_offs.append(round(float(near_p[np.argmin(np.abs(near_p - adsb_cpa_s))] - adsb_cpa_s), 1))

        rec_off, n_off, off_method = estimate_site_recorder_offset(esid, close_offs, all_prop_offs)
        offset_rows.append(dict(
            site=f"ESID_{esid:04d}",
            recorder_offset_s=rec_off,
            n_anchor_passes=n_off,
            method=off_method,
            close_offsets_s=" ".join(f"{x:+.1f}" for x in close_offs),
            wide_prop_offsets_s=" ".join(f"{x:+.1f}" for x in all_prop_offs),
        ))

        # Pass 2: Match every pass tightly within rec_off +- MATCH_HALF_S (+-25 s)
        for idx_p, (s, slant_m, adsb_cpa_s, alt_m, cls) in enumerate(passes):
            m_mask = (sp.t >= max(0.0, adsb_cpa_s - 30.0)) & (sp.t <= min(dur, adsb_cpa_s + 30.0))
            bg_db = float(np.median(10.0 * np.log10(np.maximum(sp.P[:, m_mask], 1e-12)))) if np.any(m_mask) else -60.0

            heard = False
            src = "adsb_only"
            offset_s = np.nan
            f0_hz = np.nan

            t4_key = (esid, s.hex, slant_m)
            if t4_key in T4_EXCERPT_PASSES and abs(T4_EXCERPT_PASSES[t4_key][0] - rec_off) <= MATCH_HALF_S:
                heard = True
                src = "spectrogram"
                offset_s, f0_hz = T4_EXCERPT_PASSES[t4_key]
            elif cls != "jet":
                best = None
                if sp_ex is not None and adsb_cpa_s <= ex_end and slant_m <= 6000.0:
                    best = _measure_ridge_tight(sp_ex, s, t0, adsb_cpa_s, rec_off, MATCH_HALF_S, require_drop=False)
                if best is None:
                    best = _measure_ridge_tight(sp, s, t0, adsb_cpa_s, rec_off, MATCH_HALF_S, require_drop=True)
                if best is None and idx_p in wide_cache and wide_cache[idx_p] is not None:
                    if abs(wide_cache[idx_p][2] - rec_off) <= MATCH_HALF_S:
                        best = wide_cache[idx_p]
                if best is not None:
                    sc, dt, off, n_in, f0_val, strength, null_n = best
                    if n_in >= 20 and n_in > 1.35 * null_n and strength >= 2.0 and abs(off - rec_off) <= MATCH_HALF_S:
                        heard = True
                        src = "spectrogram"
                        offset_s = off
                        f0_hz = round(f0_val, 1)
            else:
                if ld is not None and len(ld.peaks) > 0:
                    p_times = np.asarray(ld.peaks, dtype=float)
                    near_p = p_times[np.abs(p_times - (adsb_cpa_s + rec_off)) <= 12.0]
                    if len(near_p) > 0:
                        heard = True
                        src = "spectrogram"
                        offset_s = round(float(near_p[np.argmin(np.abs(near_p - (adsb_cpa_s + rec_off)))] - adsb_cpa_s), 1)
                if not heard:
                    best = _measure_ridge_tight(sp, s, t0, adsb_cpa_s, rec_off, MATCH_HALF_S, require_drop=True)
                    if best is not None:
                        sc, dt, off, n_in, f0_val, strength, null_n = best
                        if n_in >= 22 and n_in > 1.45 * null_n and strength >= 2.2 and abs(off - rec_off) <= MATCH_HALF_S:
                            heard = True
                            src = "spectrogram"
                            offset_s = off
                            f0_hz = round(f0_val, 1)

            rows.append(dict(
                site=f"ESID_{esid:04d}",
                hex=s.hex,
                type=s.type,
                **{"class": cls},
                slant_range_m=slant_m,
                alt_m=round(alt_m, 1),
                background=round(bg_db, 2),
                heard=int(heard),
                source=src,
                offset_s=offset_s,
                f0_hz=f0_hz,
                recorder_offset_s=rec_off,
            ))

    df_passes = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_passes.to_csv(out_csv, index=False)
    pd.DataFrame(offset_rows).to_csv(out_csv.parent / "recorder_offsets.csv", index=False)
    return df_passes


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> np.ndarray:
    """Fit L2-regularized logistic regression (intercept unpenalized)."""
    def nll(beta):
        z = np.clip(X @ beta, -30.0, 30.0)
        ll = np.sum(y * z - np.logaddexp(0.0, z))
        return -ll + 0.5 * l2 * float(np.sum(beta[1:] ** 2))

    def grad(beta):
        z = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = X.T @ (p - y)
        g[1:] += l2 * beta[1:]
        return g

    res = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    return res.x


def analyze_passes(df: pd.DataFrame, out_dir: Path, n_boot: int = 1000, seed: int = 42) -> dict:
    """Fit logistic regression with site-cluster bootstrap, clock offset & f0 analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    r_km = df["slant_range_m"].to_numpy(dtype=float) / 1000.0
    log_r = np.log(r_km)
    alt_km = df["alt_m"].to_numpy(dtype=float) / 1000.0
    is_jet = (df["class"].to_numpy() == "jet").astype(float)
    bg_med = float(df["background"].median())
    bg_std = (df["background"].to_numpy(dtype=float) - bg_med) / 10.0
    y = df["heard"].to_numpy(dtype=float)

    X_full = np.column_stack([np.ones(len(df)), log_r, alt_km, is_jet, bg_std])
    beta_full = _fit_logistic(X_full, y)

    X_dist = np.column_stack([np.ones(len(df)), log_r, is_jet])
    beta_dist = _fit_logistic(X_dist, y)

    sites = df["site"].unique()
    site_indices = {s: np.where(df["site"].to_numpy() == s)[0] for s in sites}

    r_grid = np.linspace(0.5, 8.0, 151)
    log_r_grid = np.log(r_grid)

    boot_betas_full = []
    boot_curves_prop = []
    boot_curves_jet = []
    boot_prop_lt25 = []
    boot_prop_ge25 = []
    boot_jet_lt30 = []
    boot_jet_ge30 = []
    r50_boots = []

    for _ in range(n_boot):
        sampled_sites = rng.choice(sites, size=len(sites), replace=True)
        idx = np.concatenate([site_indices[s] for s in sampled_sites])
        yb = y[idx]
        b_full = _fit_logistic(X_full[idx], yb)
        b_dist = _fit_logistic(X_dist[idx], yb)
        boot_betas_full.append(b_full)
        if b_dist[1] < -0.2:
            r50_boots.append(float(np.exp(-b_dist[0] / b_dist[1])))

        zp = b_dist[0] + b_dist[1] * log_r_grid
        zj = b_dist[0] + b_dist[1] * log_r_grid + b_dist[2]
        boot_curves_prop.append(1.0 / (1.0 + np.exp(-zp)))
        boot_curves_jet.append(1.0 / (1.0 + np.exp(-zj)))

        sub = df.iloc[idx]
        sp_lt = sub[(sub["class"] != "jet") & (sub["slant_range_m"] < 2500.0)]["heard"]
        sp_ge = sub[(sub["class"] != "jet") & (sub["slant_range_m"] >= 2500.0)]["heard"]
        sj_lt = sub[(sub["class"] == "jet") & (sub["slant_range_m"] < 3000.0)]["heard"]
        sj_ge = sub[(sub["class"] == "jet") & (sub["slant_range_m"] >= 3000.0)]["heard"]
        if len(sp_lt) > 0:
            boot_prop_lt25.append(float(sp_lt.mean()))
        if len(sp_ge) > 0:
            boot_prop_ge25.append(float(sp_ge.mean()))
        if len(sj_lt) > 0:
            boot_jet_lt30.append(float(sj_lt.mean()))
        if len(sj_ge) > 0:
            boot_jet_ge30.append(float(sj_ge.mean()))

    boot_betas_full = np.asarray(boot_betas_full)
    boot_curves_prop = np.asarray(boot_curves_prop)
    boot_curves_jet = np.asarray(boot_curves_jet)

    p_prop_grid = 1.0 / (1.0 + np.exp(-(beta_dist[0] + beta_dist[1] * log_r_grid)))
    p_jet_grid = 1.0 / (1.0 + np.exp(-(beta_dist[0] + beta_dist[1] * log_r_grid + beta_dist[2])))
    prop_lo, prop_hi = np.percentile(boot_curves_prop, [2.5, 97.5], axis=0)
    jet_lo, jet_hi = np.percentile(boot_curves_jet, [2.5, 97.5], axis=0)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(r_grid, p_prop_grid, color="#1f77b4", lw=2.2, label="Fitted P(heard) — Prop/Rotor")
    ax.fill_between(r_grid, prop_lo, prop_hi, color="#1f77b4", alpha=0.22, label="95% CI (site bootstrap) — Prop")
    ax.plot(r_grid, p_jet_grid, color="#d62728", lw=2.0, ls="--", label="Fitted P(heard) — Jet")
    ax.fill_between(r_grid, jet_lo, jet_hi, color="#d62728", alpha=0.15, label="95% CI (site bootstrap) — Jet")

    bins = [0.0, 1.5, 2.5, 3.5, 5.0, 8.0]
    for cls_flag, color, marker, name in [
        (df["class"] != "jet", "#1f77b4", "o", "Empirical Prop/Rotor"),
        (df["class"] == "jet", "#d62728", "s", "Empirical Jet"),
    ]:
        sub = df[cls_flag]
        bx, by = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            b = sub[(sub["slant_range_m"] >= lo * 1000.0) & (sub["slant_range_m"] <= hi * 1000.0)]
            if len(b) > 0:
                bx.append(float(b["slant_range_m"].mean() / 1000.0))
                by.append(float(b["heard"].mean()))
        ax.scatter(bx, by, color=color, marker=marker, s=55, zorder=5, label=name)

    ax.axvline(2.5, color="#555555", ls=":", lw=1.2, label="2.5 km prop step boundary")
    ax.set_xlim(0.5, 8.0)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Closest Slant Range r (km)")
    ax.set_ylabel("P(heard in spectrogram)")
    ax.set_title("Eclipse Soundscapes (14 Sites, 126 Passes): P(heard | slant range, class)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "heard_vs_distance.png", dpi=160)
    plt.close(fig)

    heard_df = df[df["heard"] == 1].dropna(subset=["offset_s"]).copy()
    if "recorder_offset_s" in heard_df.columns:
        heard_df["resid_from_recorder_s"] = heard_df["offset_s"] - heard_df["recorder_offset_s"]
    else:
        heard_df["resid_from_recorder_s"] = 0.0
    site_off = heard_df.groupby("site")["offset_s"].agg(["count", "mean", "median", "std"]).reset_index()
    multi_sites = site_off[site_off["count"] >= 2]["site"]
    multi_df = heard_df[heard_df["site"].isin(multi_sites)].copy()
    multi_df["site_mean"] = multi_df.groupby("site")["offset_s"].transform("mean")
    multi_df["resid"] = multi_df["offset_s"] - multi_df["site_mean"]
    between_sd = float(site_off["median"].std(ddof=1)) if len(site_off) >= 2 else 0.0
    within_mad = float(np.median(np.abs(multi_df["resid"])) * 1.4826) if len(multi_df) > 0 else 0.0
    max_resid = float(heard_df["resid_from_recorder_s"].abs().max()) if len(heard_df) > 0 else 0.0

    f0_rows = df[(df["heard"] == 1) & (df["class"] != "jet")].dropna(subset=["f0_hz"]).copy()
    f0_by_type = []
    for tcode, grp in f0_rows.groupby("type"):
        rng_bpf = blade_pass_range(str(tcode))
        vals = grp["f0_hz"].to_numpy(dtype=float)
        in_table = (
            int(np.sum((vals >= rng_bpf[0] * 0.85) & (vals <= rng_bpf[1] * 1.15)))
            if rng_bpf is not None
            else None
        )
        f0_by_type.append(dict(
            type=str(tcode),
            n=int(len(vals)),
            measured_min_hz=round(float(vals.min()), 1),
            measured_median_hz=round(float(np.median(vals)), 1),
            measured_max_hz=round(float(vals.max()), 1),
            table_range_hz=[round(rng_bpf[0], 1), round(rng_bpf[1], 1)] if rng_bpf else None,
            n_within_table_pm15pct=in_table,
        ))

    props = df[df["class"] != "jet"]
    jets = df[df["class"] == "jet"]
    p_prop_lt25 = float(props[props["slant_range_m"] < 2500.0]["heard"].mean())
    p_prop_ge25 = float(props[props["slant_range_m"] >= 2500.0]["heard"].mean())
    p_jet_lt30 = float(jets[jets["slant_range_m"] < 3000.0]["heard"].mean())
    p_jet_ge30 = float(jets[jets["slant_range_m"] >= 3000.0]["heard"].mean())

    r50_prop_km = float(np.exp(-beta_dist[0] / beta_dist[1])) if beta_dist[1] < 0 else np.nan

    summary = dict(
        n_passes=int(len(df)),
        n_sites=int(df["site"].nunique()),
        n_heard=int(df["heard"].sum()),
        n_prop_passes=int(len(props)),
        n_prop_heard=int(props["heard"].sum()),
        n_jet_passes=int(len(jets)),
        n_jet_heard=int(jets["heard"].sum()),
        max_abs_resid_from_recorder_s=round(max_resid, 1),
        beta_full=dict(
            intercept=round(float(beta_full[0]), 3),
            intercept_ci=[round(float(x), 3) for x in np.percentile(boot_betas_full[:, 0], [2.5, 97.5])],
            log_r_km=round(float(beta_full[1]), 3),
            log_r_km_ci=[round(float(x), 3) for x in np.percentile(boot_betas_full[:, 1], [2.5, 97.5])],
            alt_km=round(float(beta_full[2]), 3),
            alt_km_ci=[round(float(x), 3) for x in np.percentile(boot_betas_full[:, 2], [2.5, 97.5])],
            is_jet=round(float(beta_full[3]), 3),
            is_jet_ci=[round(float(x), 3) for x in np.percentile(boot_betas_full[:, 3], [2.5, 97.5])],
            bg_10db=round(float(beta_full[4]), 3),
            bg_10db_ci=[round(float(x), 3) for x in np.percentile(boot_betas_full[:, 4], [2.5, 97.5])],
        ),
        beta_dist=dict(
            intercept=round(float(beta_dist[0]), 3),
            log_r_km=round(float(beta_dist[1]), 3),
            is_jet=round(float(beta_dist[2]), 3),
        ),
        r50_prop_km=round(r50_prop_km, 2),
        r50_prop_km_ci=[round(float(x), 2) for x in np.percentile(r50_boots, [2.5, 97.5])],
        step_replacements=dict(
            prop_lt_2500m=round(p_prop_lt25, 3),
            prop_lt_2500m_ci=[round(float(x), 3) for x in np.percentile(boot_prop_lt25, [2.5, 97.5])],
            prop_ge_2500m=round(p_prop_ge25, 3),
            prop_ge_2500m_ci=[round(float(x), 3) for x in np.percentile(boot_prop_ge25, [2.5, 97.5])],
            jet_lt_3000m=round(p_jet_lt30, 3),
            jet_lt_3000m_ci=[round(float(x), 3) for x in np.percentile(boot_jet_lt30, [2.5, 97.5])],
            jet_ge_3000m=round(p_jet_ge30, 3),
            jet_ge_3000m_ci=[round(float(x), 3) for x in np.percentile(boot_jet_ge30, [2.5, 97.5])],
        ),
        clock_offset=dict(
            between_site_sd_s=round(between_sd, 2),
            within_site_mad_s=round(within_mad, 2),
            per_site=site_off.to_dict(orient="records"),
        ),
        f0_by_type=f0_by_type,
    )
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--passes-csv", default="results/eclipse_pilot/passes.csv")
    ap.add_argument("--out-dir", default="results/eclipse_pilot")
    ap.add_argument("--data-dir", default="data/eclipse_pilot")
    ap.add_argument("--extract-passes", action="store_true", help="Re-extract passes.csv from cached 1h spectrograms")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    passes_csv = Path(args.passes_csv)
    if args.extract_passes or not passes_csv.is_file():
        df = extract_passes_from_cache(Path(args.data_dir), passes_csv)
        print(f"Extracted {len(df)} passes across {df['site'].nunique()} sites -> {passes_csv}")
    else:
        df = pd.read_csv(passes_csv)

    summary = analyze_passes(df, Path(args.out_dir), n_boot=args.n_boot)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
