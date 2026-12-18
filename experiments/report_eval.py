"""Fast, apples-to-apples statistical evaluation for the ORCS E4200 progress report.

Runs two clean analyses (all audio already cached locally, ~25 s total):
  1. NYC (noisy urban, 3 full hours of 81zxtE82Eik, < 5 km) vs A2O (quiet rural,
     8 cached hours across Townsville & Aroona on 2025-07-15, clock-locked, < 5 km):
     - Identical off-time control definition (24 shifts ±120..±1200 s inside the same hour)
     - Clean separation of propeller, rotorcraft, and jet (unknown ICAO types excluded)
     - Logistic regression choice model P(heard | distance, speed, quiet environment)
     - 5%-FPR clip-level hypothesis test (rank rule: beats all 24 off-time controls -> 1/25 = 4% FPR)
  2. Tail-flattening spatial profile (NYC Hour 0):
     - Narrow core (±12 s), standard (±25 s), and wide tail-inclusive (±60 s) across [-2 km, +2 km].
"""
from __future__ import annotations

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

from earshot.core.audio import FS, decode_audio
from earshot.core.doppler import predict_doppler
from earshot.core.score import time_scan
from earshot.core.tracks import load_tracks
from earshot.datasets.a2o import ADSB_DIR, AUDIO_DIR, list_recordings, load_sites
from .bench import OUT_DIR
from .dataset import ADSB_PATHS, AUDIO_PATH, CAM_LAT, CAM_LON, CLOCKS_CSV, MIC_XYZ, STREAM_ID
from .locate_audio import FAST_CFG, _medsub_spec, classify_type

REPORT_FIGS = Path("report/progress_2a/figures")
REPORT_JSON = OUT_DIR / "report_eval_v6.json"
CTRL_OFFSETS = np.concatenate([np.arange(-1200.0, -119.0, 90.0), np.arange(120.0, 1201.0, 90.0)])[:24]


def _fit_logit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MLE logistic regression returning (beta, se)."""
    def nll(b):
        z = np.clip(X @ b, -30.0, 30.0)
        return float(np.sum(np.log1p(np.exp(z)) - y * z))

    def grad(b):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30.0, 30.0)))
        return X.T @ (p - y)

    res = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    b = res.x
    p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30.0, 30.0)))
    W = np.clip(p * (1.0 - p), 1e-9, None)
    H = (X.T * W) @ X
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se


def _score_hour(
    env: str, site_label: str, audio: np.ndarray, w0: float, tracks: list, mic: np.ndarray, lock_clock: bool
) -> tuple[list[dict], dict]:
    """Score all passes < 5 km in one 1-hour recording against 24 off-time controls."""
    specs = {cls: _medsub_spec(audio, cfg) for cls, cfg in FAST_CFG.items()}
    c_passes = []
    for tr in tracks:
        if not (tr.aircraft_type or "").strip():
            continue
        s, _, tc = tr.cpa(mic)
        trel = (tc + s / 343.0) - w0
        if s <= 5000.0 and 35.0 <= trel <= 3565.0:
            c_passes.append((classify_type(tr.aircraft_type), tr, s, trel))

    if not c_passes:
        return [], {}

    # Optional recorder clock lock in [-20, +20] s (for field recorders with clock drift)
    dt_lock = 0.0
    if lock_clock:
        shifts_lock = np.arange(-20.0, 20.01, 0.5)
        z_comb = np.zeros(len(shifts_lock))
        for cls, tr, _, _ in c_passes:
            cfg, spec = FAST_CFG[cls], specs[cls]
            fidx, ratio, _ = predict_doppler(tr, mic, w0, spec.t, window_half_s=cfg["window"])
            if len(fidx) < 10:
                continue
            zs, _ = time_scan(spec, fidx, ratio, shifts_lock, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
            dz_c = np.where(np.isfinite(zs), zs - float(np.nanmedian(zs)), 0.0)
            z_comb += np.clip(dz_c, -5.0, 20.0)
        dt_lock = float(np.median(shifts_lock[z_comb >= float(np.max(z_comb)) - 1e-9]))

    # Score true clock (dt_lock) + 24 off-time controls
    all_shifts = np.concatenate([[dt_lock], CTRL_OFFSETS + dt_lock])
    z_clip_true = 0.0
    z_clip_ctrl = np.zeros(len(CTRL_OFFSETS))
    rows = []
    n_heard = 0
    for cls, tr, slant_m, _ in c_passes:
        cfg, spec = FAST_CFG[cls], specs[cls]
        fidx, ratio, _ = predict_doppler(tr, mic, w0, spec.t, window_half_s=cfg["window"])
        if len(fidx) < 10:
            continue
        zs, _ = time_scan(spec, fidx, ratio, all_shifts, f_lo=cfg["f_lo"], f_hi=cfg["f_hi"], n_harm=cfg["n_harm"])
        z0 = float(zs[0])
        ctrl = zs[1:]
        ok = np.isfinite(ctrl)
        if not np.isfinite(z0) or ok.sum() < 8:
            continue
        med = float(np.median(ctrl[ok]))
        sd = max(float(np.std(ctrl[ok])), 1e-6)
        dz = z0 - med
        snr = dz / sd
        # Heard if true score beats 95th percentile of its own 24 off-time controls AND snr >= 2.0
        heard = bool(z0 > float(np.percentile(ctrl[ok], 95)) and snr >= 2.0)
        if heard:
            n_heard += 1
        z_clip_true += float(np.clip(dz, -5.0, 20.0))
        z_clip_ctrl += np.where(ok, np.clip(ctrl - med, -5.0, 20.0), 0.0)

        dt_tr = np.diff(tr.t)
        dxy = np.linalg.norm(np.diff(tr.xyz[:, :2], axis=0), axis=1)
        gs_ms = float(np.median(dxy / np.maximum(dt_tr, 0.1))) if len(dt_tr) else 60.0
        rows.append(dict(
            env=env, site=site_label, hex=tr.hex, ac_type=tr.aircraft_type, cls=cls,
            slant_m=float(slant_m), gs_ms=gs_ms, z0=z0, dz=dz, snr=snr, heard=heard, dt_lock=dt_lock,
        ))

    rank_pass = bool(z_clip_true > float(np.max(z_clip_ctrl)))
    summary = dict(
        env=env, site=site_label, n_passes=len(rows), n_heard=n_heard, dt_lock=dt_lock,
        z_true=float(z_clip_true), z_ctrl_max=float(np.max(z_clip_ctrl)), accepted_at_4pct=rank_pass,
    )
    print(f"  {env:3s} {site_label:22s} | {len(rows):2d} passes, {n_heard:2d} heard ({100*n_heard/max(len(rows),1):4.0f}%) | "
          f"dt={dt_lock:+5.1f}s | Z={z_clip_true:5.1f} vs ctrl_max={np.max(z_clip_ctrl):5.1f} -> {'ACCEPT' if rank_pass else 'INCONC'}")
    return rows, summary


def eval_nyc_full_hours() -> tuple[list[dict], list[dict]]:
    """Evaluate 3 full hours of NYC 81zxtE82Eik (0-5 km slant) apples-to-apples with A2O."""
    cdf = pd.read_csv(CLOCKS_CSV)
    sub = cdf[cdf["id"] == STREAM_ID].sort_values("hour").iloc[:3]
    t0 = float(sub["start_unix"].min()) - 120.0
    t1 = float(sub["start_unix"].max()) + 3720.0
    tracks = load_tracks(ADSB_PATHS, CAM_LAT, CAM_LON, t0, t1, radius_km=6.0)
    rows, sums = [], []
    for _, r in sub.iterrows():
        h = int(r["hour"])
        w0 = float(r["start_unix"])
        audio = decode_audio(AUDIO_PATH, h * 3600.0, 3600.0, fs=FS)
        hr_rows, hr_sum = _score_hour("NYC", f"NYC-h{h}", audio, w0, tracks, MIC_XYZ, lock_clock=False)
        rows.extend(hr_rows)
        if hr_sum:
            sums.append(hr_sum)
    return rows, sums


def eval_a2o_cached() -> tuple[list[dict], list[dict]]:
    """Evaluate all cached 2025-07-15 A2O hours (Townsville 137/138/140 + Aroona 427/429)."""
    sites = load_sites()
    adsb = ADSB_DIR / "adsb_20250715_a2o.parquet"
    mic0 = np.array([0.0, 0.0, 2.0])
    rows, sums = [], []
    for opus in sorted(AUDIO_DIR.glob("site*_20250715_*.opus")):
        parts = opus.stem.split("_")
        sid = int(parts[0].replace("site", ""))
        w0 = float(parts[2])
        site = next(s for s in sites if s.site_id == sid)
        tracks = load_tracks([adsb], site.lat, site.lon, w0 - 120.0, w0 + 3720.0, radius_km=6.0)
        audio = decode_audio(opus, 0.0, 3600.0, fs=FS)
        hr_rows, hr_sum = _score_hour("A2O", f"{site.region.split()[0]}-{sid}", audio, w0, tracks, mic0, lock_clock=True)
        rows.extend(hr_rows)
        if hr_sum:
            sums.append(hr_sum)
    return rows, sums


def eval_tail_flattening() -> dict:
    """Measure spatial peak width along East offset [-2 km, +2 km] for 3 window widths on NYC Hour 0."""
    cdf = pd.read_csv(CLOCKS_CSV)
    row0 = cdf[(cdf["id"] == STREAM_ID) & (cdf["hour"] == 0)].iloc[0]
    start_utc = float(row0["start_unix"])
    audio = decode_audio(AUDIO_PATH, 0.0, 3600.0, fs=FS)
    spec_p = _medsub_spec(audio, FAST_CFG["prop"])
    tracks = load_tracks(ADSB_PATHS, CAM_LAT, CAM_LON, start_utc - 60, start_utc + 3660, radius_km=5.0)
    props = []
    for tr in tracks:
        if classify_type(tr.aircraft_type) != "prop":
            continue
        s, _, tc = tr.cpa(MIC_XYZ)
        trel = (tc + s / 343.0) - start_utc
        if s <= 3500.0 and 120.0 <= trel <= 3480.0:
            props.append(tr)

    dxs = np.linspace(-2000.0, 2000.0, 17)
    shifts = np.arange(-12.0, 12.01, 1.0)
    z0_i = int(np.argmin(np.abs(shifts)))
    profiles = {}
    for label, win_s in [("Core only (±12 s)", 12.0), ("Standard (±25 s)", 25.0), ("With tails (±60 s)", 60.0)]:
        vals = []
        for dx in dxs:
            mic = np.array([dx, 0.0, float(MIC_XYZ[2])])
            z_sum = 0.0
            for tr in props:
                fidx, ratio, _ = predict_doppler(tr, mic, start_utc, spec_p.t, window_half_s=win_s)
                if len(fidx) < 10:
                    continue
                zs, _ = time_scan(spec_p, fidx, ratio, shifts, f_lo=50.0, f_hi=300.0, n_harm=8)
                if np.isfinite(zs[z0_i]):
                    z_sum += float(zs[z0_i] - np.nanmedian(zs))
            vals.append(z_sum)
        arr = np.array(vals)
        peak = float(np.max(arr))
        norm = arr / max(peak, 1e-6)
        above = dxs[norm >= 0.5]
        fwhm_m = float(above[-1] - above[0]) if len(above) >= 2 else 0.0
        profiles[label] = dict(win_s=win_s, raw=arr.tolist(), norm=norm.tolist(), peak=peak, fwhm_m=fwhm_m)
        print(f"  Tail profile {label:20s}: peak={peak:5.1f}, FWHM={fwhm_m:6.0f} m, val@1km={norm[dxs==1000][0]:.2f}")
    return dict(dxs_m=dxs.tolist(), n_props=len(props), profiles=profiles)


def make_figures(nyc_rows: list[dict], a2o_rows: list[dict], tail_data: dict, logit_res: dict) -> None:
    REPORT_FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Hearing probability vs slant distance (NYC vs A2O + by aircraft type)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=180)
    ds = np.linspace(0.4, 5.0, 200)
    b = logit_res["pooled_beta"]  # [intercept, log(d_km), v_100, is_a2o]
    for env, is_a2o, col, lbl in [("NYC", 0.0, "#1f4e79", "NYC urban (noisy)"), ("A2O", 1.0, "#2e7d32", "A2O rural (quiet)")]:
        sub = nyc_rows if env == "NYC" else a2o_rows
        v_typ = float(np.median([r["gs_ms"] for r in sub])) / 100.0
        eta = b[0] + b[1] * np.log(ds) + b[2] * v_typ + b[3] * is_a2o
        p = 1.0 / (1.0 + np.exp(-eta))
        ax1.plot(ds, p * 100.0, color=col, lw=2.3, label=lbl)
        bins = [(0.0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5.0)]
        bx, by = [], []
        for lo, hi in bins:
            pts = [r["heard"] for r in sub if lo <= r["slant_m"] / 1000.0 < hi]
            if len(pts) >= 3:
                bx.append(0.5 * (lo + hi))
                by.append(100.0 * np.mean(pts))
        ax1.scatter(bx, by, color=col, s=48, zorder=5, edgecolors="white", lw=0.8)
    ax1.axhline(50.0, color="#888", ls=":", lw=1.0)
    ax1.set_xlabel("Slant distance at closest approach (km)")
    ax1.set_ylabel("Probability aircraft is heard (%)")
    ax1.set_title("A. Quiet rural sensors hear aircraft farther away", fontweight="bold")
    ax1.set_xlim(0.3, 5.1)
    ax1.set_ylim(-3, 105)
    ax1.legend(loc="upper right", frameon=False)
    ax1.grid(True, ls=":", alpha=0.45)

    classes = ["prop", "rotor", "jet"]
    cls_lbls = ["Propeller", "Rotorcraft", "Jet"]
    x = np.arange(len(classes))
    w = 0.34
    nyc_rates = [100.0 * np.mean([r["heard"] for r in nyc_rows if r["cls"] == c]) if any(r["cls"] == c for r in nyc_rows) else 0.0 for c in classes]
    a2o_rates = [100.0 * np.mean([r["heard"] for r in a2o_rows if r["cls"] == c]) if any(r["cls"] == c for r in a2o_rows) else 0.0 for c in classes]
    nyc_n = [sum(r["cls"] == c for r in nyc_rows) for c in classes]
    a2o_n = [sum(r["cls"] == c for r in a2o_rows) for c in classes]
    b1 = ax2.bar(x - w / 2, nyc_rates, w, color="#1f4e79", label="NYC urban (<5 km)")
    b2 = ax2.bar(x + w / 2, a2o_rates, w, color="#2e7d32", label="A2O rural (<5 km)")
    for bars, ns in [(b1, nyc_n), (b2, a2o_n)]:
        for bar, n in zip(bars, ns):
            if n == 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, 2.0, "n=0", ha="center", va="bottom", fontsize=8.0, color="#666")
            else:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%\n(n={n})", ha="center", va="bottom", fontsize=8.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cls_lbls)
    ax2.set_ylabel("Passes heard within 5 km (%)")
    ax2.set_ylim(0, 115)
    ax2.set_title("B. Hearing rate by aircraft type (separated)", fontweight="bold")
    ax2.legend(loc="upper right", frameon=False)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(REPORT_FIGS / "fig_v6_nyc_vs_a2o_logit.png", dpi=180)
    plt.close(fig)

    # Figure 2: Tail-flattening spatial profile
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=180)
    dxs_km = np.array(tail_data["dxs_m"]) / 1000.0
    for lbl, col, ls, lw in [
        ("Core only (±12 s)", "#c62828", "-", 2.4),
        ("Standard (±25 s)", "#ef6c00", "--", 2.0),
        ("With tails (±60 s)", "#1565c0", "-", 2.4),
    ]:
        p = tail_data["profiles"][lbl]
        ax.plot(dxs_km, p["norm"], color=col, ls=ls, lw=lw,
                label=f"{lbl}  (half-max width = {p['fwhm_m']/1000:.2f} km)")
    ax.axvline(0.0, color="#333", ls=":", lw=1.0)
    ax.axhline(0.5, color="#888", ls=":", lw=0.9)
    ax.set_xlabel("Horizontal distance from true microphone (km)")
    ax.set_ylabel("Normalized match score (fraction of peak)")
    ax.set_title("Including flyby tails flattens the spatial map for coarse search", fontweight="bold")
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-0.1, 1.08)
    ax.legend(loc="lower center", frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(True, ls=":", alpha=0.45)
    fig.tight_layout()
    fig.savefig(REPORT_FIGS / "fig_v6_tail_flattening.png", dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print("1. Evaluating NYC full hours (< 5 km, 24 off-time controls)...")
    nyc_rows, nyc_hours = eval_nyc_full_hours()
    print(f"   NYC total: {len(nyc_rows)} passes, {sum(r['heard'] for r in nyc_rows)} heard ({100*np.mean([r['heard'] for r in nyc_rows]):.1f}%)")

    print("\n2. Evaluating A2O cached quiet rural hours (< 5 km, clock-locked, 24 off-time controls)...")
    a2o_rows, a2o_hours = eval_a2o_cached()
    print(f"   A2O total: {len(a2o_rows)} passes, {sum(r['heard'] for r in a2o_rows)} heard ({100*np.mean([r['heard'] for r in a2o_rows]):.1f}%)")

    all_rows = nyc_rows + a2o_rows
    X = np.column_stack([
        np.ones(len(all_rows)),
        np.log(np.maximum([r["slant_m"] / 1000.0 for r in all_rows], 0.1)),
        np.array([r["gs_ms"] / 100.0 for r in all_rows]),
        np.array([1.0 if r["env"] == "A2O" else 0.0 for r in all_rows]),
    ])
    y = np.array([1.0 if r["heard"] else 0.0 for r in all_rows])
    b, se = _fit_logit(X, y)
    names = ["intercept", "log_dist_km", "speed_100ms", "is_a2o_quiet"]
    print("\n3. Pooled Logistic Regression P(heard | distance, speed, quiet environment):")
    for nm, bi, si in zip(names, b, se):
        print(f"   {nm:15s}: beta={bi:+.3f} (SE={si:.3f}), OR={math.exp(bi):.2f}, 95% CI=[{bi-1.96*si:+.2f}, {bi+1.96*si:+.2f}]")

    for env, sub in [("NYC", nyc_rows), ("A2O", a2o_rows)]:
        print(f"\n   {env} breakdown:")
        for lo, hi in [(0, 2000), (2000, 3500), (3500, 5001)]:
            pts = [r["heard"] for r in sub if lo <= r["slant_m"] < hi]
            if pts:
                print(f"     {lo/1000:.1f}-{hi/1000:.1f} km: {sum(pts)}/{len(pts)} ({100*np.mean(pts):.1f}%)")
        for c in ("prop", "rotor", "jet"):
            pts = [r["heard"] for r in sub if r["cls"] == c]
            if pts:
                print(f"     {c:5s}: {sum(pts)}/{len(pts)} ({100*np.mean(pts):.1f}%)")

    print("\n4. Running tail-flattening spatial profile (NYC Hour 0)...")
    tail_data = eval_tail_flattening()

    logit_res = dict(names=names, pooled_beta=b.tolist(), pooled_se=se.tolist())
    make_figures(nyc_rows, a2o_rows, tail_data, logit_res)

    out = dict(
        wall_s=time.perf_counter() - t0,
        nyc_n=len(nyc_rows), nyc_heard=sum(r["heard"] for r in nyc_rows), nyc_hours=nyc_hours,
        a2o_n=len(a2o_rows), a2o_heard=sum(r["heard"] for r in a2o_rows), a2o_hours=a2o_hours,
        logit=logit_res,
        nyc_by_cls={c: [sum(r["heard"] for r in nyc_rows if r["cls"] == c), sum(r["cls"] == c for r in nyc_rows)] for c in ("prop", "rotor", "jet")},
        a2o_by_cls={c: [sum(r["heard"] for r in a2o_rows if r["cls"] == c), sum(r["cls"] == c for r in a2o_rows)] for c in ("prop", "rotor", "jet")},
        tail_data=tail_data,
    )
    REPORT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nDone in {out['wall_s']:.1f} s -> {REPORT_JSON}")


if __name__ == "__main__":
    main()
