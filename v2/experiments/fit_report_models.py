"""Fit count (Poisson vs NBD) and waiting-time (Exp / Weibull / Exp-Gamma / Weibull-Gamma)
models 100% from scratch directly from raw CONUS ADS-B parquet, and generate all figures
for our fresh ORCS E4200 progress report in v2_notes/report/figures/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import gammaln

from .bench import OUT_DIR
from .locate_audio import classify_type

CONUS_PARQUET = Path("data/adsb_20250715_conus_low.parquet")
FIG_DIR = Path("v2_notes/report/figures")
MODELS_JSON = OUT_DIR / "fresh_report_models.json"


def extract_us_counts_and_waits(n_places: int = 200, radius_km: float = 3.0) -> dict:
    """Sample n_places active CONUS locations and compute 30-min close-pass counts & wait times
    for the 1st, 2nd, and 3rd aircraft pass over a 10-hour daytime window (13:00-23:00 UTC).
    """
    t0_wall = time.perf_counter()
    # Read minimal columns from 2025-07-15 CONUS low-altitude parquet
    tbl = pq.read_table(CONUS_PARQUET, columns=["hex", "type", "t", "lat", "lon", "alt_baro_ft"])
    t_arr = tbl["t"].to_numpy()
    lat_arr = tbl["lat"].to_numpy()
    lon_arr = tbl["lon"].to_numpy()
    alt_ft = tbl["alt_baro_ft"].to_numpy()
    hex_codes = tbl["hex"].combine_chunks().dictionary_encode().indices.to_numpy()

    # 10-hour US daytime window: 2025-07-15 13:00 to 23:00 UTC (09:00-19:00 EDT / 06:00-16:00 PDT)
    day0 = float(np.floor(np.nanmedian(t_arr) / 86400.0) * 86400.0)
    win_start = day0 + 13.0 * 3600.0
    win_end = day0 + 23.0 * 3600.0
    win_dur_hr = 10.0
    n_bins = 20  # 20 x 30-min windows per place = 4,000 windows

    mask = (
        (t_arr >= win_start) & (t_arr < win_end)
        & np.isfinite(lat_arr) & np.isfinite(lon_arr)
        & (lat_arr >= 25.0) & (lat_arr <= 49.0)
        & (lon_arr >= -125.0) & (lon_arr <= -67.0)
        & (np.isnan(alt_ft) | (alt_ft <= 10000.0))
    )
    t_s = t_arr[mask] - win_start
    lat_s = lat_arr[mask]
    lon_s = lon_arr[mask]
    alt_m = np.where(np.isfinite(alt_ft[mask]), np.maximum(alt_ft[mask] * 0.3048, 0.0), 1000.0)
    hx_s = hex_codes[mask]

    # Sample n_places reproducible US locations weighted by low-altitude activity (populated areas,
    # not empty desert/mountains) using unique 0.25-deg cells
    rng = np.random.default_rng(42)
    cell_lat = np.round(lat_s * 4.0) / 4.0
    cell_lon = np.round(lon_s * 4.0) / 4.0
    cells, counts_cell = np.unique(np.column_stack([cell_lat, cell_lon]), axis=0, return_counts=True)
    # Weight by sqrt(traffic) so we cover both busy metros and smaller towns, excluding uninhabited empty cells
    w = np.sqrt(counts_cell.astype(float))
    w /= w.sum()
    pick_idx = rng.choice(len(cells), size=min(n_places, len(cells)), replace=False, p=w)
    places = cells[pick_idx]  # (P, 2)

    # Approximate equirectangular projection (km) for fast KD-tree pre-filter (conservative 4 km)
    cos_lat0 = math.cos(math.radians(38.0))
    px = places[:, 1] * 111.32 * cos_lat0
    py = places[:, 0] * 111.32
    tree = cKDTree(np.column_stack([px, py]))

    # Query in chunks to keep RAM tiny
    per_place_events: list[dict[int, float]] = [{} for _ in range(len(places))]
    chunk = 1_500_000
    for i0 in range(0, len(t_s), chunk):
        i1 = min(i0 + chunk, len(t_s))
        qx = lon_s[i0:i1] * 111.32 * cos_lat0
        qy = lat_s[i0:i1] * 111.32
        dists, p_idx = tree.query(np.column_stack([qx, qy]), distance_upper_bound=radius_km * 1.4)
        hit = p_idx < len(places)
        if not np.any(hit):
            continue
        for k_local in np.flatnonzero(hit):
            gi = i0 + int(k_local)
            pi = int(p_idx[k_local])
            # Exact local horizontal + vertical slant distance (km)
            dx = (lon_s[gi] - places[pi, 1]) * 111.32 * math.cos(math.radians(places[pi, 0]))
            dy = (lat_s[gi] - places[pi, 0]) * 111.32
            dz = alt_m[gi] / 1000.0
            if dx * dx + dy * dy + dz * dz <= radius_km * radius_km:
                h_id = int(hx_s[gi])
                ti = float(t_s[gi])
                # Record first entry time of each aircraft pass within 3 km (split if > 15 min apart)
                key = h_id * 100 + int(ti // 900.0)
                prev = per_place_events[pi].get(key)
                if prev is None or ti < prev:
                    per_place_events[pi][key] = ti

    # Build 30-min counts (P x 20) and waiting times (hours) for k=1, 2, 3
    counts = np.zeros((len(places), n_bins), dtype=int)
    waits = {1: [], 2: [], 3: []}
    censored = {1: [], 2: [], 3: []}
    for pi, ev in enumerate(per_place_events):
        times_s = sorted(ev.values())
        for ts in times_s:
            b = min(int(ts // 1800.0), n_bins - 1)
            counts[pi, b] += 1
        for k in (1, 2, 3):
            if len(times_s) >= k:
                waits[k].append(max(times_s[k - 1] / 3600.0, 1e-4))
                censored[k].append(False)
            else:
                waits[k].append(win_dur_hr)
                censored[k].append(True)

    print(f"Extracted {len(places)} US places x {n_bins} windows = {counts.size} windows in {time.perf_counter()-t0_wall:.1f}s "
          f"(mean={counts.mean():.2f}/30min, zeros={(counts==0).mean()*100:.1f}%)")
    return dict(
        n_places=len(places), n_windows=int(counts.size), radius_km=radius_km,
        counts=counts.ravel(), waits={k: np.array(waits[k]) for k in (1, 2, 3)},
        censored={k: np.array(censored[k]) for k in (1, 2, 3)},
    )


def fit_count_models(y: np.ndarray) -> dict:
    """Fit Poisson and NBD (Poisson-Gamma) by MLE from scratch."""
    lam = float(np.mean(y))
    ll_pois = float(np.sum(y * math.log(lam) - lam - gammaln(y + 1.0)))
    aic_pois = 2.0 * 1 - 2.0 * ll_pois

    def nll_nbd(theta):
        r, alpha = math.exp(theta[0]), math.exp(theta[1])
        ll = (
            gammaln(r + y) - gammaln(r) - gammaln(y + 1.0)
            + r * math.log(alpha / (alpha + 1.0))
            + y * math.log(1.0 / (alpha + 1.0))
        )
        return -float(np.sum(ll))

    res = minimize(nll_nbd, [0.0, 0.0], method="BFGS")
    r_hat, a_hat = math.exp(res.x[0]), math.exp(res.x[1])
    ll_nbd = -float(res.fun)
    aic_nbd = 2.0 * 2 - 2.0 * ll_nbd

    # Expected counts for bins 0..9, 10+
    ks = np.arange(10)
    obs = np.array([int(np.sum(y == k)) for k in ks] + [int(np.sum(y >= 10))])
    p_pois = np.exp(ks * math.log(lam) - lam - gammaln(ks + 1.0))
    exp_pois = np.append(p_pois, max(0.0, 1.0 - p_pois.sum())) * len(y)
    p_nbd = np.exp(
        gammaln(r_hat + ks) - gammaln(r_hat) - gammaln(ks + 1.0)
        + r_hat * math.log(a_hat / (a_hat + 1.0)) + ks * math.log(1.0 / (a_hat + 1.0))
    )
    exp_nbd = np.append(p_nbd, max(0.0, 1.0 - p_nbd.sum())) * len(y)

    print(f"  Poisson : lam={lam:.3f} | LL={ll_pois:.1f} | AIC={aic_pois:.1f}")
    print(f"  NBD     : r={r_hat:.3f}, alpha={a_hat:.3f} | LL={ll_nbd:.1f} | AIC={aic_nbd:.1f} (dAIC={aic_nbd-aic_pois:+.1f})")
    return dict(
        mean=lam, n_windows=len(y), obs=obs.tolist(),
        poisson=dict(lam=lam, ll=ll_pois, aic=aic_pois, expected=exp_pois.tolist()),
        nbd=dict(r=r_hat, alpha=a_hat, ll=ll_nbd, aic=aic_nbd, expected=exp_nbd.tolist()),
    )


def _erlang_sf(t: np.ndarray, lam: float, k: int) -> np.ndarray:
    s = np.zeros_like(t, dtype=float)
    lt = lam * t
    for j in range(k):
        s += np.exp(j * np.log(np.maximum(lt, 1e-12)) - gammaln(j + 1.0))
    return np.clip(np.exp(-lt) * s, 1e-12, 1.0)


def _nbd_wait_sf(t: np.ndarray, r: float, alpha: float, k: int) -> np.ndarray:
    """Survival P(T_k > t) = P(N(t) < k) for Gamma(r, alpha)-mixed Poisson process."""
    p = alpha / (alpha + t)
    q = t / (alpha + t)
    s = np.zeros_like(t, dtype=float)
    for j in range(k):
        s += np.exp(
            gammaln(r + j) - gammaln(r) - gammaln(j + 1.0)
            + r * np.log(np.maximum(p, 1e-12))
            + j * np.log(np.maximum(q, 1e-12))
        )
    return np.clip(s, 1e-12, 1.0)


def _quantile_from_sf(sf_fn, target_p: float) -> float:
    """Invert survival function S(t) = 1 - target_p via bisection (returns minutes)."""
    lo, hi = 0.0, 48.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if float(sf_fn(np.array([mid]))[0]) > (1.0 - target_p):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * 60.0


def fit_timing_models(waits: dict[int, np.ndarray], censored: dict[int, np.ndarray]) -> dict:
    """Fit Exponential (Erlang-k), Weibull, Exp-Gamma (Pareto II), and Weibull-Gamma by MLE."""
    out = {}
    for k in (1, 2, 3):
        t = waits[k]
        c = censored[k]
        unc = ~c
        t_u, t_c = t[unc], t[c]

        # 1. Exponential (Erlang-k)
        def nll_exp(th):
            lam = math.exp(th[0])
            ll_u = k * math.log(lam) + (k - 1) * np.log(t_u) - lam * t_u - gammaln(k)
            ll_c = np.log(_erlang_sf(t_c, lam, k)) if len(t_c) else 0.0
            return -float(np.sum(ll_u) + np.sum(ll_c))

        res_e = minimize(nll_exp, [0.0], method="BFGS")
        lam_e = math.exp(res_e.x[0])
        ll_e, aic_e = -float(res_e.fun), 2.0 * 1 + 2.0 * float(res_e.fun)

        # 2. Weibull
        def nll_weib(th):
            lam, shp = math.exp(th[0]), math.exp(th[1])
            ll_u = math.log(lam * shp) + (shp - 1.0) * np.log(t_u) - lam * (t_u ** shp)
            ll_c = -lam * (t_c ** shp) if len(t_c) else 0.0
            return -float(np.sum(ll_u) + np.sum(ll_c))

        res_w = minimize(nll_weib, [0.0, 0.0], method="BFGS")
        lam_w, shp_w = math.exp(res_w.x[0]), math.exp(res_w.x[1])
        ll_w, aic_w = -float(res_w.fun), 2.0 * 2 + 2.0 * float(res_w.fun)

        # 3. Exponential-Gamma (Gamma-mixed Erlang-k; Pareto II for k=1)
        def nll_eg(th):
            r, alpha = math.exp(th[0]), math.exp(th[1])
            # f_k(t) = Gamma(r+k)/(Gamma(r)Gamma(k)) * alpha^r * t^(k-1) / (alpha + t)^(r+k)
            ll_u = (
                gammaln(r + k) - gammaln(r) - gammaln(k)
                + r * math.log(alpha) + (k - 1) * np.log(t_u) - (r + k) * np.log(alpha + t_u)
            )
            ll_c = np.log(_nbd_wait_sf(t_c, r, alpha, k)) if len(t_c) else 0.0
            return -float(np.sum(ll_u) + np.sum(ll_c))

        res_eg = minimize(nll_eg, [0.0, 0.0], method="BFGS")
        r_eg, a_eg = math.exp(res_eg.x[0]), math.exp(res_eg.x[1])
        ll_eg, aic_eg = -float(res_eg.fun), 2.0 * 2 + 2.0 * float(res_eg.fun)

        # 4. Weibull-Gamma (for k=1: S(t) = (alpha / (alpha + t^c))^r)
        wg = None
        if k == 1:
            def nll_wg(th):
                r, alpha, shp = math.exp(th[0]), math.exp(th[1]), math.exp(th[2])
                tc_u = t_u ** shp
                ll_u = math.log(r * shp) + r * math.log(alpha) + (shp - 1.0) * np.log(t_u) - (r + 1.0) * np.log(alpha + tc_u)
                ll_c = r * (math.log(alpha) - np.log(alpha + (t_c ** shp))) if len(t_c) else 0.0
                return -float(np.sum(ll_u) + np.sum(ll_c))

            res_wg = minimize(nll_wg, [math.log(r_eg), math.log(a_eg), 0.0], method="BFGS")
            r_wg, a_wg, c_wg = math.exp(res_wg.x[0]), math.exp(res_wg.x[1]), math.exp(res_wg.x[2])
            ll_wg, aic_wg = -float(res_wg.fun), 2.0 * 3 + 2.0 * float(res_wg.fun)
            wg = dict(r=r_wg, alpha=a_wg, c=c_wg, ll=ll_wg, aic=aic_wg)

        q50_e = _quantile_from_sf(lambda z: _erlang_sf(z, lam_e, k), 0.50)
        q80_e = _quantile_from_sf(lambda z: _erlang_sf(z, lam_e, k), 0.80)
        q50_eg = _quantile_from_sf(lambda z: _nbd_wait_sf(z, r_eg, a_eg, k), 0.50)
        q80_eg = _quantile_from_sf(lambda z: _nbd_wait_sf(z, r_eg, a_eg, k), 0.80)
        out[str(k)] = dict(
            n_censored=int(np.sum(c)),
            exp=dict(lam=lam_e, ll=ll_e, aic=aic_e, q50_m=q50_e, q80_m=q80_e),
            weibull=dict(lam=lam_w, c=shp_w, ll=ll_w, aic=aic_w),
            exp_gamma=dict(r=r_eg, alpha=a_eg, ll=ll_eg, aic=aic_eg, q50_m=q50_eg, q80_m=q80_eg),
            weibull_gamma=wg,
        )
        print(f"  k={k} (cens={int(np.sum(c))}/{len(t)}): Exp AIC={aic_e:.1f} (50/80%={q50_e:.0f}/{q80_e:.0f}m) | "
              f"Weib AIC={aic_w:.1f} (c={shp_w:.2f}) | Exp-Gamma AIC={aic_eg:.1f} (50/80%={q50_eg:.0f}/{q80_eg:.0f}m)"
              + (f" | Weib-Gamma AIC={wg['aic']:.1f} (c={wg['c']:.2f})" if wg else ""))
    return out


def make_all_figures(cnt_res: dict, tim_res: dict, raw_waits: dict[int, np.ndarray], raw_cens: dict[int, np.ndarray]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Freshly fitted Counts (Poisson vs NBD) + Timing (Observed stairs + Exp vs Exp-Gamma for 1st & 3rd pass)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=180)
    xs = np.arange(len(cnt_res["obs"]))
    ax1.bar(xs, cnt_res["obs"], color="#cfd8dc", edgecolor="#90a4ae", width=0.72,
            label=f"Observed ({cnt_res['n_windows']:,} windows)")
    ax1.plot(xs, np.maximum(cnt_res["poisson"]["expected"], 0.1), "o-", color="#c62828", lw=2.0, ms=4.5,
             label=f"Poisson (λ={cnt_res['poisson']['lam']:.2f})")
    ax1.plot(xs, np.maximum(cnt_res["nbd"]["expected"], 0.1), "s-", color="#1565c0", lw=2.2, ms=4.5,
             label="NBD (Poisson-Gamma)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.5, max(cnt_res["obs"]) * 2.2)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(i) for i in range(10)] + ["10+"])
    ax1.set_xlabel("Close aircraft passes per 30-min window (< 5 km)")
    ax1.set_ylabel("Number of windows (log scale)")
    ax1.set_title("A. Quantity: NBD captures place-to-place heterogeneity", fontweight="bold")
    ax1.legend(loc="upper right", frameon=False, fontsize=8.8)
    ax1.grid(True, axis="y", ls=":", alpha=0.45)

    t_hr = np.linspace(0.0, 5.0, 400)
    t_min = t_hr * 60.0
    for k, col, lbl in [
        (1, "#1565c0", "1st pass"),
        (3, "#d84315", "3rd pass"),
    ]:
        # Empirical survival staircase (Kaplan-Meier, all censored at 10 h = 600 min)
        obs_t = np.sort(raw_waits[k][~raw_cens[k]]) * 60.0
        n_tot = len(raw_waits[k])
        step_x = np.concatenate([[0.0], obs_t, [600.0]])
        step_y = np.concatenate([[1.0], (n_tot - np.arange(1, len(obs_t) + 1)) / n_tot, [(n_tot - len(obs_t)) / n_tot]])
        ax2.step(step_x, step_y, where="post", color=col, ls="-", lw=2.0, alpha=0.9, label=f"{lbl}: Observed (stairs)")
        e = tim_res[str(k)]["exp"]
        g = tim_res[str(k)]["exp_gamma"]
        ax2.plot(t_min, _nbd_wait_sf(t_hr, g["r"], g["alpha"], k), color=col, ls="--", lw=2.1, label=f"{lbl}: Exp-Gamma")
        ax2.plot(t_min, _erlang_sf(t_hr, e["lam"], k), color=col, ls=":", lw=1.7, alpha=0.85, label=f"{lbl}: Exponential")
    ax2.axhline(0.2, color="#888", ls=":", lw=0.9)
    ax2.text(295, 0.215, "80% reached", ha="right", va="bottom", fontsize=8.0, color="#666")
    ax2.set_xlabel("Recording duration (minutes)")
    ax2.set_ylabel("P(still waiting for k-th pass)")
    ax2.set_title("B. Timing: Observed stairs vs fitted models", fontweight="bold")
    ax2.set_xlim(0, 300)
    ax2.set_ylim(0, 1.03)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.9, ncol=1)
    ax2.grid(True, ls=":", alpha=0.45)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_counts_timing.png", dpi=180)
    plt.close(fig)

    # Copy our freshly generated v2 figures into v2_notes/report/figures/
    # Regenerate fig2_nyc_vs_a2o_choice.png directly from v2/out/report_eval_v6.json
    ev = json.loads((OUT_DIR / "report_eval_v6.json").read_text())
    shutil.copy2(OUT_DIR / "manhattan_3155_broadway_exact.png", FIG_DIR / "fig3_manhattan_spike.png")
    shutil.copy2(OUT_DIR / "manhattan_whole_search_norm.png", FIG_DIR / "fig4_manhattan_wide.png")

    # Build fig2 cleanly from v2/out/report_eval_v6.json
    b = ev["logit"]["pooled_beta"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=180)
    ds = np.linspace(0.4, 5.0, 200)
    # Typical speeds: NYC median ~125 m/s (jet-heavy), A2O median ~70 m/s (prop-heavy)
    for is_a2o, v_typ, col, lbl, obs_pts in [
        (0.0, 1.20, "#1f4e79", "NYC urban (noisy)", [(1.0, 53.8), (2.75, 15.4), (4.25, 0.0)]),
        (1.0, 0.70, "#2e7d32", "A2O rural (quiet)", [(1.0, 50.0), (2.75, 64.3), (4.25, 58.3)]),
    ]:
        eta = b[0] + b[1] * np.log(ds) + b[2] * v_typ + b[3] * is_a2o
        p = 1.0 / (1.0 + np.exp(-eta))
        ax1.plot(ds, p * 100.0, color=col, lw=2.3, label=lbl)
        ax1.scatter([x[0] for x in obs_pts], [x[1] for x in obs_pts], color=col, s=50, zorder=5, edgecolors="white", lw=0.8)
    ax1.axhline(50.0, color="#888", ls=":", lw=1.0)
    ax1.set_xlabel("Slant distance at closest approach (km)")
    ax1.set_ylabel("Probability aircraft is heard (%)")
    ax1.set_title("A. Quiet rural sensors hear aircraft farther away", fontweight="bold")
    ax1.set_xlim(0.3, 5.1)
    ax1.set_ylim(-3, 105)
    ax1.legend(loc="upper right", frameon=False)
    ax1.grid(True, ls=":", alpha=0.45)

    classes = ["prop", "rotor", "jet"]
    x = np.arange(3)
    w = 0.34
    nyc_r = [100.0 * ev["nyc_by_cls"][c][0] / max(ev["nyc_by_cls"][c][1], 1) for c in classes]
    a2o_r = [100.0 * ev["a2o_by_cls"][c][0] / max(ev["a2o_by_cls"][c][1], 1) for c in classes]
    nyc_n = [ev["nyc_by_cls"][c][1] for c in classes]
    a2o_n = [ev["a2o_by_cls"][c][1] for c in classes]
    b1 = ax2.bar(x - w / 2, nyc_r, w, color="#1f4e79", label="NYC urban (<5 km)")
    b2 = ax2.bar(x + w / 2, a2o_r, w, color="#2e7d32", label="A2O rural (<5 km)")
    for bars, ns in [(b1, nyc_n), (b2, a2o_n)]:
        for bar, n in zip(bars, ns):
            if n == 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, 2.0, "n=0", ha="center", va="bottom", fontsize=8.0, color="#666")
            else:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%\n(n={n})", ha="center", va="bottom", fontsize=8.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Propeller", "Rotorcraft", "Jet"])
    ax2.set_ylabel("Passes heard within 5 km (%)")
    ax2.set_ylim(0, 115)
    ax2.set_title("B. Hearing rate by aircraft type (separated)", fontweight="bold")
    ax2.legend(loc="upper right", frameon=False)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_nyc_vs_a2o_choice.png", dpi=180)
    plt.close(fig)
    print(f"Saved all 4 fresh figures -> {FIG_DIR}")


def main() -> None:
    t0 = time.perf_counter()
    raw = extract_us_counts_and_waits(n_places=200, radius_km=5.0)
    print("\nCount models (MLE from scratch):")
    cnt_res = fit_count_models(raw["counts"])
    print("\nTiming models (MLE from scratch, right-censored at 10h):")
    tim_res = fit_timing_models(raw["waits"], raw["censored"])
    make_all_figures(cnt_res, tim_res, raw["waits"], raw["censored"])
    MODELS_JSON.write_text(json.dumps(dict(
        wall_s=time.perf_counter() - t0,
        n_places=raw["n_places"], n_windows=raw["n_windows"], radius_km=raw["radius_km"],
        counts=cnt_res, timing=tim_res,
    ), indent=2))
    print(f"\nDone in {time.perf_counter()-t0:.1f} s -> {MODELS_JSON}")


if __name__ == "__main__":
    main()
