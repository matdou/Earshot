"""T7: Are close-flyby counts Poisson? Dispersion of distinct close prop flybys per 30 min.

Counts, on the T6 10 km CONUS grid with height above ground (T6's terrain grid), the distinct prop / rotor /
unknown aircraft within 2.5 km slant range of each cell centre in every 30 min window of local time, for the three
days. Then, on 200 cells drawn at random (stratified by region) among cells with a mean >= 0.5 per 30 min over the
08:00-18:00 local windows of the three days (60 windows per cell):
  - per cell: dispersion index variance / mean with a 2-hour block-bootstrap interval, the Poisson dispersion test,
    and a negative binomial (var = mu + alpha mu^2) fit with a likelihood-ratio test against Poisson;
  - pooled: a common alpha with cell-specific means (interval by bootstrap over cells, i.e. each cell's windows are
    one cluster), and the same with cell x hour-of-day means and cell x day means (does the hour explain it?);
  - P(>= 2 per 30 min) at the same mean under Poisson, under the fitted NB, and observed;
  - T6's share table redone: share of CONUS (cell, window) with >= 1 / 2 / 4 close props, observed directly,
    implied by Poisson from each cell's mean, implied by NB, and T6's own definition (30-min mean >= k).

Local time is UTC + round(lon / 15) h (standard time, as in T6). Counts only see ADS-B positions inside the 2.5 km
circle; a fast aircraft crossing it between two reports is missed (same as T6).

Usage:
  python scripts/flyby_dispersion.py --out results/exposure
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import chi2, nbinom, poisson

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from earshot.adsb import engine_class, load_day  # noqa: E402
from earshot.traffic import project  # noqa: E402
from exposure_map import (DLAT, DLON, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, R_SLANT_M, load_conus_elevation_grid,  # noqa: E402
                          tile_masks)

DAYS = [("2025-07-15", "data/adsb_20250715_conus_low.parquet"),
        ("2025-07-12", "data/adsb_20250712_conus_low.parquet"),
        ("2025-01-15", "data/adsb_20250115_conus_low.parquet")]
W0, W1 = 16, 36          # 30-min windows 08:00-18:00 local (indices of the 48 per day)
N_CELLS, MIN_MEAN, SEED = 200, 0.5, 2026
BLOCK = 4                # windows per bootstrap block (2 h)
REGIONS = ("west", "central", "northeast", "southeast")


def region_of(lat, lon):
    if lon < -104.0:
        return "west"
    if lon < -87.0:
        return "central"
    return "northeast" if lat >= 37.0 else "southeast"


def count_close_30min(lat, lon, t, z, hexc, lats, lons):
    """(ny, nx, 48) distinct aircraft per local 30-min window within R_SLANT_M slant range of each cell centre; each point
    is tested against its own cell's centre, in tiles of grid rows chosen by that cell (each point in one tile)."""
    ny, nx = len(lats), len(lons)
    iy = np.clip(np.rint((lat - LAT_MIN) / DLAT).astype(np.int32), 0, ny - 1)
    ix = np.clip(np.rint((lon - LON_MIN) / DLON).astype(np.int32), 0, nx - 1)
    counts = np.zeros(ny * nx * 48, np.int32)
    for m in tile_masks(iy, ny):
        if not m.any():
            continue
        clat, clon = lats[iy[m]], lons[ix[m]]
        dx, dy = project(lat[m], lon[m], clat, clon)
        hit = np.sqrt(dx * dx + dy * dy + np.maximum(0.0, z[m] - 1.5) ** 2) <= R_SLANT_M
        if not hit.any():
            continue
        loc_s = (t[m][hit] + np.rint(clon[hit] / 15.0) * 3600.0) % 86400.0
        win = np.floor(loc_s / 1800.0).astype(np.int64)
        cid = ((iy[m][hit].astype(np.int64) * nx + ix[m][hit]) * 48 + win)
        u = np.unique(np.stack([cid, hexc[m][hit]], 1), axis=0)
        counts += np.bincount(u[:, 0], minlength=ny * nx * 48).astype(np.int32)
    return counts.reshape(ny, nx, 48)


def counts_30min(pq_path, elev_grid):
    """(ny, nx, 48) distinct close props per local 30-min window, and the CONUS airspace mask (as T6)."""
    lats = np.arange(LAT_MIN, LAT_MAX + 1e-6, DLAT)
    lons = np.arange(LON_MIN, LON_MAX + 1e-6, DLON)
    ny, nx = len(lats), len(lons)
    df = load_day(str(pq_path))
    df = df[(df["lat"] >= LAT_MIN - 0.1) & (df["lat"] <= LAT_MAX + 0.1) &
            (df["lon"] >= LON_MIN - 0.1) & (df["lon"] <= LON_MAX + 0.1)]
    non_jet = {t: engine_class(str(t)) != "jet" for t in df["type"].unique()}
    is_prop = df["type"].map(non_jet).to_numpy(dtype=bool)
    lat = df["lat"].to_numpy(np.float64)
    lon = df["lon"].to_numpy(np.float64)
    t = df["t"].to_numpy(np.float64)
    alt = df["alt_baro_ft"].to_numpy(np.float32) * 0.3048
    hexc = pd.factorize(df["hex"])[0].astype(np.int64)
    del df
    iy = np.clip(np.rint((lat - LAT_MIN) / DLAT).astype(np.int32), 0, ny - 1)
    ix = np.clip(np.rint((lon - LON_MIN) / DLON).astype(np.int32), 0, nx - 1)
    any_cell = np.zeros((ny, nx), bool)
    any_cell[iy, ix] = True
    from scipy.ndimage import maximum_filter
    airspace = maximum_filter(any_cell, size=7)
    z = alt - elev_grid[iy, ix]
    keep = is_prop & (z > 0.0) & (z <= R_SLANT_M)
    counts = count_close_30min(lat[keep], lon[keep], t[keep], z[keep], hexc[keep], lats, lons)
    return counts, airspace, lats, lons


def nb_ll(x, mu, alpha):
    """Negative binomial log-likelihood (var = mu + alpha mu^2), summed; Poisson when alpha -> 0."""
    x, mu = np.asarray(x, float), np.asarray(mu, float)
    ok = mu > 0
    x, mu = x[ok], mu[ok]
    if alpha < 1e-8:
        return float(np.sum(x * np.log(mu) - mu - gammaln(x + 1)))
    r = 1.0 / alpha
    return float(np.sum(gammaln(x + r) - gammaln(r) - gammaln(x + 1) + r * np.log(r / (r + mu)) + x * np.log(mu / (r + mu))))


def fit_alpha(x, mu):
    """ML alpha >= 0 for fixed means; returns (alpha, ll_nb, ll_poisson)."""
    llp = nb_ll(x, mu, 0.0)
    res = minimize_scalar(lambda la: -nb_ll(x, mu, np.exp(la)), bounds=(-9.0, 4.0), method="bounded")
    a, lla = float(np.exp(res.x)), -float(res.fun)
    if lla <= llp:
        return 0.0, llp, llp
    return a, lla, llp


def pearson_phi(x, mu, n_par):
    x, mu = np.asarray(x, float).ravel(), np.asarray(mu, float).ravel()
    ok = mu > 0
    return float(np.sum((x[ok] - mu[ok]) ** 2 / mu[ok]) / max(1, ok.sum() - n_par))


def p_ge(k, mu, alpha=0.0):
    mu = np.asarray(mu, float)
    if alpha <= 0:
        return poisson.sf(k - 1, mu)
    r = 1.0 / alpha
    return nbinom.sf(k - 1, r, r / (r + mu))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/exposure")
    ap.add_argument("--cache-dir", default="data/exposure")
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    out, cache = Path(a.out), Path(a.cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    lats = np.arange(LAT_MIN, LAT_MAX + 1e-6, DLAT)
    lons = np.arange(LON_MIN, LON_MAX + 1e-6, DLON)
    elev = load_conus_elevation_grid(lats, lons, cache)

    C, air = [], None
    for label, pq in DAYS:
        f = cache / f"counts30_{label}.npz"
        if f.is_file():
            z = np.load(f)
            c, ar = z["counts"], z["airspace"]
        else:
            print(f"counting {label} ...", flush=True)
            c, ar, _, _ = counts_30min(ROOT / pq, elev)
            np.savez_compressed(f, counts=c, airspace=ar)
        C.append(c)
        air = ar if air is None else (air | ar)
    C = np.stack(C, 2)                      # (ny, nx, 3 days, 48)
    ny, nx = C.shape[:2]
    Xd = C[:, :, :, W0:W1].reshape(ny * nx, 3, W1 - W0).astype(float)   # (cells, 3, 20)
    mean60 = Xd.reshape(len(Xd), -1).mean(1)
    flat_air = air.ravel()

    # ---- sample: 200 cells, stratified by region, mean >= 0.5 per 30 min
    cell_lat = np.repeat(lats, nx)
    cell_lon = np.tile(lons, ny)
    reg = np.array([region_of(la, lo) for la, lo in zip(cell_lat, cell_lon)])
    elig = np.where(flat_air & (mean60 >= MIN_MEAN))[0]
    rng = np.random.default_rng(SEED)
    per = N_CELLS // len(REGIONS)
    picked, strata = [], []
    for r in REGIONS:
        pool = elig[reg[elig] == r]
        take = rng.choice(pool, size=min(per, len(pool)), replace=False)
        picked.extend(take.tolist())
        strata.append(dict(region=r, eligible_cells=int(len(pool)), sampled=int(len(take))))
    short = N_CELLS - len(picked)
    if short > 0:  # fill from the remaining eligible cells if a stratum was too small
        rest = np.setdiff1d(elig, picked)
        picked.extend(rng.choice(rest, size=min(short, len(rest)), replace=False).tolist())
    picked = np.array(picked)
    X = Xd[picked]                          # (200, 3, 20)
    n_cells = len(picked)
    print(f"{len(elig)} eligible cells, {n_cells} sampled", flush=True)

    # long table of the raw counts (every number traces to it)
    long = pd.DataFrame(dict(
        cell=np.repeat(picked, 60), lat=np.repeat(np.round(cell_lat[picked], 3), 60),
        lon=np.repeat(np.round(cell_lon[picked], 3), 60), region=np.repeat(reg[picked], 60),
        day=np.tile(np.repeat([d for d, _ in DAYS], 20), n_cells),
        local_start=np.tile([f"{(W0 + w) // 2:02d}:{30 * ((W0 + w) % 2):02d}" for w in range(20)] * 3, n_cells),
        count=X.reshape(-1).astype(int)))
    long.to_csv(out / "dispersion_counts.csv", index=False)

    # ---- per cell
    flat = X.reshape(n_cells, 60)
    m = flat.mean(1)
    v = flat.var(1, ddof=1)
    D = v / m
    p_disp = chi2.sf((60 - 1) * D, 60 - 1)
    blocks = flat.reshape(n_cells, 60 // BLOCK, BLOCK)
    nb_blocks = blocks.shape[1]
    Db = np.empty((n_cells, a.n_boot))
    for b in range(a.n_boot):
        idx = rng.integers(0, nb_blocks, nb_blocks)
        s = blocks[:, idx, :].reshape(n_cells, -1)
        mb = s.mean(1)
        Db[:, b] = np.where(mb > 0, s.var(1, ddof=1) / np.maximum(mb, 1e-9), np.nan)
    D_lo, D_hi = np.nanpercentile(Db, [2.5, 97.5], axis=1)
    rows = []
    for i in range(n_cells):
        al, lln, llp = fit_alpha(flat[i], np.full(60, m[i]))
        lr = 2 * (lln - llp)
        rows.append(dict(alpha_nb=round(al, 4), lr_nb_vs_poisson=round(lr, 3),
                         p_lr=float(0.5 * chi2.sf(lr, 1)) if lr > 0 else 1.0))
    cells = pd.DataFrame(dict(cell=picked, lat=np.round(cell_lat[picked], 3), lon=np.round(cell_lon[picked], 3),
                              region=reg[picked], mean_per_30m=np.round(m, 3), var=np.round(v, 3),
                              dispersion=np.round(D, 3), dispersion_lo=np.round(D_lo, 3), dispersion_hi=np.round(D_hi, 3),
                              p_poisson_dispersion=p_disp))
    cells = pd.concat([cells, pd.DataFrame(rows)], axis=1)

    # ---- pooled models: common alpha, means by cell / cell x hour / cell x day
    hours = np.repeat(np.arange(10), 2)    # 20 windows -> 10 local hours
    mu_cell = np.broadcast_to(m[:, None, None], X.shape)
    mu_hour = np.stack([X[:, :, hours == h].mean((1, 2)) for h in range(10)], 1)[:, None, hours]
    mu_hour = np.broadcast_to(mu_hour, X.shape)
    mu_day = np.broadcast_to(X.mean(2, keepdims=True), X.shape)
    models = {"cell mean": (mu_cell, n_cells), "cell x hour-of-day mean": (mu_hour, n_cells * 10),
              "cell x day mean": (mu_day, n_cells * 3)}
    model_rows, alpha_of = [], {}
    for name, (mu, npar) in models.items():
        al, lln, llp = fit_alpha(X.ravel(), mu.ravel())
        boots = []
        for _ in range(min(a.n_boot, 200)):
            idx = rng.integers(0, n_cells, n_cells)
            boots.append(fit_alpha(X[idx].ravel(), mu[idx].ravel())[0])
        lr = 2 * (lln - llp)
        model_rows.append(dict(model=name, n_mean_parameters=npar, pearson_dispersion=round(pearson_phi(X, mu, npar), 3),
                               alpha=round(al, 4), alpha_lo=round(float(np.percentile(boots, 2.5)), 4),
                               alpha_hi=round(float(np.percentile(boots, 97.5)), 4), lr_vs_poisson=round(lr, 1),
                               p_lr=float(0.5 * chi2.sf(lr, 1)) if lr > 0 else 1.0))
        alpha_of[name] = al
    models_df = pd.DataFrame(model_rows)
    models_df.to_csv(out / "dispersion_models.csv", index=False)

    # ---- P(>= k) at the same mean: Poisson vs NB vs observed, per cell
    a_cell = alpha_of["cell mean"]
    for k in (1, 2, 4):
        cells[f"obs_ge{k}"] = np.round((flat >= k).mean(1), 4)
        cells[f"poisson_ge{k}"] = np.round(p_ge(k, m), 4)
        cells[f"nb_ge{k}"] = np.round(p_ge(k, m, a_cell), 4)
    cells.to_csv(out / "dispersion_cells.csv", index=False)

    # ---- T6's share table redone (all CONUS airspace cells), per day: 09:00-10:00 windows and 08:00-18:00
    share_rows = []
    sel = {"09:00-10:00": [18, 19], "08:00-18:00": list(range(W0, W1))}
    for di, (label, _) in enumerate(DAYS):
        c_air = C[:, :, di, :].reshape(ny * nx, 48)[flat_air].astype(float)
        for span, wins in sel.items():
            x = c_air[:, wins]
            lam = x.mean(1)                     # each cell's mean per 30 min over the span
            lam_t6 = c_air[:, 18:20].sum(1) / 2.0 if span == "09:00-10:00" else lam   # T6: hourly count / 2
            for k in (1, 2, 4):
                share_rows.append(dict(
                    day=label, local_span=span, k=k, n_cells=int(len(c_air)),
                    t6_share_mean_ge_k=round(float((lam_t6 >= k).mean()), 5),
                    observed_share_windows_ge_k=round(float((x >= k).mean()), 5),
                    poisson_share_ge_k=round(float(p_ge(k, lam).mean()), 5),
                    nb_share_ge_k=round(float(p_ge(k, lam, a_cell).mean()), 5)))
    shares = pd.DataFrame(share_rows)
    shares.to_csv(out / "dispersion_corrected_shares.csv", index=False)

    # ---- plot
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(np.clip(D, 0, 6), bins=40, color="#1f77b4")
    ax[0].axvline(1.0, color="k", ls="--", label="Poisson (D = 1)")
    ax[0].set_xlabel("dispersion index var/mean per cell (60 windows, clipped at 6)")
    ax[0].set_ylabel("cells")
    ax[0].legend()
    order = np.argsort(m)
    ax[1].plot(m[order], cells["obs_ge2"].to_numpy()[order], ".", label="observed")
    ax[1].plot(m[order], cells["poisson_ge2"].to_numpy()[order], "-", label="Poisson")
    ax[1].plot(m[order], cells["nb_ge2"].to_numpy()[order], "-", label=f"NB (alpha {a_cell:.2f})")
    ax[1].set_xlabel("cell mean close props per 30 min")
    ax[1].set_ylabel("P(>= 2 per 30 min)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "dispersion.png", dpi=120)

    summary = dict(
        n_eligible_cells=int(len(elig)), n_sampled_cells=n_cells, strata=strata,
        windows_per_cell=60,
        dispersion_median=round(float(np.median(D)), 3),
        dispersion_quartiles=[round(float(q), 3) for q in np.percentile(D, [25, 75])],
        share_cells_dispersion_gt1_p05=round(float((p_disp < 0.05).mean()), 3),
        share_cells_lr_nb_p05=round(float((cells["p_lr"] < 0.05).mean()), 3),
        models=model_rows,
        mean_obs_ge2=round(float(cells["obs_ge2"].mean()), 4),
        mean_poisson_ge2=round(float(cells["poisson_ge2"].mean()), 4),
        mean_nb_ge2=round(float(cells["nb_ge2"].mean()), 4))
    (out / "dispersion_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(shares.to_string(index=False))


if __name__ == "__main__":
    main()
