"""T6: Test Hypothesis H1 on E5 cases (Part A) and compute CONUS 10 km ADS-B prop exposure map (Part B).

Usage:
  python scripts/exposure_map.py --help
  python scripts/exposure_map.py --out results/exposure
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earshot.adsb import engine_class, load_day  # noqa: E402
from earshot.traffic import project  # noqa: E402


LAT_MIN, LAT_MAX, DLAT = 24.5, 49.5, 0.09      # ~10.0 km N-S step
LON_MIN, LON_MAX, DLON = -124.5, -66.5, 0.115  # ~10.0 km E-W step at mid-latitudes
R_SLANT_M = 2500.0


def run_part_a(e5_dir: Path, outcomes_jsonl: Path, bench_json: Path, out_dir: Path) -> pd.DataFrame:
    """Part A: Count rendered props/rotors/unknowns under 1.5, 2.5, 4 km and jets under 2 km per E5 case."""
    outcomes = {}
    for line in outcomes_jsonl.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            outcomes[r["region"]] = r

    bench = {}
    if bench_json.is_file():
        for r in json.loads(bench_json.read_text()):
            bench[r["name"]] = r

    rows = []
    for js in sorted(glob.glob(str(e5_dir / "case*.json"))):
        name = Path(js).stem
        reg = name.split("_", 1)[1]
        d = json.loads(Path(js).read_text())
        ren = d["rendered"]
        tonal = [x for x in ren if x["cls"] != "jet"]
        jets = [x for x in ren if x["cls"] == "jet"]

        o = outcomes[reg]
        b = bench.get(name, {})
        correct = bool(o["err_m"] < 1000.0 and abs(o["start_err_s"]) < 60.0)
        rows.append(dict(
            case=name,
            region=reg,
            prop_lt_1500m_passes=sum(1 for x in tonal if x["rmin"] < 1500.0),
            prop_lt_1500m_distinct=len({x["hex"] for x in tonal if x["rmin"] < 1500.0}),
            prop_lt_2500m_passes=sum(1 for x in tonal if x["rmin"] < 2500.0),
            prop_lt_2500m_distinct=len({x["hex"] for x in tonal if x["rmin"] < 2500.0}),
            prop_lt_4000m_passes=sum(1 for x in tonal if x["rmin"] < 4000.0),
            prop_lt_4000m_distinct=len({x["hex"] for x in tonal if x["rmin"] < 4000.0}),
            jet_lt_2000m_distinct=len({x["hex"] for x in jets if x["rmin"] < 2000.0}),
            jet_lt_3000m_distinct=len({x["hex"] for x in jets if x["rmin"] < 3000.0}),
            shortlist_cells_above_truth=b.get("shortlist_cells_above_truth"),
            region_in_shortlist=b.get("region_in_shortlist"),
            err_m=round(float(o["err_m"]), 1),
            start_err_s=round(float(o["start_err_s"]), 1),
            verdict=o["verdict"],
            correct=correct,
        ))
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "part_a_e5_cases.csv", index=False)
    return df


def analyze_day_exposure(pq_path: Path, label: str):
    """Compute 10 km CONUS grid exposure (distinct props/hr within 2.5 km slant range by local hour) in tiles."""
    lats = np.arange(LAT_MIN, LAT_MAX + 1e-6, DLAT)
    lons = np.arange(LON_MIN, LON_MAX + 1e-6, DLON)
    ny, nx = len(lats), len(lons)

    # Load only needed columns and filter in latitude tiles to keep peak memory low
    df = load_day(str(pq_path))
    df = df[(df["lat"] >= LAT_MIN - 0.1) & (df["lat"] <= LAT_MAX + 0.1) &
            (df["lon"] >= LON_MIN - 0.1) & (df["lon"] <= LON_MAX + 0.1)]

    # Map ICAO aircraft type categories to non-jet boolean once
    uniq_types = df["type"].unique()
    non_jet_map = {t: (engine_class(str(t)) != "jet") for t in uniq_types}
    is_prop = df["type"].map(non_jet_map).to_numpy(dtype=bool)

    alt_m = df["alt_baro_ft"].to_numpy(dtype=np.float32) * 0.3048
    lat_arr = df["lat"].to_numpy(dtype=np.float64)
    lon_arr = df["lon"].to_numpy(dtype=np.float64)
    t_arr = df["t"].to_numpy(dtype=np.float64)
    hex_codes = df["hex"].cat.codes.to_numpy(dtype=np.int32) if hasattr(df["hex"], "cat") else pd.factorize(df["hex"])[0]
    del df

    # Coverage mask: any track point with alt_m < 1000 m marks its 10 km cell; then dilate by 3 cells (30 km)
    low_mask = (alt_m > 0.0) & (alt_m < 1000.0)
    iy_low = np.clip(np.rint((lat_arr[low_mask] - LAT_MIN) / DLAT).astype(np.int32), 0, ny - 1)
    ix_low = np.clip(np.rint((lon_arr[low_mask] - LON_MIN) / DLON).astype(np.int32), 0, nx - 1)
    has_low_cell = np.zeros((ny, nx), dtype=bool)
    has_low_cell[iy_low, ix_low] = True
    covered_30km = maximum_filter(has_low_cell, size=7)

    # Also track any ADS-B point within 30 km to distinguish land/airspace from ocean outside CONUS
    iy_all = np.clip(np.rint((lat_arr - LAT_MIN) / DLAT).astype(np.int32), 0, ny - 1)
    ix_all = np.clip(np.rint((lon_arr - LON_MIN) / DLON).astype(np.int32), 0, nx - 1)
    any_cell = np.zeros((ny, nx), dtype=bool)
    any_cell[iy_all, ix_all] = True
    in_conus_airspace = maximum_filter(any_cell, size=7)

    # Filter to non-jet points with altitude <= R_SLANT_M (2500 m) for slant-range check
    keep = is_prop & (alt_m > 0.0) & (alt_m <= R_SLANT_M)
    lat_p = lat_arr[keep]
    lon_p = lon_arr[keep]
    z_p = alt_m[keep]
    t_p = t_arr[keep]
    hex_p = hex_codes[keep]

    # Process in 5-degree latitude tiles using earshot.traffic.project for local meter offsets
    counts = np.zeros((ny, nx, 24), dtype=np.int16)
    for lat_lo in np.arange(LAT_MIN, LAT_MAX, 5.0):
        lat_hi = lat_lo + 5.0
        in_tile = (lat_p >= lat_lo - 0.05) & (lat_p < lat_hi + 0.05)
        if not np.any(in_tile):
            continue
        t_lat = lat_p[in_tile]
        t_lon = lon_p[in_tile]
        t_z = z_p[in_tile]
        t_t = t_p[in_tile]
        t_hex = hex_p[in_tile]

        iy = np.clip(np.rint((t_lat - LAT_MIN) / DLAT).astype(np.int32), 0, ny - 1)
        ix = np.clip(np.rint((t_lon - LON_MIN) / DLON).astype(np.int32), 0, nx - 1)
        cell_lat = lats[iy]
        cell_lon = lons[ix]

        # Local tangent-plane projection around each point's nearest 10 km grid cell centre
        dx, dy = project(t_lat, t_lon, cell_lat, cell_lon)
        r_slant = np.sqrt(dx * dx + dy * dy + t_z * t_z)
        hit = r_slant <= R_SLANT_M
        if not np.any(hit):
            continue

        iy_h = iy[hit]
        ix_h = ix[hit]
        lon_h = cell_lon[hit]
        utc_hr = np.floor((t_t[hit] % 86400.0) / 3600.0).astype(np.int32)
        tz_off = np.rint(lon_h / 15.0).astype(np.int32)
        loc_hr = (utc_hr + tz_off) % 24
        hex_h = t_hex[hit]

        # Deduplicate (iy, ix, loc_hr, hex) so each distinct aircraft counts once per cell and local hour
        cell_hr_id = (iy_h * nx + ix_h) * 24 + loc_hr
        pairs = np.stack([cell_hr_id, hex_h], axis=1)
        uniq_pairs = np.unique(pairs, axis=0)
        u_cell_hr = uniq_pairs[:, 0]
        binc = np.bincount(u_cell_hr, minlength=ny * nx * 24)
        counts += binc.reshape((ny, nx, 24)).astype(np.int16)

    return dict(
        label=label,
        lats=lats,
        lons=lons,
        counts=counts,
        covered_30km=covered_30km,
        in_conus_airspace=in_conus_airspace,
    )


def save_exposure_outputs(day_res: list[dict], out_dir: Path, data_dir: Path):
    """Write per-cell tables, hourly summary CSV, and 3-hour CONUS exposure map PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    primary = day_res[0]
    lats, lons = primary["lats"], primary["lons"]
    ny, nx = len(lats), len(lons)

    # Save full 10 km grid for primary day under data/exposure/ (gitignored)
    yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    mask = primary["in_conus_airspace"]
    full_df = pd.DataFrame(dict(
        lat=np.round(lats[yy[mask]], 3),
        lon=np.round(lons[xx[mask]], 3),
        covered_lt_1000m_30km=primary["covered_30km"][mask],
        daytime_mean_props_per_hr=np.round(primary["counts"][:, :, 8:18].mean(axis=2)[mask], 3),
        hr09_props=primary["counts"][:, :, 9][mask],
        hr14_props=primary["counts"][:, :, 14][mask],
        hr20_props=primary["counts"][:, :, 20][mask],
    ))
    full_df.to_csv(data_dir / "cells_10km.csv", index=False)

    # Save a committed 50 km (5x5 block) coarse per-cell table under results/exposure/cells_coarse_50km.csv
    coarse_rows = []
    step = 5
    for by in range(0, ny, step):
        for bx in range(0, nx, step):
            sub_air = primary["in_conus_airspace"][by:by + step, bx:bx + step]
            if not np.any(sub_air):
                continue
            sub_cov = primary["covered_30km"][by:by + step, bx:bx + step]
            sub_cnt = primary["counts"][by:by + step, bx:bx + step, :]
            row = dict(
                lat=round(float(lats[by:by + step].mean()), 2),
                lon=round(float(lons[bx:bx + step].mean()), 2),
                n_10km_cells=int(sub_air.sum()),
                covered_cells=int(sub_cov.sum()),
                doubtful_coverage=bool(sub_cov.sum() == 0),
                daytime_mean_props_per_hr=round(float(sub_cnt[:, :, 8:18][sub_air].mean()), 3),
                hr09_mean_props_per_hr=round(float(sub_cnt[:, :, 9][sub_air].mean()), 3),
                hr14_mean_props_per_hr=round(float(sub_cnt[:, :, 14][sub_air].mean()), 3),
                hr20_mean_props_per_hr=round(float(sub_cnt[:, :, 20][sub_air].mean()), 3),
            )
            if len(day_res) >= 2:
                c2 = day_res[1]["counts"][by:by + step, bx:bx + step, :]
                row[f"{day_res[1]['label']}_daytime_mean"] = round(float(c2[:, :, 8:18][sub_air].mean()), 3)
            if len(day_res) >= 3:
                c3 = day_res[2]["counts"][by:by + step, bx:bx + step, :]
                row[f"{day_res[2]['label']}_daytime_mean"] = round(float(c3[:, :, 8:18][sub_air].mean()), 3)
            coarse_rows.append(row)
    pd.DataFrame(coarse_rows).to_csv(out_dir / "cells_coarse_50km.csv", index=False)

    # Hourly summary across all analyzed days: share of CONUS area (all vs covered cells) with >=1, >=2, >=4
    # close prop flybys per 30 min (rate >= 2, 4, 8 per hour, plus Poisson probability P(N_30m >= k))
    hr_rows = []
    for res in day_res:
        cnt = res["counts"]
        air = res["in_conus_airspace"]
        cov = res["covered_30km"] & air
        for h in range(24):
            ch_all = cnt[:, :, h][air].astype(np.float64)
            ch_cov = cnt[:, :, h][cov].astype(np.float64)
            # Expected count in 30 min is 0.5 * hourly count
            lam_all = 0.5 * ch_all
            lam_cov = 0.5 * ch_cov
            hr_rows.append(dict(
                day=res["label"],
                local_hour=h,
                n_conus_cells=int(air.sum()),
                n_covered_cells=int(cov.sum()),
                doubtful_coverage_share=round(float(1.0 - cov.sum() / max(1, air.sum())), 4),
                mean_props_per_hr_all=round(float(ch_all.mean()), 4),
                mean_props_per_hr_covered=round(float(ch_cov.mean()), 4),
                share_all_ge1_per_30m=round(float((lam_all >= 1.0).mean()), 4),
                share_all_ge2_per_30m=round(float((lam_all >= 2.0).mean()), 4),
                share_all_ge4_per_30m=round(float((lam_all >= 4.0).mean()), 4),
                share_cov_ge1_per_30m=round(float((lam_cov >= 1.0).mean()), 4),
                share_cov_ge2_per_30m=round(float((lam_cov >= 2.0).mean()), 4),
                share_cov_ge4_per_30m=round(float((lam_cov >= 4.0).mean()), 4),
            ))
    hr_df = pd.DataFrame(hr_rows)
    hr_df.to_csv(out_dir / "exposure_by_hour.csv", index=False)

    # Render 3-panel PNG map for local hours 09:00, 14:00, and 20:00 on the primary day
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    hours = (9, 14, 20)
    for ax, h in zip(axes, hours):
        grid_h = primary["counts"][:, :, h].astype(np.float32)
        doubtful = primary["in_conus_airspace"] & (~primary["covered_30km"])
        # Mask ocean/outside-CONUS as NaN
        disp = np.where(primary["in_conus_airspace"], np.log10(np.maximum(grid_h, 0.1)), np.nan)
        im = ax.imshow(
            disp,
            origin="lower",
            aspect="auto",
            extent=[LON_MIN, LON_MAX, LAT_MIN, LAT_MAX],
            cmap="inferno",
            vmin=-1.0,
            vmax=1.3,
        )
        # Overlay doubtful coverage contour lightly
        ax.contour(
            lons, lats, doubtful.astype(float), levels=[0.5],
            colors=["cyan"], linewidths=0.35, alpha=0.5,
        )
        ax.set_title(f"Local Hour {h:02d}:00 ({primary['label']})")
        ax.set_xlabel("Longitude (°)")
    axes[0].set_ylabel("Latitude (°)")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="log10(distinct props/hr within 2.5 km)")
    fig.suptitle("CONUS 10 km Exposure Map: Distinct Prop/Rotor Aircraft per Hour within 2.5 km Slant Range", y=1.02)
    fig.savefig(out_dir / "exposure_map_3hours.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return hr_df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/exposure", help="Output directory for committed CSVs and PNG")
    ap.add_argument("--data-out", default="data/exposure", help="Output directory for full 10 km CSV")
    ap.add_argument("--e5-dir", default="results/e5c", help="Directory with E5 case*.json files")
    ap.add_argument("--e5-outcomes", default="results/e5c_runs/cases_dense_v2_one_per_aircraft.jsonl")
    ap.add_argument("--bench-json", default="results/benchmark_v2.json")
    ap.add_argument("--days", nargs="*", default=[
        "2025-07-15:data/adsb_20250715_conus_low.parquet",
        "2025-07-12:data/adsb_20250712_conus_low.parquet",
        "2025-01-15:data/adsb_20250115_conus_low.parquet",
    ], help="List of LABEL:PARQUET_PATH pairs")
    args = ap.parse_args()

    out_dir = Path(args.out)
    part_a = run_part_a(Path(args.e5_dir), Path(args.e5_outcomes), Path(args.bench_json), out_dir)
    print(f"Wrote Part A table ({len(part_a)} cases) to {out_dir / 'part_a_e5_cases.csv'}", flush=True)

    day_res = []
    for item in args.days:
        label, pq = item.split(":", 1)
        pq_path = Path(pq)
        if pq_path.is_file():
            print(f"Analyzing {label} ({pq_path})...", flush=True)
            day_res.append(analyze_day_exposure(pq_path, label))
    if day_res:
        save_exposure_outputs(day_res, out_dir, Path(args.data_out))
        print(f"Saved Part B exposure outputs for {[d['label'] for d in day_res]} to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
