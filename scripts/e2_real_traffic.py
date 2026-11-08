"""E2: end-to-end localization feasibility on real ADS-B traffic (simulated audio measurements).

For random microphone positions around US regions on one real traffic day:
  simulate the Doppler ridges the microphone would measure (sim.py, richer than the model),
  search the region blind with the real (perturbed) catalog, and with decoy traffic taken from
  another time of day (null distribution for abstention).

Usage: python scripts/e2_real_traffic.py data/adsb_20250715_conus_low.parquet results/e2 [half_km] [n_trials]
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from earshot.search import SearchConfig, locate  # noqa: E402
from earshot.sim import SimConfig, perturb_catalog, simulate  # noqa: E402
from earshot.adsb import flights  # noqa: E402
from earshot.traffic import Segment  # noqa: E402

REGIONS = {  # name: (lat, lon, ground elevation m)
    # 10 baseline US regions
    "centre_island_ny": (40.90, -73.52, 10),
    "los_angeles": (34.05, -118.25, 90),
    "dallas": (32.78, -96.80, 140),
    "atlanta": (33.75, -84.39, 300),
    "chicago": (41.88, -87.63, 180),
    "denver": (39.74, -104.99, 1600),
    "phoenix": (33.45, -112.07, 340),
    "seattle": (47.61, -122.33, 50),
    "wichita_ks": (37.69, -97.34, 400),
    "ames_ia": (42.03, -93.62, 290),
    # 10 new US regions (T18: mix of busy metro, small-town GA airport, rural, and mountainous terrain)
    "miami_fl": (25.76, -80.19, 1),            # Dense coastal metro; mixed commercial and GA airspace at sea level
    "oshkosh_wi": (43.98, -88.56, 243),        # Global GA capital (Wittman Regional / KOSH, EAA home); dense piston GA
    "billings_mt": (45.78, -108.50, 960),      # Rural Northern Plains / Rocky Mountain transport hub (KBIL)
    "lakeland_fl": (28.04, -81.96, 55),        # Major GA flight training and fly-in base (KLAL, Sun 'n Fun); training circuits
    "boise_id": (43.61, -116.20, 822),         # Mountain West basin (KBOI); mix of GA, wildfire air-tankers, regional jets
    "bentonville_ar": (36.37, -94.21, 394),    # Small-town Ozark GA airport (Thaden Field, KVBT); active recreational flying
    "sedona_az": (34.87, -111.76, 1324),       # High-elevation mesa airport (KSEZ); severe canyon updrafts, mountain GA
    "traverse_city_mi": (44.76, -85.62, 185),  # Rural northern Great Lakes coastal destination (KTVC); lake-effect weather
    "salina_ks": (38.84, -97.61, 374),         # Central rural Plains collegiate flight training base (KSU Aerospace / KSLN)
    "albuquerque_nm": (35.08, -106.65, 1510),  # High-altitude desert metro basin (KABQ); dense airspace bordered by Sandia peaks
    # Europe
    "paris": (48.86, 2.35, 50),
    "london": (51.51, -0.13, 20),
    "munich": (48.14, 11.58, 520),
    "madrid": (40.42, -3.70, 650),
    "milan": (45.46, 9.19, 120),
    "amsterdam": (52.37, 4.90, 0),
    "toulouse": (43.60, 1.44, 150),
    "berlin": (52.52, 13.40, 35),
    "limousin_fr": (45.83, 1.26, 300),
    "bavaria_rural_de": (49.30, 11.00, 400),
}

DF = None


def init(path):
    global DF
    DF = pd.read_parquet(path)


def shift(segs, dt):
    return [Segment(s.hex + "_d", s.type, s.t + dt, s.xyz, s.src) for s in segs]


def trial(args):
    region, L, half_km, seed, day_t0 = args
    rng = np.random.default_rng(seed)
    lat0, lon0, elev = REGIONS[region]
    # local 9:00-18:00 roughly: UTC offset by longitude
    utc_off = -round(lon0 / 15.0) + 1  # daylight saving in July
    T0 = day_t0 + (9 + utc_off) * 3600 + rng.uniform(0, 8 * 3600)
    T1 = T0 + L
    inner = 0.75 * half_km * 1000
    O = np.array([rng.uniform(-inner, inner), rng.uniform(-inner, inner), 1.5])
    segs = flights(DF, lat0, lon0, half_km, T0 - 120, T1 + 60, ground_m=elev)
    scfg = SimConfig(r_aud=float(os.environ.get("R_AUD", "3000")))
    rec = simulate(segs, O, T0, T1, scfg, rng)
    n_adsb = sum(c.source != "clutter" for c in rec.curves)
    drop = [h for h in set(rec.audible_hex) if rng.random() < scfg.q_missing]
    cat = perturb_catalog(segs, scfg, rng, drop_hex=drop)
    n_matchable = sum(c.source not in ("clutter",) and c.source not in drop for c in rec.curves)
    row = dict(region=region, L=L, half_km=half_km, seed=seed, T0=T0, n_segs=len(segs), n_curves=len(rec.curves),
               n_adsb_curves=n_adsb, n_matchable=n_matchable, n_audible=len(set(rec.audible_hex)),
               true_x=O[0], true_y=O[1])
    if not rec.curves:
        row.update(status="nothing_heard")
        return row
    cfg = SearchConfig()
    tic = time.time()
    out = locate(rec.curves, cat, T0, T1, half_km * 1000, cfg, probe=O[:2])
    row["runtime_s"] = time.time() - tic
    err = float(np.linalg.norm(np.array(out["xy"]) - O[:2]))
    row.update(status="answered", err_m=err, score=out["score"], probe_score=out["probe_score"],
               probe_coarse=out["probe_coarse"], coarse_thr=out["coarse_rank_thr"],
               runner_up=out["modes"][1][1] if len(out["modes"]) > 1 else np.nan,
               runner_up_dist=float(np.linalg.norm(np.array(out["modes"][1][0]) - np.array(out["xy"]))) if len(out["modes"]) > 1 else np.nan)
    # decoy: same region and clock time, traffic from 2-3 h earlier/later, re-timed to the window
    decoys = []
    for k in range(2):
        dt = rng.choice([-1, 1]) * rng.uniform(2 * 3600, 3 * 3600)
        dsegs = flights(DF, lat0, lon0, half_km, T0 - 120 + dt, T1 + 60 + dt, ground_m=elev)
        dcat = perturb_catalog(shift(dsegs, -dt), scfg, rng)
        dout = locate(rec.curves, dcat, T0, T1, half_km * 1000, cfg)
        decoys.append(dout["score"] if dout else 0.0)
    row["decoy_scores"] = decoys
    return row


def main():
    path, outdir = sys.argv[1], sys.argv[2]
    half_km = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    Ls = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [60, 300, 900]
    procs = int(os.environ.get("PROCS", "3"))
    os.makedirs(outdir, exist_ok=True)
    df_t = pd.read_parquet(path, columns=["t"])
    day_t0 = float(np.floor(df_t.t.median() / 86400) * 86400)
    regions = os.environ.get("REGIONS", ",".join(REGIONS)).split(",")
    jobs = [(r, L, half_km, 1000 * i + 7 * L + 13 * k, day_t0) for k, r in enumerate(regions) for L in Ls for i in range(n)]
    rows = []
    with Pool(procs, initializer=init, initargs=(path,)) as pool:
        for k, row in enumerate(pool.imap_unordered(trial, jobs)):
            rows.append(row)
            if k % 10 == 0:
                print(k, len(jobs), row.get("region"), row.get("L"), row.get("status"), row.get("err_m"), flush=True)
                pd.DataFrame(rows).to_json(f"{outdir}/trials.jsonl", orient="records", lines=True)
    pd.DataFrame(rows).to_json(f"{outdir}/trials.jsonl", orient="records", lines=True)
    print("done", len(rows))


if __name__ == "__main__":
    main()
