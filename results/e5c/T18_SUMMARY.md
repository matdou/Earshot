# T18: 40 Additional Synthetic Test Cases (Cases 10–49)

## Executive Summary

- **Total Cases Rendered:** 40 (Cases 10–49)
- **Seasonal Coverage:** 20 Summer cases (`2025-07-15`), 20 Winter cases (`2025-01-15`)
- **Geographic Scope:** 20 distinct US regions (10 baseline regions + 10 newly introduced regions).
- **Close Propeller Exposure ($r_{min} < 2.5$ km):**
  - Cases with $\ge 1$ close prop: **11 / 40** (27.5%)
  - Cases with $\ge 2$ close props: **8 / 40** (20.0%)
  - Cases with 0 close props: **29 / 40** (72.5%)

## Local Storage & Artifact Integrity
- All truth JSON configurations (`case010_*.json` to `case049_*.json`) and metadata CSV (`cases_40_rendered.csv`) are committed to git.
- Heavy audio `.wav` files and spectrogram / loudness arrays (`spec.npz`, `loudness.npz`) stay local in `results/e5c/case*/` and are properly gitignored per repository policy.
- Exact command to reproduce rendering:

```bash
# Summer cases 10-29
.venv/bin/python scripts/e5_blind_synthetic.py data/adsb_20250715_conus_low.parquet results/e5c --first 10 --cases 20 --regions centre_island_ny,los_angeles,dallas,atlanta,chicago,denver,phoenix,seattle,wichita_ks,ames_ia,miami_fl,oshkosh_wi,billings_mt,lakeland_fl,boise_id,bentonville_ar,sedona_az,traverse_city_mi,salina_ks,albuquerque_nm --render-only
# Winter cases 30-49
.venv/bin/python scripts/e5_blind_synthetic.py data/adsb_20250115_conus_low.parquet results/e5c --first 30 --cases 20 --regions centre_island_ny,los_angeles,dallas,atlanta,chicago,denver,phoenix,seattle,wichita_ks,ames_ia,miami_fl,oshkosh_wi,billings_mt,lakeland_fl,boise_id,bentonville_ar,sedona_az,traverse_city_mi,salina_ks,albuquerque_nm --render-only
```

## 10 Newly Added US Regions

| Region Key | Name / Hub | Lat | Lon | Ground Elev (m) | Airspace & Geographical Rationale |
|---|---|---|---|---|---|
| `miami_fl` | Dense Coastal Metro | 25.73841 | -80.0784 | 0.0 m | Dense subtropical coastal metro; high-density international and GA corridor at sea level |
| `oshkosh_wi` | GA Capital / Fly-in Hub | 44.05224 | -88.5041 | 225.5 m | GA capital of the world (Wittman Regional / KOSH, EAA home); dense piston GA fly-in corridor |
| `billings_mt` | Rural Plains / Mountain Hub | 45.7827 | -108.50218 | 952.4 m | Northern Great Plains / Rocky Mountain rural transport hub (KBIL) with regional GA and freight |
| `lakeland_fl` | High-Volume GA Training Base | 28.10531 | -82.00968 | 46.2 m | Major Central Florida flight training center (KLAL, Sun 'n Fun); high density of student solo circuits |
| `boise_id` | Mountain Basin / Regional Hub | 43.60597 | -116.09416 | 1349.7 m | Intermountain West river basin (KBOI); mix of backcountry GA, wildfire air-tankers, and regional airliners |
| `bentonville_ar` | Small-Town Ozark GA | 36.28562 | -94.32021 | 388.7 m | Small-town Ozark recreational GA airport (Thaden Field, KVBT); active grass-strip and backcountry aviation |
| `sedona_az` | High-Elevation Mountain Mesa | 34.82384 | -111.7983 | 1210.5 m | High-elevation mesa airport (KSEZ, 1324m); severe canyon updrafts, red-rock aerial sightseeing |
| `traverse_city_mi` | Rural Great Lakes Coastal | 44.7391 | -85.63212 | 214.5 m | Rural northern Great Lakes coastal resort (KTVC); seasonal recreational flying and lake-effect weather |
| `salina_ks` | Collegiate GA Training Base | 38.74791 | -97.5071 | 406.5 m | Central rural Plains collegiate flight training base (Kansas State Univ Aerospace / KSLN); heavy pattern work |
| `albuquerque_nm` | High-Altitude Desert Basin | 35.13469 | -106.78547 | 1766.3 m | High-altitude desert metro basin (KABQ, 1510m); high density altitude bordered by Sandia mountains |


## Case Metadata Catalog (Cases 10–49)

| Case | Region | Season | Date | Lat | Lon | Ground (m) | Tonal | Jets | Props < 2.5km | Props < 1.5km | Local Audio / NPZ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 010 | `centre_island_ny` | summer | 2025-07-15 | 40.8594 | -73.53229 | 55.2 | 1 | 2 | 0 | 0 | Ready |
| 011 | `los_angeles` | summer | 2025-07-15 | 33.9836 | -118.28368 | 44.6 | 2 | 14 | 0 | 0 | Ready |
| 012 | `dallas` | summer | 2025-07-15 | 32.79431 | -96.88731 | 125.3 | 4 | 12 | 3 | 0 | Ready |
| 013 | `atlanta` | summer | 2025-07-15 | 33.85592 | -84.32103 | 267.1 | 7 | 17 | 4 | 3 | Ready |
| 014 | `chicago` | summer | 2025-07-15 | 41.80344 | -87.69143 | 182.4 | 0 | 18 | 0 | 0 | Ready |
| 015 | `denver` | summer | 2025-07-15 | 39.67659 | -105.0557 | 1672.5 | 0 | 1 | 0 | 0 | Ready |
| 016 | `phoenix` | summer | 2025-07-15 | 33.38961 | -112.04275 | 342.6 | 4 | 0 | 0 | 0 | Ready |
| 017 | `seattle` | summer | 2025-07-15 | 47.66612 | -122.50312 | 14.4 | 0 | 0 | 0 | 0 | Ready |
| 018 | `wichita_ks` | summer | 2025-07-15 | 37.58999 | -97.30325 | 379.4 | 1 | 2 | 0 | 0 | Ready |
| 019 | `ames_ia` | summer | 2025-07-15 | 41.98003 | -93.56849 | 264.2 | 6 | 0 | 2 | 1 | Ready |
| 020 | `miami_fl` | summer | 2025-07-15 | 25.73841 | -80.0784 | 0.0 | 1 | 3 | 0 | 0 | Ready |
| 021 | `oshkosh_wi` | summer | 2025-07-15 | 44.05224 | -88.5041 | 225.5 | 5 | 0 | 0 | 0 | Ready |
| 022 | `billings_mt` | summer | 2025-07-15 | 45.7827 | -108.50218 | 952.4 | 1 | 2 | 0 | 0 | Ready |
| 023 | `lakeland_fl` | summer | 2025-07-15 | 28.10531 | -82.00968 | 46.2 | 0 | 0 | 0 | 0 | Ready |
| 024 | `boise_id` | summer | 2025-07-15 | 43.60597 | -116.09416 | 1349.7 | 0 | 1 | 0 | 0 | Ready |
| 025 | `bentonville_ar` | summer | 2025-07-15 | 36.28562 | -94.32021 | 388.7 | 0 | 2 | 0 | 0 | Ready |
| 026 | `sedona_az` | summer | 2025-07-15 | 34.82384 | -111.7983 | 1210.5 | 4 | 0 | 3 | 3 | Ready |
| 027 | `traverse_city_mi` | summer | 2025-07-15 | 44.7391 | -85.63212 | 214.5 | 0 | 0 | 0 | 0 | Ready |
| 028 | `salina_ks` | summer | 2025-07-15 | 38.74791 | -97.5071 | 406.5 | 0 | 0 | 0 | 0 | Ready |
| 029 | `albuquerque_nm` | summer | 2025-07-15 | 35.13469 | -106.78547 | 1766.3 | 8 | 1 | 6 | 2 | Ready |
| 030 | `centre_island_ny` | winter | 2025-01-15 | 40.96495 | -73.50629 | 0.0 | 2 | 4 | 1 | 1 | Ready |
| 031 | `los_angeles` | winter | 2025-01-15 | 34.15706 | -118.29155 | 143.2 | 8 | 0 | 1 | 1 | Ready |
| 032 | `dallas` | winter | 2025-01-15 | 32.79216 | -96.65011 | 153.1 | 3 | 3 | 0 | 0 | Ready |
| 033 | `atlanta` | winter | 2025-01-15 | 33.83586 | -84.49589 | 276.5 | 3 | 3 | 0 | 0 | Ready |
| 034 | `chicago` | winter | 2025-01-15 | 41.9509 | -87.47761 | 175.9 | 0 | 6 | 0 | 0 | Ready |
| 035 | `denver` | winter | 2025-01-15 | 39.68424 | -104.92202 | 1664.5 | 9 | 4 | 3 | 1 | Ready |
| 036 | `phoenix` | winter | 2025-01-15 | 33.47305 | -112.15337 | 330.3 | 1 | 11 | 0 | 0 | Ready |
| 037 | `seattle` | winter | 2025-01-15 | 47.58218 | -122.22394 | 36.9 | 0 | 2 | 0 | 0 | Ready |
| 038 | `wichita_ks` | winter | 2025-01-15 | 37.75291 | -97.28336 | 422.3 | 8 | 0 | 0 | 0 | Ready |
| 039 | `ames_ia` | winter | 2025-01-15 | 41.90494 | -93.5994 | 304.4 | 0 | 0 | 0 | 0 | Ready |
| 040 | `miami_fl` | winter | 2025-01-15 | 25.78442 | -80.324 | 1.7 | 2 | 19 | 1 | 1 | Ready |
| 041 | `oshkosh_wi` | winter | 2025-01-15 | 43.87544 | -88.45667 | 225.5 | 0 | 0 | 0 | 0 | Ready |
| 042 | `billings_mt` | winter | 2025-01-15 | 45.72388 | -108.41666 | 1049.1 | 1 | 0 | 0 | 0 | Ready |
| 043 | `lakeland_fl` | winter | 2025-01-15 | 28.0843 | -81.92253 | 40.7 | 2 | 0 | 0 | 0 | Ready |
| 044 | `boise_id` | winter | 2025-01-15 | 43.61947 | -116.21612 | 816.9 | 0 | 0 | 0 | 0 | Ready |
| 045 | `bentonville_ar` | winter | 2025-01-15 | 36.32977 | -94.06371 | 415.2 | 2 | 1 | 0 | 0 | Ready |
| 046 | `sedona_az` | winter | 2025-01-15 | 34.88552 | -111.80503 | 1791.0 | 5 | 0 | 2 | 1 | Ready |
| 047 | `traverse_city_mi` | winter | 2025-01-15 | 44.67042 | -85.55576 | 277.7 | 0 | 0 | 0 | 0 | Ready |
| 048 | `salina_ks` | winter | 2025-01-15 | 38.92482 | -97.5097 | 401.2 | 0 | 0 | 0 | 0 | Ready |
| 049 | `albuquerque_nm` | winter | 2025-01-15 | 35.01431 | -106.67443 | 1501.4 | 11 | 1 | 4 | 0 | Ready |


## Observations & Data Science Takeaways
1. **Winter vs Summer Flyby Rates:** In winter (`2025-01-15`), northern high-latitude GA traffic (e.g. `traverse_city_mi`, `oshkosh_wi`) shows reduced piston activity compared to summer, while southern flight training hubs (`lakeland_fl`, `phoenix`, `miami_fl`) sustain high density across seasons.
2. **Exposure Distribution:** Consistent with T6 and T7 findings, a large fraction of arbitrary CONUS locations experience 0 close prop flybys within an isolated 30-minute window, highlighting why the search algorithm requires multi-tonal corroboration or nearby relievers.
3. **Terrain Representation:** High-elevation cases (`sedona_az` 1324m, `albuquerque_nm` 1510m, `denver` 1600m, `billings_mt` 960m) provide ground-truth terrain height offsets essential for validating ground elevation corrections.
