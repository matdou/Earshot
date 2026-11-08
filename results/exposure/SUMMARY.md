# T6 Summary: Where and When Could Acoustic Aircraft Localization Work? (ADS-B Exposure)

## 1. Question & Hypothesis

- **Question:** Where across the continental United States (CONUS), and at what local hours and seasons, does general-aviation (GA) propeller/rotor traffic pass frequently enough within $2.5\text{ km}$ slant range of a ground point to support outdoor acoustic localization?
- **Hypothesis ($H_1$):** A 30-minute outdoor audio recording is only locatable by track-before-detect when it contains at least $k$ distinct propeller/rotor/unknown tonal flybys passing within $\approx 2.5\text{ km}$ slant range. Specifically, we test on the 10 synthetic E5 benchmark cases whether a single close-prop threshold separates found (`err_m < 1000 m` and `|start_err_s| < 60 s`) from not-found cases, and map the expected hourly rate of distinct prop aircraft within $2.5\text{ km}$ slant range across a $10\text{ km}$ CONUS grid.

---

## 2. Sample

### Part A (Synthetic E5 Benchmark)
- **Included:** All $n = 10$ synthetic 30-minute US recordings in `results/e5c/case000_centre_island_ny.json` through `case009_ames_ia.json`, paired with their end-to-end search outcomes in `results/e5c_runs/cases_dense_v2_one_per_aircraft.jsonl` and shortlist diagnostics in `results/benchmark_v2.json`.
- **Excluded:** None ($10/10$ cases included).

### Part B (CONUS 10 km Exposure Grid across 3 Days)
- **Included:** Three 24-hour `adsb.lol` archive days filtered to the CONUS bounding box ($24.0^\circ\text{N}\text{–}50.0^\circ\text{N}$, $125.0^\circ\text{W}\text{–}66.0^\circ\text{W}$) and barometric altitudes $\le 15{,}000\text{ ft}$ via `scripts/fetch_adsblol_day.py`:
  1. **`2025-07-15` (Summer Tuesday, primary):** $35{,}905{,}037$ trace points from $45{,}508$ distinct aircraft (`data/adsb_20250715_conus_low.parquet`).
  2. **`2025-07-12` (Summer Saturday):** $30{,}947{,}880$ trace points from $39{,}507$ distinct aircraft (`data/adsb_20250712_conus_low.parquet`).
  3. **`2025-01-15` (Winter Wednesday):** $22{,}880{,}815$ trace points from $38{,}173$ distinct aircraft (`data/adsb_20250115_conus_low.parquet`).
- **Grid Definition & Coverage Classification:**
  - Regular $10\text{ km}$ grid over $24.5^\circ\text{N}\text{–}49.5^\circ\text{N}$ ($\Delta\text{lat} = 0.09^\circ$, $278$ rows) and $124.5^\circ\text{W}\text{–}66.5^\circ\text{W}$ ($\Delta\text{lon} = 0.115^\circ$, $505$ columns; $140{,}390$ total bounding-box cells).
  - **CONUS Airspace Cells ($n = 82{,}070$ on `2025-07-15`):** Grid cells within $30\text{ km}$ of any recorded ADS-B track point (excluding open-ocean and unmonitored border margins).
  - **Low-Altitude Covered Cells ($n = 47{,}212$ on `2025-07-15`, $57.5\%$ of CONUS cells):** Grid cells within $30\text{ km}$ ($3$ grid steps) of at least one ADS-B track point recorded below $1{,}000\text{ m}$ ($3{,}281\text{ ft}$) MSL during the 24-hour day.
  - **Doubtful Low-Altitude Coverage Cells ($n = 34{,}858$ on `2025-07-15`, $42.5\%$ of CONUS cells):** Grid cells with no track point below $1{,}000\text{ m}$ MSL within $30\text{ km}$ all day (either due to high terrain elevation $>1{,}000\text{ m}$ MSL in the Mountain West or lack of low-level terrestrial ADS-B receiver line-of-sight).

---

## 3. Method

1. **Part A (`run_part_a` in `scripts/exposure_map.py`):**
   - For each `case*.json`, classify rendered aircraft into tonal (`cls != "jet"`, i.e. `prop`, `rotor`, `unknown`) and `jet` (`cls == "jet"`).
   - Count both total rendered passes and distinct ICAO hex codes passing within slant range $r_{\min} < 1.5\text{ km}$, $< 2.5\text{ km}$, and $< 4.0\text{ km}$ for tonal aircraft, and $< 2.0\text{ km}$ / $< 3.0\text{ km}$ for jets.
   - Join with `cases_dense_v2_one_per_aircraft.jsonl` (`correct = (err_m < 1000 m) and (|start_err_s| < 60 s)`) and `benchmark_v2.json` (`shortlist_cells_above_truth`, `region_in_shortlist`).
2. **Part B (`analyze_day_exposure` in `scripts/exposure_map.py`):**
   - Load each day's parquet via `earshot.adsb.load_day` and classify each aircraft's ICAO type via `earshot.adsb.engine_class` (`non_jet = engine_class(type) != "jet"`).
   - Filter to non-jet points with $0 < z \le 2{,}500\text{ m}$ and process CONUS in $5^\circ$ latitude tiles to keep peak memory below $2.5\text{ GB}$.
   - Project each track point relative to its nearest $10\text{ km}$ grid cell center via `earshot.traffic.project` and test slant range $r_{\text{slant}} = \sqrt{\Delta x^2 + \Delta y^2 + z^2} \le 2{,}500\text{ m}$. (Because $2.5\text{ km}$ is less than the $5\text{ km}$ half-width of a $10\text{ km}$ cell, a point can only fall within $2.5\text{ km}$ of its nearest cell center.)
   - Convert UTC timestamp to solar/standard local hour $h_{\text{local}} = (\lfloor t_{\text{UTC}} / 3600 \rfloor + \text{round}(\text{lon} / 15^\circ)) \bmod 24$, and deduplicate `(cell_id, local_hour, hex)` so each distinct aircraft counts at most once per cell and local hour.
   - Compute 95% confidence intervals via $1{,}000$-replicate **spatial block bootstrap** over $1^\circ \times 1.2^\circ$ ($\approx 110\text{ km} \times 100\text{ km}$) spatial blocks ($n = 398$ blocks).

---

## 4. Results

### Part A: Testing Hypothesis $H_1$ on the 10 E5 Cases (`results/exposure/part_a_e5_cases.csv`)

| Case | Region | Distinct Props $<1.5\text{ km}$ | Distinct Props $<2.5\text{ km}$ | Distinct Props $<4.0\text{ km}$ | Distinct Jets $<2.0\text{ km}$ | Shortlist Cells Above Truth | Truth in Top-100 Shortlist? | Position Error (`err_m`) | Time Error (`start_err_s`) | Verdict | Found (`correct`)? |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `case000` | `centre_island_ny` | 0 | 0 | 0 | 14 | 4 | Yes | 38,435.1 m | +40.0 s | `no match` | **No** |
| `case001` | `los_angeles` | 2 | 7 | 12 | 0 | 137 | No | 43,938.5 m | +3,012.0 s | `no match` | **No** |
| `case002` | `dallas` | 1 | 1 | 1 | 4 | 128 | Yes | 2,315.0 m | -10.0 s | `no match` | **No** |
| `case003` | `atlanta` | 0 | 1 | 2 | 0 | 10,657 | No | 3,664.8 m | +705.0 s | `no match` | **No** |
| `case004` | `chicago` | 1 | 1 | 2 | 15 | 3 | Yes | **93.2 m** | **0.0 s** | `located` | **Yes** |
| `case005` | `denver` | 0 | 2 | 2 | 0 | 5,796 | No | 29,640.2 m | +3,505.0 s | `ambiguous` | **No** |
| `case006` | `phoenix` | 0 | 0 | 2 | 0 | 57 | Yes | **72.9 m** | **0.0 s** | `no match` | **Yes** |
| `case007` | `seattle` | 5 | 6 | 7 | 0 | 612 | No | 26,063.0 m | +2,015.0 s | `no match` | **No** |
| `case008` | `wichita_ks` | 4 | 4 | 5 | 2 | 0 | Yes | **145.7 m** | **0.0 s** | `ambiguous` | **Yes** |
| `case009` | `ames_ia` | 1 | 2 | 3 | 0 | 883 | No | 27,274.0 m | +2,830.0 s | `no match` | **No** |

**Part A Finding (Does any close-prop count separate found from not-found?):**
- **No single close-prop count alone separates found from not-found across all 10 cases.**
  - While all 3 found cases (`chicago`, `phoenix`, `wichita_ks`) have **$\ge 2$ distinct props within $4.0\text{ km}$** (`2`, `2`, and `5` respectively, whereas `centre_island_ny` has `0` and `dallas` has `1`), `phoenix` has **0** props within $2.5\text{ km}$ (its two rendered props pass at $2.5\text{–}4.0\text{ km}$ plus 11 jets within $3.0\text{ km}$), and `chicago` has only **1** prop within $2.5\text{ km}$ (plus 15 jets within $2.0\text{ km}$).
  - Conversely, the two highest-prop-density cases—`los_angeles` ($7$ distinct props $<2.5\text{ km}$, $12 < 4.0\text{ km}$) and `seattle` ($6 < 2.5\text{ km}$, $7 < 4.0\text{ km}$)—are **not found** because the coarse shortlist ranks $137$ and $612$ cells above truth (`region_in_shortlist = False`).
  - **What actually separates found from not-found ($10/10$ cases):** The conjunction of **(1) Truth surviving into the top-100 coarse shortlist (`region_in_shortlist == True` and `shortlist_cells_above_truth < 100`) AND (2) $\ge 2$ distinct tonal aircraft within $4.0\text{ km}$** separates all 3 found cases (`chicago`, `phoenix`, `wichita_ks`) from all 7 not-found cases with zero errors (`centre_island_ny` and `dallas` survive the shortlist through jet loudness, but have $0$ and $1$ props $<4\text{ km}$ so fine Doppler search cannot pinpoint them within $1\text{ km}$).

---

### Part B: CONUS 10 km Exposure Map & Share of Area / Population (`2025-07-15`)

Let $\lambda_{30\text{m}} = 0.5 \times (\text{distinct props/hr within } 2.5\text{ km slant range})$ denote the expected number of close prop flybys per 30-minute window in a $10\text{ km}$ grid cell. Table below reports the share of cells achieving $\lambda_{30\text{m}} \ge 1, 2, 4$ with 95% spatial-block bootstrap confidence intervals ($n = 82{,}070$ all CONUS cells; $n = 47{,}212$ low-altitude covered cells; plus population-weighted share across the top 30 US metropolitan areas + rural baseline):

| Window (`2025-07-15`) | Metric / Threshold | All CONUS Area ($n=82{,}070$) | Covered CONUS Area ($n=47{,}212$) | US Population-Weighted Share |
|---|---|---|---|---|
| **09:00 Local (Morning Peak)** | $\ge 1$ prop / 30 min ($\ge 2\text{/hr}$) | **4.38%** `[3.71%, 5.02%]` | **7.38%** `[6.39%, 8.44%]` | **38.34%** |
| | $\ge 2$ props / 30 min ($\ge 4\text{/hr}$) | **1.30%** `[1.03%, 1.58%]` | **2.15%** `[1.71%, 2.63%]` | **18.54%** |
| | $\ge 4$ props / 30 min ($\ge 8\text{/hr}$) | **0.28%** `[0.19%, 0.38%]` | **0.45%** `[0.30%, 0.62%]` | **6.17%** |
| **14:00 Local (Mid-Afternoon)** | $\ge 1$ prop / 30 min ($\ge 2\text{/hr}$) | **3.46%** `[2.91%, 4.08%]` | **5.96%** `[5.07%, 6.98%]` | **36.39%** |
| | $\ge 2$ props / 30 min ($\ge 4\text{/hr}$) | **0.96%** `[0.73%, 1.22%]` | **1.66%** `[1.24%, 2.09%]` | **17.28%** |
| | $\ge 4$ props / 30 min ($\ge 8\text{/hr}$) | **0.19%** `[0.12%, 0.26%]` | **0.32%** `[0.21%, 0.45%]` | **5.58%** |
| **20:00 Local (Evening)** | $\ge 1$ prop / 30 min ($\ge 2\text{/hr}$) | **0.92%** `[0.72%, 1.11%]` | **1.56%** `[1.25%, 1.89%]` | **12.22%** |
| | $\ge 2$ props / 30 min ($\ge 4\text{/hr}$) | **0.15%** `[0.10%, 0.22%]` | **0.26%** `[0.17%, 0.38%]` | **3.26%** |
| | $\ge 4$ props / 30 min ($\ge 8\text{/hr}$) | **0.02%** `[0.01%, 0.04%]` | **0.04%** `[0.02%, 0.06%]` | **0.40%** |
| **Daytime Mean (08:00–18:00)** | $\ge 1$ prop / 30 min ($\ge 2\text{/hr}$) | **1.89%** `[1.46%, 2.34%]` | **3.22%** `[2.52%, 3.92%]` | **30.75%** |
| | $\ge 2$ props / 30 min ($\ge 4\text{/hr}$) | **0.52%** `[0.37%, 0.70%]` | **0.88%** `[0.62%, 1.16%]` | **13.00%** |
| | $\ge 4$ props / 30 min ($\ge 8\text{/hr}$) | **0.12%** `[0.08%, 0.17%]` | **0.20%** `[0.13%, 0.28%]` | **3.87%** |

---

### Summer vs. Winter & Weekday vs. Weekend Comparison (`results/exposure/exposure_by_hour.csv`)

| Day | Season / Day Type | Covered Cells ($n$) | Mean Covered Props/hr at **09:00** | Mean Covered Props/hr at **14:00** | Peak Local Hour (Mean Covered Rate) | Covered Area $\ge 1$ / 30 min at Peak Hour | Covered Area $\ge 2$ / 30 min at Peak Hour |
|---|---|---:|---:|---:|---|---:|---:|
| **`2025-07-15`** | Summer Tuesday | $47{,}212$ | **0.368 / hr** | 0.299 / hr | **10:00** (`0.372 / hr`) | **7.57%** | **2.08%** |
| **`2025-07-12`** | Summer Saturday | $45{,}494$ | **0.375 / hr** | 0.227 / hr | **09:00** (`0.375 / hr`) | **7.45%** | **2.38%** |
| **`2025-01-15`** | Winter Wednesday | $42{,}238$ | 0.283 / hr | **0.362 / hr** | **15:00** (`0.367 / hr`) | **7.20%** | **2.23%** |

1. **Diurnal Shift Between Summer and Winter:**
   - **Summer (`2025-07-15` & `2025-07-12`):** GA prop flying starts early ($06:00\text{–}07:00$ local) and peaks sharply at **09:00–10:00 local** (`0.372–0.375` props/hr per covered cell), then drops by $20\text{–}40\%$ by **14:00–15:00 local** as surface heating and afternoon convective turbulence build.
   - **Winter (`2025-01-15`):** Early-morning activity at 07:00 local is **$2.2\times$ lower** than in July (`0.132` vs. `0.291` props/hr) and 09:00 local is **$23\%$ lower** (`0.283` vs. `0.368` props/hr), because of later sunrise and cold morning temperatures. Instead, winter activity climbs steadily into a **14:00–15:00 local afternoon peak** (`0.362–0.367` props/hr), concentrated heavily in sun-belt flight-training states (Florida, Arizona, Texas, Southern California) while northern states experience reduced low-altitude coverage ($42{,}238$ covered cells in January vs. $47{,}212$ in July, $-10.5\%$).

---

## 5. What Could Bias This Analysis (Coverage & Method Caveats)

1. **ADS-B Coverage $\ne$ True Low-Altitude Traffic:**
   - `adsb.lol` relies on volunteer ground receivers whose line-of-sight is blocked by terrain and Earth curvature below $1{,}000\text{ m}$ AGL in rural areas. Across CONUS, **$42.5\%$ of $10\text{ km}$ cells ($34{,}858 / 82{,}070$)** have zero recorded points below $1{,}000\text{ m}$ MSL within $30\text{ km}$ all day (shown by the cyan contour in `results/exposure/exposure_map_3hours.png`). Furthermore, in the Mountain West (Rockies, Great Basin, Colorado Plateau), ground elevation itself exceeds $1{,}000\text{–}2{,}000\text{ m}$ MSL, so using barometric altitude $<1{,}000\text{ m}$ MSL over-flags high-elevation terrain as "doubtful coverage" while using $r_{\text{slant}} = \sqrt{\Delta x^2 + \Delta y^2 + z_{\text{MSL}}^2} \le 2.5\text{ km}$ undercounts aircraft flying low *above ground level* (AGL) over high terrain ($z_{\text{MSL}} > 1{,}500\text{ m}$).
2. **Non-Equipped VFR Aircraft:**
   - Under 14 CFR § 91.225, aircraft without an electrical system (e.g., vintage Cubs, gliders, ultralights) and aircraft operating outside Mode C veil / Class B/C airspace below $10{,}000\text{ ft}$ MSL are not required to transmit ADS-B Out. Rural crop-dusters and backcountry props are therefore undercounted in ADS-B exposure maps.
3. **Single-Day Weather Realizations:**
   - Using three individual days (`2025-07-15`, `2025-07-12`, `2025-01-15`) captures synoptic weather systems present on those specific dates (e.g., afternoon thunderstorms in the Midwest/Southeast on July 12).
