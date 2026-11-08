# T6 Summary: Where and When Could Acoustic Aircraft Localization Work? (ADS-B Exposure)

## 1. Question & Hypothesis

- **Question:** Where across the continental United States (CONUS), and at what local hours and seasons, does general-aviation (GA) propeller/rotor traffic pass frequently enough within $2.5\text{ km}$ slant range above ground level (AGL) to support outdoor acoustic localization?
- **Hypothesis ($H_1$):** A 30-minute outdoor audio recording is only locatable by track-before-detect when it contains at least $k$ distinct propeller/rotor/unknown tonal flybys passing within $\approx 2.5\text{ km}$ slant range. We test on the 10 synthetic E5 benchmark cases whether any close-prop count separates found (`err_m < 1000 m` and `|start_err_s| < 60 s`) from not-found cases, and map the expected hourly rate of distinct prop aircraft within $2.5\text{ km}$ AGL slant range across a $10\text{ km}$ CONUS grid.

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
- **Grid Definition, Terrain Elevation (AGL), & Coverage Classification:**
  - Regular $10\text{ km}$ grid over $24.5^\circ\text{N}\text{–}49.5^\circ\text{N}$ ($\Delta\text{lat} = 0.09^\circ$, $278$ rows) and $124.5^\circ\text{W}\text{–}66.5^\circ\text{W}$ ($\Delta\text{lon} = 0.115^\circ$, $505$ columns; $140{,}390$ total bounding-box cells).
  - **Terrain Elevation Surface (`elev_m`):** Interpolated onto the $10\text{ km}$ grid from $32{,}662$ surveyed US/CA/MX airport, airfield, and heliport elevations in the public OurAirports database (`LinearNDInterpolator` + `NearestNDInterpolator` fallback, $\sigma = 0.75\text{ cell}$ Gaussian smoothing). Every aircraft's height above ground is computed relative to its local cell elevation: $z_{\text{AGL}} = z_{\text{baro, MSL}} - \text{elev}_{\text{m}}(\text{cell})$.
  - **CONUS Airspace Cells ($n = 82{,}070$ on `2025-07-15`):** Grid cells within $30\text{ km}$ of any recorded ADS-B track point (excluding open-ocean and unmonitored border margins).
  - **Low-Altitude Covered Cells ($n = 59{,}948$ on `2025-07-15`, $73.0\%$ of CONUS cells):** Grid cells within $30\text{ km}$ ($3$ grid steps) of at least one ADS-B track point recorded below $1{,}000\text{ m}$ **AGL** ($0 < z_{\text{AGL}} < 1{,}000\text{ m}$) during the 24-hour day.
  - **Doubtful Low-Altitude Coverage Cells ($n = 22{,}122$ on `2025-07-15`, $27.0\%$ of CONUS cells):** Grid cells with no track point below $1{,}000\text{ m}$ AGL within $30\text{ km}$ all day due to lack of low-level terrestrial ADS-B receiver line-of-sight or sparse rural traffic.

---

## 3. Method

1. **Part A (`run_part_a` in `scripts/exposure_map.py`):**
   - For each `case*.json`, classify rendered aircraft into tonal (`cls != "jet"`, i.e. `prop`, `rotor`, `unknown`) and `jet` (`cls == "jet"`).
   - Count both total rendered passes and distinct ICAO hex codes passing within slant range $r_{\min} < 1.5\text{ km}$, $< 2.5\text{ km}$, and $< 4.0\text{ km}$ for tonal aircraft, and $< 2.0\text{ km}$ / $< 3.0\text{ km}$ for jets.
   - Join with `cases_dense_v2_one_per_aircraft.jsonl` (`correct = (err_m < 1000 m) and (|start_err_s| < 60 s)`) and `benchmark_v2.json` (`shortlist_cells_above_truth`, `region_in_shortlist`).
2. **Part B (`analyze_day_exposure` in `scripts/exposure_map.py`):**
   - Load each day's parquet via `earshot.adsb.load_day`, classify each aircraft's ICAO type via `earshot.adsb.engine_class` (`non_jet = engine_class(type) != "jet"`), and subtract the cell's terrain elevation `elev_m` to obtain height above ground $z_{\text{AGL}}$.
   - Filter to non-jet points with $0 < z_{\text{AGL}} \le 2{,}500\text{ m}$ and process CONUS in $5^\circ$ latitude tiles to keep peak memory below $2.5\text{ GB}$.
   - Project each track point relative to its nearest $10\text{ km}$ grid cell center via `earshot.traffic.project` and test slant range above ground $r_{\text{slant}} = \sqrt{\Delta x^2 + \Delta y^2 + \max(0, z_{\text{AGL}} - 1.5)^2} \le 2{,}500\text{ m}$.
   - Convert UTC timestamp to local solar/standard hour $h_{\text{local}} = (\lfloor t_{\text{UTC}} / 3600 \rfloor + \text{round}(\text{lon} / 15^\circ)) \bmod 24$, and deduplicate `(cell_id, local_hour, hex)` so each distinct aircraft counts at most once per cell and local hour.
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
- **No close-prop count separates found from not-found.**
  - The two cases with the *highest* number of close prop flybys—`los_angeles` ($7$ distinct props $<2.5\text{ km}$, $12 < 4.0\text{ km}$) and `seattle` ($6 < 2.5\text{ km}$, $7 < 4.0\text{ km}$)—both **fail** because the true region never makes the top-100 coarse shortlist (`shortlist_cells_above_truth = 137` and `612`, `region_in_shortlist = False`).
  - Meanwhile, `phoenix` is found (`err_m = 72.9 m`) with **0** props under $2.5\text{ km}$ ($2$ props between $2.5\text{ km}$ and $4.0\text{ km}$), and `chicago` is found (`err_m = 93.2 m`) with only **1** prop under $2.5\text{ km}$ ($2 < 4.0\text{ km}$).
  - Thus, hypothesis $H_1$ in its simple threshold form is rejected on the 10 E5 cases: having many close props is not sufficient when coarse shortlist recall fails in dense traffic basins (`los_angeles`, `seattle`, `denver`, `atlanta`, `ames_ia`), whereas among the 5 cases that *do* survive into the top-100 shortlist (`centre_island_ny`, `dallas`, `chicago`, `phoenix`, `wichita_ks`), `centre_island_ny` ($0$ props $<4\text{ km}$) and `dallas` ($1$ prop $<4\text{ km}$) fail fine localization while the 3 cases with $\ge 2$ props $<4\text{ km}$ succeed.

---

### Part B: CONUS 10 km Exposure Map & Share of Area (`2025-07-15`, AGL Slant Range)

Let $\lambda_{30\text{m}} = 0.5 \times (\text{distinct props/hr within } 2.5\text{ km AGL slant range})$ denote the expected number of close prop flybys per 30-minute window in a $10\text{ km}$ grid cell. Table below reports the share of CONUS cells achieving $\lambda_{30\text{m}} \ge 1, 2, 4$ with 95% spatial-block bootstrap confidence intervals ($n = 82{,}070$ all CONUS cells; $n = 59{,}948$ low-altitude covered cells):

| Window (`2025-07-15`) | Metric / Threshold | All CONUS Area ($n=82{,}070$) | Covered CONUS Area ($n=59{,}948$) |
|---|---|---|---|
| **09:00 Local (Morning Peak)** | $\ge 1$ prop / 30 min ($\ge 2\text{/hr}$) | **4.98%** `[4.25%, 5.72%]` | **6.82%** `[5.96%, 7.77%]` |
| | $\ge 2$ props / 30 min ($\ge 4\text{/hr}$) | **1.46%** `[1.17%, 1.78%]` | **2.00%** `[1.57%, 2.42%]` |
| | $\ge 4$ props / 30 min ($\ge 8\text{/hr}$) | **0.33%** `[0.22%, 0.45%]` | **0.45%** `[0.29%, 0.61%]` |
| **14:00 Local (Mid-Afternoon)** | $\ge 1$ prop / 30 min ($\ge 2\text{/hr}$) | **3.80%** `[3.20%, 4.44%]` | **5.19%** `[4.48%, 5.95%]` |
| | $\ge 2$ props / 30 min ($\ge 4\text{/hr}$) | **1.03%** `[0.80%, 1.30%]` | **1.42%** `[1.10%, 1.78%]` |
| | $\ge 4$ props / 30 min ($\ge 8\text{/hr}$) | **0.19%** `[0.12%, 0.27%]` | **0.27%** `[0.18%, 0.37%]` |
| **20:00 Local (Evening)** | $\ge 1$ prop / 30 min ($\ge 2\text{/hr}$) | **1.00%** `[0.79%, 1.21%]` | **1.37%** `[1.10%, 1.68%]` |
| | $\ge 2$ props / 30 min ($\ge 4\text{/hr}$) | **0.17%** `[0.11%, 0.24%]` | **0.23%** `[0.15%, 0.33%]` |
| | $\ge 4$ props / 30 min ($\ge 8\text{/hr}$) | **0.03%** `[0.01%, 0.04%]` | **0.04%** `[0.02%, 0.06%]` |
| **Daytime Mean (08:00–18:00)** | $\ge 1$ prop / 30 min ($\ge 2\text{/hr}$) | **2.06%** `[1.63%, 2.55%]` | **2.82%** `[2.25%, 3.44%]` |
| | $\ge 2$ props / 30 min ($\ge 4\text{/hr}$) | **0.57%** `[0.41%, 0.76%]` | **0.78%** `[0.56%, 1.03%]` |
| | $\ge 4$ props / 30 min ($\ge 8\text{/hr}$) | **0.13%** `[0.08%, 0.19%]` | **0.18%** `[0.11%, 0.27%]` |

- **Effect of Using Height Above Ground (AGL) vs. Sea Level (MSL):**
  - Subtracting local terrain elevation (`elev_m`) restores high-elevation GA corridors across the Mountain West that were previously missed under MSL filtering: around Denver (`39.53°N, -104.72°W`, `elev_m = 1756 m` and `39.98°N, -105.30°W`, `elev_m = 1861 m`), the 09:00 local mean rate is **`7.60`** and **`4.60` props/hr** per $10\text{ km}$ cell, and low-altitude covered cells across CONUS increase from $47{,}212$ ($57.5\%$) to **$59{,}948$ ($73.0\%$)**.

---

### Summer vs. Winter & Weekday vs. Weekend Comparison (`results/exposure/exposure_by_hour.csv`)

| Day | Season / Day Type | Covered Cells ($n$) | Mean All-CONUS Props/hr at **09:00** | Mean All-CONUS Props/hr at **14:00** | Peak Local Hour (All-CONUS / Covered Rate) | All-CONUS Area $\ge 1$ / 30 min at Peak Hour | Covered Area $\ge 1$ / 30 min at Peak Hour |
|---|---|---:|---:|---:|---|---:|---:|
| **`2025-07-15`** | Summer Tuesday | $59{,}948$ | **0.253 / hr** | 0.191 / hr | **09:00** (`0.253 / 0.346 / hr`) | **4.99%** (10:00) | **6.83%** (10:00) |
| **`2025-07-12`** | Summer Saturday | $57{,}968$ | **0.253 / hr** | 0.146 / hr | **09:00** (`0.253 / 0.349 / hr`) | **4.97%** (09:00) | **6.87%** (09:00) |
| **`2025-01-15`** | Winter Wednesday | $52{,}133$ | 0.182 / hr | **0.233 / hr** | **15:00** (`0.234 / 0.338 / hr`) | **4.57%** (15:00) | **6.61%** (15:00) |

1. **Diurnal Shift Between Summer and Winter:**
   - **Summer (`2025-07-15` & `2025-07-12`):** GA prop flying starts early ($06:00\text{–}07:00$ local) and peaks at **09:00–10:00 local** (`0.247–0.253` props/hr across all CONUS cells; `0.340–0.349` across covered cells), then drops by $25\text{–}42\%$ by **14:00–15:00 local** as surface heating and afternoon convective turbulence build.
   - **Winter (`2025-01-15`):** Early-morning activity at 07:00 local is **$2.4\times$ lower** than in July (`0.086` vs. `0.205` props/hr) and 09:00 local is **$28\%$ lower** (`0.182` vs. `0.253` props/hr) due to later sunrise and cold morning temperatures. Instead, winter activity climbs steadily into a **14:00–15:00 local afternoon peak** (`0.233–0.234` props/hr all CONUS; `0.336–0.338` covered), concentrated in sun-belt flight-training states (Florida, Arizona, Texas, Southern California) while northern states experience reduced low-altitude activity ($52{,}133$ covered cells in January vs. $59{,}948$ in July, $-13.0\%$).

---

## 5. What Could Bias This Analysis (Coverage & Method Caveats)

1. **ADS-B Coverage $\ne$ True Low-Altitude Traffic:**
   - `adsb.lol` relies on volunteer ground receivers whose line-of-sight is blocked by terrain and Earth curvature below $1{,}000\text{ m}$ AGL in remote areas. Across CONUS, **$27.0\%$ of $10\text{ km}$ cells ($22{,}122 / 82{,}070$)** have zero recorded points below $1{,}000\text{ m}$ AGL within $30\text{ km}$ all day (shown by the cyan contour in `results/exposure/exposure_map_3hours.png`).
2. **Barometric Altitude vs. Geometric Height & Airport-Interpolated Terrain:**
   - The parquet files store barometric altitude (`alt_baro_ft`, standard $29.92\text{ inHg}$ above $18{,}000\text{ ft}$ or uncorrected pressure altitude), which can differ from geometric MSL altitude by $\pm 50\text{–}150\text{ m}$ under non-standard sea-level pressure or temperature. In addition, interpolating terrain elevation from airports captures valley and plateau floors where airfields sit, which can underestimate ridge-top terrain elevation in steep mountain ranges between airports.
3. **Non-Equipped VFR Aircraft:**
   - Aircraft without electrical systems and VFR aircraft operating outside Mode C veil / Class B/C airspace below $10{,}000\text{ ft}$ MSL are not required to transmit ADS-B Out (14 CFR § 91.225), so rural agricultural and backcountry prop flights are undercounted.
