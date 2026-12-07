# Earshot v2 — Research Notebook (NYC `81zxtE82Eik`)

Clean, from-scratch rebuild of the Doppler acoustic localization pipeline on branch `matdou/dev2` (zero legacy `earshot/` imports).  
**Dataset:** NYC Spuyten Duyvil YouTube stream `81zxtE82Eik` (`40.876903, -73.917781`, 10 hours of `8 kHz` audio) + 2 days of ADS-B (`adsb_20251021_nyc.parquet` & `adsb_20251022_nyc.parquet` for UTC midnight overflow) + frozen per-hour clocks from `results/youtube_nyc20/clocks.csv`.

---

## Step 1 — Clean 4-Module Architecture

Each task is isolated in its own small file inside `v2/`:

1. **[`audio.py`](../v2/core/audio.py)** — Decode audio via `ffmpeg` (`8 kHz` mono float32) and compute log-power STFT spectrogram `S[t, f]`.
2. **[`tracks.py`](../v2/core/tracks.py)** — Load multi-day ADS-B parquets, convert `(lat, lon, alt)` → local ENU `(x, y, z)` meters, split gaps.
3. **[`doppler.py`](../v2/core/doppler.py)** — Compute exact retarded arrival time `t_rec = t_emit + dist / 343.0` and Doppler ratio `r(t) = 1 / (dt_rec / dt_emit)`.
4. **[`score.py`](../v2/core/score.py)** — Numba `@njit(parallel=True)` `O(1)` frequency prefix-sum local-contrast scanner:
   `z(dt) = max_{f0} [ mean_t(on - off) / std_t(on - off) · √n ]` over a 2% log-spaced `f0` grid.

- **Synthetic sanity check:** recovered exact `dt = +0.0 s`, `f0 = 119.99 Hz` (truth `120.0 Hz`), `z = 109.4`.
- **Single-hour sanity check ([`run_nyc.py`](../v2/experiments/run_nyc.py)):** Hour 0 summed peak landed at `dt = -0.5 s` (`z = 87.3`, 4/4 `B407` helicopters within `±0.5 s`).

![Hour 0 Passes Overlay](../v2/out/passes_overlay.png)
![Hour 0 Time Scan](../v2/out/time_scan.png)

---

## Step 2 — Scale to All 285 NYC Passes & Improve Per-Pass Detection

We cached all **285 true passes** across all 10 hours (`19 prop`, `54 rotor`, `209 jet`, `3 other`) as 100 s clips in `v2/cache/nyc_all/` ([`dataset.py`](../v2/experiments/dataset.py)) and ran systematic ablations ([`bench.py`](../v2/experiments/bench.py), [`ablate_bins.py`](../v2/experiments/ablate_bins.py)).  
A pass counts as a **local timing hit** if the argmax over `dt ∈ [-25, +25] s` lands within `|dt| ≤ 2 s`.

### Progression of Improvements (All 285 Passes)

| Stage | Wall time (285 passes) | ms / pass | Total Hits (`\|dt\| ≤ 2 s`) | Prop (`19`) | Rotor (`54`) | Jet (`209`) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Baseline unified** (`2048 / 4h / 60–800 Hz`) | `26.8 s` | `94 ms` | **`20.7%`** (`59/285`) | `31.6%` (`6`) | `50.0%` (`27`) | `12.0%` (`25`) |
| **2. Per-class bins & bands** (`prop:4096/4h`, `rotor:2048/4h`, `jet:512/1h/±12s`) | `16.7 s` | `59 ms` | **`45.6%`** (`130/285`) | `42.1%` (`8`) | `50.0%` (`27`) | `45.0%` (`94`) |
| **3. + Median-per-freq subtraction** (`logpow - median_t`) | `18.0 s` | `63 ms` | **`54.4%`** (`155/285`) | `47.4%` (`9`) | `64.8%` (`35`) | `52.6%` (`110`) |
| **4. + More harmonics** (`prop: 8h`, `rotor: 6h`, uniform mean) | `20.8 s` | `73 ms` | **`57.9%`** (`165/285`) | `63.2%` (`12`) | `75.9%` (`41`) | `52.6%` (`110`) |
| **5. + 2D bin-size optimum** (`rotor: 4096/h4/f2`, `jet: 512/h4`) | `60.4 s` | `214 ms` | **`62.1%`** (`175/282`) | **`63.2%`** (`12`) | **`83.3%`** (`45`) | **`56.5%`** (`118`) |

### Key Findings from Per-Pass Ablations
- **Per-class STFT bins are essential:** Slow, narrow low-frequency props & rotors (`50–400 Hz`) peak at **fine frequency bins** (`nperseg = 4096`, `df = 2.0 Hz`); fast-sweeping high-frequency jets (`300–3000 Hz`) peak at **coarse frequency / fine time bins** (`nperseg = 512`, `df = 15.6 Hz`). This acts as a fast 2-band approximation to a log-frequency (Constant-Q) spectrogram.
- **Harmonics:** Increasing `rotor` from `4 → 6` harmonics and `prop` from `4 → 8` fixed octave-doubling (e.g. `B429` jumping to `2·f0 = 149 Hz` instead of `76 Hz` to reach `5·f0 ≈ 425 Hz`). Simple **uniform harmonic averaging** beat per-harmonic L2 GLRT (`57.9%` vs `54.0%`) because requiring all harmonics rejects single-tone background hum.
- **Median-per-frequency subtraction:** Kills stationary NYC hum (`100/200/300 Hz`) and improved every class.
- **Prefix-sum (`cumsum`) speedup:** Made flanking-band means `O(1)` in [`score.py`](../v2/core/score.py), cutting scan time **2–2.4×**.
- **Remaining closest misses (`< 960 m`):** 6 of the top 8 closest misses are **close overhead jets** whose signature at CPA is a massive **broadband exhaust roar** rather than a narrow fan tone.

![2D STFT Bin-Size Ablation](../v2/out/ablation_bins_285.png)
![Hit Rate by Slant Distance](../v2/out/hits_by_distance.png)
![Closest Misses After 2D Bin Ablation](../v2/out/misses_best_bins.png)

---

## Step 3 — Blind 1-Hour Scan (Per-Pass vs Rigid Comb)

### 3A. Single-Pass Blind 1-Hour Scan ([`scan_hour.py`](../v2/experiments/scan_hour.py))
Scanning each of the 30 passes in Hour 0 across **every 1-second timestamp in the full 3,600 s audio** (`~3,573` shifts/pass, **80.0 s** total with multi-core `prange`):
- **Clock check:** Zero clock error — all global winners landed at `dt = +0.1 s, +0.1 s, +0.5 s` (median `+0.14 s`).
- **True-moment rank:** Rotors ranked at **98.9% median percentile** and jets at **92.4%** across all 3,600 seconds.
- **Why single-pass global argmax is only `3/30` (`10%`):** Other aircraft of the *same type* flying the *same NYC corridor* 10–30 minutes away produce identical Doppler shapes and steal the global max (e.g. all 6 `B407` helicopters spike at each other's timestamps).

![Hour 0 Blind 1-Hour Summary](../v2/out/hour0_summary.png)
![Hour 0 Blind 1-Hour Closest Misses](../v2/out/hour0_misses.png)

### 3B. Rigid-Comb 1-Hour Scan ([`comb_hour.py`](../v2/experiments/comb_hour.py))
Sliding all **16 passes** in the middle 30 minutes (`[15, 45] min`) together as one rigid comb across `dt ∈ [-14.5, +14.5] min` (`1,741` shifts, **58.5 s** total, zero edge bias):
- **Global peak:** **`dt = +0.0 s`** (exact zero error)
- **Score:** **`Z_comb = 107.7`** vs worst false alarm anywhere in 29 minutes = **`31.5`** (**3.4×** separation)
- **Comb SNR:** **`14.9 σ`** above the `±14.5 min` background (12 of 16 aircraft light up together at `dt = 0`).

![Rigid-Comb 1-Hour Localization](../v2/out/comb_hour0.png)

---

## Step 4 — Spatial Sensitivity & Component Ablations

### 4A. Moving the Assumed Microphone Position ([`spatial_comb.py`](../v2/experiments/spatial_comb.py))
Evaluated **7 positions × 16 teeth × 361 shifts** (`±3 min`, **84.6 s** total):

| Position | `Z(dt = 0)` | Peak `Z_max` | Peak `dt` | Comb SNR |
|---|---:|---:|---:|---:|
| **`0 m` (True mic)** | **`107.2`** | **`107.2`** | **`+0.0 s`** | **`15.0 σ`** |
| `300 m East` | `81.0` | `88.1` | `+1.0 s` | `12.5 σ` |
| `1 km East` | `32.4` | `40.2` | `+2.0 s` | `4.6 σ` |
| `2 km East` | `12.8` | `31.3` | `+59.0 s` | `3.0 σ` (noise) |
| `300 m North` | `45.9` | `112.0` | `-2.0 s` | `15.0 σ` |
| `1 km North` | `14.8` | `67.6` | `-7.0 s` | `9.2 σ` |
| `2 km North` | `22.5` | `54.6` | `-15.0 s` | `6.1 σ` |

- Moving **East** (cross-corridor) collapses the spike rapidly (`-63%` at `1 km`, gone at `2 km`).
- Moving **North** (along-corridor) shifts CPA earlier (`-2 s / -7 s / -15 s`) and de-phases fast jets (`~130 m/s`) from slower helicopters (`~60 m/s`); with known `dt = 0`, `Z(0)` already drops **>2× at 300 m**.

![Spatial Sensitivity of Rigid Comb](../v2/out/spatial_comb_hour0.png)

### 4B. Rigid-Comb Component Ablation ([`ablate_comb.py`](../v2/experiments/ablate_comb.py))
Evaluated **8 ablations × 2 positions (`0 m` vs `1 km East`) × 16 teeth × 361 shifts** (**173.4 s** total):

| Ablation | Runtime (2 pos) | `0 m` SNR (`dt`) | Spatial drop (`0m / 1kmE`) | Takeaway |
|---|---:|---:|---:|---|
| **1. Full v2 (best)** | `35.5 s` | **`15.0 σ`** (`+0 s`) | **`2.66×`** | Best overall SNR & spatial sharpness |
| **2. No median sub** | `37.6 s` | `15.1 σ` (`+0 s`) | `2.45×` | Median sub helps spatial contrast |
| **3. Unified bins (`2048/4h`)** | `7.8 s` | **`6.2 σ`** (`+0 s`) | **`1.46×`** | Per-class binning is the #1 algorithmic win |
| **4. Only 1 harmonic** | `19.6 s` | `13.3 σ` (`+0 s`) | `2.25×` | Multi-harmonic comb helps rotors/props |
| **5. No Doppler (`flat f=f0`)** | `26.3 s` | **`2.3 σ`** (`-180 s`) | **`1.06×`** | **Total collapse** — Doppler curve shape is essential |
| **6. Coarser hop (`50% ovlp`)** | **`8.2 s`** | **`14.6 σ`** (`+0 s`) | **`2.54×`** | **4.3× faster** with 97% of the SNR |
| **7. Rotors only (`5 teeth`)** | `13.8 s` | `9.5 σ` (`-1 s`) | `1.55×` | Works alone; weaker spatial drop |
| **8. Jets only (`10 teeth`)** | `8.6 s` | `14.6 σ` (`+0 s`) | `2.05×` | Works alone; combining rotors+jets wins (`2.66×`) |

![Rigid-Comb Component Ablation](../v2/out/ablation_comb_hour0.png)

---

## Step 5 — 2D Spatial Localization (`3 km × 3 km` Grid)

Using the fast `50%`-overlap per-class config ([`localize_2d.py`](../v2/experiments/localize_2d.py)), we scanned a **`7×7` grid (`49` candidate mic positions, `500 m` spacing, `±1.5 km`) × 29 aircraft × 91 time shifts** (`±45 s`) in **186.3 s** (`3.67 s/grid point`; prep `4.9 s`):

| Mode | Estimated `(x, y)` | Estimated `dt` | Peak `Z_comb` | Localization Error |
|---|---:|---:|---:|---:|
| **A. Blind clock** (free `dt ∈ ±45 s`) | **`(+0 m, +0 m)`** | **`+0 s`** | **`104.2`** | **`0 m`** |
| **B. Known clock** (`dt = 0 s`) | **`(+0 m, +0 m)`** | `0 s` | **`104.2`** | **`0 m`** |

![2D Spatial Localization Heatmap](../v2/out/localize_2d_hour0.png)

### Fine Zoom (`±300 m`, `100 m` Grid)
Zoomed into `±300 m` (`7×7 = 49` grid points, `100 m` spacing, `dt ∈ ±15 s` at `0.5 s` step = `61` shifts) in **182.9 s** (`3.61 s/grid point`; prep `4.9 s`):

| Mode | Estimated `(x, y)` | Estimated `dt` | Peak `Z_comb` | Localization Error |
|---|---:|---:|---:|---:|
| **A. Blind clock** (free `dt ∈ ±15 s`) | **`(+0 m, +100 m)`** | `-1.0 s` | **`107.3`** | **`100 m`** |
| **B. Known clock** (`dt = 0 s`) | **`(-100 m, +0 m)`** | `0.0 s` | **`96.9`** | **`100 m`** |

![2D Spatial Localization Fine Zoom ±300m](../v2/out/localize_2d_zoom300m_hour0.png)

---

## Step 6 — Real-World Generalization: Unseen iPhone Recording (`3155 Broadway 4.m4a`)

Tested the general CLI pipeline ([`locate_audio.py`](../v2/experiments/locate_audio.py), [`search_manhattan.py`](../v2/experiments/search_manhattan.py)) on a brand-new, unseen 19.6-minute iPhone Voice Memo recorded in Morningside Heights (`2026-11-07 14:12:04 UTC`, real GPS `40.814806, -73.959519`) using newly streamed `adsb_20261107_nyc.parquet`.

### 6A. Signal Detection & Local Verification
- Only **1 aircraft** passed within `2.6 km` of Morningside Heights during those 19.6 min: a Cirrus **`SR22` prop (`a44090`, `1,077 m` slant, `434 m` alt)** over the Hudson River.
- All **8 predicted harmonics** locked dead-center onto the glowing Doppler curves: **`z = 20.0` (`14.9 σ`) at `dt = +0.0 s`** from the iPhone's `creation_time` metadata (`5.8 s` total runtime for `9×9` local grid).

![SR22 Doppler Match in 3155 Broadway 4.m4a](../v2/out/passes_3155_broadway_exact.png)
![Local 9x9 Grid Around 3155 Broadway](../v2/out/manhattan_3155_broadway_exact.png)

### 6B. Unbiased Whole-Manhattan Search (Zero Prior Location Knowledge)
Searched the entire island of Manhattan (`20 km × 8.5 km`, Battery Park `40.70° N` → Inwood `40.88° N`, `59` aircraft) with no grid point centered on the building:

| Scoring Formula | Runtime | Known-Clock (`dt ∈ ±2 s`) Final Error | Blind-Clock (`dt ∈ ±15 s`) Final Error | Why |
|---|---:|---:|---:|---|
| **Unnormalized `Σ (z_i - med_i)`** | `159.2 s` (`4,007` evals) | `2,837 m` (South Bronx, `Z=18.8`) | `2,959 m` (South Bronx, `Z=18.7`) | 6–8 LGA approach jets over the East River/Bronx had larger `n`, beating `n = 1` `SR22` (`Z=16.0`) |
| **Normalized `Σ (z_i - med_i) / √n`** | `138.3 s` (`3,396` evals) | **`122 m`** (`40.81584, -73.96000`, `Z=17.8`) | `2,706 m` (`Z=18.1` on coarse `750 m` grid) | Dividing by `√n` removes multi-plane noise bias → finds **3155 Broadway to within 122 m out of all of Manhattan** from 1 plane! |

*Before (`/ √n` fix — unnormalized `Σ dz` gets pulled east to the Bronx by 6–8 LGA jets):*
![Unbiased Whole-Manhattan Search (Unnormalized)](../v2/out/manhattan_whole_search.png)

*After (`Σ dz / √n` fix — locks onto Morningside Heights to within **122 m** out of 20 km × 8.5 km!):*
![Unbiased Whole-Manhattan Search (Normalized)](../v2/out/manhattan_whole_search_norm.png)

---

## 7. Failed / Dropped Experiments (Zooming Bandit Dev)

- **Per-level parameter schedules (`window_half_s`, `tol_s`, `max_slant_m`) — dropped (`experiments/ablate_zoom_params.py`):** Shrinking `window_half_s` (`25→12.5 s`), `tol_s` (`6→2 s` + re-centering), and `max_slant_m` (`3.2→2.8 km`) across zoom levels gave `28.4 m` error, whereas a **single constant `(win=18 s, tol=±4 s, slant=2.8 km)` with no schedule** got **`21.2 m`** (`Z/√n = 50.5`, `19.2 s`). Extra schedules didn't help and shouldn't exist.
- **Direct coarse Doppler zooming at `4–5 km` tiles + `±30 s` per-tooth wiggle — failed:** Opposite-direction passes inside a `5 km` tile cancel in a rigid comb (`Z/√n = 0.83`), and `±30 s` max-pooling diluted SNR into the `5–7` noise floor while airport traffic dominated the closest-20 passes (true tile ranked `#34/66`). Coarse Doppler zooming starts at `~2 km` tiles; wider areas need Stage-0 blind S-curve detection + sparse tile voting (`0.5 s`, `#1/867`).
- **i.i.d. random pass pulling vs. closest-first — worse (`experiments/ablate_bandit.py`):** Random draws wasted early bandit pulls on quiet `2.5–3 km` passes (`233–338 m` error vs. `58 m` closest-first).

---

## Next Steps
1. **Multi-hour validation** across all 10 hours of `81zxtE82Eik` (and additional NYC cameras / recordings).
2. **Broadband power-envelope detector** (`1/slant²`) to capture close overhead jets (`< 950 m`) dominated by exhaust roar.

*All execution timings are logged in [`out/timings.csv`](../v2/out/timings.csv).*
