# Eclipse Soundscapes Ground-Truth Pilot Summary (T4)

## 1. Site Selection & Recording Characteristics (`results/eclipse_pilot/sites.csv`)

We selected **20 sites** across **8 US states** (`IL`, `MA`, `ME`, `MO`, `NY`, `OH`, `TX`, `VA`) from the NASA Eclipse Soundscapes 2024 dataset (`eclipsesoundscapes` Zenodo community), all satisfying:
- `upload_issue` empty
- `coord_decimals >= 5` (5 to 8 decimal places; `shared_coords = 1`)
- Distance **3.38–18.72 km** ($\le 20\text{ km}$) from a civilian general-aviation airport (`KUVA`, `K8G1`, `KPYM`, `KPQI`, `KB21`, `KSGH`, `KCNW`, `K5C1`, `KHQZ`, `K1T7`, `KT82`, `KGQQ`, `KCGF`, `KCZT`, `KFCI`, `KPOF`, `K0G7`, `K1B6`, `K20N`, `KMDH`)
- Daytime recording on **2024-04-08** (`12:40` to `20:17 UTC`).

### Key Dataset Oddities Discovered
1. **`DEFAULT` vs. `CUSTOM` switch mismatch (continuous 12.43 h files):** Every site with `upload_issue` empty has `CONFIG.TXT` specifying a 55 s recording / 5 s sleep duty cycle at **48,000 Hz** (`Medium` gain), yet the physical AudioMoth switch was left in `DEFAULT`. As a result, each unit recorded continuous uncompressed 16-bit WAV files up to the FAT32 4 GiB limit (`4,294,944,488` bytes, **44,739 s / 12.43 h**), including a 488-byte WAV header (`LIST`/`INFO` metadata chunk with `data` starting at offset 480).
2. **Zero-byte trailing WAVs:** Once the SD card filled up with continuous 4 GiB WAVs, 14 of the 20 recorders continued creating **1 to 1,015 zero-byte `.WAV` entries** in the ZIP archive.
3. **`1970*` timestamps:** 4 of the 20 sites (`ESID#175`, `426`, `755`, `756`) contain 1–2 initial files named `19700101_000000.WAV` written before the real-time clock was set.
4. **AudioMoth RTC drift:** Comparing spectrogram CPA against ADS-B CPA on `ESID#377` shows an ~55 s clock offset (`t ≈ 1210 s` acoustic vs. `1150.5 s` nominal filename clock), confirming why blind local search needs a start-time window around the nominal WAV filename timestamp.

---

## 2. Spectrogram & ADS-B Match Results (`results/eclipse_pilot/labels.csv`)

We extracted 5–21 minute daytime WAV excerpts (`data/eclipse_pilot/ESID_<id>/`, gitignored) via HTTP Range requests, computed 60–450 Hz whitened spectrograms (`data/eclipse_pilot/spectrograms/`), and fetched `2024.04.08` ADS-B tracks (`data/eclipse_pilot/adsb/esid_<id>_20240408.parquet`, ±30 km box).

- **6 of 20 sites (30 %)** have at least one **clearly visible/audible propeller Doppler sweep** in the extracted excerpt that matches an ADS-B-tracked propeller aircraft passing within 6 km (**8 matched prop flybys** + **1 unmatched visible prop sweep**):
  1. **`ESID#917` (NY, 18.7 km from `K20N`):** `20240408_170233.WAV` at `t = 526.0 s` — Beechcraft Bonanza (`BE33`, hex `ac6f64`, CPA **1,627 m**, **60** ridge inliers, $f_0 = 122.2\text{ Hz}$); textbook 10-harmonic sweep across 75–440 Hz.
  2. **`ESID#912` (MA, 6.2 km from `K1B6`):** `20240408_150603.WAV` — three matched prop flybys: Vans RV-7 (`RV7`, hex `a4efca`, CPA **1,108 m** at `t = 226.5 s`, **41** ridge inliers, $f_0 = 170.3\text{ Hz}$) plus two Piper Cherokees (`P28A`, hex `a2ba3f`, CPA **1,178 m** at `t = 335.5 s`, **25** inliers; hex `a46abc`, CPA **5,411 m** at `t = 461.5 s`, **20** inliers).
  3. **`ESID#910` (NY, 17.4 km from `K0G7`):** `20240408_124049.WAV` at `t = 369.0 s` — Cessna 172 (`C172`, hex `a4023d`, CPA **4,921 m**, **32** ridge inliers, $f_0 = 73.5\text{ Hz}$).
  4. **`ESID#786` (OH, 18.3 km from `KCGF`):** `20240408_174126.WAV` at `t = 605.0 s` — Cessna 152 (`C152`, hex `a5ac16`, CPA **2,078 m**, **16** ridge inliers, $f_0 = 321.4\text{ Hz}$); clear 6-harmonic sweep across `t = 560–635 s`.
  5. **`ESID#756` (TX, 6.6 km from `KHQZ`):** `20240408_182138.WAV` at `t = 278.0 s` — Piper Cherokee (`P28A`, hex `a3ca22`, CPA **5,923 m**, **17** ridge inliers, $f_0 = 74.3\text{ Hz}$), plus an earlier visible 4-harmonic prop sweep at `t = 225.0 s` without an ADS-B track (`matched_hex` empty).
  6. **`ESID#377` (OH, 5.4 km from `KSGH`):** `20240408_154747.WAV` at `t = 1210.0 s` — Diamond DA40 (`DA40`, hex `a519b3`, CPA **1,415 m**, **11** ridge inliers, $f_0 = 422.3\text{ Hz}$); strong 6-harmonic sweep at `t = 1190–1240 s` (~55 s after ADS-B CPA due to AudioMoth clock offset).
- **2 additional sites (`ESID#755`, `ESID#757`)** have 7 close business/commercial jet passes (`B38M` at 1,599 m, `H25B` at 2,851 m, `A319`/`C68A`/`BE40` at 4.2–5.8 km) logged as `jet` windows in `labels.csv`, and **5 more sites (`ESID#175`, `281`, `426`, `762`, `921`)** have ADS-B prop flybys later in their 12.4-hour recordings (`t = 1,057–3,495 s`).
- **3 rural border/northern sites (`ESID#333`, `341` in Maine; `ESID#792` in SW Texas)** had zero `adsb.lol` receiver coverage in their 30 km bounding box on `2024-04-08`.
