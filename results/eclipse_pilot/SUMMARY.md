# Eclipse Soundscapes Ground-Truth Pilot Summary (T4)

## 1. Site Selection & Recording Characteristics (`data/eclipse_pilot/sites.csv`, local only: volunteer coordinates are not published)

We selected **20 sites** across **8 US states** (`IL`, `MA`, `ME`, `MO`, `NY`, `OH`, `TX`, `VA`) from the NASA Eclipse Soundscapes 2024 dataset (`eclipsesoundscapes` Zenodo community), all satisfying:
- `upload_issue` empty
- `coord_decimals >= 5` (5 to 8 decimal places; `shared_coords = 1`)
- Distance **3.38–18.72 km** ($\le 20\text{ km}$) from a civilian general-aviation airport (`KUVA`, `K8G1`, `KPYM`, `KPQI`, `KB21`, `KSGH`, `KCNW`, `K5C1`, `KHQZ`, `K1T7`, `KT82`, `KGQQ`, `KCGF`, `KCZT`, `KFCI`, `KPOF`, `K0G7`, `K1B6`, `K20N`, `KMDH`)
- Daytime recording on **2024-04-08** (`12:40` to `20:17 UTC`).

### Key Dataset Oddities Discovered
1. **`DEFAULT` vs. `CUSTOM` switch mismatch (continuous 12.43 h files):** Every site with `upload_issue` empty has `CONFIG.TXT` specifying a 55 s recording / 5 s sleep duty cycle at **48,000 Hz** (`Medium` gain), yet the physical AudioMoth switch was left in `DEFAULT`. As a result, each unit recorded continuous uncompressed 16-bit WAV files up to the FAT32 4 GiB limit (`4,294,944,488` bytes, **44,739 s / 12.43 h**), including a 488-byte WAV header (`LIST`/`INFO` metadata chunk with `data` starting at offset 480).
2. **Zero-byte trailing WAVs:** Once the SD card filled up with continuous 4 GiB WAVs, 14 of the 20 recorders continued creating **1 to 1,015 zero-byte `.WAV` entries** in the ZIP archive.
3. **`1970*` timestamps:** 4 of the 20 sites (`ESID#175`, `426`, `755`, `756`) contain 1–2 initial files named `19700101_000000.WAV` written before the real-time clock was set.

---

## 2. Spectrogram Labels, ADS-B Matching & Clock Offsets (`results/eclipse_pilot/labels.csv`)

Running `python scripts/eclipse_pilot.py` rebuilds `results/eclipse_pilot/labels.csv` end-to-end. Each row records:
- `t_in_file`: acoustic closest-approach time (s) fitted directly to the spectrogram ridge (`_fit` in `earshot/events.py`) when `source == "spectrogram"` (`NaN` when `source == "adsb_only"`).
- `source`: `spectrogram` (backed by a spectrogram Doppler sweep) vs. `adsb_only` (ADS-B pass within 6 km with no clear spectrogram ridge).
- `adsb_cpa_s` & `clock_offset_s`: predicted received CPA time from ADS-B (`t_em + r/343 - t0`) and measured recorder clock offset (`t_in_file - adsb_cpa_s`, s) on every matched flyby.

### Matched Propeller Flybys (`source == "spectrogram"`) & Clock Offsets

| Site | File | Aircraft (`hex`) | CPA (m) | Heard `t_in_file` (s) | `adsb_cpa_s` (s) | `clock_offset_s` (s) | Inliers | $f_0$ (Hz) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ESID_0377` (OH) | `20240408_154747.WAV` | `DA40` (`a519b3`) | 1,415.0 | **1,202.2** | 1,150.5 | **+51.7** | 21 | 73.7 |
| `ESID_0756` (TX) | `20240408_182138.WAV` | `P28A` (`a3ca22`) | 5,923.0 | **253.9** | 278.0 | **-24.1** | 18 | 76.0 |
| `ESID_0786` (OH) | `20240408_174126.WAV` | `C152` (`a5ac16`) | 2,077.8 | **607.0** | 605.0 | **+2.0** | 27 | 157.1 |
| `ESID_0910` (NY) | `20240408_124049.WAV` | `C172` (`a4023d`) | 4,921.3 | **369.0** | 369.0 | **+0.0** | 32 | 73.5 |
| `ESID_0912` (MA) | `20240408_150603.WAV` | `RV7` (`a4efca`) | 1,108.0 | **227.0** | 226.5 | **+0.5** | 44 | 167.3 |
| `ESID_0912` (MA) | `20240408_150603.WAV` | `P28A` (`a2ba3f`) | 1,178.0 | **336.0** | 335.5 | **+0.5** | 33 | 74.3 |
| `ESID_0912` (MA) | `20240408_150603.WAV` | `P28A` (`a46abc`) | 5,410.5 | **475.5** | 461.5 | **+14.0** | 23 | 72.6 |
| `ESID_0917` (NY) | `20240408_170233.WAV` | `BE33` (`ac6f64`) | 1,626.6 | **522.9** | 526.0 | **-3.1** | 60 | 122.2 |

### Findings on Clock Offsets & Audibility
- **6 of 20 sites (30 %)** have at least one clear propeller Doppler sweep in the spectrogram matched to an ADS-B aircraft within 6 km (**8 matched prop sweeps**).
- **Clock offset consistency:** At 4 of the 6 sites (`ESID#910`, `ESID#912`, `ESID#917`, `ESID#786`), the AudioMoth filename clock agrees with ADS-B UTC within **-3.1 s to +2.0 s** on all close passes (including both 1.1 km passes on `ESID#912`, which both measure **+0.5 s**, and `ESID#910` at **0.0 s**; the distant 5.4 km pass `a46abc` on `ESID#912` has shallow CPA uncertainty at **+14.0 s**). Larger offsets occur on `ESID#377` (**+51.7 s** on a 1.4 km DA40 pass, indicating ~1 min RTC drift) and on the distant 5.9 km pass at `ESID#756` (**-24.1 s**).
- **`adsb_only` passes:** 9 additional passes within 6 km (`ESID#426` BE9L at 5.56 km and 8 jet passes on `ESID#755`, `756`, `757`) have no clear tonal spectrogram ridge and are flagged with `source = "adsb_only"` and `t_in_file = NaN`.
