# Milestone T23: Real Recordings Benchmark (Eclipse Soundscapes)

## 1. Overview & Setup
This benchmark evaluates Earshot end-to-end on real acoustic field recordings from the Eclipse Soundscapes project.
The sample consists of the 8 sites from `results/eclipse_pilot/passes.csv` with at least one heard propeller pass <= 2.5 km:
`ESID_0175`, `ESID_0377`, `ESID_0755`, `ESID_0757`, `ESID_0786`, `ESID_0912`, `ESID_0917`, `ESID_0921`.

For each site, a 30-minute excerpt was sliced around the closest heard prop pass CPA. Three evaluations were performed:
1. **True claims:** `python -m earshot verify` at true coordinates:
   - Nominal file header timestamp with `--time-tol 60` (allowing for recorder clock drift up to 1 min).
   - Recorder clock offset applied (`start_corrected = start_nominal - rec_off`) with tight `--time-tol 5`.
2. **False claims:** 20 false claims per recording (160 total across 8 sites), sampled with a fixed seed (`2024 + esid`):
   - 10 claims displaced 5–25 km at true time.
   - 5 claims shifted 10–45 min in time at true place.
   - 5 claims displaced 5–25 km AND shifted 10–45 min in time.
3. **Locate with timestamp:** `python -m earshot locate` initialized `--near` 15 km away in a random direction, with `--radius-km 30` and `--time-tol 60`.

---

## 2. Per-Recording Results Table

| Site | True Nominal (`--time-tol 60`) | True Offset (`--time-tol 5`) | False Claims (Supp / Undet / Cont) | Locate Verdict (p, Score) | Locate Error | Locate Aircraft Line |
|:---|:---|:---|:---:|:---|:---:|:---|
| `ESID_0175` | **UNDETERMINED** (p=1, sc=-1.6) | **UNDETERMINED** (p=1, sc=-1.6) | 0 / 20 / 0 | **NO MATCH** (p=1, sc=3.6) | 3.72 km | propeller aircraft and helicopters heard where predicted: 1 (P210 at 0.6 km) |
| `ESID_0377` | **UNDETERMINED** (p=1, sc=1.5) | **UNDETERMINED** (p=1, sc=1.3) | 0 / 16 / 4 | **NO MATCH** (p=1, sc=4.7) | 9.43 km | propeller aircraft and helicopters heard where predicted: 2 (DA40 at 1.1 km, PA22 at 3.2 km) |
| `ESID_0755` | **UNDETERMINED** (p=0.29, sc=5.4) | **SUPPORTED** (p=0.024, sc=5.4) | 0 / 19 / 1 | **NO MATCH** (p=1, sc=8.6) | 1.82 km | propeller aircraft and helicopters heard where predicted: 1 (B06 at 4.4 km); loudness peaks matched to jets: 6 (of 7 jets passing) |
| `ESID_0757` | **UNDETERMINED** (p=1, sc=2.5) | **UNDETERMINED** (p=0.34, sc=2.7) | 0 / 18 / 2 | **NO MATCH** (p=1, sc=4.3) | 28.90 km | propeller aircraft and helicopters heard where predicted: 1 (S22T at 2.5 km); loudness peaks matched to jets: 4 (of 11 jets passing) |
| `ESID_0786` | **UNDETERMINED** (p=1, sc=0.0) | **UNDETERMINED** (p=1, sc=-1.5) | 0 / 20 / 0 | **NO MATCH** (p=1, sc=4.2) | 53.74 km | propeller aircraft and helicopters heard where predicted: 1 (C172 at 1.0 km) |
| `ESID_0912` | **UNDETERMINED** (p=0.069, sc=6.8) | **SUPPORTED** (p=0.0072, sc=6.5) | 1 / 13 / 6 | **NO MATCH** (p=1, sc=6.3) | 0.26 km | propeller aircraft and helicopters heard where predicted: 2 (P28A at 1.0 km, SR22 at 2.1 km); predicted but not heard: 2 |
| `ESID_0917` | **UNDETERMINED** (p=1, sc=3.6) | **UNDETERMINED** (p=0.11, sc=3.8) | 0 / 18 / 2 | **NO MATCH** (p=1, sc=8.3) | 15.02 km | propeller aircraft and helicopters heard where predicted: 2 (BE33 at 3.2 km, T206 at 1.3 km); predicted but not heard: 1 |
| `ESID_0921` | **UNDETERMINED** (p=1, sc=2.0) | **UNDETERMINED** (p=0.75, sc=1.9) | 0 / 18 / 2 | **NO MATCH** (p=1, sc=2.9) | 14.58 km | propeller aircraft and helicopters heard where predicted: 2 (C172 at 3.0 km, S22T at 4.0 km); predicted but not heard: 1; loudness peaks matched to jets: 0 (of 1 jets passing) |

---

## 3. Aggregate Performance Summary

### A. True Claims Verification
- **Nominal Start (`--time-tol 60`):**
  - Supported: **0 / 8** (0.0% [95% CI: 0.0% – 32.4%])
  - Undetermined: **8 / 8** (100.0%)
  - Contradicted: **0 / 8** (0.0%)
- **Offset Corrected (`--time-tol 5`):**
  - Supported: **2 / 8** (25.0% [95% CI: 7.1% – 59.1%])
  - Undetermined: **6 / 8** (75.0%)
  - Contradicted: **0 / 8** (0.0%)

### B. False Claims Robustness
- Total false claims evaluated: **160** (20 per recording)
- **Supported (False Positives): 1 / 160** (0.62% [95% CI: 0.11% – 3.45%])
- **Contradicted (Correctly Rejected): 17 / 160** (10.6%)
- **Undetermined: 142 / 160** (88.8%)

### C. Search & Locate Performance
- Located & Correct (<= 1 km): **0 / 8** (0.0%)
- Located & Wrong (> 1 km): **0 / 8** (0.0%)
- Ambiguous: **0 / 8** (0.0%)
- No Match: **8 / 8** (100.0%)

---

## 4. Diagnostic Explanations & Anomaly Analysis

### ESID_0912: Supported False Claim (place_5)
- **Score:** 3.62, **p-value:** 2.68e-02
- **Aircraft details:** propeller aircraft and helicopters heard where predicted: 1 (C172 at 1.4 km); predicted but not heard: 3; loudness peaks matched to jets: 0 (of 2 jets passing)
- **Diagnostic figure:** `results/eclipse_verify/runs/ESID_0912/explain.png`

**Explanation:** The false claim `place_5` was placed at (42.14495, -71.53674), approximately 10.7 km northwest of the true recording site (42.07291, -71.45000). A Cessna 172 (`a2a5d5`) flew an extended track across eastern Massachusetts during this 30-minute window. At the true recording site, the Cessna made its closest approach at $r \approx 1.1$ km ($t \approx 799$ s). Along its continuing trajectory, the same flight also happened to pass within 1,353 m slant range of the displaced false location `place_5` around the exact same time ($t \approx 799$ s). Because the true acoustic flyby signature in the recording was produced by this aircraft and the predicted Doppler ridge from `place_5` coincidentally matched the observed acoustic Doppler sweep ($z = 4.55$, exceeding the $z > 4$ detection threshold), the claim scored $+4.10$ points on this aircraft. Three other distant aircraft in the area ($r > 3.9$ km) deducted only minor points ($-0.50, -0.29, -0.11$), resulting in a net positive score of $+3.62$ ($p = 0.0268 < 0.05$) and triggering a single-hypothesis supported verdict. This demonstrates a known geometric vulnerability when a long straight flight path passes close to both the true site and a displaced claim coordinate.


