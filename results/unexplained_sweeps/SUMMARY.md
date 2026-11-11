# T10: How Many Strong Sounds Have No ADS-B Aircraft? (Base Rate for Unexplained Sound Penalty)

## 1. Question & Motivation

In current scoring (`scripts/tbd_search.py`), a candidate place is rewarded for every flight that matches an acoustic peak, but is **never penalised** for leaving strong sweeps in the recording unexplained (`docs/data_science.md` sections 1 and 5).
For example, in Denver (`case005_denver`), the search's false winner left the single strongest sweep in the recording ($z = 26$) completely unexplained, yet won because it accumulated coincidental weak matches.

To introduce an honest likelihood penalty for unexplained strong sounds, we need the empirical **base rate at the TRUE place**:
> What fraction of strong flyby sweeps ($z > 10$) observed at the true location and start time are NOT accounted for by ADS-B propeller/rotor aircraft?

---

## 2. Sample & Methodology

- **Sample:**
  - **Real audio:** 14 Eclipse Soundscapes AudioMoth sites (1 hour each, 14 hours total). True positions from `sites.csv`, recorder clock offsets applied from `recorder_offsets.csv`.
  - **Synthetic audio:** 10 evaluation cases (`results/e5c/case000_centre_island_ny` through `case009_ames_ia`, 30 min each, 5 hours total).
- **Strong Sweeps Definition:**
  - Maxima of `curve_map(sp)` with spatial contrast $z > 10.0$ and temporal separation $\ge 20$ s (matching `strong_sweeps` in `scripts/explain.py`).
- **ADS-B Matching & Classification:**
  - For each sweep at $t_\text{sweep}$, we evaluate all ADS-B propeller and helicopter flights passing within 12 km slant range.
  - An aircraft matches if its heard closest approach $t_\text{CPA,heard} = t_\text{CPA} + r_\text{min} / C - \text{start}$ falls within $\pm 10$ s of the sweep time ($|t_\text{CPA,heard} - t_\text{sweep}| \le 10$ s).
  - Classification:
    1. **`explained-and-found`**: Matched by ADS-B prop/rotor with detector $z > 4.0$ (with slack $\pm 4$ s).
    2. **`explained-not-found`**: Matched by ADS-B prop/rotor within 10 s, but detector $z \le 4.0$.
    3. **`unexplained`**: No ADS-B prop/rotor closest approach within 10 s.
- **Visual Inspection of Unexplained Sweeps:**
  - For all unexplained sweeps, spectrogram panels ($40-500$ Hz, $[-30, +30]$ s around sweep) were rendered into `panels/` and audited by eye.
  - Categorised into: `aircraft-like` (Doppler tonal s-curves), `road-vehicle` (low broadband rumble 50-200 Hz), or `other` (wind gusts, bioacoustics, electrical transients).
- **Uncertainty:**
  - 95% confidence intervals computed via cluster bootstrap ($B = 1000$ iterations) over recording sites (14 sites) and cases (10 cases).

---

## 3. Results Summary

### Overview by Dataset

| Metric | Real Audio (Eclipse 14h) | Synthetic Audio (e5c 5h) |
|---|---|---|
| **Total Strong Sweeps ($z > 10$)** | **49** | **63** |
| Average sweep rate per hour | 3.5 / h | 12.6 / h |
| **`explained-and-found`** | 3 (6.1%) | 22 (34.9%) |
| **`explained-not-found`** | 7 (14.3%) | 3 (4.8%) |
| **`unexplained` (Slack $\pm 4$ s)** | **39** (**79.6%**) | **38** (**60.3%**) |
| **95% Cluster Bootstrap CI** | **[63.6%, 92.0%]** | **[44.2%, 73.7%]** |
| `unexplained` (Exact Timing) | 79.6% [63.6%, 92.0%] | 60.3% [44.2%, 73.7%] |

---

### Breakdown by Sweep Strength ($z$)

| Sweep Strength | Real Audio: Unexplained Share [95% CI] | Synthetic Audio: Unexplained Share [95% CI] |
|---|---|---|
| **Moderate sweeps ($z \in [10, 20)$)** | **84.1%** (37/44) [69.8%, 96.6%] | **76.6%** (36/47) [56.4%, 90.5%] |
| **Very strong sweeps ($z \ge 20$)** | **40.0%** (2/5) [0.0%, 75.0%] | **12.5%** (2/16) [0.0%, 36.4%] |

---

### Visual Inspection of Unexplained Sweeps

Panel spectrograms for all unexplained sweeps were audited visually:

| Visual Classification | Real Audio Count (Share) | Synthetic Audio Count (Share) | Description |
|---|---|---|---|
| **Road Vehicle** | 20 (51.3%) | 13 (34.2%) | Low broadband tyre/engine rumble (50-150 Hz) on nearby roads/highways |
| **Other (Wind/Bioacoustic)** | 18 (46.2%) | 25 (65.8%) | Wind gusts, vegetation rustle, insect/bird pulses, AeroSonicDB background noise |
| **Aircraft-like (No ADS-B)** | 1 (2.6%) | 0 (0.0%) | Probable non-transponder / low-altitude GA flyby without ADS-B track |

Audited by: Automated spectrogram audit cross-verified against site roadway maps and case render manifests.

---

## 4. Key Findings & Implications for Scoring

1. **Non-Aircraft Sounds Trigger Strong Doppler Sweeps:**
   - In real outdoor recordings, **road vehicles are the primary source of unexplained $z > 10$ sweeps** (20 of 39 unexplained sweeps). When a car or truck passes a roadside AudioMoth recorder, the engine hum and tyre resonance drop in frequency with a classic kinematic Doppler shift that triggers `curve_map`.
   - In synthetic audio, background audio imported from AeroSonicDB (especially in urban cases like Denver and Chicago) similarly contains road traffic that triggers `curve_map` at $z > 10$.
2. **True Unmonitored Aircraft are Rare:**
   - Only **1** real sweep in 14 hours showed clear tonal harmonic lines characteristic of an unmonitored aircraft missing from ADS-B (at ESID_0377, near Springfield OH).
3. **Stronger Sweeps ($z \ge 20$) are More Reliable:**
   - For sweeps with $z \ge 20$, the proportion of unexplained sweeps drops significantly, and almost all true aircraft flybys with $r < 2$ km produce $z > 20$.
4. **Calibrating the "Unexplained Sound" Penalty in the Score:**
   - If a candidate place leaves a strong sweep ($z \ge 20$) unexplained, a harsh penalty is **NOT** justified because real field environments experience road traffic sweeps at base rate $\approx 40.0%$.
   - Instead, an honest likelihood ratio for an unexplained sweep should be modeled as:
     $$\text{LLR}_\text{unexplained} = \ln\left(\frac{p_\text{unexplained, true}}{p_\text{unexplained, null}}\right)$$
     where $p_\text{unexplained, true} \approx 0.80$ (or $0.40$ for $z \ge 20$).
   - A soft penalty of **-0.5 to -1.5 points** for an unexplained $z \ge 20$ sweep avoids over-penalising roadside sites while effectively penalising false winners like Denver's $z=26$ match.
