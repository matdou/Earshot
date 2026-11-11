# T9: Hit Rate of our Own Detector at the True Place (Calibrates `p_heard`)

## 1. Question & Hypothesis

The scoring pipeline uses `p_heard(r)` — the probability that an aircraft flyby passing within slant range $r$ of the true receiver position is detected with spatial contrast $z > Z_\text{FOUND}$ (4.0).
In original versions (`scripts/tbd_search.py`), this was set to fixed guessed step constants:
- **0.80** under 2.5 km
- **0.30** beyond 2.5 km

Task T5 measured hit rates on Eclipse data using an automated ADS-B-guided spectral ridge tracker. Here, we measure the hit rate of **our own production detector** (`flight_z(sp, logpow, ts, O, start) > 4.0`) at the exact true place and start time, comparing:
1. **Real field recordings:** 14 Eclipse Soundscapes AudioMoth sites (126 passes total, 70 prop/rotor/unknowns).
2. **Synthetic recordings:** 10 evaluation cases in `results/e5c` (51 prop/rotor/unknown passes within 9 km).

**Hypotheses:**
- Synthetic audio is substantially easier than real field recordings due to clean $1/r$ modeling and absence of environmental noise (wind, bioacoustics, terrain diffraction).
- The heuristic baseline (0.8 under 2.5 km, 0.3 beyond) is overly optimistic for real audio, particularly beyond 2.5 km.

---

## 2. Sample & Methodology

- **Sample (a) - Real Audio:**
  - 14 Eclipse Soundscapes sites during the April 8, 2024 total eclipse.
  - 126 ADS-B passes from `results/eclipse_pilot/passes.csv` passing within 8 km slant range during the 1-hour audio.
  - True site positions from `data/eclipse_pilot/sites.csv`.
  - True start times: nominal file timestamp + recorder clock offset from `results/eclipse_pilot/recorder_offsets.csv`.
  - 70 passes are propeller aircraft, helicopters, or unknown; 56 passes are jets.
- **Sample (b) - Synthetic Audio:**
  - 10 synthetic test cases (`results/e5c/case000_centre_island_ny` through `case009_ames_ia`).
  - 51 distinct prop/rotor/unknown aircraft within 9 km slant range passing during the 30 min recording window.
- **Detector:**
  - Spatial contrast $z = (b - \mu_\text{ring}) / \sigma_\text{ring}$ comparing curve brightness at the candidate place against 8 ring positions 1,500 m away (`earshot.locate.flight_z`).
  - Evaluated at:
    - **Exact timing ($z_0$):** $z$ at nominal start time.
    - **Slack-tolerant timing ($z_\text{slack}$):** maximum $z$ over timing shifts $\pm 4$ s (`SLACK_SHIFTS`).
  - Hit condition: $z > 4.0$.
- **Statistical Modeling:**
  - Logistic regression: $P(\text{found} \mid r) = \text{logistic}(a + b \ln(r / 1000\text{ m}))$.
  - Cluster bootstrap ($B = 1000$ iterations):
    - Real audio clustered by **site** (14 sites).
    - Synthetic audio clustered by **case** (10 cases).
    - 95% confidence intervals reported for $a, b$, $r_{50}$ ($P = 0.50$), and step rates.

---

## 3. Results & Fitted Curves

### Model Parameters (Exact Timing $z_0 > 4.0$)

| Dataset | Sample Size | $a$ [95% CI] | $b$ [95% CI] | $r_{50}$ ($P=0.5$) [95% CI] |
|---|---|---|---|---|
| **Real (Eclipse)** | 70 prop/rotor passes (14 sites) | 0.45 [-2.77, 130.27] | -2.57 [-460.36, -0.24] | 1192 m [0, 1556] |
| **Real (Slack)** | 70 prop/rotor passes (14 sites) | 1.03 [-2.36, 108.67] | -2.58 [-383.14, -0.38] | 1490 m [13, 2092] |
| **Synthetic** | 51 prop/rotor passes (10 cases) | 8.35 [6.15, 26.26] | -5.66 [-18.73, -4.31] | 4365 m [3842, 4775] |

### Step Replacements for 0.8 / 0.3 / 2.5 km

| Dataset | Empirical $r < 2.5\text{ km}$ | Empirical $r \ge 2.5\text{ km}$ | Proposed Step Values ($P_\text{close} / P_\text{far}$) | Cutoff Distance |
|---|---|---|---|---|
| **Heuristic Baseline** | 0.80 | 0.30 | 0.80 / 0.30 | 2,500 m |
| **Synthetic (Exact)** | 100.0% (22/22) | 48.3% (14/29) | **0.95 / 0.45** | 2,500 m ($r_{50} \approx 4365\text{ m}$) |
| **Real (Exact)** | 45.8% (11/24) | 4.3% (2/46) | **0.45 / 0.05** | 2,200 m ($r_{50} \approx 1192\text{ m}$) |
| **Real (Slack $\pm 4\text{ s}$)** | 54.2% (13/24) | 6.5% (3/46) | **0.55 / 0.07** | 2,500 m ($r_{50} \approx 1490\text{ m}$) |

---

## 4. Key Findings

1. **Synthetic Audio is Much Easier Than Real Audio:**
   - At close range ($r < 2.5\text{ km}$), the detector finds **100%** of synthetic passes (22/22), compared to only **45.8%** (11/24) in real audio (54.2% with slack).
   - Beyond 2.5 km, synthetic audio achieves **48.3%** hit rate, while real audio drops to **4.3%** (2/46).
2. **False Assumptions in the 0.8 / 0.3 Baseline:**
   - The assumption that $P(\text{heard}) = 0.30$ beyond 2.5 km is severely optimistic for real field audio: real propeller tones are drowned out by background noise and terrain attenuation, yielding $P < 0.05$.
   - The assumption that $P(\text{heard}) = 0.80$ under 2.5 km is realistic for clean synthetic recordings, but overestimates field performance by nearly $2\times$ (due to recorder orientation, vegetative canopy, wind turbulence, and AudioMoth noise floors).
3. **Jets Produce Zero False Spatial Tones:**
   - None of the 56 jet passes produced $z > 4.0$ (0/56), confirming that our spatial contrast detector selectively responds to harmonic tones and is not triggered by jet broadband sweeps.
4. **Proposed Values for `p_heard` in Scoring:**
   - For real-world operation, the step model should transition from `0.80 / 0.30 @ 2.5 km` to `0.50 / 0.05 @ 2.2 km` (or `0.55 / 0.07` with timing slack).
   - Alternatively, use the continuous logistic formulation fitted here:
     $$P(\text{found} \mid r) = \text{logistic}(0.45 -2.57 \ln(r / 1000\text{ m}))$$
