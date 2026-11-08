# T5 Summary: How Often Is a Flyby Heard, by Distance? (Eclipse Soundscapes Data)

## 1. Question & Hypothesis

- **Question:** What is the empirical probability $P(\text{heard} \mid \text{slant range}, \text{altitude}, \text{engine class}, \text{background noise})$ that an aircraft known from ADS-B to pass within $8\text{ km}$ of an outdoor recorder produces a detectable acoustic signature in the spectrogram within a $\pm 30\text{ s}$ clock-offset window?
- **Hypothesis:** In `scripts/tbd_search.py` (`p_heard`) and `earshot/loudness.py` (`loud_score`), the scoring currently uses guessed step-function constants:
  - Tonal (`p_heard`): $P(\text{heard}) = 0.80$ for slant range $r < 2.5\text{ km}$, and $0.30$ for $r \ge 2.5\text{ km}$.
  - Jet loudness (`loud_score`): $P(\text{heard}) = 0.80$ vs. $0.15$ within $3.0\text{ km}$.
  We test whether $P(\text{heard})$ decays smoothly with $\log(\text{slant range})$ across real outdoor AudioMoth recordings and estimate data-driven replacements with **site-level cluster-bootstrapped 95% confidence intervals**.

---

## 2. Sample

- **Parent T4 Pilot Sample ($20$ sites across $8$ states: TX, OH, MA, ME, VA, MO, NY, IL):**
  - **Included in T5 ($n_{\text{sites}} = 14$ sites across $5$ states: TX, OH, MA, NY, IL):**
    `ESID_0175` (TX), `ESID_0231` (OH), `ESID_0281` (MA), `ESID_0377` (OH), `ESID_0426` (TX), `ESID_0755` (TX), `ESID_0756` (TX), `ESID_0757` (TX), `ESID_0762` (TX), `ESID_0786` (OH), `ESID_0910` (NY), `ESID_0912` (MA), `ESID_0917` (NY), and `ESID_0921` (IL).
  - **Excluded from T5 ($6 / 20$ T4 sites):**
    - **3 rural sites with zero ADS-B points** in the `2024.04.08` `adsb.lol` archive: `ESID_0333` (ME), `ESID_0341` (ME), and `ESID_0792` (TX).
    - **3 sites with zero passes $\le 6\text{ km}$ in the T4 pilot excerpt** (not extracted to 1-hour spectrograms): `ESID_0770` (OH), `ESID_0807` (VA), and `ESID_0883` (MO).
- **Audio Window per Site:** A continuous **1-hour (3,600 s)** daytime segment from each site's continuous $48\text{ kHz}$ AudioMoth WAV file (`14 hours` total audio across the 14 sites).
- **Pass Sample Definition ($n_{\text{passes}} = 126$, `results/eclipse_pilot/passes.csv`):**
  - Defined strictly from ADS-B trajectories (`earshot.adsb.flights` + `earshot.score.predict_curve`) **before** inspecting the audio: every ADS-B flight segment whose closest slant range $r_{\min}$ to the recorder is $\le 8{,}000\text{ m}$ with expected closest approach inside $[15\text{ s}, 3585\text{ s}]$ of the 1-hour recording, **including passes that are invisible in the spectrogram**.
  - Breakdown by engine class (`results/eclipse_pilot/passes.csv`):
    - **Non-jet (`prop` / `rotor` / `unknown`):** $n = 70$ passes ($67$ `prop`, $2$ `rotor`, $1$ `unknown`), of which **$34$ ($48.6\%$)** are heard within $\pm 30\text{ s}$. *(Note: `C72R` [Cessna 172RG Cutlass] is listed in `_BPF` in `earshot/adsb.py` as a 2-blade piston prop, but `_JET` in `earshot/adsb.py` has a regex pattern `C7\d\w` intended for Citation 700/750 that misclassifies `C72R` and `C77R` as `"jet"`. In `scripts/eclipse_heard.py`, any type in `_BPF` is classified as `"prop"`).*
    - **Jet (`jet`):** $n = 56$ passes, of which **$31$ ($55.4\%$)** are heard within $\pm 30\text{ s}$.
    - **Total:** $n = 126$ passes across $14$ sites ($65$ heard, $61$ not heard).

---

## 3. Method

1. **Automated Spectrogram Decision Rule ($\pm 30\text{ s}$ Window):**
   - Around each ADS-B predicted arrival time $t_{\text{ADS-B}}$ (which already includes retarded sound propagation time $r / c_0$ via `earshot.score.predict_curve`), we extract the top 12 Viterbi log-frequency ridges (`ridge_candidates`, $40\text{–}450\text{ Hz}$) and search a tightened **$\pm 30\text{ s}$** clock/CPA offset grid (`dt in [-30, +30] s`), prioritizing a $\pm 15\text{ s}$ near window before the $\pm 30\text{ s}$ window (identical to `measure_flyby_on_spectrogram` in T4's `scripts/eclipse_pilot.py`).
   - Passes falling inside the T4 pilot excerpt window (`adsb_cpa_s <= excerpt_length_s`) are evaluated on the T4 excerpt spectrogram first so that local whitening and fitted CPA times are 100% consistent between T4 and T5.
   - Outside the T4 excerpt, to prevent stationary horizontal interference lines at $5\text{–}8\text{ km}$ from matching flat distant curves, a ridge must have $\ge 2.5\%$ fractional frequency swing, $\ge 2.0\%$ downward Doppler drop across CPA, $\ge 20$ inliers within `TOL = 0.006`, and $> 1.35\times$ the out-of-window null inlier count at $\pm 110\text{ s}$.
   - For jets, `heard = 1` is triggered when a broadband loudness peak (`earshot.loudness.Loudness`, $60\text{–}1500\text{ Hz}$) occurs within $\pm 12\text{ s}$ of $t_{\text{ADS-B}}$ (or a multi-harmonic fan-tone sweep matches within $\pm 30\text{ s}$).
   - **Automated 20% Visual Check Caveat:** Both the ridge detector and the 26-panel spectrogram check (`data/eclipse_pilot/blind_check_26.png`, $26/126$ random passes via `np.random.default_rng(42)` with slant range hidden) were **automated / agent-inspected** rather than listened to by a human observer.
2. **Logistic Regression & Site-Level Cluster Bootstrap:**
   - **Full multivariate logistic model:** $\text{logit}\,P(\text{heard}) = \beta_0 + \beta_1 \log(r_{\text{km}}) + \beta_2\,\text{alt}_{\text{km}} + \beta_3\,\mathbb{I}(\text{jet}) + \beta_4\,\frac{\text{bg}_{\text{dB}} - \text{median}(\text{bg})}{10}$.
   - **Distance + class marginal model:** $\text{logit}\,P(\text{heard}) = \gamma_0 + \gamma_1 \log(r_{\text{km}}) + \gamma_2\,\mathbb{I}(\text{jet})$.
   - All 95% confidence intervals are computed via **1,000-replicate cluster bootstrap over the 14 sites** (resampling sites with replacement).

---

## 4. Results

### A. Empirical Detection Rate by Slant Range Bin (`results/eclipse_pilot/passes.csv`)

| Slant Range Bin | Non-Jet (`prop` / `rotor` / `unknown`, $n = 70$) | Non-Jet Heard Rate | Jet ($n = 56$) | Jet Heard Rate | Combined ($n = 126$) |
|---|---|---:|---|---:|---:|
| **$(0, 1.5]\text{ km}$** | $7 / 7$ | **100.0%** | $3 / 3$ | **100.0%** | **100.0%** ($10/10$) |
| **$(1.5, 2.5]\text{ km}$** | $8 / 16$ | **50.0%** | $5 / 5$ | **100.0%** | **61.9%** ($13/21$) |
| **$(2.5, 3.5]\text{ km}$** | $1 / 1$ | **100.0%** | $7 / 7$ | **100.0%** | **100.0%** ($8/8$) |
| **$(3.5, 5.0]\text{ km}$** | $8 / 13$ | **61.5%** | $5 / 9$ | **55.6%** | **59.1%** ($13/22$) |
| **$(5.0, 8.0]\text{ km}$** | $10 / 33$ | **30.3%** | $11 / 32$ | **34.4%** | **32.3%** ($21/65$) |
| **All $\le 8.0\text{ km}$** | $34 / 70$ | **48.6%** | $31 / 56$ | **55.4%** | **51.6%** ($65/126$) |

### B. Logistic Regression Coefficients ($n = 126$ passes across $14$ sites, 1,000 Site-Bootstrap Replicates)

| Predictor | Coefficient $\hat{\beta}$ | 95% Site-Bootstrap CI | Odds Ratio $\exp(\hat{\beta})$ | Interpretation |
|---|---:|---|---:|---|
| **Intercept ($\beta_0$, at $r=1\text{ km}$, $\text{alt}=0$, prop)** | **+2.398** | `[+1.130, +6.661]` | — | $P(\text{heard at } 1\text{ km}) = 91.7\%$ |
| **$\log(\text{slant range in km})$ ($\beta_1$)** | **-2.048** | `[-4.280, -1.280]` | **0.129** | Statistically significant decay with distance; each doubling of slant range multiplies odds of detection by $2^{-2.048} = 0.242$. |
| **Altitude in km ($\beta_2$)** | **+0.308** | `[+0.100, +0.934]` | **1.361** | Positive effect at fixed slant range: higher elevation angle reduces ground/tree excess attenuation. |
| **Engine class `is_jet` ($\beta_3$)** | **+0.113** | `[-1.196, +2.077]` | **1.120** | Broadband jet detection rate is comparable to tonal prop detection at matched slant range and altitude. |
| **Minute background ($\text{per } +10\text{ dB}$, $\beta_4$)** | **+0.800** | `[-0.331, +2.421]` | **2.226** | Positive confounding from loud flybys elevating the 60-second median spectrogram power during the pass itself; CI spans 0. |

- **Marginal Distance Curve (`results/eclipse_pilot/heard_vs_distance.png`):**
  - $\text{logit}\,P(\text{heard} \mid r_{\text{km}}, \text{class}) = 2.656 - 1.993\,\log(r_{\text{km}}) + 0.663\,\mathbb{I}(\text{jet})$.
  - **50% detection slant range ($r_{50}$) for propellers:** **$3.79\text{ km}$** (95% site-bootstrap CI **`[2.80 km, 5.90 km]`**).
  - Fitted propeller $P(\text{heard} \mid r)$: **93.4%** at $1.0\text{ km}$, **78.1%** at $2.0\text{ km}$, **69.6%** at $2.5\text{ km}$, **54.0%** at $3.5\text{ km}$, **36.6%** at $5.0\text{ km}$, and **18.4%** at $8.0\text{ km}$.

---

### C. Proposed Replacements for Guessed Constants in `tbd_search.py` and `earshot/loudness.py`

| Parameter | Current Guessed Value | Empirical Step Estimate (95% Site-Bootstrap CI) | Smooth Logistic Replacement (Recommended) |
|---|---|---|---|
| **Prop `p_heard` ($r < 2.5\text{ km}$)** | `0.80` | **0.652** `[0.516, 1.000]` ($15/23$ passes; **1.000** $< 1.5\text{ km}$, $7/7$) | $\sigma(2.66 - 1.99 \log(r_{\text{km}}))$, or step **`0.70` under `3.5 km` / `0.30` beyond** |
| **Prop `p_heard` ($r \ge 2.5\text{ km}$)** | `0.30` | **0.404** `[0.237, 0.569]` ($19/47$ passes; **0.643** at $2.5\text{–}5.0\text{ km}$ [$9/14$], **0.303** at $5.0\text{–}8.0\text{ km}$ [$10/33$]) | Smooth curve $\sigma(2.66 - 1.99 \log r_{\text{km}})$, or step **`0.70` `< 3.5 km` / `0.30` `>= 3.5 km`** |
| **Jet `loud_score` ($r < 3.0\text{ km}$)** | `0.80` | **1.000** `[1.000, 1.000]` ($12/12$ passes; **`0.88`** with Laplace smoothing) | **`0.88`** for $r < 3.0\text{ km}$ |
| **Jet `loud_score` ($r \ge 3.0\text{ km}$)** | `0.15` | **0.432** `[0.200, 0.682]` ($19/44$ passes; **0.344** at $5.0\text{–}8.0\text{ km}$ [$11/32$]) | **`0.35`** |

---

### D. Clock-Offset Distribution ($\pm 30\text{ s}$ Window) & Reconciliation with T4

Across the $n = 65$ heard passes in `results/eclipse_pilot/passes.csv`, `max(|offset_s|) = 29.0 s`:
- **Reconciliation with T4 (`results/eclipse_pilot/labels.csv`):**
  - Seven of the eight T4 matched prop passes have clock offsets within $\pm 30\text{ s}$ and match T4 identically in `passes.csv`:
    - `ESID_0756` (`a3ca22`, `P28A` at $5923.0\text{ m}$): **`-24.1 s`** ($f_0 = 75.9\text{ Hz}$) in both T4 and T5.
    - `ESID_0786` (`a5ac16`, `C152` at $2077.8\text{ m}$): **`+2.0 s`** ($f_0 = 78.5\text{ Hz}$, fundamental of $2 f_0 = 157.1\text{ Hz}$) in both T4 and T5.
    - `ESID_0910` (`a4023d`, `C172` at $4921.3\text{ m}$): **`0.0 s`** ($f_0 = 73.5\text{ Hz}$) in both T4 and T5.
    - `ESID_0912` (`a4efca`, `RV7` at $1108.0\text{ m}$): **`+0.5 s`** ($f_0 = 83.7\text{ Hz}$, fundamental of $2 f_0 = 167.3\text{ Hz}$) in both T4 and T5.
    - `ESID_0912` (`a2ba3f`, `P28A` at $1178.0\text{ m}$): **`+0.5 s`** ($f_0 = 74.3\text{ Hz}$) in both T4 and T5.
    - `ESID_0912` (`a46abc`, `P28A` at $5410.5\text{ m}$): **`+14.0 s`** ($f_0 = 72.6\text{ Hz}$) in both T4 and T5.
    - `ESID_0917` (`ac6f64`, `BE33` at $1626.6\text{ m}$): **`-3.1 s`** ($f_0 = 122.2\text{ Hz}$) in both T4 and T5.
  - The eighth T4 pass—`ESID_0377` (`a519b3`, `DA40` at $1415.0\text{ m}$, `adsb_cpa_s = 1150.5 s`)—had a measured offset of **`+51.7 s`** (`t_in_file = 1202.2 s`) in T4's $\pm 60\text{ s}$ search window due to that recorder's $\sim 1\text{ min}$ RTC drift. Because $+51.7\text{ s}$ falls outside the tightened $\pm 30\text{ s}$ window, the $\pm 30\text{ s}$ search in `passes.csv` instead locks onto an earlier ridge at **`+19.8 s`** (`1170.3 s`, $f_0 = 83.7\text{ Hz}$).
- **Between-Site vs. Within-Site Variance ($\pm 30\text{ s}$ Window):**
  - **Between-site SD of site median offsets:** **$7.36\text{ s}$**.
  - **Within-site Median Absolute Deviation (MAD) across multi-pass sites ($n = 9$ sites with $\ge 2$ heard passes):** **$4.43\text{ s}$** (with close-pass sites clustering tightly around $0\text{–}3\text{ s}$: `ESID_0755` median `+0.2 s` [SD `3.1 s`, $n=9$], `ESID_0917` mean `-1.6 s` [SD `2.2 s`, $n=2$], `ESID_0757` median `+2.6 s` [SD `9.8 s`, $n=14$], `ESID_0756` median `-2.1 s` [SD `8.6 s`, $n=11$]).

| Site | State | Heard Passes ($n$) | Median `offset_s` (s) | Mean `offset_s` (s) | Within-Site SD (s) |
|---|---|---:|---:|---:|---:|
| `ESID_0175` | TX | 1 | **-12.4 s** | -12.4 s | — |
| `ESID_0231` | OH | 1 | **-7.1 s** | -7.1 s | — |
| `ESID_0281` | MA | 6 | **-0.1 s** | +4.7 s | 13.4 s |
| `ESID_0377` | OH | 2 | **+16.2 s** | +16.2 s | 5.2 s |
| `ESID_0426` | TX | 1 | **-1.0 s** | -1.0 s | — |
| `ESID_0755` | TX | 9 | **+0.2 s** | -0.0 s | 3.1 s |
| `ESID_0756` | TX | 11 | **-2.1 s** | -3.1 s | 8.6 s |
| `ESID_0757` | TX | 14 | **+2.6 s** | +2.3 s | 9.8 s |
| `ESID_0762` | TX | 2 | **+13.9 s** | +13.9 s | 0.1 s |
| `ESID_0786` | OH | 1 | **+2.0 s** | +2.0 s | — |
| `ESID_0910` | NY | 1 | **0.0 s** | 0.0 s | — |
| `ESID_0912` | MA | 11 | **+6.0 s** | +6.8 s | 7.1 s |
| `ESID_0917` | NY | 2 | **-1.6 s** | -1.6 s | 2.2 s |
| `ESID_0921` | IL | 3 | **-2.3 s** | -9.5 s | 12.5 s |

---

### E. Measured Fundamental $f_0$ by Aircraft Type vs. `earshot/adsb.py` (`_BPF`)

| ICAO Type | Heard Passes with $f_0$ ($n$) | Measured Mean $f_0$ (Hz) | Measured Min–Max (Hz) | `earshot/adsb.py` Table Range (Hz) | In `_BPF` Table? | Assessment |
|---|---:|---:|---|---|---|
| `P28A` (Piper Cherokee) | 4 | **72.2 Hz** | `65.8–75.9 Hz` | `66.7–90.0 Hz` | Yes | Matches table ($3/4$ inside; 1 approach at $65.8\text{ Hz}$) |
| `C172` (Cessna 172) | 4 | **79.8 Hz** | `73.5–82.5 Hz` | `66.7–90.0 Hz` | Yes | Exact match ($4/4$ inside table range) |
| `C72R` (Cessna 172RG) | 3 | **72.0 Hz** | `68.6–77.0 Hz` | `66.7–90.0 Hz` | Yes | Exact match ($3/3$ inside table range; fix `_JET` regex `C7\d\w` in `earshot/adsb.py` so `C72R`/`C77R` aren't dropped) |
| `C152` (Cessna 152) | 2 | **78.3 Hz** | `78.1–78.5 Hz` | `66.7–85.0 Hz` | Yes | Exact match ($2/2$ inside table range) |
| `C182` (Cessna 182) | 1 | **121.4 Hz** | `121.4 Hz` | `66.7–122.5 Hz` | Yes | Exact match (3-blade at $2428\text{ RPM}$) |
| `SR20` (Cirrus SR20) | 1 | **125.0 Hz** | `125.0 Hz` | `76.7–135.0 Hz` | Yes | Exact match (3-blade at $2500\text{ RPM}$) |
| `SR22` (Cirrus SR22) | 1 | **127.4 Hz** | `127.4 Hz` | `76.7–135.0 Hz` | Yes | Exact match (3-blade at $2548\text{ RPM}$) |
| `DA40` (Diamond DA40) | 2 | **76.5 Hz** | `69.2–83.7 Hz` | `100.0–135.0 Hz` | Yes | Below table minimum (2-blade Lycoming IO-360 DA40 variants operate at $70\text{–}90\text{ Hz}$, whereas `_BPF` only lists 3-blade `(3, 2000, 2700)`) |
| `BE30` (King Air 300) | 2 | **92.8 Hz** | `85.5–100.2 Hz` | `100.0–113.3 Hz` | Yes | Slightly below table minimum during descent |
| `P28B` (Piper Dakota) | 1 | **56.2 Hz** | `56.2 Hz` | `66.7–90.0 Hz` | Yes | Below table minimum ($1686\text{ RPM}$ on pattern descent) |
| `BE33` (Bonanza 33) | 2 | **129.9 Hz** | `122.2–137.6 Hz` | *(Not in `_BPF`)* | **No** | Recommend adding `"BE33": ((2, 3), 2200, 2700)` to `_BPF` |
| `RV4` / `RV7` / `RV10` | 4 | **87.8 Hz** | `76.7–113.7 Hz` | *(Not in `_BPF`)* | **No** | Recommend adding `RV4`, `RV7`, `RV8`, `RV10`: `((2, 3), 2100, 2700)` to `_BPF` |

---

## 5. What Could Bias This Analysis

1. **Automated Track-Guided Detection vs. `flight_z > 4`:**
   - The `heard` column in `passes.csv` comes from an automated ridge/loudness detector guided by the ADS-B trajectory within $\pm 30\text{ s}$ (and the 26-panel check was automated rather than human-listened). In `scripts/tbd_search.py`, `p_heard` specifically parameterizes $P(\text{flight\_z} > 4 \mid \text{true site})$, which also depends on spatial contrast against the $1.5\text{ km}$ ring baseline.
2. **Recorder Clock Drift Beyond $\pm 30\text{ s}$ (`ESID_0377`):**
   - Tightening the offset window to $\pm 30\text{ s}$ eliminates coincidence matches at $5\text{–}8\text{ km}$, but excludes true passes on recorders whose RTC drifted by more than $30\text{ s}$ (such as `ESID_0377`'s $+51.7\text{ s}$ drift found in T4).
3. **Pattern Throttle-Back & Minute Background Confounding:**
   - Sites near GA airports have aircraft descending at reduced RPM in the $1.5\text{–}2.5\text{ km}$ pattern (`50.0%` heard in `1.5–2.5 km` vs. `100.0%` `< 1.5 km`), and measuring background power in $[t_{\text{ADS-B}} - 30\text{ s}, t_{\text{ADS-B}} + 30\text{ s}]$ includes the acoustic energy of the flyby itself.
