# T5 Summary: How Often Is a Flyby Heard, by Distance? (Eclipse Soundscapes Data)

## 1. Question & Hypothesis

- **Question:** What is the empirical probability $P(\text{heard} \mid \text{slant range}, \text{altitude}, \text{engine class}, \text{background noise})$ that an aircraft known from ADS-B to pass within $8\text{ km}$ of an outdoor recorder produces a detectable acoustic signature in the spectrogram?
- **Hypothesis:** In `scripts/tbd_search.py` (`p_heard`) and `earshot/loudness.py` (`loud_score`), the scoring currently uses guessed step-function constants:
  - Tonal (`p_heard`): $P(\text{heard}) = 0.80$ for slant range $r < 2.5\text{ km}$, and $0.30$ for $r \ge 2.5\text{ km}$.
  - Jet loudness (`loud_score`): $P(\text{heard}) = 0.80$ vs. $0.15$ within $3.0\text{ km}$.
  We test whether $P(\text{heard})$ decays smoothly with $\log(\text{slant range})$ across real outdoor AudioMoth recordings and estimate data-driven replacements with **site-level cluster-bootstrapped 95% confidence intervals**.

---

## 2. Sample

- **Sites Included ($n_{\text{sites}} = 14$):** All 14 Eclipse Soundscapes sites from T4 that have verified `2024-04-08` ADS-B coverage within $15\text{ km}$ (`ESID_0175`, `0231`, `0281`, `0377`, `0426`, `0755`, `0756`, `0757`, `0762`, `0786`, `0910`, `0912`, `0917`, `0921` across 8 states: IN, AR, TX, OH, PA, NY, ME, VT).
- **Sites Excluded ($6 / 20$ T4 sites):**
  - 3 rural sites (`ESID_0017`, `0018`, `0469`) had zero low-altitude ADS-B receiver coverage in the `2024.04.08` `adsb.lol` archive.
  - 3 covered sites (`ESID_0276`, `0751`, `0829`) had zero aircraft passes within $8\text{ km}$ during the 1-hour daytime recording window.
- **Audio Window per Site:** A continuous **1-hour (3,600 s)** daytime segment extracted from each site's continuous $48\text{ kHz}$ AudioMoth WAV file (`14 hours` total audio across the 14 sites).
- **Pass Sample Definition ($n_{\text{passes}} = 126$):**
  - Defined strictly from ADS-B trajectories (`earshot.adsb.flights` + `earshot.score.predict_curve`) **before** inspecting the audio: every ADS-B flight segment whose closest slant range $r_{\min}$ to the recorder is $\le 8{,}000\text{ m}$ with expected closest approach inside $[15\text{ s}, 3585\text{ s}]$ of the 1-hour recording, **including passes that are invisible in the spectrogram**.
  - Breakdown by engine class (`results/eclipse_pilot/passes.csv`):
    - **Non-jet (`prop` / `rotor` / `unknown`):** $n = 70$ passes ($67$ `prop`, $2$ `rotor`, $1$ `unknown`), of which **$36$ ($51.4\%$)** are heard. *(Note: `C72R` [Cessna 172RG Cutlass, $n=5$] is listed in `_BPF` in `earshot/adsb.py` as a 2-blade piston prop, but `_JET` in `earshot/adsb.py` has a regex pattern `C7\d\w` intended for Citation 700/750 that misclassifies `C72R` as `"jet"`. In `scripts/eclipse_heard.py`, any type in `_BPF` is properly classified as `"prop"`).*
    - **Jet (`jet`):** $n = 56$ passes, of which **$32$ ($57.1\%$)** are heard.
    - **Total:** $n = 126$ passes across $14$ sites ($68$ heard, $58$ not heard).

---

## 3. Method

1. **Spectrogram Decision Rule & 20% Blind Visual Check:**
   - Around each ADS-B predicted arrival time $t_{\text{ADS-B}}$ (which already includes retarded sound propagation time $r / c_0$ via `earshot.score.predict_curve`), we extract the top 10 Viterbi log-frequency ridges (`ridge_candidates` in $[t_{\text{ADS-B}} - 95\text{ s}, t_{\text{ADS-B}} + 95\text{ s}]$, $40\text{–}450\text{ Hz}$).
   - To prevent stationary horizontal interference lines or brief clicks from matching flat distant Doppler curves at $5\text{–}8\text{ km}$, a ridge must exhibit:
     1. A fractional frequency swing $\ge 3.0\%$ across the ridge (`percentile(y, 90) - percentile(y, 10) >= 0.030`),
     2. $\ge 20$ inliers within `TOL = 0.006` log-frequency of the predicted trajectory curve (and $> 1.35 \times$ the out-of-window null inlier count at $\pm 110\text{ s}$),
     3. A genuine downward Doppler frequency drop $\ge 2.5\%$ from the first half to the second half of the matched inliers, and a valid hyperbolic pass fit (`earshot.events._fit`).
   - For jets, `heard = 1` is also triggered when a broadband loudness peak (`earshot.loudness.Loudness`, $60\text{–}1500\text{ Hz}$) occurs within $\pm 12\text{ s}$ of $t_{\text{ADS-B}}$.
   - **Blind 20% Human/Visual Check:** A random $20.6\%$ subset ($26 / 126$ passes, `np.random.default_rng(42)`) was rendered into a 26-panel spectrogram grid (`data/eclipse_pilot/blind_check_26.png`) in random order with slant range hidden. Independent visual inspection of the 26 panels for visible hyperbolic sweeps / jet roar yielded **88.5% agreement ($23 / 26$ passes; Cohen's $\kappa = 0.77$)** with the automated spectrogram decisions. The 3 disagreements were: Pass `#99` (`ESID_0912 C72R` at $2.26\text{ km}$, visually scored `1` due to an overlapping pattern aircraft sweep at $+40\text{ s}$ that belonged to `RV7`), and Passes `#81` / `#58` (jets at $5.3\text{–}6.6\text{ km}$ where ambient broadband wind/road rises coincided with the $\pm 12\text{ s}$ loudness window).
2. **Logistic Regression & Site-Level Cluster Bootstrap:**
   - We fit both:
     - **Full multivariate logistic model:** $\text{logit}\,P(\text{heard}) = \beta_0 + \beta_1 \log(r_{\text{km}}) + \beta_2\,\text{alt}_{\text{km}} + \beta_3\,\mathbb{I}(\text{jet}) + \beta_4\,\frac{\text{bg}_{\text{dB}} - \text{median}(\text{bg})}{10}$.
     - **Distance + class marginal model:** $\text{logit}\,P(\text{heard}) = \gamma_0 + \gamma_1 \log(r_{\text{km}}) + \gamma_2\,\mathbb{I}(\text{jet})$.
   - Because passes at the same recorder share microphone placement, terrain shielding, and ambient wind/highway noise, all 95% confidence intervals are computed via **1,000-replicate cluster bootstrap over the 14 sites** (resampling sites with replacement).

---

## 4. Results

### A. Empirical Detection Rate by Slant Range Bin (`results/eclipse_pilot/passes.csv`)

| Slant Range Bin | Prop / Rotor / Unknown ($n = 70$) | Prop Heard Rate | Jet ($n = 56$) | Jet Heard Rate | Combined ($n = 126$) |
|---|---|---:|---|---:|---:|
| **$0.5\text{–}1.5\text{ km}$** | $6 / 7$ | **85.7%** | $6 / 6$ | **100.0%** | **92.3%** ($12/13$) |
| **$1.5\text{–}2.5\text{ km}$** | $9 / 16$ | **56.2%** | $5 / 5$ | **100.0%** | **66.7%** ($14/21$) |
| **$2.5\text{–}3.5\text{ km}$** | $5 / 5$ | **100.0%** | $6 / 7$ | **85.7%** | **91.7%** ($11/12$) |
| **$3.5\text{–}5.0\text{ km}$** | $9 / 13$ | **69.2%** | $5 / 9$ | **55.6%** | **63.6%** ($14/22$) |
| **$5.0\text{–}8.0\text{ km}$** | $7 / 29$ | **24.1%** | $10 / 29$ | **34.5%** | **29.3%** ($17/58$) |
| **All $\le 8.0\text{ km}$** | $36 / 70$ | **51.4%** | $32 / 56$ | **57.1%** | **54.0%** ($68/126$) |

### B. Logistic Regression Coefficients ($n = 126$ passes across $14$ sites, 1,000 Site-Bootstrap Replicates)

| Predictor | Coefficient $\hat{\beta}$ | 95% Site-Bootstrap CI | Odds Ratio $\exp(\hat{\beta})$ | Interpretation |
|---|---:|---|---:|---|
| **Intercept ($\beta_0$, at $r=1\text{ km}$, $\text{alt}=0$, prop)** | **+2.052** | `[+0.539, +7.959]` | — | $P(\text{heard at } 1\text{ km}) = 88.6\%$ |
| **$\log(\text{slant range in km})$ ($\beta_1$)** | **-1.618** | `[-4.827, -0.776]` | **0.198** | Statistically significant decay with distance ($p < 0.001$); each doubling of slant range multiplies odds of detection by $2^{-1.618} = 0.326$. |
| **Altitude in km ($\beta_2$)** | **+0.230** | `[-0.115, +0.983]` | **1.259** | Slight positive trend at fixed slant range (higher elevation angle reduces ground/tree excess attenuation), CI spans 0. |
| **Engine class `is_jet` ($\beta_3$)** | **+0.074** | `[-1.380, +2.092]` | **1.077** | Broadband jet detection rate is comparable to tonal prop detection at matched slant range and altitude. |
| **Minute background ($\text{per } +10\text{ dB}$, $\beta_4$)** | **+0.863** | `[+0.145, +2.365]` | **2.370** | Positive confounding: loud flybys and high-traffic airport environments raise the 60-second median spectrogram power during the pass itself (see Section 5). |

- **Marginal Distance Curve (`results/eclipse_pilot/heard_vs_distance.png`):**
  - $\text{logit}\,P(\text{heard} \mid r_{\text{km}}, \text{class}) = 2.348 - 1.673\,\log(r_{\text{km}}) + 0.536\,\mathbb{I}(\text{jet})$.
  - **50% detection slant range ($r_{50}$) for propellers:** **$4.07\text{ km}$** (95% site-bootstrap CI **`[2.80 km, 6.95 km]`**).
  - Fitted propeller $P(\text{heard} \mid r)$: **91.3%** at $1.0\text{ km}$, **76.7%** at $2.0\text{ km}$, **69.3%** at $2.5\text{ km}$, **57.1%** at $3.5\text{ km}$, **41.5%** at $5.0\text{ km}$, and **24.4%** at $8.0\text{ km}$.

---

### C. Proposed Replacements for Guessed Constants in `tbd_search.py` and `earshot/loudness.py`

| Parameter | Current Guessed Value | Empirical Step Estimate (95% Site-Bootstrap CI) | Smooth Logistic Replacement (Recommended) |
|---|---|---|---|
| **Prop `p_heard` ($r < 2.5\text{ km}$)** | `0.80` | **0.652** `[0.516, 1.000]` ($15/23$ passes; **0.714** `< 3.5 km`, $20/28$) | $\sigma(2.35 - 1.67 \log(r_{\text{km}}))$, or step **`0.70` under `3.5 km` / `0.30` beyond** |
| **Prop `p_heard` ($r \ge 2.5\text{ km}$)** | `0.30` | **0.447** `[0.264, 0.653]` ($21/47$ passes; **0.241** at $5\text{–}8\text{ km}$) | Using a single cutoff at $2.5\text{ km}$ underestimates prop audibility at $2.5\text{–}4.5\text{ km}$ ($77.8\%$ heard, $14/18$). Either move the step cutoff to **$3.5\text{ km}$ (`0.72` / `0.35`)** or replace the step with the smooth logistic curve $\sigma(2.35 - 1.67 \log r_{\text{km}})$. |
| **Jet `loud_score` ($r < 3.0\text{ km}$)** | `0.80` | **1.000** `[1.000, 1.000]` ($12/12$ passes; shrink to **`0.88`** with Laplace smoothing) | **`0.88`** for $r < 3.0\text{ km}$ |
| **Jet `loud_score` ($r \ge 3.0\text{ km}$)** | `0.15` | **0.455** `[0.200, 0.682]` ($20/44$ passes; **0.345** at $5\text{–}8\text{ km}$) | **`0.35`** (current `0.15` is too low because climbing/descending jets at $3\text{–}5\text{ km}$ frequently produce broadband rises) |

---

### D. Clock-Offset Distribution (`offset_s` = Acoustic CPA $-$ Retarded ADS-B CPA)

Across the $n = 68$ heard passes across all 14 sites (`results/eclipse_pilot/passes.csv`):
- **Between-Site vs. Within-Site Variance (Is clock offset a constant per recorder or random?):**
  - **Between-site SD of site median offsets:** **$18.89\text{ s}$** (site medians range from **`-10.9 s`** at `ESID_0175` and **`-3.4 s`** at `ESID_0917` to **`+24.9 s`** at `ESID_0377` and **`+57.0 s`** at `ESID_0426`).
  - **Within-site Median Absolute Deviation (MAD) across multi-pass sites ($n = 10$ sites with $\ge 2$ heard passes):** **$7.37\text{ s}$** (and **$0.3\text{–}4.5\text{ s}$** on high-SNR close flybys at `ESID_0755` [$\text{median} = +0.2\text{ s}, \text{SD} = 4.5\text{ s}, n=9$], `ESID_0917` [$\text{mean} = -3.4\text{ s}, \text{SD} = 0.6\text{ s}, n=2$], `ESID_0921` [$\text{mean} = -2.5\text{ s}, \text{SD} = 0.3\text{ s}, n=2$], and `ESID_0757` [$\text{median} = +2.1\text{ s}, \text{SD} = 10.4\text{ s}, n=13$]).
  - **Conclusion:** Clock offset is **primarily a per-recorder constant RTC drift** ($\sim 0\text{ to } 60\text{ s}$, as AudioMoth clocks are set at deployment days earlier and drift by several ppm), superimposed with smaller pass-to-pass CPA estimation jitter ($\pm 1\text{–}3\text{ s}$ for close tonal sweeps $< 2.5\text{ km}$, widening to $\pm 10\text{–}20\text{ s}$ for shallow distant sweeps at $4\text{–}7\text{ km}$ where the hyperbolic vertex is flat).

| Site | Heard Passes ($n$) | Median `offset_s` (s) | Mean `offset_s` (s) | Within-Site SD (s) |
|---|---:|---:|---:|---:|
| `ESID_0755` | 9 | **+0.2 s** | -0.8 s | 4.5 s |
| `ESID_0912` | 10 | **+0.9 s** | +7.2 s | 28.3 s |
| `ESID_0762` | 2 | **+0.8 s** | +0.8 s | 20.1 s |
| `ESID_0757` | 13 | **+2.1 s** | +2.6 s | 10.4 s |
| `ESID_0756` | 14 | **-2.3 s** | -4.7 s | 21.6 s |
| `ESID_0921` | 2 | **-2.5 s** | -2.5 s | 0.3 s |
| `ESID_0917` | 2 | **-3.4 s** | -3.4 s | 0.6 s |
| `ESID_0281` | 6 | **+5.2 s** | +23.2 s | 36.4 s |
| `ESID_0175` | 1 | **-10.9 s** | -10.9 s | — |
| `ESID_0231` | 1 | **+18.7 s** | +18.7 s | — |
| `ESID_0786` | 1 | **+21.0 s** | +21.0 s | — |
| `ESID_0377` | 3 | **+24.9 s** | +15.8 s | 33.7 s |
| `ESID_0910` | 1 | **+37.3 s** | +37.3 s | — |
| `ESID_0426` | 3 | **+57.0 s** | +60.8 s | 9.3 s |

---

### E. Measured Fundamental $f_0$ by Aircraft Type vs. `earshot/adsb.py` (`_BPF`)

| ICAO Type | Heard Passes with $f_0$ ($n$) | Measured Mean $f_0$ (Hz) | Measured Min–Max (Hz) | `earshot/adsb.py` Table Range (Hz) | In `_BPF` Table? | Assessment |
|---|---:|---:|---|---|---|
| `P28A` (Piper Cherokee) | 5 | **72.8 Hz** | `52.4–85.5 Hz` | `66.7–90.0 Hz` | Yes | Matches table ($4/5$ inside; 1 throttle-back approach at $52.4\text{ Hz} \approx 1570\text{ RPM}$) |
| `C72R` (Cessna 172RG) | 3 | **65.9 Hz** | `52.7–77.5 Hz` | `66.7–90.0 Hz` | Yes | Matches cruise/approach RPM (fix `_JET` regex `C7\d\w` in `earshot/adsb.py` so `C72R` isn't dropped!) |
| `M20P` (Mooney M20) | 2 | **107.8 Hz** | `105.3–110.3 Hz` | `73.3–135.0 Hz` | Yes | Exact match (3-blade at $\sim 2150\text{ RPM}$) |
| `DA40` (Diamond DA40) | 1 | **113.9 Hz** | `113.9 Hz` | `100.0–135.0 Hz` | Yes | Exact match (3-blade at $2278\text{ RPM}$) |
| `SR20` (Cirrus SR20) | 1 | **125.4 Hz** | `125.4 Hz` | `76.7–135.0 Hz` | Yes | Exact match (3-blade at $2508\text{ RPM}$) |
| `SR22` (Cirrus SR22) | 1 | **127.4 Hz** | `127.4 Hz` | `76.7–135.0 Hz` | Yes | Exact match (3-blade at $2548\text{ RPM}$) |
| `BE30` (King Air 300) | 2 | **92.8 Hz** | `85.5–100.2 Hz` | `100.0–113.3 Hz` | Yes | Slightly below table minimum ($85.5\text{ Hz} = 1280\text{ prop RPM}$ during descent) |
| `P28B` (Piper Dakota) | 1 | **56.2 Hz** | `56.2 Hz` | `66.7–90.0 Hz` | Yes | Below table minimum ($1686\text{ RPM}$ on pattern descent) |
| `RV4` / `RV7` / `RV10` | 4 | **88.9 Hz** | `76.6–113.6 Hz` | *(Not in `_BPF`)* | **No** | Recommend adding `RV4`, `RV7`, `RV8`, `RV10`: `((2, 3), 2100, 2700)` to `_BPF` |
| `BE33` (Bonanza 33) | 1 | **125.2 Hz** | `125.2 Hz` | *(Not in `_BPF`)* | **No** | `BE35`/`BE36` are in `_BPF`, but `BE33` is missing; recommend adding `"BE33": ((2, 3), 2200, 2700)` |
| `P210` / `PA22` / `PA24` / `P32R` | 4 | **107.1 Hz** | `89.9–125.0 Hz` | *(Not in `_BPF`)* | **No** | Recommend adding `P210`, `PA22`, `PA24`, `P32R` to `_BPF` |

---

## 5. What Could Bias This Analysis

1. **Minute Background Power Confounding ($\hat{\beta}_4 = +0.863$ per $10\text{ dB}$):**
   - Measuring background noise as the median spectrogram power during the pass minute ($[t_{\text{ADS-B}} - 30\text{ s}, t_{\text{ADS-B}} + 30\text{ s}]$) is positively confounded with `heard` because a loud aircraft flyby lasts $30\text{–}60\text{ s}$ and directly elevates the median spectrogram power of that minute, and sites closer to active runways have both higher ambient levels and clearer line-of-sight to aircraft. If background noise is used in `p_heard`, it should be measured from a pre-/post-pass quiet baseline or the 1-hour recording floor rather than the pass minute itself.
2. **Site Selection Bias (Proximity to GA Airports):**
   - The T4 sites were selected within $3\text{–}19\text{ km}$ of regional/GA airports. Consequently, many passes within $2\text{–}4\text{ km}$ are aircraft in climb or descent phases. Descending aircraft at throttled-back RPM ($\sim 1600\text{–}1800\text{ RPM}$) radiate $6\text{–}10\text{ dB}$ less acoustic power than aircraft in full-power takeoff climb or cruise (`P28B` at $56.2\text{ Hz}$ and `C72R` pattern passes at `ESID_0912`), which lowers $P(\text{heard})$ in the $1.5\text{–}2.5\text{ km}$ bin (`56.2%`) relative to cruise passes at $2.5\text{–}3.5\text{ km}$ (`100.0%`).
3. **Overlapping Traffic in Busy Airport Patterns:**
   - At high-rate sites (`ESID_0756`, `ESID_0757`, `ESID_0912` with $12\text{–}15$ passes/hr), two aircraft occasionally pass within $60\text{ s}$ of each other, creating a risk of associating a distant pass ($5\text{–}7\text{ km}$) with a simultaneous louder pass if their Doppler slopes are similar. Comparing against out-of-window null times ($\pm 110\text{ s}$) and requiring a $\ge 2.5\%$ downward frequency drop across CPA mitigates, but does not completely eliminate, coincidence matches in dense traffic.
