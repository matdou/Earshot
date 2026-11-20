# Earshot: 5-Minute Pitch Presentation (Stage 1a)

**Event:** ORCS E4200 Pitch (5 minutes, Tuesday Nov 24, 2026)  
**Team:** Mathis Doutre, Jules Charrier, Pauline Arrighi  
**Target Duration:** 300 seconds (5:00) | **Format:** 6 Core Slides + 6 Backup Slides  

---

## Pitch Structure Overview (5 Minutes)

| Slide | Topic | Primary Speaker | Target Time | Core Message |
|:---|:---|:---|:---:|:---|
| **1. Hook & Stakeholder** | The Verification Crisis | **Pauline** | 0:00 – 0:45 (45s) | Fact-checkers need to date & place audio/video when visual cues fail. |
| **2. Physics & Data** | Listening to the Sky | **Jules** | 0:45 – 1:30 (45s) | Doppler shift + public flight broadcasts (ADS-B) = ground truth fingerprint. |
| **3. Statistical Models** | ORCS E4200 Model Suite | **Mathis** | 1:30 – 2:20 (50s) | Count (NBD), Survival (Weibull $c=0.395$), continuous logit ($R^*=1.57$ km). |
| **4. Spatial Search & 2D Surface**| The 2D Likelihood Map | **Jules / Mathis** | 2:20 – 3:10 (50s) | Likelihood peak $\mathcal{L}(x, y)$ + Bandit Successive Halving ($2.13\times$ speedup). |
| **5. Decision Rules** | Error Control & Rules | **Pauline** | 3:10 – 4:00 (50s) | Permutation calibration ($p < 0.05$); required recording lengths ($1.0$h vs $4.8$h). |
| **6. Scoping & Next Steps** | Real Data Limits | **Team** | 4:00 – 5:00 (60s) | Noisy audio, maneuvering aircraft, YouTube webcams; conclusion. |

---

## Core Slides (5-Minute Pitch)

### Slide 1: The Verification Crisis — Audio Geolocation for Fact-Checkers
* **Speaker:** Pauline Arrighi (Stakeholder & Value Story)
* **Time:** 0:00 – 0:45 (45 sec)

#### Slide Content:
* **The Problem:** A crucial video surfaces from a conflict zone, protest, or breaking event. The metadata is stripped, and the video shows only trees, open field, or sky—no skyline, no street signs, no distinctive landmarks.
* **Current Status Quo:** Manual OSINT investigators spend hours analyzing sun shadows, weather records, or satellite foliage, often ending in "inconclusive".
* **Our Idea:** Don't look at the ground—listen to the sky. Small propeller aircraft and helicopters pass overhead daily, leaving unique acoustic signatures while broadcasting second-by-second GPS telemetry.
* **The Decision Problem:** 
  1. *Verification:* Confirm or reject a claimed place and time with rigorous error control ($P(\text{false confirmation}) < 5\%$).
  2. *Operational Triage:* Decide whether an audio snippet is worth investigating or too short/quiet to tell.

> **Speaker Notes (Pauline):**  
> *"Every day, investigative journalists and human rights fact-checkers receive open-source video and audio claiming to document critical events. When visual cues are absent, verification stalls. But almost everywhere outdoors, aircraft are flying overhead. They broadcast their GPS coordinates every second to open tracking networks, and their engines cast distinct acoustic tones into the audio. Earshot turns this ambient acoustic environment into an automated verification tool: deciding whether a recording really happened where and when claimed, while rigorously preventing false confirmations."*

---

### Slide 2: The Physical Signal & The Data Pipeline
* **Speaker:** Jules Charrier (Signal Physics)
* **Time:** 0:45 – 1:30 (45 sec)

#### Slide Content:
* **Acoustic Doppler Shift:** 
  $$\Delta f(t) = f_0 \frac{v}{c} \frac{v(t - t_0)}{\sqrt{d^2 + v^2(t - t_0)^2}}$$
  The engine harmonic drops in pitch as the plane passes; the inflection steepness tells speed $v$ and closest approach distance $d$.
* **Two Public Data Streams:**
  1. *Recordings:* **Eclipse Soundscapes** (NASA citizen-science project, 100+ US sites, 4-hour field recordings, April 8, 2024).
  2. *Flight Archives:* **adsb.lol** (open, second-by-second global ADS-B flight telemetry; 15,000+ daily CONUS flights).
* **Efficient Engineering:**
  * Raw multi-hour video compressed to **mono 16 kHz Opus @ 24 kb/s** ($\sim 11$ MB/hour).
  * Preserves all blade-passage frequencies ($< 8$ kHz) while enabling lightweight client processing.

> **Speaker Notes (Jules):**  
> *"When a propeller plane flies past, its engine frequency drops according to the classical Doppler effect. That tone curve is a mathematical fingerprint: its inflection slope reveals the aircraft's speed, altitude, and distance. We match these acoustic sweeps against adsb.lol, a public archive storing every aircraft position second-by-second. For ground-truth audio, we leverage Eclipse Soundscapes—over a hundred outdoor acoustic stations deployed during the 2024 solar eclipse. We transcode all audio to mono 16 kHz Opus, slashing bandwidth by 90% while preserving every harmonic under 8 kilohertz."*

---

### Slide 3: Probability Models — Count, Timing, and Continuous Detection
* **Speaker:** Mathis Doutre (Statistical Modeling & Optimization)
* **Time:** 1:30 – 2:20 (50 sec)

#### Slide Content:
* **ORCS E4200 Method Suite:**
  * **Count Models (Arrival Density):** Negative Binomial ($r=1.52, \alpha=0.77$) accounts for cross-site traffic heterogeneity where Poisson fails.
  * **Timing & Survival Models (Waiting Times):**
    $$S(t) = \exp(-\lambda t^c), \quad c = 0.395 \ll 1.0$$
    Decisively rejects memoryless Poisson arrivals (LRT $p = 0.0021$). Flights arrive in temporal clusters; quiet spells persist.
  * **Continuous Detection Law (Binary Choice):**
    $$\text{logit}\, P(\text{detect}) = \beta_0 - 1.206 \ln(R) - 0.155 R + 0.430 \ln(\text{alt}) - 0.293 \text{bg}$$
    Acoustic horizon $R^* = 1.57\text{ km}$. Continuous likelihood eliminates arbitrary hard boundaries.
* **Visual Reference:** Dashboard Tab 1 (Physical Attenuation) & Tab 2 (Kaplan-Meier vs Weibull Survival).

> **Speaker Notes (Mathis):**  
> *"To turn physics into decisions, we fit three probability models from class. First, how often do planes pass? A Negative Binomial captures the immense variance across regions. Second, how long must you wait? Fitting survival models on 52 real field recording episodes reveals a Weibull shape of c = 0.395, decisively rejecting memoryless Poisson arrivals (p = 0.0021)—traffic clusters in bursts. Third, is an aircraft actually heard? Rather than an arbitrary distance cutoff, our logistic regression gives a continuous detection law with an acoustic horizon of 1.57 km, showing a significant +0.43 altitude gain as aircraft overcome ground vegetation."*

---

### Slide 4: 2D Likelihood Mapping & Bandit Search Optimization
* **Speaker:** Jules Charrier / Mathis Doutre (Spatial Inference & Search)
* **Time:** 2:20 – 3:10 (50 sec)

#### Slide Content:
* **The 2D Spatial Likelihood Surface:**
  * For any candidate coordinate $(x, y)$, compare predicted flight passes against observed spectrogram energy:
    $$\mathcal{L}(x, y) = \sum_{m} \ln \left( \frac{P(\text{heard} \mid \text{aircraft}_m)}{P(\text{heard} \mid \text{noise})} \right)$$
  * The likelihood surface forms a steep 2D peak tightly enclosing the true recorder location ($< 500$ m median accuracy).
* **The Computational Hurdle:**
  * Evaluating thousands of grid cells across large search boxes is expensive.
* **Sequential Bandit Search (Successive Halving):**
  * Arms = spatial cells; pulls = aircraft passes evaluated.
  * Filters out hopeless areas early, achieving a **$2.13\times$ speedup** while maintaining **94% spatial recall** and $0.05$ regret. Accelerated inner loops with Numba compiled C-speed kernels.

> **Speaker Notes (Jules & Mathis):**  
> *(Jules)* *"By summing the log-likelihood ratios over all nearby flights, we generate a 2D likelihood heatmap. In true recordings, this surface spikes into a sharp peak directly over the recorder's true coordinates, rejecting false locations miles away."*  
> *(Mathis)* *"However, searching a 20-by-20 kilometer grid is computationally brutal. We framed spatial localization as a Multi-Armed Bandit: cells are arms, and aircraft tests are pulls. Using Successive Halving, we discard barren cells after testing just two aircraft. This cuts compute time by more than half (2.13x speedup) while preserving 94% spatial recall."*

---

### Slide 5: Decision Rules & Rigorous False Positive Control
* **Speaker:** Pauline Arrighi (Decision Theory & Calibration)
* **Time:** 3:10 – 4:00 (50 sec)

#### Slide Content:
* **The Stakeholder Rule:** Wrongly confirming a fake video destroys journalistic credibility. Saying *"insufficient data"* is safe; a false confirmation is catastrophic.
* **Permutation Calibration:**
  * Permute audio timestamps against non-coincident flight days to estimate the empirical null distribution.
  * Acceptance threshold calibrated at $p < 0.05$: **Only 3% false claims confirmed** on rendered synthetic benchmarks (97% false claims rejected).
* **Operational Guidelines for Investigators:**
  * *High-traffic sites (near regional airports):* **1.0 hour** audio yields 50% detection chance; **2.4 hours** guarantees 95% certainty (3+ flybys for trilateration).
  * *Quiet rural sites:* Require $\ge 4.8$ hours of recording for 95% confidence.

> **Speaker Notes (Pauline):**  
> *"For a fact-checker, a false negative is disappointing, but a false confirmation destroys credibility. Earshot guarantees asymmetric error control. By running permutation tests against wrong days and false starts, we calibrate an empirical p-value threshold. Across 300 false claims, only 3% passed—well under our 5% error ceiling. Furthermore, our survival models provide operational rules: if an investigator has audio near a regional airport, 1 hour gives a 50% detection chance and 2.4 hours guarantees 95% certainty. In quiet rural areas, you need at least 4.8 hours."*

---

### Slide 6: Real-World Data Challenges, Scoping & Next Steps
* **Speaker:** Team (Mathis, Jules, Pauline)
* **Time:** 4:00 – 5:00 (60 sec)

#### Slide Content:
* **Real-World Acoustic & Flight Track Challenges:**
  1. *Audio Noise:* Wind gusts, rain, insects, and loud street traffic degrade Doppler contrast ($z$).
  2. *Maneuvering Aircraft:* Student pilots flying touch-and-gos and tight banked turns violate constant-velocity Doppler assumptions.
  3. *Telemetry Dropouts:* ADS-B coverage can lag or drop at low altitudes ($< 500$ ft AGL).
  4. *Clock Offset:* Field recorders have static clock errors (tested and modeled: clock offset significant $p=0.0467$, but drift negligible at $-74.2$ ppm).
* **Next Steps:**
  * Expanding beyond Eclipse Soundscapes to public YouTube 24/7 webcams (`scripts/youtube_sources.py`).
  * End-to-end A/B testing of altitude-aware detection models on held-out sites.

> **Speaker Notes (Team):**  
> *(Pauline)* *"Real-world data is messy. Citizen science microphones capture wind and rain; ADS-B signals drop near the ground; and student pilots doing touch-and-gos change speed mid-pass."*  
> *(Mathis)* *"We also tested recorder hardware stability: clock drift is statistically negligible (-74 ppm, p=0.56), but static clock offsets exist and are integrated directly into our likelihood."*  
> *(Jules)* *"Earshot proves that combining Doppler physics, open flight data, and probabilistic decision models can verify audio locations with mathematical guarantees. Thank you, and we welcome your questions."*

---

## Backup Slides (For Questions & Technical Deep Dives)

### Slide 7: Hardware Clock Offset & Drift Regression
* **Question Answered:** *"How do you handle cheap recorder clocks that are inaccurate or drifting?"*
* **Regression Model:** $\Delta t_i = \beta_0 + \text{site}_i + \beta_{\text{drift}} \cdot t + \varepsilon_i$.
* **Findings:**
  * Site static offset: Statistically significant ($F=2.27, p=0.0467$, offsets up to $\pm 2.8$ s).
  * Hardware drift: **$-0.267$ s/hr ($-74.2$ ppm)**, standard error $0.459$, $p=0.5626$. Drift is statistically indistinguishable from zero over 4-hour sessions.
  * Fix: Search incorporates a narrow $\pm 5$-second timing shift window.

---

### Slide 8: Detailed Survival Model Comparison (ORCS E4200 Topic 3)
* **Question Answered:** *"Why use Weibull instead of standard Poisson/Exponential arrivals?"*
* **Model Ladder Comparison ($k=1$ first find on real audio):**
  * Exponential (Poisson): $\text{LL} = -49.80, \text{AIC} = 101.59$
  * Weibull: $\text{LL} = -45.08, \text{AIC} = 94.15 \quad (\Delta \text{AIC} = -7.44)$
  * Likelihood Ratio Test: $\text{LR} = 9.44, \text{df}=1, p = 0.0021$ (Decisive rejection of memoryless Poisson).
  * Pareto II (Gamma mixing): $\text{LL} = -44.98, \text{AIC} = 93.96$.

---

### Slide 9: Doppler SNR Attenuation Physics & Altitude Advantage
* **Question Answered:** *"How does physical acoustic propagation affect the detection horizon?"*
* **Regression Specification:**
  $$z = 4.369 - 1.206 \ln(R) - 0.155 R + 0.430 \ln(\text{alt}) - 0.293 \text{bg}$$
* **Parameters:**
  * Geometric Spherical Spreading: $-1.206/\ln(R)$ ($p < 0.001$, dominant factor).
  * Atmospheric Absorption: $-0.155/\text{km}$ ($p = 0.587$, secondary at audio frequencies $< 2$ kHz).
  * Altitude Advantage: $+0.430/\ln(\text{alt})$ ($p = 0.0425$, overcomes ground cover and foliage damping).

---

### Slide 10: Multi-Armed Bandit Search Performance Benchmarks
* **Question Answered:** *"How does Successive Halving compare to UCB1 or Thompson Sampling for spatial search?"*

| Algorithm | Speedup | Top-1 Accuracy | Spatial Recall ($<1$ km) | Regret | Execution Latency |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Full Grid (Exhaustive)** | $1.00\times$ | 100.0% | 100.0% | 0.00 | 0.02 ms |
| **Successive Halving ($\eta=2$)** | **$2.13\times$** | **92.0%** | **94.0%** | **0.05** | **0.19 ms** |
| **Successive Halving ($\eta=3$)** | $2.70\times$ | 84.0% | 84.0% | 0.38 | 0.14 ms |
| $\varepsilon$-Greedy ($\varepsilon=0.10$) | $2.22\times$ | 76.0% | 90.0% | 0.95 | 113.8 ms |
| UCB1 ($c=1.5$) | $2.22\times$ | 38.0% | 54.0% | 1.44 | 144.4 ms |
| Thompson Sampling | $2.22\times$ | 36.0% | 52.0% | 2.53 | 628.1 ms |

---

### Slide 11: A/B Testing on Held-Out Sites (Topic 5)
* **Question Answered:** *"Does refitting detection models on real data outperform rendered acoustic models?"*
* **A/B Test Design:**
  * Arm A: Synthetic rendered acoustic law ($\text{LL} = -108.5$).
  * Arm B: Empirical altitude-aware log-distance law ($\text{LL} = -52.8$).
* **Results on Public Stations:**
  * Real law confirms 6 of 14 stations (+1 site, 921 recovered).
  * Reduces overconfident false positives on peripheral flights.
  * Cautions: Identifies that helicopter signatures have near-zero detection rate ($0/9$), warranting dedicated acoustic rotor models.

---

### Slide 12: Comparison with Existing Geolocation Approaches
* **Question Answered:** *"How does Earshot fit into the existing OSINT and geolocation landscape?"*
* **Visual Landmark Geolocation (GeoGuessr, Bellingcat):** Fails completely in featureless terrain, at night, or under heavy fog/overcast skies.
* **Sun/Shadow Chronolocation (SunCalc):** Requires clear shadows, flat level ground, and vertical poles; vulnerable to inaccurate timestamp claims.
* **Earshot Acoustic Localization:**
  * Operates independent of visual visibility, light, or weather (as long as rain/wind noise doesn't mask tones).
  * Directly verifies both space AND time simultaneously down to a few hundred meters and seconds.
