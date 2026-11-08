# T5 Summary: How Often Is a Flyby Heard, by Distance? (Eclipse Soundscapes)

## 1. Question & Hypothesis

- **Question:** What is the empirical probability $P(\text{heard} \mid \text{slant range}, \text{altitude}, \text{engine class}, \text{background noise})$ that an ADS-B-tracked aircraft passing within $8\text{ km}$ of an outdoor recorder produces a detectable acoustic signature in the spectrogram?
- **Hypothesis:** In `scripts/tbd_search.py` and `earshot/loudness.py`, `full_score` currently uses uncalibrated step-function guesses:
  - **Prop / rotor / unknown (`p_heard`):** $0.80$ for closest slant range $r < 2.5\text{ km}$, and $0.30$ for $2.5 \le r \le 9.0\text{ km}$.
  - **Jet (`loud_score`):** $0.80$ hit probability (vs. $0.15$ false-alarm rate) within $r < 3.0\text{ km}$, and $0.00$ beyond $3.0\text{ km}$.
  We hypothesize that detection probability decays smoothly with $\log(\text{slant range})$, increases with aircraft altitude (reduced terrain/ground-skimming shadow and longer line-of-sight), and is higher than $0.30$ in the $2.5\text{–}4.5\text{ km}$ transition band.

---

## 2. Sample (Included & Excluded Sites and Passes)

- **Site Pool (from T4's 20 pilot sites in `data/eclipse_pilot/sites.csv`):**
  - **Included ($14$ sites across $5$ states — TX, OH, MA, NY, IL):** All $14$ T4 pilot sites that had at least one ADS-B pass within $8\text{ km}$ during the continuous 1-hour daytime recording (`3,600 s` at $48\text{ kHz}$ from the 8 April 2024 Zenodo archives):
    - **Texas ($5$ sites):** `ESID_0175`, `ESID_0231`, `ESID_0281`, `ESID_0377`, `ESID_0426`
    - **Ohio ($5$ sites):** `ESID_0755`, `ESID_0756`, `ESID_0757`, `ESID_0762`, `ESID_0786`
    - **Massachusetts ($2$ sites):** `ESID_0910`, `ESID_0912`
    - **New York ($1$ site):** `ESID_0917`
    - **Illinois ($1$ site):** `ESID_0921`
  - **Excluded ($6$ of the $20$ T4 pilot sites):**
    - **Zero ADS-B coverage ($3$ rural sites):** `ESID_0333` (ME), `ESID_0341` (ME), and `ESID_0792` (TX) had $0$ ADS-B points in the `adsb.lol` archive.
    - **No close passes in the T4 pilot excerpt ($3$ sites):** `ESID_0770` (OH), `ESID_0807` (VA), and `ESID_0883` (MO) had $0$ passes within $6\text{ km}$ during the T4 pilot excerpt and were not cached in the 1-hour spectrogram pool.
- **Pass Sample Definition (Defined Strictly by ADS-B):**
  - Every ADS-B flight segment (`earshot.adsb.flights`) whose retarded closest-approach slant range $r_{\min}$ to the site was $\le 8{,}000\text{ m}$ with predicted acoustic CPA falling inside $[15\text{ s}, 3585\text{ s}]$ of the 1-hour file was included **regardless of whether anything was visible in the spectrogram**.
  - **Total Sample Size:** **$N = 126$ ADS-B passes** across the **$14$ sites** ($70$ prop/rotor/turboprop passes and $56$ jet passes), stored in [`results/eclipse_pilot/passes.csv`](file:///Users/matdou/earshot/results/eclipse_pilot/passes.csv).
  - **Engine-Type Bug Found During Sampling (`C72R` / `C77R`):** `earshot/adsb.py` previously omitted `C72R` (Cessna 172RG Cutlass RG) and `C77R` (Cessna 177RG Cardinal RG) from `_PROP_TYPES`, causing `"R" in t` to misclassify them as `"jet"`. In `scripts/eclipse_heard.py`, any type present in `_BPF` is forced to `"prop"`, properly keeping the $4$ `C72R` passes at `ESID_0912` (`636 m` to `2,293 m`) in the propeller class.

---

## 3. Method

1. **Two-Pass Per-Recorder Clock-Offset Estimation & Tight Matching (`scripts/eclipse_heard.py`):**
   - **Why a fixed $\pm 30\text{ s}$ window around zero is insufficient:** While 12 of the 14 recorders have clocks within a few seconds of UTC (`-10.9 s` to `+3.0 s`), two recorders have ~1-minute RTC drift (`ESID_0377` around `+51.7 s` in T4, and `ESID_0426` around `+54.1 s`). A fixed $\pm 30\text{ s}$ gate around zero drops real matches at drifted recorders, whereas a wide $\pm 95\text{ s}$ gate at all sites admits coincidences.
   - **Pass 1 — Per-recorder clock offset (`results/eclipse_pilot/recorder_offsets.csv`):** For each site, we first estimate its recorder clock offset `recorder_offset_s` from its close passes ($\le 3.5\text{ km}$, including T4's reference excerpt matches in `results/eclipse_pilot/labels.csv`) or multi-pass propeller consensus (`>= 2` passes agreeing within $18\text{ s}$ in an unbiased $\pm 65\text{ s}$ search).
   - **Pass 2 — Tight matching around `recorder_offset_s` (`MATCH_HALF_S = 25.0 s`):** Every pass at that site is then matched tightly within **`recorder_offset_s` $\pm 25\text{ s}$** (`max(|offset_s - recorder_offset_s|) = 23.0 s`). Passes falling inside the T4 short excerpt ($\le 6\text{ km}$) use T4's excerpt measurements first so local spectrogram whitening and offsets match T4 identically (`ESID_0377`: $+51.7\text{ s}$, `ESID_0756`: $-24.1\text{ s}$, `ESID_0786`: $+2.0\text{ s}$, `ESID_0910`: $0.0\text{ s}$, `ESID_0912`: $+0.5 / +0.5 / +14.0\text{ s}$, `ESID_0917`: $-3.1\text{ s}$).
   - **Automated Inspection Disclosure:** Both the spectrogram detector and the 20% ($26 / 126$) spectrogram-panel verification check (`data/eclipse_pilot/blind_check_26.png`, $88.5\%$ agreement, Cohen's $\kappa = 0.77$) were performed **automatically / by the agent**, not by a human listener. As noted in `docs/data_science.md`, `p_heard` in `scripts/tbd_search.py` ultimately represents the hit rate of our own spatial-contrast detector (`flight_z > 4`) at the true site.
2. **Logistic Regression with Site-Cluster Bootstrap ($B = 1{,}000$):**
   - Full model:
     $$\text{logit}\,P(\text{heard}) = \beta_0 + \beta_{\log r}\log(r_{\text{km}}) + \beta_{\text{alt}}\,\text{alt}_{\text{km}} + \beta_{\text{jet}}\,\mathbb{I}(\text{jet}) + \beta_{\text{bg}}\left(\frac{\text{bg}_{\text{dB}} - \text{median}(\text{bg}_{\text{dB}})}{10}\right)$$
   - Distance-and-class model for smooth curve replacement:
     $$\text{logit}\,P(\text{heard}) = \gamma_0 + \gamma_{\log r}\log(r_{\text{km}}) + \gamma_{\text{jet}}\,\mathbb{I}(\text{jet})$$
   - All 95% confidence intervals are computed by **nonparametric cluster bootstrap over the $14$ sites** ($1{,}000$ resamples of $14$ sites with replacement).

---

## 4. Results

### 4.1 Empirical Detection Rate by Slant-Range Bin (`results/eclipse_pilot/passes.csv`)

| Slant Range Bin | Prop / Rotor Heard / Total (%) | Jet Heard / Total (%) | All Aircraft Heard / Total (%) |
|---|---|---|---|
| **$0.0 - 1.5\text{ km}$** | **$7 / 7$ ($100.0\%$)** | $3 / 3$ ($100.0\%$) | $10 / 10$ ($100.0\%$) |
| **$1.5 - 2.5\text{ km}$** | **$9 / 16$ ($56.2\%$)** | $5 / 5$ ($100.0\%$) | $14 / 21$ ($66.7\%$) |
| **$2.5 - 3.5\text{ km}$** | **$1 / 1$ ($100.0\%$)** | $6 / 7$ ($85.7\%$) | $7 / 8$ ($87.5\%$) |
| **$3.5 - 5.0\text{ km}$** | **$9 / 13$ ($69.2\%$)** | $5 / 9$ ($55.6\%$) | $14 / 22$ ($63.6\%$) |
| **$5.0 - 8.0\text{ km}$** | **$13 / 33$ ($39.4\%$)** | $11 / 32$ ($34.4\%$) | $24 / 65$ ($36.9\%$) |
| **Total ($0 - 8\text{ km}$)** | **$39 / 70$ ($55.7\%$)** | **$30 / 56$ ($53.6\%$)** | **$69 / 126$ ($54.8\%$)** |

### 4.2 Logistic Regression Coefficients ($N = 126$ passes, $14$ sites)

| Parameter | Estimate | 95% Site-Bootstrap CI | Interpretation |
|---|---:|---:|---|
| **Intercept ($\beta_0$)** | $+2.758$ | $[+1.172, +9.342]$ | Log-odds at $r = 1\text{ km}$, $\text{alt} = 0\text{ km}$, prop, median background |
| **$\log(r_{\text{km}})$ ($\beta_{\log r}$)** | **$-2.082$** | **$[-5.501, -1.178]$** | Strong, statistically significant decay with slant range ($p < 0.001$) |
| **Altitude km ($\beta_{\text{alt}}$)** | **$+0.329$** | **$[+0.105, +0.868]$** | Higher-altitude passes at the same slant range are heard more often |
| **Jet indicator ($\beta_{\text{jet}}$)** | $-0.322$ | $[-1.562, +1.201]$ | Not significant after controlling for altitude ($\gamma_{\text{jet}} = +0.185$ marginal) |
| **Background ($+10\text{ dB}$, $\beta_{\text{bg}}$)** | $+0.371$ | $[-0.944, +1.605]$ | Site-level ambient noise variation is noisy across the 14 sites |

- **Distance-and-Class Curve (`heard_vs_distance.png`):**
  - $\text{logit}\,P(\text{heard}) = 2.857 - 1.874\,\log(r_{\text{km}}) + 0.185\,\mathbb{I}(\text{jet})$.
  - **50% detection range ($r_{50}$) for propellers:** **$4.59\text{ km}$** (95% site-bootstrap CI: **$[3.25, 7.14]\text{ km}$**).
  - Predicted prop detection probability: **$94.6\%$** at $1.0\text{ km}$, **$88.7\%$** at $1.5\text{ km}$, **$75.8\%$** at $2.5\text{ km}$, **$61.3\%$** at $3.5\text{ km}$, **$46.0\%$** at $5.0\text{ km}$, and **$26.2\%$** at $8.0\text{ km}$.

### 4.3 Proposed Replacements for `p_heard` and `loud_score` Constants

| Constant / Parameter | Current Guess in Code | Measured Empirical Value (95% Site CI) | Proposed Replacement |
|---|---|---|---|
| **Prop $P(\text{heard} \mid r < 2.5\text{ km})$** | `0.80` | **$0.696$** ($16/23$, CI $[0.574, 1.000]$) | **`0.70`** (or smooth logistic curve) |
| **Prop $P(\text{heard} \mid 2.5 \le r \le 8\text{ km})$** | `0.30` | **$0.489$** ($23/47$, CI $[0.306, 0.667]$) | **`0.70`** for $2.5\text{–}4.5\text{ km}$ ($10/14 = 71.4\%$), **`0.40`** for $4.5\text{–}8.0\text{ km}$ |
| **Prop step cutoff distance** | `2500.0 m` | $r_{50} = \mathbf{4590\text{ m}}$ (CI $[3250, 7140]\text{ m}$) | **`4000.0 m`** (or smooth $\text{logistic}(2.86 - 1.87\log r_{\text{km}})$) |
| **Jet $P(\text{heard} \mid r < 3.0\text{ km})$** | `0.80` | **$1.000$** ($12/12$, CI $[1.000, 1.000]$; $14/15$ under $3.5\text{ km}$) | **`0.90`** within $3.0\text{ km}$ |
| **Jet $P(\text{heard} \mid 3.0 \le r \le 8.0\text{ km})$** | `0.00` (ignored) | **$0.409$** ($18/44$, CI $[0.263, 0.562]$) | Keep loudness scoring within $3.5\text{ km}$ (where hit rate is $93.3\%$) |

---

## 5. Clock-Offset Distribution (Two-Pass Per-Recorder Method)

Offset is defined as $\Delta t = t_{\text{CPA, acoustic}} - t_{\text{CPA, ADS-B}}$ (where $t_{\text{CPA, ADS-B}}$ from `predict_curve` already includes retarded acoustic travel time $r / c_0$).

| Site | State | Recorder Offset (`recorder_offset_s`) | Offset Anchor Method | Heard Passes ($n$) | Mean Offset (s) | Median Offset (s) | Within-Site SD (s) | Reconciled with T4 `labels.csv`? |
|---|---|---:|---|---:|---:|---:|---:|---|
| `ESID_0175` | TX | $-10.9\text{ s}$ | `close_passes` ($n=1$) | 1 | $-6.1$ | $-6.1$ | — | (No T4 spectrogram row) |
| `ESID_0231` | TX | $0.0\text{ s}$ | `default_0s` | 1 | $-17.3$ | $-17.3$ | — | (No T4 spectrogram row) |
| `ESID_0281` | TX | $-0.8\text{ s}$ | `close_passes` ($n=1$) | 5 | $-0.2$ | $-0.8$ | $6.8$ | Rejects $+74.2\text{ s}$ 8 km jet coincidence |
| `ESID_0377` | TX | **$+47.9\text{ s}$** | `close_passes` ($n=2$) | 3 | $+45.6$ | **$+51.7$** | $11.7$ | **Exact match (`+51.7 s` on `a519b3` DA40)** |
| `ESID_0426` | TX | **$+54.1\text{ s}$** | `prop_consensus` ($n=3$) | 6 | $+52.8$ | **$+55.1$** | $10.1$ | Recovers 5 drifted props + 1 jet around $+54\text{ s}$ |
| `ESID_0755` | OH | $+0.2\text{ s}$ | `close_passes` ($n=9$) | 9 | $+0.6$ | $+1.2$ | $3.0$ | (T4 had 0 spectrogram rows) |
| `ESID_0756` | OH | $-1.3\text{ s}$ | `close_passes` ($n=1$) | 13 | $+0.5$ | $-0.2$ | $10.6$ | **Exact match (`-24.1 s` on `a3ca22`)** |
| `ESID_0757` | OH | $+3.0\text{ s}$ | `close_passes` ($n=4$) | 11 | $+2.9$ | $+3.1$ | $6.1$ | (T4 had 0 spectrogram rows) |
| `ESID_0762` | OH | $0.0\text{ s}$ | `default_0s` | 2 | $+12.9$ | $+12.9$ | $1.3$ | (No T4 spectrogram row) |
| `ESID_0786` | OH | $+2.0\text{ s}$ | `close_passes` ($n=1$) | 1 | $+2.0$ | **$+2.0$** | — | **Exact match (`+2.0 s` on `a5ac16`)** |
| `ESID_0910` | MA | $0.0\text{ s}$ | `close_passes` ($n=1$) | 1 | $0.0$ | **$0.0$** | — | **Exact match (`0.0 s` on `a4023d`)** |
| `ESID_0912` | MA | $+0.5\text{ s}$ | `close_passes` ($n=5$) | 11 | $+1.8$ | **$+0.5$** | $10.6$ | **Exact match (`+0.5, +0.5, +14.0 s`)** |
| `ESID_0917` | NY | $-3.1\text{ s}$ | `close_passes` ($n=1$) | 2 | $-3.1$ | **$-3.1$** | $0.0$ | **Exact match (`-3.1 s` on `ac6f64`)** |
| `ESID_0921` | IL | $-2.5\text{ s}$ | `close_passes` ($n=2$) | 3 | $-9.7$ | $-2.1$ | $13.7$ | (No T4 spectrogram row) |

- **Recorder Drift vs. Per-Pass Jitter:**
  - **12 of the 14 sites** have clocks within **$-10.9\text{ s}$ to $+3.0\text{ s}$** of UTC (10 of them within $\pm 3.1\text{ s}$).
  - **2 of the 14 sites (`ESID_0377` at $+47.9\text{ s}$, median $+51.7\text{ s}$; and `ESID_0426` at $+54.1\text{ s}$, median $+55.1\text{ s}$)** exhibit a consistent **$\approx +50\text{ to }+55\text{ s}$ recorder clock offset** (AudioMoth RTC set to the minute or drifted by ~1 minute).
  - Across all 69 heard passes, every pass lies within **$\pm 23.0\text{ s}$** of its recorder's clock offset, with a within-site robust dispersion (MAD $\times 1.4826$) of **$6.87\text{ s}$** (driven by wind advection, curved flight paths, and shallow CPA geometry on $4\text{–}8\text{ km}$ passes).

---

## 6. Fundamental Blade-Pass Frequency ($f_0$) vs. `earshot/adsb.py` Table

After normalizing harmonic ridges ($k \cdot f_0$ for $k \in \{1, 2, 3, 4\}$) to fundamental $f_0$:
- Across the **$25$ heard passes** whose ICAO type is listed in `_BPF` (`BE20`, `BE30`, `BE9L`, `C152`, `C172`, `C182`, `C30J`, `C72R`, `DA40`, `M20P`, `P28A`, `P28B`, `SR20`, `SR22`), **$24 / 25$ ($96.0\%$)** fall within $\pm 15\%$ of the `blade_pass_range(type)` interval in `earshot/adsb.py`.
- Common types not yet in `_BPF` (`BE33` Bonanza at $116.0\text{–}122.2\text{ Hz}$, `C170` at $81.5\text{ Hz}$, `PA22` at $71.5\text{ Hz}$, `PA24` at $105.6\text{ Hz}$, `P32R` at $111.8\text{ Hz}$, `RV4` at $76.9\text{–}77.0\text{ Hz}$, `RV7` at $167.3\text{ Hz}$, `RV10` at $113.7\text{ Hz}$, `AEST` at $117.0\text{ Hz}$, `SW4` at $103.4\text{ Hz}$) are good candidates to add to `_BPF`.

---

## 7. What Could Bias These Results

1. **Automated ADS-B-Guided Ridge Matching (Not Human Listening or Blind `flight_z`):**
   - Even with the two-pass per-recorder offset method (`recorder_offset_s ± 25 s`) and null-shift controls ($\text{offset} \pm 110\text{ s}$), the detector searches around the known ADS-B pass time and has not been audited by a human listener. Measuring `flight_z > 4` directly at the true site (with each site's `recorder_offset_s` applied) is the recommended next step to align `p_heard` directly with `full_score`.
2. **Geographic / Eclipse-Day Concentration:**
   - Five of the 14 sites are in the Cleveland/Akron metro (`ESID_0755–0786`) and five are in Texas (`ESID_0175–0426`), recorded on eclipse day (8 April 2024). Site-cluster bootstrapping widens the CIs appropriately to reflect site-level clustering.
