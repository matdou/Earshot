# T8: Chance-Hit Independence & False-Match Dispersion at Wrong Candidates

> **Verification & Provenance Statement:**
> - **Scoring provenance:** All candidate evaluations in this study were generated **automatically** by calling `full_score` from [`scripts/tbd_search.py`](../../scripts/tbd_search.py) (`Z_FOUND = 4.0`, with formation collapsing `mark_formations` enabled) on the 10 synthetic E5 benchmark recordings (`data/synthetic_e5/case000`–`case009`). **No human listening** was performed or required for this task, as $p_{\text{chance}}$ and within-candidate independence are properties of our automated tonal matcher on wrong `(place, start)` hypotheses.
> - **Committed artifacts:** Every figure in this summary is computed directly from [`results/chance_hits/candidates.csv`](candidates.csv) ($2{,}000$ rows), [`results/chance_hits/recordings.csv`](recordings.csv) ($10$ rows), [`results/chance_hits/k_distribution.csv`](k_distribution.csv) ($8$ rows), [`results/chance_hits/track_type_breakdown.csv`](track_type_breakdown.csv) ($4$ rows), [`results/chance_hits/repeat_aircraft.csv`](repeat_aircraft.csv) ($189$ rows), and [`results/chance_hits/summary.json`](summary.json), and is verified automatically by [`tests/test_chance_hits.py`](../../tests/test_chance_hits.py).

---

## 1. Executive Summary

Our candidate p-value in `scripts/tbd_search.py` treats the $n$ close propeller flybys tested at a wrong `(place, start)` hypothesis as independent Bernoulli trials with constant per-flight false-match probability `P_CHANCE = 0.019` ($1.90\%$, measured on Oyster Bay):

$$P(K \ge k \mid n) = \sum_{j=k}^{n} \binom{n}{j} p_{\text{chance}}^j (1 - p_{\text{chance}})^{n-j}$$

Testing **$2{,}000$ random wrong `(place, start)` candidates** ($200$ per recording across all $10$ synthetic E5 cases, each displaced by $\ge 5\text{ km}$ in space and $\ge 5\text{ min}$ in start time from the truth) across **$10{,}703$ flight tests** and **$331$ chance hits ($z > 4$)** yields three core findings:

1. **Median recording rate matches `P_CHANCE = 0.019`, but busy metro recordings have $2\text{–}3\times$ higher $p$:** Across the 10 recordings, the median per-flight chance hit rate is **$\hat{p}_{\text{med}} = 0.02121$ ($2.12\%$)** with IQR **$[0.01689, 0.03755]$**, range **$[0.00642, 0.05600]$**, and SD **$0.01618$**. Thus `P_CHANCE = 0.019` sits right at the median recording (`case003_atlanta` is $0.01956$, `case002_dallas` is $0.01764$, `case007_seattle` is $0.01664$). However, three recordings with dense continuous prop/helicopter tonal backgrounds — **Phoenix ($0.05600$)**, **Los Angeles ($0.04596$)**, and **Centre Island NY ($0.04137$)** — pull the pooled per-flight rate up to **$\hat{p}_{\text{pool}} = 0.03093$ ($3.09\%$)** (95% recording-bootstrap CI **`[0.01856, 0.04251]`**).
2. **Upper-tail clustering rejects Binomial independence at $k \ge 3$:** Across all $2{,}000$ candidates, **15 wrong candidates achieve $k \ge 3$ hits** ($8$ at $k=3$, $4$ at $k=4$, $2$ at $k=5$, and $1$ at $k=7$), compared with **$4.66$ expected** under pooled $\text{Binomial}(n_i, 0.03093)$ ($\chi^2 = \mathbf{39.06}$, $p = 3.3 \times 10^{-9}$) and **$9.37$ expected** even after plugging in each recording's own $\hat{p}_r$ ($\chi^2 = \mathbf{8.09}$, $p = \mathbf{0.01751}$). Fitting a pooled Beta-Binomial model yields a statistically significant intra-candidate correlation **$\hat{\rho} = 0.02424$** (95% recording-bootstrap CI **`[0.00529, 0.04501]`**, likelihood-ratio statistic $\text{LR} = \mathbf{29.82}$, $p = 2.4 \times 10^{-8}$), driven primarily by `case006_phoenix` ($\text{Var}(k)/\text{Var}_{\text{Binom}}(k) = \mathbf{1.963}$, $\hat{\rho} = \mathbf{0.0388}$, $\text{LR} = \mathbf{11.997}$, max $k = 7$).
3. **Why the unweighted Pearson dispersion looks $< 1$ ($\hat{\phi} = 0.914$):** The unweighted average of $(k_i - n_i \hat{p})^2 / [n_i \hat{p}(1-\hat{p})]$ across the $1{,}828$ candidates with $n_i \ge 1$ is **$0.914$** (95% CI **`[0.779, 1.075]`**, and **$0.952$** using recording-specific $\hat{p}_r$) because low-$n_i$ candidates with $k_i = 0$ contribute $\approx n_i \hat{p} \ll 1$, whereas the overdispersion is concentrated in high-$n_i$ metro candidates where multiple segments tested against a ridge-rich audio window succeed together.
4. **Repeat-aircraft hits across candidates are led by circling trainers ($54.7\%$) and long-duration straight/multi-pass tracks ($36.9\%$):** After `mark_formations` collapses genuine wingman pairs (`formation` accounts for only **$1$ hit, $0.3\%$**), the $331$ wrong hits come from **$189$ distinct `(case, hex)` aircraft**: **`circling`** tracks ($\text{straightness} < 0.60$: $101$ aircraft, **$181$ hits**, mean **$1.79$ hits/aircraft**, max **$8$**), **`straight`** tracks ($\text{straightness} \ge 0.60$: $74$ aircraft, **$122$ hits**, mean **$1.65$ hits/aircraft**, max **$8$** on aircraft remaining in the box across $17\text{–}25$ segments), and **`duplicate_id`** (`~` TIS-B anonymous hexes: $13$ aircraft, **$27$ hits**, highest mean repeat rate **$2.08$ hits/aircraft**, max **$4$**).

---

## 2. Per-Recording Chance Hit Rates ($p_r$) vs. `P_CHANCE = 0.019`

For each of the 10 synthetic E5 cases, [`scripts/chance_hits.py`](../../scripts/chance_hits.py) pre-filtered all piston/turboprop track segments with `mark_formations` applied, sampled $200$ random `(lat, lon, t0)` candidates Inside the region's traffic bounding box with $\text{dist}(\text{true}) \ge 5.0\text{ km}$ and $|t_0 - t_{\text{true}}| \ge 300\text{ s}$, and called `full_score` to record `(n_tested, k_found)` and the list of matched hex IDs.

| Case | Region | Prop Segs | Distinct Hexes | Candidates | Flight Tests ($\sum n_i$) | Chance Hits ($\sum k_i$) | $\hat{p}_r = \sum k_i / \sum n_i$ | Mean $n_i$ | Mean $k_i$ | Max $k_i$ | $\text{Obs Var}(k)$ | $\text{Binom Var}(k)$ | Var Ratio | Pearson $\hat{\phi}_r$ | Beta-Binom $\hat{\rho}_r$ | $\text{LR}_{\text{BB}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `case000_centre_island_ny` | `centre_island_ny` | 562 | 169 | 200 | 1257 | 52 | **0.04137** (4.14%) | 6.29 | 0.26 | 4 | 0.3642 | 0.2855 | **1.276** | 0.728 | 0.00704 | 0.376 |
| `case001_los_angeles` | `los_angeles` | 798 | 345 | 200 | 1980 | 91 | **0.04596** (4.60%) | 9.9 | 0.455 | 3 | 0.4703 | 0.5372 | 0.876 | 1.019 | 0.0 | 0.0 |
| `case002_dallas` | `dallas` | 515 | 183 | 200 | 1474 | 26 | **0.01764** (1.76%) | 7.37 | 0.13 | 2 | 0.1438 | 0.1366 | 1.053 | 1.229 | 0.01698 | 1.031 |
| `case003_atlanta` | `atlanta` | 244 | 114 | 200 | 818 | 16 | **0.01956** (1.96%) | 4.09 | 0.08 | 2 | 0.0941 | 0.0838 | 1.123 | 1.228 | 0.02321 | 0.775 |
| `case004_chicago` | `chicago` | 194 | 88 | 200 | 467 | 3 | **0.00642** (0.64%) | 2.33 | 0.015 | 1 | 0.0148 | 0.0151 | 0.982 | 0.48 | 0.0 | 0.0 |
| `case005_denver` | `denver` | 224 | 125 | 200 | 927 | 10 | **0.01079** (1.08%) | 4.63 | 0.05 | 2 | 0.0578 | 0.0525 | 1.101 | 0.634 | 0.00538 | 0.129 |
| `case006_phoenix` | `phoenix` | 703 | 315 | 200 | 1643 | 92 | **0.056** (5.60%) | 8.21 | 0.46 | 7 | 1.0637 | 0.5419 | **1.963** | 1.036 | **0.0388** | **11.997** |
| `case007_seattle` | `seattle` | 526 | 230 | 200 | 1502 | 25 | **0.01664** (1.66%) | 7.51 | 0.125 | 2 | 0.1401 | 0.1282 | 1.092 | 1.051 | 0.0123 | 0.692 |
| `case008_wichita_ks` | `wichita_ks` | 168 | 54 | 200 | 460 | 12 | **0.02609** (2.61%) | 2.3 | 0.06 | 2 | 0.0667 | 0.0606 | 1.101 | 0.738 | 0.01813 | 0.221 |
| `case009_ames_ia` | `ames_ia` | 74 | 32 | 200 | 175 | 4 | **0.02286** (2.29%) | 0.88 | 0.02 | 1 | 0.0197 | 0.0202 | 0.974 | 1.437 | 0.16427 | 0.105 |
| **Total / Pooled** | **10 regions** | **4008** | **1655** | **2000** | **10703** | **331** | **0.03093** (3.09%) | **5.35** | **0.1655** | **7** | — | — | — | **0.914** | **0.02424** | **29.82** |

### Spread of $\hat{p}_r$ Across Recordings
- **Reference value (`P_CHANCE`):** `0.019` ($1.90\%$)
- **Recording-level median:** `0.02121` ($2.12\%$), IQR **`[0.01689, 0.03755]`**
- **Recording-level range:** `0.00642` (`case004_chicago`) to `0.056` (`case006_phoenix`), SD `0.01618`
- **Pooled rate ($\sum k / \sum n$):** `0.03093` ($3.09\%$), 95% recording-bootstrap CI **`[0.01856, 0.04251]`**

**Why $p_r$ varies $8.7\times$ across recordings:** `full_score` matches predicted Doppler curves against spectrogram ridges extracted from the recording. When a recording contains rich, continuous multi-harmonic prop ridges from true flybys (`phoenix`, `los_angeles`, `centre_island_ny`), any wrong candidate whose predicted $f_0(t)$ trajectory crosses that ridge-dense band has a $4.1\%\text{–}5.6\%$ chance of scoring $z > 4$. Conversely, in sparser recordings (`chicago` at $0.64\%$, `denver` at $1.08\%$), wrong candidates rarely cross strong tonal ridges.

---

## 3. Within-Candidate Independence: Binomial vs. Beta-Binomial

Given the number of tested flights $n_i$ at each wrong candidate $i \in \{1, \dots, 2000\}$, we compare the observed distribution of $k_i$ against:
1. **Pooled Binomial:** $K_i \sim \text{Binomial}(n_i, \hat{p}_{\text{pool}} = 0.03093)$, summed over all $2{,}000$ empirical $n_i$ values.
2. **Recording-Specific Binomial:** $K_i \sim \text{Binomial}(n_i, \hat{p}_{r(i)})$, allowing each recording its own false-match rate $\hat{p}_r$ while still assuming conditional independence within a candidate.

| Hits at Wrong Candidate ($k$) | Observed Candidates | Expected: Pooled Binomial ($p = 0.03093$) | Expected: Recording-Specific Binomial ($p_r$) | Ratio (Obs / Pooled Binom) | Ratio (Obs / Rec Binom) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | **1752** | 1712.2 | 1728.78 | $1.02\times$ | $1.01\times$ |
| `1` | **192** | 249.83 | 222.88 | $0.77\times$ | $0.86\times$ |
| `2` | **41** | 33.31 | 38.98 | $1.23\times$ | $1.05\times$ |
| `3` | **8** | 4.14 | 7.62 | $1.93\times$ | $1.05\times$ |
| `4` | **4** | 0.47 | 1.45 | $8.51\times$ | $2.76\times$ |
| `5` | **2** | 0.05 | 0.25 | $40.0\times$ | $8.00\times$ |
| `6` | **0** | 0.0 | 0.04 | — | — |
| `>=7` | **1** | 0.0 | 0.01 | $>100\times$ | $100\times$ |
| **Upper Tail ($k \ge 3$)** | **15** | **4.66** | **9.37** | **$3.22\times$** | **$1.60\times$** |
| **Extreme Tail ($k \ge 4$)** | **7** | **0.52** | **1.75** | **$13.5\times$** | **$4.00\times$** |

### Goodness-of-Fit & Beta-Binomial Overdispersion Tests
- **Chi-square GoF ($k = 0, 1, 2, \ge 3$):**
  - Against **Pooled Binomial** ($p = 0.03093$): $\chi^2 = \mathbf{39.06}$ ($\text{df} = 2$, $p = 3.3 \times 10^{-9}$).
  - Against **Recording-Specific Binomial** ($p_r$): $\chi^2 = \mathbf{8.09}$ ($\text{df} = 2$, $p = \mathbf{0.01751}$).
- **Beta-Binomial MLE:**
  - Pooled intra-candidate correlation: **$\hat{\rho} = 0.02424$** (95% recording-bootstrap CI **`[0.00529, 0.04501]`**), likelihood-ratio statistic **$\text{LR} = 29.82$** ($p = 2.4 \times 10^{-8}$).
  - About half of the pooled overdispersion comes from between-recording variation in $p_r$ (since busy recordings have both larger $n_i$ and larger $p_r$), and the remaining half comes from **within-recording clustering** in `case006_phoenix` ($\hat{\rho} = \mathbf{0.0388}$, $\text{LR} = \mathbf{11.997}$, $p = 0.00027$, where $\text{Obs Var}(k) = 1.0637$ vs. $\text{Binom Var}(k) = 0.5419$, ratio **$\mathbf{1.963}$**) and `case000_centre_island_ny` ($\text{Var ratio} = \mathbf{1.276}$).
  - Specifically, when a wrong candidate's 30-minute time window overlaps a dense cluster of acoustic ridges in the spectrogram, multiple aircraft passing the wrong place during those same minutes match the same acoustic ridge bundle simultaneously (for example, candidate `cand_idx=13` in `case006_phoenix` tests $n_i = 21$ flights and gets $k_i = 7$ hits).

---

## 4. Which Aircraft Score Repeatedly Across Wrong Candidates?

Across the $2{,}000$ wrong candidates, **$189$ distinct `(case, hex)` aircraft** produced the **$331$ total chance hits**. Grouping every matched aircraft by its track geometry and identifier type gives:

| Track Type | Classification Rule | Distinct Aircraft | Total Wrong Hits | Share of Hits | Mean Hits / Aircraft | Max Hits (Single Aircraft) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `circling` | $\text{straightness} < 0.60$ (training pattern, orbit, loiter) | **101** | **181** | **54.7%** | **1.79** (`1.792`) | **8** |
| `straight` | $\text{straightness} \ge 0.60$, standard ICAO hex | **74** | **122** | **36.9%** | **1.65** (`1.649`) | **8** |
| `duplicate_id` | Hex starts with `~` (TIS-B / anonymous radar track) | **13** | **27** | **8.2%** | **2.08** (`2.077`) | **4** |
| `formation` | `n_source_hexes > 1` (collapsed by `mark_formations`) | **1** | **1** | **0.3%** | **1.00** (`1.0`) | **1** |
| **Total** | All matched aircraft across $2{,}000$ wrong candidates | **189** | **331** | **100.0%** | **1.75** | **8** |

### Top 10 Repeat-Scoring Aircraft (`results/chance_hits/repeat_aircraft.csv`)

| Rank | Case | Hex | Type | Track Type | Segs | Straightness | Duration (s) | Candidates Tested | Candidates Found (Hits) | Hit Rate When Tested | Max $z$ | Mean $z$ |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `case006_phoenix` | `a4b19e` | `P28A` | `straight` | 17 | 0.62 | 2321.0 | 19 | **8** | 0.4211 | 13.7 | 10.34 |
| 2 | `case000_centre_island_ny` | `ad6cf9` | `P28A` | `circling` | 21 | 0.54 | 3027.0 | 21 | **8** | 0.381 | 9.1 | 6.76 |
| 3 | `case001_los_angeles` | `a9a759` | `B412` | `straight` | 23 | 0.745 | 3426.0 | 24 | **7** | 0.2917 | 22.5 | 12.94 |
| 4 | `case006_phoenix` | `aa80e4` | `C172` | `circling` | 6 | 0.42 | 2679.0 | 14 | **6** | 0.4286 | 12.8 | 9.6 |
| 5 | `case001_los_angeles` | `a6b8dc` | `H500` | `straight` | 25 | 0.873 | 2285.0 | 20 | **6** | 0.3 | 12.4 | 8.55 |
| 6 | `case006_phoenix` | `a85a87` | `P28A` | `straight` | 3 | 0.859 | 1999.0 | 19 | **5** | 0.2632 | 10.0 | 6.36 |
| 7 | `case006_phoenix` | `aa0a1a` | `P28A` | `circling` | 16 | 0.24 | 5383.0 | 23 | **5** | 0.2174 | 8.9 | 7.58 |
| 8 | `case000_centre_island_ny` | `abfb21` | `P28A` | `straight` | 14 | 0.715 | 2684.0 | 50 | **5** | 0.1 | 8.4 | 6.18 |
| 9 | `case006_phoenix` | `~26b43a` | — | `duplicate_id` | 2 | 0.102 | 559.0 | 9 | **4** | 0.4444 | 8.1 | 7.13 |
| 10 | `case006_phoenix` | `a2e58b` | `PA44` | `circling` | 7 | 0.462 | 3158.0 | 11 | **4** | 0.3636 | 6.8 | 6.33 |

### What Drives Repeated Hits?
1. **Circling / training aircraft (`circling`, $54.7\%$ of all wrong hits):** Flight-school trainers (`P28A`, `C172`, `PA44`, `C152`) flying touch-and-goes or practice-area orbits stay inside the regional bounding box for $40\text{–}90\text{ min}$ (`aa0a1a` for $5{,}383\text{ s}$, `a8b516` for $5{,}527\text{ s}$, `ad6cf9` for $3{,}027\text{ s}$ across $21$ segments). Because their tracks curve repeatedly, they produce gentle Doppler slopes that easily align with steady horizontal ridges at many different candidate places.
2. **Long-duration multi-segment regional flights (`straight`, $36.9\%$ of hits):** Even tracks with net segment straightness $\ge 0.60$ that score $5\text{–}8$ times (`a4b19e` P28A in Phoenix with $17$ segments over $2{,}321\text{ s}$; `a9a759` B412 and `a6b8dc` H500 helicopters in LA with $23\text{–}25$ segments over $2{,}285\text{–}3{,}426\text{ s}$) are long-endurance local flights or patrol helicopters traversing the metro basin, giving them $19\text{–}50$ candidate encounters.
3. **Anonymous TIS-B tracks (`duplicate_id`, $8.2\%$ of hits, $2.08$ hits/aircraft):** Tracks with `~` hex IDs (`~26b43a`, `~2752a9`, `~26b414`, `~2b9c45`, `~29bae2`) have the highest per-aircraft repeat rate ($2.08$) and lack ICAO type codes (`type` is `NaN`), so they default to generic prop harmonic windows.
4. **Formations are already solved (`formation`, $0.3\%$ of hits):** Because `mark_formations` collapses co-flying hexes before scoring, formation flights contribute only $1$ wrong hit across all $2{,}000$ candidates.

---

## 5. Diagnostic Figure

See [`results/chance_hits/chance_hits.png`](chance_hits.png) for the three-panel summary:
- **Panel A:** Observed vs. Pooled Binomial ($p = 0.0309$) and Recording-Specific Binomial ($p_r$) candidate count distribution on a log scale, highlighting the $k \ge 4$ tail excess ($7$ observed vs. $0.52$ pooled / $1.75$ recording-specific).
- **Panel B:** Per-recording false-match rate $\hat{p}_r$ with $95\%$ Wilson intervals against `P_CHANCE = 0.019` and $\hat{p}_{\text{pool}} = 0.0309$.
- **Panel C:** Breakdown of the $331$ wrong hits by track category (`circling`, `straight`, `duplicate_id`, `formation`).
