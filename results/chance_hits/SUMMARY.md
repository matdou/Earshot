# T8: Chance-Hit Independence & False-Match Dispersion at Wrong Candidates (Post Per-Piece Baseline Fix)

> **Verification & Provenance Statement:**
> - **Scoring provenance:** All candidate evaluations in this study were generated **automatically** by calling `full_score` from [`scripts/tbd_search.py`](../../scripts/tbd_search.py) (`Z_FOUND = 4.0`, with formation collapsing `mark_formations` and the per-piece spatial baseline fix `key = (seg.hex, float(seg.t[0]))` from commit `5a69dc0` enabled) on the 10 synthetic E5 benchmark recordings (`results/e5c/case000`–`case009`). **No human listening** was performed or required for this task, as $p_{\text{chance}}$ and within-candidate independence are statistical properties of our automated tonal matcher on wrong `(place, start)` hypotheses.
> - **Committed artifacts:** Every post-fix figure in this summary is computed directly from [`results/chance_hits/candidates.csv`](candidates.csv) ($2{,}000$ rows), [`results/chance_hits/recordings.csv`](recordings.csv) ($10$ rows), [`results/chance_hits/k_distribution.csv`](k_distribution.csv) ($6$ rows), [`results/chance_hits/track_type_breakdown.csv`](track_type_breakdown.csv) ($3$ rows), [`results/chance_hits/repeat_aircraft.csv`](repeat_aircraft.csv) ($13$ rows), and [`results/chance_hits/summary.json`](summary.json), and is verified automatically by [`tests/test_chance_hits.py`](../../tests/test_chance_hits.py).

---

## 1. Executive Summary (Before vs. After Commit `5a69dc0`)

Our candidate p-value in `scripts/tbd_search.py` treats the $n$ close propeller flybys tested at a wrong `(place, start)` hypothesis as independent Bernoulli trials:

$$P(K \ge k \mid n) = \sum_{j=k}^{n} \binom{n}{j} p_{\text{chance}}^j (1 - p_{\text{chance}})^{n-j}$$

Testing the **exact same $2{,}000$ random wrong `(place, start)` candidates** ($200$ per recording across all $10$ synthetic E5 cases, each displaced by $\ge 5\text{ km}$ in space and $\ge 5\text{ min}$ in start time from the truth) **before (`dc7568c`) and after (`5a69dc0`) the per-piece spatial baseline fix** proves that the overdispersion and multi-hit false matches found in our initial T8 run were caused almost entirely by the per-hex baseline bug:

| Metric across $2{,}000$ Wrong Candidates | Before Fix (`dc7568c`, per-hex baseline) | After Fix (`5a69dc0`, per-piece baseline) | Change |
| :--- | :---: | :---: | :---: |
| **Total flight tests ($\sum n_i$)** | `10,703` | **`11,252`** | $+549$ (no longer poisoned by `NaN` from earlier piece) |
| **Total chance hits ($\sum k_i, z > 4$)** | `331` | **`13`** | **$-96.1\%$** ($26.7\times$ reduction in rate) |
| **Pooled per-flight chance rate ($\hat{p}_{\text{pool}}$)** | `0.03093` ($3.09\%$) | **`0.00116`** ($0.12\%$, CI `[0.00035, 0.00211]`) | $-2.98\text{ pp}$ |
| **Median recording rate ($\hat{p}_{\text{med}}$)** | `0.02121` ($2.12\%$) | **`0.00081`** ($0.08\%$, IQR `[0.0, 0.00182]`) | $-2.04\text{ pp}$ |
| **Max recording rate ($\hat{p}_{\text{max}}$)** | `0.05600` (Phoenix) | **`0.00337`** (Los Angeles) | $-5.26\text{ pp}$ |
| **Candidates with $k \ge 2$ hits** | `48` ($33.31$ expected) | **`0`** ($0.08$ expected) | **$-100\%$** |
| **Candidates with $k \ge 3$ hits** | `15` ($4.66$ expected, max $k=7$) | **`0`** ($0.0$ expected, max $k=1$) | **$-100\%$** |
| **Beta-Binomial intra-candidate $\hat{\rho}$** | `0.02424` ($\text{LR} = 29.82, p = 2.4 \times 10^{-8}$) | **`0.0`** ($\text{LR} = 0.0, p = 1.0$, CI `[0.0, 0.01883]`) | **Overdispersion eliminated** |
| **Binomial GoF $\chi^2$ (pooled $p$)** | `39.06` ($p = 3.3 \times 10^{-9}$) | **`0.08`** ($p = 0.96209$) | **Matches Binomial** |
| **Binomial GoF $\chi^2$ (recording $p_r$)** | `8.09` ($p = 0.01751$) | **`0.2`** ($p = 0.90315$) | **Matches Binomial** |
| **Distinct aircraft with $\ge 1$ wrong hit** | `189` ($331$ hits, max `8` hits/aircraft) | **`13`** ($13$ hits, max **`1`** hit/aircraft) | **Zero repeat aircraft** |

### Three Key Takeaways After the Fix
1. **Why the per-hex baseline bug inflated random-place chance hits by $26.7\times$ ($331 \to 13$):** `flight_z` measures **spatial contrast** — the brightness along a segment's Doppler curve at candidate `O` minus the mean brightness of the same segment at 8 ring points $1.5\text{ km}$ away during the **same time window**. Before `5a69dc0`, when an aircraft had multiple track pieces (e.g. $17\text{–}25$ pieces for a circling trainer or regional patrol aircraft), Piece $m$ at time $t_m$ was compared against Piece $1$'s spatial baseline from time $t_1$. Whenever Piece $1$ occurred during a quiet portion of the recording and Piece $m$ overlapped a loud true flyby in the recording, $b(O, t_m) - \text{base}(O, t_1)$ produced a large positive $z$-score ($z = 5\text{–}22.5$) at every candidate `O` near Piece $m$, turning a spatial contrast test into a temporal loudness difference. Comparing each piece against its own 8 ring points at time $t_m$ cancels out background loudness at $t_m$, reducing random-candidate hits from $331$ to $13$.
2. **At random wrong candidates, residual chance hits are now rare ($\hat{p}_{\text{pool}} = 0.00116$, $< 0.35\%$ in every recording) and completely independent ($\hat{\rho} = 0.0$, max $k = 1$):** Across all $2{,}000$ wrong candidates ($11{,}252$ flight tests), $1{,}987$ candidates have $k = 0$ hits ($1987.08$ expected under pooled Binomial, $1987.19$ under recording-specific Binomial), $13$ candidates have $k = 1$ hit ($12.85$ and $12.62$ expected), and **$0$ candidates have $k \ge 2$ hits** ($0.08$ and $0.19$ expected). Note that `P_CHANCE = 0.019` ($1.9\%$) in `scripts/tbd_search.py` is calibrated for **shortlisted/refined wrong winners** (which specifically select grid points where coincidences align), whereas at random wrong places the true per-flight false-match rate is $\mathbf{0.12\%}$ (`< 0.5%`, exactly as noted in `scripts/tbd_search.py` line 411).
3. **Zero aircraft repeat across the $2{,}000$ random candidates:** All $13$ remaining wrong hits come from $13$ distinct aircraft ($\text{mean hits per aircraft} = \mathbf{1.0}$, $\text{max} = \mathbf{1}$): $9$ `straight` tracks, $3$ `circling` tracks, and $1$ `duplicate_id` (`~29be19`) track.

---

## 2. Per-Recording Chance Hit Rates ($p_r$) After the Fix (`results/chance_hits/recordings.csv`)

| Case | Region | Prop Segs | Distinct Hexes | Candidates | Flight Tests ($\sum n_i$) | Chance Hits ($\sum k_i$) | $\hat{p}_r$ (Post-Fix) | Pre-Fix Hits / $\hat{p}_r$ | Mean $n_i$ | Mean $k_i$ | Max $k_i$ | $\text{Obs Var}(k)$ | $\text{Binom Var}(k)$ | Var Ratio | Pearson $\hat{\phi}_r$ | Beta-Binom $\hat{\rho}_r$ | $\text{LR}_{\text{BB}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `case000_centre_island_ny` | `centre_island_ny` | 562 | 169 | 200 | 1395 | **0** | **0.0** | 52 (`0.04137`) | 6.97 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| `case001_los_angeles` | `los_angeles` | 798 | 345 | 200 | 2077 | **7** | **0.00337** | 91 (`0.04596`) | 10.38 | 0.035 | 1 | 0.0339 | 0.0355 | 0.956 | 1.096 | 0.0 | 0.0 |
| `case002_dallas` | `dallas` | 515 | 183 | 200 | 1538 | **0** | **0.0** | 26 (`0.01764`) | 7.69 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| `case003_atlanta` | `atlanta` | 244 | 114 | 200 | 857 | **0** | **0.0** | 16 (`0.01956`) | 4.29 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| `case004_chicago` | `chicago` | 194 | 88 | 200 | 475 | **1** | **0.00211** | 3 (`0.00642`) | 2.38 | 0.005 | 1 | 0.005 | 0.005 | 0.997 | 0.317 | 0.0 | 0.0 |
| `case005_denver` | `denver` | 224 | 125 | 200 | 956 | **1** | **0.00105** | 10 (`0.01079`) | 4.78 | 0.005 | 1 | 0.005 | 0.005 | 0.995 | 1.498 | 0.03823 | 0.056 |
| `case006_phoenix` | `phoenix` | 703 | 315 | 200 | 1723 | **1** | **0.00058** | 92 (`0.05600`) | 8.62 | 0.005 | 1 | 0.005 | 0.005 | 0.998 | 1.728 | 0.02958 | 0.052 |
| `case007_seattle` | `seattle` | 526 | 230 | 200 | 1541 | **2** | **0.0013** | 25 (`0.01664`) | 7.71 | 0.01 | 1 | 0.0099 | 0.01 | 0.993 | 0.708 | 0.0 | 0.0 |
| `case008_wichita_ks` | `wichita_ks` | 168 | 54 | 200 | 503 | **1** | **0.00199** | 12 (`0.02609`) | 2.52 | 0.005 | 1 | 0.005 | 0.005 | 0.999 | 0.714 | 0.0 | 0.0 |
| `case009_ames_ia` | `ames_ia` | 74 | 32 | 200 | 187 | **0** | **0.0** | 4 (`0.02286`) | 0.94 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| **Total / Pooled** | **10 regions** | **4008** | **1655** | **2000** | **11252** | **13** | **0.00116** | **331 (`0.03093`)** | **5.63** | **0.0065** | **1** | — | — | — | **0.839** | **0.0** | **0.0** |

### Spread of Post-Fix $\hat{p}_r$ Across Recordings (`results/chance_hits/summary.json`)
- **Reference value (`P_CHANCE`):** `0.019` ($1.90\%$, measured on shortlisted wrong winners rather than random places)
- **Recording-level median:** `0.00081` ($0.081\%$), IQR **`[0.0, 0.00182]`** (`[0.00000, 0.00182]`)
- **Recording-level range:** `0.0` (`0.00000` on NY, Dallas, Atlanta, Ames) to `0.00337` ($0.337\%$ on Los Angeles), SD `0.00116`
- **Pooled rate ($\sum k / \sum n$):** `0.00116` ($0.116\%$), 95% recording-bootstrap CI **`[0.00035, 0.00211]`**

---

## 3. Within-Candidate Independence: Binomial vs. Beta-Binomial (`results/chance_hits/k_distribution.csv`)

| Hits at Wrong Candidate ($k$) | Observed Candidates (Post-Fix) | Expected: Pooled Binomial ($p = 0.00116$) | Expected: Recording-Specific Binomial ($p_r$) | Observed (Pre-Fix `dc7568c`) |
| :---: | :---: | :---: | :---: | :---: |
| `0` | **1987** | 1987.08 | 1987.19 | 1752 |
| `1` | **13** | 12.85 | 12.62 | 192 |
| `2` | **0** | 0.08 | 0.19 | 41 |
| `3` | **0** | 0.0 | 0.0 | 8 |
| `4` | **0** | 0.0 | 0.0 | 4 |
| `>=5` | **0** | 0.0 | 0.0 | 3 (`2` at $k=5$, `1` at $k=7$) |

### Goodness-of-Fit & Dispersion Statistics
- **Pooled Pearson dispersion ($\hat{\phi}_{\text{pool}}$):** `0.839` (95% recording-bootstrap CI **`[0.595, 1.304]`**); within-recording Pearson dispersion: `1.035`.
- **Pooled Beta-Binomial MLE:** $\hat{\rho} = \mathbf{0.0}$ (95% recording-bootstrap CI **`[0.0, 0.01883]`**), likelihood-ratio statistic $\text{LR} = \mathbf{0.0}$ ($p = \mathbf{1.0}$).
- **Chi-square Goodness-of-Fit:**
  - Against **Pooled Binomial** ($p = 0.00116$): $\chi^2 = \mathbf{0.08}$ ($p = \mathbf{0.96209}$).
  - Against **Recording-Specific Binomial** ($p_r$): $\chi^2 = \mathbf{0.2}$ ($p = \mathbf{0.90315}$).
- **What happened to the 15 former $k \ge 3$ candidates from before the fix?** Every single one of the 15 candidates that had $k \ge 3$ hits before `5a69dc0` (2 in NY with $k=3,4$; 3 in LA with $k=3$; 10 in Phoenix with $k=3..7$) now has **`k_found = 0`** after `5a69dc0`.

---

## 4. Breakdown of Remaining Matched Aircraft (`results/chance_hits/track_type_breakdown.csv` & `repeat_aircraft.csv`)

Across all $2{,}000$ wrong candidates after the per-piece baseline fix, **$13$ distinct `(case, hex)` aircraft** produced the **$13$ total chance hits**, with **zero aircraft scoring more than once**:

| Track Type | Classification Rule | Distinct Aircraft | Total Wrong Hits | Share of Hits | Mean Hits / Aircraft | Max Hits (Single Aircraft) | Pre-Fix Hits (`dc7568c`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `straight` | $\text{straightness} \ge 0.60$, standard ICAO hex | **9** | **9** | **69.2%** | **1.00** (`1.0`) | **1** | 122 (max 8) |
| `circling` | $\text{straightness} < 0.60$ (training pattern, orbit, loiter) | **3** | **3** | **23.1%** | **1.00** (`1.0`) | **1** | 181 (max 8) |
| `duplicate_id` | Hex starts with `~` (TIS-B / anonymous radar track) | **1** | **1** | **7.7%** | **1.00** (`1.0`) | **1** | 27 (max 4) |
| **Total** | All matched aircraft across $2{,}000$ wrong candidates | **13** | **13** | **100.0%** | **1.00** | **1** | **331** (189 aircraft) |

### All 13 Aircraft Scoring a Single Chance Hit Across $2{,}000$ Candidates (`results/chance_hits/repeat_aircraft.csv`)

| Rank | Case | Hex | Type | Track Type | Segs | Straightness | Duration (s) | Candidates Tested | Candidates Found (Hits) | Hit Rate When Tested | Max $z$ | Mean $z$ |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `case001_los_angeles` | `~29be19` | — | `duplicate_id` | 1 | 0.982 | 27.0 | 1 | **1** | 1.0 | 4.0 | 4.0 |
| 2 | `case001_los_angeles` | `a385e3` | `AS50` | `circling` | 3 | 0.445 | 923.0 | 4 | **1** | 0.25 | 4.3 | 4.3 |
| 3 | `case001_los_angeles` | `a2cc9e` | `AS50` | `circling` | 27 | 0.171 | 6233.0 | 14 | **1** | 0.0714 | 4.1 | 4.1 |
| 4 | `case001_los_angeles` | `a68224` | `C172` | `straight` | 4 | 0.93 | 1028.0 | 16 | **1** | 0.0625 | 4.8 | 4.8 |
| 5 | `case007_seattle` | `a9175a` | `C207` | `straight` | 1 | 0.987 | 1180.0 | 17 | **1** | 0.0588 | 4.6 | 4.6 |
| 6 | `case006_phoenix` | `a7f589` | `C82S` | `straight` | 1 | 0.783 | 920.0 | 18 | **1** | 0.0556 | 4.4 | 4.4 |
| 7 | `case005_denver` | `abbb00` | `AS50` | `straight` | 2 | 0.889 | 1241.0 | 19 | **1** | 0.0526 | 7.7 | 7.7 |
| 8 | `case001_los_angeles` | `a784e8` | `BE58` | `straight` | 1 | 0.862 | 980.0 | 19 | **1** | 0.0526 | 4.2 | 4.2 |
| 9 | `case001_los_angeles` | `aa24e4` | `P28A` | `straight` | 1 | 0.829 | 1266.0 | 23 | **1** | 0.0435 | 5.6 | 5.6 |
| 10 | `case001_los_angeles` | `a1b30d` | `C172` | `circling` | 2 | 0.234 | 3255.0 | 25 | **1** | 0.04 | 4.1 | 4.1 |
| 11 | `case004_chicago` | `ab21a6` | `R44` | `straight` | 3 | 0.641 | 3659.0 | 30 | **1** | 0.0333 | 4.3 | 4.3 |
| 12 | `case008_wichita_ks` | `a880ed` | `C172` | `straight` | 14 | 0.721 | 1992.0 | 33 | **1** | 0.0303 | 4.5 | 4.5 |
| 13 | `case007_seattle` | `a66e8e` | `C172` | `straight` | 2 | 0.719 | 3739.0 | 65 | **1** | 0.0154 | 4.4 | 4.4 |

---

## 5. Diagnostic Figure

See [`results/chance_hits/chance_hits.png`](chance_hits.png) for the three-panel post-fix summary:
- **Panel A:** Observed vs. Pooled Binomial ($p = 0.0012$) and Recording-Specific Binomial ($p_r$) candidate count distribution (`1987` at $k=0$, `13` at $k=1$, `0` at $k \ge 2$).
- **Panel B:** Per-recording false-match rate $\hat{p}_r$ with $95\%$ Wilson intervals against `P_CHANCE = 0.019` and $\hat{p}_{\text{pool}} = 0.0012$.
- **Panel C:** Breakdown of the $13$ post-fix wrong hits by track category (`straight` = $9$, `circling` = $3$, `duplicate_id` = $1$).
