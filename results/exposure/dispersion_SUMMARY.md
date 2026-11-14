# T7 Summary: Are Close-Flyby Counts Poisson? (30-Minute CONUS Exposure Dispersion)

## 1. Question & Hypothesis

- **Question:** Are the counts of distinct propeller/rotor aircraft passing within $2.5\text{ km}$ slant range above ground level (AGL) of a $10\text{ km}$ CONUS grid cell in $30\text{-minute}$ daytime windows (`08:00–18:00` local) equidispersed Poisson ($\text{Var}(X) = \mu$), or are they overdispersed ($\text{Var}(X) = \mu + \alpha \mu^2$, Negative Binomial)? How much of the overdispersion is explained by hour-of-day vs. day-to-day variation, and how does overdispersion change the share of CONUS windows with $\ge 1$, $\ge 2$, and $\ge 4$ close prop flybys per $30\text{ min}$?
- **Hypothesis:** Because general-aviation traffic occurs in bursts (flight-training pattern circuits, morning weather windows, and day-to-day VFR weather shifts), 30-minute close-flyby counts are overdispersed relative to a constant-rate Poisson process ($D = \text{Var}/\text{Mean} > 1$, $\alpha > 0$). Allowing the mean to vary by hour of day or by day should absorb a large fraction of the apparent overdispersion, while residual within-hour burstiness remains above Poisson.

---

## 2. Sample (Included & Excluded Cells and Windows)

- **Counting fix (2026-11-14):** the counts were redone after a bug fix: the 5-degree latitude tiles of the counting overlapped by $0.05^\circ$ and were added, so aircraft near $29.5^\circ$, $34.5^\circ$, $39.5^\circ$ and $44.5^\circ$N were counted twice. Points now go to a tile by their cell's row. The terrain grid was rebuilt from the current OurAirports file (the cached one was gone), which changes the counts of $48$ of the previous $200$ cells, mostly by $1\text{–}3\%$ (the fix itself roughly halves the $5$ cells at the tile edges, e.g. $17.6 \to 8.8$ per $30\text{ min}$ near Denver, $39.53^\circ$N). The eligible pool changed, so the $200$ cells below are a new draw with the same seed.

- **Grid & Altitude Definition:**
  - Uses the exact T6 $10\text{ km}$ CONUS grid ($278 \times 505 = 140{,}390$ grid points; $87{,}459$ CONUS airspace cells across the 3-day union) with **height above ground level (AGL)** computed by subtracting the $10\text{ km}$ CONUS terrain elevation grid (`data/exposure/conus_10km_elev_m.npy`) from barometric altitude (`alt_baro_ft * 0.3048`).
- **Three Full CONUS Days & Daytime Window Pool:**
  - Days: `2025-07-15` (summer Tuesday), `2025-07-12` (summer Saturday), and `2025-01-15` (winter Wednesday).
  - Windows: Every $30\text{-minute}$ window from `08:00` to `18:00` local standard time ($\text{UTC} + \text{round}(\text{lon}/15^\circ)$), yielding **$20$ windows per day $\times 3$ days $= 60$ windows per cell**.
- **Stratified Random Sample of $N = 200$ Active Cells (`results/exposure/dispersion_cells.csv`, `results/exposure/dispersion_counts.csv`):**
  - **Eligibility:** Among the $87{,}459$ CONUS airspace cells, **$3{,}886$ cells ($4.44\%$)** have a 60-window daytime mean rate $\mu \ge 0.5$ distinct close props per $30\text{ min}$ ($\ge 1.0\text{/hr}$). The remaining $83{,}573$ cells have $\mu < 0.5$ per $30\text{ min}$ and are excluded from the 200-cell dispersion sample (though all $87{,}459$ CONUS cells are included in the full CONUS share table in Section 4.4).
  - **Regional Stratification ($50$ cells per US region, `SEED = 2026`):**
    - **`west` ($\text{lon} < -104^\circ$):** $50$ sampled from $1{,}226$ eligible cells
    - **`central` ($-104^\circ \le \text{lon} < -87^\circ$):** $50$ sampled from $908$ eligible cells
    - **`northeast` ($\text{lon} \ge -87^\circ, \text{lat} \ge 37^\circ$):** $50$ sampled from $876$ eligible cells
    - **`southeast` ($\text{lon} \ge -87^\circ, \text{lat} < 37^\circ$):** $50$ sampled from $876$ eligible cells
  - **Total Sample:** **$200$ cells $\times 60$ windows $= 12{,}000$ cell-windows**, recorded row-by-row in [`results/exposure/dispersion_counts.csv`](dispersion_counts.csv).

---

## 3. Method

1. **Per-Cell Dispersion Index & Block Bootstrap (`results/exposure/dispersion_cells.csv`):**
   - For each of the $200$ cells ($n = 60$ windows), we compute sample mean $\bar{x}_i$, sample variance $s_i^2$ ($\text{ddof}=1$), dispersion index $D_i = s_i^2 / \bar{x}_i$, exact Poisson dispersion test $p$-value from $(n - 1) D_i \sim \chi^2_{59}$, and a **2-hour (4-window) block bootstrap** ($B = 500$) for each cell's 95% confidence interval $[D_{i,\text{lo}}, D_{i,\text{hi}}]$.
   - We also fit a per-cell Negative Binomial (NB2 parameterization: $\text{Var}(X) = \mu + \alpha \mu^2$) by maximum likelihood and compute the likelihood-ratio statistic $\text{LR}_i = 2(\ell_{\text{NB}} - \ell_{\text{Poisson}})$ with boundary-corrected $p$-value $\frac{1}{2}\mathbb{P}(\chi^2_1 \ge \text{LR}_i)$.
2. **Pooled Clustered Models & Decomposition by Hour-of-Day vs. Day (`results/exposure/dispersion_models.csv`):**
   - Treating the $60$ windows of each cell as one cluster ($200$ independent clusters), we fit a pooled NB2 dispersion parameter $\alpha$ with 95% **cell-cluster bootstrap** intervals under three mean specifications:
     1. **Cell mean ($200$ parameters):** $\mu_{i,d,w} = \bar{x}_i$ (constant daytime mean per cell).
     2. **Cell $\times$ hour-of-day mean ($2{,}000$ parameters):** $\mu_{i,d,w} = \bar{x}_{i,h(w)}$ (separate mean for each of the 10 daytime hours `08:00`..`17:00` at each cell).
     3. **Cell $\times$ day mean ($600$ parameters):** $\mu_{i,d,w} = \bar{x}_{i,d}$ (separate mean for each of the 3 days at each cell).

---

## 4. Results

### 4.1 Per-Cell Dispersion Index Distribution ($N = 200$ cells, $60$ windows/cell)

From [`results/exposure/dispersion_cells.csv`](dispersion_cells.csv) and [`results/exposure/dispersion_summary.json`](dispersion_summary.json):
- **Median dispersion index:** **$D = 1.263$** (interquartile range **$[1.106, 1.517]$**, full range $[0.656, 3.447]$).
- **Cells significantly overdispersed ($p < 0.05$):**
  - **$44.5\%$ of cells ($89 / 200$)** reject equidispersed Poisson at $p < 0.05$ by the $\chi^2_{59}$ dispersion test.
  - **$41.0\%$ of cells ($82 / 200$)** reject Poisson in favor of Negative Binomial at $p < 0.05$ by per-cell likelihood ratio.

### 4.2 Pooled Poisson vs. Negative Binomial & Does Hour-of-Day Explain Overdispersion? (`results/exposure/dispersion_models.csv`)

| Mean Specification | Mean Parameters ($p$) | Pearson Dispersion ($\hat{\phi}$) | Pooled NB $\hat{\alpha}$ | 95% Cell-Cluster Bootstrap CI for $\alpha$ | Likelihood Ratio $2(\ell_{\text{NB}} - \ell_{\text{Pois}})$ | $p$-value (NB vs. Poisson) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Cell mean ($\bar{x}_i$)** | $200$ | **$1.381$** | **$0.3412$** | **$[0.2873, 0.4100]$** | **$746.6$** | $1.1 \times 10^{-164}$ |
| **2. Cell $\times$ hour-of-day mean ($\bar{x}_{i,h}$)** | $2{,}000$ | **$1.275$** | **$0.1036$** | **$[0.0661, 0.1488]$** | **$112.5$** | $1.4 \times 10^{-26}$ |
| **3. Cell $\times$ day mean ($\bar{x}_{i,d}$)** | $600$ | **$1.206$** | **$0.1373$** | **$[0.1040, 0.1635]$** | **$179.7$** | $2.9 \times 10^{-41}$ |

- **Answer — Does hour of day explain the overdispersion?**
  - **It explains $69.6\%$ of the quadratic overdispersion $\alpha$, but not all of it:** Allowing each cell its own diurnal curve across `08:00–18:00` drops $\hat{\alpha}$ from **$0.3412$** ($[0.2873, 0.4100]$) to **$0.1036$** ($[0.0661, 0.1488]$). Similarly, allowing day-to-day variation (summer vs. winter and local weather) drops $\hat{\alpha}$ by **$59.8\%$**, to **$0.1373$** ($[0.1040, 0.1635]$).
  - Even within a fixed cell and local hour of day, significant residual overdispersion remains ($\hat{\alpha} = 0.1036$, $\text{LR} = 112.5$, $p = 1.4 \times 10^{-26}$), reflecting within-hour bursts of training traffic and weather differences across the three days.

### 4.3 How $P(\ge k \text{ per } 30\text{ min})$ Changes Between Poisson and Negative Binomial at the Same Mean (`results/exposure/dispersion_cells.csv`)

Across the $200$ sampled active cells ($\mu \ge 0.5$ per $30\text{ min}$), averaging each cell's predicted probability at its own mean $\mu_i$ vs. the observed fraction of windows:

| Threshold | Observed Fraction ($12{,}000$ windows) | Poisson at Cell Mean ($\alpha = 0$) | Negative Binomial at Cell Mean ($\alpha = 0.3412$) | Difference ($\text{NB} - \text{Poisson}$) |
|---|---:|---:|---:|---:|
| **$P(\ge 1 \text{ per } 30\text{ min})$** | **$55.17\%$** | $60.38\%$ | **$55.49\%$** | **$-4.90\text{ pp}$** |
| **$P(\ge 2 \text{ per } 30\text{ min})$** | **$26.88\%$** | $28.06\%$ | **$26.82\%$** | **$-1.25\text{ pp}$** |
| **$P(\ge 4 \text{ per } 30\text{ min})$** | **$6.73\%$** | $5.47\%$ | **$6.64\%$** | **$+1.17\text{ pp}$** |

- **Key Statistical Finding:**
  - Overdispersion ($\alpha = 0.3412$) simultaneously increases $P(X = 0)$ (more empty 30-min windows, lowering $P(\ge 1)$ from $60.38\%$ to **$55.49\%$**, matching the observed **$55.17\%$**) and fattens the upper tail $P(\ge 4)$ (raising it from $5.47\%$ to **$6.64\%$**, matching the observed **$6.73\%$**).
  - Because $k = 2$ sits near the inflection/crossover point of the survival function for $\mu \in [0.5, 2.0]$, **$P(\ge 2 \text{ per } 30\text{ min})$ barely changes between Poisson ($28.06\%$) and Negative Binomial ($26.82\%$), both within $1.2\text{ pp}$ of the empirical rate ($26.88\%$)!**

### 4.4 Corrected CONUS Share Table (`results/exposure/dispersion_corrected_shares.csv`)

In T6, `share_all_ge{k}_per_30m` reported the fraction of cells where the **mean** 30-minute rate satisfied $\mu \ge k$ (`t6_share_mean_ge_k`). Below is the side-by-side comparison across all $87{,}459$ CONUS airspace cells between T6's deterministic threshold $\mathbf{1}(\mu \ge k)$, the **observed** share of `(cell, 30-min window)` pairs with $X \ge k$, the **Poisson** expectation $\mathbb{E}[P_{\text{Pois}}(X \ge k \mid \mu_i)]$, and the **Negative Binomial ($\alpha = 0.3412$)** expectation $\mathbb{E}[P_{\text{NB}}(X \ge k \mid \mu_i)]$:

| Day | Local Span | Threshold $k$ | T6 Share ($\mu \ge k$) | **Observed Window Share ($X \ge k$)** | **Poisson Share** | **Negative Binomial Share ($\alpha=0.341$)** |
|---|---|---:|---:|---:|---:|---:|
| **`2025-07-15`** | **09:00-10:00** | $\ge 1$ | $4.81\%$ | **$7.80\%$** | $6.51\%$ | **$6.03\%$** |
| **`2025-07-15`** | **09:00-10:00** | $\ge 2$ | $1.44\%$ | **$2.25\%$** | $2.81\%$ | **$2.72\%$** |
| **`2025-07-15`** | **09:00-10:00** | $\ge 4$ | $0.35\%$ | **$0.49\%$** | $0.65\%$ | **$0.72\%$** |
| **`2025-07-15`** | **08:00-18:00** | $\ge 1$ | $2.04\%$ | **$6.52\%$** | $6.59\%$ | **$6.23\%$** |
| **`2025-07-15`** | **08:00-18:00** | $\ge 2$ | $0.60\%$ | **$1.80\%$** | $1.86\%$ | **$1.86\%$** |
| **`2025-07-15`** | **08:00-18:00** | $\ge 4$ | $0.14\%$ | **$0.35\%$** | $0.33\%$ | **$0.39\%$** |
| **`2025-07-12`** | **09:00-10:00** | $\ge 1$ | $4.64\%$ | **$7.57\%$** | $6.34\%$ | **$5.87\%$** |
| **`2025-07-12`** | **09:00-10:00** | $\ge 2$ | $1.47\%$ | **$2.23\%$** | $2.76\%$ | **$2.66\%$** |
| **`2025-07-12`** | **09:00-10:00** | $\ge 4$ | $0.32\%$ | **$0.49\%$** | $0.64\%$ | **$0.71\%$** |
| **`2025-07-12`** | **08:00-18:00** | $\ge 1$ | $1.70\%$ | **$5.60\%$** | $5.73\%$ | **$5.43\%$** |
| **`2025-07-12`** | **08:00-18:00** | $\ge 2$ | $0.52\%$ | **$1.51\%$** | $1.55\%$ | **$1.56\%$** |
| **`2025-07-12`** | **08:00-18:00** | $\ge 4$ | $0.11\%$ | **$0.31\%$** | $0.28\%$ | **$0.33\%$** |
| **`2025-01-15`** | **09:00-10:00** | $\ge 1$ | $3.13\%$ | **$5.35\%$** | $4.45\%$ | **$4.12\%$** |
| **`2025-01-15`** | **09:00-10:00** | $\ge 2$ | $0.89\%$ | **$1.44\%$** | $1.86\%$ | **$1.81\%$** |
| **`2025-01-15`** | **09:00-10:00** | $\ge 4$ | $0.20\%$ | **$0.29\%$** | $0.40\%$ | **$0.46\%$** |
| **`2025-01-15`** | **08:00-18:00** | $\ge 1$ | $1.98\%$ | **$5.70\%$** | $5.70\%$ | **$5.39\%$** |
| **`2025-01-15`** | **08:00-18:00** | $\ge 2$ | $0.65\%$ | **$1.65\%$** | $1.71\%$ | **$1.69\%$** |
| **`2025-01-15`** | **08:00-18:00** | $\ge 4$ | $0.17\%$ | **$0.37\%$** | $0.36\%$ | **$0.40\%$** |

- **Two Main Takeaways from the Corrected Share Table:**
  1. **Mean-thresholding ($\mu \ge k$) vs. probabilistic window shares ($P(X \ge k)$):** Over the 10-hour daytime span (`08:00–18:00` on `2025-07-15`), only $2.04\%$ of CONUS cells have a 10-hour average $\mu \ge 1$ per $30\text{ min}$ ($0.60\%$ for $\mu \ge 2$), but **$6.52\%$ of actual `(cell, 30-min)` windows have $\ge 1$ close prop** and **$1.80\%$ have $\ge 2$ close props** because cells with moderate mean rates ($0.2 \le \mu < 1.0$) still experience random 30-minute windows with $1$ or $2$ aircraft.
  2. **Poisson vs. Negative Binomial on CONUS shares:** Across CONUS over `08:00–18:00` on `2025-07-15`, Negative Binomial ($\alpha = 0.3412$) gives **$6.23\%$** for $\ge 1$ (vs. $6.59\%$ Poisson and **$6.52\%$ observed**), **$1.86\%$** for $\ge 2$ (vs. $1.86\%$ Poisson and **$1.80\%$ observed**), and **$0.39\%$** for $\ge 4$ (vs. $0.33\%$ Poisson and **$0.35\%$ observed**).

---

## 5. What Could Bias This Analysis

1. **Three Days Span Only Two Summer Days and One Winter Day:**
   - The 60 windows per cell come from 3 days (`2025-07-15`, `2025-07-12`, `2025-01-15`). Seasonal differences between July and January inflate the constant-mean dispersion index ($\hat{\alpha} = 0.3412$ vs. $\hat{\alpha} = 0.1373$ when allowing separate daily means).
2. **Touch-and-Go / Circuit Aircraft Counted Once per 30-Minute Window:**
   - Following T6, each window counts *distinct* ICAO hex codes within $2.5\text{ km}$ slant range. A single flight-school trainer flying 6 circuits in one 30-minute window counts as $1$ distinct aircraft in that window (consistent with `full_score`'s one-evidence-per-aircraft rule), which damps within-window count variance compared to counting raw passes.
3. **ADS-B Line-of-Sight Coverage & Airport-Interpolated Terrain:**
   - As in T6, low-altitude rural coverage gaps ($27\%$ of CONUS cells lack tracks $<1{,}000\text{ m}$ AGL within $30\text{ km}$) and airport-interpolated terrain elevations apply identically here.
