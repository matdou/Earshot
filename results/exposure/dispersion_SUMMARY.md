# T7 Summary: Are Close-Flyby Counts Poisson? (30-Minute CONUS Exposure Dispersion)

## 1. Question & Hypothesis

- **Question:** Are the counts of distinct propeller/rotor aircraft passing within $2.5\text{ km}$ slant range above ground level (AGL) of a $10\text{ km}$ CONUS grid cell in $30\text{-minute}$ daytime windows (`08:00–18:00` local) equidispersed Poisson ($\text{Var}(X) = \mu$), or are they overdispersed ($\text{Var}(X) = \mu + \alpha \mu^2$, Negative Binomial)? How much of the overdispersion is explained by hour-of-day vs. day-to-day variation, and how does overdispersion change the share of CONUS windows with $\ge 1$, $\ge 2$, and $\ge 4$ close prop flybys per $30\text{ min}$?
- **Hypothesis:** Because general-aviation traffic occurs in bursts (flight-training pattern circuits, morning weather windows, and day-to-day VFR weather shifts), 30-minute close-flyby counts are overdispersed relative to a constant-rate Poisson process ($D = \text{Var}/\text{Mean} > 1$, $\alpha > 0$). Allowing the mean to vary by hour of day or by day should absorb a large fraction of the apparent overdispersion, while residual within-hour burstiness remains above Poisson.

---

## 2. Sample (Included & Excluded Cells and Windows)

- **Grid & Altitude Definition:**
  - Uses the exact T6 $10\text{ km}$ CONUS grid ($278 \times 505 = 140{,}390$ grid points; $87{,}459$ CONUS airspace cells across the 3-day union) with **height above ground level (AGL)** computed by subtracting the $10\text{ km}$ CONUS terrain elevation grid (`data/exposure/conus_10km_elev_m.npy`) from barometric altitude (`alt_baro_ft * 0.3048`).
- **Three Full CONUS Days & Daytime Window Pool:**
  - Days: `2025-07-15` (summer Tuesday), `2025-07-12` (summer Saturday), and `2025-01-15` (winter Wednesday).
  - Windows: Every $30\text{-minute}$ window from `08:00` to `18:00` local standard time ($\text{UTC} + \text{round}(\text{lon}/15^\circ)$), yielding **$20$ windows per day $\times 3$ days $= 60$ windows per cell**.
- **Stratified Random Sample of $N = 200$ Active Cells (`results/exposure/dispersion_cells.csv`, `results/exposure/dispersion_counts.csv`):**
  - **Eligibility:** Among the $87{,}459$ CONUS airspace cells, **$3{,}953$ cells ($4.52\%$)** have a 60-window daytime mean rate $\mu \ge 0.5$ distinct close props per $30\text{ min}$ ($\ge 1.0\text{/hr}$). The remaining $83{,}506$ cells have $\mu < 0.5$ per $30\text{ min}$ and are excluded from the 200-cell dispersion sample (though all $87{,}459$ CONUS cells are included in the full CONUS share table in Section 4.4).
  - **Regional Stratification ($50$ cells per US region, `SEED = 2026`):**
    - **`west` ($\text{lon} < -104^\circ$):** $50$ sampled from $1{,}238$ eligible cells
    - **`central` ($-104^\circ \le \text{lon} < -87^\circ$):** $50$ sampled from $928$ eligible cells
    - **`northeast` ($\text{lon} \ge -87^\circ, \text{lat} \ge 37^\circ$):** $50$ sampled from $902$ eligible cells
    - **`southeast` ($\text{lon} \ge -87^\circ, \text{lat} < 37^\circ$):** $50$ sampled from $885$ eligible cells
  - **Total Sample:** **$200$ cells $\times 60$ windows $= 12{,}000$ cell-windows**, recorded row-by-row in [`results/exposure/dispersion_counts.csv`](file:///Users/matdou/earshot/results/exposure/dispersion_counts.csv).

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

From [`results/exposure/dispersion_cells.csv`](file:///Users/matdou/earshot/results/exposure/dispersion_cells.csv) and [`results/exposure/dispersion_summary.json`](file:///Users/matdou/earshot/results/exposure/dispersion_summary.json):
- **Median dispersion index:** **$D = 1.307$** (interquartile range **$[1.137, 1.574]$**, full range $[0.742, 4.303]$).
- **Cells significantly overdispersed ($p < 0.05$):**
  - **$49.5\%$ of cells ($99 / 200$)** reject equidispersed Poisson at $p < 0.05$ by the $\chi^2_{59}$ dispersion test.
  - **$44.5\%$ of cells ($89 / 200$)** reject Poisson in favor of Negative Binomial at $p < 0.05$ by per-cell likelihood ratio.

### 4.2 Pooled Poisson vs. Negative Binomial & Does Hour-of-Day Explain Overdispersion? (`results/exposure/dispersion_models.csv`)

| Mean Specification | Mean Parameters ($p$) | Pearson Dispersion ($\hat{\phi}$) | Pooled NB $\hat{\alpha}$ | 95% Cell-Cluster Bootstrap CI for $\alpha$ | Likelihood Ratio $2(\ell_{\text{NB}} - \ell_{\text{Pois}})$ | $p$-value (NB vs. Poisson) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Cell mean ($\bar{x}_i$)** | $200$ | **$1.459$** | **$0.4241$** | **$[0.3481, 0.4990]$** | **$1{,}223.0$** | $3.0 \times 10^{-268}$ |
| **2. Cell $\times$ hour-of-day mean ($\bar{x}_{i,h}$)** | $2{,}000$ | **$1.347$** | **$0.1664$** | **$[0.0975, 0.2195]$** | **$349.2$** | $3.2 \times 10^{-78}$ |
| **3. Cell $\times$ day mean ($\bar{x}_{i,d}$)** | $600$ | **$1.283$** | **$0.2110$** | **$[0.1454, 0.2652]$** | **$500.4$** | $3.8 \times 10^{-111}$ |

- **Answer — Does hour of day explain the overdispersion?**
  - **It explains $60.8\%$ of the quadratic overdispersion $\alpha$, but not all of it:** Allowing each cell its own diurnal curve across `08:00–18:00` drops $\hat{\alpha}$ from **$0.4241$** ($[0.3481, 0.4990]$) to **$0.1664$** ($[0.0975, 0.2195]$). Similarly, allowing day-to-day variation (summer vs. winter and local weather) drops $\hat{\alpha}$ by **$50.2\%$**, to **$0.2110$** ($[0.1454, 0.2652]$).
  - Even within a fixed cell and local hour of day, significant residual overdispersion remains ($\hat{\alpha} = 0.1664$, $\text{LR} = 349.2$, $p = 3.2 \times 10^{-78}$), reflecting within-hour bursts of training traffic and weather differences across the three days.

### 4.3 How $P(\ge k \text{ per } 30\text{ min})$ Changes Between Poisson and Negative Binomial at the Same Mean (`results/exposure/dispersion_cells.csv`)

Across the $200$ sampled active cells ($\mu \ge 0.5$ per $30\text{ min}$), averaging each cell's predicted probability at its own mean $\mu_i$ vs. the observed fraction of windows:

| Threshold | Observed Fraction ($12{,}000$ windows) | Poisson at Cell Mean ($\alpha = 0$) | Negative Binomial at Cell Mean ($\alpha = 0.4241$) | Difference ($\text{NB} - \text{Poisson}$) |
|---|---:|---:|---:|---:|
| **$P(\ge 1 \text{ per } 30\text{ min})$** | **$52.98\%$** | $59.07\%$ | **$53.37\%$** | **$-5.70\text{ pp}$** |
| **$P(\ge 2 \text{ per } 30\text{ min})$** | **$25.91\%$** | $26.64\%$ | **$25.47\%$** | **$-1.17\text{ pp}$** |
| **$P(\ge 4 \text{ per } 30\text{ min})$** | **$6.73\%$** | $5.27\%$ | **$6.56\%$** | **$+1.29\text{ pp}$** |

- **Key Statistical Finding:**
  - Overdispersion ($\alpha = 0.4241$) simultaneously increases $P(X = 0)$ (more empty 30-min windows, lowering $P(\ge 1)$ from $59.07\%$ to **$53.37\%$**, matching the observed **$52.98\%$**) and fattens the upper tail $P(\ge 4)$ (raising it from $5.27\%$ to **$6.56\%$**, matching the observed **$6.73\%$**).
  - Because $k = 2$ sits near the inflection/crossover point of the survival function for $\mu \in [0.5, 2.0]$, **$P(\ge 2 \text{ per } 30\text{ min})$ barely changes between Poisson ($26.64\%$) and Negative Binomial ($25.47\%$), both within $0.8\text{ pp}$ of the empirical rate ($25.91\%$)!**

### 4.4 Corrected CONUS Share Table (`results/exposure/dispersion_corrected_shares.csv`)

In T6, `share_all_ge{k}_per_30m` reported the fraction of cells where the **mean** 30-minute rate satisfied $\mu \ge k$ (`t6_share_mean_ge_k`). Below is the side-by-side comparison across all $87{,}459$ CONUS airspace cells between T6's deterministic threshold $\mathbf{1}(\mu \ge k)$, the **observed** share of `(cell, 30-min window)` pairs with $X \ge k$, the **Poisson** expectation $\mathbb{E}[P_{\text{Pois}}(X \ge k \mid \mu_i)]$, and the **Negative Binomial ($\alpha = 0.4241$)** expectation $\mathbb{E}[P_{\text{NB}}(X \ge k \mid \mu_i)]$:

| Day | Local Span | Threshold $k$ | T6 Share ($\mu \ge k$) | **Observed Window Share ($X \ge k$)** | **Poisson Share** | **Negative Binomial Share ($\alpha=0.424$)** |
|---|---|---:|---:|---:|---:|---:|
| **`2025-07-15`** | **09:00-10:00** | $\ge 1$ | $4.94\%$ | **$7.77\%$** | $6.55\%$ | **$5.96\%$** |
| **`2025-07-15`** | **09:00-10:00** | $\ge 2$ | $1.50\%$ | **$2.36\%$** | $2.86\%$ | **$2.73\%$** |
| **`2025-07-15`** | **09:00-10:00** | $\ge 4$ | $0.37\%$ | **$0.52\%$** | $0.67\%$ | **$0.76\%$** |
| **`2025-07-15`** | **08:00-18:00** | $\ge 1$ | $2.10\%$ | **$6.49\%$** | $6.64\%$ | **$6.20\%$** |
| **`2025-07-15`** | **08:00-18:00** | $\ge 2$ | $0.61\%$ | **$1.88\%$** | $1.89\%$ | **$1.89\%$** |
| **`2025-07-15`** | **08:00-18:00** | $\ge 4$ | $0.15\%$ | **$0.38\%$** | $0.34\%$ | **$0.41\%$** |
| **`2025-07-12`** | **09:00-10:00** | $\ge 1$ | $4.76\%$ | **$7.53\%$** | $6.36\%$ | **$5.78\%$** |
| **`2025-07-12`** | **09:00-10:00** | $\ge 2$ | $1.53\%$ | **$2.32\%$** | $2.80\%$ | **$2.67\%$** |
| **`2025-07-12`** | **09:00-10:00** | $\ge 4$ | $0.34\%$ | **$0.53\%$** | $0.66\%$ | **$0.75\%$** |
| **`2025-07-12`** | **08:00-18:00** | $\ge 1$ | $1.74\%$ | **$5.58\%$** | $5.79\%$ | **$5.41\%$** |
| **`2025-07-12`** | **08:00-18:00** | $\ge 2$ | $0.54\%$ | **$1.59\%$** | $1.59\%$ | **$1.59\%$** |
| **`2025-07-12`** | **08:00-18:00** | $\ge 4$ | $0.12\%$ | **$0.33\%$** | $0.29\%$ | **$0.34\%$** |
| **`2025-01-15`** | **09:00-10:00** | $\ge 1$ | $3.23\%$ | **$5.32\%$** | $4.46\%$ | **$4.06\%$** |
| **`2025-01-15`** | **09:00-10:00** | $\ge 2$ | $0.91\%$ | **$1.50\%$** | $1.88\%$ | **$1.81\%$** |
| **`2025-01-15`** | **09:00-10:00** | $\ge 4$ | $0.20\%$ | **$0.30\%$** | $0.41\%$ | **$0.47\%$** |
| **`2025-01-15`** | **08:00-18:00** | $\ge 1$ | $2.00\%$ | **$5.66\%$** | $5.72\%$ | **$5.34\%$** |
| **`2025-01-15`** | **08:00-18:00** | $\ge 2$ | $0.66\%$ | **$1.70\%$** | $1.72\%$ | **$1.70\%$** |
| **`2025-01-15`** | **08:00-18:00** | $\ge 4$ | $0.18\%$ | **$0.38\%$** | $0.37\%$ | **$0.42\%$** |

- **Two Main Takeaways from the Corrected Share Table:**
  1. **Mean-thresholding ($\mu \ge k$) vs. probabilistic window shares ($P(X \ge k)$):** Over the 10-hour daytime span (`08:00–18:00` on `2025-07-15`), only $2.10\%$ of CONUS cells have a 10-hour average $\mu \ge 1$ per $30\text{ min}$ ($0.61\%$ for $\mu \ge 2$), but **$6.50\%$ of actual `(cell, 30-min)` windows have $\ge 1$ close prop** and **$1.89\%$ have $\ge 2$ close props** because cells with moderate mean rates ($0.2 \le \mu < 1.0$) still experience random 30-minute windows with $1$ or $2$ aircraft.
  2. **Poisson vs. Negative Binomial on CONUS shares:** Across CONUS over `08:00–18:00` on `2025-07-15`, Negative Binomial ($\alpha = 0.4241$) gives **$6.20\%$** for $\ge 1$ (vs. $6.64\%$ Poisson and **$6.50\%$ observed**), **$1.89\%$** for $\ge 2$ (vs. $1.89\%$ Poisson and **$1.89\%$ observed**), and **$0.41\%$** for $\ge 4$ (vs. $0.34\%$ Poisson and **$0.38\%$ observed**).

---

## 5. What Could Bias This Analysis

1. **Three Days Span Only Two Summer Days and One Winter Day:**
   - The 60 windows per cell come from 3 days (`2025-07-15`, `2025-07-12`, `2025-01-15`). Seasonal differences between July and January inflate the constant-mean dispersion index ($\hat{\alpha} = 0.4241$ vs. $\hat{\alpha} = 0.2110$ when allowing separate daily means).
2. **Touch-and-Go / Circuit Aircraft Counted Once per 30-Minute Window:**
   - Following T6, each window counts *distinct* ICAO hex codes within $2.5\text{ km}$ slant range. A single flight-school trainer flying 6 circuits in one 30-minute window counts as $1$ distinct aircraft in that window (consistent with `full_score`'s one-evidence-per-aircraft rule), which damps within-window count variance compared to counting raw passes.
3. **ADS-B Line-of-Sight Coverage & Airport-Interpolated Terrain:**
   - As in T6, low-altitude rural coverage gaps ($27\%$ of CONUS cells lack tracks $<1{,}000\text{ m}$ AGL within $30\text{ km}$) and airport-interpolated terrain elevations apply identically here.
