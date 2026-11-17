# Timing Models for Real Aircraft Finds (ORCS E4200)

## 1. Research Question & Motivation
When an acoustic sensor is placed at an unknown, unmonitored terrestrial site, how long must it record until propeller aircraft flybys are acoustically confirmed by Doppler signature contrast ($z > 4$)?
- **First detection ($k=1$):** Confirms that audible propeller traffic exists at the site.
- **Geometric trilateration ($k=3$):** Provides the minimal geometric diversity (3 independent flight vectors) required to uniquely localize the sensor position and calibrate clock offset/drift.

While previous timing models (`scripts/timing_models.py`) characterized traffic opportunities from ADS-B tracks alone, this analysis fits survival models to **real confirmed acoustic finds** from the 13 public Eclipse Soundscapes stations (`results/real_flybys/flybys.csv`, 292 flybys tested, 70 detected).

## 2. Model Comparison Table

| $k$ | Model | Params | LogLik | AIC | BIC | $t_{50\%}$ (rand) | $t_{95\%}$ (rand) | $t_{50\%}$ (top 25%) | $t_{95\%}$ (top 25%) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | exponential | 1 | -49.80 | 101.59 | 103.54 | 55.4 min | 239.6 min | 19.4 min | 84.0 min |
| 1 | Weibull | 2 | -45.08 | 94.15 | 98.06 | 23.1 min | 938.6 min | 43.0 min | 67.0 min |
| 1 | exponential-gamma (Pareto II) | 2 | -44.98 | 93.96 | 97.86 | 29.0 min | 2487.6 min | 19.4 min | 84.0 min |
| 1 | Weibull-gamma | 3 | -44.96 | 95.92 | 101.77 | 32.2 min | 3126.6 min | 52.5 min | 63.3 min |
| 3 | exponential | 1 | -58.83 | 119.67 | 121.62 | 122.7 min | 288.8 min | 62.0 min | 146.0 min |
| 3 | Weibull | 2 | -58.45 | 120.91 | 124.81 | 122.4 min | 327.5 min | 63.6 min | 81.5 min |
| 3 | exponential-gamma (Pareto II) | 2 | -58.44 | 120.89 | 124.79 | 120.8 min | 352.6 min | 62.0 min | 146.0 min |
| 3 | Weibull-gamma | 3 | -58.44 | 122.88 | 128.74 | 121.2 min | 346.5 min | 61.7 min | 71.1 min |

## 3. Statistical Hypothesis Tests (LRT)

### Target $k = 1$:
- **exponential $\to$ Weibull** (regular): LR statistic = 9.44, $p = 0.002128$ (**Significant**)
- **exponential $\to$ exponential-gamma (Pareto II)** (boundary): LR statistic = 9.63, $p = 0.0009571$ (**Significant**)
- **Weibull $\to$ Weibull-gamma** (boundary): LR statistic = 0.23, $p = 0.315$ (Not significant)
- **exponential-gamma (Pareto II) $\to$ Weibull-gamma** (regular): LR statistic = 0.04, $p = 0.8454$ (Not significant)

### Target $k = 3$:
- **exponential $\to$ Weibull** (regular): LR statistic = 0.76, $p = 0.3833$ (Not significant)
- **exponential $\to$ exponential-gamma (Pareto II)** (boundary): LR statistic = 0.78, $p = 0.1886$ (Not significant)
- **Weibull $\to$ Weibull-gamma** (boundary): LR statistic = 0.02, $p = 0.441$ (Not significant)
- **exponential-gamma (Pareto II) $\to$ Weibull-gamma** (regular): LR statistic = 0.00, $p = 0.9643$ (Not significant)

## 4. Key Findings

1. **Burstiness & Clustering on First Find ($k=1$):**
   - The memoryless Exponential Poisson model is decisively rejected in favor of the Weibull model    ($\text{LR} = 9.44, p = 0.002128$).
   - The fitted Weibull shape parameter is $c = 0.395 \ll 1.0$.
   - A shape parameter $c < 1$ indicates pronounced negative aging (decreasing hazard rate): inter-arrival times exhibit strong temporal clustering. If an aircraft was detected recently, another detection is likely soon (local traffic / training circuits / flight corridors); conversely, quiet periods tend to persist.

2. **Site Heterogeneity (Pareto II):**
   - The Exponential-Gamma (Pareto II) mixture achieves best AIC (93.96), demonstrating significant gamma dispersion in baseline flyby rates across geographic sites.

3. **Operational Decision Guidelines:**
   - **At a random unmonitored site:** 50% probability of hearing the 1st propeller aircraft within **23-29 min**; hearing 3 propeller aircraft requires a median duration of **~122 min (2.0 hours)**, with 95% certainty achieved in **~4.8 hours**.
   - **At top-quartile sites (near GA airfields):** 50% probability of 1st find in **19.4 min**, and 3 aircraft within **62 min (~1.0 hour)**.

4. **Real Acoustic Finds vs ADS-B Traffic Opportunities:**
- For $k=1$, real finds occur at rate $\lambda = 0.750$ / hr vs ADS-B traffic passes $\lambda = 1.016$ / hr.
- Weibull clustering is substantially stronger on real acoustic finds ($c = 0.395$) than on ADS-B airspace trajectories ($c = 0.620$), because acoustic detectability compounds airspace clustering with weather, background noise levels, and propagation geometry.
