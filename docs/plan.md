# Aircraft-Doppler audio geolocation: diagnosis, ideas, evaluation

Nov 6, 2026 · @Mathis Doutre

## Summary

Working hypothesis, to be tested with oracle runs before building anything: the pipeline fails because it chains hard pass/fail filters over a lossy summary of each Doppler curve. It then reports the top-scoring grid cell with no estimate of how often chance alone scores that high.

I would reframe it as a known-emitter, unknown-receiver inverse problem. That is the same structure as Argos or Transit satellite Doppler positioning. ADS-B gives the emitter trajectories. The unknowns are receiver position, recording clock offset, each aircraft's rest-frame tone, and atmospheric nuisance parameters. The output should be a posterior (or a calibrated set) over location, with an option to abstain.

Three numbers drive most of the diagnosis below:

- **Range scales with speed squared.** Near closest approach, the fractional frequency slope is about v²/(c·d). So a 5% speed error becomes a \~10% range error.
- **Overhead passes amplify range errors.** With the aircraft 900 m above the microphone, a slant range of 900–1,100 m maps to a horizontal offset of 0–632 m.
- **The hypothesis space is huge.** The continental US at 100 m cells is about 2^29.6 locations. An unknown time within a year adds about 2^25. A few flybys may not carry the \~55 bits needed to single out one answer.

Build order: first log truth survival per filter and run oracle diagnostics; then decoy calibration, abstention and held-out-event checks (ideas 3, 17); then direct Doppler fitting with a constrained rpm model (ideas 6, 16, 20); then one likelihood with soft association (idea 7). Without rpm constraints, curve shape does not identify range. The reasoning is in the last section.

## Diagnosis: why it can fail

Failures compound. If each of N curves independently has probability p of being mis-measured or mis-associated, a chain of hard filters keeps the true location with probability (1−p)^N. With p = 0.1 and N = 6 that is only 0.53, before any scoring happens.

### Signal processing and detection

- **Codecs and phone processing delete the faint tones.** MP3, AAC and Opus discard components masked by louder sound, which is exactly the "below hearing level" content. Phone voice paths add noise suppression (which targets stationary tones), automatic gain control and low-frequency roll-off. Re-uploads to video or messaging platforms re-encode again. Curves fragment or vanish in segments.
- **Other sources make Doppler curves too.** Cars, trucks, motorcycles, trains, boats, drones and lawn equipment all produce tonal flybys. A car at 30 m/s passing 20 m away gives a sharp curve that a flyby fit reads as a slow, very close aircraft.
- **Harmonic and source confusion.** A ridge tracker can follow harmonic 2 of one aircraft, then jump to harmonic 3 of another at a crossing. Twin-engine aircraft show two closely spaced lines from props at slightly different rpm. Blade-pass and engine-firing families can both be present.
- **Time–frequency smearing biases range.** At 80 Hz, 55 m/s and 300 m range, the sweep at closest approach is about 2.4 Hz/s. A 1 s window smears that over \~2.4 bins, and peak-picking flattens the slope. Since range is inferred from slope, close passes are biased long.
- **Speed and range are confounded.** The slope at closest approach fixes only v²/d (formula below). Speed is pinned down only if the approach and recede asymptotes are visible. Directivity, masking and short clips often hide them. The fit then returns a point estimate with a large hidden covariance, and step 3 treats it as exact.
- **Recording integrity.** Edits, splices and time-stretching break the time gaps. A 48 kHz file mislabelled as 44.1 kHz scales every time interval by 1.088 and every frequency by 0.919. The Doppler ratio survives, but the slope and gaps do not, so range and timing are biased. A recorder in a car, on a boat or in a walker's hand breaks the stationary-observer model.

```latex
\frac{1}{f_0}\left|\frac{df}{dt}\right|_{t_0} \approx \frac{v^2}{c\,d}
\quad\Rightarrow\quad
\frac{\delta d}{d} \approx 2\,\frac{\delta v}{v} - \frac{\delta c}{c}
```

### Physics and propagation

- **Constant velocity fails where propeller traffic is densest.** Near airports aircraft climb, descend and fly pattern turns. Training flights, survey grids, banner tows and helicopters circle. Fixed-pitch props change rpm with throttle, so f0 drifts mid-pass.
- **Sound speed is not a constant.** From −10 °C to 35 °C, c runs from 325 to 352 m/s, an 8% spread. Assuming 343 m/s biases the fitted speed by up to \~5%, and range by a similar amount, because the v² and 1/c terms partly cancel.
- **Wind enters as an anisotropic sound speed, not as airspeed.** For a uniform wind W, the Doppler shift uses the aircraft's ground velocity, but with an effective sound speed c + n̂·W along the wave normal (formula below). Ground speed is therefore the right ADS-B quantity. But approach and recede see different effective c, so curves are asymmetric, and a symmetric fit shifts t0 and v.
- **Refraction controls audibility.** Daytime temperature lapse bends sound upward and creates shadow zones; night inversions and downwind paths do the opposite. Whether a flight "would have been heard" (step 4) varies strongly with hour, season and wind direction.
- **Reflections create fake curves.** The ground reflection produces Lloyd's-mirror interference fringes that sweep through the spectrogram and can be tracked as curves. A building echo carries a different Doppler history and can be fit as a second aircraft at a different range.
- **Directivity.** Propeller tones are strongest near the propeller plane. Fore and aft asymptotes can be weak, which is precisely what speed estimation relies on.

```latex
f_{\text{obs}}(t_r) = \frac{f_0}{1 - \dfrac{\hat n \cdot \mathbf V_g}{c(T) + \hat n \cdot \mathbf W}},
\qquad t_r = t_e + \tau(t_e)
```

Here n̂ is the wave normal from aircraft to microphone at emission time t\_e, V\_g the ground velocity and τ the travel time. This follows from differentiating the travel-time condition |O − S(t\_e) − Wτ| = cτ.

### Identifiability

- **Source frequency trades off against geometry.** The observed tone is the source tone times a Doppler factor. If rpm may vary freely, it can absorb almost any difference between candidate Doppler curves. Curve shape identifies range and speed only under limits on how fast and how far rpm moves. Harmonics share the same factor, so they add SNR, not identifiability. Event timing is less exposed, because rpm changes do not move the aircraft.
- **Event count is not information count.** Parallel passes on one route add little geometry. N events give N − 1 independent time gaps, not N(N − 1)/2.
- **A sharp local peak is not a unique answer.** Fisher information describes curvature at one optimum. Distant modes with similar fit need a global check.

### ADS-B and reference data

- **The aircraft you hear best are the ones most likely missing.** ADS-B Out is not required in much low-altitude airspace outside busy terminal areas. Aircraft that stay below 18,000 ft can use the 978 MHz UAT link instead of 1090 MHz ([FAA notice](https://www.govinfo.gov/content/pkg/FR-2020-06-15/pdf/2020-12849.pdf)), and feeders need a separate receiver to hear it. Low, slow pistons in rural or hilly areas also sit below feeder line of sight.
- **Altitude datum errors.** ADS-B barometric altitude is pressure altitude referenced to 1013.25 hPa. Uncorrected, it is off by about 8 m per hPa: roughly 140 m at a local pressure of 1030 hPa. GNSS altitude, when present, may be ellipsoidal, while Copernicus heights are above the EGM2008 geoid ([dataset page](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_DEM_GLO30)), a difference of tens of metres in the US.
- **The DEM is a surface model.** Copernicus GLO-30 includes buildings and vegetation ([dataset page](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_DEM_GLO30)). Under forest canopy or downtown, the "ground" can be tens of metres above the microphone, or below a balcony recorder.
- **Track quality.** MLAT and rebroadcast (TIS-B/ADS-R) positions are noisier. Historical traces can have gaps or thinning. Interpolating a turn across a gap misplaces the aircraft by hundreds of metres. Altitude is quantised to 25 or 100 ft. Type lookups by ICAO address have errors, and privacy-anonymised addresses lack a type.
- **Weather resolution.** GFS (0.25°) poorly resolves the boundary-layer winds and inversions that control audibility. HRRR (3 km, hourly, CONUS) is better but still misses microscale effects.

* **A row every second is not a fresh position every second.** In OpenSky, time\_position marks the last position update and may be up to 15 s old, while last\_contact covers any message ([field definitions](https://metacpan.org/pod/OpenSky::API::Core::StateVector)). Forward-filled or interpolated points create kinks that a forward model turns into distinctive, spurious curve features.
* **Time bookkeeping bugs.** UTC versus local time and daylight saving, upload time mistaken for recording time, and archive windows that cut off the emission-time segment. Sound heard from 5 km left the aircraft about 15 s before it arrived.

### Geometry and search

- **Mirror and ridge ambiguity.** One straight pass constrains the microphone to two lines parallel to the track. Traffic concentrated on approach paths, airways and pattern legs creates long ridges where many cells explain the data equally well. An open-source implementation's synthetic test shows the mirror-image cluster at ranks 3–5 ([Hermes plugin docs](https://hermes-agent.nousresearch.com/docs/plugins/aircraft-doppler-geolocation)).
- **Ill-conditioned slant-to-ground mapping.** Horizontal offset is √(d² − h²). With h = 900 m, slant range 900–1,100 m gives 0–632 m horizontally. A 50 m altitude error moves the offset by \~100 m at d = 1,000 m.
- **Grid aliasing.** Doppler-curve scores are sharp at tens of metres near the track. A 200 m grid can straddle the true peak, so the true neighbourhood scores below a coincidental match elsewhere. Coarse grids need a deliberately broadened score.
- **Look-elsewhere effect.** The expected number of false matches is the number of hypotheses times the chance one matches by accident. The continental US at 100 m cells is \~2^29.6 cells. Time unknown within a year at 1 s adds \~2^25; known to an hour, \~2^12. A 30 × 30 km city at 50 m is only \~2^18.5. Large unknown-time searches need many well-measured flybys.
- **Only relative timing when time is unknown.** Two flybys give one time gap: a weak constraint over a continent.

```latex
\mathbb E[\#\text{false matches}] \approx N_{\text{hyp}} \prod_{i=1}^{N} p_i,
\qquad N_{\text{hyp}} \approx 2^{29.6}\,(\text{CONUS}) \times 2^{25}\,(\text{time} \in \text{1 year})
```

The product assumes chance matches are independent across flybys. Flights sharing a route or a schedule make it optimistic.

### Scoring

- **Brightness sum is not a likelihood.** An unwhitened sum favours hypotheses whose curves run through loud bands (wind rumble, hum, road noise). It also favours hypotheses that predict more or longer curves, which biases toward high-traffic areas such as airports.
- **Free nuisance parameters inflate fit.** If f0 and harmonic number are fit per hypothesis, any hypothesis can slide its curve onto some bright line. Without a penalty for that freedom (an Occam factor), complex explanations win.
- **Hard gates remove the truth before scoring.** Steps 3 and 4 are binary. One bad curve, one missing ADS-B track, or one predicted-but-inaudible flight eliminates the true location.
- **No calibration.** A rank does not say whether the top cell is right. Two cells 300 km apart can score almost equally, and the output hides that.

* **Counting correlated evidence as independent.** Overlapping STFT windows, harmonics of one source, and all pairwise time gaps are correlated. Summing them as independent overstates the evidence.
* **Double dipping.** Detecting curves and then confirming a location on the same spectrogram pixels, without accounting for that selection, inflates the confirmation.
* **Closed-world confidence.** A posterior over a candidate set that excludes the truth (missing flight, wrong day, location outside the box) can still be confidently wrong. Softmax values and runner-up gaps are not probabilities.

### Evaluation and research practice

- **n = 1, selected because it worked.** Parameters were probably tuned on the same recording (garden of forking paths).
- **Human-in-the-loop leakage.** Hand-picked curves may be chosen with knowledge of the answer or with ADS-B on screen. Automatic detection moving a known answer to the wrong state points at detection, not the search, as the bottleneck.
- **Undefined success.** "Located correctly" needs a radius, a denominator that includes failures and abstentions, and a baseline such as "guess the densest propeller-traffic area in the search region".

## Assumptions worth challenging

The biggest wrong assumption is that localization is a chain of decisions; it is one inference problem with many nuisance parameters.

- **"Detect first, then match."** Every detection threshold discards evidence. Several curves too faint to detect alone can still jointly favour one location. Evidence should be accumulated under each hypothesis, not filtered before it.
- **"Summarise each curve as (v, d, t0)."** The ADS-B trajectory is already known. Fitting a straight-line model and matching its parameters swaps a known, curved, accelerating path for a wrong one, and throws away the curve's shape.
- **"Silence means no aircraft passed."** Silence means no aircraft, or one that was masked, codec-filtered, refracted away, or quieter than the background. That is a probability, not a veto.
- **"ADS-B is the traffic."** It is a biased sample that under-represents exactly the low, slow piston aircraft that dominate the audio.
- **"Wind correction means using airspeed."** Ground speed is the right quantity. Wind still matters, through an effective sound speed that differs between approach and recede.
- **"Barometric altitude is height."** It is pressure altitude on a standard datum, and the DEM is a surface model on a different datum.
- **"Location is the only unknown."** Time offset, device clock and sample rate, microphone height, each aircraft's rpm, and the atmosphere are unknown too. They should be estimated or integrated out, not fixed.
- **"The top-ranked cell is the answer."** Without a null distribution, a top rank is just the maximum of millions of noisy scores.
- **"Only propeller aircraft help."** Helicopters (rotor blade-pass tones) and low jets near airports (fan tones) also leave Doppler signatures with ADS-B tracks. They add constraints, at the cost of more source types to model.

## Ideas, tier A: cheap and practical

These five can each be built in days to a couple of weeks and make every later experiment more trustworthy.

### 1. Log-frequency harmonic stacking on a whitened spectrogram

- **Idea:** Doppler multiplies every harmonic by the same factor, so a source's harmonics are parallel curves in log-frequency, offset by log n. Whiten the spectrogram (divide each band by its running median), then sum copies shifted by log 2, log 3, … to build one enhanced map per harmonic family. Track ridges on it with a Viterbi/HMM tracker whose transition prior follows Doppler-curve shapes.
- **Why it could help:** Combining K harmonics raises SNR, and it survives segments where any single harmonic is masked or codec-deleted. Families separate sources, which cuts harmonic-jump and car-vs-plane errors.
- **How to test:** Inject synthetic flybys at controlled SNR into real background recordings. Compare detection recall at a fixed false-alarm rate, and ridge-frequency error, with and without stacking. Repeat on ADS-B-labelled real clips such as [AeroSonicDB](https://zenodo.org/records/8004108/latest).
- **Effort:** Low.
- **Main risk:** Missing fundamentals, inharmonic engine components, and two families whose f0 ratio is rational can create false alignments.

### 2. Noise-normalised likelihood-ratio score with a consistency veto

- **Idea:** Replace "sum of brightness under the curve" with a log-likelihood ratio under an explicit noise model: per-band noise power from a running median, with the known distribution of STFT power under noise. Add a consistency test borrowed from gravitational-wave searches (the LIGO χ² veto): split each predicted curve into segments and check that each contributes its expected share.
- **Why it could help:** It removes the bias toward loud bands, long curves and high-traffic areas. A single loud transient crossing the curve, such as a bird call or a door slam, no longer earns a high score. It also yields a statistic that plugs straight into idea 7.
- **How to test:** On injections, measure how well true-hypothesis scores separate from decoy-hypothesis scores (AUC). Check that pure-noise scores follow the predicted null distribution with a QQ plot.
- **Effort:** Low to medium.
- **Main risk:** Gusty wind and passing traffic make noise non-stationary, so the noise model must adapt locally without absorbing the signal. Overlapping windows and harmonics make bins correlated, so the textbook null overstates significance; calibrate it on noise-only audio.

### 3. Decoy-traffic calibration and abstention

- **Idea:** Rerun the full search on decoy ADS-B traffic: other days at the same local hour and weekday, or real traffic translated to another region. The best decoy scores give the null distribution of "best score when the truth is absent". Report a global p-value or a target–decoy false discovery rate, and abstain when the real top score does not clear the decoys.
- **Why it could help:** It turns a rank into a confidence statement that already includes the look-elsewhere effect. Target–decoy FDR is standard in mass-spectrometry proteomics; time slides are standard in gravitational-wave searches.
- **How to test:** Among answers reported at an estimated FDR of 10% or less, check that 10% or fewer are wrong. Plot error rate against the fraction of recordings answered (a risk–coverage curve).
- **Effort:** Low to build; compute-heavy to run.
- **Main risk:** Decoys must match real traffic structure without containing the true answer. Scheduled turboprops repeat daily, so a 24 h slide can recreate a true match; use slides that break schedules or drop repeating flights. Decoy days also have different weather.

### 4. Localizability triage before searching

- **Idea:** From the measured curves, their uncertainties and the traffic density in the search region, compute two things up front. First, the expected number of chance matches; second, the Cramér–Rao bound on position the flybys could give at best. Add integrity checks: sample-rate mismatch, splices (background or hum phase discontinuities) and a moving recorder (stationary tones that drift).
- **Why it could help:** It explains failures before they happen and stops confident answers from two flybys over a continent. It also says which extra cue (a time window, a region) would make a recording solvable.
- **How to test:** Predicted localizability should rank test recordings by actual success (AUC), and its calibration can be plotted.
- **Effort:** Low to medium.
- **Main risk:** The bound is optimistic under model mismatch, and the chance-match rate needs a decent traffic model.

### 5. Side-channel time and region cues

- **Idea:** Extract mains hum (60 Hz and harmonics) and match its electric network frequency (ENF) trace against reference data such as FNET to recover recording time and the grid interconnection. Use soundscape cues as priors: bird species detections combined with seasonal range maps, periodical cicada broods, train horns. Check container metadata for creation times.
- **Why it could help:** Unknown time is the largest multiplier of the hypothesis space. Forensic ENF work uses hum to date recordings and to indicate which grid made them; there are three major grids in the continental US ([SWGDE](https://www.swgde.org/documents/published-complete-listing/09-a-001-swgde-electric-network-frequency-discussion-paper/)). Knowing time to an hour removes about 13 of the \~25 time bits.
- **How to test:** Record near powered equipment with GPS time and measure time-recovery error. Measure how often usable hum appears in blind recordings.
- **Effort:** Low to medium; the methods are mature.
- **Main risk:** Battery-powered outdoor recordings often lack hum. Recording length is the most important inherent factor for a unique ENF match ([Hua et al. 2024](https://doaj.org/article/dc6cd16fbf334eb7a0616f4e772303f3)), so short clips may not match. Species priors mislead during migration.

## Ideas, tier B: core statistical modelling

These replace the pipeline's decisions with a measurement model, a likelihood and a calibrated output.

### 6. Direct Doppler positioning on the raw ADS-B trajectories

- **Idea:** For each hypothesis (position, microphone height, clock offset), predict each flight's received frequency ratio f(t)/f0 from its actual interpolated ADS-B path, using the exact retarded-time equation and effective sound speed. Fit that to the observed ridge points, or directly to the whitened spectrogram, with each flight's source tone given a constrained, slowly varying model (idea 16) rather than a free constant. This is Doppler positioning with known emitters, the structure of the Argos system, which locates transmitters from Doppler shifts during satellite passes ([Lopez et al. 2014](https://manuscript.isc.ac/Inventory/49/67924.htm)).
- **Why it could help:** It drops the constant-velocity approximation entirely. Turns and climbs become information rather than noise, and a turn breaks the mirror ambiguity. A local Gauss–Newton step gives a covariance, so each candidate gets an error ellipse.
- **How to test:** Feed the same detected ridges to the existing (v, d, t0) matcher and to the direct fit. Compare position error overall and on recordings with turning or climbing aircraft. Check that error ellipses cover the truth at their nominal rate; one field test found Argos's own ellipses held under 25% of true locations ([Boyd & Brightsmith 2013](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3656847/)), a reminder to measure coverage.
- **Effort:** Medium.
- **Main risk:** ADS-B gaps and interpolation errors become the noise floor, so the trajectory needs its own uncertainty model (for example, a spline or Gaussian process between samples; idea 20). Per-hypothesis compute is higher, so use it to refine a coarse search.

### 7. One likelihood with soft association, clutter and missed detections

- **Idea:** Replace steps 3 and 4 with a single likelihood. Each detected curve comes either from one ADS-B flight or from clutter (untracked aircraft, vehicles, echoes) with intensity λ\_c. Each flight predicted near the location is detected with probability P\_d (idea 8) or missed. Sum over association hypotheses as in multi-target tracking (JPDA, PMHT, Poisson multi-Bernoulli). Add an explicit "no supported match" outcome (true flights missing, wrong day, location outside the search area). Put shared parameters (sound speed, wind offset, clock, sample-rate scale) at the recording level, and draw each aircraft's rpm from a type-specific prior: a hierarchical model.
- **Why it could help:** No single error is fatal: an unexplained curve or an unheard flight costs a finite penalty instead of a veto. It yields a posterior over location with credible regions. ADS-B coverage gaps are encoded honestly in λ\_c and P\_d, and pooling stops each curve from absorbing systematic errors on its own.
- **How to test:** Coverage of 50% and 90% credible regions; log posterior density at the true location versus the baseline. Corrupt inputs on purpose (add fake curves, delete ADS-B tracks) and plot success against the corruption fraction for this model and for the gated pipeline.
- **Effort:** Medium to high.
- **Main risk:** A wrong P\_d or λ\_c gives over- or under-confident posteriors. Association is combinatorial (use gating plus k-best assignments or Gibbs sampling), and the location posterior is multimodal (use sequential Monte Carlo, parallel tempering or nested sampling).

```latex
\frac{p(Z \mid x)}{p(Z \mid \text{all clutter})}
= \sum_{a \in \mathcal A}\;
\prod_{j \notin a}\bigl(1 - P_{d,j}(x)\bigr)
\prod_{(i,j) \in a} \frac{P_{d,j}(x)\,\ell(z_i \mid j, x)}{\lambda_c(z_i)}
```

Here Z is the set of detected curves, a an assignment of curves to flights (each used at most once), and ℓ the per-curve likelihood from idea 6. The product over missed flights assumes independent non-detections. Shared masking and propagation correlate them, so condition on a recording-level latent such as background level or refraction state.

### 8. A learned audibility model

- **Idea:** Fit P(detected | slant range, elevation angle, aircraft type, in-band background level, sound-speed gradient, hour, codec) with a calibrated classifier, such as a logistic GAM or boosted trees with isotonic calibration. Every ADS-B flight near a known recorder is a labelled heard/not-heard example. From historical tracks, also map ADS-B coverage probability by location and altitude, and the rate of untracked activity.
- **Why it could help:** It turns step 4 from a veto into a calibrated term in idea 7, and it captures refraction, background noise and coverage gaps from data.
- **How to test:** Reliability diagrams and Brier score on held-out sites, then a localization ablation. [AeroSonicDB](https://zenodo.org/records/8004108/latest) is a seed: ADS-B-triggered, human-verified clips with audible start and end marked.
- **Effort:** Medium.
- **Main risk:** It may not transfer across devices, codecs and regions. Annotators miss faint flybys, which biases P\_d low. Recordings from one site must stay within one split.

### 9. Weather-aware propagation

- **Idea:** Build effective sound-speed profiles from HRRR (CONUS) or GFS plus the nearest surface station. Compute travel times and audibility with 2D ray tracing or a parabolic-equation model. Correct barometric altitude with local pressure. Integrate over a forecast ensemble rather than trusting one forecast.
- **Why it could help:** It removes the speed and range bias from c, the approach/recede asymmetry from wind, and the altitude datum offset (\~8 m per hPa). It also gives idea 8 a physical shadow-zone feature.
- **How to test:** On known-location recordings, check whether fit residual asymmetry disappears, and whether inferred range matches ADS-B truth better. Then ablate on position error.
- **Effort:** Medium.
- **Main risk:** Boundary-layer forecast errors may be as large as the correction, and the gain may be small next to detection errors. Measure the error budget before investing.

### 10. Conformal prediction sets for location

- **Idea:** On a calibration set with known answers, record a nonconformity score for the true cell, such as its rank or normalised score among all cells. For a new recording, output every cell that passes the calibrated threshold. Split conformal prediction guarantees at least 1 − α marginal coverage if recordings are exchangeable.
- **Why it could help:** The coverage guarantee holds however wrong the physics is, unlike Bayesian credible regions. The output is honest: "it is somewhere in these 40 km²".
- **How to test:** Empirical coverage on a held-out split should match 1 − α. Report set area by difficulty stratum, and use per-stratum (Mondrian) conformal to check conditional coverage.
- **Effort:** Low to medium once a calibration set exists.
- **Main risk:** Exchangeability fails when new recordings come from other devices or regions. Sets may be uselessly large, which is honest but disappointing. Stable thresholds need a few hundred calibration recordings.

Ideas 16–20 come from the second brief you shared (its I04, I10, I06, I14 and I08), reworded and with my own assessments.

### 16. A constrained model for rpm (source-tone) variation

- **Idea:** Model each flight's log source frequency as a slow stochastic process, such as a random walk or Gaussian process with a few allowed regime changes (power reductions, governor steps). Learn the priors from data kept out of the localization test, such as close, clean flybys at known sites.
- **Why it could help:** It is the least assumption that keeps geometry identifiable while tolerating real rpm drift. It separates the Doppler transition (tens of seconds, set by d/v) from slower power changes.
- **How to test:** Inject pitch perturbations into synthetic flybys. On real manoeuvring flybys at known sites, check held-out-harmonic prediction and coverage of fitted ranges. Sweep the prior width and see whether the location moves.
- **Effort:** Medium to high.
- **Main risk:** Too flexible and it fits any geometry; too rigid and it reads power changes as range. Priors must come from outside the test set.

### 17. Leave-one-event-out prediction

- **Idea:** Fit location and time on all but one flyby, predict the held-out event's timing and curve, and repeat for every event. Report held-out log likelihood and how far the location moves.
- **Why it could help:** A true location explains events it was not fitted to; a coincidental match usually does not. It is a cheap posterior predictive check that needs no extra data.
- **How to test:** Compare held-out event scores at true and decoy locations, and how often the location jumps when one event is dropped.
- **Effort:** Low.
- **Main risk:** With two or three events there is little to hold out. Choosing which event to hold out after seeing results is cherry-picking, so hold out each one in turn.

### 18. Inverse-Doppler dewarping test

- **Idea:** For each candidate location and flight, resample the audio onto emission time using the predicted Doppler factor. Under the right hypothesis the tone and its harmonics become stationary narrow lines; score their sharpness and stationarity.
- **Why it could help:** It uses the whole waveform around the curve rather than a thin ridge. It is also the natural coherent matched filter for idea 11.
- **How to test:** Compare residual frequency variation and held-out-harmonic sharpness at true and decoy hypotheses, against the brightness-sum baseline.
- **Effort:** Medium.
- **Main risk:** Resampling artifacts, and rpm freedom can straighten the line under a wrong hypothesis. Reusing the same audio for detection and confirmation is not independent evidence.

### 19. Recording-clock drift and discontinuities

- **Idea:** Model reception time as t = b + a·τ (start time b, clock scale a), plus a small, penalised number of jumps for edits or dropped audio. Infer them jointly with location.
- **Why it could help:** It repairs gap inconsistencies from edited or dropped audio instead of letting them veto the truth.
- **How to test:** Inject known deletions, splices and drift into intact recordings, and measure recovery and localization.
- **Effort:** Medium.
- **Main risk:** Free time warps let unrelated flights fit. Keep jumps few and penalised, and prefer independent continuity evidence such as background level or hum phase.

### 20. Trajectories with uncertainty from archive metadata

- **Idea:** Fit each flight with a state-space smoother, such as a constant-turn-rate Kalman smoother, that uses position age, source (ADS-B, MLAT, rebroadcast) and quality fields. Propagate trajectory uncertainty into the predicted curves.
- **Why it could help:** Stale or interpolated points stop acting as spurious fingerprints, and idea 6 gets an honest noise floor.
- **How to test:** Inject gaps, stale repeats and biases into clean tracks, and measure curve-prediction error and localization.
- **Effort:** Medium.
- **Main risk:** Oversmoothing real manoeuvres, which are exactly the informative parts.

## Ideas, tier C: ambitious and cross-field

These borrow from radar, gravitational-wave astronomy, machine learning, astrometry and aeroacoustics; each is a project in itself.

### 11. Track-before-detect: search without a detection step

- **Idea:** For each hypothesis, predict every curve from the ADS-B data and accumulate whitened evidence straight from the spectrogram (idea 2's statistic), including flights too faint to detect alone. Search coarse-to-fine, blurring predicted curves at coarse resolution (tempering) so the true basin is wide, then sharpen. Borrow semi-coherent methods from continuous-wave gravitational-wave searches: integrate the tone's phase coherently over short segments, then combine segments incoherently.
- **Why it could help:** Radar track-before-detect recovers targets below single-frame thresholds by integrating along hypothesised tracks. Here the tracks are given by ADS-B, so each hypothesis is cheap to evaluate. Faint flybys stop being discarded, and detection errors cannot propagate.
- **How to test:** Plot localization success against injected SNR for track-before-detect and for detect-then-match, and find where each breaks.
- **Effort:** High (GPU compute, careful noise model).
- **Main risk:** Integrating weak evidence over more hypotheses raises false peaks, so it must be paired with idea 3. Real propeller tones have short phase coherence because of turbulence and rpm jitter.

### 12. A learned detector with ADS-B as the teacher

- **Idea:** Train a curve-segmentation network on synthetic flybys rendered with realistic physics (directivity, ground reflection, refraction, codecs, phone processing) injected into large real background libraries. Fine-tune on real recordings auto-labelled by ADS-B: at a known recorder, every nearby flight predicts where its curve should be. Output amortised posteriors over each curve's parameters, checked with simulation-based calibration (SBC).
- **Why it could help:** Detection is the documented failure point. A few fixed recorders give effectively unlimited real, labelled training data. Calibrated per-curve posteriors feed idea 7 directly.
- **How to test:** Precision and recall against ADS-B-derived truth on held-out sites and devices; SBC rank histograms; a downstream localization ablation.
- **Effort:** High.
- **Main risk:** The sim-to-real gap. The network may memorise site backgrounds, which leaks across splits. The teacher misses untracked aircraft, so some "no curve" labels are wrong. Labels made by the same matching code that is being evaluated are circular; adjudicate a subset independently.

### 13. Ground-reflection fringes and loudness as independent range constraints

- **Idea:** Fit the Lloyd's-mirror interference fringes (direct plus ground-reflected path) in the broadband spectrum, and the received level over time (spreading, atmospheric absorption, directivity). Lo, Perry and Ferguson modelled these fringes for a microphone near the ground and showed, with a Cramér–Rao analysis, that they support flight parameter estimation ([IEEE TAES](https://manuscript.isc.ac/Inventory/49/1267618.htm)). Fringe frequencies depend on microphone height and elevation angle, independently of the Doppler slope.
- **Why it could help:** It breaks the speed–range degeneracy, and it estimates microphone height (ground versus balcony), a nuisance that otherwise biases range.
- **How to test:** Record at known microphone heights with ADS-B truth. Compare range error from Doppler alone versus Doppler plus fringes, and empirical variance against the bound.
- **Effort:** Medium.
- **Main risk:** Fringes need broadband energy and fairly flat reflecting ground. Urban clutter and phones in pockets or on tables blur them. Level-based range is confounded by unknown source power and device gain. A version robust to real surfaces is probably high effort.

### 14. "Lost-in-space" matching: geometric hashing plus Bayesian verification

- **Idea:** For unknown time over a continent, index fingerprints of flyby tuples. For pairs or triples of ADS-B flights that one ground point could hear within a short window, hash quantities that do not depend on the clock offset: time gaps, range ratios, speeds, tone classes. Hash the recording's tuples the same way, retrieve candidate (location, time) pairs, and verify each with the full likelihood against a background hypothesis. Astrometry.net solves blind image pointing this way: it hashes star quads to propose a sky position and accepts one only if it passes a Bayesian decision test ([Lang et al.](https://arxiv.org/abs/0910.2233)).
- **Why it could help:** A grid over the continental US times a year is infeasible. Hashing turns it into retrieval plus verification, and the verification step controls false positives by design.
- **How to test:** Compare time-to-solution and false-positive rate against brute-force grid search on a region small enough for brute force, to measure recall.
- **Effort:** Medium to high.
- **Main risk:** Hash bins must tolerate measurement error: too fine misses the truth, too coarse floods verification. The index for a year of traffic is large, and it needs several reliably detected flybys. Time gaps are not exact invariants: each event's propagation delay depends on the unknown receiver position, so bins need that tolerance.

### 15. Acoustic fingerprints of aircraft for association

- **Idea:** Estimate each curve's rest-frame tone, harmonic amplitude pattern, blade-pass to engine-firing ratio, and twin-engine beating, and turn them into a likelihood over aircraft type. Blade-pass frequency is rpm × blades / 60: 2 blades at 2,400 rpm gives 80 Hz; 3 blades at 2,700 rpm gives 135 Hz. Use this in idea 7 so that a curve with 3-blade structure does not match a 2-blade type.
- **Why it could help:** The rest-frame tone is currently a discarded nuisance, but it is the aircraft's voiceprint. It is estimated only jointly with geometry, so it helps most when rpm priors are tight (idea 16). Better association attacks the dominant error in dense traffic: matching the right curve to the wrong flight.
- **How to test:** Type-classification accuracy on ADS-B-labelled flybys; then association accuracy and localization.
- **Effort:** Medium.
- **Main risk:** Rpm varies with flight phase and prop governors, many types share engine and prop combinations, and type databases have errors. The gain may be modest.

Also considered, briefly: adding helicopters and low jets as sources; an explicit moving-recorder model; and a population-density prior, which helps only if test locations are drawn the same way, and so must be reported separately.

## Evaluation: how to know an idea actually helps

Measure every idea on one frozen, blinded set of real recordings with known location and time. Compare paired against the baseline, count abstentions, and check that stated confidence matches observed accuracy.

### Building the test set

1. **Synthetic (debugging and identifiability only).** Render flybys from real ADS-B traffic at random locations, inject them into real background recordings from other sites, and pass them through real codec chains. Give each failure mode a knob: wind, turns, codec, fraction of missing ADS-B tracks, clutter rate. Never report these numbers as performance.
2. **Purpose-built field recordings (the core).** Choose sites stratified by environment (urban, suburban, rural), distance to the nearest general-aviation airport (under 5, 5–20, over 20 km), terrain, season and hour. Use two or three phone models plus one reference microphone, with GPS time and position. Co-locate cheap 1090 and 978 MHz receivers so you can separate method errors from ADS-B coverage errors. Include negative controls with no aircraft at all.
3. **Found recordings with metadata.** Xeno-canto's API returns latitude, longitude, date and time per recording ([API notes](https://xeno-canto.org/article/153/preview)); filter for US recordings with audible aircraft. Caveats: times are local and rounded, coordinates are sometimes approximate, recordists often high-pass filter, licences vary, and downloads now need an API key ([xenocanto-api](https://pypi.org/project/xenocanto-api/)).
4. **Detector and audibility training data.** [AeroSonicDB](https://zenodo.org/records/8004108/latest) provides ADS-B-triggered, human-annotated clips, including no-aircraft clips. It appears to come from a single airport-adjacent site, so use it for training, not for localization tests.

**Size.** To detect a gain from 30% to 45% success with 80% power at α = 0.05 in a paired (McNemar) design, assuming 20% and 5% discordant pairs, you need about 85 recordings. A 10-point gain (15% vs 5% discordant) needs about 155. Plan 150–200 test recordings across at least 30 sites. Recordings cluster by site, so the effective sample size is smaller; use a cluster bootstrap.

### Splits and blinding

- **Group by site and by day.** No site or day appears in both development and test. Keep test sites several kilometres from development sites, so audibility models cannot memorise local acoustics. Keep overlapping crops, transformed copies and recordings of the same flyby together. Hold a separate calibration split for ideas 3 and 10.
- **A third party holds the answers.** The developer receives audio only, plus whatever the evaluation track allows (time, search area). Pre-register metrics, thresholds and the search-area protocol, and evaluate each frozen version once. Log every run so the number of attempts is visible.
- **No unblinded human curve-picking.** If a person marks curves on test data, they must not see ADS-B data or the answer, and every manual step is logged.
- **Separate evaluation tracks.** Report separately for (A) a city with known time, (B) a state with known time, (C) the continental US with known time, and (D) the continental US with unknown day. Their information budgets differ by more than 30 bits. Cross these with archive quality (clean, gaps, true aircraft missing) and with the true location inside or outside the search area.

### Metrics

- **Point accuracy:** the full error-distance distribution (median, 90th percentile) and success within 0.5, 2, 10 and 100 km, over all recordings.
- **Selective prediction:** a risk–coverage curve, error rate against the fraction of recordings answered. Once the system can abstain, this is the headline metric.
- **Probabilistic quality:** log posterior density at the true location (a proper scoring rule), coverage of 50% and 90% regions against nominal, and region area. The goal is the sharpest regions subject to calibration.
- **Search efficiency:** area inspected, in score order, before reaching the truth.
- **Components:** detection precision and recall against ADS-B truth; per-curve parameter errors and their z-scores; association accuracy; time-recovery error.
- **Null tests:** the confident-answer rate on no-aircraft recordings, on decoy traffic, and on a search area that excludes the truth. All three should mostly produce abstentions. Zero false localizations in 100 independent negatives still allows a rate up to about 3% (95% upper bound), and correlated negatives weaken that further.

### Oracle diagnostics and stage-wise survival

Before changing the scorer, log after every filter whether the true location and the true flight assignments survive. Then rerun with one piece of truth supplied at a time:

- **Verified curves supplied:** isolates detection failures.
- **Correct flight assignments supplied:** isolates association failures.
- **True location supplied:** tests forward-model fidelity, i.e. whether predicted curves match the audio.
- **True recording time supplied:** isolates clock and time-search ambiguity.

These are diagnostic upper bounds, not deployable performance. They test the working hypothesis directly: if the truth survives every filter and still loses at final scoring, hard gating is not the main problem.

### Baselines and comparisons

- **Prior-only baselines:** the centre of the search area, the densest propeller-traffic cell, and the nearest general-aviation airport. In a city-sized search these may already land within a few kilometres.
- **The existing pipeline**, frozen as published.
- **Ablations:** add one idea at a time to the baseline, and remove one at a time from the full system.
- **Paired statistics:** McNemar for success rates; a paired cluster bootstrap over sites for error distributions and log scores. Treat development results as exploratory and confirm on test, or correct for the number of ideas tried (Holm).

### Ways to fool ourselves, and the guard for each

- Tuning on test → frozen, one-shot test set.
- Spatial or temporal leakage → grouped and spatially blocked splits.
- Dropping hard cases → every recording is reported; "nothing heard" counts as an abstention.
- Synthetic optimism → synthetic results only for identifiability; measure the sim-to-real gap explicitly.
- The prior doing the work → always report prior-only baselines and results under a flat prior.
- Simpson's paradox → per-stratum results by track, flyby count, SNR and environment.
- ADS-B coverage confounding method quality → run each recording with network data and with the local receiver's data.
- Metadata leakage → strip file names, timestamps and container tags before the system sees a file.

* Inverse crime (simulating with the inference model itself) → make the generator richer than the model: rpm drift, turns, multipath, codecs.
* Circular labels (audio-to-flight truth assigned by the matcher under test) → adjudicate independently or mark as uncertain.
* Counting adjacent grid cells as separate top-K hits → count distinct geographic modes.
* Ignoring cost → report runtime, memory, archive volume and manual effort, at matched compute budgets.

One line on ethics: use consented recordings, screen out speech, and do not publish exact private locations, since the same capability can locate people.

## Top 3 ideas and why

After comparing with the second brief, I keep the same three, merged with its rpm and diagnostic ideas, and add a step zero.

0. **Instrument and run oracles first.** Log truth survival after every filter and run the four oracle conditions in the evaluation section. It is cheap and shows which of the ideas below matters for your recordings.
1. **Calibration and honesty (ideas 3 and 17, then 10).** Decoy-traffic nulls, leave-one-event-out prediction and abstention. These fix "top rank = answer" and let the system say "not localizable", even before raw accuracy improves.
2. **Measurement model (ideas 6, 16 and 20).** Fit the actual, uncertain ADS-B trajectory with a constrained rpm model. Real trajectories remove the constant-velocity bias near airports. Without rpm constraints, though, curve shape does not identify range, which is the main correction the second brief made to my plan.
3. **Joint soft association (ideas 7 and 8).** One likelihood with clutter, learned audibility, correlated non-detections and an explicit no-match outcome. Start with a robust mixture (each curve is some flight or clutter), then move to full assignment sampling. Defer detailed weather and multipath modelling until the oracles show the forward model is the bottleneck.

In parallel, start the purpose-built field recordings with local ADS-B receivers. Without them, none of the three can be validated. If your recordings often contain mains hum, idea 5 (ENF timing) may be the single biggest win, so check how often hum appears before deciding.

## Sources

Numbers not listed here (Doppler swing, range sensitivity, hypothesis counts, sample sizes) are my own calculations from standard formulas.

- [Ferguson 1992, single-microphone altitude and speed of propeller aircraft (JASA 92:1403)](https://synapsesocial.com/papers/W2001852194): background on the flyby fit.
- [Lo, Perry & Ferguson, flight parameters from the acoustical Lloyd's mirror effect (IEEE TAES)](https://manuscript.isc.ac/Inventory/49/1267618.htm)
- [Lopez et al. 2014, Argos Doppler location with multiple-model Kalman filtering](https://manuscript.isc.ac/Inventory/49/67924.htm)
- [Boyd & Brightsmith 2013, error properties of Argos locations](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3656847/)
- [Lang et al., Astrometry.net: blind astrometric calibration](https://arxiv.org/abs/0910.2233)
- [SWGDE, electric network frequency discussion paper](https://www.swgde.org/documents/published-complete-listing/09-a-001-swgde-electric-network-frequency-discussion-paper/)
- [Hua et al. 2024, factors affecting forensic ENF matching](https://doaj.org/article/dc6cd16fbf334eb7a0616f4e772303f3)
- [Copernicus DEM GLO-30 dataset page (DSM, EGM2008 heights)](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_DEM_GLO30)
- [Federal Register, 15 June 2020 (1090ES and 978 MHz UAT links)](https://www.govinfo.gov/content/pkg/FR-2020-06-15/pdf/2020-12849.pdf)
- [AeroSonicDB: ADS-B-labelled aircraft audio (Zenodo)](https://zenodo.org/records/8004108/latest)
- [Xeno-canto API notes](https://xeno-canto.org/article/153/preview) and [xenocanto-api package](https://pypi.org/project/xenocanto-api/)
- [Hermes aircraft-doppler-geolocation plugin docs](https://hermes-agent.nousresearch.com/docs/plugins/aircraft-doppler-geolocation): an open-source implementation with documented limitations; not necessarily the one you described.
- [TechRadar on a related Doppler-geolocation demonstration](https://techradar.com/computing/cyber-security/youtuber-discovers-aircraft-noise-trick-that-can-geolocate-your-videos-to-within-100m-doppler-effect-pinpoints-locations-from-just-60-seconds-of-audio): context.

* [OpenSky state vector field definitions (time\_position, last\_contact, position\_source)](https://metacpan.org/pod/OpenSky::API::Core::StateVector)
* [adsb.lol historical data](https://www.adsb.lol/docs/open-data/historical/): daily per-aircraft trace files written by readsb.
* The second brief you shared ("Aircraft-audio geolocation: agent research brief"): source of ideas 16–20 and the oracle diagnostics.
