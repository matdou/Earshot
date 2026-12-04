# Handoff

State on 2026-12-02, branch `matdou/contrast-detector`. The long chronological log that used to be here is in git
history (`git show 80c5291:docs/handoff.md`); measurements are in `data_science.md` (synthetic and Eclipse work) and
`lab_notebook.md` (YouTube / NYC and A2O work).

## Start here
1. `../README.md`: what Earshot is, install, tests, the two commands (`verify`, `locate`), headline results.
2. `README.md` in this folder: which doc is which. `doppler.md`: how the Doppler test works, in a page.
   `ablation_offset.md`: why there is no per-aircraft clock offset (except propellers).
3. `../scripts/README.md` and `../results/README.md`: what each script and results folder is.
4. Rules below, then `python -m pytest -q` (about 20 s) before every push (`../CONTRIBUTING.md`), and the detection
   benchmark before any change to the detector.

## Goal
Given a recording and its start time, say whether it was made at a claimed place (`verify`) or find the place in
a box of a few km (`locate`), with a p-value measured on that recording, from public ADS-B only. Honest (false
claims supported at most 5 % of the time) and data based (every number is a fitted distribution). Course project
of ORCS E4200 (count, timing and choice models, A/B tests, bandits).

## Code
- `earshot/`: `locate.py` (the score; `detector="legacy" | "contrast"`), `contrast.py` (local-contrast tonal
  test, Numba kernel + numpy reference; per-class settings, `contrast.use("v1" | "v2" | "v2.1")`, default v2.1; `z_at` = z of one pass at given clock offsets, `FAR` / `WRONG` / `CLASSES`),
  `evidence.py` (likelihood ratios, fitted laws), `kernel.py`, `numba_grid.py` (compiled loops), `cli.py`,
  `nnumber.py` (US registration from the ICAO address), `datasets.py` (one loader per real dataset, `nyc`, `a2o`,
  `eclipse`, all returning spectrogram, tracks, microphone, true start; ground-truth clocks in committed tables:
  `results/youtube_nyc20/clocks.csv`, `results/a2o_clock/loho_clocks.json`, `results/eclipse_compare/found_gt.csv`; `units` / `load` / `bench_thresholds` for the benchmark scripts),
  `adsblol.py` (stream a day of the adsb.lol archive into a parquet), and the inputs (`audio`, `loudness`, `adsb`, `traffic`,
  `physics`, `terrain`, `score.predict_curve`).
- Contrast detector v2: one clock per recording (no per-aircraft offset) except propellers (+-4 s, as v1); jets:
  frames within +-6 s of closest approach, 8 Hz frequency blur, f0 300-3800 Hz, one line; helicopters: +-40 s,
  6 harmonics; propellers: as v1 plus the line required on both sides of closest approach.
- Contrast detector v2.1 (default since 2026-12-04): v2 with one clock per recording for every class (no prop slack:
  a shift in time is a slide along the track) and helicopters judged within +-60 degrees of closest approach. Chosen
  on NYC by `scripts/ring_test.py` (heard at the true point vs points 250 / 500 / 1000 m away): props 500 m leak
  65 % -> 46 % for detection 73 % -> 71 %, helicopters 49 % -> 38 % for 77 % -> 76 %, jets unchanged. One mode for
  both questions: the location map is `verify` at every cell (`scripts/eclipse_place.py`).
- `scripts/`: evaluations and studies, one per results folder; `scripts/archive/`: finished studies and the old
  detector's NYC chain (still importable, not maintained). `scripts/archive/viewer_build.py` + `scripts/archive/viewer/` (archived):
  HTML viewer (rolling spectrogram, Doppler curves, map, audio) of one stream.

## Detection benchmark (run it before changing the detector)
`NUMBA_NUM_THREADS=1 python -I scripts/bench_detection.py --procs 4 --check` (about 1 h on 4 cores): 6 NYC streams
and 113 A2O hours at exact sensor positions (raw audio: `scripts/a2o_raw.py`; A2O clocks per recording, leave one
hour out: `scripts/a2o_clock.py`). Share of close low passes detected per dataset and class at 5 % false alarm, v1
vs v2; FAIL if a class (>= 30 passes) loses more than 2 points or NYC jets fall under 40 %
(`benchmarks/detection_floor.json`). Current: NYC jets 19.5 % -> 44.8 %, NYC helicopters 70.4 % -> 76.7 %,
propellers 73.4 % (NYC, unchanged) and 77.7 % -> 79.6 % (A2O); PASSED (`results/bench/detection_v1_v2_jet_prop_rotor.json`).

## Numbers (current)
- Rendered recordings: 3 % false claims supported (9 of 300); verify 10 of 10; locate 10 of 10 at the true start
  (median 152 m).
- Eclipse Soundscapes (14 public sites, 4 h each): 5 placed, 4 within 500 m of the volunteers' coordinates.
- NYC railcam (20 YouTube streams, 186 h, true building known; `results/youtube_nyc20/streams.csv`):
  - one clock per stream scanned over +-30 min finds the clock on 18 of 20 streams (the two failures have 4 and 7
    aircraft); clock errors of 5-16 s and 108 s found and corrected.
  - audio alone places the camera within 280 m on 17 of 20 streams; pooled over the 20, 158 m (precision about
    150 m; `found_gt.csv`, `pooled_position.json`).
  - likelihood-ratio score (missed passes count against the claim) beats the count for 1-2 h recordings; decision
    rule out of sample: false claims supported 5.3 % at 1 h, 0 % from 2 h (`llr_decision.json`). Computed with
    detector v1; to redo with v2.
- A2O (6 sites, exact sensor coordinates shared by the observatory, internal use only): blind placement works only
  at the busiest site (Samford); elsewhere too few aircraft (`results/a2o_place/`).

## Running things
- Data (never in git, under `data/`): ADS-B days (`scripts/fetch_adsblol_day.py`), AeroSonicDB clips (Zenodo
  10215080) for rendering, Eclipse audio (`scripts/fetch_eclipse_audio.py`), YouTube audio and caches under
  `data/youtube/` (camera positions in `data/youtube/cams.json`), A2O raw audio `data/a2o/raw/` and exact
  coordinates `data/a2o/sites_exact.json` (never in git, never published).
- YouTube now asks for a sign-in ("not a bot") from cloud containers: download on your own machine
  (`yt-dlp --cookies-from-browser`).
- Cloud containers: 4 cores, restarts every few hours; keep long jobs resumable, use `--procs 4` and
  `NUMBA_NUM_THREADS=1`.

## Rules
- Never commit audio or ADS-B data. A2O exact coordinates stay in `data/`; results give offsets in metres.
- A change to the detector must pass `scripts/bench_detection.py --check`; a change to the score must leave
  `full_score` values unchanged unless that is its purpose; then refit (`scripts/fit_likelihoods.py`) and rerun the
  evaluations.

## Next steps
1. Rerun detection with v2 out to 5 km (NYC and A2O), keeping aircraft type and registration per pass.
2. Fit the detection model on it: aircraft type (random effect), log distance, day effect (+ site); then redo Λ,
   the duration curve and the decision rule with v2.
3. Jets: try a shorter-window spectrogram (1024 samples) instead of the 8 Hz frequency blur; keep it if the benchmark
   is at least as good.
4. Cross-aircraft exclusion (a line explained by another tracked aircraft at the same time) against the strongest
   false detections.
5. A finer f0 grid (about 0.5 %) for propeller and helicopter harmonics.
