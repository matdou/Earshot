# Handoff

State on 2026-11-24, branch `main`. The long chronological log that used to be here is in git history
(`git show 80c5291:docs/handoff.md`); measurements are in
`data_science.md` (synthetic and Eclipse work) and `lab_notebook.md` (YouTube / NYC work).

## Start here
1. `../README.md`: what Earshot is, install, tests, the two commands (`verify`, `locate`), headline results.
2. `README.md` in this folder: which doc is which. `doppler.md`: how the Doppler test works, in a page.
3. `../scripts/README.md` and `../results/README.md`: what each script and results folder is.
4. Rules below, then `python -m pytest -q` (about 20 s) before every push (`../CONTRIBUTING.md`).

## Goal
Given a recording and its start time, say whether it was made at a claimed place (`verify`) or find the place in
a box of a few km (`locate`), with a p-value measured on that recording, from public ADS-B only. Honest (false
claims supported at most 5 % of the time) and data based (every number is a fitted distribution). Course project
of ORCS E4200 (count, timing and choice models, A/B tests, bandits).

## Code
- `earshot/`: `locate.py` (the score; `detector="legacy" | "contrast"`), `contrast.py` (local-contrast tonal
  test, Numba kernel + numpy reference), `evidence.py` (likelihood ratios, fitted laws), `kernel.py`,
  `numba_grid.py` (compiled loops), `cli.py`, and the inputs (`audio`, `loudness`, `adsb`, `traffic`,
  `physics`, `terrain`, `score.predict_curve`).
- `scripts/`: evaluations and studies, one per results folder. `scripts/viewer_build.py` + `scripts/viewer/`:
  HTML viewer (rolling spectrogram, Doppler curves, map, audio) of one stream.

## Numbers (current)
- Rendered recordings: 3 % false claims supported (9 of 300); verify 10 of 10; locate 10 of 10 at the true start
  (median 152 m).
- Eclipse Soundscapes (14 public sites, 4 h each): 5 placed, 4 within 500 m of the volunteers' coordinates.
- NYC railcam (20 YouTube streams, 186 h, true building known), contrast detector, heard = tonal line only:
  - 900 of 2,733 close low passes heard, 757 above chance (clock of each hour fitted on the other hours, ±1 s).
  - verify 17 of 20 streams, null 3 of 40.
  - audio alone puts the camera at a median 100 m from the building per stream (71 m pooled), clock to ±0.5 s.
  - false detections: 9.3 % at a wrong place and the right time (5 % aimed); requiring the Doppler slope (the
    curve must beat a flat line) is the only remedy that helps (618 vs 584 detections at 1.9 %), not yet adopted.
  - broadband loudness (`loud_mid`) is not counted as heard: it adds nothing for rotors and props, some signal
    for jets.

## Running things
- Data (never in git, under `data/`): ADS-B days (`scripts/fetch_adsblol_day.py`), AeroSonicDB clips (Zenodo
  10215080) for rendering, Eclipse audio (`scripts/fetch_eclipse_audio.py`), YouTube audio and caches under
  `data/youtube/` (camera positions in `data/youtube/cams.json`, untracked).
- Evaluations: `rank_eval.py --grade` (verify), `locate_eval.py`, `eclipse_joint.py --site N`, NYC:
  `youtube_nyc_contrast.py`, `youtube_nyc_verify.py`, `youtube_nyc_jointfit.py`, `youtube_nyc_falsedet.py`.
- Cloud containers: 4 cores, restarts every few hours; keep long jobs resumable, use `--procs 4` and
  `NUMBA_NUM_THREADS=1`.

## Rules
- Never commit audio or ADS-B data. Site coordinates: public results give offsets in metres, not positions.
- A change to the score must leave `full_score` values unchanged unless that is its purpose; then refit
  (`scripts/fit_likelihoods.py`) and rerun the evaluations.

## Next steps
1. Adopt the Doppler-slope requirement in `earshot/contrast.py`; validate on held-out streams.
2. Test the contrast detector on another video (another camera, other traffic).
3. Five NYC streams have a clock 5-8 s off their jet estimate (oViq, HYJZ, i5YO, BL8Y, YmNC): look at them.
4. Use the contrast detector in `locate` (blind search) and wire `numba_grid.parallel_grid_flight_zs` into it.
5. Course models still to do: beta-binomial chance rate per recording, multinomial choice of the cell,
   bandit search order.
