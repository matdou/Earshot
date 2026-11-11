# Handoff (for the next session)

State on 2026-11-09 (second session). Everything below is committed on branch `claude/keen-johnson-npwf7r`.

## Done this session
- v5 null runs finished: 30 of 30 (`results/e5c_runs/negatives_v5_probe.json`). Analysis in
  `docs/data_science.md` section 4.1, by `scripts/history/null_calibration.py`. Result: null scores max 18.9 (all top
  nulls are loudness-term matches in busy jet airspace); a floor "score > 20" keeps the 3 correct located cases
  and rejects all 30 nulls; the old tail-fit verdict gave 1 false located in 30.
- New machine setup is now scripted:
  - `scripts/fetch_adsblol_day.py DAY 24,50,-125,-66 data/adsb_YYYYMMDD_conus_low.parquet 15000` for
    2025.07.15, 2025.07.12, 2025.01.15 (retries 5xx now; GitHub's release CDN gave 504s for ~20 min, a loop that
    retries every 5 min got through). Delete `data/adsblol_2025/*.tar.??` afterwards.
  - AeroSonicDB background clips (needed by `synth_recording.py`):
    `curl -L -o data/aerosonicdb/audio.zip https://zenodo.org/api/records/10215080/files/audio.zip/content`,
    then `unzip 'audio/0/*'` inside `data/aerosonicdb` (1,270 clips) and delete the zip.
  - `scripts/render_e5_cases.py data/adsb_20250715_conus_low.parquet results/e5c --cases 10` re-renders the
    case audio (spec.npz, loudness.npz); all 10 matched the committed truth JSON.
  - `negatives.py` skips another-day runs whose parquet is missing (rerun with `--resume` later).
- Run long jobs as Bash `run_in_background` tasks. Do not wait on `pgrep -f PATTERN` from a shell whose own
  command line contains PATTERN (it matches itself and never ends).
- `git config user.name "Mathis Doutre"`, `user.email mathis.doutre@gmail.com`.

## v6 (done, later in the same session): honest likelihood ratios + union-bound verdict
See `docs/data_science.md` 4.2. Score terms in `earshot/evidence.py` (point-process loudness, fitted detection
curves, Laplace timing law with prior-averaged shifts, chance rate by range); verdict `earshot.verdict.bound_verdict`
(p = N exp(-score), located needs > 20.1 for 60 km / +-1 h). Re-scoring the v5 runs: 0 of 30 nulls located (max 9.9),
3 of 10 cases located (all correct), honesty check passes. Fits: `scripts/fit_likelihoods.py`,
`scripts/timing_error_law.py` (params in `results/likelihood_fit/`; fit cases `results/e5fit`, cases 100-119,
re-render with `scripts/render_e5_cases.py ... --first 100 --cases 20`). Fast check: `scripts/quick_check.py CASE_DIR`.

## State on 2026-11-10 (third session)
Current code: **v6.2** (commit c2190b6). On the 10 cases: 5 located, all within 262 m (LA, Chicago, Seattle,
Wichita, New York), 2 ambiguous within 210 m (Phoenix, Dallas), 3 no match. On the 30 nulls: 0 located, highest
score 13.1 against 20.1. `docs/data_science.md` 4.3-4.5; audit in `docs/audit_v6.md`.
- v6 (full search): 3 located; nulls max 13.8.
- v6.1 (after the audit): verdict by the lead over the best distinct other place; out-of-window timing mass
  neutral; shadowed and edge aircraft left out; local search also around the top 5 by first-pass rank;
  `earshot.adsb.load_box` (0.6 GB per search instead of 4 GB, 4 at a time); `p_strict` next to `p_value`.
  5 located; nulls max 15.3.
- v6.2: the chance rate of the tonal test is measured on each recording (`tbd_search.calibrate_chance`, ~3 min
  per search), because it differs by a factor 0.2 to 9 between recordings (`scripts/chance_by_recording.py`).
  Same 5 located; nulls max 13.1.
- Running a batch: `bash scripts/rerun_evals.sh TAG` runs the 10 cases and stops (~1.5 h); then
  `bash scripts/rerun_evals.sh TAG 12` runs 12 null runs per call (a background task may run 2 h at most; each
  call resumes). While a batch runs, do not edit `earshot/*.py` or `scripts/tbd_search.py` (checkpoints are
  keyed by their hash); the `timings.json` files change every minute, so
  `git ls-files 'results/negatives/*/timings.json' 'results/e5c/*/tbd/timings.json' | xargs git update-index --skip-worktree`
  before, and `git ls-files -v | grep '^S' | cut -c3- | xargs git update-index --no-skip-worktree` after.

## Later the same day: one front door, two easier questions
- `python -m earshot verify | locate` (`earshot/cli.py`, README). The method moved to `earshot/locate.py`
  (`search(a)` is the pipeline; `scripts/tbd_search.py` is the batch wrapper). `scripts/README.md` sorts the 54
  scripts into use / evaluate / fit / studies / history.
- Verify: 10 of 10 true claims supported, 4 of 1,780 false claims supported (`scripts/verify_eval.py`).
- Locate with a timestamp (+-5 s): 7 of 10 located, all within 280 m; 30 nulls "no match" (max 6.9, needs 13.5).
  Runs: `e5_blind_synthetic.py ... --time-tol 5`, `negatives.py ... --time-tol 5`.
- `docs/data_science.md` 4.6. Intern tasks T21-T25 in `docs/intern_tasks_next.md`.

## 2026-11-11: real recordings, and a confidence measured on the recording
- Intern PRs #15-#25: T9, T12, T22, T23 merged; the other seven not reviewed. T22 (40 held-out rendered cases,
  timestamp mode): 16 located correctly, 2 located 1.2 and 2.3 km off, 7 ambiguous, 15 no match; verify 34 of 40.
  T23 / T9 (Eclipse) are not valid tests: the site coordinates are volunteer-entered and km off
  (`docs/data_science.md` 4.7, `results/real_passes/`).
- Real data is on disk only (not in git): `scripts/fetch_eclipse_audio.py` (first hour of 14 Eclipse sites),
  `data/adsb_20240408_conus_low.parquet`; one phone recording with an exact position in `results/user_rec/`.
- New confidence: `earshot.cli.rank_pvalue` (verify) and `locate_ranked` (locate with `--time`): the claim or the
  best place is ranked against wrong times / places on the same recording. Ranked statistics also count the
  strength of a find (`earshot.locate.GRADE`). The union-bound verdict remains for blind searches (`--from/--to`)
  and with `--bound`. Check on rendered cases: `scripts/rank_eval.py` (10 of 10 true, 4 of 120 false supported;
  run before GRADE was added: rerun it).
- Phone recording: verify supported, p = 0.007; locate best place ~200 m from the truth, p = 0.1.

## Next steps
1. Real recordings (T23, or do it directly): the 14 Eclipse pilot sites, first 30 min of each daytime WAV
   (`scripts/eclipse_pilot.py` `extract_wav_excerpt` reads it from Zenodo by range request, ~150 MB per site),
   ADS-B of 2024-04-08 (`fetch_adsblol_day.py 2024.04.08 24,50,-125,-66 data/adsb_20240408_conus_low.parquet 15000`),
   then `python -m earshot verify` at each site (clock offsets in `results/eclipse_pilot/recorder_offsets.csv`;
   two recorders are ~50 s off, so also `--time-tol 60`) and at false claims. Use a generic User-Agent.
2. Held-out cases (T22): 40 new recordings, the three modes, code frozen.
3. The user's own recording: `python -m earshot verify` with its timestamp (one tracked flyby: enough to verify,
   not to locate).
4. Later: explain figure from the command line; graded detection strength; penalty for unexplained strong sweeps
   (T10); a ridge as output for single-aircraft cases; strict count as the verdict if wanted.

Findings: `docs/data_science.md`. Intern tasks: `docs/intern_tasks.md`, `docs/intern_tasks_next.md`.
Privacy: never commit audio, ADS-B data, or the user's recording results or coordinates (`results/user_rec/` is gitignored).
