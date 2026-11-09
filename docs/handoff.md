# Handoff (for the next session)

State on 2026-11-09 (second session). Everything below is committed on branch `claude/keen-johnson-npwf7r`.

## Done this session
- v5 null runs finished: 30 of 30 (`results/e5c_runs/negatives_v5_probe.json`). Analysis in
  `docs/data_science.md` section 4.1, by `scripts/null_calibration.py`. Result: null scores max 18.9 (all top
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

## Next steps
1. Full v6 search on the 10 cases (`scripts/e5_blind_synthetic.py`, new TAG) and the 30 nulls: does Seattle (truth
   scores 38.7) get found? Search cost went up (9 timing shifts per prop): profile, maybe shifts only for props
   within ~5 km.
2. Shortlist recall (Seattle, Denver: the true area never reaches the refined candidates).
3. Merge T18 (40 cases) and run them with the code frozen; then T11 (Eclipse real blind test). On real data, check
   the detection curves (fitted on renders) against Eclipse labels (T5) and refit if they differ.
4. Remaining v6 list: random start jitter in `benchmark.py`; penalty for unexplained strong sweeps (T10, the tonal
   analogue of the point-process term); render-and-compare final check (`scripts/simulate_compare.py`).

Findings: `docs/data_science.md`. Intern tasks: `docs/intern_tasks.md`, `docs/intern_tasks_next.md`.
Privacy: never commit audio, ADS-B data, or the user's recording results or coordinates (`results/user_rec/` is gitignored).
