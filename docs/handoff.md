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

## State on 2026-11-10 (third session)
- Full v6 search, 10 cases (`results/e5c_runs/cases_dense_v6_bound.jsonl`): 3 located (LA, Wichita, New York, all
  within 230 m), 7 best guesses within 2 km. The 30 v6 nulls are running (`bash scripts/rerun_evals.sh v6_bound`,
  resumable; relaunch the same command after a container restart).
- Audit of v6: `docs/audit_v6.md` (verdict rule, probe stage, hypothesis count, score model, risks, next steps).
- **v6.1 is prepared but not applied**: `docs/pending_v6_1.patch`. Do not touch `earshot/*.py` or
  `scripts/tbd_search.py` while the v6 nulls run (checkpoints are keyed by a hash of those files). Contents:
  verdict by the lead over the best distinct other place; out-of-window timing mass neutral; shadowed and edge
  aircraft left out; local search also around the top 5 by first-pass rank; `earshot.adsb.load_box` (reads only
  the box of the day archive: 0.4 GB instead of 4 GB, same segments); 4 searches at a time in `rerun_evals.sh`;
  `p_strict` (reachable count) reported next to `p_value`.
  Checked in a scratch copy: tests pass; Seattle located at 72 m (score 39.4, lead 31.5); truth scores of
  Dallas / Phoenix / Denver / New York unchanged within 0.1 (17.1, 18.6, 13.8, 20.3): those cases lack evidence.

## Next steps
1. When the v6 nulls are done: summarise them, then `git apply docs/pending_v6_1.patch`, `python -m pytest tests -q`,
   delete the patch file, commit, and `bash scripts/rerun_evals.sh v6_1` (10 cases + 30 nulls, frozen code).
2. Held-out cases (T18, 40 cases) with the code frozen; then T11 (Eclipse real blind test).
3. Tests that would change the plan (`docs/audit_v6.md` 5.2): refit detection, chance rate and timing on real
   Eclipse recordings with our own detector; calibrate on the recording itself (its own chance rate; the same
   search on other days' traffic as the null); the real recording with its known timestamp.
4. Later: graded detection strength (worth +1 to +3 per strong detection, needs a larger null sample), penalty
   for unexplained strong sweeps (T10), a ridge as output for single-aircraft cases, exact loudness term.

Findings: `docs/data_science.md`. Intern tasks: `docs/intern_tasks.md`, `docs/intern_tasks_next.md`.
Privacy: never commit audio, ADS-B data, or the user's recording results or coordinates (`results/user_rec/` is gitignored).
