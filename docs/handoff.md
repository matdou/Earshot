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
- Full v6 search: 10 cases (3 located, all within 230 m; 7 best guesses within 2 km) and 30 nulls (30 "no match",
  highest score 13.8 against 20.1). `docs/data_science.md` 4.3.
- Audit of v6: `docs/audit_v6.md`. **v6.1 applied** (commit e121d12): verdict by the lead over the best distinct
  other place; out-of-window timing mass neutral; shadowed and edge aircraft left out; local search also around
  the top 5 by first-pass rank; `earshot.adsb.load_box` (0.4 GB instead of 4 GB per search, 4 at a time);
  `p_strict` next to `p_value`.
- v6.1 batch (frozen code): `bash scripts/rerun_evals.sh v6_1` runs the 10 cases and stops; then
  `bash scripts/rerun_evals.sh v6_1 12` runs 12 null runs per call (a background task may run 2 h at most; each
  call resumes). While a batch runs, do not edit `earshot/*.py` or `scripts/tbd_search.py` (checkpoints are
  keyed by their hash), and `git update-index --skip-worktree` is set on the `timings.json` files (they change
  every minute); undo with `git ls-files -v | grep '^S' | cut -c3- | xargs git update-index --no-skip-worktree`.

## Next steps
1. Finish the v6.1 batch; table of cases and nulls in `docs/data_science.md`.
2. Held-out cases (T18, 40 cases) with the code frozen; then T11 (Eclipse real blind test).
3. Tests that would change the plan (`docs/audit_v6.md` 5.2): refit detection, chance rate and timing on real
   Eclipse recordings with our own detector; calibrate on the recording itself (its own chance rate; the same
   search on other days' traffic as the null); the real recording with its known timestamp; three cases with
   the start known to +-2 min (threshold 16.7).
4. Later: graded detection strength (+1 to +3 per strong detection, needs a larger null sample), penalty for
   unexplained strong sweeps (T10), a ridge as output for single-aircraft cases, exact loudness term.

Findings: `docs/data_science.md`. Intern tasks: `docs/intern_tasks.md`, `docs/intern_tasks_next.md`.
Privacy: never commit audio, ADS-B data, or the user's recording results or coordinates (`results/user_rec/` is gitignored).
