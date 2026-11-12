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
  and with `--bound`. Check on rendered cases, with the statistic the command line uses (`scripts/rank_eval.py --grade`,
  `results/rank_eval_grade/`): 10 of 10 true claims supported at p = 0.0099 (the smallest possible), 9 of 300
  false claims supported (3.0 %; nominal 5 %).
- Phone recording: verify supported, p = 0.007; locate best place ~200 m from the truth, p = 0.1.

## 2026-11-11, later: the method holds on real public recordings (`docs/data_science.md` 4.8)
- Goal, as it now stands: given a recording and its start time, say whether it was made at a claimed place
  (`verify`) and find the place within a few kilometres' radius (`locate`), each with a p-value counted on the
  recording itself.
- Test without trusted coordinates: a place found on one hour of a fixed recorder must hold on the other hours.
  `scripts/eclipse_split.py` (search one piece, verify on the others), `scripts/eclipse_joint.py` (all hours on
  one 250 m map, leave one hour out). ESID 755 (jets): 12 of 12 hour-to-hour verifications supported, leave-one-out
  places within 354 m, 2.25 km from the reported point. ESID 912 (props): best place 100 m from the reported
  point (50 m grid); four of four hours confirm once the grid does not step over the peak (the prop score has
  structure at 50-70 m: search grids of 250 m and more must refine around several cells, not one). Then the 12 other pilot sites with four hours, judged by one rule (the place chosen without an hour ranks in
  the best 5 % of that hour's map, for three hours of four): 756, 917 and 910 placed, 0-500 m from the reported
  point; 921 two hours of four, 250 m from the reported point, not counted; eight not placed and nothing claimed
  (little or no audible traffic). **5 of 14 sites placed, 4 of them within 500 m of the volunteers' coordinates.**
  The command line itself (`python -m earshot locate` on the four-hour file of 912, box centred 1.5 km away):
  LOCATED, 181 m from the reported point, score 41.8 against 9.8 at the best wrong start
  (`results/eclipse_locate/`). Half an hour at 14 sites: a place held on the other half at two.
- Real audio needs hours: real flybys give z 4-8 (rendered 10-40). `locate` on one hour fits a clock per hour and
  its place moves by 1-2 km on jets alone; the joint map with one clock is what agrees to ~350 m.
- Intern PRs: T21 (history scripts moved) and T25 (ICAO type table; 2.8 % of flights change class, not used by
  the score yet) merged; T24's findings taken into the README, its report kept (`docs/readme_check.md`). Not
  merged: T14 (its test fails on a plot file from T9; verdict names in the doc are not the code's), T15 (claims
  "exact coordinates", "sub-100 m", verdict names and an optimiser the code does not have), T10 and T20 (rest on
  the Eclipse reported coordinates and recorder offsets, which 4.7 showed unreliable; T20's prediction is fitted
  and scored on the same 10 cases).

## Next steps
1. Accuracy against a surveyed position: recordings of an hour or more with exact coordinates (own recordings, or
   a public set with GPS positions). The public test shows repeatability at five sites and agreement with volunteer coordinates (to 100-500 m) at four.
2. `locate` for long recordings: cut into hours, one clock, summed map (what `eclipse_joint.py` does) as the
   command line's default above ~1 hour, with the leave-one-out agreement as the confidence.
3. Real-audio probabilities: P(found | range) and the jet loudness law refitted on real flybys at the two
   confirmed sites (the place is now known well enough there), then rerun 4.8.
4. More sites and more hours (`fetch_eclipse_audio.py --seconds 14400 --tag 4h`, then `eclipse_joint.py`; each
   site has ~12 h a day): 5 of 14 sites placed with four hours; does 12 hours place 921, 786 and 426?
   921 is the case to study: 9 props found, 30 predicted and missed, so the misses cancel the finds (step 3).
5. Use `engine_class_8643` in the score and rerun the evaluations; blind search still uses the union bound.

Findings: `docs/data_science.md`. Intern tasks: `docs/intern_tasks.md`, `docs/intern_tasks_next.md`.
Privacy: never commit audio, ADS-B data, or the user's recording results or coordinates (`results/user_rec/` is gitignored).
