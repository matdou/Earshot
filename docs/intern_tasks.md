# Tasks for the intern agent

Repo: `matdou/Earshot`, work branch `claude/focused-pasteur-t7yn72`. Open one pull request per task
against that branch, from your own branch. Read first: `README.md`, `docs/feasibility.md` (bottom line
and the "End to end with dense local search" part), `scripts/tbd_search.py`.

Ground rules for every task:
- `python -m pytest -q` passes before you open the PR.
- Do not change search results unless the task says so. If it says "identical", prove it: same
  scores and winners on a fixture, in a test.
- Keep it simple: one module or script per job, no new frameworks, no caches keyed by `id()`.
- Do not commit audio, ADS-B parquet files or large outputs (`.gitignore` covers them).
- Runs on the CONUS traffic file need about 3 GB of RAM each: at most 2 in parallel.

## T1. Fewer points in the dense local search (speed, accuracy must hold)

`local_search` in `scripts/tbd_search.py` scores 19 x 19 positions x 5 start offsets per region (about
1,450 full scores), and this is most of the search time (about 13 of 15 min per synthetic case). Try a
two-stage version: a coarse pass (for example 500 m, start offsets -10/0/+10 s), keep the best few
areas, then the 250 m pass only around them.

Acceptance:
- `python scripts/history/benchmark.py results/benchmark_t1.json --procs 2` (stage 4 fields: `region_refined_err_m`,
  `region_refined_score`) is no worse than with the current dense grid on every case where the true
  region is shortlisted; report both tables side by side in the PR;
- at least 2x fewer `full_score` calls per region (count them);
- end to end (`scripts/e5_blind_synthetic.py data/adsb_20250715_conus_low.parquet results/e5c --cases 5
  --first 0`, and `--first 5`, in parallel) still finds Chicago, Phoenix and Wichita (within 300 m).

## T2. Tidy the scripts folder (no behaviour change)

The event-based path and several one-off rescoring scripts are superseded by `tbd_search.py`. Move to
`scripts/legacy/` (fix their imports so they still run): `blind_time_search.py`, `run_pipeline.py`,
`run_events.py`, `locate_recording.py`, `rescore_candidates.py`, `rescore_negative.py`,
`rescore_nuisance.py`, `score_candidates_full.py`, `smoke_search.py`. Check with `grep` that nothing in
`scripts/`, `tests/` or `README.md` still points to the old paths. Update the README stage map so the
main path is clear: audio -> spectrogram + loudness -> `tbd_search.py` -> verdict, with `benchmark.py`,
`negatives.py` and `e5_blind_synthetic.py` as the evaluation tools. Delete the remote branch
`codex/geometry-reuse` only if Mathis agrees (its gain was about 2 % on real data).

Acceptance: tests pass; `python scripts/tbd_search.py --help` and each moved script's `--help` run.

## T3. A short summary of the feasibility report

`docs/feasibility.md` is a long lab notebook. Write `docs/summary.md` (at most about 2 pages): what
works, with numbers; what does not, and why; the current main path; open problems in priority order.
Every number must come from `docs/feasibility.md` or a file under `results/`; cite the file. Do not
edit `docs/feasibility.md` itself.

## T4. Eclipse Soundscapes ground-truth pilot

See `docs/intern_eclipse_pilot.md`. Needs human checking of the spectrograms; an agent can do steps
1, 2 and 4 (site selection, metadata, ADS-B downloads) and prepare the spectrogram images for step 3.

## Not for the intern (in progress by Claude)

Verdict calibration (when to say "located"), the full-pipeline negative runs, and changes to the
scoring rules in `full_score`.
