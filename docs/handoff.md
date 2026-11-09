# Handoff (for the next session)

State on 2026-11-09. Everything below is committed on branch `claude/focused-pasteur-t7yn72`.

## Running when the last session ended
- v5 null runs (`scripts/negatives.py`, 30 runs): 12 of 30 done, results in `results/e5c_runs/negatives_v5_probe.json`.
- Relaunch (resumes; finished runs are skipped):
  `bash scripts/rerun_evals.sh v5_probe > /tmp/rerun.out 2>&1`
  Run it as a background task the session tracks (Bash `run_in_background`), not with `setsid nohup`: the old session's
  container was reclaimed a few minutes after each turn ended, killing detached jobs.
- Set `git config user.name "Mathis Doutre"` and `user.email mathis.doutre@gmail.com` first.
- The flight data in `data/` (about 14 GB, not in git) must be fetched again on a new machine:
  `scripts/fetch_adsblol_day.py` (falls back to GitHub release URLs on 403). Delete raw archives after extraction.
- Keep at most 2 CONUS processes (about 3.8 GB RAM each) and more than 10 GB of free disk.

## Next steps
1. Finish the 30 null runs. Compare null scores and leads with the true cases
   (`results/e5c_runs/cases_dense_v5_probe.jsonl`) and set the "located" verdict floor (above about 19) or use an
   empirical p-value.
2. v6: random start jitter in `benchmark.py` too; time slack in the probe; penalty for unexplained strong sweeps (T10);
   stronger miss penalty (T9); calibrated verdict; optionally a render-and-compare final check (`scripts/simulate_compare.py`).
3. Merge T18 (40 new cases) once its full 30 min renderer parity test passes; run the 50 cases; then T11 (Eclipse real
   blind test) with the code frozen.

Findings so far: `docs/data_science.md`. Intern tasks: `docs/intern_tasks.md`, `docs/intern_tasks_next.md`.
Privacy: never commit audio, ADS-B data, or the user's recording results or coordinates (`results/user_rec/` is gitignored).
