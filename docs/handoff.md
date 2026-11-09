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

## Next steps
1. v6 verdict: "located" = score > 20 and empirical p <= 0.05 against the null set (data_science 4.1); report
   p_emp instead of the tail fit. Consider capping / null-calibrating the loudness term, which carries all the
   high null scores.
2. v6 search: random start jitter in `benchmark.py` too; time slack in the probe; penalty for unexplained strong
   sweeps (T10); stronger miss penalty (T9); optionally a render-and-compare final check (`scripts/simulate_compare.py`).
3. Merge T18 (40 new cases) once its full 30 min renderer parity test passes; run the 50 cases (check that the
   floor of 20 holds; per-region nulls for busy hubs); then T11 (Eclipse real blind test) with the code frozen.

Findings: `docs/data_science.md`. Intern tasks: `docs/intern_tasks.md`, `docs/intern_tasks_next.md`.
Privacy: never commit audio, ADS-B data, or the user's recording results or coordinates (`results/user_rec/` is gitignored).
