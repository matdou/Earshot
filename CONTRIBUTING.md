# Contributing

- **Branches:** work on a branch (`<name>/<topic>`), open a pull request, get one teammate to look before merging.
  Pull often; small commits with clear messages.
- **Never commit data:** no audio (wav, m4a, opus), no ADS-B files (parquet, tar), no private recordings, and never the
  coordinates of a recording site (give offsets in metres from the reported point instead). Everything of that kind
  goes under `data/`, which git ignores.
- **Keep the repo light:** commit only small text outputs (json, csv, md) in `results/`; npz, png, wav and logs are
  git-ignored and regenerated locally. Add each new results folder to `results/README.md` and each new script to
  `scripts/README.md` and `tests/test_scripts_import.py`.
- **Before pushing:** `python -m pytest -q` must pass.
- A change to the score (`earshot/locate.py`, `evidence.py`) must leave `full_score` values unchanged unless that is
  its purpose; then refit (`scripts/fit_likelihoods.py`) and rerun the evaluations (see `docs/handoff.md`).
