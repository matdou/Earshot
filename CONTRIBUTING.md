# Contributing

- **Branches:** work on a branch (`<name>/<topic>`), open a pull request, and keep commits small with clear messages.
- **Never commit large data or private A2O coordinates:**
  - Do not commit audio (`wav`, `m4a`, `opus`) or ADS-B files (`parquet`, `tar`) — everything lives under `data/`, which Git ignores.
  - **Only A2O sensor coordinates are private:** never commit `data/a2o/private_sites.json` or print raw A2O lat/lon in tracked files or plots. Ask Mathis for `private_sites.json` directly.
  - Public and team-owned positions (NYC railcam, team Manhattan street clip) are fine to commit and live in `earshot/datasets/nyc.py`.
- **Keep the repo light:** `cache/`, `data/`, and generated `out/*.png` plots are gitignored and regenerated locally. Keep core DSP/physics code in `earshot/core/`, dataset loaders in `earshot/datasets/`, and runnable scripts in `experiments/`.
- **Before pushing:** verify all modules import cleanly (`uv run python -c "import earshot.core, earshot.datasets.a2o, earshot.datasets.nyc"`).
