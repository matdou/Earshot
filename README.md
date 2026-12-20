# Earshot

Verify the claimed place and time of an outdoor recording from the aircraft heard in it, and locate an unknown
microphone: public ADS-B flight tracks predict each aircraft's Doppler pitch curve, which is searched for in the
recording's spectrogram. ORCS E4200 final project by Mathis Doutre, Jules Charrier, and Pauline Arrighi.
The report is [`report/earshot_final_report.pdf`](report/earshot_final_report.pdf).

## 1. Reproduce the report (no raw data needed, ~1 min)

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/). A LaTeX install (`pdflatex`) is needed to rebuild the PDF.

```bash
uv sync
uv run python -m experiments.run_all_reports        # recomputes statistics, regenerates report/figs/, rebuilds the PDF
uv run python -m experiments.run_all_reports --no-pdf   # skip LaTeX
uv run python -m experiments.fit_report_models      # needs the CONUS ADS-B file (step 2); regenerates the US counts/waiting-time figure
uv run --with pytest pytest -q                      # tests of the decision code
```

Every number and figure comes from the cached tables in `tables/` and `out/`. Other decision-analysis scripts that
run from these tables (each under a minute): `decision_power`, `decision_rule`, `record_length`, `newsroom_sim`,
`decision_layer`. Run `run_all_reports` last: it rewrites the final form of `fig4` and `fig5`.

## 2. Re-run the experiments from the raw data

The raw audio and ADS-B files (~14 GB) are in a private Hugging Face dataset, `matdou/earshot-data`; you need
the access token you were given. One command downloads everything **and places each file where the scripts read it**:

```bash
uv run hf auth login        # paste the token (or: export HF_TOKEN=...)
uv run python -m earshot.datasets.sync_hf               # everything; or --only nyc batch2 ... (--list shows the keys)
```

| Key | Hugging Face folder | Lands in |
|:--|:--|:--|
| `winterpark` | `winterpark_20261202` | `data/winterpark/` |
| `wp_dec7` | `winterpark_20261207` | `data/youtube_live/winterpark_eagle_fl/` |
| `manhattan` | `manhattan_street_20261107` | `data/manhattan/` |
| `a2o` | `a2o` | `data/a2o/` (includes the private `private_sites.json`) |
| `conus` | `conus_adsb` | `data/conus/` |
| `nyc` | `nyc_railcam_20251021` | `data/youtube/` |
| `batch2` | `batch2_20261212` | `data/youtube_live_b2/`, `data/batch2_adsb/`, `out/batch2_*.json` (private ground truth) |

Then rebuild the intermediate tables from audio (needs [ffmpeg](https://ffmpeg.org): `brew install ffmpeg`):

```bash
uv run python -m experiments.run_all_reports --rebuild-passes   # re-score unlocked passes from audio
uv run python -m experiments.run_all_reports --rebuild-decoys   # wrong-time / wrong-place decoy passes
uv run python -m experiments.run_all_reports --rebuild-bandit   # 0-10 km tail wall + 2-site bandit shootout
```

`data/` and `out/batch2_*.json` are gitignored and must never be committed: the A2O sensor coordinates and the
wildlife-cam positions are private. Public coordinates (NYC railcam, Manhattan clip) are in `earshot/datasets/nyc.py`.

## Layout

| Path | Content |
|:--|:--|
| `earshot/core/` | audio decoding and spectrograms (`audio.py`), ADS-B tracks (`tracks.py`), Doppler prediction (`doppler.py`), Numba match score (`score.py`) |
| `earshot/search/` | localization: blind Doppler detector (`detect.py`), tile voting (`vote.py`), zooming bandit (`bandit.py`) |
| `earshot/datasets/` | loaders for the ADS-B archive (`adsblol.py`), A2O (`a2o.py`), NYC (`nyc.py`), ground truth (`gt.py`), and the Hugging Face sync (`sync_hf.py`) |
| `experiments/` | scripts behind the report (below) |
| `report/` | `earshot_final_report.tex` / `.pdf` and its figures in `figs/` |
| `tables/`, `out/` | derived tables and cached results (no audio, no private coordinates); see `tables/README.md` |
| `tests/` | tests of the decision code on simulated and real data |
| `tools/yt_recorder/` | recorder used to collect the YouTube live audio |

**`experiments/`**: `run_all_reports.py` is the entry point and calls the rest.
- Pass scoring from audio: `export_v2_passes.py`, `refit_unlocked.py` (use `locate_audio.py`, `dataset.py`, `bench.py`).
- Detection models: `fit_detection_models.py`, `verify_detection_checks.py`, `report_eval.py`, `fit_report_models.py`.
- Decision layer: `decision_layer.py`, `decision_rule.py`, `decision_power.py`, `decision_common.py`, `record_length.py`, `newsroom_sim.py`.
- Localization: `run_bandit_benchmark.py` (Winter Park and NYC shootout), `run_tail_wall_10km.py`.
