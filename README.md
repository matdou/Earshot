# Earshot: code

Verifying the claimed place and time of an outdoor audio recording from the aircraft heard in it: public ADS-B
flight tracks predict each aircraft's Doppler pitch curve, which is then looked for in the recording's spectrogram.
ORCS E4200 project (Mathis Doutre, Jules Charrier, Pauline Arrighi). The report is submitted separately.

## Layout

| Folder | Content |
|:--|:--|
| `earshot/core/` | audio decoding and spectrogram (`audio.py`), ADS-B tracks (`tracks.py`), Doppler prediction (`doppler.py`), match score (`score.py`) |
| `earshot/search/` | localization: blind Doppler detector (`detect.py`), tile voting (`vote.py`), zooming bandit (`bandit.py`) |
| `earshot/datasets/` | data loaders: ADS-B archive (`adsblol.py`), A2O (`a2o.py`), NYC (`nyc.py`), private data sync (`sync_hf.py`) |
| `experiments/` | one script per analysis (detection model, decision layer, recording length, localization, benchmarks) |
| `tables/`, `out/` | derived tables and cached results (no audio, no private coordinates) |
| `figures/` | figures as produced by `experiments/run_all_reports.py` |
| `tests/` | checks of the decision code on simulated and real data |
| `tools/yt_recorder/` | recorder used to collect YouTube live audio |

## Install

Python 3.10 or later and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Reproduce the results from the committed tables (no private data needed)

```bash
uv run python -m experiments.decision_power     # decision 2: is a clip conclusive? (out/decision_power.json)
uv run python -m experiments.decision_rule      # decision 1: support / contradict / escalate (out/decision_rule.json)
uv run python -m experiments.record_length      # recording length needed (out/record_length.json)
uv run python -m experiments.newsroom_sim       # triage cost simulation (out/newsroom_nbd_summary.json)
uv run python -m experiments.decision_layer     # random-intercept decision layer and power curves
uv run python -m experiments.run_all_reports    # statistics and all figures in figures/ (run it last)
uv run --with pytest pytest -q                  # tests
```

Each runs in under a minute on a laptop. `decision_layer` writes a simpler version of `figures/fig4` and `fig5`;
`run_all_reports` rewrites them in their final form, so run it last.

## Scripts that need the raw audio and ADS-B data

The other scripts in `experiments/` (detection scoring from audio, localization, bandit benchmarks, e.g.
`run_pipeline`, `ablate_bandit`, `test_detect`, `search_manhattan`, `fit_report_models`, `report_eval`) read audio
and ADS-B files from a local `data/` folder that is not included: about 3.7 GB, kept in the team's private Hugging
Face dataset, partly from the Australian Acoustic Observatory, whose sensor coordinates must not be shared. They also
need [ffmpeg](https://ffmpeg.org) installed (`brew install ffmpeg` on macOS). Their outputs are cached in `out/` and
`tables/`, which the commands above use. Access to the data can be given on request.
