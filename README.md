# Earshot

Locate where (and when) an outdoor recording was made, from the Doppler curves of aircraft in it,
matched against archived ADS-B flight tracks.

Status: research prototype. See `docs/feasibility.md` for what works, what does not, and the numbers.
The research plan is `docs/plan.md`.

## Quick start

```bash
pip install numpy scipy pandas pyarrow matplotlib soundfile pillow scikit-learn pytest

# 1. one day of ADS-B (adsb.lol, any day since 2023), cut to a region; ~4 GB download
scripts/fetch_adsblol_day.sh 2026.09.08 40.2,41.6,-74.7,-72.3 data/adsb_20260908_nyc.parquet 25000

# 2. everything else in one command: spectrogram, flyby events, loudness, blind place + time search
python scripts/run_pipeline.py recording.m4a data/adsb_20260908_nyc.parquet \
    --center 40.85 -73.5 --half-km 75 --t-from <unix> --t-to <unix> --out results/myrun
```

The result line gives the best location, start time, and a calibrated verdict
(`located` p < 0.05, `ambiguous`, or `no match`).

## How it works

1. **Audio** (`earshot/audio.py`): whitened 40–450 Hz spectrogram.
2. **Events** (`earshot/events.py`): Doppler sweeps of propeller aircraft and helicopters.
3. **Traffic** (`earshot/adsb.py`, `earshot/traffic.py`, `earshot/terrain.py`): flight tracks in a local
   frame, with an engine-class filter and ground elevation.
4. **Physics** (`earshot/physics.py`): exact retarded-time Doppler on real trajectories, with wind.
5. **Search** (`scripts/blind_time_search.py`): event pairs are joined to flight pairs, which gives
   candidate (place, start) pairs. These are scored cheaply, screened, refined, and scored with every
   piece of evidence:
   - Doppler fit (`earshot/search.py`);
   - jet loudness timing (`earshot/loudness.py`);
   - silence where loud props should be heard;
   - faint extra flybys found along predicted curves (`earshot/trackscore.py`).
6. **Verdict** (`earshot/verdict.py`): the winner's lead compared with the score tail of wrong candidates.

All thresholds live in `earshot/config.py` or in script arguments.

## Experiments

| Script | Question |
|---|---|
| `e1_identifiability.py` | how precise can one flyby be (Cramér–Rao) |
| `e2_real_traffic.py` | how often a random US spot hears usable flybys, and is located (simulated audio) |
| `e3_real_audio.py`, `e4_codecs.py` | can tones be measured in real aircraft audio; do codecs remove them |
| `audit_flights.py`, `jet_loudness.py` | which aircraft are audible in a real recording |
| `gt_aerosonic.py`, `gt_tailor.py` | predicted against real curves on ground truth |
| `e5_blind_synthetic.py` | blind tests of the full pipeline on synthetic recordings |

## Tests

```bash
python -m pytest -q tests
```
