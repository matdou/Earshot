# tables/: small derived tables (no audio, no private coordinates)

These tables let anyone rerun the decision analysis in about a minute, without the raw audio or ADS-B files
(which stay on the team's private Hugging Face dataset: YouTube audio cannot be redistributed and A2O sensor
positions are private).

## `nyc_passes.csv` (v1 contrast detector, single site; default table of the decision scripts)

One row per aircraft pass within 5 km of the NYC railcam (Spuyten Duyvil, 20 YouTube streams, 183 one-hour
recordings, true place and clock known): 5,682 passes.

## `passes_v2.csv` (v2 harmonic-comb detector, multi-site)

One row per aircraft pass within 5 km across 3 environments (NYC railcam 10 h, Winter Park FL 13 h, rural A2O
Australia 3 h; 26 full one-hour recordings, 6 streams): 945 passes, rebuilt by `experiments/export_v2_passes.py`
in the exact same column schema (plus `env`).

| column | meaning |
|---|---|
| `env` (`passes_v2.csv`) | environment tag (`NYC`, `WinterPark`, `A2O`) |
| `stream`, `hour` | stream/session id, and stream + hour index (one row of `hour` = one 1-hour recording) |
| `hex`, `type`, `cls` | ICAO address, ICAO type code, class (`jet`, `prop`, `rotor`) |
| `slant_m`, `alt_m`, `speed_ms` | 3D distance at closest approach, altitude, ground speed |
| `th_s` | time of closest approach, seconds into the hour |
| `z` | match score at the true clock |
| `z_w00` ... `z_w23` | the same score at 24 wrong clocks (150 to 900 s away); `-inf` = could not be scored there |

## Decision analysis

```bash
# 1. Run on the 183-hour NYC v1 table (default):
python -m experiments.decision_power
python -m experiments.decision_rule
python -m experiments.record_length

# 2. Run on the multi-site v2 table (NYC + Winter Park + A2O):
python -m experiments.decision_power --table tables/passes_v2.csv --tag v2
python -m experiments.decision_rule --tag v2
python -m experiments.record_length --table tables/passes_v2.csv --tag v2

# 3. Unit tests:
python -m pytest -q tests/test_decision.py
```

Outputs: `out/decision_power[_v2].json`, `out/decision_clips[_v2].csv`, `out/decision_rule[_v2].json`,
`out/decision_scores[_v2].csv`, `out/record_length[_v2].json` (figures `out/*.png` are regenerated locally).
