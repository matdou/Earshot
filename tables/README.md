# tables/: small derived tables (no audio, no private coordinates)

These tables let anyone rerun the decision analysis in about a minute, without the raw audio or ADS-B files
(which stay on the team's private Hugging Face dataset: YouTube audio cannot be redistributed and A2O sensor
positions are private).

## `nyc_passes.csv`

One row per aircraft pass within 5 km of the NYC railcam (Spuyten Duyvil, 20 YouTube streams, 183 one-hour
recordings, true place and clock known): 5,682 passes.

| column | meaning |
|---|---|
| `stream`, `hour` | YouTube stream id, and stream + hour index (one row of `hour` = one 1-hour recording) |
| `hex`, `type`, `cls` | ICAO address, ICAO type code, class (`jet`, `prop`, `rotor`) |
| `slant_m`, `alt_m`, `speed_ms` | 3D distance at closest approach, altitude, ground speed |
| `th_s` | time of closest approach, seconds into the hour |
| `z` | contrast-detector match score at the true clock |
| `z_w00` ... `z_w23` | the same score at 24 wrong clocks (150 to 900 s away); `-inf` = could not be scored there |

Source: `results/detect_v2/passes_v2.1.parquet` on branch `matdou/contrast-detector` (contrast detector v2.1,
legacy pipeline), NYC rows only, `z_wrong` split into 24 columns. A table rebuilt with the v2 pipeline in the same
format can replace it; the scripts below then rerun unchanged.

## Decision analysis (uses this table)

```bash
python -m experiments.decision_power   # hearing logit + day effect, clip power, calibration (~1 min)
python -m experiments.decision_rule    # confidence score from the rank of the claimed clock; support / contradict / escalate
python -m experiments.record_length    # minutes needed to be conclusive (uses out/fresh_report_models.json)
python -m pytest -q tests/test_decision.py
```

Outputs: `out/decision_power.json`, `out/decision_clips.csv`, `out/decision_rule.json`, `out/decision_scores.csv`
(one confidence score and verdict per clip), `out/record_length.json`
(figures `out/*.png` are regenerated locally).
