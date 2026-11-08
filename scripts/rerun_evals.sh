#!/bin/bash
# All evaluation runs for the current code, resumable: after a crash or container restart, run it again and it
# continues (finished cases are skipped, finished stages of a running case come from its checkpoints).
#   bash scripts/rerun_evals.sh TAG          e.g. TAG=v3_one_per_source
#   python scripts/progress.py               progress of the running searches
# At most 2 CONUS-sized processes at a time (about 3 GB each).
set -e
TAG=${1:?usage: rerun_evals.sh TAG}
cd "$(dirname "$0")/.."
D=data/adsb_20250715_conus_low.parquet
CASES=results/e5c_runs/cases_dense_$TAG.jsonl
if [ ! -f "$CASES" ]; then
  python scripts/e5_blind_synthetic.py $D results/e5c --cases 5 --first 0 --resume >> results/e5c_runs/cases_${TAG}_a.log 2>&1 &
  python scripts/e5_blind_synthetic.py $D results/e5c --cases 5 --first 5 --resume >> results/e5c_runs/cases_${TAG}_b.log 2>&1 &
  wait
  mv results/e5c/cases.jsonl "$CASES"
fi
python scripts/negatives.py results/e5c_runs/negatives_$TAG.json --procs 2 --kinds synth,synth_day --resume \
  >> results/e5c_runs/negatives_$TAG.log 2>&1
echo "all evaluation runs done: $CASES, results/e5c_runs/negatives_$TAG.json"
