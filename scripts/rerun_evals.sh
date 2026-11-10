#!/bin/bash
# All evaluation runs for the current code, resumable: after a crash or container restart, run it again and it
# continues (finished cases are skipped, finished stages of a running case come from its checkpoints).
#   bash scripts/rerun_evals.sh TAG [MAX_NULLS]     e.g. TAG=v6_1
#   python scripts/progress.py                      progress of the running searches
# A background task may run 2 h at most, so each call does one bounded step: the first call runs the 10 cases and
# stops; each later call runs at most MAX_NULLS of the remaining null runs (all of them if not given).
# 4 searches at a time: each reads only its own box of the day archive (earshot.adsb.load_box, under 1 GB).
set -e
TAG=${1:?usage: rerun_evals.sh TAG [MAX_NULLS]}
MAX=${2:+--max-runs $2}
cd "$(dirname "$0")/.."
D=data/adsb_20250715_conus_low.parquet
CASES=results/e5c_runs/cases_dense_$TAG.jsonl
if [ ! -f "$CASES" ]; then
  # four streams of similar length (LA alone takes about an hour)
  python scripts/e5_blind_synthetic.py $D results/e5c --cases 2 --first 0 --resume >> results/e5c_runs/cases_${TAG}_a.log 2>&1 &
  python scripts/e5_blind_synthetic.py $D results/e5c --cases 3 --first 2 --resume >> results/e5c_runs/cases_${TAG}_b.log 2>&1 &
  python scripts/e5_blind_synthetic.py $D results/e5c --cases 2 --first 5 --resume >> results/e5c_runs/cases_${TAG}_c.log 2>&1 &
  python scripts/e5_blind_synthetic.py $D results/e5c --cases 3 --first 7 --resume >> results/e5c_runs/cases_${TAG}_d.log 2>&1 &
  wait
  mv results/e5c/cases.jsonl "$CASES"
  echo "cases done: $CASES; run again for the null runs"
  exit 0
fi
python scripts/negatives.py results/e5c_runs/negatives_$TAG.json --procs 4 --kinds synth,synth_day --resume $MAX \
  >> results/e5c_runs/negatives_$TAG.log 2>&1
echo "null runs step done: results/e5c_runs/negatives_$TAG.json"
