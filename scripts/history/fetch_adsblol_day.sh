#!/usr/bin/env bash
# Compatible entrypoint; activate the project environment or set PYTHON.
# Usage: scripts/history/fetch_adsblol_day.sh YYYY.MM.DD BBOX OUT.parquet [MAX_ALT_FT] [--refresh]
set -euo pipefail
exec "${PYTHON:-python3}" "$(dirname "$0")/../fetch_adsblol_day.py" "$@"
