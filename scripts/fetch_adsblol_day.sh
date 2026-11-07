#!/usr/bin/env bash
# Download one adsb.lol globe_history day and extract a bbox to parquet.
# Usage: scripts/fetch_adsblol_day.sh YYYY.MM.DD BBOX(lat0,lat1,lon0,lon1) OUT.parquet [MAX_ALT_FT]
set -euo pipefail
day=$1; bbox=$2; out=$3; maxalt=${4:-15000}
year=${day%%.*}
base=https://github.com/adsblol/globe_history_${year}/releases/download/v${day}-planes-readsb-prod-0
dir=data/adsblol_${year}
mkdir -p "$dir"
if curl -sfI -L "$base/v${day}-planes-readsb-prod-0.tar" > /dev/null; then
  curl -sfL -o "$dir/${day}.tar" "$base/v${day}-planes-readsb-prod-0.tar"
  BBOX=$bbox MAX_ALT=$maxalt python3 scripts/extract_adsblol.py "$out" < "$dir/${day}.tar"
else
  for p in aa ab ac; do curl -sfL -o "$dir/${day}.tar.$p" "$base/v${day}-planes-readsb-prod-0.tar.$p" || true; done
  cat "$dir/${day}".tar.a? | BBOX=$bbox MAX_ALT=$maxalt python3 scripts/extract_adsblol.py "$out"
fi
