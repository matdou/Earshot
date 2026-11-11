#!/usr/bin/env bash
# Polite sequential download of ADSBExchange readsb-hist samples (one file per second, curl's own UA).
# Usage: scripts/history/fetch_adsbx_curl.sh YYYY/MM/DD OUTDIR NAME [NAME ...]   (NAME = HHMMSS)
set -u
day=$1; out=$2; shift 2
mkdir -p "$out"
for n in "$@"; do
  f="$out/${n}Z.json.gz"
  [ -s "$f" ] || curl -sf -o "$f" "https://samples.adsbexchange.com/readsb-hist/$day/${n}Z.json.gz" || echo "missing $n"
  sleep 1
done
echo done
