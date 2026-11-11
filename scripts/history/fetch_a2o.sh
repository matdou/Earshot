#!/usr/bin/env bash
# Download one Australian Acoustic Observatory recording in 300 s pieces (the API's per-request limit),
# politely (one request at a time), and join them losslessly.
# Usage: scripts/history/fetch_a2o.sh RECORDING_ID DURATION_S OUT.flac
set -euo pipefail
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ] || [ $# -lt 3 ]; then
  echo "Usage: scripts/history/fetch_a2o.sh RECORDING_ID DURATION_S OUT.flac"
  exit 0
fi
id=$1; dur=$2; out=$3
tmp=$(dirname "$out")/a2o_${id}_parts
mkdir -p "$tmp"
: > "$tmp/list.txt"
for ((s=0; s<${dur%.*}; s+=300)); do
  e=$((s+300)); f="$tmp/p$(printf %05d $s).flac"
  [ -s "$f" ] || curl -sf --max-time 120 -o "$f" "https://api.acousticobservatory.org/audio_recordings/$id/media.flac?start_offset=$s&end_offset=$e" || { echo "failed at $s"; break; }
  echo "file '$(basename "$f")'" >> "$tmp/list.txt"
  sleep 1
done
(cd "$tmp" && ffmpeg -loglevel error -y -f concat -safe 0 -i list.txt -c:a flac "../$(basename "$out")")
echo "done $out"
