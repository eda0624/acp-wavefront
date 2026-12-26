#!/bin/bash
# peak.sh "labels" command...  -> prints "labels peak_kb=..." (peak resident memory of the command)
label=$1; shift
if [ "$(uname)" = Darwin ]; then        # macOS reports bytes
    kb=$( { /usr/bin/time -l "$@" >/dev/null; } 2>&1 | awk '/maximum resident/ {printf "%d", $1 / 1024}')
else
    kb=$( { /usr/bin/time -f "KB %M" "$@" >/dev/null; } 2>&1 | awk '/^KB/ {print $2}')
fi
echo "$label peak_kb=$kb"
