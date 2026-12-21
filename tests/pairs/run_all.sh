#!/bin/bash
# SPDX-License-Identifier: Unlicense
# P0.1 goldens: i.coregistration.opencl on the s2_ream and expeSiteAlpha_lidar
# pairs (doc/pairs.md), each of the five default-licence matchers.
#
# Each run goes through grass --tmp-project (a temporary project,
# deleted at exit, never the user's PERMANENT). Existing runs (a
# meta.json in the output directory) are skipped; delete the directory
# to rerun one. A failing run is reported and the next one still runs;
# the script exits non-zero if any run failed.
#
# usage: run_all.sh [pair ...]    (default: s2_ream expeSiteAlpha_lidar)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)
MATCHERS="disk eloftr matchanything roma roma_v2ref"
PAIRS=("$@")
[ ${#PAIRS[@]} -eq 0 ] && PAIRS=(s2_ream expeSiteAlpha_lidar)

echo "power: $(upower -d 2>/dev/null | awk '/line-power/{f=1} f&&/online:/{print $2; exit}')"
fail=0
for pair in "${PAIRS[@]}"; do
    pairdir="$ROOT/tests/golden/pairs/$pair"
    [ -f "$pairdir/pair.json" ] || { echo "FAIL $pair: build it first (build_pairs.py)"; fail=1; continue; }
    for m in $MATCHERS; do
        out="$ROOT/tests/golden/addon_${pair}__${m}"
        if [ -f "$out/meta.json" ]; then
            echo "skip ${pair}/${m} (exists)"
            continue
        fi
        echo "== ${pair}/${m} $(date -u +%FT%TZ)"
        if ! grass --tmp-project "$pairdir/reference.tif" --text \
            --exec python3 "$ROOT/tests/pairs/run_pair.py" \
            "$pairdir/pair.json" "$m" "$out"; then
            echo "FAIL ${pair}/${m}"
            fail=1
        fi
    done
done
[ $fail -eq 0 ] && echo "all runs done"
exit $fail
