#!/bin/bash
# SPDX-License-Identifier: Unlicense
# P0.1 goldens: the synthetic pair (doc/pairs.md), each of the five
# default-licence matchers, through the addon's own eval design
# (eval_synthetic.py, copied at doc/sync.md): five seeded scenarios
# each, scored against the known field, with --save-dense keeping the
# dense rasters.
#
# Each run goes through grass --tmp-project (a temporary project,
# deleted at exit). Existing runs (a synthetic.json in the output
# directory) are skipped. A failing run is reported and the next one
# still runs; the script exits non-zero if any run failed.
#
# usage: run_synthetic_all.sh [matcher ...]   (default: all five)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)
REF="$ROOT/tests/golden/pairs/synthetic/reference.tif"
MATCHERS=("$@")
[ ${#MATCHERS[@]} -eq 0 ] && MATCHERS=(disk eloftr matchanything roma roma_v2ref)

echo "power: $(upower -d 2>/dev/null | awk '/line-power/{f=1} f&&/online:/{print $2; exit}')"
fail=0
for m in "${MATCHERS[@]}"; do
    out="$ROOT/tests/golden/addon_synthetic__${m}"
    if [ -f "$out/synthetic.json" ]; then
        echo "skip synthetic/${m} (exists)"
        continue
    fi
    echo "== synthetic/${m} $(date -u +%FT%TZ)"
    if ! grass --tmp-project "$REF" --text \
        --exec python3 "$ROOT/tests/pairs/eval_synthetic.py" "$REF" \
        --output "$out" --module i.coregistration.opencl --save-dense \
        --options=-o; then
        echo "FAIL synthetic/${m}"
        fail=1
    fi
done
[ $fail -eq 0 ] && echo "all runs done"
exit $fail
