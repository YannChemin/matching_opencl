#!/bin/bash
# SPDX-License-Identifier: Unlicense
# P0.2 reference goldens: for each pair and each matcher, run
# i.coregistration.opencl with I_COREGISTRATION_OPENCL_DUMP set, so the
# module writes its own per-tile inputs and intermediates, then run the
# addon's PyTorch comparison (tests/ref/, copies at doc/sync.md) with
# REF_GOLDEN_DIR set, which saves the reference-side arrays as .npy
# goldens in tests/golden/ref_<pair>__<matcher>/. The comparison log
# next to them shows the module-vs-PyTorch differences on the same
# inputs, i.e. that the dump and the goldens are sane.
#
# The module runs on the query's extent (both maps cover it, the expeSiteAlpha
# query is the smaller one inside the reference window). Tile sizes:
# disk and eloftr/matchanything are dumped at smaller tiles than the
# campaign's 1024, because their full-resolution intermediates are too
# large for a golden (DISK's dense descriptors are 128 x H x W, ELoFTR's
# fine features 64 x H x W); the Roma networks keep the default tile,
# sized for them, and their goldens stay modest. The comparisons read
# tile 1.
#
# Existing runs (a .done in the output directory) are skipped. The
# scratch dump is removed after a successful comparison, kept on
# failure. The script exits non-zero if any run failed.
#
# usage: run_ref_goldens.sh [pair ...]    (default: s2_ream expeSiteAlpha_lidar)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)
G="$ROOT/tests/golden"
ADDON=/home/yann/dev/i.coregistration.opencl
VENV_REF="$ADDON/venv_ref/bin/python"
VENV_KORNIA=/home/yann/dev/RS_coreg_LoFTR/venv_kornia/bin/python
COMP="$ROOT/tests/ref"
PAIRS=("$@")
[ ${#PAIRS[@]} -eq 0 ] && PAIRS=(s2_ream expeSiteAlpha_lidar)

fail=0
for pair in "${PAIRS[@]}"; do
    pairdir="$G/pairs/$pair"
    [ -f "$pairdir/pair.json" ] || { echo "FAIL $pair: build it first (build_pairs.py)"; fail=1; continue; }
    for m in disk eloftr matchanything roma roma_v2ref; do
        out="$G/ref_${pair}__${m}"
        if [ -f "$out/.done" ]; then
            echo "skip $pair/$m (exists)"
            continue
        fi
        dumpdir="$G/scratch/dump_${pair}__${m}"
        case $m in
            disk)  topt="tile_size=128 tile_overlap=32" ;;
            eloftr | matchanything) topt="tile_size=256" ;;
            *)     topt="" ;;
        esac
        rm -rf "$dumpdir" "$out"
        mkdir -p "$dumpdir" "$out"
        echo "== $pair/$m $(date -u +%FT%TZ)"
        export DUMPDIR="$dumpdir" PAIRDIR="$pairdir" M="$m" TOPT="$topt" \
            REF_GOLDEN_DIR="$out"
        if ! I_COREGISTRATION_OPENCL_DUMP="$dumpdir" \
            grass --tmp-project "$pairdir/reference.tif" --text \
            --exec bash -c '
                set -e
                r.external input="$PAIRDIR/query.tif" output=q --overwrite --quiet
                r.external input="$PAIRDIR/reference.tif" output=r --overwrite --quiet
                i.group group=img input=q.1,q.2,q.3 --quiet
                i.group group=ref input=r.1,r.2,r.3 --quiet
                g.region raster=q.1
                i.coregistration.opencl group=img reference=r points=gcp -n -o --overwrite \
                    matcher="$M" $TOPT
            ' > "$out/module.log" 2>&1; then
            echo "FAIL $pair/$m (module, see $out/module.log)"
            fail=1
            continue
        fi
        case $m in
            disk)
                "$VENV_KORNIA" "$COMP/reference_compare.py" "$dumpdir" - \
                    > "$out/compare.log" 2>&1 ;;
            eloftr)
                "$VENV_REF" "$COMP/reference_compare_eloftr.py" "$dumpdir" \
                    "$HOME/models/eloftr" > "$out/compare.log" 2>&1 ;;
            matchanything)
                "$VENV_REF" "$COMP/reference_compare_eloftr.py" "$dumpdir" \
                    "$HOME/models/matchanything" > "$out/compare.log" 2>&1 ;;
            roma)
                "$VENV_REF" "$COMP/reference_compare_roma.py" "$dumpdir" \
                    "$HOME/models/roma" "$HOME/dev/RoMa" > "$out/compare.log" 2>&1 ;;
            roma_v2ref)
                "$VENV_REF" "$COMP/reference_compare_roma2.py" "$dumpdir" \
                    "$HOME/models/romav2/romav2_refiners.pt" "$HOME/dev/RoMaV2/src" \
                    > "$out/compare.log" 2>&1 ;;
        esac
        if [ $? -eq 0 ]; then
            touch "$out/.done"
            rm -rf "$dumpdir"
        else
            echo "FAIL $pair/$m (compare, see $out/compare.log)"
            fail=1
        fi
    done
done
[ $fail -eq 0 ] && echo "all reference goldens done"
exit $fail
