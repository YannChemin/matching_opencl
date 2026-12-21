#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""Generate the shipped selftest data (P7): tests/golden/selftest/.

The folder is what `matchcl selftest` reads by default
(/usr/share/matchcl/selftest, installed from here by CMake):

    selftest/
      pairs/synthetic/{pair.json, reference.tif}   (a 512 x 512 crop)
      pairs/s2_ream/{pair.json, query.tif, reference.tif}
      expected/<matcher>/{meta.json, matches.csv[, dense_*.tif]}

The goldens are made with the command itself, with the options the
selftest uses (match: window 32, everything else default; dense: the
defaults), so the goldens and the check cannot drift apart. Section 6's
tolerances (matches: count +- 1%, positions 0.05 px; dense: median
shift 0.01 px, certainty 1e-3) are what the selftest compares them
within; on the machine that generates them the comparison is exact.

Matchers whose weights are absent are not generated (the selftest
skips and says so); the opt-in matchanything_roma is generated when
its checkpoint is present locally (never downloaded by this script).

Run from anywhere after a build:  python3 tests/make_selftest.py
"""

import datetime
import json
import os
import shutil
import subprocess
import sys

from osgeo import gdal

gdal.UseExceptions()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(ROOT, "build", "matchcl")
GOLDEN = os.path.join(ROOT, "tests", "golden")
OUT = os.path.join(GOLDEN, "selftest")
CROP = 512  # the synthetic reference cropped to this, the centre


def run(cmd):
    print("  +", " ".join(cmd))
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def main():
    if not os.path.exists(CLI):
        sys.exit(f"{CLI}: no build; configure and build first")

    # ---- the pairs -----------------------------------------------------
    pairs = os.path.join(OUT, "pairs")
    os.makedirs(pairs, exist_ok=True)

    # s2_ream: as it is (2.6 MB, both images 330 x 360).
    s2 = os.path.join(pairs, "s2_ream")
    os.makedirs(s2, exist_ok=True)
    for name in ("pair.json", "query.tif", "reference.tif"):
        src = os.path.join(GOLDEN, "pairs", "s2_ream", name)
        if not os.path.exists(src):
            sys.exit(f"{src}: missing; the addon goldens are needed")
        shutil.copyfile(src, os.path.join(s2, name))

    # synthetic: the 117 MB full reference is too big to ship; crop the
    # centre to CROP x CROP (the self-match needs texture, not size).
    syn = os.path.join(pairs, "synthetic")
    os.makedirs(syn, exist_ok=True)
    full = os.path.join(GOLDEN, "pairs", "synthetic", "reference.tif")
    ds = gdal.Open(full)
    w, h = ds.RasterXSize, ds.RasterYSize
    if w < CROP or h < CROP:
        sys.exit(f"{full}: {w}x{h} smaller than the {CROP}x{CROP} crop")
    xoff, yoff = (w - CROP) // 2, (h - CROP) // 2
    gdal.Translate(os.path.join(syn, "reference.tif"), ds,
                   srcWin=[xoff, yoff, CROP, CROP])
    meta = {
        "name": "synthetic",
        "kind": "synthetic warp (eval_synthetic.py), centre crop",
        "query": None,
        "reference": "reference.tif",
        "reference_size": [CROP, CROP],
        "crop": {"source": "tests/golden/pairs/synthetic/reference.tif",
                 "window_xywh": [xoff, yoff, CROP, CROP],
                 "full_size": [w, h]},
        "built": datetime.datetime.now(datetime.timezone.utc)
                 .isoformat(timespec="seconds"),
    }
    with open(os.path.join(syn, "pair.json"), "w") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")

    # ---- the goldens, per matcher --------------------------------------
    info = json.loads(run([CLI, "-q", "info", "--json"]).stdout)
    version = f"{info['version']} (ABI {info['abi']})"
    qry = os.path.join(s2, "query.tif")
    ref = os.path.join(s2, "reference.tif")
    made, skipped = [], []
    for m in info["matchers"]:
        name = m["name"]
        states = [wf["state"] for wf in m["weights"]]
        if not all(s == "present" for s in states):
            why = "opt-in" if "opt-in" in states else "weights missing"
            skipped.append((name, why))
            print(f"  - {name}: skipped ({why})")
            continue
        out = os.path.join(OUT, "expected", name)
        os.makedirs(out, exist_ok=True)
        run([CLI, "-q", "match", qry, ref, "-m", name, "--window", "32",
             "-o", os.path.join(out, "matches.csv")])
        if m["dense"]:
            run([CLI, "-q", "dense", qry, ref, "-m", name,
                 "-o", os.path.join(out, "dense")])
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump({
                "matcher": name,
                "pair": "s2_ream",
                "match_options": {"window": 32, "rest": "defaults"},
                "dense_options": "defaults",
                "library": version,
                "generated_by": "tests/make_selftest.py",
                "generated": meta["built"],
            }, f, indent=1)
            f.write("\n")
        made.append(name)
        print(f"  + {name}: {'dense, ' if m['dense'] else ''}goldens made")

    print(f"selftest data: {len(made)} matchers ({', '.join(made)})")
    for name, why in skipped:
        print(f"  {name}: {why} (the selftest will skip it too)")
    total = subprocess.run(["du", "-sh", OUT], capture_output=True,
                           text=True).stdout.split()[0]
    print(f"total: {total} in {OUT}")


if __name__ == "__main__":
    main()