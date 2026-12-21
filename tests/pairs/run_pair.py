#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""P0.1 golden: run i.coregistration.opencl on one pair, keep its output.

Run inside a GRASS session whose project CRS is the pair's, created
with --tmp-project (a temporary project, deleted at exit; never the
user's PERMANENT):

    grass --tmp-project <pair>/reference.tif --exec python3 run_pair.py \
        <pair>/pair.json <matcher> <outdir> [more module options]

The module runs with -n (no group writes) and -o (no download). Saved
in <outdir>:

- points.csv: the points table (v.db.select format=csv), every column:
  src_east/north, ref_east/north, dx, dy, shift, dist, tile, refined,
  matches, weight, res, inlier, sd, cycle;
- dense*.tif: the dense rasters (roma, roma_v2ref, matchanything_roma);
- stderr.log: the module's full output (per-band stretches, timings);
- meta.json: wall and stage timings, tile count, point and inlier
  counts, upower state, sha256 of the binary and of the pair inputs.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import grass.script as gs

DENSE_MATCHERS = ("roma", "roma_v2ref", "matchanything_roma")
DENSE_SUFFIXES = ("_dx", "_dy", "_certainty", "_sd")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upower_state():
    """The power state the timings belong to (TODO: bench on mains)."""
    try:
        out = subprocess.run(["upower", "-d"], capture_output=True,
                             text=True, timeout=30).stdout
    except Exception:
        return None
    keep = []
    for line in out.splitlines():
        s = line.strip()
        if s.startswith(("Device:", "online:", "state:", "time to empty")):
            keep.append(s)
    return keep


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    pair_path, matcher, outdir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    extra = sys.argv[4:]
    pair = json.loads(pair_path.read_text())
    outdir.mkdir(parents=True, exist_ok=True)
    module = os.environ.get("I_COREGISTRATION_OPENCL_BINDIR",
                            "i.coregistration.opencl")

    qpath = str((pair_path.parent / pair["query"]).resolve())
    rpath = str((pair_path.parent / pair["reference"]).resolve())
    gs.run_command("r.external", input=qpath, output="q",
                   overwrite=True, quiet=True)
    gs.run_command("r.external", input=rpath, output="r",
                   overwrite=True, quiet=True)
    gs.run_command("i.group", group="img", input="q.1,q.2,q.3", quiet=True)
    gs.run_command("i.group", group="ref", input="r.1,r.2,r.3", quiet=True)
    # The region is the reference's extent: the addon reads both groups
    # on it, a map smaller than the region yields NULLs outside its
    # extent (the query of the expeSiteAlpha_lidar pair, which is smaller than
    # the reference window, then has NULL margins the validity mask
    # ignores), and a map larger than the region is read where the
    # region falls in it.
    gs.run_command("g.region", raster="r.1")
    region = gs.region()

    cmd = [module, "group=img", "reference=r", "points=gcp", "-n", "-o",
           "--overwrite", "--verbose", f"matcher={matcher}"]
    if matcher in DENSE_MATCHERS:
        cmd.append("dense=dense_m")
    cmd += extra
    env = os.environ.copy()
    env["GRASS_MESSAGE_FORMAT"] = "plain"
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    wall = time.monotonic() - t0
    (outdir / "stderr.log").write_text(p.stderr)
    if p.returncode:
        sys.exit(f"{matcher} failed (exit {p.returncode}); see {outdir/'stderr.log'}")

    info = {}
    m = re.search(r"Timing: device stage ([\d.]+) s, matching and filters "
                  r"([\d.]+) s, for (\d+) tiles?", p.stderr)
    if m:
        info = {"device_s": float(m.group(1)), "match_s": float(m.group(2)),
                "tiles": int(m.group(3))}

    csv = gs.read_command("v.db.select", map="gcp", format="csv", quiet=True)
    (outdir / "points.csv").write_text(csv)
    lines = [ln for ln in csv.splitlines() if ln.strip()]
    header = lines[0].split(",") if lines else []
    rows = [ln.split(",") for ln in lines[1:]]
    n_points = len(rows)
    n_inliers = (sum(1 for r in rows if r[header.index("inlier")] == "1")
                 if "inlier" in header else None)

    if matcher in DENSE_MATCHERS:
        for suf in DENSE_SUFFIXES:
            name = f"dense_m{suf}"
            if gs.find_file(name, element="cell")["name"]:
                gs.run_command("r.out.gdal", input=name,
                               output=str(outdir / f"dense{suf}.tif"),
                               format="GTiff", type="Float32", flags="c",
                               overwrite=True, quiet=True)

    binpath = shutil.which(module)
    meta = {
        "pair": pair["name"],
        "matcher": matcher,
        "module": module,
        "module_sha256": sha256(binpath) if binpath else None,
        "options": cmd[1:],
        "wall_s": round(wall, 2),
        "region": {k: region[k] for k in ("rows", "cols", "nsres", "ewres",
                                          "n", "s", "e", "w")},
        "n_points": n_points,
        "n_inliers": n_inliers,
        "upower": upower_state(),
        "inputs": {"query": {"path": qpath, "sha256": sha256(qpath)},
                   "reference": {"path": rpath, "sha256": sha256(rpath)}},
        "ran": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **info,
    }
    (outdir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{pair['name']}/{matcher}: {n_points} points, "
          f"{n_inliers} inliers, {info}", flush=True)


if __name__ == "__main__":
    main()
