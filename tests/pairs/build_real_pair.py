#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""Write the real-imagery search golden (tests/golden_check.c) from a pair.

The pair is two georeferenced 8-bit RGB rasters on one grid: the query (a
chip) somewhere inside the reference (the scene around it). Nothing here
selects the window - the pair comes from wherever the caller built it, so the
selection can live in another project while the golden stays here. The pair
doc/pairs.md records came from geovision, which cuts a chip out of an IGN BD
ORTHO tile it fetched with no key:

    python3 bench/fetch_geopf_ortho.py --lon 5.7573 --lat 43.5452 --grid 6 \
        --out ~/RSDATA/GEO_PF/pourrieres_bdortho_z20.tif          # in MCP_geovision
    python3 bench/search_golden.py --rgb ~/RSDATA/GEO_PF/pourrieres_bdortho_z20.tif \
        --build-only                                              # writes the pair
    python3 tests/pairs/build_real_pair.py \
        --query     ~/.cache/geovision/bench/search_golden/chip.tif \
        --reference ~/.cache/geovision/bench/search_golden/ref.tif \
        --source "IGN BD ORTHO (Licence Ouverte) 0.2 m at Pourrieres (Var), \
via MCP_geovision bench/search_golden.py"

It writes three things into tests/golden/pairs/<name>/ (default ortho_chip):

    query.rgb, reference.rgb   raw interleaved u8, W x H x 3, no header
    pair.txt                   the keys golden_check reads
    pair.json                  provenance, the truth, the sha256 of both dumps

Raw dumps rather than GeoTIFFs because only the command links GDAL: the
library and its checks must read the pair with nothing but fread().

The imagery itself stays out of git (.gitignore says so, and the licence note
with it): these files are derived from a source the caller fetched, and a
machine without them gets NOT RUN from golden_check, which is not a pass.

The truth - where the chip actually sits inside the reference - is read back
from the two files' own geotransforms, never assumed, and the chip has to lie
inside the reference or the pair is refused: a golden whose truth is outside
its own scene pins nothing.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()
osr.UseExceptions()

REPO = Path(__file__).resolve().parent.parent.parent


def read_rgb(path: Path):
    """The three bands as H x W x 3 uint8, plus the geotransform and the CRS."""
    ds = gdal.Open(str(path))
    if ds is None:
        raise SystemExit(f"{path}: GDAL cannot open it")
    if ds.RasterCount < 3:
        raise SystemExit(f"{path}: {ds.RasterCount} bands, this golden wants 8-bit RGB")
    a = np.dstack([ds.GetRasterBand(i).ReadAsArray() for i in (1, 2, 3)])
    if a.dtype != np.uint8:
        raise SystemExit(f"{path}: band type {a.dtype}, this golden wants 8-bit")
    srs = osr.SpatialReference(wkt=ds.GetProjection())
    return np.ascontiguousarray(a), ds.GetGeoTransform(can_return_null=True), srs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--query", required=True, help="the chip: a georeferenced 8-bit RGB raster")
    ap.add_argument("--reference", required=True, help="the scene that contains it, same grid and CRS")
    ap.add_argument("--name", default="ortho_chip", help="pair folder name (default %(default)s)")
    ap.add_argument("--out", default=None, help="output folder (default tests/golden/pairs/<name>)")
    ap.add_argument("--source", default="", help="where the imagery came from, for pair.json")
    a = ap.parse_args()

    qp, rp = Path(a.query).expanduser(), Path(a.reference).expanduser()
    qa, qgt, qsrs = read_rgb(qp)
    ra, rgt, rsrs = read_rgb(rp)
    ah, aw = qa.shape[:2]
    bh, bw = ra.shape[:2]
    if aw > bw or ah > bh:
        raise SystemExit(f"the query ({aw}x{ah}) must be no larger than the reference ({bw}x{bh})")
    if qsrs.ExportToWkt() != rsrs.ExportToWkt():
        raise SystemExit("the two files are not in the same CRS")
    if not qgt or not rgt:
        raise SystemExit("both files need a geotransform: the truth comes from it")
    cell, cell_r = abs(qgt[1]), abs(rgt[1])
    if abs(cell - cell_r) > 1e-9 or abs(qgt[2]) + abs(qgt[4]) + abs(rgt[2]) + abs(rgt[4]) > 1e-9:
        raise SystemExit(f"cell sizes differ ({cell} vs {cell_r}) or the grids are rotated")
    epsg = qsrs.GetAuthorityCode(None) or "?"

    # The truth, from the two geotransforms: the chip's west edge is this many
    # cells east of the reference's, its north edge this many cells south.
    dx = (qgt[0] - rgt[0]) / cell
    dy = (rgt[3] - qgt[3]) / cell
    if abs(dx - round(dx)) > 1e-6 or abs(dy - round(dy)) > 1e-6:
        raise SystemExit(f"the chip is not on the reference's grid ({dx}, {dy} cells)")
    dx, dy = round(dx), round(dy)
    if not (0 <= dx and dx + aw <= bw and 0 <= dy and dy + ah <= bh):
        raise SystemExit(
            f"the chip sits at ({dx}, {dy}) cells, {aw}x{ah} in a {bw}x{bh} reference: "
            "it is not inside it, so it cannot be the truth of a search"
        )

    out = Path(a.out).expanduser() if a.out else REPO / "tests" / "golden" / "pairs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    dumps = {}
    for tag, arr in (("query", qa), ("reference", ra)):
        p = out / f"{tag}.rgb"
        p.write_bytes(arr.tobytes())
        dumps[tag] = {"sha256": hashlib.sha256(arr.tobytes()).hexdigest(), "bytes": p.stat().st_size}

    keys = {
        "name": a.name,
        "cols_a": aw,
        "rows_a": ah,
        "cols_b": bw,
        "rows_b": bh,
        "res_m": f"{cell:.6g}",
        "truth_dx": dx,
        "truth_dy": dy,
        "query_sha256": dumps["query"]["sha256"],
        "reference_sha256": dumps["reference"]["sha256"],
        "source": a.source or "unrecorded",
    }
    (out / "pair.txt").write_text("".join(f"{k} {v}\n" for k, v in keys.items()), encoding="ascii")
    (out / "pair.json").write_text(
        json.dumps(
            {
                "name": a.name,
                "kind": "real imagery, same sensor (RGB orthophoto): a chip searched in its own scene",
                "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "inputs": {"query": str(qp), "reference": str(rp)},
                "crs": f"EPSG:{epsg}",
                "cell_m": cell,
                "query_size_wh": [aw, ah],
                "reference_size_wh": [bw, bh],
                "chip_cell_in_ref": [dx, dy],
                "chip_m": [aw * cell, ah * cell],
                "source": a.source or "unrecorded",
                "dumps": dumps,
                "note": "derived from licensed imagery and kept out of git; rebuild with tests/pairs/build_real_pair.py",
            },
            indent=1,
        )
        + "\n",
        encoding="ascii",
    )

    print(f"wrote {out}")
    print(f"  query     {aw} x {ah} px ({aw * cell:.1f} x {ah * cell:.1f} m)   {dumps['query']['sha256'][:16]}")
    print(f"  reference {bw} x {bh} px ({bw * cell:.1f} x {bh * cell:.1f} m)   {dumps['reference']['sha256'][:16]}")
    print(f"  truth     the chip is at cell ({dx}, {dy}) of the reference = ({dx * cell:.1f}, {dy * cell:.1f}) m")
    print(f"  grid      EPSG:{epsg} at {cell} m, both files")
    print(f"run it:   build/golden_check   (or MATCHCL_GOLDEN_PAIR={out} build/golden_check)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
