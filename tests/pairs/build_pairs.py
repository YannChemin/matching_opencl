#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""Build the three P0.1 pairs (doc/pairs.md) into tests/golden/pairs/.

Deterministic, no network, reads only from the sources documented in
doc/pairs.md:

- s2_ream:     ~/RSDATA/REAM_Naval_Base/sentinel2/<date>/s2_<date>_B0*.tif
- expeSiteAlpha_lidar:  ~/.cache/geovision/grass/b_{red,green,blue}_*.tif and
               ~/RSDATA/LidarHD/LHD_FXX_{0922,0923}_6276_{MNH,MNS,MNT}_*.tif
- synthetic:   the cached geovision drone bands at native 0.03 m

Usage: build_pairs.py [output_dir]   (default: <repo>/tests/golden/pairs)

Each pair directory gets query.tif / reference.tif (the synthetic pair
only a reference.tif, eval_synthetic.py builds the queries) and a
pair.json manifest with sizes, grid, sources and their sha256.
"""

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()

HOME = Path(os.environ.get("HOME", str(Path.home())))
REPO = Path(__file__).resolve().parent.parent.parent

# Pair 2: the query grid and the LiDAR window, doc/pairs.md.
expeSiteAlpha_MARGIN_M = 50.0  # the report 7.17's narrowed search
L93_ANCHOR = (921999.75, 6276000.25)  # the 0.5 m tile grid
LIDAR_NODATA = -9999.0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def srs_of(path):
    with gdal.Open(str(path)) as ds:
        return ds.GetProjection()


def write_stack(bands, path, gt, srs, dtype, nodata):
    """Stack (H, W) arrays into one 3-band GeoTIFF."""
    h, w = bands[0].shape
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(
        str(path), w, h, 3, dtype,
        options=["TILED=YES", "COMPRESS=LZW", "BIGTIFF=IF_SAFER"],
    )
    ds.SetGeoTransform(gt)
    ds.SetProjection(srs)
    for b, a in enumerate(bands, 1):
        band = ds.GetRasterBand(b)
        band.WriteArray(a)
        band.SetNoDataValue(nodata)
        band.FlushCache()
    ds.FlushCache()
    ds = None
    return (w, h)


def glob1(pattern, what):
    hits = sorted(HOME.glob(pattern))
    if len(hits) != 1:
        sys.exit(f"{what}: expected one file matching {pattern}, found {len(hits)}")
    return hits[0]


# ---------------------------------------------------------------- pair 1


def build_s2(out):
    """s2_ream: Sentinel-2 RGB of two dates on the shared 10 m grid."""
    d = out / "s2_ream"
    d.mkdir(parents=True, exist_ok=True)
    sizes, sources = {}, {}
    for role, date in (("query", "20170213"), ("reference", "20230314")):
        src_dir = HOME / f"RSDATA/REAM_Naval_Base/sentinel2/{date[:4]}-{date[4:6]}-{date[6:]}"
        bands = []
        for b in ("B04", "B03", "B02"):
            p = src_dir / f"s2_{date}_{b}.tif"
            with gdal.Open(str(p)) as ds:
                bands.append(ds.GetRasterBand(1).ReadAsArray())
            sources[p.name] = {"path": str(p), "sha256": sha256(p)}
        with gdal.Open(str(src_dir / f"s2_{date}_B04.tif")) as ds:
            gt, srs = ds.GetGeoTransform(), ds.GetProjection()
        sizes[role] = write_stack(bands, d / f"{role}.tif", gt, srs,
                                  gdal.GDT_UInt16, 65535.0)
    (d / "pair.json").write_text(json.dumps({
        "name": "s2_ream",
        "kind": "same-sensor, two dates (Sentinel-2 MSI, UTM 48N)",
        "query": "query.tif",
        "reference": "reference.tif",
        "query_size": sizes["query"],
        "reference_size": sizes["reference"],
        "resolution_m": 10.0,
        "crs": "EPSG:32648",
        "grid": "both dates share it (346800..350100 E, 1160900..1164500 N)",
        "dates": {"query": "20170213", "reference": "20230314"},
        "cloud_share": {"query": 0.0003, "reference": 0.0013},
        "sources": sources,
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=1) + "\n")
    print(f"s2_ream: {sizes['query']} {sizes['reference']}")


# ---------------------------------------------------------------- pair 2


def block_average(a, f=4):
    """NaN-aware f x f block mean; blocks with no valid cell stay NaN."""
    h, w = a.shape
    h2, w2 = h // f, w // f
    b = a[: h2 * f, : w2 * f].reshape(h2, f, w2, f)
    ok = ~np.isnan(b)
    cnt = ok.sum(axis=(1, 3))
    total = np.where(ok, b, 0.0).sum(axis=(1, 3))
    return np.where(cnt > 0, total / np.maximum(cnt, 1), np.nan).astype(np.float32)


def snap_out(v, anchor, res, up):
    """Snap v outward to the grid anchored at anchor."""
    k = (v - anchor) / res
    k = np.ceil(k) if up else np.floor(k)
    return float(anchor + k * res)


def hillshade(z, px=0.5, az=315.0, alt=45.0):
    """geovision render.py hillshade(), on nan-filled input."""
    zf = np.nan_to_num(z, nan=float(np.nanmean(z)) if np.isfinite(z).any() else 0.0)
    gy, gx = np.gradient(zf, px)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azr, altr = np.radians(360 - az + 90), np.radians(alt)
    hs = np.sin(altr) * np.sin(slope) + np.cos(altr) * np.cos(slope) * np.cos(azr - aspect)
    return (np.clip(hs, 0, 1) * 255).astype(np.uint8)


def build_expeSiteAlpha(out):
    """expeSiteAlpha_lidar: drone 0.12 m RGB vs LiDAR HD hillshade/MNT/MNS."""
    d = out / "expeSiteAlpha_lidar"
    d.mkdir(parents=True, exist_ok=True)
    sources = {}

    # Query: the cached geovision bands, 4x block-averaged to 0.12 m.
    red = glob1(".cache/geovision/grass/b_red_*.tif", "drone red band")
    green = glob1(".cache/geovision/grass/b_green_*.tif", "drone green band")
    blue = glob1(".cache/geovision/grass/b_blue_*.tif", "drone blue band")
    for p in (red, green, blue):
        sources[p.name] = {"path": str(p), "sha256": sha256(p)}
    with gdal.Open(str(red)) as ds:
        gt, srs = ds.GetGeoTransform(), ds.GetProjection()
        w, h = ds.RasterXSize, ds.RasterYSize
    qbands = []
    for p in (red, green, blue):
        with gdal.Open(str(p)) as ds:
            qbands.append(block_average(ds.GetRasterBand(1).ReadAsArray()))
    qgt = (gt[0], 0.12, gt[2], gt[3], gt[4], -0.12)
    qsize = write_stack(qbands, d / "query.tif", qgt, srs, gdal.GDT_Float32, np.nan)

    # The reference window: the block-averaged query extent plus a margin
    # of whole query pixels (417 x 0.12 m = 50.04 m, the report 7.17's
    # narrowed search), on the query's own pixel grid.
    margin_px = int(np.ceil(expeSiteAlpha_MARGIN_M / 0.12))
    qx0, qy1 = qgt[0], qgt[3]
    rx0 = qx0 - margin_px * 0.12
    ry1 = qy1 + margin_px * 0.12
    rw, rh = qsize[0] + 2 * margin_px, qsize[1] + 2 * margin_px
    rgt = (rx0, 0.12, 0.0, ry1, 0.0, -0.12)

    # The same window in Lambert-93, padded 1 m and snapped outward to
    # the 0.5 m tile grid.
    src = osr.SpatialReference(srs)
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(2154)
    tr = osr.CoordinateTransformation(src, dst)
    pts = [tr.TransformPoint(x, y) for x in (rx0 - 1, rx0 + rw * 0.12 + 1)
           for y in (ry1 - rh * 0.12 - 1, ry1 + 1)]
    cx = [p[0] for p in pts]
    cy = [p[1] for p in pts]
    lwin = (
        snap_out(min(cx), L93_ANCHOR[0], 0.5, False),
        snap_out(min(cy), L93_ANCHOR[1], 0.5, False),
        snap_out(max(cx), L93_ANCHOR[0], 0.5, True),
        snap_out(max(cy), L93_ANCHOR[1], 0.5, True),
    )

    # Raw products on the Lambert-93 window. The window is on the tile
    # grid, so the tiles are read by index and stitched, no resampling.
    prod = {}
    for what in ("MNH", "MNS", "MNT"):
        acc = np.full((int(round((lwin[3] - lwin[1]) / 0.5)),
                       int(round((lwin[2] - lwin[0]) / 0.5))), np.nan, np.float32)
        for t in ("0922", "0923"):
            p = HOME / f"RSDATA/LidarHD/LHD_FXX_{t}_6276_{what}_O_0M50_LAMB93_IGN69.tif"
            sources[p.name] = {"path": str(p), "sha256": sha256(p)}
            with gdal.Open(str(p)) as ds:
                tgt = ds.GetGeoTransform()
                ox, oy = int(round((lwin[0] - tgt[0]) / 0.5)), int(round((tgt[3] - lwin[3]) / 0.5))
                ww, hh = acc.shape[1], acc.shape[0]
                # Clip the tile window to the tile.
                x0, y0 = max(ox, 0), max(oy, 0)
                x1, y1 = min(ox + ww, ds.RasterXSize), min(oy + hh, ds.RasterYSize)
                if x1 <= x0 or y1 <= y0:
                    continue
                a = ds.GetRasterBand(1).ReadAsArray(x0, y0, x1 - x0, y1 - y0)
                acc[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = np.where(a == LIDAR_NODATA, np.nan, a)
        prod[what] = acc

    # The reference, warped onto the query grid: hillshade at the native
    # 0.5 m (geovision's formula, nodata filled with the mean as geovision
    # does), then MNT and MNS, average resampling.
    z = prod["MNH"]
    z = np.nan_to_num(z, nan=float(np.nanmean(z)) if np.isfinite(z).any() else 0.0)
    hs = hillshade(z, 0.5).astype(np.float32)
    bands_l93 = [hs,
                 np.where(np.isnan(prod["MNT"]), -9999.0, prod["MNT"]),
                 np.where(np.isnan(prod["MNS"]), -9999.0, prod["MNS"])]
    lh, lw = bands_l93[0].shape
    # The destination is created with the target grid first, else the
    # reprojection would copy the source's; nodata travels in the band
    # metadata (this binding has no nodata arguments).
    mem = gdal.GetDriverByName("MEM").Create("", lw, lh, 3, gdal.GDT_Float32)
    mem.SetGeoTransform((lwin[0], 0.5, 0.0, lwin[3], 0.0, -0.5))
    mem.SetProjection(dst.ExportToWkt())
    for b, a in enumerate(bands_l93, 1):
        band = mem.GetRasterBand(b)
        band.WriteArray(a)
        band.SetNoDataValue(LIDAR_NODATA)
    out_ds = gdal.GetDriverByName("MEM").Create("", rw, rh, 3, gdal.GDT_Float32)
    out_ds.SetGeoTransform(rgt)
    out_ds.SetProjection(srs)
    for b in range(1, 4):
        out_ds.GetRasterBand(b).SetNoDataValue(LIDAR_NODATA)
    gdal.ReprojectImage(mem, out_ds, None, None, gdal.GRA_Average)
    refbands = []
    for b in range(1, 4):
        a = out_ds.GetRasterBand(b).ReadAsArray()
        refbands.append(np.where(a == LIDAR_NODATA, np.nan, a).astype(np.float32))
    rsize = write_stack(refbands, d / "reference.tif", rgt, srs,
                        gdal.GDT_Float32, np.nan)

    (d / "pair.json").write_text(json.dumps({
        "name": "expeSiteAlpha_lidar",
        "kind": "cross-modal (drone true colour vs LiDAR HD)",
        "query": "query.tif",
        "reference": "reference.tif",
        "query_size": qsize,
        "reference_size": rsize,
        "resolution_m": 0.12,
        "crs": "EPSG:32631",
        "grid": "query grid; the reference (0.5 m Lambert-93 hillshade/MNT/MNS, "
               "query extent + 50 m margin) reprojected onto it, average resampling",
        "margin_px": margin_px,
        "lidar_window_l93": [round(v, 1) for v in lwin],
        "sources": sources,
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=1) + "\n")
    print(f"expeSiteAlpha_lidar: query {qsize} reference {rsize}")


# ---------------------------------------------------------------- pair 3


def build_synthetic(out):
    """synthetic: the drone window at native 0.03 m as the reference."""
    d = out / "synthetic"
    d.mkdir(parents=True, exist_ok=True)
    red = glob1(".cache/geovision/grass/b_red_*.tif", "drone red band")
    green = glob1(".cache/geovision/grass/b_green_*.tif", "drone green band")
    blue = glob1(".cache/geovision/grass/b_blue_*.tif", "drone blue band")
    bands = []
    with gdal.Open(str(red)) as ds:
        gt, srs = ds.GetGeoTransform(), ds.GetProjection()
    for p in (red, green, blue):
        with gdal.Open(str(p)) as ds:
            bands.append(ds.GetRasterBand(1).ReadAsArray())
    size = write_stack(bands, d / "reference.tif", gt, srs, gdal.GDT_Float32, np.nan)
    (d / "pair.json").write_text(json.dumps({
        "name": "synthetic",
        "kind": "synthetic warp with a known field (eval_synthetic.py)",
        "query": None,
        "reference": "reference.tif",
        "reference_size": size,
        "resolution_m": 0.03,
        "crs": "EPSG:32631",
        "scenarios": "translation,affine,smooth,objects,radiometric",
        "seed": 20261014,
        "window": 2048,
        "sources": {p.name: {"path": str(p), "sha256": sha256(p)}
                    for p in (red, green, blue)},
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=1) + "\n")
    print(f"synthetic: reference {size}")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "tests/golden/pairs"
    out.mkdir(parents=True, exist_ok=True)
    build_s2(out)
    build_expeSiteAlpha(out)
    build_synthetic(out)
    print(f"pairs built in {out}")


if __name__ == "__main__":
    main()
