# The three P0.1 pairs

P0.1 of TODO.md runs the addon on three pairs, for each of the five
default-licence matchers (`disk`, `eloftr`, `matchanything`, `roma`,
`roma_v2ref`), saving matches, dense fields and timings as
`tests/golden/addon_*`. This document fixes what the pairs are, so the
goldens are reproducible. `tests/pairs/build_pairs.py` builds them
deterministically from the sources below into `tests/golden/pairs/`;
nothing is downloaded.

The addon reads both images of a pair on the **current region grid**
(`image.c`, `Rast_get_d_row`); a map smaller than the region yields
NULLs outside its extent and a map larger than the region is read where
the region falls in it, so the harness sets the region to the reference's
extent: the query of the `expeSiteAlpha_lidar` pair, smaller than the reference
window, is read with NULL margins its validity mask ignores, which is
the report 7.17's geometry (the query inside a larger searched area).
Stretching is per band (`image.c`: bands outside 0..255 are stretched
between their 2nd and 98th percentiles, per band), so bands in natural
units are fine.

## 1. `s2_ream` — same sensor, two dates

Sentinel-2 MSI over the REAM naval base, the same sensor and the same
10 m grid for both dates (UTM 48N, EPSG:32648, 330 x 360 cells,
346800..350100 E, 1160900..1164500 N).

- Query: 2017-02-13, bands B04/B03/B02 (red, green, blue).
- Reference: 2023-03-14, same bands.

Both dates are the clearest of the ten in the location
(cloud share 0.03 % and 0.13 %, from the `cloudy_<date>@analysis` maps
of the `ream_naval_base` project). Six years apart, so vessels and
coastal works changed — a real same-sensor pair with real change.

Sources (read-only): `~/RSDATA/REAM_Naval_Base/sentinel2/<date>/
s2_<date>_B0{2,3,4}.tif`, UInt16, nodata 65535. The three bands are
stacked per date into one 3-band GeoTIFF (nodata kept); no resampling,
both dates already share the grid.

## 2. `expeSiteAlpha_lidar` — cross-modal, drone vs LiDAR HD

The pair of report section 7.17 (geovision placed the drone window on
the LiDAR hillshade 5.7 m from its own georeferencing, expeSiteAlpha site,
43.5435 N 5.7580 E).

- Query: the drone's true colour over the targets, from geovision's
  cached band rasters `~/.cache/geovision/grass/b_{red,green,blue}_*.tif`
  (0.03 m, UTM 31N, EPSG:32631, x 722755.94..722868.08,
  y 4824822.82..4824903.52, 112 x 81 m, Float32, nodata NaN).
  Each band is 4x block-averaged to 0.12 m (the last two rows and
  columns, which do not fill a block, are dropped): 934 x 672 cells,
  Float32, nodata NaN. This is the query's resolution as used by
  geovision's 0.12 m decimation.
- Reference: LiDAR HD tiles `LHD_FXX_0922_6276` and `0923_6276`
  (`~/RSDATA/LidarHD`, 0.5 m, Lambert-93, EPSG:2154, Float32,
  nodata -9999): the MNH hillshade (geovision's `hillshade()`,
  azimuth 315, altitude 45, at the native 0.5 m), the MNT and the MNS,
  windowed to the query extent plus 50 m on every side (the report's
  narrowed search), then warped onto the query grid (0.12 m, average
  resampling). Three bands: hillshade (0..255), MNT (m), MNS (m); the
  addon stretches the bands outside 0..255 per band.

The window (query extent + 50 m, snapped to the 0.5 m tile grid) lies
entirely inside the two tiles, so no tile-edge nodata.

## 3. `synthetic` — a warp with a known field

The addon's own evaluation design, `tests/eval/eval_synthetic.py` of
the addon (copied to `tests/pairs/`, changes in `doc/sync.md`), which
builds five seeded scenarios on a reference: translation, affine (0.3 deg,
1.002), smooth (six Gaussian bumps), objects (40 pasted patches) and
radiometric (gamma, gain, offset, blur, noise), each a shift of a few
cells of a 2048 x 2048 window, seed 20261014.

- Reference: the same drone window as pair 2's query, at its native
  0.03 m (3738 x 2690, UTM 31N), stacked to one 3-band GeoTIFF.
  Reusing the scene keeps the three pairs on two sites and needs no
  extra data; the scenarios, not the scene, are what this pair tests.
- Query: none built — `eval_synthetic.py` generates each scenario
  image from the reference with the known field.

## Goldens

### Observed results (P0.1, 2026-12-20)

`s2_ream`, one tile: all five matchers match well (362–1052 control
points, mostly inliers; the per-band stretches are in each `stderr.log`).

`expeSiteAlpha_lidar`, the full search window (4 tiles): the addon's own result
is weak — `disk` 1160 points but 16 inliers, `eloftr` 142/12,
`matchanything` 12/0, `roma` 1/0, `roma_v2ref` 0/0. The drone-to-LiDAR
gap is what the report section 7.17's 5.7 m needed a narrowed search
for; the goldens record the addon's full-window behaviour as it is.
P12 must beat these numbers, and the 5.7 m of the report, with a
narrowed search window (the library's `search window in B` option,
TODO P6).

### Layout

- `tests/golden/pairs/<pair>/`: the built inputs + `pair.json`
  (sizes, grid, sources, sha256 of the small source files).
- `tests/golden/addon_<pair>__<matcher>/`: for pairs 1-2, `points.csv`
  (every column of the points table: `src_east/north`, `ref_east/north`,
  `dx`, `dy`, `shift`, `dist`, `tile`, `refined`, `matches`, `weight`,
  `res`, `inlier`, `sd`, `cycle`), the dense rasters as GeoTIFF for the
  dense-capable matchers (`roma`, `roma_v2ref`: `_dx`, `_dy`,
  `_certainty`, `_sd`), `stderr.log` (the module's full output: per-band
  stretches, timings) and `meta.json` (wall and stage timings, tile
  count, upower state, binary sha256, input sha256). For the synthetic
  pair, `eval_synthetic.py`'s own outputs (`synthetic.json`,
  `points_<scenario>.csv`) per scenario, plus the dense rasters with
  `--save-dense`.
- `tests/golden/ref_<pair>__<matcher>/`: the PyTorch reference goldens
  (P0.2): the reference-side intermediate arrays as `.npy`
  (`tests/ref/run_ref_goldens.sh`, the comparison scripts in
  `tests/ref/`), next to `compare.log` — the module-vs-PyTorch
  differences on the same dumped inputs — and `module.log`. The
  library's unit tests compare against both these and the addon runs.

Runs go through `grass --tmp-project <reference.tif> --exec ...` (a
temporary project, deleted at exit, never the user's PERMANENT), the
module with `-n` (no group writes) and `-o` (no download), and leave no
`.gislock` in any user mapset. Timings are logged on mains power
(`upower` state recorded in `meta.json`); the per-run baseline table is
`tests/golden/timings.md` (`tests/pairs/timing_summary.py` rebuilds it).
