# Baseline: what geovision's `match.py` does with RoMa today

P0.3 of the work plan (TODO.md): written from
`~/dev/MCP_geovision/src/geovision/match.py` (221 lines, read 2026-12-20)
so P12 can reproduce its results with `matchcl`. Geovision item 9
(`locate_in_reference` backed by RoMa) was done 2026-12-18; the expeSiteAlpha
result is report Section 7.17
(`~/Documents/LaTex/20261216_PERSO_MCP_Geovision_Study/expeSiteAlpha.tex`).

Nothing here is built by `matchcl`: geovision only detects and calls it.

## Entry point

`locate(query, reference, max_px=1600, ref_window_lonlat=None, method="auto")`
returns the query footprint (lon/lat corners and centre) in the
reference. `method="auto"` tries SIFT first and falls back to RoMa when
SIFT fails or is unsure; with both tried, the result with more inliers
wins (`tried` lists both).

## Preprocessing (`_gray`, same for both matchers)

- The reference is opened with GDAL (`open_raster`); if
  `ref_window_lonlat` is given, it is converted to a pixel window
  (`lonlat_to_pixel`) and clamped to the raster.
- The query is read decimated so its longest side is at most `max_px`
  (1600); the reference at most `max_px * 2` (3200), within the window
  if any (`read_sample`: GDAL average resampling, nodata becomes NaN).
- Up to the first three bands are read; `nanmean` over the bands gives
  a grayscale. NaN are filled with the 2nd percentile, then a 2-98
  percentile stretch maps the rest to uint8.
- `scale` = full raster width / grayscale width, used to map matched
  pixels back to full-reference pixels.

So matching runs on small grayscale uint8 images, not on the full
rasters.

## SIFT path (`_sift_pairs`)

`cv2.SIFT_create(nfeatures=8000)`, FLANN kd-tree (5 trees, 64 checks),
ratio test 0.75; needs at least 10 keypoints per image. Matches go
straight to the estimation below.

## RoMa path (`_roma`, `_roma_pairs`, `n=5000`)

The model (built once per process, `_ROMA` global):

- RoMa outdoor on the **CPU**, imported from the user's clone
  `~/dev/RoMa` (`sys.path`), weights from `~/models/roma`:
  `roma_outdoor.pth` and `dinov2_vitl14_pretrain.pth`
  (`models_dir()`, overridable with `$GEOVISION_MODELS`);
- `coarse_res=560`, `upsample_res=864` (RoMa's own parameters),
  `amp_dtype=torch.float32` (no AMP), `use_custom_corr=False` (the
  PyTorch local-correlation, not the CUDA one),
  `torch.set_float32_matmul_precision("highest")`;
- `loguru` is stubbed with the standard logger (RoMa logs through it).

The pairs:

- the uint8 grayscale images are converted to PIL RGB
  (`Image.fromarray(q).convert("RGB")`);
- `model.match(ia, ib, device="cpu")` gives the warp and the certainty
  (RoMa v1: DINOv2 ViT-L/14 + VGG19-BN + Gaussian process + coordinate
  decoder, refiners included);
- `model.sample(warp, cert, num=5000)` samples the dense field by
  certainty, balanced over the image (RoMa's own `sample`, KDE-weighted
  rejection);
- `model.to_pixel_coordinates(m, qH, qW, rH, rW)` maps the samples to
  pixel coordinates of the two **grayscale images** (not the full
  rasters);
- results are cached by content:
  `sha1(q.tobytes() + r.tobytes() + str((q.shape, r.shape, n)))[:16]`
  in `~/.cache/geovision/roma/<key>.npz` as `src`, `dst` float32
  (N, 1, 2) — a CPU run takes about 5 min per pair (report 7.17).

## Estimation and the answer (`_locate_pairs`)

- `cv2.findHomography(src, dst, cv2.RANSAC, 5.0)` — `src` are the query
  pixels, `dst` the reference pixels, threshold **5.0 px in grayscale
  image space**. Fewer than 12 matches: failed with advice.
- Confidence: `high` if inliers >= 60 and inliers/matches > 0.3,
  `medium` if inliers >= 25, else `low` (`matches` is the sample count,
  5000 for RoMa).
- The query's four corners and centre are mapped through H, then to
  reference pixels with the window offset and `scale`, then to
  lon/lat (`pixel_to_lonlat`).
- Plausibility check (when the query is itself georeferenced): the
  matched footprint width must be within 0.8-1.25 of the query's own
  georeferenced width, and its centre within `max(20 m, 0.25 * own
  width)` of the query's own centre; otherwise `plausible=False` and
  confidence `low` with a warning to narrow the search. The report's
  lesson: a learned matcher always returns an answer, only an
  independent measure tells a match from a confident mistake.

## The expeSiteAlpha pair (report Section 7.17)

- Query: the drone's true colour of the targets' window — October 2026,
  0.12 m, 112 m wide, UTM 31N (the cube's 0.03 m bands block-averaged
  4x; the four cached RoMa runs in `~/.cache/geovision/roma` have
  grayscale inputs of about 900 x 647 px, consistent with it).
- Reference: LiDAR HD rasters (June 2021, 0.5 m, Lambert-93): a
  hillshade of the surface model (MNH) and the height model (MNT)
  itself, from tiles `LHD_FXX_0922_6276` / `0923_6276`
  (`~/RSDATA/LidarHD`).
- Searched over 600 m of LiDAR, every match was wrong (SIFT: three
  matches; RoMa: consistent-looking homographies — 810 inliers of
  5000 on the hillshade — placed 114 and 457 m away). Searched over the
  window's own extent plus about 50 m, RoMa placed the window on the
  hillshade **5.7 m** from its own georeferencing, footprint 104 m for
  112 m — accepted by the check. On the height model and with SIFT the
  footprints came out 0.2 to 20 m wide and were rejected. Each RoMa
  run about 5 min on the CPU.

## What P12 must reproduce (and what changes)

Reproduce, through `matchcl`:

- the sample count (`num=5000`) and the balanced-by-certainty sampling
  (P4's `src/sample.c` against RoMa's `sample`, TODO risk 4: compare
  inlier counts on the expeSiteAlpha pair);
- the resolutions: geovision's `coarse_res=560`, `upsample_res=864`
  map onto `matchcl_match_options_default`'s coarse and upsample
  resolutions; the 1600/3200 px decimation stays geovision's
  preprocessing (the library takes arrays);
- the pixel conversion: `to_pixel_coordinates` on the grayscale sizes,
  the homography at 5.0 px in that space, the corner mapping back with
  the window offset and scale;
- the SIFT-first order, the content cache, and the plausibility check
  (which can use `matchcl.estimate` and `plausible`).

Changes P12 brings (geovision TODO item 9's remainder):

- the matcher becomes `matchcl` `roma_v2ref` by default (RoMa + RoMa v2
  refiners, with the predicted `sd`), `matchanything` for cross-modal
  pairs when present — geovision today runs RoMa v1 only;
- `torch`, `PIL` and the `~/dev/RoMa` path leave the run time;
- detection: `matchcl info --json` on PATH or `import matchcl`; if
  missing or weights absent, `locate_in_reference` says so and names
  the packages. It never fetches or builds anything itself.

Note: geovision matches grayscale (one band replicated by
`convert("RGB")`); `matchcl_image_from_array` takes 1 or 3 bands, so
the grayscale can stay one band. The addon, by contrast, requires
three-band groups — the P0.1 goldens therefore run the addon on
three-band inputs (doc/pairs.md).