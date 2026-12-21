# Addon sync

TODO risk 2: until P11, fixes in the addon (`~/dev/i.coregistration.opencl`)
and in the library must be carried both ways. This file records the addon
commit each file taken from the addon was at, and any local change made
when copying it out. The addon tree is never edited before P11.

| addon commit | date | note |
|---|---|---|
| `3832275dc69891318b65cec92d07de70d3e07d36` | 2026-10-15 | state at P0 (2026-12-20): only CLAUDE.md and TODO.md modified in the working tree; installed binary `/usr/local/grass86/bin/i.coregistration.opencl` built 2026-12-02 from this state |

## Files taken out so far

| addon file | copied to | change |
|---|---|---|
| `tests/eval/eval_synthetic.py` | `tests/pairs/eval_synthetic.py` | `r.external` without `flags="o"` (not a parameter of the GRASS 8.6.0dev here; the addon version would fail the same way); added `--save-dense`: after each scenario, `r.out.gdal` the scenario's dense rasters (`dense_<scenario>_{dx,dy,certainty[,sd]}`, `-c` to skip the colour table) into the output directory, so the golden keeps the dense fields, not only their scores; `--save-dense` implies `--dense` |
| `tests/reference_compare.py` | `tests/ref/reference_compare.py` | added the `REF_GOLDEN_DIR` switch: with it set, the reference-side arrays (kornia's heatmaps, dense descriptors, keypoints, AdaLAM matches and distances) are saved as `.npy` goldens (P0.2); the comparison itself is unchanged |
| `tests/reference_compare_eloftr.py` | `tests/ref/reference_compare_eloftr.py` | same `REF_GOLDEN_DIR` switch, saving the backbone, coarse and fine features, the coarse matches with their confidences and the fine matches; this one copy serves `matcher=eloftr` and `matcher=matchanything` (its weights folder is an argument) |
| `tests/reference_compare_roma.py` | `tests/ref/reference_compare_roma.py` | same `REF_GOLDEN_DIR` switch, saving the DINOv2 and GP outputs, the coarse and refined flows and confidences, and the final flow and certainty; also serves `matcher=matchanything_roma` via its `--weights` (licence, TODO Section 7) |
| `tests/reference_compare_roma2.py` | `tests/ref/reference_compare_roma2.py` | same `REF_GOLDEN_DIR` switch, saving the refiners' flows and confidences at each scale and the final flow and certainty |

## P1: library extraction (2026-12-20)

The Section 2 files of the TODO, copied from the addon commit above into
`src/`, `src/kernels/` and `tests/`. Conversion applied to every copied C
file:

- `#include <grass/gis.h>` and `#include <grass/glocale.h>` dropped,
  `#include "log.h"` added where needed.
- `G_fatal_error` → `mc_fatal`, `G_warning` → `mc_warning`, `G_message` →
  `mc_message`, `G_verbose_message` → `mc_verbose`, `G_debug` → `mc_debug`,
  `G_malloc`/`G_calloc`/`G_realloc`/`G_free` → `mc_malloc`/`mc_calloc`/
  `mc_realloc`/`mc_free`, `G_store` → `mc_strdup`, `G_asprintf` →
  `mc_asprintf`. `src/log.c` implements them (after `sam3_opencl`'s
  `compat.c`): a fatal error unwinds to the API frame and returns a
  `MATCHCL_E*` code with the message; the library never calls `exit()`.
- `G_percent` → the progress callback: `src/progress.c` keeps the addon's
  plan-and-estimate logic (state now `_Thread_local`) and reports through
  `progress_raw()` to the context's `matchcl_progress_fn`; `src/download.c`
  reports its transfer the same way.
- `_()` kept as an identity macro in `src/log.h` (for a future gettext
  catalogue).
- Header guards `I_COREGISTRATION_OPENCL_*_H` → `MATCHCL_*_H`; file header
  `MODULE:` → `libmatchcl`; the maths is unchanged.
- Environment: `I_COREGISTRATION_OPENCL_PROFILE` → `MATCHCL_PROFILE_KERNELS`
  (`src/ocl.c`, comments in `src/ocl.h` and `src/ops.h`);
  `I_COREGISTRATION_OPENCL_DUMP` → `MATCHCL_DUMP` (comment in
  `src/matcher.h`).
- The four `.cl` kernels are byte-identical copies in `src/kernels/`,
  embedded at build time by `cmake/embed_kernels.cmake` (the addon's
  generated `*_cl.h` stay build products).

Per-file changes beyond the common conversion:

| addon file | copied to | change |
|---|---|---|
| `ocl_backend.c/.h` | `src/ocl.c`, `src/ocl.h` | the kernel includes moved above `kernel_sources[]` and name the arrays CMake generates (the addon's Makefile embedded bare string literals into the initializer); `getenv` renamed |
| `ops.c/.h`, `ops.cl` | `src/ops.c`, `src/ops.h`, `src/kernels/ops.cl` | maths unchanged |
| `pth_loader.c/.h` | `src/pth.c`, `src/pth.h` | 112 `G_*` calls converted; the safetensors reader stays in the same file (split into `src/safetensors.c` in P2 if wanted) |
| `download.c/.h` | `src/download.c`, `src/download.h` | progress via `progress_raw()`; the curl `USERAGENT` is left at `i.coregistration.opencl` until P2 settles the fetch identity |
| `progress.c/.h` | `src/progress.c`, `src/progress.h` | added `stage_name[]`, `progress_reset()` and `progress_raw()` (after `sam3_opencl`); `progress_seconds()` kept |
| `roma.c/.h`, `roma_kernels.cl` | `src/roma.c`, `src/roma.h`, `src/kernels/roma_kernels.cl` | maths unchanged |
| `eloftr.c/.h`, `eloftr_kernels.cl` | `src/eloftr.c`, `src/eloftr.h`, `src/kernels/eloftr_kernels.cl` | maths unchanged |
| `disk.c/.h`, `disk_kernels.cl` | `src/disk.c`, `src/disk.h`, `src/kernels/disk_kernels.cl` | maths unchanged |
| `adalam.c/.h` | `src/adalam.c`, `src/adalam.h` | host code, unchanged |
| `matcher.c/.h`, `matcher_{roma,eloftr,disk}.c/.h` | `src/matcher*.c/.h` | `struct matcher_tile` is already plain `(3, H, W)` float planes plus validity masks (no `Cell_head`); unchanged |
| `models.c/.h`, `robust.c/.h`, `maxflow.c/.h` | `src/models.c`, `src/robust.c`, `src/maxflow.c` | pure C already, unchanged |
| `tests/ops_check.c` | `tests/ops_check.c` | plain libc (`malloc`/`free`, `fprintf` + `exit`), `GPATH_MAX` → `PATH_MAX`, no `G_no_gisinit()`; prints the chosen device |
| `tests/robust_check.c` | `tests/robust_check.c` | same treatment |
| `tests/ops_compare.py` | `tests/ops_compare.py` | docstring only (CMake build) |
| `tests/robust_compare.py` | `tests/robust_compare.py` | looks for `build/robust_check` |

Not copied (they stay in the addon, TODO Section 2): `estimate.c/.h`,
`image.c/.h`, `gcp.c/.h`, `dense.c/.h`, `main.c`.

Extraction checks: `ldd libmatchcl.so.0` shows no `libgrass_*`; `nm -D`
exports only `matchcl_version` and `matchcl_abi_version`; the embedded
kernel strings are byte-identical to the addon's generated ones;
`ops_check` + `ops_compare.py` pass on the Iris Xe (41 cases, torch
float64 oracle, numpy comparison); `robust_check` and `robust_compare.py`
pass (0 failures).

## P2: weights (2026-12-20)

Nothing copied out this time: the weight wiring lived in the addon's
`main.c` (never copied, Section 2), and `src/pth.c` already reads all
four checkpoint formats. New library code:

- `src/weights.c/.h`: the manifest of every matcher's weight files --
  URLs, sizes and folders from the addon's `main.c`, sha256 digests of
  the published files (the `SHA256SUMS` of `~/models/roma` and
  `~/models/romav2`, confirmed against them; computed on the eloftr,
  matchanything and disk files), the Section 4 lookup
  (`$MATCHCL_MODELS/<dir>`, then the addon's variable, then
  `$HOME/models/<dir>`, first existing file wins, a fetch uses the
  first candidate), and the fetch loop (opt-in files never downloaded;
  `MATCHCL_OFFLINE=1` or `offline=1` gives `MATCHCL_EOFFLINE`; the
  opt-in matcher's missing weights give `MATCHCL_EOPTIN` with the
  manual's licence note). The disk manifest covers `depth-save.pth`,
  the addon's default `model=`; the `epipolar` variant comes with the
  API that exposes the choice.
- `src/sha256.c/.h`: SHA-256 (FIPS 180-4), self-contained, no crypto
  dependency; the known answers pass, including a million 'a' fed in
  chunks.
- `src/mm.c/.h`: MetaMonitor slot writer
  (https://github.com/YannChemin/MetaMonitor), ported from the
  sam3_opencl CLI's slot code (atomic JSON replace, spool from
  `METAMONITOR_SPOOL` or `XDG_RUNTIME_DIR`, one write per second).
  `src/download.c` reports each download to a slot named
  `matchcl-download-<file>` (running/failed/done).
- `src/download.c/.h`: a sha256 argument (a mismatch removes the file
  and is fatal); the curl `USERAGENT` is now `libmatchcl` (P1 had kept
  the addon's until P2 settled it); the size-mismatch path now closes
  the lock file descriptor before unwinding (it leaked on the library
  path, harmless in the addon's single-shot command).
- `include/matchcl.h` + `src/api.c`: `enum matchcl_matcher` (the six
  names, `matchanything_roma` marked opt-in), `matchcl_matcher_name()`
  / `matchcl_matcher_parse()`, `matchcl_weights_count()` /
  `matchcl_weights_status()` / `matchcl_weights_fetch()`, and
  `MATCHCL_EOPTIN`. The weights calls need no context and report on
  stderr (and MetaMonitor) until P6 gives every call a context.

New checks: `tests/weights_check.c` (sha256 known answers, name and
count round-trips, the lookup order in a temporary HOME, opt-in
handling, the offline fetch codes; no network) and `tests/pth_check.c`
with `tests/pth_make.py` (the four formats from fixtures with tensors
of known values, including a strided view's offset and strides, and a
Lightning `.ckpt` whose prefix strips; the legacy format had never been
exercised before). Verified beyond the unit checks with a real fetch:
`depth-save.pth` (4.3 MiB) downloaded from the addon's URL into an
empty `$MATCHCL_MODELS`, size printed before starting, the MetaMonitor
slot written, the sha256 matching; a truncated `.part` resumed and
still verified; a corrupt `.part` was rejected (`MATCHCL_EIO`) and
removed.

## P3: device profiles (2026-12-21)

The addon keeps its own `ocl.c`/`ops.c`/`ops.cl`; everything below is
a library-side change to carry into the addon at P11 (or to keep
diverging deliberately — the profile machinery has no GRASS
dependency). The design follows sam3_opencl's `ocl_backend.c` (named
as the model in TODO section 1): arch detection, the staging buffer,
the half-precision program and the CPU GEMMs.

- `src/ocl.h` / `src/ocl.c`: rewritten around `struct ocl_opts`
  (`device`, `platform`, `profile`, `fp16w`). Device query (type,
  unified memory, global/max allocation, local memory, compute units,
  WG multiple — an OpenCL 3.0 query defined locally for the 1.2
  target —, `cl_khr_fp16`/`fp64`/`subgroups`, `cl_khr_pci_bus_info`),
  detection (`cpu` / `igpu` / removable PCI `egpu` / `dgpu`) with the
  reason logged (`arch_why`), `profile=` and `$MATCHCL_PROFILE`
  forcing (an explicit `auto` means detect; a forced profile that
  differs from the detection is logged, `cpu` on a GPU also warns),
  per-profile buffer strategies (cpu: `CL_MEM_ALLOC_HOST_PTR`;
  cpu/igpu: map/unmap transfers; egpu: pinned staging >= 64 KiB;
  dgpu: plain copies), the half-precision GEMM program
  (`-DMC_BHALF -DMC_GEMM_ONLY`, built only with `precision=fp16`,
  fatal on build failure — no silent fallback), the half-buffer
  registry with `ocl_upload_weight`/`ocl_is_half`/`ocl_allow_half`
  (`ocl_setarg` refuses half weights to float kernels, fatal) and
  host-side `ocl_f32_to_f16`/`ocl_f16_to_f32` (round-nearest-even,
  subnormals). `ocl_release` prunes the registry: a released half
  buffer's address gets reused by later float buffers.
- `src/kernels/ops.cl`: `BTYPE`/`LDB`/`LDB4`/`LDB8` storage macros
  (half or float), the `gemm`/`gemm_big` B operand typed through
  them, the new `gemm_cpu_t`/`gemm_cpu_n` (no local memory, the full
  epilogue via `store_one`, float8 fast paths gated on 16-byte
  alignment), and `MC_GEMM_ONLY` around everything but the GEMMs.
- `src/ops.h` / `src/ops.c`: the six new kernel handles (contiguous
  inside `[gemm .. axpby]` so `ops_free` still covers them),
  `ops_gemm` selecting cpu > big > generic times half or float with
  the CPU launch geometry, and `ops_run` profiling by wall clock
  around `clFinish` (rusticl iris event timestamps are wrong) with
  per-call-site bytes/FLOPs estimates summed into `ops_report()`
  (MiB, GB/s, GFLOP/s, totals).
- `src/roma.c` / `src/eloftr.c`: the ten Linear weight matrices go
  through `ocl_upload_weight` (`load_dev_w`, the `LDW` macro); every
  other parameter keeps `load_dev`. Biases, norm parameters and all
  convolution weights stay fp32.
- `src/log.c`: `vlog` falls back to stderr for warnings and messages
  when no API call is in progress (standalone tools had them
  swallowed); GRASS and the public API always have a context, so
  their behaviour is unchanged.
- `tests/ops_check.c`: `[profile [precision]]` arguments; the gemm
  cases round B to half host-side before saving and uploading, so
  the oracle sees the same values and the comparison stays at the
  fp32-accumulation tolerance. New `tests/ops_bench.c` (real matcher
  shapes, `MATCHCL_PROFILE_KERNELS=1`).

Results, test matrix and the benchmarks (mains power, `upower`
logged): `doc/p3.md`.

## P4: dense sampling & tiling (2026-12-21)

Nothing copied out this time: `src/tiles.c` implements the addon's
region-tiling formulas read from `main.c` (never copied, Section 2),
and `src/sample.c` follows RoMa's Python (`RegressionMatcher.sample`,
verified against `~/dev/RoMa`), not the addon's C. The addon keeps its
own tiling loop and its `matcher_roma.c` block-max-certainty sampler;
`sample.c` coexists as the RoMa-faithful sampler for the P12 geovision
path. New library code:

- `src/tiles.c/.h`: `tiles_plan_init` / `tiles_rect` / `tiles_run` --
  the addon's counts and rectangles (main.c:570-575, :705-706,
  :776-830, including the last tile's shift back to the region's edge
  at main.c:783-788 -- a first draft shrank the last tile instead,
  caught by the golden cross-check), whole-region match coordinates,
  and the deduplication of the overlap duplicates (any tile pair within
  the radius, the deeper match inside its tile wins, ties to the
  earlier tile). Carry into the addon at P11 if its loop ever wants the
  dedup (the addon keeps the duplicates today).
- `src/sample.c/.h`: `mc_sample` / `mc_sample_kde` / `sample_opts_init`
  -- RoMa's `threshold_balanced` sampling (saturation at 0.05, 4 x num
  certainty-weighted draw, KDE `p = 1/(density+1)` with the `density <
  10` isolation rule at 1e-7, final draw), A-Res draws without
  replacement from a splitmix64 stream, fixed seed. Deviations from
  RoMa (normalisation, `kde_down=8`, sorted output, all-zero warning,
  reseeding) documented in `doc/p4.md`.
- `src/ocl.h`: the P3 comment promising tile double-buffering "with
  tiles.c in P4" corrected -- deferred, with the analysis in
  `doc/p4.md`.
- `CMakeLists.txt`: the two sources in `matchcl_obj`, the two check
  executables.

New checks: `tests/tiles_check.c` (the addon's counts over a geometry
sweep, coverage, the golden expeSiteAlpha 4 tiles and their shifted
rectangles, the dedup lattice, the shift over two tiles) and
`tests/sample_check.c` (determinism, counts, `min_cert`, NaN, weighted
and balanced distributions, the isolated match) with
`tests/sample_compare.py` (the KDE against the numpy formula in
float64). All pass; the test matrix is in `doc/p4.md`.

## P5: robust estimation (2026-12-21)

Nothing new copied out: the estimation core (`src/models.c`,
`src/robust.c`, `src/maxflow.c`) came out with P1 (their conversion
notes above), and P5 only puts it behind the public API. The addon's
`estimate.c` is GRASS-coupled (region, tiles, `map_coords`); `src/estimate.c` is new library code that mirrors its
semantics -- the
per-tile `estimate_points` contract (residuals for all points when the
fit is ok, robust weights, the inlier flag; `only_inliers` for the
region fit, which P6's run call will use) -- without copying it.

- `src/models.c/.h`: **`model_inverse` is new** -- the addon's
  `models.c` has no inverse. Closed-form for the similarity, the
  affine and the homography (adjugate over the determinant), 0 for
  poly2/poly3; the normalizations swap, so the inverse applies through
  `model_apply`. Additive and behaviour-neutral for the addon: if the
  addon ever wants a closed-form inverse (its output maps), carry it
  over at P11.
- `include/matchcl.h`: the estimation API -- the model and method
  enums with the addon's option names, `struct matchcl_transform`
  (named so, not `matchcl_model`: struct tags and enum tags share the
  C namespace), the options with `matchcl_estimate_options_default`,
  `struct matchcl_estimate`, `matchcl_estimate`,
  `matchcl_estimate_free`, `matchcl_model_apply`,
  `matchcl_model_plausible`. These are the P6 slots; P6 wires them
  into the context and the run call.
- `CMakeLists.txt`: `src/estimate.c` in `matchcl_obj`, the
  `estimate_check` executable.

New check: `tests/estimate_check.c` -- the unit checks and the golden
replay of the five merge-0 goldens (the addon's per-tile fit inputs in
`points.csv`, its settings in `meta.json` and `stderr.log`), which
reproduces the addon's kept counts, inlier labels, weights and
residuals exactly. All pass; the test matrix and the machine's `sscanf`
`%g` quirk (a bare `%g` converts as for a `float`, this glibc 2.41 --
use `%lf`; it cost one debugging round and is recorded in `doc/p5.md`)
are in `doc/p5.md`.

## P6: interfaces (2026-12-21)

No file copied out: the CLI (`cli/matchcl.c`) and the Python module
(`python/matchcl.py`) are new code over the public API. Three pieces
of the CLI mirror the addon (state at commit `3832275d`, the table
above) and must follow it if it changes:

- **the normalisation** (`read_image`) mirrors the addon's `image.c`
  exactly, `hist_percentile` included (image.c:61): bands read as
  float64, validity the AND of every band's mask and finiteness,
  per-band min/max over the valid cells, 0..255 pass-through, else a
  65536-bin histogram at the 2/98 percentiles (constant band: min/max
  with a debug note), quantise to u8, invalid cells zero. The first
  end-to-end run matched nothing until this was in place (raw UInt16
  201..4708 went in near-black); after it, the CLI's match counts
  equal the addon's pre-merge counts exactly on s2_ream (disk 377,
  roma_v2ref 609). At P11 the addon keeps its own `image.c` (it owns
  the raster I/O); a change there means a change here.
- **the estimate's map-unit fit** mirrors the addon's `map_coords`
  and its region-fit parameters (main.c): same-CRS detection,
  `threshold = 3 * cell`, `spacing = 8 * cell`, `gc_radius = 20 *
  cell`, the RMSE of the inliers, the plausibility at A's centre, the
  corner mapping. The cell-mode fallback (no CRS) uses the library's
  standalone defaults.
- **the dense rasters** mirror the addon's output semantics: Float32
  GeoTIFFs in A's georeferencing, `dx * gt[1]` / `dy * gt[5]`,
  certainty as-is, `sd * sqrt(|gt[1] * gt[5]|)` in map units, the
  standard deviation only for `roma_v2ref` (the addon's `has_sd`:
  plain roma gives none), NaN where there is no match.

The Python module's pytest suite replays the addon's golden points
tables (`tests/golden/addon_*/points.csv`): the addon's
`region_model` defaults to none, so the goldens' `inlier` column is
the per-tile fit over the pre-merge points; the suite fits the merged
table and asks for agreement >= 0.7 -- the four s2_ream matchers whose
tables are the pre-merge points reproduce the addon's fit exactly
(agreement 1.0000, RMSE equal to 4 decimals), the two merged tables
agree at 0.99. Details in `doc/p6.md`.

## P7: selftest (2026-12-21)

The selftest goldens (`tests/golden/selftest/`, installed to
`/usr/share/matchcl/selftest`) are generated by the library's own
command -- `tests/make_selftest.py` runs `matchcl match --window 32`
and `matchcl dense` with the defaults and stores the outputs -- so
they are a library-against-itself regression check, not an addon
comparison: the addon comparison stays the pytest suite's job over
`tests/golden/addon_*/points.csv` (P6). The two relate at the counts:
the goldens' s2_ream match counts are the library's post-merge counts
(disk 377, roma_v2ref 609, ...), which for the pre-merge matchers equal
the addon's table exactly (the CLI's normalisation mirrors the addon's,
P6); eloftr's 867 are the library's own merged count (the addon's
pre-merge table had 882 rows).

The shipped data carries the s2_ream pair as it is and a 512 x 512
centre crop of the synthetic pair (the full 117 MB reference stays in
`tests/golden/pairs/`, a dev-folder input; the self-match needs
texture, not size). expeSiteAlpha is not shipped: its two images differ
in size, which the library does not take.

At P10 the licence gate may drop the matchanything family from the
published packages; if so, their goldens (`expected/matchanything*/`)
and their selftest lines go with them -- the generator only ever wrote
what was already on disk (it never downloads the opt-in checkpoint),
and the selftest skips a matcher whose weights are absent, so the
shipped package stays green either way. Details in `doc/p7.md`.
