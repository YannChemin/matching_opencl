# matching_opencl: TODO

A standalone image-matching library, `libmatchcl`, on OpenCL: the learned
matchers of `i.coregistration.opencl` (RoMa, RoMa with RoMa v2's refiners,
Efficient LoFTR, MatchAnything, DISK + AdaLAM) and its robust estimators,
moved out of that GRASS addon into a library with a C header, a Python
module and a thin command. No PyTorch, CUDA or Python at run time. This is
geovision TODO item 15.

Unlike `earthdial_opencl` and `hypersigma_opencl`, this is mostly an
**extraction**, not a new port: the networks already run in C + OpenCL in
`~/dev/i.coregistration.opencl` and are validated there against PyTorch.
The work is to cut them free of GRASS, give them a library API, add the
device profiles that the addon still lacks, and package them.

The work plan is in Section 5. Each phase ends with its tests passing:
against the PyTorch reference dumps, and against the matches the addon
gives today on the same tiles. Do not commit or push: the user commits.

Contents:

0. Scope
1. Sources & local files
2. What moves, what stays
3. Budget on the target machine
4. Conventions for this repository
5. Work plan
6. Validation tolerances
7. Open questions & risks
8. Effort, *estimate*

## 0. Scope

Matchers, named as the addon's `matcher=` option names them:

| Matcher | Kind | Network | Weights |
|---|---|---|---|
| `roma_v2ref` (default) | dense | RoMa (DINOv2 ViT-L/14 + VGG19-BN, Gaussian process, coordinate decoder) down to 1/8, then RoMa v2's refiners (no DINOv3) | `roma_outdoor.pth`, `dinov2_vitl14_pretrain.pth`, `romav2_refiners.pt` |
| `roma` | dense | RoMa outdoor with its own refiners | `roma_outdoor.pth`, `dinov2_vitl14_pretrain.pth` |
| `eloftr` | semi-dense | Efficient LoFTR (aggregated attention, coarse + fine matching) | `model.safetensors` (zju-community/efficientloftr) |
| `matchanything` | semi-dense, cross-modal | Efficient LoFTR graph with MatchAnything's weights | `model.safetensors` (zju-community/matchanything_eloftr) |
| `disk` | sparse | DISK keypoints + descriptors, matched and filtered by AdaLAM | `depth-save.pth` (or `epipolar-save.pth`) |
| `matchanything_roma` (opt-in) | dense, cross-modal | RoMa graph with MatchAnything's weights | `matchanything_roma.ckpt`, never downloaded (licence, Section 7) |

Products, for two images A (to register) and B (reference):

- **matches**: a list of (xA, yA, xB, yB, cost, sd, cycle), as the
  addon's `struct match`: cost lower is better (1 - certainty, or AdaLAM's
  inverse confidence), `sd` the predicted standard deviation of the B
  position (RoMa v2 refiners only), `cycle` the forward-backward
  distance (dense matchers, on request);
- **dense field** (dense matchers): per pixel of A, the shift to B
  (dx, dy), its certainty, and `sd` when the matcher predicts it;
- **sampling** of the dense field into matches: by certainty, balanced
  over the image (as RoMa's `sample`), with a count and a threshold;
- **robust estimation** on matches: similarity, affine, homography,
  polynomial 2 and 3, by RANSAC, MAGSAC++, Graph-Cut RANSAC and their
  combination (the addon's `models.c`, `robust.c`, `maxflow.c`), with
  inliers, residuals, leave-one-out residuals and a plausibility test
  (the Jacobian check `model_plausible`);
- **large images**: tiling with overlap, as the addon tiles a region,
  with matches returned in whole-image pixel coordinates.

Out of scope: training; GRASS input/output (that stays in the addon);
writing control points or rectifying (the addon and geovision do that).

Deliverables:

- **library first**, as yolocl and sam3cl: shared library
  `libmatchcl.so.0` holding all the work, with a public C header
  `include/matchcl.h` (`libmatchcl-dev`, pkg-config `matchcl`, CMake
  config `matchcl::matchcl`), so C programs link it and Python calls its
  functions directly; the command and the Python module are thin layers
  over it (P6);
- command `matchcl` (`matchcl match`, `matchcl dense`, `matchcl estimate`,
  `matchcl info`, `matchcl fetch`, `matchcl selftest`) with JSON output on
  request;
- Python module `matchcl` (package `python3-matchcl`): ctypes over
  `libmatchcl.so.0`, numpy arrays in and out, no PyTorch, usable by any
  Python program (geovision is one client);
- Debian packaging: `libmatchcl0`, `libmatchcl-dev`, `matchcl`,
  `python3-matchcl`;
- weights read from `$HOME/models/<matcher>/` (already there for all six,
  Section 1), downloaded on the first run when missing, except the opt-in
  one.

**Independence from geovision.** `matchcl` is a standalone tool with its
own package, installed separately and *before* geovision can use it.
Installing it (package, OpenCL driver, first-run weight fetch) is the
responsibility of the user who installs it. geovision never builds,
installs or downloads anything for `matchcl`: it only detects it
(`matchcl info --json` on `PATH`, or `import matchcl` from
`python3-matchcl`) and calls it through the Python module. So `matchcl`
must be complete on its own: its own docs, `matchcl selftest`, a stable
CLI/JSON and C API (versioned, `matchcl --version`), and no import of or
path into geovision.

**Independence from GRASS.** The library links neither `libgrass_*` nor
GDAL (P2). The command reads images through GDAL (an optional build
dependency of the command only). `i.coregistration.opencl` becomes a
client of the library (P11).

## 1. Sources & local files

| What | Where | Notes |
|---|---|---|
| Addon (source of the extraction) | `~/dev/i.coregistration.opencl` | git, last commits "update"; **uncommitted `CLAUDE.md` and `TODO.md` there belong to its own work**: copy files out, never edit that tree before P11 |
| Its manual, plan, open items | `i.coregistration.opencl.md`, `PLAN.md`, `TODO.md` | `TODO.md` "Adapt the OpenCL code to the device it runs on" is still open: do it here (P3) |
| Its reference tests | `tests/reference_compare*.py`, `tests/ops_compare.py`, `tests/robust_compare.py`, `tests/ops_check.c`, `tests/robust_check.c`, `venv_ref/` | PyTorch CPU references: reuse as the P0 harness |
| Upstream sources | `~/dev/RoMa` (MIT), `~/dev/RoMaV2` (MIT), `~/dev/romav2-refiners` (MIT), `~/dev/EfficientLoFTR`, `~/dev/MatchAnything`, `~/dev/LoFTR` (Apache-2.0), `~/dev/RS_coreg_LoFTR`, `~/dev/disk` in `~/models/disk` | licences in Section 7 |
| Weights (local) | `~/models/roma/{roma_outdoor.pth (445 MB), dinov2_vitl14_pretrain.pth (1.2 GB), SHA256SUMS}`; `~/models/romav2/{romav2_refiners.pt (20 MB), romav2.0.1.pt (1.1 GB, not needed), SHA256SUMS}`; `~/models/eloftr/model.safetensors (64 MB)`; `~/models/matchanything/{model.safetensors, matchanything_eloftr.ckpt, matchanything_roma.ckpt}`; `~/models/disk/depth-save.pth (4.4 MB)` | all present: no download needed to develop |
| Download URLs | `i.coregistration.opencl/main.c` (`ROMA_URL`, `ROMAV2R_URL`, ...), `download.c` | keep the same URLs and checksums |
| geovision client (since 0.1.1) | `~/dev/MCP_geovision/src/geovision/match.py` | `python3-matchcl` through ctypes, no PyTorch: SIFT first, then RoMa on the OpenCL device; same-size pairs go through `matchcl_match`, a smaller query through `matchcl_search` (P13), one matcher per process, dropped and loaded again when a query needs another geometry |
| GEMM / attention kernels | `~/dev/i.sam3.opencl` (`gemm_big`), `~/dev/yolo_opencl` (`cmake/embed_kernels.cmake`, `json.c`) | the Iris Xe tuning notes in `~/.claude/CLAUDE.md` apply |
| Library and packaging models | `~/dev/yolo_opencl`, `~/dev/sam3_opencl` (0.2.0): header, ABI check, Python module, `debian/` | copy their shape |
| Test pairs | `~/RSDATA` drone mosaics vs LiDAR HD / orthophoto (the expeSiteAlpha pair geovision used: 5.7 m with a narrowed search), the addon's `tests/eval_synthetic.py` and `eval_basemaps.py` | real cross-sensor pairs, read locally |

## 2. What moves, what stays

From `i.coregistration.opencl` (about 9 700 lines of C, plus kernels):

| File | Lines | Goes to | Changes |
|---|---|---|---|
| `ocl_backend.c/.h` | 337 | `src/ocl.c` | device query, profiles (P3), no GRASS messages |
| `ops.c/.h`, `ops.cl` | 626 | `src/ops.c`, `src/kernels/ops.cl` | unchanged maths; errors returned |
| `pth_loader.c/.h` | 1 403 | `src/pth.c` | 52 `G_*` calls become error returns; also reads safetensors |
| `download.c/.h` | 186 | `src/download.c` | offline switch, `.part` resume, sha256 |
| `progress.c/.h` | 167 | `src/progress.c` | progress callback; MetaMonitor as the default sink |
| `roma.c/.h`, `roma_kernels.cl` | 1 521 | `src/roma.c` | unchanged maths |
| `eloftr.c/.h`, `eloftr_kernels.cl` | 738 | `src/eloftr.c` | unchanged maths |
| `disk.c/.h`, `disk_kernels.cl` | 304 | `src/disk.c` | unchanged maths |
| `adalam.c/.h` | 617 | `src/adalam.c` | host code, unchanged |
| `matcher.c/.h`, `matcher_{roma,eloftr,disk}.c` | 609 | `src/matcher*.c` | `struct matcher` kept as the internal interface; tile struct without GRASS cells |
| `models.c/.h`, `robust.c/.h`, `maxflow.c/.h` | 1 311 | `src/models.c`, `src/robust.c`, `src/maxflow.c` | pure C already |
| `estimate.c/.h` | 99 | stays in the addon | GRASS control points |
| `image.c`, `gcp.c`, `dense.c`, `main.c` | 1 786 | **stay in the addon** | GRASS bands, POINTS file, dense rasters, parser |

Every `G_fatal_error` (126 calls in the files that move), `G_warning`,
`G_message`, `G_verbose_message`, `G_percent` and `G_malloc` in the moved
files is replaced: fatal errors by negative `MATCHCL_E*` codes plus a
message buffer, messages by the log callback, `G_percent` by the progress
callback, allocation failures by `MATCHCL_ENOMEM`. No `exit()` in the
library. `_()` translation macros are dropped (or mapped to gettext with
the `matchcl` domain).

## 3. Budget on the target machine

Laptop i7-1165G7, Iris Xe (NEO 25.27, fp16), 15 GB RAM.

| Item | Size |
|---|---|
| RoMa: DINOv2 ViT-L/14 (304 M) + VGG19-BN + decoder | about 1.6 GB fp32 on the device (0.8 GB fp16) |
| RoMa v2 refiners | 20 MB |
| Efficient LoFTR / MatchAnything ELoFTR | 64 MB |
| DISK | 4.4 MB |
| activations | set by the tile: RoMa coarse 560 px, upsample 864 px, as in the addon; size them from `CL_DEVICE_MAX_MEM_ALLOC_SIZE` |

Record the addon's current timings per matcher on one tile (mains power,
`upower` logged) as the P0 baseline; the library must not be slower
(Section 6).

## 4. Conventions for this repository

Apply all of these, as in the user's other OpenCL projects:

- **Language and build:** C11, CMake, `clang-format` (LLVM base, 4
  spaces, Stroustrup braces), snake_case.
- **Licence:** Unlicense `LICENSE`, and in each file a header with
  `MODULE:`/`AUTHOR(S):`/`PURPOSE:`/`SPDX-License-Identifier: Unlicense`
  (no `COPYRIGHT:` line). Keep the upstream notices the addon keeps
  (RoMa, RoMa v2: MIT; DISK, LoFTR, kornia: Apache-2.0 with the changes
  stated; MAGSAC, Graph-Cut RANSAC: BSD) in `NOTICE` and
  `debian/copyright`.
- **Kernels:** embedded at build time (yolo_opencl's
  `cmake/embed_kernels.cmake`; the addon's generated `*_cl.h` headers are
  build products, not sources).
- **Device profiles:** `--profile auto|cpu|igpu|dgpu|egpu` (env
  `MATCHCL_PROFILE`).
  - Detect from `CL_DEVICE_TYPE`, `CL_DEVICE_HOST_UNIFIED_MEMORY`, memory
    sizes, compute units, extensions.
  - Log the chosen profile and the reason.
  - A forced profile that cannot run fails loudly; never fall back
    silently.
- **Precision:** `--precision fp32|fp16` (weights and activations stored
  fp16, arithmetic fp32), validated against fp32 (Section 6). Keep fp64 in
  the host estimators.
- **Bandwidth rules:**
  - On an iGPU, map transfers but let the driver place buffers;
    host-allocated buffers only on CPU devices.
  - Fuse bias, GELU and the residual add into GEMM epilogues; LayerNorm
    with the residual where possible; softmax inside attention.
  - Weights resident on the device across tiles and across calls on one
    matcher handle; tiles streamed double-buffered on eGPU/remote.
- **CPU profile:** its own kernels (no local memory, vectorised along the
  contiguous axis) or host `cblas_sgemm` on mapped buffers.
- **Profiling:** `MATCHCL_PROFILE_KERNELS=1` prints per-kernel time,
  bytes and FLOPs, i.e. GB/s and GFLOP/s (the addon's
  `I_COREGISTRATION_OPENCL_PROFILE` becomes this). Time with `clFinish`
  and wall clock. Record the `upower` state next to every timing;
  benchmark on mains power only.
- **Progress:** MetaMonitor slots `matchcl-<command>-<pid>` (stages: load,
  tiles k/n, sample, estimate), atomic JSON with `pid`, best effort, as
  the default progress sink that callers can turn off. Cite
  https://github.com/YannChemin/MetaMonitor in every file that writes
  slots.
- **Weights:** looked up in `$MATCHCL_MODELS/<dir>`, then the addon's
  variables (`ROMA_MODELS_DIR`, `ROMAV2_MODELS_DIR`, `ELOFTR_MODELS_DIR`,
  `MATCHANYTHING_MODELS_DIR`, `DISK_MODELS_DIR`) so existing setups keep
  working, then `$HOME/models/{roma,romav2,eloftr,matchanything,disk}`.
- **Offline:** apart from the first-run weight fetch (`matchcl fetch`, or
  the first command that needs a missing file), `matchcl` never touches
  the network. `--no-download` / `MATCHCL_OFFLINE=1` make a missing file
  a loud error. Input data comes from `$HOME/RSDATA` and `$HOME/GISDATA`.
- **Git:** do not commit or push; the user commits.

Layout:

```
matching_opencl/
  CMakeLists.txt  LICENSE  NOTICE  README.md  TODO.md  matchcl.pc.in
  cmake/embed_kernels.cmake  cmake/matchclConfig.cmake.in
  include/matchcl.h              public C API
  src/ocl.c                      device, profiles, program build, buffers, profiling
  src/ops.c  src/kernels/ops.cl  generic tensor kernels
  src/kernels/{roma,eloftr,disk}_kernels.cl
  src/pth.c  src/safetensors.c   weight readers
  src/download.c  src/progress.c  src/log.c
  src/roma.c  src/eloftr.c  src/disk.c  src/adalam.c
  src/matcher.c  src/matcher_{roma,eloftr,disk}.c
  src/sample.c                   dense field -> matches (certainty, balanced)
  src/tiles.c                    large images: tiling, overlap, merge
  src/models.c  src/robust.c  src/maxflow.c
  src/api.c                      public functions, handles, error codes
  src/json.c
  cli/matchcl.c                  thin command (GDAL for image input)
  tests/reference/               PyTorch harness and golden dumps (test-only)
  tests/test_*.c  tests/*_test.py
  python/matchcl/__init__.py     ctypes binding: loads libmatchcl.so.0, numpy in/out
  python/matchcl/_lib.py         prototypes, checked against matchcl_abi_version()
  python/pyproject.toml  python/README.md  python/tests/matchcl_test.py
  doc/matchcl.1  doc/libmatchcl.3
  debian/
```

## 5. Work plan

### P0: Baseline & reference harness (test-only)

PyTorch is allowed in `tests/` only, never at run time.

1. Build and run the addon as it is today on three tile pairs (a
   same-sensor pair, the expeSiteAlpha drone vs LiDAR HD pair, a synthetic warp
   from `tests/eval_synthetic.py`), for each of the five default-licence
   matchers. Save the matches (`struct match` fields), the dense fields
   and the timings (`upower` state logged) as `tests/golden/addon_*`.
   Run the addon only through `grass ... --exec`, in a `--tmp-mapset`,
   never in the user's PERMANENT; leave no `.gislock`.
2. Reuse the addon's PyTorch references (`tests/reference_compare*.py`,
   `venv_ref/`) to write golden dumps of each network's intermediate
   outputs on those tiles (`tests/golden/ref_*.npy`), so the library is
   checked against both PyTorch and the addon.
3. Write down in `doc/baseline.md` what geovision's `match.py` does with
   RoMa (resolutions, `sample(num=5000)`, pixel conversion) so P12 can
   reproduce it.

### P1: Extraction

1. Copy the files of Section 2 into the new layout (do not move or edit
   anything in `~/dev/i.coregistration.opencl`). Keep their history notes
   in comments where they explain a choice.
2. Replace the GRASS calls (Section 2), and the GRASS types: tiles are
   plain `(3, H, W)` float planes plus validity masks, with no `Cell_head`.
3. Build the library alone (`ldd libmatchcl.so.0` shows no
   `libgrass_*`), with `-fvisibility=hidden` and an export macro: only
   `matchcl_*` symbols exported.
4. Unit tests: `ops_check.c` and `robust_check.c` ported to the library;
   every kernel against numpy.

### P2: Weights

1. One reader for `.pth` (torch zip + pickle subset, the addon's
   `pth_loader.c`), legacy torch pickles, `.ckpt` and safetensors.
2. Lookup order of Section 4; `matchcl_weights_status(matcher)` reports
   present / missing / opt-in-missing per file.
3. First-run download for the default-licence weights: the addon's URLs,
   `.part` file, HTTP Range resume, size and sha256 checked (the
   `SHA256SUMS` already in `~/models/roma` and `~/models/romav2`), then
   rename; MetaMonitor slot `matchcl-download-<file>`; sizes printed
   before starting. `matchanything_roma.ckpt` is never downloaded; its
   absence gives the manual's licence note and where to put the file.

### P3: Device profiles (the addon's open TODO)

Implement the list of `i.coregistration.opencl/TODO.md` "Adapt the OpenCL
code to the device it runs on" here: device query, profile derivation and
option, `precision=`, iGPU mapping, eGPU double buffering, `cpu` kernels
or host BLAS, kernel fusion where the profile of P0 shows memory-bound
passes, the profiling switch. Check every kernel variant on the real
shapes with `ocloc` and a benchmark before switching to it.

### P4: Dense sampling & tiling

1. `src/sample.c`: dense field to matches, by certainty threshold and
   count, balanced over the image as RoMa's `sample` (KDE-weighted
   rejection; *to verify* against `~/dev/RoMa/romatch/models/matcher.py`),
   with a fixed seed so results repeat.
2. `src/tiles.c`: images larger than one tile are matched tile by tile
   with overlap (the addon's region tiling, without GRASS), matches
   de-duplicated in the overlaps, coordinates in whole-image pixels.
   A coarse pass on downsampled images may set the per-tile search
   window, as geovision narrows the reference.

### P5: Robust estimation

The addon's `models.c` / `robust.c` / `maxflow.c` behind
`matchcl_estimate()`: model type, method, threshold, confidence,
iterations, seed; returns the model, its inverse where it exists, the
inlier mask, residuals, leave-one-out residuals for linear models, and
`model_plausible` at a given point and bound. Same results as the addon
on the P0 matches.

### P6: Interfaces

All work lives in `libmatchcl`; `cli/matchcl.c` and the Python module only
parse arguments and call it. Follow the shape of
`~/dev/sam3_opencl/include/sam3cl.h` (context / model / image / params
objects, `*_options_default()` initialisers, `char *err, size_t errlen`
on every call that can fail, progress and log callbacks).

1. **C API (`include/matchcl.h`)**, opaque handles, C11, `extern "C"`
   guard, `#pragma GCC visibility push(default)`:
   - versions: `matchcl_version()` (string), `matchcl_abi_version()`
     and `MATCHCL_ABI_VERSION` (bumped with the SONAME on any
     incompatible change);
   - context: `matchcl_ctx_options_default`, `matchcl_ctx_create(opts,
     err, errlen)`, `matchcl_ctx_destroy`, `matchcl_ctx_device_name`,
     `matchcl_ctx_profile`, `matchcl_ctx_profile_reason`,
     `matchcl_list_devices`, `matchcl_profile_parse`,
     `matchcl_precision_parse`;
   - weights: `matchcl_default_models_dir`, `matchcl_weights_status`,
     `matchcl_fetch(matcher, progress, user, err, errlen)` (refused when
     `MATCHCL_OFFLINE=1`);
   - matchers: `matchcl_matcher_parse(name)`,
     `matchcl_matcher_load(ctx, kind, opts, err, errlen)` with kind
     `MATCHCL_ROMA_V2REF`, `MATCHCL_ROMA`, `MATCHCL_ELOFTR`,
     `MATCHCL_MATCHANYTHING`, `MATCHCL_DISK`,
     `MATCHCL_MATCHANYTHING_ROMA`; `matchcl_matcher_free`;
     `matchcl_matcher_info` (dense or not, tile multiple, predicts sd);
   - images: `matchcl_image_from_array(data, type (u8, u16, f32), bands
     (1 or 3), rows, cols, stride, valid_mask, &img)` with **no copy**
     when the caller's buffer is suitable (numpy), `matchcl_image_free`;
   - run: `matchcl_match_options_default` (tile, overlap, coarse and
     upsample resolution, certainty threshold, sample count, seed,
     cycle check, search window in B); `matchcl_match(matcher, A, B,
     opts, &matches, err, errlen)`; `matchcl_dense(matcher, A, B, opts,
     &field, err, errlen)`; results as typed arrays owned by the library
     (`const float *data`, count, strides), freed by
     `matchcl_matches_free` / `matchcl_field_free`;
   - estimation: `matchcl_estimate_options_default`,
     `matchcl_estimate(matches or raw points, opts, &est, err, errlen)`,
     `matchcl_model_apply`, `matchcl_model_plausible`,
     `matchcl_estimate_free`;
   - writers: `matchcl_write_json`, `matchcl_write_npz` (matches),
     `matchcl_write_field_tiff` in the command only (GDAL);
   - callbacks: `matchcl_progress_fn(void *user, double fraction, const
     char *stage)`, `matchcl_log_fn(void *user, int level, const char
     *msg)`, set per context; MetaMonitor reporting is the default
     progress sink, off with `opts.metamonitor = 0`;
   - rules: no global state (two contexts in one process work);
     thread-safe across contexts; no `exit()` or stdout printing in the
     library; errors as negative `MATCHCL_E*` codes plus the message.
2. **CLI** `matchcl`: `match A B` (matches as JSON / `.npz` / CSV),
   `dense A B` (shift and certainty rasters, GeoTIFF with A's
   georeferencing), `estimate A B --model affine --method magsac` (the
   model, inliers, RMSE, plausibility, and the mapping between the two
   georeferenced images when both have one), `info --json` (version,
   ABI, device, profile, weights present per matcher), `fetch [matcher]`,
   `selftest` (golden tests shipped in `/usr/share/matchcl/selftest`),
   `--version`, `-q`, `--json`.
3. **Python module `matchcl`**:
   - finds `libmatchcl.so.0` with `ctypes.util.find_library("matchcl")`,
     or `MATCHCL_LIBRARY`; checks `matchcl_abi_version()` at import and
     fails loudly on a mismatch;
   - `matchcl.Context(device=..., profile=..., precision=...)`,
     `ctx.load("roma_v2ref")`, `matcher.match(a, b, num=5000,
     threshold=..., window=...) -> Matches` (numpy views: `xa, ya, xb,
     yb, cost, sd, cycle`), `matcher.dense(a, b) -> Field`,
     `matchcl.estimate(matches, model="affine", method="magsac") ->
     Estimate` (`model`, `inliers`, `rmse`, `plausible(x, y, bound)`),
     `matchcl.weights_status()`, `matchcl.version()`,
     `matchcl.abi_version()`; context managers free the handles;
   - numpy arrays passed by pointer (C-contiguous, converted once if
     not); results kept alive by a reference to their owner, or copied
     on request;
   - C errors become `matchcl.Error` with the library message; progress
     and log callbacks can be Python callables;
   - pytest suite in `python/tests/` on the golden dumps.
4. **pkg-config** `matchcl.pc` and a CMake config (`find_package(matchcl)`,
   target `matchcl::matchcl`), as yolocl 0.2.0.
5. **Docs**: `doc/matchcl.1`, `doc/libmatchcl.3` (API overview with a C
   example), README sections for C and Python with a minimal example
   each, the matcher table with licences.

### P7: Selftest

`matchcl selftest`: small golden inputs per matcher (a few tiles, about
a few MB in total) shipped in the `matchcl` package; compares matches and
fields to the stored outputs within Section 6; skips, and says so, a
matcher whose weights are absent.

### P8: Performance (on mains power, `upower` logged)

Per kernel profile per matcher; fp16 vs fp32; NEO vs rusticl vs PoCL
`cpu` profile. Target: at least the addon's P0 timings on the Iris Xe
with NEO, and RoMa well under geovision's current PyTorch CPU run (minutes
per pair).

### P9: Packaging

As `~/dev/yolo_opencl/debian` and `~/dev/sam3_opencl/debian` (0.2.0):

| Package | Section | Contents |
|---|---|---|
| `libmatchcl0` | libs | `libmatchcl.so.0*` (SONAME from `SOVERSION`), symbols file |
| `libmatchcl-dev` | libdevel | `matchcl.h`, `libmatchcl.so`, `matchcl.pc`, CMake config, `libmatchcl.3` |
| `matchcl` | science | the command, `matchcl.1`, selftest data |
| `python3-matchcl` | python | the module; Architecture all; Depends `libmatchcl0 (>= ${source:Version}), libmatchcl0 (<< ${source:Version}.1~)`, `python3-numpy` |

No weights in any package. Unlicense in `debian/copyright`, plus the
upstream notices (Section 4) and the weights' licences.

**Full Debian package construct** (the checklist of
`~/dev/delineate_opencl/TODO.md` Section 6): `control` with Homepage/Vcs,
`Rules-Requires-Root: no`, Multi-Arch, `Testsuite: autopkgtest`; `rules`
with `--with python3`, the import check against the built library in
`override_dh_auto_test`, tests under `nocheck`; a `.symbols` file with
`* Build-Depends-Package: libmatchcl-dev`; `.manpages` files; autopkgtest
(`debian/tests/control`: `--version`, `info --json`, `selftest` on PoCL,
Python import, a C program and a CMake `find_package` build);
`lintian -I --pedantic` clean; install and removal test in a clean trixie
schroot or container.

### P10: Licence gate for the cross-modal matchers

Decide with the user, before packaging (Section 7, risk 1), whether
`matchanything` and `matchanything_roma` ship in the published packages,
are a build option (`-DMATCHCL_MATCHANYTHING=ON`, off by default), or stay
personal-use only.

### P11: `i.coregistration.opencl` links the library — NOT TAKEN (user decision, 23 December 2026)

The user decided the two modules live separate lives and must not depend
on each other, so the addon does not link the library. Instead, the
device adaptation the library had implemented in P3 (profiles, mapped
igpu transfers, fp16 GEMM weights, CPU GEMM kernels, the profiling
switch) was **ported into the addon as standalone code** — the matcher
kernels were already byte-identical, so the port changed only the buffer
strategy, the GEMM plumbing and the options. Committed and pushed as
`748b68f` in `~/dev/i.coregistration.opencl`; validated by its pytest
suite in fp32 and fp16 (17 passed, 1 skipped each). The library-side P11
prep that was already committed (`6d06bb0`: double match positions,
`matchcl_download`, AdaLAM options in `matcher_api.c`) stays: it is
library API, useful on its own. See Section 10 for the full record.

### P12: Geovision integration (geovision TODO item 15)

Done on the geovision side, after `matchcl` is packaged and installed by
the user. Nothing in this repository depends on geovision.

- Detection: geovision checks `matchcl info --json` (version, device,
  weights per matcher); if `matchcl` is missing or its weights are
  absent, `locate_in_reference` says so and names the package; it never
  fetches or builds anything itself.
- `match.py`: `_roma_pairs` calls `matchcl` (`roma_v2ref` by default,
  `matchanything` for cross-modal pairs when present) instead of PyTorch
  RoMa; keeps the SIFT-first order, the cache and the plausibility check
  (which can use `matchcl.estimate` and `plausible`); `torch`, `PIL` and
  the `~/dev/RoMa` path leave the run time.
- Test with a fake `matchcl` module, as the delineatecl and flairhubcl
  tests do; then the expeSiteAlpha drone vs LiDAR HD pair against the 5.7 m of
  report Section 7.17.
- The chip-into-reference case (geovision's `locate_in_reference` pins a
  chip inside a larger reference) needs the global search of P13; until
  it lands, geovision matches same-size pairs and advises cropping the
  reference to the query's footprint.

### P13: Global search — the query inside the reference (23 December 2026)

`matchcl_match()` matches two images of one size, cell for cell (the
tile loop); geovision's `locate_in_reference()` pins a chip inside a
larger reference — the search the torch RoMa path did by resizing both
images to its 560 x 560 coarse grid. The user decided (23 December)
the search belongs in the library.

**Design: the window loop above the matcher, not in it.** The matcher
vtable (`matcher.h`) takes one tile geometry for both images, so a
200 x 200 query and an 800 x 800 reference cannot share one run;
instead a window of the query's size slides over the reference, one
full same-size run per window, and the results merge. Everything
existing is reused: `fill_tile()`, `run_alloc()`'s geometry pinning,
the matcher vtable, `survives()`, `mc_sample()`. New: `src/search.c` —
the window plan (rectangular, the query's size, `tiles_rect`'s
shift-back rule for the last window of a row or column), the window
scoring, the merge.

- **API**: `matchcl_search()` + `struct matchcl_search_options`
  {the run options of one window (`tile`/`overlap` do not apply — the
  window is the tile), `stride`, `keep_score`}. Output: the same
  `matchcl_matches`, `(x1, y1)` in A, `(x2, y2)` in **B's whole-image
  cells**. A no larger than B on both sides; equal sizes degenerate to
  the single window. `matchcl_match()` keeps its same-size check.
- **Scoring**: a window scores by the number of its matches at least
  as confident as `certainty=` (0.5 when that is 0); the windows at
  least `keep_score` x the best (default 0.5) are kept. Every window
  run matches the whole query, so the kept windows' matches merge with
  a dedup at `dedup_radius` cells (default 2, in B): the same scene
  point from two windows lands in one bin, the lower cost wins, ties
  to the better-scoring window. Then the run's filters and sampling
  (`survives`, `mc_sample`) apply as in `matchcl_match()`.
- **Cost**: every window is one full run. Measured on the Iris Xe:
  ~9 s per window for the Roma family whatever the window size (its
  DINOv2 coarse pass is a fixed 3 x 560 x 560 — a downsampled coarse
  pass cannot save wall-clock here, only windows can), 0.25-2.6 s for
  eloftr/matchanything. Narrow B (crop it to where the query can be)
  or raise `stride=` before searching a large reference; the CLI
  progress reports the windows.
- **What a timing here is worth**: the numbers above, and the ones in
  Section 5's run records, were taken at whatever clocks the igpu
  happened to have. The live clock has to be read *during* the run:
  `/sys/class/drm/card0/gt_act_freq_mhz` reads `0` while the GPU is
  idle and parks at `gt_min_freq_mhz` (100 here) between kernels, so
  one read after a run says nothing about it. Beside the run (it ends
  by itself; a pipeline into `sort` would buffer and print nothing on
  Ctrl-C, so the samples go to a file):

  ```bash
  timeout 120 sh -c 'while :; do cat /sys/class/drm/card0/gt_act_freq_mhz; \
                     sleep 0.2; done' > /tmp/opencode/gpu.log
  sort -n /tmp/opencode/gpu.log | tail -1     # the peak the run reached
  ```

  Sampled over 40 s containing a ~2 s `matchcl match` on the DISK
  matcher, 198 samples: **139 read 0**, 58 read 1300 and one read 100.
  The boosted samples outlived the run by ~11 s and the idle tail
  dominates the file, which is the point: any single read is unrelated
  to the run you cared about, so sample continuously and keep the peak.
  `gt_max_freq_mhz` is the ceiling (1300) and the GPU holds back on
  battery (`/sys/class/power_supply/AC*/online`, `0` on battery). The
  same 200x200 Roma pair measured 8 s and 84 s at the same code here,
  so a timing without its peak clock is not a measurement: pin a floor
  with `echo 400 | sudo tee /sys/class/drm/card0/gt_min_freq_mhz`.
  Two numbers carry their clock now: geovision's four-window search
  golden prints the median and peak it samples during its own run, and
  `api_check`'s 3 min is fifteen extra Roma runs. Read a sampled clock
  as a floor on the machine, not as an explanation: five `--fresh` runs
  of that golden gave 41.8, 43.2, 43.3, 55.3 and 56.7 s with the GPU at
  its 1300 MHz ceiling in every one, and the slowest had the *highest*
  sampled median (1300 MHz at 55.3 s against 1050 MHz at 43.3 s). So a
  timing on this hardware carries about ±35 %, and the ~9 s per window
  above and geovision's 10-14 s are one full-clock number read across
  that spread.
- **Geometry pinning**: a matcher keeps its first run's tile geometry
  (the work buffers are allocated once), and the window size is the
  query's — a matcher loaded for one query size must be loaded again
  for another (the existing message says so).
- **`window=`** compares the whole-image shift `x2 - x1`, which for a
  search includes the window's own offset: give it only when the
  caller knows roughly where the query sits in the reference (as
  geovision does, from the query's own georeferencing).
- **ABI**: additive — two new symbols; `MATCHCL_ABI_VERSION` stays 1
  (an old library fails to link the new symbol; it cannot misread
  memory). The debian symbols file gains the two entries.
- **Tests**: `tests/search_check.c` (the window plan geometry, the
  option defaults, the validations that need no device); the run
  section of `tests/api_check.c` gains the search end to end (a chip
  of the texture pair, the known offset recovered through the merged
  matches); `python/tests/test_run_device.py` gains the module's
  search over the synthetic pair (skipped without device or weights).
- **geovision (next, its repository)**: `_roma_pairs()` calls
  `model.search()` when the shapes differ (its cache keys on the
  shapes already); the per-process matcher cache must evict on the
  geometry pin. The size pre-check and the crop advice go away.

**Landed (23 December 2026).** `include/matchcl.h` (the API and its
docs), `src/search.c` (the plan, the scoring, the merge, the grid),
`src/run.c` and `src/internal.h` (`fill_tile`, `bad_options`,
`run_alloc`, `survives`, `emit_matches`, `mm_fail` and a new
`bad_image` are shared with the run now, `bad_images` kept for the
same-size entries), `cli/matchcl.c` (the `search` command, `--stride`,
`--keep-score`), `python/matchcl.py` (`Matcher.search()`),
`debian/libmatchcl0.symbols` (the two symbols, ABI still 1).

Verified on the Iris Xe: `search_check` 0 failures (the plan geometry,
the shift-back, wide and zero strides, a 18150-plan cross-check, the
defaults, the validation matrix); `api_check` 0 failures, its search
section recovering a 384 x 384 chip of the texture pair at (64, 64);
the python suite 33 passed (the module's search at two strides, and
the no-larger validation); and the command over the synthetic pair's
reference (3738 x 2690): a 320 x 320 chip taken at (60, 40), 117
windows, 26 s with DISK, 363 merged matches, median (60.0, 40.0), 82 %
of them within 1.5 cells; eloftr over the same 117 windows, 44 s, 178
matches, median (60.02, 40.02), 86 % near; the Roma family over a
512 x 512 chip in a 1024 x 1024 reference (four windows, 48 s), 790
matches, median (300.02, 299.95), all of them near — the ~9 s per
window of its fixed 560 x 560 coarse pass is the whole bill. (The
`expeSiteAlpha_lidar` goldens are no reference for a search: the
addon's own point clouds on that pair have no mode at all — its DISK
run keeps 16 of 1160 as inliers and its dense matchers return 1 to 142
points — which is what TODO P8 meant by that pair needing the
query-against-region mode. The search's end-to-end truth is the
synthetic pair, where the offset is known to the cell.)

**Three bugs this work found, all fixed.**

1. `src/run.c`'s `fill_tile()` advanced the row pointer by `y0` but
   read the pixels from column 0: **every tile but the first column of
   a multi-column run was filled with the image's left strip**, while
   its validity and its coordinates used the true `x0`. It came in with
   the function itself (`f3736ab`, 21 December), so it is in the
   installed packages and in every `match`/`estimate`/`dense` run whose
   reference spans more than one tile column since then (the addon's
   goldens are older than it and are unaffected; `expeSiteAlpha_lidar`,
   1768 columns, is the pair that has two tile columns).
2. `src/tiles.c`'s `tiles_run()` shifted the A side of a match into
   region pixels and left the **B side in tile-local cells**: with a
   tile of 512, a 1200 x 1200 pair whose shift is (-60, -40) reported a
   median of (-572, -552) and not one correct match; with the shift
   applied to both sides the same run is exact (median (-60.00, -40.00),
   85 % of its 2010 matches within 1.5 cells, against 0 % before). The
   matchers work in tile-local pixels on both sides (`matcher_tile`'s
   `x0` and `y0` are "for diagnostics"), so the merge owes both sides
   the same shift.
3. `tests/api_check.c` laid `b3` out at `a3 + TEX*TEX` instead of
   `a3 + 3*TEX*TEX`, so `a3`'s fill overwrote the first two thirds of
   `b3`: the match section had been passing on a fixture that was two
   thirds the A texture, and the search section failed on it. Fixed;
   the layout is what its comment says. The section's cost assertion
   went with it: the header promises only "lower is better", and with
   the fixture corrected DISK's descriptor distance is legitimately 0
   where the two images are pixel for pixel identical, so the check is
   now "finite and non-negative".

Nothing caught 1 and 2 because every validation that checked positions
checked a **single** tile (offsets 0): `tiles_check`'s goldens check the
plan, its lattice checked only `x1`/`y1`, and the selftest pairs are one
tile. They are covered now: `tiles_check` asserts the fake matcher's
shift survives the merge on both sides, and `api_check` runs the texture
pair again with `tile = 256` (four tiles, three with a nonzero origin),
asserting the B side lands in whole-image cells and the shift comes
back. Both fail against the old code (verified by reverting the two
lines). **Rebuild the packages, and rerun any comparison of this library
against the addon on a reference wider than the tile.**

**Fixed in 0.1.2 (the leak, known since `6d06bb0`):** the success paths of
`matchcl_match()`, `matchcl_dense()` and `matchcl_match_dense()` never
freed the run state (`rs`, `img1`, `img2`, `v1`, `v2`, and for dense the
whole-image accumulators) — 6.8 MB a run at 512 x 512, 28 MB for a dense
run, kept until the process exited. The command and the checks exit, so
nothing noticed it; a long-lived process (the geovision server, which
caches one matcher) pays it per call. `search.c` freed both paths already
and `run.c` now has the same helper, `run_state_free()`, on both. The
numbers are pinned by `api_check`, which reads `VmRSS` around repeated runs
of each of the three entry points: 40 MB over 6 `match` runs, 87 MB over 3
`dense` runs and 29 MB over 3 `match_dense` runs before, 0 kB over each
after. The matcher's own buffers are not in this: `run_alloc()` gives them
to the matcher once, for its whole life, and the three `destroy` functions
free them.

## 6. Validation tolerances

| Output | Against | Tolerance |
|---|---|---|
| each kernel (unit test) | numpy | max abs error <= 1e-5 x max abs value |
| network intermediates | PyTorch dumps (P0.2) | relative L2 <= 1e-4 per stage |
| dense field | addon (P0.1) | median shift difference <= 0.01 px; certainty abs diff <= 1e-3 |
| matches | addon (P0.1) | same count +- 1 %; positions within 0.05 px for matched pairs |
| estimated model | addon | same inliers +- 1 %; RMSE within 1 % |
| timings | addon (P0.1) | not slower on the same device and power state |

fp16: dense field median shift within 0.05 px of fp32; estimated model
RMSE within 5 % of fp32.

## 7. Open questions & risks

1. **Licences.** RoMa, RoMa v2 (MIT), DISK, LoFTR, kornia (Apache-2.0):
   fine. EfficientLoFTR moved to the Project Registration License v1.0
   on 15 September 2026 (commit `07e9c14`); the addon translates the
   earlier Apache-2.0 code. Check the licence of the
   `zju-community/efficientloftr` weights card again before packaging.
   MatchAnything has no code licence earlier than the registration
   licence, which is not compatible with an Unlicense release: P10
   decides.
2. **Two trees diverging.** Until P11, fixes in the addon and in the
   library must be carried both ways; keep a short `doc/sync.md` of the
   addon commit each file was taken from.
3. **DINOv2 at 1.2 GB.** RoMa needs it whole; on a device whose max
   allocation is smaller, split the weights per block (fail loudly if a
   single tensor does not fit).
4. **Balanced sampling.** Geovision uses RoMa's own `sample()`; the addon
   samples the warp by blocks. P4 must reproduce RoMa's behaviour closely
   enough that geovision's results do not change (compare inlier counts
   on the expeSiteAlpha pair).
5. **Image sizes.** RoMa runs at fixed coarse / upsample resolutions;
   very elongated images or tiny ones need the tiling and padding rules
   stated in the manual, not silent resizes.

## 8. Effort, *estimate*

| Phase | Days |
|---|---|
| P0 baseline and harness | 0.5 |
| P1 extraction, GRASS removed, unit tests | 1 |
| P2 weights | 0.25 |
| P3 device profiles | 1-1.5 |
| P4-P5 sampling, tiling, estimation | 0.5-1 |
| P6-P7 API, CLI, Python module, selftest | 1-1.5 |
| P8-P9 performance, packaging (4 Debian packages) | 0.5-1 |
| P12 geovision integration | 0.25 |
| **Total** | **5-7 working days** |
| P11 addon links the library (optional, ask first) | +0.5 |

The geovision TODO's earlier figure (3-5 days) left out the device
profiles (P3), which the addon has not done yet.

## 9. Other tools used, their OpenCL versions & PyTorch/CUDA dependencies

Checked 18 December 2026 against the local trees and `github.com/YannChemin` (all public).

| Component used | Upstream needs | OpenCL version on this PC | Public on GitHub |
|---|---|---|---|
| RoMa (DINOv2 ViT-L/14, VGG19-BN, GP, decoder) | PyTorch >= 2.5.1, torchvision, kornia, einops; optional CUDA local-correlation kernel (`use_custom_corr`) | `i.coregistration.opencl` (`roma.c`) | yes |
| RoMa v2 refiners | PyTorch, torchvision, kornia (RoMa v2 itself also DINOv3; device code in `features.py`, `device.py`) | `i.coregistration.opencl` | yes |
| Efficient LoFTR, MatchAnything (ELoFTR) | PyTorch, kornia, einops, pytorch-lightning; CUDA paths in the matching and attention code | `i.coregistration.opencl` (`eloftr.c`) | yes |
| DISK | PyTorch (submodules `torch-dimcheck`, `torch-localize`) | `i.coregistration.opencl` (`disk.c`) | yes |
| AdaLAM | PyTorch (kornia), CUDA by default upstream | `i.coregistration.opencl` (`adalam.c`, host C) | yes |
| MAGSAC++, Graph-Cut RANSAC | C++ / OpenCV, no GPU | `i.coregistration.opencl` (`robust.c`, host C) | yes |
| GEMM `gemm_big`, progress | - | `i.sam3.opencl` | yes |
| kernel embedding, JSON, Debian shape | - | `yolo_opencl`, `sam3_opencl` | yes |

geovision today runs RoMa through PyTorch on the CPU (`match.py`); that is
the only PyTorch use this library removes from geovision.

## 10. Session handoff — P11 abandoned, addon ported standalone (closed 23 December 2026)

P0–P10 are complete, committed and pushed (`main` = `adb81b9` =
`origin/main`, the P9 packaging commit). P11 — rewiring the addon
`~/dev/i.coregistration.opencl` onto the library — was **not taken**:
the user decided the two modules live separate lives and must not depend
on each other. The device adaptation was instead ported into the addon
as standalone code (its own `ocl_backend`, `ops.cl`, matchers): profiles
with detection and reason, driver-placed buffers with mapped transfers
on igpu (the ~15–30 % win over the addon's old copies), host-pinned cpu
buffers, egpu pinned staging, fp16 GEMM weight storage with a guarded
half registry, the CPU GEMM kernels, the wall-clock profiling switch with
GB/s and GFLOP/s, and the `profile=`/`precision=` options. The addon's
pytest suite passes in fp32 and fp16 (17 passed, 1 skipped each);
committed and pushed as `748b68f`. The library-side P11 prep committed
as `6d06bb0` (double match positions, `matchcl_download`, AdaLAM options)
stays as library API. What follows is the record of the abandoned
approach, kept for history.

### 10.1 Where the work stands

Library side (`matching_opencl`, branch `lfs-migrated`, commit
`6d06bb0`, committed 22 December):

- **Match positions are doubles now.** The matchers interpolate the
  reference positions to a fraction of a cell (RoMa's `x2` carries
  sub-float bits); the public `struct matchcl_matches` truncated them
  to `float`, which the addon's control points (and their `%.4f` CSV
  columns) would have lost. `x1, y1, x2, y2` are `double *`; `cost`,
  `sd`, `cycle` stay `float *`. The internal `struct match` was always
  double, so nothing inside changed: the copy loops in `src/run.c`
  (`matchcl_match` and `matchcl_match_dense`) store the doubles
  directly. The sampler (`mc_sample`) keeps its single-precision
  ranking input — `matchcl_match` casts to temporary float arrays only
  for the call, so `num=` behaviour is bit-identical to before; the
  addon never samples (`num=0`). The JSON writer prints the positions
  with `%.17g` (`json_array_d`), the NPZ entries `x1..y2` are `<f8`,
  `cost/sd/cycle` stay `<f4`. The CLI CSV keeps `%.9g` (a debug
  format; the selftest goldens compare within 0.05 px, so they stay
  valid — no regeneration needed). `python/matchcl.py`: `_Matches`
  fields are `c_double`, `Matches.xa/ya/xb/yb` are float64 views
  (`_dview`), `cost/sd/cycle` float32.
- **Weights download API reshaped for the addon.** The addon keeps its
  own weights resolution and fatal messages (its pytest suite matches
  them by regex), so it cannot use library-side orchestration.
  `matchcl_weights_fetch_paths()` (added earlier the same day for the
  addon, never released, no test coverage) is **removed** again; in
  its place: `matchcl_weights_info` gained `url[512]` and `sha256[65]`
  (the table's metadata — the single source of truth stays in
  `src/weights.c`), and `matchcl_download(url, path, size, sha256,
  err, errlen)` is the exported download primitive (frame-wrapped like
  the other exports: `mc_fatal` inside `download_file()` lands as
  `MATCHCL_EIO` with the message in the caller's `err`; `mc_fatal`
  aborts outside a frame, hence the wrapper). `weights_fetch_paths()`
  in `src/weights.c` is now `static` (only `weights_fetch()` calls it,
  with no overrides). Why a primitive and not path overrides: the
  addon's one non-table file is DISK `model=epipolar`
  (`epipolar-save.pth`, url `https://raw.githubusercontent.com/cvlab-epfl/disk/master/epipolar-save.pth`) —
  the table describes only `depth-save.pth` (same size, 4375832 bytes;
  the epipolar size was never verified on this machine), and the
  addon downloads with its own messages. The addon passes `size=0,
  sha256=NULL` for epipolar (no checks, as the old addon's download
  effectively did) and the table's `url/size/sha256` for the standard
  files (sha checks are the improvement over the old addon).
  `debian/libmatchcl0.symbols`: `matchcl_download@Base 0.1.0` in,
  `matchcl_weights_fetch_paths@Base 0.1.0` out. Python: `download()`
  function in place of `fetch_paths()`, `WeightInfo` gained `url` and
  `sha256`.
- **AdaLAM fields and `matchcl_match_dense`** (earlier in P11):
  `area_ratio, search_expansion, ransac_iters, min_inliers,
  min_confidence, force_seed_mnn` in `struct matchcl_matcher_options`
  (applied in the DISK branch after `adalam_defaults`, 0 = default);
  `matchcl_match_dense(matcher, A, B, opts, &matches, &field, err,
  errlen)` — one device pass per tile, `num=` refused, multi-tile run
  fatal, `field` NULL for the non-dense matchers (matches stand);
  `paths` per-file override in the matcher options (load from given
  paths). `matchcl_weights_status()` reports the needed files' sizes
  for the addon's PG_LOAD plan.
- **All verified green after every change**: clean clang-format and
  build; pytest 31/31 (`python/`); selftest 11/11 fp32 **and** fp16
  (`./build/matchcl selftest --dir tests/golden/selftest`);
  `api_check, estimate_check, weights_check, test_api, tiles_check,
  sample_check, robust_check` all OK; `pth_check` OK with fixtures
  from `python3 tests/pth_make.py <dir>`; `ops_check` needs a golden
  folder from the reference machine (not run here, untouched by these
  changes). Pixel-exactness spot checks done: the u8→float conversion
  (`v/255.0f` vs `v*(1.0/255.0)`) is identical for all 256 values;
  `fill_tile` ≡ the addon's `tile_input`; `matchcl_model_apply` ≡
  `model_apply`; the library's `run_alloc` H/W logic ≡ the addon's.

**Corrected 23 December 2026**, because that list is read in the present
tense: `ops_check` needs no reference machine — it *writes* its cases, and
`ops_compare.py` recomputes them with the **system python3, which has torch
2.6.0+debian**. Run here on the igpu: 36 cases, 41 comparisons, **0 failures**,
largest relative difference 8.7e-08. `robust_compare.py` runs here too (it
needs only cv2): **0 failures**, and on the hardest set (50 % outliers plus
inlier clusters) the library's estimators beat OpenCV's USAC_MAGSAC, 0.062
against 0.482. `pth_check` runs with its fixtures, now checked in under
`tests/golden/pth`. And `tests/ref/run_ref_goldens.sh` is **not blocked** either,
which the sentence before this one had wrong: GRASS 8.6.0dev is installed
(`/usr/local/bin/grass`), the module is installed
(`/usr/local/grass86/bin/i.coregistration.opencl`), both venvs are on disk
(`venv_ref`, torch without kornia, and `~/dev/RS_coreg_LoFTR/venv_kornia`, torch
+ kornia 0.8.3), both pairs are built, and every reference weight and source the
five comparisons want exists (`~/models/{eloftr,matchanything,roma,romav2}`,
`~/dev/RoMa`, `~/dev/RoMaV2/src`). **All 10 pair-by-matcher goldens carry
`.done`**: running the script on 23 December 2026 printed ten skips and
`all reference goldens done` in a few seconds, exit 0. Its logs are real
agreement numbers, not placeholders — `ref_expeSiteAlpha_lidar__roma/compare.log`
has final flow max 1.722e-03 cells with nothing above 0.1, and final certainty
max |diff| 7.078e-06. It validates the **addon** against PyTorch, so nothing
here requires re-running it; delete one `.done` to redo one combination.

Addon side (`~/dev/i.coregistration.opencl`, at `3832275`):

- `estimate.h` and `estimate.c` are **rewritten over
  `matchcl_estimate`** (uncommitted — the user's uncommitted
  `CLAUDE.md`/`TODO.md` are doc-only, leave them alone):
  `struct fit_config {int method, model; double threshold, spacing,
  gc_radius;}` and `estimate_points(v, n, cfg, win, only_inliers,
  *rms, *loo_rms)`. It builds map-unit pts + cost from the
  participants, fills `matchcl_estimate_options` from defaults (the
  library defaults equal the old `robust_defaults`: confidence 0.99,
  iters 50/5000, scale_bound 2, gc_lambda 0.1, gc_neighbours 8, seed
  0x9e3779b97f4a7c15) plus the addon's `spacing = 8*cell`,
  `gc_radius = 20*cell`; writes back `inlier`/`weight` for the
  participants, residual for all points via `matchcl_model_apply`
  (NAN when the fit failed); `*rms` = RMS of the inlier residuals,
  `*loo_rms` from the non-NaN `est->loo` entries (NAN for homography
  and failure, as before).
- **`main.c` is NOT yet rewritten** — that is the next big piece. The
  old one (1012 lines, at `3832275`) is fully mapped; the design below
  is settled. The `Makefile` is not yet switched, and the moved files
  are not yet deleted, so the addon tree currently does not build
  against anything new (its old self-contained build still works from
  `3832275`).

### 10.2 The addon rewrite design (settled, verified against the code)

- **Drive the library per tile**: one `matchcl_match_dense` call per
  addon tile with the exact w×h sub-image, `opts.tile=` the addon's
  rounded tile, `overlap=0` (single internal tile), dedup off (the
  addon's `gcp_merge` is the cross-tile dedup; per-tile attribution
  kept for `tolerance=`). The addon's tile-rect snap-back logic means
  all tiles are full-size when region ≥ tile, else one partial tile.
  `run_alloc` computes `H = rows < tile ? round_up(rows, multiple) :
  tile` — identical to the addon's H/W logic.
- **Zero-copy views**: `matchcl_image_from_array(MATCHCL_U8, ...)`
  once per group image (library-owned float buffer, full region); per
  tile stack a view `{rows=h, cols=w, bands=3, stride=cols_full*3,
  data=base+(y0*cols+x0)*3, valid=srcvalid+y0*cols+x0, owned=0}`.
  Matches come back tile-local (add x0/y0, as the old loop did).
  Dense= Roma runs use `matchcl_match_dense` (raw per-tile field for
  `dense_add`); everything else `matchcl_match`. The field is packed
  w×h (`dx[y * t->w + x]`) — exactly what `dense_add` expects.
- **`multiple`/`dense`/`has_sd`** from `matchcl_matcher_info` (equal
  to the old constants: eloftr 32, roma 8, disk 16).
- **Weights flow (new main.c)**: keep the addon's own resolution
  semantics and fatal messages — `checkpoint=` → file 0 override
  (missing → "Checkpoint <%s> not found"); `weights_dir=` →
  per-matcher rules (disk/eloftr/ma: file 0; roma: files 0+1;
  matchanything_roma: file 0 only from the MATCHANYTHING dir, dino
  from `ROMA_MODELS_DIR` ignoring weights_dir; roma_v2ref: files 0+1
  from dir, refiners always from `ROMAV2_MODELS_DIR`); resolution
  uses `<NAME>_MODELS_DIR`/`~/models/<name>` — NOT `MATCHCL_MODELS`.
  Missing + matchanything_roma opt-in → the addon's licence fatal
  ("not downloaded automatically"); missing + `-o` → "Checkpoint <%s>
  not found and -o given" (checked before any fetch call); `checkpoint=`
  given skips the opt-in check. Otherwise download each missing file
  with `matchcl_download()`: url/size/sha256 from
  `matchcl_weights_status()` (the addon knows the table indices:
  v2ref=[roma, dino, refiners], roma=[roma, dino], eloftr=[model],
  ma=[model], ma_roma=[ckpt, dino], disk=[depth]; disk epipolar is
  the addon's own url, size 0, sha NULL). `rc != MATCHCL_OK` →
  `G_fatal_error("%s", err)` (the library messages are the old
  download.c ones). `I_COREGISTRATION_OPENCL_ROMA_CERT` →
  `opts.min_cert`. PG_LOAD plan = sum of the needed files' `size`.
- **Ordering (test "exactly 3")**: weights resolve/fetch → image
  loading (group 3-band check) → ctx create → matcher load. A garbage
  checkpoint fails from `matchcl_matcher_load` (the library pth
  message contains "checkpoint" — test regex satisfied).
- **Cycles**: pass `opts.max_cycle = max_cycle / cell` (map units →
  cells) when `max_cycle=` given; the library switches the reverse
  warp on and filters in cells; the addon keeps its own map-unit
  filter, drop counts and cycle column (its `ncyc` will undercount —
  cosmetic, tests only check vector rows). `matches->cycle == NULL`
  (max_cycle=0) → `g.cycle = NAN`. The library fixes the reverse-warp
  buffers on the matcher's first run: a run with `max_cycle=` after
  one without fatals — harmless (fresh process per run, uniform opts).
- **Progress/timing**: keep the addon's `progress.c` (`image.c` owns
  PG_READ internally). New main.c: `PG_TILE` around each per-tile
  library call, `PG_MATCH` around the addon's glue, `PG_BUILD` around
  ctx+matcher load, `PG_LOAD` planned around the matcher load. The
  timing line "Timing: device stage X s, matching and filters Y s"
  stays (`tests/pairs/run_pair.py` greps it); `points.csv` is the
  contract.
- **Context options**: `device=`/`platform=` → `matchcl_ctx_options`;
  new `profile=`/`precision=` options parsed via
  `matchcl_profile_parse`/`matchcl_precision_parse`; `metamonitor=0`,
  `progress=NULL`; log callback: level 0 → `G_warning`, 1 →
  `G_message`, 2–3 dropped. Errors via err buffer → `G_fatal_error`.
- **Estimate glue**: the region block becomes one
  `estimate_points(..., &rms, &loo)` call (design in 10.1).
- **Dropped, note in `doc/sync.md`**: `I_COREGISTRATION_OPENCL_DUMP`
  (library has `MATCHCL_DUMP` env) and `ops_report()` (not exposed);
  the addon's "Checkpoint <…>: N tensors" line (library pth loader
  does not print it — informational); `tests/robust_test.py` (skips
  forever: its `robust_check` binary tested moved code — remove it
  with the moved-code check helpers); `tests/reference_compare*.py`
  are dump-based dev aids — leave, note the dump moved to
  `MATCHCL_DUMP`.
- **Makefile**: `EXTRA_LIBS`/`LIBES` via
  `pkg-config --cflags --libs matchcl`; drop OCLLIB/-lcurl/OpenCL bits
  and the kernel-embedding (`_cl.h`) rules and the ops_check/robust_check
  targets. Build: `make MODULE_TOPDIR=/usr/local/grass86` with
  `PKG_CONFIG_PATH=/home/yann/dev/matching_opencl/build` (the build
  tree has `matchcl.pc`); test runs need
  `LD_LIBRARY_PATH=/home/yann/dev/matching_opencl/build` (the debs are
  built but NOT installed; rebuilding them after the API changes needs
  sudo — `dpkg-buildpackage` in `matching_opencl`, then install
  `libmatchcl0`+`libmatchcl-dev`).
- **Delete with `git rm`** (all moved to the library): adalam, disk,
  download, eloftr, matcher*, maxflow, models, ocl_backend, ops,
  pth_loader, robust, roma (.c/.h and *.cl). Keep: `image.c`, `gcp.c`,
  `dense.c`, `estimate.c`, `main.c`, `progress.c` (+ headers) — all
  verified self-contained (no includes of moved headers).

### 10.3 Verification after the rewrite

1. The addon pytest suite (`tests/i_coregistration_opencl_test.py`):
   error regexes "exactly 3", "points=", "contradict", "not found",
   "not downloaded automatically", "max_sd=", "max_cycle=",
   "checkpoint"; `test_matchanything_offline` asserts tmp_path stays
   empty; cycle tests at :380-441.
2. Goldens: rerun `tests/pairs/run_pair.py` into
   `/tmp/opencode/p11_golden/` and diff `points.csv` (byte-exact) and
   the dense rasters against `tests/golden/addon_*/` (the
   `expeSiteAlpha` header-only roma_v2ref case included; `/tmp` is
   nearly full — use `/tmp/opencode`; a 1.9 GB golden backup is in
   `~/backups/matching_opencl_golden_20261221/`).
3. Synthetic suite if feasible (`tests/pairs/run_synthetic_all.sh`).
4. `doc/sync.md`: add the P11 section (mapping + the dropped items
   above).
5. Commit and push both repos (the user authorized
   "once you complete the step git push everything").

### 10.4 Git and machine state (closed 23 December 2026)

- `matching_opencl`: branch `lfs-migrated` pushed (`8a46c5e` =
  `origin/lfs-migrated`): the P11 prep (`6d06bb0`), the LFS test data
  (`f162925`, `5c8a830`) and the AdaLAM options plus the 140 dense
  golden TIFs (`8a46c5e`, via LFS).
  **Closed 23 December:** `main` went from `adb81b9` to `797c3ae` by
  `git push origin lfs-migrated:main`, so `main`, `lfs-migrated`,
  `origin/main` and `origin/lfs-migrated` all name one commit and the
  default branch now publishes 0.1.2. The merge was a **clean
  fast-forward** — `git merge-base --is-ancestor origin/main HEAD`
  is true, and the dry run printed `adb81b9..3519290` with no force and
  no LFS upload — so nothing went unreachable. A note in this file
  had claimed the merge would delete LFS objects; it was wrong and an
  agent repeating it would have left `main` stale for nothing. The
  refspec push also sidestepped the filter trap in the next entry: no
  checkout of the old `main` was ever needed. The other thing that *was*
  wrong with the repository: `git lfs fsck` was
  red, because 9 tif files (`tests/golden/pairs/s2_ream/*`, seven
  `addon_s2_ream__*` dense rasters, 5.9 MB) had gone in as raw git
  blobs although `.gitattributes` puts `*.tif` behind the filter.
  `git lfs migrate import --no-rewrite` (`d9e785f`) made them
  pointers without rewriting history, and `git lfs checkout` restored
  the working copies — that sub-mode leaves pointers in the tree, so
  GDAL cannot read the files until you run it; verified by opening the
  s2_ream pair and a dense raster afterwards, and `fsck` is green.
  Pushing it uploaded **7 objects, 3.5 MB**, not 9 files' worth of 5.9 MB:
  `tests/golden/pairs/s2_ream/{query,reference}.tif` have the same sha256 as the
  copies already under LFS in `tests/golden/selftest/pairs/s2_ream/`, so GitHub
  already held both. Content-addressed dedup — worth knowing before you budget a
  push from the file sizes.
- **The trap when moving `main` across the migration** (hit the same day, cost a
  failed merge): checking out the old `main` (`adb81b9`) writes those 9 files as
  raw bytes and `git status` then reports all 9 as modified, because
  `.gitattributes` on that commit already routes `*.tif` through the LFS clean
  filter, which turns the raw worktree bytes into a pointer that does not match
  the raw blob in the index. The dirt is phantom, so `git checkout -- .` cannot
  clear it (the filter re-creates the difference) and
  `git merge --ff-only lfs-migrated` aborts with *your local changes would be
  overwritten by merge*. What worked: prove nothing is at risk — all 9 files
  byte-identical to their own committed blobs (`git cat-file -p HEAD:<path> |
  sha256sum`, compared with the file; `-p` matters, `git cat-file "HEAD:<path>"`
  silently hashes nothing) — then `git checkout -f lfs-migrated`, which smudges
  the real bytes back, and move the stale branch with
  `git branch -f main lfs-migrated` instead of checking it out to merge it.
  `git push origin lfs-migrated:main` performs the same fast-forward on the
  remote without any checkout at all. Once `main` sits on the migrated tip the
  problem cannot come back, and that is verified: both branches are `797c3ae` and
  both check out with a clean status.
- `i.coregistration.opencl`: the device-adaptation port committed and
  pushed as `748b68f` (= `origin/main`), on top of the revert of the
  libmatchcl-based `estimate` WIP (`45562ca`, reverting `b129c03`);
  the tree is clean and its installed binary is the ported build.
  The user's own uncommitted `CLAUDE.md`/`TODO.md` were left untouched
  (they went in with `748b68f` as the user's own edits).
- No docker/schroot/podman; `unshare -Ur` works. geovision never
  builds/installs matchcl.

## 11. Fixable actions (23 December 2026, from the session that landed P13 and the geovision wiring)

Smallest first. All five are ours: none waits on another project, though two
are cheap only once something else happens. **All five are now done**: 1, the
leak, fixed in 0.1.2; 3, the clock provenance, which turned out to need
±35 % on every timing here rather than a clock label; 4, `pth_check`, whose
fixtures were never actually unavailable — they are checked in now and the
checkpoint readers are green here; 5, the search golden, `golden_check` on a chip
of a real orthophoto, worst corner error 0.8 cm against ground truth from the
files' own geotransforms; and 2, the publish, closed 23 December by
`git push origin lfs-migrated:main`, so `main` is `797c3ae` and GitHub's default
branch carries 0.1.2. The warning this session had attached to 2 was wrong
(§10.4 corrects it): `origin/main` was an ancestor of HEAD, the merge a plain
fast-forward, nothing made unreachable. What `git lfs fsck` did find is 9 tif
files committed as raw git blobs although `.gitattributes` puts them behind the
LFS filter; they are pointers now, forward-only, no history rewritten.

Two things this session found that no row asked for: `ops_check`/`ops_compare.py` and
`robust_compare.py` run here after all (§10.1's correction), and the packaging
staging trees were being committed — 62 binaries in `12d7884` and `a3956f9`,
untracked and fixed in `.gitignore`, whose comment says why the next
`git status` looks clean while `HEAD` keeps them.

| # | Action | Where | Estimate | How to tell it is done |
|---|---|---|---|---|
| 1 | Free the run state on the success paths: §5's known leak, now with a live long-lived caller (geovision keeps one matcher for the life of its MCP server process, and every `locate()` that reaches RoMa pays a few MB) | `src/run.c` — the `return MATCHCL_OK` of `matchcl_match` (at 519), `matchcl_dense` (at 749) and `matchcl_match_dense` (at 932): free what the error paths free (`rs`, `img1`, `img2`, `v1`, `v2`, the mapped buffers), the way `search.c` does on both paths | 30 min + rebuild | a `tests/leak_check.c` (no valgrind on this machine): one context and matcher, 40 `matchcl_match` calls on a 512x512 pair, reading `VmRSS` from `/proc/self/status` before and after, failing above ~1 MB of growth; add it to the run list beside `api_check`. `search_check`, `tiles_check`, `api_check` green, then rebuild the four packages | **done** 23 Dec 2026, in 0.1.2. `run_state_free()` in `src/run.c`, the shape `search.c` already had, called on both paths of all three entry points; the three repeated error-path free lists are gone. The check went into `tests/api_check.c` rather than its own binary: a run needs a device and weights, and `api_check` already holds a loaded matcher and a 512x512 three-band pair, so a separate check would rebuild all of that to read one number. It repeats each entry point the matcher serves — 6 runs of `match` on the first loadable matcher, and 3 each of `dense` and `match_dense` on `<roma>` when that one is sparse (`match` is covered; a RoMa run costs seconds, and a 13 MB leak shows in one run). Measured **0 kB** on all three; with the success frees patched out again, **+39 988 kB** over 6 `match` runs, **+87 264 kB** over 3 `dense` runs, **+29 184 kB** over 3 `match_dense` runs — 40x to 85x the 1 MiB limit, so the pass does not rest on the margin. It caught two flaws in itself first: the live matcher is fixed at 384 cells by the search section that follows, so the check had to move before it; and a refused run measures nothing, so a refused warm-up now says SKIP instead of counting flat memory as a pass. `api_check` costs 3 min on this machine (iGPU, on battery) where it cost 28 s: fifteen extra runs. `search_check`, `tiles_check`, `estimate_check`, `sample_check`, `robust_check` green. The four packages are rebuilt for the install step, not by `make`: built the same day, lintian clean, installed. Geovision measured the client side of it — 8 same-size `locate()` calls on real orthophoto, VmRSS **+38 564 kB on 0.1.1 against +1 252 kB on 0.1.2** (its TODO row 24).
| 2 | Put 0.1.2 on the branch GitHub publishes | Was: `origin/main` = `adb81b9` (P9) while `lfs-migrated` was 14 commits ahead; the repo's default branch is `main`, so the public tree had no `matchcl_search`, none of §5's three fixes, no 0.1.2 changelog and no `golden_check`. Re-measured 23 Dec 2026: `git merge-base --is-ancestor origin/main HEAD` is **true** and `git push --dry-run origin HEAD:main` printed `adb81b9..3519290` with no force and no LFS upload, so it is a clean fast-forward — the note that it would delete LFS objects was wrong, and §10.4 says so now. Do **not** check `main` out and merge: on the old tip that produces 9 phantom modifications and aborts the merge (§10.4 has the diagnosis and the checks). Done by ref instead on 23 Dec 2026 — `git branch -f main lfs-migrated`, after `git checkout -f` off the stuck `main` — so local `main` became `797c3ae` too and both branches check out with a clean status | 5 min | **done** 23 Dec 2026 by `git push origin lfs-migrated:main`: `gh api repos/YannChemin/matching_opencl/commits/main` reports **`797c3ae`** and `default branch: main`, so the public tree now carries `matchcl_search`, the three §5 fixes, 0.1.2 with the leak gone, `pth_check`'s checked-in fixtures and `golden_check`. No checkout of the old `main` was needed, which was the point — the refspec push walked straight past the LFS-filter trap §10.4 documents. `lfs-migrated` and `main` name the same commit, so the branch label can be retired whenever you like |
| 3 | Write the clocks next to the timings, and retire one wrong note | every timing here and in `doc/pairs.md` was taken at whatever clocks the igpu had: the same 200x200 RoMa pair measured 8 s in the morning and 84 s later with `/sys/class/drm/card0/gt_act_freq_mhz` stuck at 100 MHz (ceiling 1300). That flapping also faked a finding of this session — "a non-contiguous numpy array costs 2.7x": interleaved contiguous / strided / contiguous runs gave 18.5 / 12.2 / 20.5 s and 11.4 / 17.9 / 17.7 s, no direction, and there is no such cost to find (`matchcl_image_from_array` takes a stride, `run.c:202` advances rows by it, and `python/matchcl.py:534` packs non-contiguous input anyway). Action: note the observed `gt_act_freq_mhz` beside the timings that carry weight, and retake the per-window RoMa number geovision quotes to its caller ("about 10 s a window", on which its 24-window ceiling rests) | 30-45 min | **done** 23 Dec 2026. §5 carries a "What a timing here is worth" block after the Cost block: how to sample (samples into a file, then the peak — a pipeline into `sort` buffers and prints nothing on Ctrl-C, which is the version first written here and then tested), the three sysfs files, and the measured reason one read is worthless: 198 samples over 40 s around a 2 s DISK match read **139 times as 0**, 58 times as 1300 and once as 100, the boost outliving the run by ~11 s. `doc/pairs.md` turned out to hold no timings at all, so there was nothing to annotate; row 5 will put numbers there and their clocks with them. The retaken number, with its clock on record: geovision's four-window search golden, five `--fresh` runs the same day at **41.8, 43.2, 43.3, 55.3 and 56.7 s** = 10-14 s a window, which is what the client's window-cost comment and its 24-window budget now say, against the ~9 s claimed here. `bench/search_golden.py` samples the clock every 0.2 s during its own run and prints the median and peak with the seconds. And the measurement's own limit, found in the act of measuring: all five runs sat at the 1300 MHz ceiling and the **slowest had the highest sampled median** (1300 MHz at 55.3 s, 1050 MHz at 43.3 s), so a sampled clock explains a 10x stall and not a 35 % one — a timing on this hardware carries about ±35 %, which geovision's Timings entry now says in place of "at full clocks", and `doc/pairs.md`'s future numbers should carry the same bar. Nothing to retire in this repository: the 2.7x claim lived only in geovision's README, where its interleaved reruns retracted it |
| 4 | Make `pth_check` runnable, or say what it needs | `tests/pth_check.c` is built by CMake but its four checkpoint fixtures come from `python3 tests/pth_make.py <dir>`, which needs the PyTorch reference venv (`venv_ref`) that no longer exists here. Action: rebuild that venv, or state in §10.1 and `pth_check.c`'s header that the check runs only with it, so a later session does not read "not run" as a failure | 45 min with the venv, 10 min for the note | **done** 23 Dec 2026, and the premise was wrong: the **system python3 has torch 2.6.0+debian**, so `python3 tests/pth_make.py <dir>` ran as-is, and the addon's `venv_ref` is still on disk anyway. `./pth_check` is **green, 13 checks, 0 failures** — the checkpoint readers (`src/pth.c`, on every matcher load) were unverified here for a long stretch of this project. Rather than write the "cannot run" note, the four fixtures went into the repository at `tests/golden/pth` (4.1 KB, plain blobs, not LFS: `.gitattributes` covers only `.npy` and `.tif`), so the check runs on a machine with no torch at all; `pth_make.py` regenerates them where torch exists. A missing fixture used to abort through the library's fatal error, exit 134, indistinguishable from a library bug; `main` now checks readability first and exits **2** saying `NOT RUN` and how to get the fixtures. Verified three ways: with the checked-in folder, green; with an absent folder, exit 2 and the message; with a 400-byte truncated `zipfile.pth`, still exit 134 and a named format — the precheck covers absence only, so a corrupt file is still caught |
| 5 | A real cross-sensor search golden | search is pinned by the synthetic pairs (`tests/search_check.c`'s 18 150 plans, `api_check`'s end-to-end) and §5's CLI runs on `~/RSDATA`; the addon's `expeSiteAlpha_lidar` goldens cannot serve — its own point clouds there have no mode (DISK keeps 16 of 1160 as inliers). Action, revised 23 Dec 2026: not a cross-sensor pair. The drone-to-LiDAR-HD version is documented above as having no mode, so it pins nothing; a same-sensor pair from a real orthophoto does work. Geovision's `bench/search_golden.py` + `bench/fetch_geopf_ortho.py` landed its half the same day (a chip out of IGN BD ORTHO at 0.2 m resampled to 0.25 m, searched in a window of the same map: offset 0.0 m, 834 inliers, 43-45 s), so the library-side version reuses that pair rather than inventing one: write the chip and the window under `tests/pairs/`, assert the median cell and the inlier count of `matchcl_search` over them, and record them in `doc/pairs.md`. Geovision's client-side half is its TODO row 25, done | 1-2 h | **done** 23 Dec 2026 as its own check: `tests/golden_check.c` + `tests/pairs/build_real_pair.py`. The pair geovision's bench cut (chip 200x200 = 50 m, window 320x260 at 0.25 m, truth cell (70, 30)) is written as two raw interleaved u8 dumps, because only the command links GDAL and a check of the library must read a photograph with nothing but `fread()`. Measured here (Iris Xe, libmatchcl0 0.1.2, defaults plus `num=5000`, affine/superansac at 12 cells): **800 matches, 800 inliers**, worst corner error **0.03 cells = 0.8 cm**, median 0.02, scale 1.0002 x 1.0000, 39-45 s. The positions were identical in every run, so the seconds carry row 3's ±35 % and the answer carries none. `doc/pairs.md` §4 holds the pair and these numbers. All three exit paths were exercised: **0** green; **1** against a `pair.txt` whose truth was shifted 3 cells, which it reported as 0.75 m — the assertion bites rather than passing on an empty room; **2 NOT RUN** when the pair, a wrong-sized dump or the weights are missing, printing the rebuild command. The dumps are gitignored (IGN Licence Ouverte, kept local like the orthophoto they came from) while `pair.txt` and `pair.json` are tracked, so a machine without the imagery reads NOT RUN against the recorded sha256 instead of inventing a result. The builder also refuses a chip that does not lie inside its own reference |

Checked during the same session and **not** turned into actions, so that they
are not looked for again: the strided-input cost above (no such cost);
`matchcl_image_from_array`'s stride, honoured by the tile preparation and
rejected below `cols * bands` (`api_check.c:130-155`); the geovision reload on
another geometry (proved against the real library: two matcher loads, correct
retry, two live contexts harmless); the packaged 0.1.1 binaries (they reproduce
the multi-tile and search results, `lintian -I --pedantic` clean).
