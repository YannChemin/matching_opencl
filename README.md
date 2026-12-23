# matching_opencl — libmatchcl

A standalone image-matching library on OpenCL: the learned matchers of
the GRASS addon `i.coregistration.opencl` — RoMa, RoMa with RoMa v2's
refiners, Efficient LoFTR, MatchAnything, DISK + AdaLAM — and their
robust estimators (RANSAC, MAGSAC++, Graph-Cut RANSAC, SuperANSAC),
moved out of GRASS into a library with a C header, a command and a
Python module. No PyTorch, CUDA or Python at run time.

| Matcher | Kind | Network | Code licence | Weight licence |
|---|---|---|---|---|
| `roma_v2ref` (default) | dense | RoMa (DINOv2 ViT-L/14 + VGG19-BN) down to 1/8, then RoMa v2's refiners | MIT | Meta DINOv2 agreement (DINOv2 backbone); RoMa v2's refiners MIT (its DINOv3 backbone not used) |
| `roma` | dense | RoMa outdoor with its own refiners | MIT | Meta DINOv2 agreement |
| `eloftr` | semi-dense | Efficient LoFTR | Apache 2.0 (the last Apache version; upstream moved to a Project Registration License) | same |
| `matchanything` | semi-dense, cross-modal | Efficient LoFTR graph with MatchAnything's weights | Apache 2.0 (graph) | MatchAnything's Efficient LoFTR weights (zju-community conversion, Apache 2.0 on the model card), downloaded |
| `matchanything_roma` | dense, cross-modal | RoMa graph with MatchAnything's weights | MIT (graph) | `matchanything_roma.ckpt`: Project Registration License, **opt-in** (never downloaded; NOTICE, TODO Section 7) |
| `disk` | sparse | DISK keypoints + descriptors, matched and filtered by AdaLAM | Apache 2.0 (DISK, AdaLAM/kornia) | same |

The full notices are in `NOTICE`.

Weights are looked up in `$MATCHCL_MODELS/<matcher>/`, then the addon's
variables (`ROMA_MODELS_DIR`, `ROMAV2_MODELS_DIR`, `ELOFTR_MODELS_DIR`,
`MATCHANYTHING_MODELS_DIR`, `DISK_MODELS_DIR`), then
`$HOME/models/<matcher>/`; the first run fetches the missing ones
(size and sha256 checked), except the opt-in `matchanything_roma.ckpt`
(licence: `NOTICE` and TODO.md Section 7). `MATCHCL_OFFLINE=1` (or
`--no-download` from P8 on) turns a missing file into a loud error.

## Status

Work in progress; TODO.md is the authoritative work plan.

- **P0** done — baseline and reference harness: the addon's matches and
  dense fields on three tile pairs as goldens, plus PyTorch reference
  dumps of every network's intermediates (`tests/golden/`).
- **P1** done — extraction: the matcher sources live in `src/` with no
  GRASS dependency, build alone as `libmatchcl.so.0` exporting only
  `matchcl_*` symbols (`-fvisibility=hidden`), the kernels embedded at
  build time; `tests/ops_check.c` (41 kernel cases against a torch
  float64 oracle, compared with numpy) and `tests/robust_check.c` /
  `tests/robust_compare.py` (against OpenCV's USAC) all pass.
- **P2** done — weights: one reader for all four checkpoint formats
  (torch zip, legacy pickles, Lightning `.ckpt`, safetensors;
  `tests/pth_check.c` + `tests/pth_make.py`), the lookup order above,
  `matchcl_weights_status()` / `matchcl_weights_fetch()` with size and
  sha256 checks, `.part` resume and a MetaMonitor slot per download
  (`matchcl-download-<file>`); `tests/weights_check.c` passes, and a
  real 4 MiB fetch was verified end to end (download, resume, corrupt
  file rejected).
- **P3** done — device profiles: `cpu`/`igpu`/`dgpu`/`egpu` detection
  and `profile=`/`$MATCHCL_PROFILE` forcing with a logged reason,
  per-profile buffer strategies (pinned staging for eGPU),
  `precision=fp16` storing the Linear weights as half (arithmetic
  stays fp32, a half program that will not build fails loudly), the
  local-memory-free CPU GEMM kernels, and `MATCHCL_PROFILE_KERNELS=1`
  per-kernel timing with GB/s and GFLOP/s (`tests/ops_bench.c` on the
  real matcher shapes); see `doc/p3.md`.
- **P4** done — dense sampling & tiling: `src/sample.c` turns a dense
  field into matches the way RoMa's `RegressionMatcher.sample` does
  (certainty saturation, two weighted draws without replacement, a KDE
  that spreads the sample and suppresses the isolated), seeded so a
  sample repeats; `src/tiles.c` is the addon's region tiling without
  GRASS (same counts, rectangles and last-tile shift), matches in
  whole-region pixels, the overlap duplicates merged (the deeper match
  inside its tile wins); see `doc/p4.md`.
- **P5** done — robust estimation: the addon's estimation core behind
  `matchcl_estimate()` (`include/matchcl.h`, `src/estimate.c`): model
  type and method with the addon's names, the addon's standalone
  defaults, the model and its closed-form inverse (new `model_inverse`,
  similarity/affine/homography), the inlier mask, residuals, weights
  and leave-one-out residuals; the five merge-0 goldens replay to the
  addon's kept counts, labels and residuals exactly; see `doc/p5.md`.
- **P6** done — interfaces: the C API (`include/matchcl.h`: context,
  matcher, image, run, estimate and writer calls, progress and log
  callbacks, MetaMonitor by default), the `matchcl` command (match,
  dense, estimate, info, fetch, selftest — GDAL for the rasters, the
  library stays format-free), the Python module `python/matchcl.py`
  (ctypes over the same API, numpy arrays by pointer, `matchcl.Error`,
  context managers) with its pytest suite (31 tests on the golden
  dumps), and the packaging (pkg-config + CMake config, three consumer
  projects verified); see `doc/p6.md`, `doc/matchcl.1`,
  `doc/libmatchcl.3`.
- **P7** done — selftest: the golden data shipped in the package
  (`tests/golden/selftest/`, 10 MB: the s2_ream pair, a 512 x 512
  crop of the synthetic pair, and the per-matcher goldens — the
  matches CSV and, for the dense matchers, the dense GeoTIFFs;
  `tests/make_selftest.py` generates them with the command itself);
  `matchcl selftest` matches the real pair with every matcher and
  judges it against the goldens within Section 6's tolerances
  (count +- 1%, positions 0.05 px, dense median shift 0.01 px,
  certainty 1e-3), skips and says so a matcher whose weights are
  absent, and reports instead of judging a folder without
  `expected/`; 11 passed, 0 skipped, 0 failed on this machine. With
  `--precision fp16` it judges by Section 6's fp16 line instead
  (counts within 1%, dense median shift within 0.05 px of the fp32
  goldens; position pairing and certainty reported informationally);
  also 11 passed; see `doc/p7.md`, `doc/p8.md`.
- **P8** done — performance, on mains power with `upower` logged:
  every matcher beats the addon's P0.1 wall time on Iris Xe NEO
  (0.70-0.85x, medians over 3+ runs), counts and inliers identical;
  fp16 within Section 6's fp16 tolerances (dense median shift
  0.0002..0.0015 px, RMSE +0.31 % worst); all six matchers run
  CPU-only end to end on PoCL (15-26x the GPU, answers identical);
  rusticl and Clover expose no devices here; RoMa end to end in
  13.6 s against geovision's ~5 min PyTorch CPU run; the big pair
  (expeSiteAlpha) needs the query-against-region mode P12 will add;
  see `doc/p8.md`, harness `tests/pairs/bench_library.py`.
- **P9** done — packaging: the four Debian packages per TODO P9
  (`libmatchcl0` + symbols file, `libmatchcl-dev`, `matchcl` with the
  selftest data, `python3-matchcl`), `dpkg-buildpackage -us -uc -b`
  clean, `lintian -I --pedantic` clean, autopkgtest on PoCL (five
  tests), and an install/removal test in a user-space chroot — the
  installed selftest runs the full golden set: 11 passed. No weights in
  any package; see `doc/p9.md`.
- P10 decided — the matchanything family ships in the published
  packages (the user's call, 2026-12-21), accepting the
  licence-compatibility risk TODO Section 7 records; recorded in
  `doc/p9.md`. P11 (the addon links the library) was left not taken.
- **P12** done — geovision's matching adapters call this library
  (its own repository: `match.py` detects the installed tools and
  reports structured advice instead of importing torch); the real RoMa
  path recovered a 3 m offset on a drone pair. Its chip-in-reference
  case now has `matchcl_search()`.
- **P13** done (2026-12-23) — the global search: `matchcl_search()`
  finds a query inside a larger reference. A window of the query's size
  slides over the reference (`stride=`, `tiles_rect`'s shift-back for
  the last of a row), one full same-size run per window, the windows
  scored by their confident matches, the best `keep_score` share kept,
  their matches merged into the reference's whole-image cells and
  deduplicated (`src/search.c`; the `search` command, `Matcher.search()`
  in Python, two new symbols with the ABI unchanged). Measured on Iris
  Xe: a 320 x 320 chip in a 3738 x 2690 reference, 117 windows, 26 s
  with DISK, median shift exact, 82 % of the matches within 1.5 cells.
  Two bugs found on the way, both fixed: `fill_tile()` ignored `x0` for
  the pixels, so **every multi-column tile run since 21 December
  matched the image's left strip**, and `tiles_run()` shifted only the A
  side into region pixels, so a multi-tile run reported the **B side in
  tile-local cells** (a 3 x 3-tile run whose shift was (-60, -40)
  reported (-572, -552) before, exact after). Rebuild any installed
  package older than 23 December; see TODO P13.

## Build

    cmake -B build && cmake --build build

Dependencies: OpenCL, libcurl, OpenMP. For the checks: numpy, torch and
opencv in a test-only virtualenv (the addon's `venv_ref` works), never
needed at run time:

    ./build/ops_check <dir> && python3 tests/ops_compare.py <dir>
    ./build/robust_check && python3 tests/robust_compare.py
    ./build/weights_check
    ./build/pth_check tests/golden/pth   # fixtures checked in; tests/pth_make.py
                                         # writes them again where torch exists
    ./build/tiles_check && ./build/sample_check
    ./build/sample_check --dump-kde <in> <out> &&
        python3 tests/sample_compare.py <in> <out>
    ./build/golden_check                 # the real-imagery search golden: NOT RUN
                                         # (exit 2) without its pair, which stays
                                         # out of git; see tests/pairs/build_real_pair.py
                                         # and doc/pairs.md

`ops_check` takes `[device [platform [profile [precision]]]]` (P3);
`MATCHCL_PROFILE_KERNELS=1 ./build/ops_bench` benchmarks the kernel
variants on the real matcher shapes (mains power, see `doc/p3.md`).

The Python module's suite (needs the library built, numpy and pytest;
the device tests skip without a device or weights):

    cd python && python3 -m pytest tests -q

## Use

The command (from the build folder, or installed):

    matchcl info                          # devices, profiles, weights
    matchcl match A B -o matches.npz      # the matches (JSON, NPZ, CSV)
    matchcl search A B -o matches.npz     # A found inside B (--stride)
    matchcl dense A B -m roma_v2ref       # the shift field, GeoTIFFs
    matchcl estimate A B --model affine   # + the fitted transform
    matchcl selftest                      # the golden tests

The C API (`doc/libmatchcl.3` has a full example):

```c
struct matchcl_ctx_options co;
matchcl_ctx_options_default(&co);
struct matchcl_ctx *ctx = matchcl_ctx_create(&co, err, sizeof(err));
matchcl_matcher *m = NULL;
matchcl_matcher_load(ctx, MATCHCL_ROMA_V2REF, NULL, &m, err, sizeof(err));
/* matchcl_image_from_array(a, MATCHCL_U8, ...), ... for b, then: */
struct matchcl_matches *matches = NULL;
matchcl_match(m, &ia, &ib, NULL, &matches, err, sizeof(err));
struct matchcl_estimate *est = NULL;
matchcl_estimate_matches(matches, NULL, &est, err, sizeof(err));
/* est->ok, est->ninliers, est->residual, matchcl_model_apply(...) */
matchcl_write_json(matches, "matches.json", err, sizeof(err));
```

The Python module (`python/matchcl.py`, ctypes over the same API; the
library is found with `find_library("matchcl")` or `$MATCHCL_LIBRARY`):

```python
import matchcl

with matchcl.Context() as ctx:
    matcher = ctx.load("roma_v2ref")
    with matcher.match(a, b, window=64) as matches:   # numpy images
        est = matchcl.estimate(matches, model="affine",
                               method="superansac", threshold=3.0)
        print(est.ninliers, est.rmse, est.plausible(128, 128))
```

## Licence

Unlicense (`LICENSE`); the upstream notices of the translated code are
in `NOTICE`.