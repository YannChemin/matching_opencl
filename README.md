# matching_opencl — libmatchcl

A standalone image-matching library on OpenCL: the learned matchers of
the GRASS addon `i.coregistration.opencl` — RoMa, RoMa with RoMa v2's
refiners, Efficient LoFTR, MatchAnything, DISK + AdaLAM — and their
robust estimators (RANSAC, MAGSAC++, Graph-Cut RANSAC, SuperANSAC),
moved out of GRASS into a library with a C header, a command and a
Python module. No PyTorch, CUDA or Python at run time.

| Matcher | Kind | Network |
|---|---|---|
| `roma_v2ref` (default) | dense | RoMa (DINOv2 ViT-L/14 + VGG19-BN) down to 1/8, then RoMa v2's refiners |
| `roma` | dense | RoMa outdoor with its own refiners |
| `eloftr` | semi-dense | Efficient LoFTR |
| `matchanything` | semi-dense, cross-modal | Efficient LoFTR graph with MatchAnything's weights |
| `disk` | sparse | DISK keypoints + descriptors, matched and filtered by AdaLAM |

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
- P6..P12 to come — the full C API, CLI, Python module, packaging,
  geovision integration.

## Build

    cmake -B build && cmake --build build

Dependencies: OpenCL, libcurl, OpenMP. For the checks: numpy, torch and
opencv in a test-only virtualenv (the addon's `venv_ref` works), never
needed at run time:

    ./build/ops_check <dir> && python3 tests/ops_compare.py <dir>
    ./build/robust_check && python3 tests/robust_compare.py
    ./build/weights_check
    venv_ref/bin/python tests/pth_make.py <dir> && ./build/pth_check <dir>
    ./build/tiles_check && ./build/sample_check
    ./build/sample_check --dump-kde <in> <out> &&
        python3 tests/sample_compare.py <in> <out>

`ops_check` takes `[device [platform [profile [precision]]]]` (P3);
`MATCHCL_PROFILE_KERNELS=1 ./build/ops_bench` benchmarks the kernel
variants on the real matcher shapes (mains power, see `doc/p3.md`).

## Licence

Unlicense (`LICENSE`); the upstream notices of the translated code are
in `NOTICE`.