#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""Check the balancing KDE (sample.c, mc_sample_kde) against RoMa's
formula, in numpy.

Build the check program with CMake (``cmake -B build && cmake --build
build``), then:

    build/sample_check --dump-kde <in> <out>
    python3 tests/sample_compare.py <in> <out>

<in> holds, as little-endian binary: n (int32), down (int32), std
(float64), then n x 4 float32 coordinates (x1, y1, x2, y2); <out> n
float64 densities. The reference recomputes RoMa's kde() (romatch's
romatch/utils/kde.py, as RegressionMatcher.sample calls it): each axis
normalised to 0..1 over the point set, the Gaussian kernel
exp(-d2 / (2 std^2)) summed over the references taken every down-th
row, in float64. The largest difference, relative to the largest
density, must stay below 1e-9; prints one line and exits 1 on
failure. Not a pytest test: it needs numpy.
"""

import struct
import sys

import numpy as np


def main(in_path: str, out_path: str) -> int:
    with open(in_path, "rb") as fp:
        n, down = struct.unpack("<ii", fp.read(8))
        (std,) = struct.unpack("<d", fp.read(8))
        pts = np.frombuffer(fp.read(16 * n), dtype="<f4").reshape(n, 4)
    got = np.fromfile(out_path, dtype="<f8")
    if got.size != n:
        print(f"FAIL {out_path} holds {got.size} densities, expected {n}")
        return 1

    # RoMa's kde(): normalise each axis to 0..1 over the point set (our
    # translation of its [-1, 1] match coordinates to any units), the
    # Gaussian kernel, the references every down-th row; float64
    # throughout, as in the C.
    pts = pts.astype(np.float64)
    lo = pts.min(axis=0)
    span = pts.max(axis=0) - lo
    norm = (pts - lo) / np.where(span > 0, span, 1.0)
    refs = norm[::max(down, 1)]
    want = np.zeros(n)
    s2 = 2.0 * std * std
    for i0 in range(0, n, 512):  # chunked so big inputs stay in memory
        d2 = ((norm[i0 : i0 + 512, None, :] - refs[None, :, :]) ** 2).sum(
            axis=2
        )
        want[i0 : i0 + 512] = np.exp(-d2 / s2).sum(axis=1)

    scale = max(float(want.max()), 1e-300)
    err = float(np.abs(got - want).max()) / scale
    ok = err < 1e-9
    print(
        f"{'ok  ' if ok else 'FAIL'} kde: n={n} down={down} std={std}, "
        f"largest difference {err:.3e} of the largest density "
        f"({scale:.3g}) < 1e-9"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))