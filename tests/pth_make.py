#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""Fixtures for tests/pth_check.c: the four checkpoint formats the
library reads, with tensors of known values. Needs torch (the addon's
venv_ref works), nothing else -- the safetensors file is written by
hand, its format being a small JSON header plus the data:

    venv_ref/bin/python tests/pth_make.py <dir>
    build/pth_check <dir>

The tensors: w is 0..23 reshaped (4, 6); view is w[1:3, ::2], a strided
view exercising the storage offset and strides; b is 0.5..4.5.
"""

import json
import struct
import sys
from pathlib import Path

import torch


def main() -> None:
    d = Path(sys.argv[1])
    d.mkdir(parents=True, exist_ok=True)
    w = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    view = w[1:3, ::2]
    b = torch.arange(5, dtype=torch.float32) + 0.5

    # torch >= 1.6 zip format, under a state_dict wrapper.
    torch.save(
        {"state_dict": {"conv.weight": w, "conv.bias": b, "view": view}},
        d / "zipfile.pth",
    )
    # legacy format (torch < 1.6), a plain dict.
    torch.save(
        {"conv.weight": w, "conv.bias": b, "view": view},
        d / "legacy.pth",
        _use_new_zipfile_serialization=False,
    )
    # a PyTorch Lightning checkpoint, with prefixed names.
    torch.save(
        {
            "epoch": 3,
            "global_step": 30,
            "state_dict": {
                "matcher.model.conv.weight": w,
                "matcher.model.conv.bias": b,
            },
        },
        d / "ckpt.ckpt",
    )
    # safetensors: contiguous tensors only (the format stores no
    # strides), so no view here.
    hdr, off, blobs = {}, 0, []
    for name, t in (("conv.weight", w), ("conv.bias", b)):
        raw = t.contiguous().view(-1).numpy().tobytes()
        hdr[name] = {
            "dtype": "F32",
            "shape": list(t.shape),
            "data_offsets": [off, off + len(raw)],
        }
        off += len(raw)
        blobs.append(raw)
    hb = json.dumps(hdr).encode()
    (d / "model.safetensors").write_bytes(
        struct.pack("<Q", len(hb)) + hb + b"".join(blobs)
    )
    print("fixtures written to", d)


if __name__ == "__main__":
    main()