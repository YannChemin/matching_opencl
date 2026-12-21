# SPDX-License-Identifier: Unlicense
"""The pytest path and the golden folder: the module under python/, the
goldens under tests/golden/, and MATCHCL_LIBRARY pointed at the build
folder when it is not set already."""

import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
GOLDEN = REPO / "tests" / "golden"

if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

if "MATCHCL_LIBRARY" not in os.environ:
    for cand in (REPO / "build" / "libmatchcl.so.0",
                 REPO / "build" / "libmatchcl.dylib"):
        if cand.exists():
            os.environ["MATCHCL_LIBRARY"] = str(cand)
            break


@pytest.fixture(scope="session")
def golden():
    """The golden folder (tests/golden)."""
    return GOLDEN