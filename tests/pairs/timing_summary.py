#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""P0 timing baseline: one row per golden run of
i.coregistration.opencl, from what the runs themselves logged.

Reads tests/golden/addon_<pair>__<matcher>/meta.json (the pair runs of
run_all.sh: wall clock, the module's stage timings parsed from its
timing line, tile count, upower state) and
tests/golden/addon_synthetic__<matcher>/synthetic.json (the scenarios
of eval_synthetic.py), and prints a Markdown table.

usage: timing_summary.py [output.md]
"""

import json
import re
import sys
from pathlib import Path

GOLD = Path(__file__).resolve().parent.parent / "golden"


def ac_online(meta):
    """Whether the mains supply was online in the logged upower state."""
    lines = meta.get("upower") or []
    for i, ln in enumerate(lines):
        if "line_power_ACAD" in ln:
            for nxt in lines[i + 1:i + 5]:
                m = re.search(r"online:\s+(\w+)", nxt)
                if m:
                    return m.group(1)
    return "?"


def pair_rows():
    rows = []
    for d in sorted(GOLD.glob("addon_*__*")):
        f = d / "meta.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        rows.append(
            f"| {m['pair']} | {m['matcher']} | {m.get('device_s', '?')} | "
            f"{m.get('match_s', '?')} | {m.get('tiles', '?')} | "
            f"{m.get('wall_s', '?')} | {m.get('n_points', '?')} | "
            f"{m.get('n_inliers', '?')} | {ac_online(m)} |"
        )
    return rows


def synthetic_rows():
    rows = []
    for d in sorted(GOLD.glob("addon_synthetic__*")):
        f = d / "synthetic.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        matcher = d.name.removeprefix("addon_synthetic__")
        for scen, r in m.get("scenarios", {}).items():
            rows.append(
                f"| {scen} | {matcher} | {r.get('device_s', '?')} | "
                f"{r.get('match_s', '?')} | {r.get('tiles', '?')} | "
                f"{r.get('wall_s', '?')} | {r.get('points', '?')} | "
                f"{r.get('median_err', '?')} | ? |"
            )
    return rows


def main():
    out = [
        "# P0 timing baseline",
        "",
        "The addon `i.coregistration.opencl` (installed binary of",
        "2026-12-02, addon commit 3832275) on the P0.1 pairs, one row per",
        "golden run: `device_s`/`match_s` the module's own stage timings,",
        "`tiles` the tile count, `wall_s` the whole module run, points and",
        "inliers from the points table, and whether the mains supply was",
        "online in the logged `upower` state (benchmarks on mains only,",
        "TODO Section 4). Library runs must not be slower on the same",
        "device and power state (TODO Section 6).",
        "",
        "## Pair runs (run_all.sh)",
        "",
        "| pair | matcher | device_s | match_s | tiles | wall_s | points | inliers | AC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows = pair_rows()
    out += rows if rows else ["| - | - | - | - | - | - | - | - | - |"]
    out += [
        "",
        "## Synthetic scenarios (run_synthetic_all.sh, eval_synthetic.py)",
        "",
        "The synthetic runs do not log `upower` per run; the driver logged",
        "the mains state once at campaign start (`tests/golden/run_log.txt`,",
        "AC online).",
        "",
        "| scenario | matcher | device_s | match_s | tiles | wall_s | points | median_err (cells) | AC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows = synthetic_rows()
    out += rows if rows else ["| - | - | - | - | - | - | - | - | - |"]
    text = "\n".join(out) + "\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)
        print(f"wrote {sys.argv[1]}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
