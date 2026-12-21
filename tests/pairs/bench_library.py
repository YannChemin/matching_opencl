#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""P8: bench the library end to end, against the addon's P0.1 goldens.

For every (matcher, precision, backend) cell this runs `matchcl estimate`
on one pair in a fresh process and times the whole run the way
tests/pairs/run_pair.py timed the addon module: the wall clock around
the subprocess, nothing else. The addon baseline is the `wall_s` of
tests/golden/addon_<pair>__<matcher>/meta.json -- same pair, same
matcher, same device class, mains power (the goldens' own `upower`
field says so).

    python3 tests/pairs/bench_library.py \
        --pair tests/golden/pairs/s2_ream \
        --outdir /tmp/opencode/p8_bench

writes results.jsonl (one JSON object per run), table.md (the markdown
matrix) and power.txt (the upower snapshots the run belongs to).

--backend takes "auto" (the default device choice) or "PROFILE[/PLATFORM]"
(e.g. "cpu/PoCL"); --precision and --matchers are lists; the matrix is
their product, --reps runs per cell (the median goes in the table).
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ALL_MATCHERS = ("roma", "roma_v2ref", "eloftr", "matchanything",
                "matchanything_roma", "disk")


def upower_snapshot():
    """The power state a timing belongs to (TODO: bench on mains)."""
    try:
        out = subprocess.run(["upower", "-d"], capture_output=True,
                             text=True, timeout=30).stdout
    except Exception:
        return None
    keep = []
    for line in out.splitlines():
        s = line.strip()
        if s.startswith(("Device:", "online:", "state:", "percentage",
                         "time to")):
            keep.append(s)
    return keep


def addon_wall(pair_name, matcher, goldens):
    m = Path(goldens) / f"addon_{pair_name}__{matcher}" / "meta.json"
    if not m.exists():
        return None
    try:
        return json.loads(m.read_text()).get("wall_s")
    except (OSError, ValueError):
        return None


def build_cmd(matchcl, matcher, precision, backend, query, reference):
    cmd = [str(matchcl), "-m", matcher]
    if precision != "fp32":
        cmd += ["--precision", precision]
    if backend != "auto":
        profile, _, platform = backend.partition("/")
        cmd += ["-d", "cpu" if profile == "cpu" else "auto",
                "-p", profile]
        if platform:
            cmd += ["--platform", platform]
    cmd += ["--json", "estimate", str(query), str(reference)]
    return cmd


def run_cell(args, pair, matcher, precision, backend, rep):
    pair_meta = json.loads((Path(pair) / "pair.json").read_text())
    query = Path(pair) / pair_meta["query"]
    reference = Path(pair) / pair_meta["reference"]
    cmd = build_cmd(args.matchcl, matcher, precision, backend, query,
                    reference)
    power = upower_snapshot()
    t0 = time.monotonic()
    status, wall, payload, errtail = "ok", None, None, ""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=args.timeout)
        wall = time.monotonic() - t0
        if p.returncode:
            status = f"exit {p.returncode}"
            errtail = p.stderr.strip().splitlines()[-1:] or [""]
        else:
            try:
                payload = json.loads(p.stdout)
            except ValueError:
                status = "bad json"
                errtail = [p.stdout.strip()[:200]]
    except subprocess.TimeoutExpired:
        wall = time.monotonic() - t0
        status = f"timeout {args.timeout}s"
    return {
        "pair": pair_meta["name"],
        "matcher": matcher,
        "precision": precision,
        "backend": backend,
        "rep": rep,
        "status": status,
        "wall_s": round(wall, 2) if wall is not None else None,
        "n": (payload or {}).get("n"),
        "inliers": (payload or {}).get("inliers"),
        "rmse": (payload or {}).get("rmse"),
        "plausible": (payload or {}).get("plausible"),
        "addon_wall_s": addon_wall(pair_meta["name"], matcher, args.goldens),
        "upower": power,
        "stderr_tail": errtail,
        "ran": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True, help="the pair folder (pair.json inside)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--matchcl", default=str(REPO / "build" / "matchcl"))
    ap.add_argument("--goldens", default=str(REPO / "tests" / "golden"))
    ap.add_argument("--matchers", nargs="+", default=list(ALL_MATCHERS))
    ap.add_argument("--precision", nargs="+", default=["fp32"])
    ap.add_argument("--backend", nargs="+", default=["auto"],
                    help='"auto" or "PROFILE[/PLATFORM]", e.g. cpu/PoCL')
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=600,
                    help="per-run seconds before the cell is a timeout")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "power.txt").write_text(
        "# upower before the bench\n" + "\n".join(upower_snapshot() or []) + "\n")

    jsonl = outdir / "results.jsonl"
    cells = [(m, p, b) for m in args.matchers for p in args.precision
             for b in args.backend]
    total = len(cells) * args.reps
    done = 0
    with jsonl.open("w") as fh:
        for matcher, precision, backend in cells:
            for rep in range(1, args.reps + 1):
                done += 1
                rec = run_cell(args, args.pair, matcher, precision, backend,
                               rep)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"[{done}/{total}] {matcher} {precision} {backend} "
                      f"rep{rep}: {rec['status']} {rec['wall_s']} s "
                      f"(n={rec['n']}, addon={rec['addon_wall_s']})",
                      flush=True)
    (outdir / "power.txt").open("a").write(
        "\n# upower after the bench\n" + "\n".join(upower_snapshot() or []) +
        "\n")

    # The table: medians over the reps, ratio to the addon baseline.
    recs = [json.loads(ln) for ln in jsonl.read_text().splitlines()]
    groups = {}
    for r in recs:
        groups.setdefault((r["backend"], r["precision"], r["matcher"]),
                          []).append(r)
    lines = ["| backend | precision | matcher | wall median (min..max) | "
             "addon | ratio | n | inliers | status |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(groups):
        rs = [r for r in groups[key] if r["wall_s"] is not None]
        backend, precision, matcher = key
        addon = groups[key][0]["addon_wall_s"]
        if not rs:
            lines.append(f"| {backend} | {precision} | {matcher} | — | "
                         f"{addon if addon else '—'} | — | — | — | "
                         f"{groups[key][0]['status']} |")
            continue
        med = statistics.median(r["wall_s"] for r in rs)
        lo, hi = min(r["wall_s"] for r in rs), max(r["wall_s"] for r in rs)
        ratio = f"{med / addon:.2f}" if addon else "—"
        verdict = ""
        if addon:
            verdict = " ok" if med <= addon * 1.0 else " SLOWER"
        lines.append(
            f"| {backend} | {precision} | {matcher} | {med:.2f} "
            f"({lo:.2f}..{hi:.2f}) | {addon if addon else '—'} | "
            f"{ratio}{verdict} | {rs[0]['n']} | {rs[0]['inliers']} | "
            f"{rs[0]['status']} |")
    (outdir / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())