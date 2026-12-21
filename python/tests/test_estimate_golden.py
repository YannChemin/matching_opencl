# SPDX-License-Identifier: Unlicense
"""The estimate over the golden dumps, without a device: the addon's
points tables (tests/golden/addon_<pair>__<matcher>/points.csv, its
inlier column the addon's per-tile superansac fit over the pre-merge
points) and the synthetic pairs' known fields (points_<scenario>.csv
with x_true, y_true).

The addon's region fit is off by default (region_model=none), so the
goldens label the per-tile fit over the pre-merge points; a fit over
the merged table reproduces it where the inlier set is consistent (the
s2_ream matchers below, exactly) and differs on the borderline points
of the harder pairs -- hence the agreement rate rather than equality.
"""

import csv
import json

import numpy as np
import pytest

matchcl = pytest.importorskip("matchcl")

from conftest import GOLDEN


def _read_points(path):
    rows = list(csv.DictReader(open(path)))
    pts = np.array([[float(r["src_east"]), float(r["src_north"]),
                     float(r["ref_east"]), float(r["ref_north"])]
                    for r in rows])
    cost = np.array([float(r["dist"]) for r in rows], dtype=np.float32)
    inlier = np.array([r["inlier"] == "1" for r in rows])
    residual = np.array([float(r["residual"])
                         if r["residual"] not in ("", "NULL") else np.nan
                         for r in rows])
    return pts, cost, inlier, residual


def _golden_dirs(golden):
    out = []
    for d in sorted(golden.glob("addon_*__*")):
        pts_csv, meta = d / "points.csv", d / "meta.json"
        if not (pts_csv.exists() and meta.exists()):
            continue
        if not any(line.strip() for line in open(pts_csv).readlines()[1:]):
            continue  # an empty table (the addon found nothing)
        out.append(pytest.param(d, id=d.name))
    return out


@pytest.mark.parametrize("d", _golden_dirs(GOLDEN))
def test_estimate_golden_points(d):
    meta = json.load(open(d / "meta.json"))
    cell = float(meta["region"]["nsres"])
    pts, cost, inlier_gold, residual_gold = _read_points(d / "points.csv")
    est = matchcl.estimate(
        pts, model="affine", method="superansac", cost=cost,
        threshold=3 * cell, spacing=8 * cell, gc_radius=20 * cell)

    assert est.n == len(pts)
    assert est.inlier.shape == (len(pts),)
    agree = float((est.inlier == inlier_gold).mean())
    assert agree >= 0.7, (d.name, agree, est.ninliers, inlier_gold.sum())

    gold_rms = residual_gold[inlier_gold]
    gold_rms = float(np.sqrt(np.mean(gold_rms ** 2))) if len(gold_rms) \
        else float("nan")
    if inlier_gold.any():
        # The addon's per-tile fit kept points: ours must fit too, with
        # an error of the same order or smaller (the fits see slightly
        # different point sets -- the addon's ran before the merge --
        # so only the upper bound is compared).
        assert est.ok
        assert est.ninliers > 0
        assert np.isfinite(est.rmse)
        if np.isfinite(gold_rms) and gold_rms > 0:
            assert est.rmse < 3 * gold_rms


def _read_synthetic(path):
    rows = list(csv.DictReader(open(path)))
    pts = np.array([[float(r["xs"]), float(r["ys"]),
                     float(r["xr"]), float(r["yr"])] for r in rows])
    truth = np.array([[float(r["x_true"]), float(r["y_true"])]
                      for r in rows])
    return pts, truth


def _synthetic_err(est, pts, truth):
    X, Y = est.apply(pts[est.inlier, 0], pts[est.inlier, 1])
    return np.hypot(X - truth[est.inlier, 0], Y - truth[est.inlier, 1])


@pytest.mark.parametrize("scen,med,p90", [
    ("translation", 0.5, 1.0),
    ("affine", 0.5, 1.0),
    ("objects", 0.5, 1.0),
    ("radiometric", 0.5, 1.0),
    ("smooth", 1.5, 3.0),  # a smooth warp: an affine only follows it
])
def test_estimate_synthetic_known_field(golden, scen, med, p90):
    d = golden / "addon_synthetic__disk"
    pts, truth = _read_synthetic(d / f"points_{scen}.csv")
    est = matchcl.estimate(pts, model="affine", method="superansac",
                           threshold=3.0)
    assert est.ok
    assert est.ninliers > 0.6 * len(pts)
    err = _synthetic_err(est, pts, truth)
    assert float(np.median(err)) < med, scen
    assert float(np.percentile(err, 90)) < p90, scen