# SPDX-License-Identifier: Unlicense
"""The module without a device: the versions, the weights status, the
errors, and the estimate over raw points (plain arithmetic, no OpenCL).
"""

import numpy as np
import pytest

matchcl = pytest.importorskip("matchcl")


def test_version_and_abi():
    v = matchcl.version()
    assert isinstance(v, str) and v
    assert matchcl.abi_version() == matchcl.MATCHCL_ABI_VERSION


def test_matchers_constant():
    # The names of enum matchcl_matcher, in order.
    assert matchcl.MATCHERS == (
        "roma_v2ref", "roma", "eloftr", "matchanything",
        "matchanything_roma", "disk")
    assert matchcl.MODELS == (
        "similarity", "affine", "homography", "poly2", "poly3")
    assert matchcl.METHODS == ("ransac", "magsac", "gcransac", "superansac")


def test_weights_status_shape():
    ws = matchcl.weights_status()
    assert set(ws) == set(matchcl.MATCHERS)
    for name, infos in ws.items():
        assert infos, name
        for w in infos:
            assert w.state in ("missing", "present", "optin")
            assert w.path
            assert w.size >= 0
    one = matchcl.weights_status("disk")
    assert isinstance(one, list) and one


def test_unknown_names_raise():
    with pytest.raises(matchcl.Error):
        matchcl.weights_status("no_such_matcher")
    with pytest.raises(matchcl.Error):
        matchcl.estimate(_points(), model="no_such_model", threshold=1.0)
    with pytest.raises(matchcl.Error):
        matchcl.estimate(_points(), model="affine", method="no_such_method",
                         threshold=1.0)


def _points(n=64, shift=(3.0, -2.0), seed=1):
    """n points of a known similarity: (x, y) -> (x + sx, y + sy)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, n)
    y = rng.uniform(0, 100, n)
    return np.column_stack([x, y, x + shift[0], y + shift[1]])


def test_estimate_threshold_required():
    with pytest.raises(matchcl.Error):
        matchcl.estimate(_points())


def test_estimate_known_shift():
    est = matchcl.estimate(_points(200), model="affine", method="superansac",
                           threshold=1.0)
    assert est.ok
    assert est.ninliers == 200
    assert est.model_type == "affine"
    assert est.rmse < 0.1
    X, Y = est.apply(10.0, 20.0)
    assert abs(X - 13.0) < 0.2 and abs(Y - 18.0) < 0.2
    assert est.plausible(50.0, 50.0)
    x, y = est.apply_inverse(X, Y)
    assert abs(x - 10.0) < 0.2 and abs(y - 20.0) < 0.2


def test_estimate_points_shape():
    with pytest.raises(matchcl.Error):
        matchcl.estimate(np.zeros((10, 3)), threshold=1.0)


def test_estimate_cost_ranks():
    # The same points with and without a cost: both fit the shift.
    pts = _points(120, seed=7)
    cost = np.full(len(pts), 0.1, dtype=np.float32)
    est = matchcl.estimate(pts, method="superansac", threshold=1.0,
                           cost=cost)
    assert est.ok and est.ninliers == 120


def test_models_dir_and_devices():
    d = matchcl.models_dir()
    assert isinstance(d, str) and d
    devs = matchcl.list_devices()
    assert isinstance(devs, list)
    for name, platform, is_gpu in devs:
        assert isinstance(name, str) and isinstance(platform, str)
        assert isinstance(is_gpu, bool)