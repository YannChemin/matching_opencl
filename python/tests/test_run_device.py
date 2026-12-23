# SPDX-License-Identifier: Unlicense
"""The runs with a device: a context, a DISK matcher over a synthetic
pair with a known shift, the Matches views, the estimate through a
Matches, the JSON and NPZ writers, and the progress callback. Skipped
when there is no device or no weights.
"""

import json

import numpy as np
import pytest

matchcl = pytest.importorskip("matchcl")


def _texture(rows, cols, seed=3):
    """A structured uint8 image: several frequencies plus noise, so a
    local feature matcher has something to hold on to."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:rows, 0:cols]
    a = (np.sin(x / 6.0) * np.cos(y / 4.0)
         + 0.6 * np.sin((x + y) / 9.0)
         + 0.4 * np.cos(x / 2.5 - y / 3.5)
         + 0.25 * rng.standard_normal((rows, cols)))
    a = (a - a.min()) / (a.max() - a.min())
    return (a * 255).astype(np.uint8)


@pytest.fixture(scope="session")
def ctx():
    try:
        c = matchcl.Context(metamonitor=False)
    except matchcl.Error as e:
        pytest.skip(f"no device: {e}")
    yield c
    c.close()


@pytest.fixture(scope="session")
def matcher(ctx):
    states = [w.state for w in matchcl.weights_status("disk")]
    if not all(s == "present" for s in states):
        pytest.skip("the disk weights are not all present")
    m = ctx.load("disk")
    yield m
    m.close()


@pytest.fixture(scope="session")
def pair():
    """A (rows, cols) uint8 image and the same shifted by five cells
    down: a feature at (x, Y) of a is at (x, Y - 5) of b."""
    a = _texture(261, 256)
    b = np.zeros_like(a)
    b[:-5] = a[5:]
    return a, b


def test_context_info(ctx):
    assert ctx.device_name
    assert ctx.platform_name
    assert isinstance(ctx.profile, int)
    assert isinstance(ctx.profile_reason, str)


def test_platform_option_matches_vendor():
    """The platform option matches a platform's name or its vendor,
    case-insensitively. The documented example "PoCL" is the vendor
    case: the PoCL platform names itself "Portable Computing
    Language", so name-only matching never resolved it (P8)."""
    if not any("portable" in plat.lower()
               for _, plat, _ in matchcl.list_devices()):
        pytest.skip("no PoCL platform on this machine")
    c = matchcl.Context(platform="pocL", device="cpu", metamonitor=False)
    try:
        assert "portable" in c.platform_name.lower()
    finally:
        c.close()


def test_matcher_info(matcher):
    name, dense, has_sd, cycle, multiple = matcher.info
    assert name == "disk"
    assert not dense and not has_sd and not cycle
    assert multiple >= 1


def test_match_estimate(pair, matcher):
    a, b = pair
    with matcher.match(a, b) as matches:
        assert matches.n > 50
        dx = matches.xb - matches.xa
        dy = matches.yb - matches.ya
        assert abs(float(np.median(dx))) < 0.5
        assert abs(float(np.median(dy)) + 5.0) < 0.5
        assert matches.cost is not None and matches.cost.shape == (matches.n,)
        assert matches.sd is None  # DISK gives no standard deviation
        assert matches.cycle is None

        est = matchcl.estimate(matches, model="affine", method="superansac",
                               threshold=3.0)
        assert est.ok
        assert est.ninliers > 0.5 * matches.n
        assert est.rmse < 1.0
        X, Y = est.apply(100.0, 100.0)
        assert abs(X - 100.0) < 0.5 and abs(Y - 95.0) < 0.5
        assert est.plausible(128.0, 130.0)


def test_writers(pair, matcher, tmp_path):
    a, b = pair
    with matcher.match(a, b) as matches:
        jpath = tmp_path / "matches.json"
        npath = tmp_path / "matches.npz"
        matcher.write_json(matches, str(jpath))
        matcher.write_npz(matches, str(npath))
        data = json.load(open(jpath))
        assert data["n"] == matches.n
        assert set(data) >= {"n", "x1", "y1", "x2", "y2", "cost"}
        z = np.load(npath)
        assert z["x1"].shape == (matches.n,)
        np.testing.assert_allclose(z["x1"], matches.xa, rtol=1e-6)


def test_dense_needs_the_roma_family(matcher, pair):
    a, b = pair
    with pytest.raises(matchcl.Error) as ei:
        matcher.dense(a, b)
    assert ei.value.code == matchcl.EINVAL


def test_search_finds_a_chip(ctx):
    """A chip of a bigger image, found by a search. The merged matches
    are in the reference's whole-image cells, so their shift is the
    chip's place in it. The matcher is loaded for the occasion: the
    window is the query's size, and a matcher keeps the geometry of its
    first run (the session's matcher is already fixed at the pair's)."""
    states = [w.state for w in matchcl.weights_status("disk")]
    if not all(s == "present" for s in states):
        pytest.skip("the disk weights are not all present")
    b = _texture(320, 320, seed=11)
    ox, oy = 30, 40
    q = b[oy:oy + 240, ox:ox + 240]  # a strided view: the module copies it
    m = ctx.load("disk")
    try:
        # The default stride steps by the window's own size: four
        # windows here, the last of a row shifted back to the edge, so
        # they overlap and the merge has duplicates to merge.
        with m.search(q, b) as found:
            assert found.n > 20
            dx = found.xb - found.xa
            dy = found.yb - found.ya
            near = (np.abs(dx - ox) <= 1.5) & (np.abs(dy - oy) <= 1.5)
            assert abs(float(np.median(dx)) - ox) <= 1.5
            assert abs(float(np.median(dy)) - oy) <= 1.5
            assert float(near.mean()) >= 0.6, found.n
            # A finer stride covers the same place with more windows.
            with m.search(q, b, stride=32) as fine:
                assert fine.n > 20
                fdx = fine.xb - fine.xa
                fdy = fine.yb - fine.ya
                assert abs(float(np.median(fdx)) - ox) <= 1.5
                assert abs(float(np.median(fdy)) - oy) <= 1.5
    finally:
        m.close()


def test_search_needs_a_query_no_larger_than_the_reference(matcher, pair):
    a, b = pair
    with pytest.raises(matchcl.Error) as ei:
        matcher.search(b, a[:10])
    assert ei.value.code == matchcl.EINVAL
    assert "no larger" in str(ei.value)


def test_valid_mask(pair, matcher):
    a, b = pair
    valid = np.ones(a.shape, dtype=np.uint8)
    valid[:40] = 0  # the top band has no data
    with matcher.match(a, b, valid=valid) as matches:
        assert matches.n > 0
        in_band = float((matches.ya < 40).mean())
        assert in_band < 0.05


def test_progress_callback():
    seen = []
    try:
        c = matchcl.Context(metamonitor=False,
                            progress=lambda f, s: seen.append((f, s)))
    except matchcl.Error as e:
        pytest.skip(f"no device: {e}")
    with c:
        states = [w.state for w in matchcl.weights_status("disk")]
        if not all(s == "present" for s in states):
            pytest.skip("the disk weights are not all present")
        m = c.load("disk")
        a = _texture(261, 256)
        b = np.zeros_like(a)
        b[:-5] = a[5:]
        with m.match(a, b):
            pass
        m.close()
    assert seen, "no progress reported"
    fractions = [f for f, _ in seen]
    assert all(0.0 <= f <= 1.0 for f in fractions)
    # One rising fraction over the whole call: each long call (the
    # context build, the matcher load, the match) reports its own 0..1,
    # so the sequence drops to 0 at a call boundary and never goes
    # backward inside a call.
    calls = [[fractions[0]]]
    for f in fractions[1:]:
        if f < calls[-1][-1]:
            calls.append([f])
        else:
            calls[-1].append(f)
    assert all(cs == sorted(cs) for cs in calls)
    assert len(calls) >= 2, fractions  # at least the load and the match
    assert fractions[-1] == 1.0 and seen[-1][1] == "done"