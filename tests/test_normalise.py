"""Tests for src/normalise.py: the anchor-region guard, the slice sampler and the rigid-geometry path.

Usage:
    python tests/test_normalise.py

`_anchor_region` picks the pixels that the intensity anchors are computed over. If the region is
empty, `bag_to_tensor` does not raise: both quantiles return code 0, hi_a floors to lo_a + 1e-6 and
every pixel clips to CLIP_HI, so the model trains on white images. Training data never reaches this
branch (over all 24,384 series and three shifts the smallest content side is 156 px), so only the
hidden test set can, and these tests cover it.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import normalise as N


def test_degenerate_geometry_never_saturates():
    """bag_to_tensor gives a finite, non-saturated, non-constant image for degenerate geometries."""
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 65535, size=(4, N.STORE_SIDE, N.STORE_SIDE), dtype=np.uint16)
    sat_value = (N.CLIP_HI - N.NET_MEAN) / N.NET_STD
    cases = [(374, 374, 0.45, (0, 0)), (40, 40, 0.45, (27, 27)), (30, 30, 0.30, (27, -27)),
             (1, 1, 0.45, (0, 0)), (1, 1, 0.001, (0, 0)), (4000, 4000, 4.0, (-27, 27))]
    for rows, cols, mm, shift in cases:
        x = N.bag_to_tensor(codes, 0.0, 1000.0, rows, cols, mm, mm, shift)
        assert np.isfinite(x).all(), f"non-finite output at rows={rows} mm={mm}"
        sat = float((x >= sat_value - 1e-6).mean())
        assert sat < 1.0, f"uniformly saturated at rows={rows} mm={mm}: the empty-region guard is missing"
        assert x.std() > 1e-3, f"constant image at rows={rows} mm={mm}"
    return f"{len(cases)} degenerate geometries: all finite, none saturated"


def test_side_guard_not_area_guard():
    """_anchor_region guards on the minimum side, not the area, and its fallback keeps the pad exclusion."""
    # An area guard passes when both sides are negative (positive product) and then slices an empty array.
    import inspect
    src = inspect.getsource(N._anchor_region)
    assert "min(cy1 - cy0, cx1 - cx0)" in src, "the guard uses the area product, which two negative sides pass"
    assert "MIN_ANCHOR_SIDE" in src
    # the fallback must still exclude the pad, not use the raw window
    assert "content_bounds(rows, cols, mm_row, mm_col)" in src, \
        "fallback no longer uses the pad-excluding content rectangle"
    return "guards on min side; fallback keeps the pad exclusion"


def test_sampler_returns_sorted_unique_indices():
    """sample_slice_indices returns sorted, unique, in-range indices (the model reads bag position as z order)."""
    rng = np.random.default_rng(1)
    for n, K in ((30, 16), (11, 16), (320, 32), (13, 12)):
        for mode in N.SAMPLER_MODES:
            sel = N.sample_slice_indices(n, K, 0.5, mode, rng)
            assert sel.ndim == 1 and len(sel) == min(n, K), f"{mode} n={n} K={K}: {len(sel)}"
            assert np.all(np.diff(sel) > 0), f"{mode} returned unsorted or duplicated"
            assert sel.min() >= 0 and sel.max() < n
    return "grid and random both return sorted, unique, in-range indices"


def _codes(K=3, C=1, seed=2):
    """Smooth random codes, so cubic interpolation is exercised on realistic content."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 65535, size=(K * C, 47, 47)).astype(np.float32)
    import cv2
    up = np.stack([cv2.resize(b, (N.STORE_SIDE, N.STORE_SIDE), interpolation=cv2.INTER_CUBIC)
                   for b in base])
    return np.clip(up, 0, 65535).astype(np.uint16).reshape(K, C, N.STORE_SIDE, N.STORE_SIDE)


_GEO = dict(quant_lo=3.0, quant_hi=1200.0, rows=512, cols=512,
            mm_per_px_row=0.3125, mm_per_px_col=0.3125)


def test_geometry_identity_is_the_centre_window():
    """The identity geometry reproduces the fixed centre-window path bit for bit, for 1 and 3 channels and with gain."""
    for C in (1, 3):
        codes = _codes(C=C)
        for gain in (1.0, 1.1):
            ref = N.context_to_tensor(codes, gain=gain, **_GEO)
            got = N.context_to_tensor(codes, gain=gain, geometry=(0.0, 0.0, 1.0, 0.0), **_GEO)
            d = float(np.abs(got - ref).max())
            assert d == 0.0, f"C={C} gain={gain}: max |diff| {d:.3e}"
    return "identity == centre window, bit-exact, C=1 and C=3, with and without gain"


def test_geometry_integer_shift_and_quarter_turn():
    """An integer shift equals a slice of the normalised array, and a 90 degree turn equals np.rot90 of the window."""
    codes = _codes(K=2)
    ident = N.context_to_tensor(codes, geometry=(0.0, 0.0, 1.0, 0.0), **_GEO)
    # m: offset of the 320 px window in the stored array (27 px); T: output side
    m, T = N.MARGIN, N.TRAIN_SIDE
    ty, tx = 5, -7
    got = N.context_to_tensor(codes, geometry=(float(ty), float(tx), 1.0, 0.0), **_GEO)
    # u = p - 27 + t  =>  output[u] = stored[u + 27 - t]; compare on the overlap with the window
    exp = N.context_to_tensor(codes, **_GEO)            # stored[27:347, 27:347] normalised
    ov = exp[..., max(0, -ty):T - max(0, ty), max(0, -tx):T - max(0, tx)]
    gv = got[..., max(0, ty):T - max(0, -ty), max(0, tx):T - max(0, -tx)]
    assert np.array_equal(ov, gv), f"integer shift: max |diff| {np.abs(ov - gv).max():.3e}"
    rot = N.context_to_tensor(codes, geometry=(0.0, 0.0, 1.0, 90.0), **_GEO)
    # p_x = u_y + 27, p_y = 346 - u_x  =>  output[i, j] = window[319 - j, i] = rot90(window, -1)
    ref = np.rot90(ident, -1, axes=(-2, -1))
    d = float(np.abs(rot - ref).max())
    assert d < 1e-5, f"quarter turn: max |diff| {d:.3e}"
    return f"shift (5,-7) is an exact slice; 90 deg is rot90 (max |diff| {d:.1e})"


def test_geometry_moves_a_point_where_the_formula_says():
    """A bright blob at stored pixel p lands at u = s R (p - 186.5) + 159.5 + t."""
    import cv2
    yy, xx = np.mgrid[0:N.STORE_SIDE, 0:N.STORE_SIDE]
    for (ty, tx, s, th) in [(0, 0, 1.0, 0), (12.3, -20.7, 1.0, 0), (0, 0, 1.1, 0),
                            (0, 0, 0.9, 37.0), (-9.5, 14.2, 1.07, -10.0)]:
        px, py = 230.0, 150.0
        img = np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * 4.0 ** 2)).astype(np.float32)
        out = cv2.warpAffine(img, N.rigid_matrix(ty, tx, s, th), (N.TRAIN_SIDE, N.TRAIN_SIDE),
                             flags=N.GEOM_INTERP | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        oy, ox = np.mgrid[0:N.TRAIN_SIDE, 0:N.TRAIN_SIDE]
        w = np.clip(out, 0, None)
        cx, cy = float((w * ox).sum() / w.sum()), float((w * oy).sum() / w.sum())
        r = np.deg2rad(th)
        ex = s * (np.cos(r) * (px - 186.5) - np.sin(r) * (py - 186.5)) + 159.5 + tx
        ey = s * (np.sin(r) * (px - 186.5) + np.cos(r) * (py - 186.5)) + 159.5 + ty
        err = float(np.hypot(cx - ex, cy - ey))
        assert err < 0.1, f"t=({ty},{tx}) s={s} th={th}: blob at ({cx:.2f},{cy:.2f}), " \
                          f"formula ({ex:.2f},{ey:.2f})"
    return "blob centroid within 0.1 px of the forward formula for 5 transforms"


def test_geometry_border_is_background_and_draws_are_bounded():
    """Pixels outside the stored array read the pad value; draw_rigid stays in range and leaves the parent RNG alone."""
    codes = _codes(K=2)
    x = N.context_to_tensor(codes, geometry=(27.0, 27.0, 0.9, 10.0), **_GEO)
    bg = (np.float32(0.0) - np.float32(N.NET_MEAN)) / np.float32(N.NET_STD)   # float32, as the path does
    assert np.isfinite(x).all()
    assert x[..., 0, 0].max() == bg, "a corner outside the stored array is not the pad value"
    assert x.min() >= bg and x.max() <= np.float32((N.CLIP_HI - N.NET_MEAN) / N.NET_STD) + 1e-5
    rng = np.random.default_rng(3)
    assert N.draw_rigid(rng, 0.0, 0.0, 0.0) is None
    d = np.array([N.draw_rigid(rng, 27.0, 0.1, 10.0) for _ in range(4000)])
    assert np.abs(d[:, :2]).max() <= 27.0 and np.abs(d[:, 3]).max() <= 10.0
    assert d[:, 2].min() >= 0.9 and d[:, 2].max() <= 1.1
    assert np.abs(np.log(d[:, 2]).mean() - (np.log(0.9) + np.log(1.1)) / 2) < 0.005
    # the child generator the loader uses does not advance its parent
    a, b = np.random.default_rng(9), np.random.default_rng(9)
    N.draw_rigid(a.spawn(1)[0], 27.0, 0.1, 10.0)
    assert a.random() == b.random(), "spawning moved the parent stream"
    return "corners read the pad value; draws inside their ranges; spawn leaves the parent"


TESTS = [test_degenerate_geometry_never_saturates, test_side_guard_not_area_guard,
         test_sampler_returns_sorted_unique_indices, test_geometry_identity_is_the_centre_window,
         test_geometry_integer_shift_and_quarter_turn,
         test_geometry_moves_a_point_where_the_formula_says,
         test_geometry_border_is_background_and_draws_are_bounded]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            print(f"  PASS  {t.__name__:44s} {t()}")
        except AssertionError as e:
            failed += 1; print(f"  FAIL  {t.__name__:44s} {e}")
    print(f"\n{len(TESTS)-failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
