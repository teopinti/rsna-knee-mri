"""Tests for scripts/build_labels_oof.py: the rules that blend base targets with out-of-fold (OOF) probabilities.

Usage:
    python tests/test_build_labels_oof.py

Runs as a plain script (no pytest). The checks run at import time on hand-built cells, one cell per band.
"""
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "scripts"))
from build_labels_oof import CONF_HI, CONF_LO, GAP_HI, GAP_LO, blend  # noqa: E402

assert (CONF_LO, CONF_HI, GAP_LO, GAP_HI) == (0.2, 0.8, 0.3, 0.8), "the cells below assume these band values"

# (base target, OOF value, which band the cell is in)
CELLS = [
    (0.95, 0.10, "confident report, model confident against it: gap 0.85 -> coin flip, mean"),
    (0.05, 0.90, "confident negative, model confident positive: gap 0.85 -> coin flip, mean"),
    (0.50, 0.10, "mild effusion at 0.5, model 0.10: gap 0.40 -> replaced"),
    (0.68, 0.15, "hedged positive, model 0.15: gap 0.53 -> replaced"),
    (0.35, 0.90, "mild OA at 0.35, model 0.90: gap 0.55 -> replaced"),
    (0.95, 0.19, "gap 0.76, model 0.19: replaced (just inside both bands)"),
    (0.95, 0.15, "gap 0.80 exactly: NOT replaced (gap must be < 0.8)"),
    (0.45, 0.15, "gap 0.30 exactly: NOT replaced (gap must be > 0.3)"),
    (0.70, 0.25, "gap 0.45 but model 0.25 is not confident: mean"),
    (0.20, 0.80, "gap 0.60, model 0.80 is not > 0.8: mean"),
    (0.10, 0.05, "agreeing cells: mean"),
    (0.90, 0.95, "agreeing cells: mean"),
]
base = np.array([c[0] for c in CELLS]); oof = np.array([c[1] for c in CELLS])
expect_replaced = np.array([False, False, True, True, True, True, False, False, False, False, False, False])
expect_coin = np.array([True, True, False, False, False, False, True, False, False, False, False, False])

new, rep, coin = blend(base, oof, 0.5, "confident")
for i, (b, o, why) in enumerate(CELLS):
    assert rep[i] == expect_replaced[i], f"cell {i} ({why}): replaced={rep[i]}"
    assert coin[i] == expect_coin[i], f"cell {i} ({why}): coin_flip={coin[i]}"
    want = o if expect_replaced[i] else 0.5 * (b + o)
    assert abs(new[i] - want) < 1e-12, f"cell {i} ({why}): got {new[i]}, want {want}"
assert not (rep & coin).any()

# the mean rule is the alpha blend everywhere, with no masks, for any alpha
for alpha in (0.5, 0.8, 1.0):
    m, r, c = blend(base, oof, alpha, "mean")
    assert np.allclose(m, (1 - alpha) * base + alpha * oof) and not r.any() and not c.any()
# alpha still governs the non-replaced cells under the confident rule
m8, r8, _ = blend(base, oof, 0.8, "confident")
assert np.array_equal(r8, rep) and np.allclose(m8[~rep], 0.2 * base[~rep] + 0.8 * oof[~rep]) and np.allclose(m8[rep], oof[rep])
# the output is clipped to [0, 1]
m, _, _ = blend(np.array([1.0]), np.array([1.2]), 0.5, "mean")
assert m[0] == 1.0
# 2-D input keeps its shape
B = np.tile(base, (3, 1)); O = np.tile(oof, (3, 1))
n2, r2, c2 = blend(B, O, 0.5, "confident")
assert n2.shape == r2.shape == c2.shape == B.shape and np.array_equal(r2[1], rep)
print("test_build_labels_oof: ok")
