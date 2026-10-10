"""Tests for the burden sweep in scripts/scorecard.py, on synthetic scores. No cache and no model.

Usage:
    python tests/test_scorecard.py

The sweep subtracts b times the model's common factor (the burden) from every column and rescores.
If any of these three properties fails, the sweep prints plausible but wrong numbers: at b=0 it
equals the scorecard's own per-column AUC, twelve identical columns show no residual and no gain,
and a column that leans on the shared factor more than its label needs is found.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.stats import rankdata

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))
import scoring as S          # noqa: E402
import scorecard as C        # noqa: E402

F = list(S.FINDINGS)


def _two_folds(n):
    return np.repeat([0, 1], n // 2)


def test_b0_is_the_cards_own_auc():
    """At b=0 the sweep reproduces scoring.score, per column and macro."""
    rng = np.random.default_rng(1)
    n = 400
    P = rng.normal(size=(n, 12))
    Yb = (P + rng.normal(size=(n, 12)) > 0).astype(int)
    fold = _two_folds(n)
    bs = C.burden_sweep(Yb, P, fold, F)
    ref = S.score(Yb, P, fold, columns=F)["per_column"]
    for f in F:
        assert abs(bs["columns"][f]["auc"] - ref[f]) < 1e-12, (f, bs["columns"][f]["auc"], ref[f])
    assert abs(bs["macro"][0] - S.score(Yb, P, fold, columns=F)["macro"]) < 1e-12
    return "b=0 reproduces scoring.score per column and macro"


def test_identical_columns_have_no_residual():
    """Twelve identical columns give a residual AUC of 0.5, best b 0 and gain 0."""
    rng = np.random.default_rng(2)
    n = 400
    shared = rng.normal(size=n)
    P = np.repeat(shared[:, None], 12, axis=1)                     # every column is the shared factor
    Yb = (shared[:, None] + rng.normal(size=(n, 12)) > 0).astype(int)
    fold = _two_folds(n)
    bs = C.burden_sweep(Yb, P, fold, F)
    for f in F:
        c = bs["columns"][f]
        assert abs(c["residual"] - 0.5) < 1e-12, (f, c["residual"])   # rank - c is exactly 0
        assert c["best_b"] == 0.0 and c["gain"] == 0.0, (f, c)          # no b < 1 changes the order
    return "residual 0.5, best b 0, gain 0 on twelve identical columns"


def test_sweep_finds_the_column_that_leans_on_burden():
    """The sweep finds the one column whose score leans on the shared factor and leaves the others alone."""
    rng = np.random.default_rng(3)
    n = 600
    c = rng.normal(size=n)                                         # the shared factor
    P = c[:, None] + 0.3 * rng.normal(size=(n, 12))
    Yb = (c[:, None] + 0.5 * rng.normal(size=(n, 12)) > 0).astype(int)
    j = F.index("Synovitis")
    r = rng.normal(size=n)                                         # this column's own signal
    Yb[:, j] = (r + 0.3 * rng.normal(size=n) > 0).astype(int)      # its label ignores c
    P[:, j] = r + 3.0 * c                                          # its score leans on c
    fold = _two_folds(n)
    bs = C.burden_sweep(Yb, P, fold, F)
    s = bs["columns"][F[j]]
    assert s["best_b"] >= 0.5 and s["gain"] > 0.05, s
    assert abs(s["label_burden"] - 0.5) < 0.1, s                    # the other eleven cannot predict it
    others = [bs["columns"][f]["gain"] for f in F if f != F[j]]
    assert max(others) < 0.02, others                               # the other columns do not move
    return f"leaning column: best b {s['best_b']:.2f}, gain {s['gain']:+.3f}; others <= {max(others):+.3f}"


def test_ablate_unchanged_by_refactor():
    """ablate is bit-identical to the reference per-fold rank-mean loop."""
    rng = np.random.default_rng(4)
    n = 300
    P = rng.normal(size=(n, 12)); fold = np.repeat([0, 1, 2], n // 3)
    old = np.empty_like(P)                                         # reference: the original per-fold loop
    for f in np.unique(fold):
        m = fold == f
        R = rankdata(P[m], axis=0) / m.sum()
        old[m] = np.broadcast_to(R.mean(1, keepdims=True), R.shape)
    assert np.array_equal(C.ablate(P, fold), old)
    return "ablate is bit-identical to the loop it replaced"


TESTS = [test_b0_is_the_cards_own_auc, test_identical_columns_have_no_residual,
         test_sweep_finds_the_column_that_leans_on_burden, test_ablate_unchanged_by_refactor]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            print(f"  PASS  {t.__name__:48s} {t()}")
        except AssertionError as e:
            failed += 1; print(f"  FAIL  {t.__name__:48s} {e}")
    print(f"\n{len(TESTS)-failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
