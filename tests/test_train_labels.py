"""Tests for train.apply_train_labels: a label file replaces the training studies' labels and nothing else.

Usage:
    python tests/test_train_labels.py
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
import train as T        # noqa: E402

COLS = ["Medial OA", "Effusion"]


def _labels(n=6):
    ids = [f"s{i}" for i in range(n)]
    return pd.DataFrame(np.full((n, 2), 0.9), index=pd.Index(ids, name="StudyInstanceUID"), columns=COLS)


def test_only_training_rows_change():
    """apply_train_labels changes only the training rows, and only in the column that differs."""
    lab = _labels()
    new = lab.copy(); new.loc[:, "Medial OA"] = 0.1                   # every row differs in the file
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "l.csv"); new.reset_index().to_csv(p, index=False)
        changed = T.apply_train_labels(lab, ["s0", "s2", "s4"], p)
    assert changed == {"Medial OA": 3}, changed
    assert (lab.loc[["s0", "s2", "s4"], "Medial OA"] == 0.1).all()
    assert (lab.loc[["s1", "s3", "s5"], "Medial OA"] == 0.9).all(), "a validation row changed"
    assert (lab["Effusion"] == 0.9).all()
    return "3 training rows replaced; validation rows and the other column untouched"


def test_refuses_mismatched_files():
    """A file with different columns or a missing training study is refused and leaves the labels unchanged."""
    lab = _labels()
    with tempfile.TemporaryDirectory() as d:
        wrong_cols = lab.rename(columns={"Effusion": "Synovitis"})
        p1 = os.path.join(d, "a.csv"); wrong_cols.reset_index().to_csv(p1, index=False)
        missing = lab.drop(index="s0")
        p2 = os.path.join(d, "b.csv"); missing.reset_index().to_csv(p2, index=False)
        for p in (p1, p2):
            before = lab.copy()
            try:
                T.apply_train_labels(lab, ["s0", "s1"], p)
            except ValueError:
                assert lab.equals(before), "a refused file still changed labels"
                continue
            raise AssertionError(f"accepted {p}")
    return "different columns and a missing training study both refused, labels untouched"


TESTS = [test_only_training_rows_change, test_refuses_mismatched_files]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            print(f"  PASS  {t.__name__:40s} {t()}")
        except AssertionError as e:
            failed += 1; print(f"  FAIL  {t.__name__:40s} {e}")
    print(f"\n{len(TESTS)-failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
