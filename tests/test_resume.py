"""Tests for the resume and checkpoint-retention helpers in src/train.py, without a model or the cache.

Usage:
    python tests/test_resume.py

The end-to-end check (stop a real run after an epoch, resume it and compare with an unbroken run)
needs the cache and a GPU, so it runs on the training machine, not here.
"""
from __future__ import annotations

import csv
import os
import sys
import tempfile

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
import train as T        # noqa: E402


def _full_ckpt(ep):
    return {"epoch": ep, "step": 10 * ep, "model": {}, "opt": {}, "scaler": {},
            "manifest": {"argv": {}}}


def test_checkpoints_newest_first():
    """checkpoints lists full checkpoints newest first, in numeric epoch order, and skips .tmp and weights files."""
    with tempfile.TemporaryDirectory() as d:
        for name in ("ckpt_e2.pt", "ckpt_e10.pt", "ckpt_e9.pt", "ckpt_e3.pt.tmp", "weights_e9.pt"):
            open(os.path.join(d, name), "w").close()
        eps = [e for e, _ in T.checkpoints(d)]
    # 10 above 9: numeric order, not string order. The .tmp and the stripped file are ignored.
    assert eps == [10, 9, 2], eps
    assert T.checkpoints("/nonexistent/run") == []
    return "numeric order; .tmp and weights files ignored"


def test_resume_point_skips_damaged_newest():
    """load_resume_point skips a damaged or stripped newest checkpoint and returns the newest full one."""
    with tempfile.TemporaryDirectory() as d:
        torch.save(_full_ckpt(0), os.path.join(d, "ckpt_e0.pt"))
        torch.save(_full_ckpt(1), os.path.join(d, "ckpt_e1.pt"))
        with open(os.path.join(d, "ckpt_e2.pt"), "wb") as fh:     # truncated write
            fh.write(b"\x80\x02not a checkpoint")
        ck = T.load_resume_point(d)
        assert ck is not None and ck["epoch"] == 1, ck
        torch.save({"model": {}}, os.path.join(d, "ckpt_e3.pt"))  # a stripped weights file
        assert T.load_resume_point(d)["epoch"] == 1
    with tempfile.TemporaryDirectory() as d:
        assert T.load_resume_point(d) is None
    return "damaged e2 and stripped e3 skipped, resumes from e1"


def test_argv_mismatch():
    """argv_mismatch ignores run-control flags, catches real changes and accepts a new flag at its default."""
    saved = {"lr": 6e-4, "epochs": 10, "workers": 8, "resume": False, "s_ladder": "", "img_budget": 160}
    same = dict(saved, workers=4, prefetch=2, resume=True, keep_ckpt="last")
    assert T.argv_mismatch(saved, same) == [], T.argv_mismatch(saved, same)
    changed = dict(saved, lr=2e-4, hold_frac=0.6)
    assert T.argv_mismatch(saved, changed) == ["hold_frac", "lr"], T.argv_mismatch(saved, changed)
    # A tuple saved as a JSON list is the same value.
    assert T.argv_mismatch({"x": [1, 2]}, {"x": (1, 2)}) == []
    # A flag added to train.py after the run started: at its default it is not a change, at any
    # other value it is. A flag that the saved run has is compared as usual, default or not.
    defaults = {"aug_scale": 0.0, "lr": 2e-4}
    assert T.argv_mismatch(saved, dict(saved, aug_scale=0.0), defaults) == []
    assert T.argv_mismatch(saved, dict(saved, aug_scale=0.1), defaults) == ["aug_scale"]
    assert T.argv_mismatch(saved, dict(saved, lr=2e-4), defaults) == ["lr"]
    return "free flags ignored; lr and a new flag caught; tuple == list; new flag at default ok"


def test_open_log_truncates_interrupted_epoch():
    """On resume, open_log drops the rows of an interrupted epoch and keeps the header; a fresh start overwrites."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "steps.csv")
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "epoch", "loss"])
            for step, ep in [(1, 0), (2, 0), (3, 1), (4, 1), (5, 2)]:      # epoch 2 was cut off
                w.writerow([step, ep, 0.5])
        fh, w = T.open_log(p, ["step", "epoch", "loss"], True, lambda r: int(r[1]) <= 1)
        w.writerow([5, 2, 0.4]); fh.close()
        rows = list(csv.reader(open(p)))
        assert rows[0] == ["step", "epoch", "loss"]
        assert [r[:2] for r in rows[1:]] == [["1", "0"], ["2", "0"], ["3", "1"], ["4", "1"], ["5", "2"]], rows
        assert rows[-1][2] == "0.4"
        # Fresh start overwrites, header once.
        fh, w = T.open_log(p, ["step", "epoch", "loss"], False, lambda r: True); fh.close()
        assert list(csv.reader(open(p))) == [["step", "epoch", "loss"]]
        # Resume with no file yet writes the header.
        q = os.path.join(d, "attention.csv")
        fh, w = T.open_log(q, ["epoch"], True, lambda r: True); fh.close()
        assert list(csv.reader(open(q))) == [["epoch"]]
        assert not any(f.endswith(".tmp") for f in os.listdir(d))
    return "cut-off epoch dropped, header kept, fresh and missing cases"


def test_atomic_save_leaves_no_tmp():
    """atomic_save and atomic_savez rename the file into place and leave no .tmp file."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ckpt_e0.pt")
        T.atomic_save({"a": torch.ones(3)}, p)
        T.atomic_savez(os.path.join(d, "oof.npz"), p=torch.ones(2).numpy())
        assert sorted(os.listdir(d)) == ["ckpt_e0.pt", "oof.npz"], os.listdir(d)
        assert torch.load(p)["a"].sum() == 3
    return "renamed into place, loads"


TESTS = [test_checkpoints_newest_first, test_resume_point_skips_damaged_newest,
         test_argv_mismatch, test_open_log_truncates_interrupted_epoch,
         test_atomic_save_leaves_no_tmp]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            print(f"  PASS  {t.__name__:44s} {t()}")
        except AssertionError as e:
            failed += 1; print(f"  FAIL  {t.__name__:44s} {e}")
    print(f"\n{len(TESTS)-failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
