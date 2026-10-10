"""Tests that OOF files scored on different slice bags are never compared.

Usage:
    python tests/test_bag_scoring.py

A bag is the evaluation slice sampling (S, K and the grid phases). If a K=32 rescore is paired
with a K=16 control, the comparison credits the extra slices to the model and still prints a
plausible delta, so the mismatch must stop the run. compare_oof refuses such pairs, and
slice_sweep scores its control on the run's own bags.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))
import compare_oof as C  # noqa: E402


def _oof(path, **extra):
    np.savez(path, p=np.zeros((2, 12), np.float32), y=np.zeros((2, 12), np.float32),
             studies=np.array(["a", "b"]), findings=np.array([f"f{i}" for i in range(12)]), **extra)


def _run_dir(root, name, eval_K):
    d = os.path.join(root, name)
    os.makedirs(d)
    _oof(os.path.join(d, "oof.npz"))
    json.dump({"argv": {"eval_S": 5, "eval_K": eval_K}}, open(os.path.join(d, "manifest.json"), "w"))
    return d


def test_reads_bags_from_manifest_and_keys():
    """scoring_config reads the bags of oof.npz from the run manifest and of other files from their own keys."""
    with tempfile.TemporaryDirectory() as root:
        d = _run_dir(root, "run", 16)
        assert C.scoring_config(os.path.join(d, "oof.npz")) == (5, 16, (0.5,))
        _oof(os.path.join(d, "oof_k32.npz"), eval_S=5, eval_K=32, eval_phases=np.array([0.5]))
        assert C.scoring_config(os.path.join(d, "oof_k32.npz")) == (5, 32, (0.5,))
        # A file that is not oof.npz and carries no keys does not inherit the manifest's bags.
        _oof(os.path.join(d, "other.npz"))
        assert C.scoring_config(os.path.join(d, "other.npz")) is None
    return "oof.npz from its manifest, oof_k32.npz from its keys, an unlabelled file None"


def test_refuses_mixed_or_unknown_bags():
    """require_same_scoring accepts equal bags and refuses different or unknown bags."""
    with tempfile.TemporaryDirectory() as root:
        run, ctl = _run_dir(root, "run", 16), _run_dir(root, "ctl", 16)
        _oof(os.path.join(run, "oof_k32.npz"), eval_S=5, eval_K=32, eval_phases=np.array([0.5]))
        _oof(os.path.join(run, "other.npz"))
        assert C.require_same_scoring(os.path.join(run, "oof.npz"), os.path.join(ctl, "oof.npz")) == (5, 16, (0.5,))
        for a, b in ((os.path.join(run, "oof_k32.npz"), os.path.join(ctl, "oof.npz")),
                     (os.path.join(run, "other.npz"), os.path.join(ctl, "oof.npz"))):
            try:
                C.require_same_scoring(a, b)
            except SystemExit as e:
                assert "bags" in str(e), e
            else:
                raise AssertionError(f"{os.path.basename(a)} against a K=16 oof.npz was not refused")
    return "same bags pass; K=32 against K=16 and an unlabelled file both refused"


def test_the_sweep_control_is_the_runs_own_bag():
    """slice_sweep.control_arm picks the arm with the run's own validation bags and refuses a K that no arm has."""
    # The control arm must reproduce oof.npz, so it must use the run's own bags. A K=16 control on a run validated
    # at K=32 (the EfficientNetV2-S runs) cannot match, and the rescore then writes no oof_k32.npz.
    import slice_sweep as SW
    with tempfile.TemporaryDirectory() as root:
        assert SW.control_arm(_run_dir(root, "k16run", 16)) == "k16"
        assert SW.control_arm(_run_dir(root, "k32run", 32)) == "k32"
        bare = os.path.join(root, "bare"); os.makedirs(bare)
        assert SW.control_arm(bare) == "k16"                      # no manifest: the trainer's default
        try:
            SW.control_arm(_run_dir(root, "k24run", 24))
        except SystemExit as e:
            assert "K=24" in str(e), e
        else:
            raise AssertionError("a run validated at K=24 got a control arm")
    return "eval_K 16 -> k16, 32 -> k32, no manifest -> k16, 24 refused"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"{name}: {fn()}")
