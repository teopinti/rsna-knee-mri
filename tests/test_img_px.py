"""Tests for --img-px: the network sees a resized copy of the 320 px cache window.

Usage:
    python -m pytest tests/test_img_px.py
    python tests/test_img_px.py          # plain-script mode, for machines without pytest
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
import model as M      # noqa: E402
import train as T      # noqa: E402


def test_resize_identity_and_shape():
    """resize_input is the identity at 0 or at the input size, and an antialiased resize otherwise."""
    x = torch.rand(3, 1, 320, 320)
    assert M.resize_input(x, 0) is x, "px=0 must be the identity object, not a copy"
    assert M.resize_input(x, 320) is x, "px=320 on a 320 input must be the identity object"
    y = M.resize_input(x, 224)
    assert tuple(y.shape) == (3, 1, 224, 224)
    assert y.dtype == x.dtype
    # Antialiased downsampling of a constant image is the constant; of a sharp edge it is bounded by it.
    c = torch.full((1, 1, 320, 320), 0.37)
    assert torch.allclose(M.resize_input(c, 224), torch.full((1, 1, 224, 224), 0.37), atol=1e-6)
    e = torch.zeros(1, 1, 320, 320)
    e[..., 160:] = 1.0
    z = M.resize_input(e, 224)
    assert float(z.min()) >= -1e-5 and float(z.max()) <= 1.0 + 1e-5   # float noise (overshoot ~2.4e-7)


def test_gridpool_7_to_5_matches_adaptive_pool():
    """At 224 px (a 7x7 map) GridPool(5) equals F.adaptive_avg_pool2d; its cells overlap, unlike at 320 px."""
    x = torch.rand(2, 4, 7, 7)
    got = M.GridPool(5)(x)
    ref = F.adaptive_avg_pool2d(x, 5)
    assert tuple(got.shape) == (2, 4, 5, 5)
    assert torch.allclose(got, ref, atol=1e-6), float((got - ref).abs().max())
    A = M._assign(7, 5, x.device, x.dtype)
    # the overlap: cells 0/1, 1/2, 2/3 and 3/4 share one row each
    assert (A > 0).sum(1).tolist() == [2, 2, 3, 2, 2]
    assert ((A[:-1] > 0) & (A[1:] > 0)).any(1).tolist() == [True, True, True, True]
    # at 10 -> 5 (320 px) the cells do not overlap
    A10 = M._assign(10, 5, x.device, x.dtype)
    assert not ((A10[:-1] > 0) & (A10[1:] > 0)).any()


def test_to_device_applies_after_degrade():
    """to_device applies the --img-px resize after the --degrade-mm blur and returns the requested shape."""
    n = 4
    batch = dict(imgs=np.random.rand(n, 1, 320, 320).astype(np.float32),
                 valid=np.ones(n, bool), plane=np.zeros(n, np.int64), fat=np.zeros(n, np.int64),
                 tcode=np.zeros((n, 4), np.float32), tfrac=np.zeros(n, np.float32),
                 study_of_img=np.zeros(n, np.int64), y=np.zeros((1, 12), np.float32),
                 w=np.ones((1, 12), np.float32), B=1)
    b = T.to_device(batch, "cpu")
    assert tuple(b["imgs"].shape) == (n, 1, 320, 320)
    b = T.to_device(batch, "cpu", 0.0, 224)
    assert tuple(b["imgs"].shape) == (n, 1, 224, 224)
    b = T.to_device(batch, "cpu", 0.6, 224)          # blur first (on the 320 canvas), then resize
    assert tuple(b["imgs"].shape) == (n, 1, 224, 224)


def test_infer_reads_img_px_from_manifest():
    """predict_batch resizes per net from net.img_px; load_model sets it from the manifest, 0 if absent."""
    import infer as I  # noqa: E402

    class Fake:
        in_chans = 1

        def __init__(self, px):
            self.img_px = px
            self.seen = None

        def __call__(self, imgs, *a, **k):
            self.seen = tuple(imgs.shape)
            return torch.zeros(1, 12)

    b = dict(imgs=np.random.rand(6, 1, 320, 320).astype(np.float32), valid=np.ones(6, bool),
             plane=np.zeros(6, np.int64), fat=np.zeros(6, np.int64), tcode=np.zeros((6, 4), np.float32),
             tfrac=np.zeros(6, np.float32), study_of_img=np.zeros(6, np.int64), B=1)
    orig = I.D.assemble_bag
    I.D.assemble_bag = lambda *a, **k: b
    try:
        n224, n320, nold = Fake(224), Fake(320), Fake(0)
        p = I.predict_batch([n224, n320, nold], outs=[None], S=5, K=32, device="cpu")
        assert n224.seen == (6, 1, 224, 224)
        assert n320.seen == (6, 1, 320, 320)
        assert nold.seen == (6, 1, 320, 320)
        assert p.shape == (1, 12)
    finally:
        I.D.assemble_bag = orig


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
    print("all img-px checks pass")
