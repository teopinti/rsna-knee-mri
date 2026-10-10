"""Tests for train.degrade_input, the resolution diagnostic: it removes fine detail and nothing else.

Usage:
    python tests/test_degrade.py
"""
from __future__ import annotations

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
import train as T        # noqa: E402


def _hf_share(x):
    """Share of spectral energy above half the Nyquist frequency, per image, averaged."""
    f = torch.fft.fftshift(torch.fft.fft2(x.float() - x.float().mean((-2, -1), keepdim=True)), dim=(-2, -1))
    e = f.abs() ** 2
    h, w = x.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h) - h // 2, torch.arange(w) - w // 2, indexing="ij")
    r = torch.sqrt((yy / (h / 2)) ** 2 + (xx / (w / 2)) ** 2)
    return float((e[..., r > 0.5].sum((-1)) / e.sum((-2, -1))).mean())


def test_identity_at_or_below_the_cache_resolution():
    """degrade_input returns the input unchanged when off (0) or at or below the cache resolution."""
    x = torch.randn(3, 1, 320, 320)
    for mm in (0.0, 0.45, 0.3):
        assert torch.equal(T.degrade_input(x, mm), x), mm
    return "0, 0.45 and 0.3 mm return the input unchanged"


def test_blur_keeps_shape_and_level_and_removes_detail():
    """The blur keeps shape and mean, and removes more high-frequency energy at a coarser resolution."""
    g = torch.Generator().manual_seed(0)
    base = torch.nn.functional.interpolate(torch.randn(4, 3, 80, 80, generator=g), size=(320, 320),
                                           mode="bicubic", align_corners=False)
    x = base + 0.3 * torch.randn(4, 3, 320, 320, generator=g)       # smooth structure plus fine detail
    y06, y09 = T.degrade_input(x, 0.6), T.degrade_input(x, 0.9)
    assert y06.shape == x.shape and torch.isfinite(y06).all()
    assert abs(float(y06.mean() - x.mean())) < 0.01 * float(x.std())
    h0, h6, h9 = _hf_share(x), _hf_share(y06), _hf_share(y09)
    assert h9 < h6 < h0, (h0, h6, h9)
    return f"shape kept, mean kept; high-frequency share {h0:.3f} -> {h6:.3f} (0.6 mm) -> {h9:.3f} (0.9 mm)"


def test_flag_rejects_values_at_or_below_the_cache():
    """train.py refuses a --degrade-mm value at or below the cache resolution before it loads data."""
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(_HERE, "..", "src", "train.py"), "--degrade-mm", "0.4",
                        "--max-steps", "1"], capture_output=True, text=True)
    assert r.returncode != 0 and "--degrade-mm must be above" in r.stderr, r.stderr[-300:]
    return "--degrade-mm 0.4 refused before any data loads"


TESTS = [test_identity_at_or_below_the_cache_resolution, test_blur_keeps_shape_and_level_and_removes_detail,
         test_flag_rejects_values_at_or_below_the_cache]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            print(f"  PASS  {t.__name__:52s} {t()}")
        except AssertionError as e:
            failed += 1; print(f"  FAIL  {t.__name__:52s} {e}")
    print(f"\n{len(TESTS)-failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
