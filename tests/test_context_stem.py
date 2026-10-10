"""Tests for model.ContextStem, the split first layer of the 2.5D encoder.

Usage:
    python tests/test_context_stem.py

The stem splits conv1 into a centre-slice filter and a neighbour-slice filter. The tests check the
starting point, the merge back to one conv, the gradient to the neighbour weights and the optimiser
groups. They use synthetic inputs and pretrained=False, so they need no RadImageNet weights and no cache.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
import model as M        # noqa: E402
import train as T        # noqa: E402

SIDE = 160               # 5x5 feature map, enough for the grid pool


def _bag(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    imgs = torch.randn(n, 3, SIDE, SIDE, generator=g)
    return dict(imgs=imgs, valid=torch.ones(n, dtype=torch.bool), plane=torch.zeros(n, dtype=torch.long),
                fat=torch.zeros(n, dtype=torch.long), tcode=torch.rand(n, M.T_CODE_DIM, generator=g),
                study_of_img=torch.zeros(n, dtype=torch.long), B=1,
                tfrac=(torch.arange(n, dtype=torch.float32) + 0.5) / n)


def _logits(net, b, imgs=None):
    return net(b["imgs"] if imgs is None else imgs, b["valid"], b["plane"], b["fat"], b["tcode"],
               b["study_of_img"], b["B"], tfrac=b["tfrac"])


def _pair():
    """A centre-initialised split model and a 1-channel model with exactly the same weights."""
    torch.manual_seed(0)
    split = M.KneeMIL(backbone=M.RADIMAGENET_R50, pretrained=False, in_chans=3, ctx_init="centre").eval()
    single = M.KneeMIL(backbone=M.RADIMAGENET_R50, pretrained=False, in_chans=1).eval()
    sd = split.state_dict()
    sd["enc.conv1.weight"] = sd.pop("enc.conv1.centre.weight")
    sd.pop("enc.conv1.side.weight")
    single.load_state_dict(sd, strict=True)
    return split, single


def test_centre_init_is_the_single_slice_model():
    """With centre init, the split model gives the same logits as the 1-channel model."""
    split, single = _pair()
    stem = split.enc.conv1
    assert isinstance(stem, M.ContextStem) and float(stem.side.weight.abs().max()) == 0.0
    b = _bag()
    with torch.no_grad():
        a = _logits(split, b)
        c = _logits(single, b, b["imgs"][:, 1:2])
        d = float((a - c).abs().max())
    assert d <= 1e-5, f"split model differs from the single-slice model by {d:.2e}"
    return f"step-0 logits equal the single-slice model (max |diff| {d:.1e}); neighbour weights 0"


def test_merge_is_exact_after_the_side_weights_move():
    """from_state_dict merges trained split weights into one 3-channel conv1 with the same output."""
    split, _ = _pair()
    with torch.no_grad():
        split.enc.conv1.side.weight.normal_(0, 0.05)           # as if training had moved them
    sd = split.state_dict()
    merged = M.KneeMIL.from_state_dict(sd).eval()
    assert "enc.conv1.weight" in merged.state_dict() and "enc.conv1.centre.weight" not in merged.state_dict()
    assert int(merged.in_chans) == 3 and not isinstance(merged.enc.conv1, M.ContextStem)
    w = merged.enc.conv1.weight
    assert torch.equal(w[:, 1:2], sd["enc.conv1.centre.weight"])
    assert torch.equal(w[:, 0::2], sd["enc.conv1.side.weight"])
    b = _bag(seed=1)
    with torch.no_grad():
        d = float((_logits(split, b) - _logits(merged, b)).abs().max())
    assert d <= 1e-5, f"merged model differs from the split model by {d:.2e}"
    # the merge keeps the loader's slice order: channel 0 is z-1
    x = torch.zeros(1, 3, 32, 32); x[:, 0] = 1.0
    stem = split.enc.conv1
    conv = torch.nn.Conv2d(3, stem.side.out_channels, 7, 2, 3, bias=False)
    with torch.no_grad():
        conv.weight.copy_(w)
        assert torch.allclose(stem(x), conv(x), atol=1e-6)
    return f"from_state_dict merges to a plain 3-channel conv1; logits equal (max |diff| {d:.1e})"


def test_side_weights_receive_gradient_from_zero():
    """The zero-initialised neighbour weights receive a non-zero gradient."""
    split, _ = _pair()
    split.train()
    b = _bag(n=2, seed=2)
    _logits(split, b).sum().backward()
    g_side = split.enc.conv1.side.weight.grad
    g_centre = split.enc.conv1.centre.weight.grad
    assert g_side is not None and float(g_side.abs().max()) > 0, "neighbour weights got no gradient"
    assert g_centre is not None and float(g_centre.abs().max()) > 0
    return f"neighbour weight gradient max {float(g_side.abs().max()):.2e} at value 0"


def test_optimiser_groups_route_the_side_weights():
    """param_groups puts the neighbour weights alone in the 'context' group and the centre filter in 'encoder'."""
    split, _ = _pair()
    args = argparse.Namespace(wd_exempt_1d=False, lr=6e-4, lr_encoder=2e-5, lr_cell_bias=None,
                              lr_mixer=None, lr_ctx=6e-4, weight_decay=0.01)
    groups = T.param_groups(split, args)
    tags = {g["tag"]: g for g in groups}
    assert "context" in tags and tags["context"]["base_lr"] == 6e-4
    side = split.enc.conv1.side.weight
    assert len(tags["context"]["params"]) == 1 and tags["context"]["params"][0] is side
    assert any(p is split.enc.conv1.centre.weight for p in tags["encoder"]["params"])
    assert tags["encoder"]["base_lr"] == 2e-5
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == sum(1 for p in split.parameters() if p.requires_grad)
    return "neighbour weights alone in 'context' at --lr-ctx; centre filter in 'encoder'"


def test_refuses_what_it_cannot_split():
    """KneeMIL refuses configurations it cannot split; context_stats reads 0 and nan at step 0."""
    for kw in (dict(backbone=M.RADIMAGENET_R50, in_chans=1), dict(backbone="resnet18", in_chans=3),
               dict(backbone=M.RADIMAGENET_R50, in_chans=3, ctx_init="middle")):
        try:
            M.KneeMIL(pretrained=False, ctx_init=kw.pop("ctx_init", "centre"), **kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw}")
    stats = T.context_stats(_pair()[0].enc.conv1)
    assert stats[0] == "0.000000" and stats[4] == "nan", stats
    return "1-channel, resnet18 and unknown modes refused; step-0 log row reads 0 and nan"


TESTS = [test_centre_init_is_the_single_slice_model, test_merge_is_exact_after_the_side_weights_move,
         test_side_weights_receive_gradient_from_zero, test_optimiser_groups_route_the_side_weights,
         test_refuses_what_it_cannot_split]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            print(f"  PASS  {t.__name__:48s} {t()}")
        except AssertionError as e:
            failed += 1; print(f"  FAIL  {t.__name__:48s} {e}")
    print(f"\n{len(TESTS)-failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
