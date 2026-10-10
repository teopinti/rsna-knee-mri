"""Tests for the EfficientNetV2-S support: input affine, checkpoint loading, the standard MIL head,
augmentation draws, drop path, BatchNorm averaging across processes and PreciseBN.

Usage:
    pytest tests/test_v2s.py
    python tests/test_v2s.py

All checks run on CPU with small inputs. The multi-process checks use gloo on 127.0.0.1.
"""
import argparse
import copy
import os
import socket
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import data as D          # noqa: E402
import model as M         # noqa: E402
import normalise as N     # noqa: E402
import train as T         # noqa: E402
import train_ddp as TD    # noqa: E402


def _bag(n=6, side=160, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(imgs=torch.randn(n, 1, side, side, generator=g),
                valid=torch.tensor([1, 1, 1, 0, 1, 1][:n], dtype=torch.bool),
                plane=torch.tensor([0, 1, 2, 0, 1, 2][:n]), fat=torch.tensor([0, 1, 0, 2, 1, 0][:n]),
                tcode=torch.randn(n, 16, generator=g), study=torch.tensor([0, 0, 0, 0, 1, 1][:n]))


def _run(net, b, B=2, **kw):
    return net(b["imgs"], b["valid"], b["plane"], b["fat"], b["tcode"], b["study"], B, **kw)


def _perturb(net, seed=3):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for k, v in net.state_dict().items():
            if v.is_floating_point() and not k.startswith("in_norm"):
                v.add_(0.01 * torch.randn(v.shape, generator=g))
                if k.endswith("running_var"):
                    v.clamp_(min=1e-3)
    return net


def test_v2s_gets_the_minus_one_one_input_affine():
    """EfficientNetV2-S models get the [-1, +1] input affine; a ResNet-18 model has none."""
    for net in (M.KneeMIL(backbone=M.V2S, pretrained=False), M.StandardMIL(pretrained=False)):
        assert torch.allclose(net.in_norm.affine, M.radimagenet_affine().affine)
    assert not hasattr(M.KneeMIL(backbone="resnet18.a1_in1k", pretrained=False), "in_norm")


def test_the_checkpoint_decides_the_input_affine():
    """from_state_dict takes the input affine from the checkpoint, not from the installed timm's pretrained_cfg."""
    # infer.py rebuilds the model with the serving machine's timm, whose version Kaggle does not pin. A timm that
    # reported another mean would otherwise build a model that the strict load refuses, and the submission would
    # fall back to the label prior.
    import timm
    real = timm.create_model

    def imagenet_mean(*a, **k):
        enc = real(*a, **k)
        enc.pretrained_cfg = dict(enc.pretrained_cfg, mean=(0.485, 0.456, 0.406))
        return enc
    for net in (M.KneeMIL(backbone=M.V2S, pretrained=False), M.StandardMIL(pretrained=False)):
        sd = net.state_dict()
        timm.create_model = imagenet_mean
        try:
            back = M.KneeMIL.from_state_dict(sd)
        finally:
            timm.create_model = real
        assert torch.equal(back.in_norm.affine, net.in_norm.affine)
        sd.pop("in_norm.affine")
        back = M.KneeMIL.from_state_dict(sd)
        path = back.__dict__.get("_tok") or back.__dict__.get("_path")
        assert not hasattr(back, "in_norm") and path.in_norm is None


def test_stripped_names_keep_precise_bn_apart():
    """strip_checkpoint names its output after the source file, so a checkpoint and its PreciseBN twin never collide."""
    # ckpt_e14.pt and ckpt_e14_pbn.pt hold the same epoch; a name from the epoch alone lets the second strip
    # overwrite the first without an error.
    sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
    import strip_checkpoint as SC
    sd = M.KneeMIL(backbone="resnet18.a1_in1k", pretrained=False).state_dict()
    with tempfile.TemporaryDirectory() as d:
        outs = []
        for name in ("ckpt_e14.pt", "ckpt_e14_pbn.pt"):
            torch.save({"epoch": 14, "step": 1, "model": sd, "manifest": {}}, os.path.join(d, name))
            outs.append(os.path.basename(SC.strip(os.path.join(d, name))))
        assert outs == ["weights_e14.pt", "weights_e14_pbn.pt"] and sorted(os.listdir(d))[-2:] == outs


def test_both_heads_round_trip_through_the_loader():
    """KneeMIL.from_state_dict rebuilds both head types with the same class and identical outputs."""
    b = _bag()
    for net in (M.KneeMIL(backbone=M.V2S, pretrained=False, cell_bias=True),
                M.StandardMIL(pretrained=False, head_bias=torch.linspace(-2, 0, 12))):
        net = _perturb(net).eval()
        back = M.KneeMIL.from_state_dict(net.state_dict()).eval()
        assert type(back) is type(net)
        with torch.no_grad():
            assert torch.equal(_run(net, b), _run(back, b))


def test_channels_last_changes_the_layout_not_the_outputs():
    """--channels-last stores conv weights channels-last and gives the same outputs as the plain reloaded model."""
    ap = TD.build_parser()
    b = _bag()
    for head in ("standard", "kneemil"):
        args = ap.parse_args(["--head", head, "--backbone", M.V2S, "--no-pretrained", "--channels-last"])
        torch.manual_seed(0)
        net = _perturb(T.build_net(args, None)).eval()
        conv3x3 = [n for n, m in net.enc.named_modules()
                   if isinstance(m, torch.nn.Conv2d) and m.in_channels > 1 and m.kernel_size[0] > 1][0]
        w = net.enc.get_submodule(conv3x3).weight
        assert w.is_contiguous(memory_format=torch.channels_last) and not w.is_contiguous()
        plain = M.KneeMIL.from_state_dict(net.state_dict()).eval()
        assert plain.enc.get_submodule(conv3x3).weight.is_contiguous()
        with torch.no_grad():
            for got, want in ((net.enc(b["imgs"]), plain.enc(b["imgs"])), (_run(net, b), _run(plain, b))):
                assert (got - want).abs().max() <= 1e-4 * want.abs().max()


def test_standard_head_studies_padding_and_empty_study():
    """StandardMIL keeps studies independent, ignores padding, gives an empty study its bias and rejects attn_out."""
    net = _perturb(M.StandardMIL(pretrained=False, head_bias=torch.linspace(-2, 0, 12))).eval()
    b = _bag()
    with torch.no_grad():
        base = _run(net, b)
        other = dict(b, imgs=b["imgs"].clone())
        other["imgs"][4:] += 1.0                                   # study 1 changes
        assert torch.equal(_run(net, other)[0], base[0])
        pad = dict(b, imgs=b["imgs"].clone())
        pad["imgs"][3] += 5.0                                      # a padding row changes
        assert torch.equal(_run(net, pad), base)
        empty = dict(b, valid=torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.bool))
        assert torch.equal(_run(net, empty)[1], net.fc.bias.detach())
        logits, dev = _run(net, b, return_attn=True)
        assert dev == 0.0 and torch.equal(logits, base)
    try:
        _run(net, b, attn_out=[])
        raise AssertionError("attn_out accepted")
    except ValueError:
        pass


def test_standard_head_starts_at_the_prior():
    """A new StandardMIL outputs its head bias (the prior logits) to within 0.05."""
    bias = torch.linspace(-2, 0, 12)
    net = M.StandardMIL(pretrained=False, head_bias=bias).eval()
    with torch.no_grad():
        assert float((_run(net, _bag()) - bias).abs().max()) < 0.05


def test_standard_head_gradients_reach_the_encoder():
    """StandardMIL gives finite, non-zero gradients to the encoder stem, slice projection, transformer, head and GeM."""
    net = M.StandardMIL(pretrained=False, head_bias=torch.zeros(12)).train()
    b = _bag(side=128)
    _run(net, b).sum().backward()
    for name in ("enc.conv_stem.weight", "slice_proj.weight", "blocks.0.qkv.weight", "fc.weight", "gem.p"):
        g = dict(net.named_parameters())[name].grad
        assert g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0, name


class _FakeData:
    """The parts of KneeData that load_study reads: one study "s" with n_series series."""

    def __init__(self, n_series=5):
        self.idx = pd.DataFrame(dict(shard=0, part=0, offset=0, n_written=30, quant_lo=0.0, quant_hi=1.0,
                                     Rows=320, Columns=320, src_mm_per_px_row=0.45, src_mm_per_px_col=0.45,
                                     side="L", plane="sagittal", anatomical_plane="sagittal",
                                     fat_suppression=0), index=range(n_series))
        self.by_study, self._side = {"s": self.idx}, {"s": "L"}
        self.labels = pd.DataFrame([np.zeros(12)], index=["s"])
        self.mask = self.labels.copy()

    def _part(self, shard, part):
        return None


def _draws(seeds, **kw):
    """Run load_study once per seed; return the (phase, gain, geometry, bc) of every train_path call."""
    rec, real_tp, real_cs = [], D.N.train_path, D.choose_series

    def tp(*a, K, phase, gain, geometry=None, bc=None, **k):
        rec.append((phase, gain, geometry, bc))
        return np.zeros((K, 1, 4, 4), np.float32), np.arange(K)
    D.N.train_path, D.choose_series = tp, (lambda rows, S: list(rows.index[:S]))
    try:
        fake = _FakeData()
        for s in seeds:
            D.KneeData.load_study(fake, "s", 5, 4, "grid", np.random.default_rng(s), True,
                                  geom=(27.0, 0.1, 20.0), **kw)
    finally:
        D.N.train_path, D.choose_series = real_tp, real_cs
    return rec


def test_augmentation_defaults_and_independent_streams():
    """The default flags keep the original draws; geometry and brightness/contrast use their own random streams."""
    seeds = range(200)
    base = _draws(seeds)
    assert base == _draws(seeds, geom_p=1.0, gain=(N.GAIN_LO, N.GAIN_HI), bc=None)
    with_bc = _draws(seeds, bc=(0.2, 0.5))
    assert [r[:3] for r in with_bc] == [r[:3] for r in base]             # brightness/contrast touches nothing else
    half = _draws(seeds, geom_p=0.5, gain=(1.0, 1.0), bc=(0.2, 0.5))
    assert [r[0] for r in half] == [r[0] for r in base]                  # phases unchanged
    assert all(r[1] == 1.0 for r in half)
    geo = np.mean([r[2] is not None for r in half])
    bcs = [r[3] for r in half if r[3] is not None]
    assert 0.45 < geo < 0.55 and 0.45 < len(bcs) / len(half) < 0.55, (geo, len(bcs) / len(half))
    assert all(0.8 <= a <= 1.2 and -0.2 <= c <= 0.2 for a, c in bcs)
    assert all(abs(g[0]) <= 27 and abs(g[1]) <= 27 and 0.9 <= g[2] <= 1.1 and abs(g[3]) <= 20
               for _, _, g, _ in half if g is not None)


def test_brightness_contrast_arithmetic():
    """apply_bc returns the input for None and otherwise computes clip(x * alpha + beta, 0, 3)."""
    x = np.linspace(-0.5, 3.5, 17, dtype=np.float32)
    assert N.apply_bc(x, None) is x
    assert np.array_equal(N.apply_bc(x.copy(), (1.0, 0.0)), np.clip(x, 0, 3))
    assert np.allclose(N.apply_bc(x.copy(), (1.2, -0.1)), np.clip(x * 1.2 - 0.1, 0, 3))


def test_flags_head_and_dropout_seeding():
    """Augmentation and head flags parse or are refused; seed_dropout seeds per epoch and rank only when needed."""
    ap = TD.build_parser()
    args = ap.parse_args([])
    assert T.augment_kwargs(args, ap) == dict(geom_p=1.0, gain=(0.85, 1.15), bc=None)
    args = ap.parse_args(["--aug-geom-p", "0.5", "--aug-gain", "1,1", "--aug-bc", "0.2"])
    assert T.augment_kwargs(args, ap) == dict(geom_p=0.5, gain=(1.0, 1.0), bc=(0.2, 0.5))
    for bad in (["--aug-gain", "1.2,1.1"], ["--aug-geom-p", "0"], ["--head", "standard", "--cell-bias"],
                ["--drop-path", "1.0"], ["--drop-path", "-0.1"]):
        a = ap.parse_args(bad)
        try:
            T.augment_kwargs(a, ap)
            T.check_head_args(a, ap)
            raise AssertionError(f"{bad} accepted")
        except SystemExit:
            pass
    std = argparse.Namespace(head="standard", seed=5, drop_path=0.0)
    T.seed_dropout(std, 3, 0); r0 = torch.rand(4)
    T.seed_dropout(std, 3, 0); assert torch.equal(torch.rand(4), r0)
    T.seed_dropout(std, 3, 1); assert not torch.equal(torch.rand(4), r0)
    # Drop path draws its masks from the same torch stream, so a KneeMIL run with it is seeded like the standard head.
    T.seed_dropout(argparse.Namespace(head="kneemil", seed=5, drop_path=0.2), 3, 0)
    assert torch.equal(torch.rand(4), r0)
    torch.manual_seed(9); ref = torch.rand(4)
    torch.manual_seed(9); T.seed_dropout(argparse.Namespace(head="kneemil", seed=5, drop_path=0.0), 3, 0)
    assert torch.equal(torch.rand(4), ref)


def test_drop_path_is_inert_when_off_and_invisible_to_the_checkpoint():
    """Drop path off adds no layers; on, it adds no weights and changes no output in eval mode."""
    # On, timm's per-block depth ramp applies: the last EfficientNetV2-S block gets 0.195 for drop_path=0.2.
    # The state dict is the same either way, so inference and existing checkpoints need no change.
    def drops(net):
        return [m.drop_prob for m in net.enc.modules() if type(m).__name__ == "DropPath"]
    off = M.KneeMIL(backbone=M.V2S, pretrained=False)
    on = M.KneeMIL(backbone=M.V2S, pretrained=False, drop_path=0.2)
    assert drops(off) == [] and abs(max(drops(on)) - 0.195) < 1e-9
    assert list(off.state_dict()) == list(on.state_dict())
    on.load_state_dict(_perturb(off).state_dict(), strict=True)
    b = _bag()
    with torch.no_grad():
        assert torch.equal(_run(off.eval(), b), _run(on.eval(), b))
        on.train(); torch.manual_seed(0); t1 = _run(on, b); t2 = _run(on, b)
    assert not torch.equal(t1, t2)                          # training mode draws new masks on every pass


def test_grad_checkpointing_replays_the_drop_path_masks():
    """With drop path on, gradient checkpointing gives the same gradients as a plain backward pass."""
    # --grad-ckpt recomputes each block's forward pass during backward. If the recompute drew new masks, the
    # gradient would belong to a different network than the loss. torch.utils.checkpoint restores the random
    # state by default.
    torch.manual_seed(0)
    net = _perturb(M.StandardMIL(pretrained=False, head_bias=torch.zeros(12), drop_path=0.2)).train()
    b = _bag(side=128)
    grads = []
    for ckpt in (False, True):
        net.zero_grad(set_to_none=True)
        net.enc.set_grad_checkpointing(ckpt)
        torch.manual_seed(123)
        _run(net, b).sum().backward()
        grads.append({n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    worst = max(float((grads[0][n] - grads[1][n]).abs().max() / (grads[0][n].abs().max() + 1e-12)) for n in grads[0])
    assert worst < 1e-4, worst
    torch.manual_seed(124)                                  # control: other masks give other gradients
    net.zero_grad(set_to_none=True); _run(net, b).sum().backward()
    assert not torch.allclose(net.enc.conv_stem.weight.grad, grads[1]["enc.conv_stem.weight"])


class _TinyNet(torch.nn.Module):
    """Two conv + BatchNorm layers behind the KneeMIL forward signature; one output per valid image."""

    def __init__(self):
        super().__init__()
        self.c1, self.b1 = torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.BatchNorm2d(4)
        self.c2, self.b2 = torch.nn.Conv2d(4, 3, 3, padding=1), torch.nn.BatchNorm2d(3)

    def forward(self, imgs, valid, plane, fat, tcode, study_of_img, B, return_attn=False, attn_out=None,
                tfrac=None):
        x = imgs[valid.nonzero(as_tuple=True)[0]]
        return self.b2(self.c2(torch.relu(self.b1(self.c1(x))))).mean((1, 2, 3))


class _Batches:
    """A Batcher stand-in: epoch() yields each tensor as a one-study batch whose last image is padding."""

    def __init__(self, xs):
        self.xs = xs

    def epoch(self, idx):
        for x in self.xs:
            n = x.shape[0]
            valid = np.ones(n, bool)
            valid[-1] = False
            yield dict(imgs=x.numpy(), valid=valid, plane=np.zeros(n, np.int64), fat=np.zeros(n, np.int64),
                       tcode=np.zeros((n, 16), np.float32), tfrac=np.zeros(n, np.float32),
                       study_of_img=np.zeros(n, np.int64), y=np.zeros((1, 12), np.float32),
                       w=np.ones((1, 12), np.float32), B=1)


def _batches():
    g = torch.Generator().manual_seed(4)
    return [torch.randn(5, 1, 6, 6, generator=g) * (i + 1) + i for i in range(6)]


def _exact_stats(xs):
    """The exact mean and unbiased variance of each BatchNorm input over the batches, padding excluded."""
    torch.manual_seed(0)
    net = _TinyNet().train()
    seen = {net.b1: [], net.b2: []}
    hooks = [m.register_forward_pre_hook(lambda m, i: seen[m].append(i[0].detach().double())) for m in seen]
    with torch.no_grad():
        for x in xs:
            net(x[:-1], torch.ones(len(x) - 1, dtype=torch.bool), *([None] * 4), 1)
    for h in hooks:
        h.remove()
    out = []
    for m in (net.b1, net.b2):
        a = torch.cat(seen[m]).transpose(0, 1).reshape(m.num_features, -1)
        out.append((a.mean(1), a.var(1, unbiased=True)))
    return out


def test_precise_bn_is_the_exact_population_statistic():
    """precise_bn sets each BatchNorm's running stats to the exact mean and variance of its input over one pass."""
    xs = _batches()
    torch.manual_seed(0)
    net = _TinyNet()
    n = T.precise_bn(net, _Batches(xs), "cpu", 0, amp=False)
    assert n == sum(len(x) - 1 for x in xs) and net.training
    for m, (mean, var) in zip((net.b1, net.b2), _exact_stats(xs)):
        assert torch.allclose(m.running_mean.double(), mean, atol=1e-5)
        assert torch.allclose(m.running_var.double(), var, rtol=1e-4, atol=1e-5)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, out_dir):
    """One process: average BatchNorm stats, then run precise_bn on this rank's share of the batches."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    bn = torch.nn.BatchNorm2d(3)
    bn.running_mean.fill_(float(rank)); bn.running_var.fill_(float(rank + 1))
    TD.average_bn_stats(bn, world)
    torch.manual_seed(0)
    net = _TinyNet()
    T.precise_bn(net, _Batches(_batches()[rank::world]), "cpu", 0, amp=False, all_reduce=dist.all_reduce)
    torch.save(dict(avg=(bn.running_mean.clone(), bn.running_var.clone()),
                    pbn=[(m.running_mean.clone(), m.running_var.clone()) for m in (net.b1, net.b2)]),
               os.path.join(out_dir, f"r{rank}.pt"))
    dist.destroy_process_group()


def test_bn_averaging_and_precise_bn_across_processes():
    """BatchNorm stats average across processes, and precise_bn over 2 or 3 processes equals the exact statistic."""
    exact = _exact_stats(_batches())
    for world in (2, 3):
        with tempfile.TemporaryDirectory() as d:
            mp.spawn(_worker, args=(world, _free_port(), d), nprocs=world, join=True)
            for r in range(world):
                got = torch.load(os.path.join(d, f"r{r}.pt"))
                assert torch.allclose(got["avg"][0], torch.full((3,), (world - 1) / 2))
                assert torch.allclose(got["avg"][1], torch.full((3,), (world + 1) / 2))
                for (m, v), (mean, var) in zip(got["pbn"], exact):
                    assert torch.allclose(m.double(), mean, atol=1e-5)
                    assert torch.allclose(v.double(), var, rtol=1e-4, atol=1e-5)


def _layout_worker(rank, world, port, out_dir):
    """One process: sum_step on a channels-last parameter that has a gradient on rank 0 only."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    p = torch.nn.Parameter(torch.arange(36.0).reshape(1, 4, 3, 3).to(memory_format=torch.channels_last))
    if rank == 0:
        p.grad = torch.ones_like(p)
    TD.sum_step([p], [1.0], world, "cpu")
    torch.save(dict(strides=p.grad.stride() == p.stride(), grad=p.grad.clone()), os.path.join(out_dir, f"r{rank}.pt"))
    dist.destroy_process_group()


def test_summed_gradient_keeps_the_parameter_layout_on_every_process():
    """sum_step gives every process the summed gradient in the parameter's own memory layout."""
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_layout_worker, args=(2, _free_port(), d), nprocs=2, join=True)
        for r in range(2):
            got = torch.load(os.path.join(d, f"r{r}.pt"))
            assert got["strides"] and torch.equal(got["grad"], torch.ones(1, 4, 3, 3))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
