"""Tests for src/train_ddp.py: the parts that must agree with train.py, checked without a GPU or the cache.

Usage:
    python -m pytest tests/test_ddp.py

Every test_* takes no argument, so any plain runner also works. The multi-process tests start 2-3 CPU
processes with the gloo backend, so they run on a machine without a GPU.
"""
import os
import socket
import sys
import tempfile

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import data as D          # noqa: E402
import train as T         # noqa: E402
import train_ddp as TD    # noqa: E402

STUDIES = [f"s{i:03d}" for i in range(137)]


def _meta_build(chunk, S, K, seeds):
    return {"studies": list(chunk), "S": S, "K": K, "seeds": [int(x) for x in seeds]}


def _stream(batcher, epoch):
    batcher._build = _meta_build
    return [(tuple(o.get("studies") or ()), o["S"], o["K"], tuple(o.get("seeds") or ()),
             bool(o["last_of_step"]), bool(o.get("empty"))) for o in batcher.epoch(epoch)]


CONFIGS = [   # Batcher kwargs: the training settings the recipes use, plus one validation-like setting
    dict(img_budget=160, seed=20260825, train=True, accum_images=480, s_ladder=[3, 4, 5]),
    dict(img_budget=160, seed=7, train=True, accum_images=480),
    dict(img_budget=160, seed=20260825, train=True, accum_images=480, K=32),
    dict(img_budget=36, seed=3, train=True, accum_images=108, S=3, K=12),
    dict(img_budget=160, seed=20260825, train=False, S=5, K=16, accum_images=160),
]


def _make(cls_args, cfg):
    kw = dict(cfg)
    ib, seed, train = kw.pop("img_budget"), kw.pop("seed"), kw.pop("train")
    return cls_args(None, STUDIES, ib, seed, train, workers=2, prefetch=3, **kw)


def test_one_process_plan_is_the_batchers():
    """One process: RankBatcher yields exactly data.Batcher's stream, flags included."""
    for cfg in CONFIGS:
        for ep in (0, 1, 5):
            ref = _stream(_make(D.Batcher, cfg), ep)
            got = _stream(_make(lambda *a, **k: TD.RankBatcher(0, 1, *a, **k), cfg), ep)
            assert got == ref, (cfg, ep)
            assert not any(e for *_, e in got)


def test_deal_partitions_every_step():
    """W processes: every step's micro-batches are dealt r, r+W, ...; each process ends each step once."""
    for world in (2, 3):
        for cfg in CONFIGS:
            ref = _stream(_make(D.Batcher, cfg), 2)
            steps, cur = [], []
            for it in ref:
                cur.append(it)
                if it[4]:
                    steps.append(cur); cur = []
            per_rank = [_stream(_make(lambda *a, **k: TD.RankBatcher(r, world, *a, **k), cfg), 2)
                        for r in range(world)]
            for r, got in enumerate(per_rank):
                assert sum(1 for it in got if it[4]) == len(steps), (world, r, cfg)
                i = 0
                for st in steps:
                    mine = st[r::world]
                    if not mine:
                        assert got[i][5] and got[i][4] and got[i][1:3] == st[0][1:3]
                        i += 1
                        continue
                    for j, it in enumerate(mine):
                        assert got[i][:4] == it[:4] and got[i][4] == (j == len(mine) - 1)
                        assert not got[i][5]
                        i += 1
                assert i == len(got)


def test_a_short_last_step_leaves_a_process_empty():
    """10 studies in steps of 3 micro-batches: the last step has one, so process 1 gets an empty item."""
    b = TD.RankBatcher(1, 2, None, STUDIES[:10], 36, 3, True, workers=1, prefetch=2,
                       accum_images=108, S=3, K=12)
    got = _stream(b, 0)
    assert [it[5] for it in got] == [False, False, False, True], got


def _parser_of_train_py():
    """train.py builds its parser inside main(); rebuild it from the source lines."""
    src = open(os.path.join(HERE, "..", "src", "train.py")).read().splitlines()
    a = src.index("    ap = argparse.ArgumentParser()")
    b = src.index("    args = ap.parse_args()")
    ns = {"argparse": __import__("argparse"), "N": T.N, "D": T.D, "M": T.M}
    exec("\n".join(line[4:] for line in src[a:b]), ns)
    return ns["ap"]


def test_parser_is_train_pys():
    """build_parser matches train.py's flags, defaults, types, choices and actions; help differs on two flags only."""
    ref = {a.dest: a for a in _parser_of_train_py()._actions}
    got = {a.dest: a for a in TD.build_parser()._actions}
    assert set(ref) == set(got), set(ref) ^ set(got)
    for k, a in ref.items():
        b = got[k]
        for attr in ("option_strings", "default", "type", "choices", "nargs", "const", "required"):
            assert getattr(a, attr) == getattr(b, attr), (k, attr)
        assert type(a) is type(b), k
        if k not in ("img_budget", "multi_gpu"):
            assert a.help == b.help, k


def test_resume_refuses_another_process_count():
    """world_size lives in argv, so both scripts refuse a resume across a change of process count."""
    ddp_defaults = vars(TD.build_parser().parse_args([]))
    saved = dict(ddp_defaults, world_size=2)
    assert T.argv_mismatch(saved, dict(ddp_defaults, world_size=2), ddp_defaults) == []
    assert T.argv_mismatch(saved, dict(ddp_defaults, world_size=1), ddp_defaults) == ["world_size"]
    train_defaults = vars(_parser_of_train_py().parse_args([]))
    assert "world_size" in T.argv_mismatch(saved, train_defaults, train_defaults)   # train.py refuses it


# Multi-process tests (gloo backend on CPU)
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, out_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(6, 4), torch.nn.Linear(4, 3))
    unused = torch.nn.Parameter(torch.ones(2))          # no gradient on any process
    only0 = torch.nn.Parameter(torch.ones(3))           # a gradient on process 0 only
    TD.broadcast_model(net, world)
    params = list(net.parameters()) + [unused, only0]
    x = torch.randn(9, 6, generator=torch.Generator().manual_seed(1))
    w = torch.linspace(0.5, 2.0, 9)
    mine = list(range(rank, 9, world))                  # this process's rows, as the plan deals them
    loss_w = ((net(x[mine]) ** 2).sum(1) * w[mine]).sum()
    if rank == 0:
        loss_w = loss_w + (only0 * 3.0).sum()
    loss_w.backward()
    scal = TD.sum_step(params, [float(loss_w.detach()), float(w[mine].sum()), len(mine), 1.0], world, "cpu")
    for p in params:
        if p.grad is not None:
            p.grad /= scal[1]
    torch.save({"grads": [None if p.grad is None else p.grad.clone() for p in params], "scal": scal},
               os.path.join(out_dir, f"r{rank}.pt"))

    # validation gather: process r holds rows r::W of 11 studies
    ids = np.arange(11)
    sh = ids[rank::world]
    pv = np.stack([sh, sh * 2], 1).astype(np.float32)
    rows = [{"id": int(i)} for i in sh]
    P_, Y_, W_, vl, R_ = TD.gather_validation(pv, pv + 1, np.ones_like(pv), 0.5 + rank, rows, 11, world)
    torch.save({"P": P_, "Y": Y_, "R": R_, "vl": vl}, os.path.join(out_dir, f"v{rank}.pt"))

    # parameters out of step must be caught on every process
    TD.check_in_sync(net, world, "cpu")
    if rank == 1:
        with torch.no_grad():
            net[0].weight[0, 0] += 1e-3
    try:
        TD.check_in_sync(net, world, "cpu")
        caught = False
    except RuntimeError:
        caught = True
    torch.save({"caught": caught}, os.path.join(out_dir, f"c{rank}.pt"))
    dist.destroy_process_group()


def test_sums_gather_and_sync_check_across_processes():
    """Across processes, summed gradients equal one process's, the gather keeps study order and drift is caught."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(6, 4), torch.nn.Linear(4, 3))
    only0 = torch.nn.Parameter(torch.ones(3))
    x = torch.randn(9, 6, generator=torch.Generator().manual_seed(1))
    w = torch.linspace(0.5, 2.0, 9)
    (((net(x) ** 2).sum(1) * w).sum() + (only0 * 3.0).sum()).backward()
    ref = [p.grad / w.sum() for p in net.parameters()] + [None, only0.grad / w.sum()]

    for world in (2, 3):
        with tempfile.TemporaryDirectory() as d:
            mp.spawn(_worker, args=(world, _free_port(), d), nprocs=world, join=True)
            for r in range(world):
                got = torch.load(os.path.join(d, f"r{r}.pt"))
                assert abs(got["scal"][1] - float(w.sum())) < 1e-5 and got["scal"][2] == 9
                assert got["scal"][3] == world
                for g, e in zip(got["grads"], ref):
                    if e is None:
                        assert g is None                  # no process had a gradient: stays None
                    else:
                        assert torch.allclose(g, e, atol=1e-6, rtol=1e-5), (world, r)
                v = torch.load(os.path.join(d, f"v{r}.pt"), weights_only=False)
                assert np.array_equal(v["P"][:, 0], np.arange(11)) and np.array_equal(v["P"][:, 1], 2 * np.arange(11))
                assert [row["id"] for row in v["R"]] == list(range(11))
                assert torch.load(os.path.join(d, f"c{r}.pt"))["caught"]
