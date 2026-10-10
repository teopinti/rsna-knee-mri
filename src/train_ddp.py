"""Train one fold with one process per GPU (torch.distributed), using train.py's recipe.

Usage:
    torchrun --standalone --nproc_per_node 2 src/train_ddp.py --fold 0 --device cuda --run-id f0_x
    python src/train_ddp.py --fold 0 --device cuda     # one process: train.py's numbers on one card

train.py spreads only the encoder over the cards (nn.DataParallel): it copies the encoder's weights
to each card every micro-batch and runs the attention head on card 0 alone. Here each process holds
the whole model on its own card and works on whole studies (the attention softmax normalises over
all of a study's tokens), and the processes exchange one gradient sum per optimiser step.

Every process builds the same step plan from (seed, epoch) and takes micro-batches r, r+W, r+2W ...
of each step (RankBatcher). The summed gradient is divided by the global loss-weight sum: train.py's
weighted mean, with the additions in another order. Every process applies the same gradient, so the
parameters stay identical. Batch-statistics BatchNorm running statistics are averaged over the
processes after every epoch. Process r validates va_ids[r::W]; the results are gathered back into
va_ids order.

Only process 0 writes to the run folder. The outputs match train.py's, with the same checkpoint
keys, plus a `sync_s` column in steps.csv and two extra validation scores per epoch in scores.csv
(see ExtraScores). --precise-bn (this script only) re-estimates the BatchNorm statistics after the
last epoch and writes ckpt_e<last>_pbn.pt and oof_pbn.npz. A resume refuses a different process
count or cache geometry. --overfit, --lr-find and --probe-every are not supported; --multi-gpu is
accepted so a train.py command runs unchanged, and ignored.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attn as A            # noqa: E402
import data as D            # noqa: E402
import losses as L          # noqa: E402
import model as M           # noqa: E402
import normalise as N       # noqa: E402
import scoring as S         # noqa: E402
import train as T           # noqa: E402  (shared helpers: one implementation for both scripts)

_REPO = T._REPO


# ----------------------------------------------------------------------------- the step plan
class RankBatcher(D.Batcher):
    """
    data.Batcher for process `rank` of `world`: the full step plan, dealt out by micro-batch.

    Every process computes the same plan, because it depends only on (seed, epoch). Within each step
    (accumulation window) process r takes the micro-batches r, r+W, r+2W ... and flags its own last one
    with last_of_step. A process with no micro-batch in a step gets one empty item instead
    ({"empty": True, "last_of_step": True, "S", "K", "B": 0}), so that every process ends every step
    exactly once and the gradient sums line up.
    """

    def __init__(self, rank, world, *a, **k):
        super().__init__(*a, **k)
        self.rank, self.world = int(rank), int(world)

    def plan(self, epoch_idx=0):
        """The step plan of data.Batcher.epoch: [(chunk, S, K, seeds, last_of_step)].

        Must stay a line-for-line copy of data.Batcher.epoch; tests/test_ddp.py compares the two."""
        rng = np.random.default_rng([self.seed, epoch_idx])
        order = list(self.studies)
        if self.shuffle:
            rng.shuffle(order)
        plan, i = [], 0
        while i < len(order):
            S_, K_ = self._draw(rng)
            per = max(1, self.img_budget // (S_ * K_))
            window, n_img = [], 0
            while i < len(order) and n_img < self.accum_images:
                chunk = order[i:i + per]; i += len(chunk)
                window.append((chunk, rng.integers(0, 2**63 - 1, size=len(chunk))))
                n_img += len(chunk) * S_ * K_
            for j, (chunk, seeds) in enumerate(window):
                plan.append((chunk, S_, K_, seeds, j == len(window) - 1))
        return plan

    def deal(self, plan):
        """This process's share of `plan`: (chunk or None, S, K, seeds or None, last_of_step)."""
        steps, cur = [], []
        for item in plan:
            cur.append(item)
            if item[4]:
                steps.append(cur); cur = []
        if cur:                                   # cannot happen: the plan's last item closes a step
            steps.append(cur)
        mine = []
        for st in steps:
            sel = st[self.rank::self.world]
            if not sel:
                mine.append((None, st[0][1], st[0][2], None, True))
                continue
            for j, (chunk, S_, K_, seeds, _) in enumerate(sel):
                mine.append((chunk, S_, K_, seeds, j == len(sel) - 1))
        return mine

    def epoch(self, epoch_idx=0):
        """Yield this process's micro-batches of one epoch, built ahead on the worker threads."""
        mine = self.deal(self.plan(epoch_idx))
        pool = ThreadPoolExecutor(max_workers=self.workers)
        try:
            pending, j = [], 0
            while j < len(mine) or pending:
                while len(pending) < self.prefetch and j < len(mine):
                    c, S_, K_, sd, last = mine[j]; j += 1
                    fut = None if c is None else pool.submit(self._build, c, S_, K_, sd)
                    pending.append((fut, last, S_, K_))
                fut, last, S_, K_ = pending.pop(0)
                out = {"empty": True, "S": S_, "K": K_, "B": 0} if fut is None else fut.result()
                out["last_of_step"] = last
                yield out
        finally:
            pool.shutdown(wait=False)


# ----------------------------------------------------------------------------- processes
def dist_env():
    """(world, rank, local_rank) from torchrun's environment; (1, 0, 0) without torchrun."""
    return (int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0)),
            int(os.environ.get("LOCAL_RANK", 0)))


def sum_step(params, scalars, world, dev):
    """
    Sum the step's gradients and `scalars` over all processes, in place. Returns the summed scalars.

    One explicit sum per optimiser step replaces the DistributedDataParallel wrapper, which sums inside
    every backward pass and needs the same number of micro-batches on every process. Here a step of 3
    splits 2:1, and a process can have none. The price: the sum does not overlap the backward pass
    (steps.csv records its time as `sync_s`).

    One float32 all-reduce for every gradient, flattened into one buffer, and one float64 all-reduce for
    the scalars plus one has-a-gradient flag per parameter. A parameter with no gradient on any process
    keeps grad None, as in train.py, so AdamW skips it; with a gradient on some process, the others add
    zeros. The scalars go in float64 because train.py keeps them as Python floats. With one process
    nothing moves.
    """
    if world == 1:
        return [float(s) for s in scalars]
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.reshape(-1) for g in grads])
    head = torch.tensor(list(scalars) + [float(p.grad is not None) for p in params],
                        dtype=torch.float64, device=dev)
    dist.all_reduce(flat)
    dist.all_reduce(head)
    has = head[len(scalars):].tolist()
    off = 0
    for p, h in zip(params, has):
        n = p.numel()
        if h > 0:
            g = flat[off:off + n].view_as(p)
            if p.grad is None:
                # empty_like keeps the parameter's memory layout (channels-last under --channels-last)
                p.grad = torch.empty_like(p).copy_(g)
            else:
                p.grad.copy_(g)
        else:
            p.grad = None
        off += n
    return head[:len(scalars)].tolist()


def broadcast_model(net, world):
    """Every process starts from process 0's parameters and buffers."""
    if world > 1:
        for t in net.state_dict().values():
            dist.broadcast(t, 0)


def average_bn_stats(net, world):
    """Average the BatchNorm running statistics over the processes, in place. With batch statistics,
    each process updates them from its own micro-batches, so they drift apart."""
    bufs = [b for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
            for b in (m.running_mean, m.running_var) if b is not None]
    if world < 2 or not bufs:
        return
    flat = torch.cat([b.reshape(-1).float() for b in bufs])
    dist.all_reduce(flat)
    flat /= world
    off = 0
    for b in bufs:
        b.copy_(flat[off:off + b.numel()].view_as(b))
        off += b.numel()


def check_in_sync(net, world, dev):
    """
    Raise RuntimeError when the processes' parameters differ (compared by each tensor's sum and absolute
    sum). They receive identical gradients and apply identical updates, so they must stay exactly equal;
    a difference means a process missed a sum or got a different one.
    """
    if world == 1:
        return
    with torch.no_grad():
        ps = [p for p in net.parameters()]
        v = torch.stack([torch.stack([p.float().sum(), p.float().abs().sum()]) for p in ps]).reshape(-1)
    got = [torch.zeros_like(v) for _ in range(world)]
    dist.all_gather(got, v)
    bad = [r for r in range(1, world) if not torch.equal(got[r], got[0])]
    if bad:
        raise RuntimeError(f"parameters differ between process 0 and process(es) {bad}: the gradient "
                           f"sums went out of step")


def gather_validation(pv, yv, wv, val_loss, rows, n_val, world):
    """
    Process r scored va_ids[r::world]. Returns the full (P, Y, W, loss, rows) in va_ids order on every
    process. The loss is the weighted mean of the processes' own means, as one pass computes it.
    """
    if world == 1:
        return pv, yv, wv, val_loss, rows
    got = [None] * world
    dist.all_gather_object(got, (pv, yv, wv, float(val_loss), float(wv.sum()), rows))
    P_ = np.empty((n_val,) + pv.shape[1:], pv.dtype)
    Y_ = np.empty((n_val,) + yv.shape[1:], yv.dtype)
    W_ = np.empty((n_val,) + wv.shape[1:], wv.dtype)
    R_ = [None] * n_val
    tot = wtot = 0.0
    for r, (p_, y_, w_, l_, ws_, rows_) in enumerate(got):
        P_[r::world], Y_[r::world], W_[r::world] = p_, y_, w_
        if rows_ is not None:
            R_[r::world] = rows_
        tot += l_ * max(ws_, 1.0); wtot += ws_
    return P_, Y_, W_, tot / max(wtot, 1.0), (R_ if rows is not None else None)


# ----------------------------------------------------------------------------- extra validation scores
class ExtraScores:
    """
    The two extra validation scores of scores.csv, for the validation studies `va_ids` in order.

    epochs.csv always scores against labels_v1. With --train-labels the run is trained away from those
    labels on the changed columns, so its epochs.csv loss and macro there are biased by design.
    scores.csv adds two keys, both read from the gathered predictions; neither changes training:
        train_labels  (only with --train-labels) the validation rows of that same file: the loss against
                      its soft targets, comparable with the training loss, and the macro with those
                      targets cut at 0.5.
        host          AUCs against a proxy of the competition's expert rubric, built from the report
                      severity grades in pilkwang's public label set (scripts/severity_check.py,
                      paired_scores, standard key): "marked" is positive for ACL, MCL and the three OA
                      columns, moderate or marked for Effusion and Baker's, any mention for the rest.
                      The 58 expert-labelled studies and studies without a grade are left out.
    A key whose input file is missing is skipped with a note.

    rows(ep, p, w) takes one epoch's gathered validation predictions and weights, [n_val, 12] in va_ids
    order, and returns the scores.csv rows plus a one-line summary.
    """

    OA = ("Medial OA", "Lateral OA", "PF OA")

    def __init__(self, findings, va_ids, train_labels_path=None, log=print):
        self.F, self.va = list(findings), [str(s) for s in va_ids]
        self.header = ["epoch", "key", "n", "macro", "oa_mean", "loss"] + self.F
        self.tl = None
        if train_labels_path:
            t = __import__("pandas").read_csv(train_labels_path).set_index("StudyInstanceUID")
            self.tl = t.loc[self.va, self.F].values.astype(np.float64)
        self.host = None
        try:
            scripts = os.path.join(_REPO, "scripts")
            if scripts not in sys.path:
                sys.path.append(scripts)             # appended: src/ modules keep precedence
            import severity_check as SC
            pd_ = __import__("pandas")
            pk = pd_.read_csv(SC.PILKWANG).set_index("StudyInstanceUID")
            gold = pd_.read_csv(os.path.join(_REPO, "data", "train.csv")).set_index("StudyInstanceUID")
            gold_ids = set(gold.index[gold.drop(columns=["Report"]).notna().any(axis=1)])
            keep = np.array([s in pk.index and s not in gold_ids for s in self.va])
            kept = [s for s, k in zip(self.va, keep) if k]
            states = {f: pk.loc[kept, f].round(2).map(SC.STATE).fillna("unk").values for f in self.F}
            self.host = (SC, np.where(keep)[0], states)
        except (ImportError, OSError, KeyError) as e:
            log(f"  scores.csv: host key skipped ({type(e).__name__}: {e})")

    def rows(self, ep, p, w):
        out, say = [], []
        self.train_labels = None                    # (loss, macro) against the --train-labels file, for the epoch line
        p = np.asarray(p, np.float64)
        if self.tl is not None:
            q = np.clip(p, 1e-7, 1 - 1e-7)
            per = -(self.tl * np.log(q) + (1 - self.tl) * np.log(1 - q))
            loss = float((per * w).sum() / max(float(w.sum()), 1.0))
            sc = S.score((self.tl >= 0.5).astype(int), p, np.zeros(len(p), int))
            col = [sc["per_column"].get(f, float("nan")) for f in self.F]
            oa = float(np.mean([col[self.F.index(f)] for f in self.OA]))
            out.append([ep, "train_labels", len(p), f"{sc['macro']:.6f}", f"{oa:.6f}", f"{loss:.6f}"]
                       + [f"{a:.6f}" for a in col])
            say.append(f"training labels: loss {loss:.4f} macro {sc['macro']:.4f} OA {oa:.4f}")
            self.train_labels = (loss, float(sc["macro"]))
        if self.host is not None:
            SC, idx, states = self.host
            h = SC.paired_scores(p[idx], states, self.F, np.arange(len(idx)))
            col = [h[f"host {f}"] for f in self.F]
            out.append([ep, "host", len(idx), f"{h['host macro']:.6f}", f"{h['host OA mean']:.6f}", ""]
                       + [f"{a:.6f}" for a in col])
            say.append(f"host key ({len(idx)} studies): macro {h['host macro']:.4f} OA {h['host OA mean']:.4f} "
                       f"Effusion {h['host Effusion']:.4f}")
        return out, " | ".join(say)


# ----------------------------------------------------------------------------- parser
def build_parser():
    """train.py's parser, copied flag for flag. tests/test_ddp.py checks that every flag's name, destination,
    default, type, choices, action and help equal train.py's; only the help of --img-budget and --multi-gpu
    differs. Edit both files together."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--folds-file", default="folds.csv")
    ap.add_argument("--fold-col", default=None)
    ap.add_argument("--train-labels", default="",
                    help="label CSV (in data/, or a path) applied to the training studies only, e.g. "
                         "labels_v1_oa_sev.csv; validation keeps labels_v1. '' = labels_v1 everywhere")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--img-budget", type=int, default=0,
                    help="images per micro-batch, in total across all cards; 0 = 160 per card. "
                         "160 per card keeps the BatchNorm batch statistics comparable with a "
                         "single-card run")
    ap.add_argument("--accum-images", type=int, default=480)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-encoder", type=float, default=None,
                    help="base rate for enc.* only; default = --lr")
    ap.add_argument("--lr-cell-bias", type=float, default=None,
                    help="base rate for the cell bias only; default = --lr")
    ap.add_argument("--lr-find", type=int, default=0,
                    help="N steps of a log-uniform LR range test, then exit. No checkpoints.")
    ap.add_argument("--probe-every", type=int, default=0,
                    help="every N steps, log the loss on a fixed held-out probe batch to lrfind.csv. "
                         "For one run per learning rate: a --lr-find ramp gives each rate only a few "
                         "steps, and this model needs hundreds at one rate before the loss moves.")
    ap.add_argument("--lr-find-every", type=int, default=5,
                    help="evaluate the fixed probe batch every N steps during --lr-find")
    ap.add_argument("--lr-find-probe", type=int, default=48,
                    help="held-out studies in the fixed probe batch")
    ap.add_argument("--lr-find-lo", type=float, default=1e-6)
    ap.add_argument("--lr-find-hi", type=float, default=1e-1)
    ap.add_argument("--wd-exempt-1d", action="store_true",
                    help="no weight decay on 1-D params (biases, norms, the cell bias)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--hold-frac", type=float, default=0.0,
                    help="hold the peak rate until this fraction of the run, then cosine to zero; "
                         "0 = cosine from step one")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--channels-last", action="store_true",
                    help="model in channels-last (NHWC) memory layout: the same maths, faster fp16 convolutions")
    ap.add_argument("--multi-gpu", action=argparse.BooleanOptionalAction, default=True,
                    help="replicate the encoder across every visible CUDA device (nn.DataParallel); "
                         "--no-multi-gpu to disable")
    ap.add_argument("--mode", default="random", choices=list(N.SAMPLER_MODES))
    ap.add_argument("--eval-K", type=int, default=16)
    ap.add_argument("--eval-S", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20260825)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefetch", type=int, default=8,
                    help="micro-batches built ahead. It caps the loader's concurrency, so keep it "
                         "at or above --workers. Throughput stops improving above 8.")
    ap.add_argument("--overfit", type=int, default=0,
                    help="train and validate on the first N training studies, with S and K fixed and "
                         "augmentation off; checks that gradients reach the encoder")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after N optimiser steps; smoke test, not a training run")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--s-ladder", default="",
                    help="comma-separated S rungs drawn per training step, e.g. 3,4,5; "
                         "'' = data.S_LADDER (2,3,4,5). Inference is always S=5")
    ap.add_argument("--train-K", type=int, default=0,
                    help="fixed slices per series in every training bag; 0 = draw from "
                         "data.K_LADDER (12,16,24,32) per step. Evaluation keeps --eval-K.")
    ap.add_argument("--degrade-mm", type=float, default=0.0,
                    help="diagnostic: blur every training and validation image to this effective "
                         "resolution in mm (e.g. 0.6) on the device; 0 = off. infer.py refuses the "
                         "checkpoint")
    ap.add_argument("--img-px", type=int, default=0,
                    help="network input side in px; 0 = the cache's own side (320 at 0.45 mm, 384 at "
                         "0.375 mm). The images are resized on the device after augmentation "
                         "(model.resize_input), so augmentation in mm is unchanged. The manifest "
                         "records it and infer.py applies it. Must be a multiple of 32; only 320 and "
                         "160 tile the 5x5 grid without overlap")
    # Rigid geometry augmentation (normalise.draw_rigid): training bags only, one transform per
    # series. Shift, scale and rotation all at 0 = no geometry augmentation.
    ap.add_argument("--aug-shift-px", type=float, default=0.0,
                    help="max in-plane translation per axis, output px; the stored margin is 27 at "
                         "0.45 mm (12.15 mm) and 32 at 0.375 mm (12.0 mm)")
    ap.add_argument("--aug-scale", type=float, default=0.0,
                    help="max relative scale a: s log-uniform in [1-a, 1+a]")
    ap.add_argument("--aug-rot-deg", type=float, default=0.0,
                    help="max in-plane rotation, degrees, either direction")
    ap.add_argument("--aug-geom-p", type=float, default=1.0,
                    help="probability that a series gets the rigid transform; 1 = every series")
    ap.add_argument("--aug-gain", default="0.85,1.15",
                    help="per-series intensity gain range lo,hi; 1,1 = off")
    ap.add_argument("--aug-bc", type=float, default=0.0,
                    help="brightness/contrast limit l: x*(1+U(-l,l)) + U(-l,l) on the normalised "
                         "intensity scale; 0 = off")
    ap.add_argument("--aug-bc-p", type=float, default=0.5,
                    help="probability that a series gets brightness/contrast")
    # Attention-head options. The defaults give the baseline head: no mixer, one head per label.
    ap.add_argument("--mixer-layers", type=int, default=0,
                    help="token mixer: self-attention layers over each series' tokens before the "
                         "label queries (model.TokenMixer); 0 = none")
    ap.add_argument("--mixer-heads", type=int, default=4)
    ap.add_argument("--mixer-scope", choices=["series", "study"], default="series")
    ap.add_argument("--mixer-dropout", type=float, default=0.1)
    ap.add_argument("--no-mixer-rel-bias", action="store_true",
                    help="drop the mixer's relative (z-distance, same-cell) attention bias")
    ap.add_argument("--lr-mixer", type=float, default=None, help="mixer group rate; default = --lr")
    ap.add_argument("--label-heads", type=int, default=1,
                    help="attention heads per label query; 1 = single-head pooling")
    ap.add_argument("--per-label-values", action="store_true",
                    help="a zero-initialised per-label delta on the value projection")
    ap.add_argument("--slice-ctx", type=int, default=0,
                    help="z neighbours on each side of every sampled slice, stacked as input "
                         "channels: 0 = single slice, 1 = (z-1, z, z+1) as 3 channels")
    ap.add_argument("--ctx-init", choices=["release", "centre"], default="release",
                    help="first layer of a --slice-ctx 1 RadImageNet model: release = the 3-channel "
                         "conv1 as published, an equal three-slice average; centre = split conv1, "
                         "summed filter on the centre slice and zero-initialised neighbour weights "
                         "(model.ContextStem)")
    ap.add_argument("--lr-ctx", type=float, default=None,
                    help="rate of the neighbour weights under --ctx-init centre; default = --lr")
    ap.add_argument("--bn-stats", choices=["auto", "frozen", "train"], default="auto",
                    help="auto = frozen for radimagenet_resnet50, train otherwise")
    ap.add_argument("--precise-bn", action="store_true",
                    help="after the last epoch, re-estimate the BatchNorm statistics over one pass of "
                         "the training data and save ckpt_e<last>_pbn.pt and oof_pbn.npz "
                         "(train_ddp.py only)")
    ap.add_argument("--freeze-enc-stages", default="",
                    help="comma-separated encoder children to freeze, e.g. conv1,bn1,layer1,layer2")
    ap.add_argument("--drop-path", type=float, default=0.0,
                    help="encoder stochastic depth (timm drop_path_rate): in training, residual "
                         "branches are skipped per image at a rate that rises with depth to about "
                         "this value; 0 = off")
    ap.add_argument("--backbone", default="resnet18.a1_in1k",
                    help="timm name, or 'radimagenet_resnet50' for the RadImageNet ResNet-50 "
                         "(needs --encoder-weights on Kaggle, where the repo-relative default "
                         "file is not present)")
    ap.add_argument("--head", choices=["kneemil", "standard"], default="kneemil",
                    help="kneemil = label queries over grid-cell tokens; standard = the "
                         "model.StandardMIL baseline")
    ap.add_argument("--cell-bias", action="store_true",
                    help="per-label bias over the grid cells on the attention logits")
    ap.add_argument("--cell-bias-scale", type=float, default=0.5,
                    help="seed magnitude for the four lateralised labels")
    ap.add_argument("--attn-log", action=argparse.BooleanOptionalAction, default=True,
                    help="log per-label attention statistics to attention.csv each epoch. Cheap: "
                         "it reads the softmax that the validation pass already computes.")
    ap.add_argument("--shuffle-labels", action="store_true",
                    help="negative control: permute the study-to-label pairings; the validation "
                         "macro must stay at chance")
    ap.add_argument("--encoder-weights", default="",
                    help="local .pth of the encoder state_dict, for runs without internet access "
                         "(Kaggle submissions)")
    ap.add_argument("--resume", action="store_true",
                    help="continue --run-id from its newest checkpoint at the next epoch; "
                         "starts fresh when the run folder has none. Needs --run-id.")
    ap.add_argument("--keep-ckpt", choices=["all", "last"], default="all",
                    help="all = a checkpoint per epoch; last = delete the previous epoch's once "
                         "the new one is saved (~0.3 GB per run instead of ~2.9 GB for RadImageNet R50)")
    # Two flags mean something else here; the flags themselves, types and defaults stay train.py's.
    for a in ap._actions:
        if a.dest == "img_budget":
            a.help = ("images per micro-batch, and so per card: a micro-batch never leaves its process. "
                      "0 = 160. It sets the step plan, so it must equal the train.py run it replaces")
        elif a.dest == "multi_gpu":
            a.help = "accepted so a train.py command runs unchanged; ignored (one card per process)"
    return ap


# ----------------------------------------------------------------------------- main
def main():
    ap = build_parser()
    args = ap.parse_args()
    arg_defaults = vars(ap.parse_args([]))
    if args.aug_shift_px < 0 or args.aug_rot_deg < 0 or not 0.0 <= args.aug_scale < 1.0:
        ap.error("--aug-shift-px and --aug-rot-deg must be >= 0, --aug-scale in [0, 1)")
    geom = ((args.aug_shift_px, args.aug_scale, args.aug_rot_deg)
            if (args.aug_shift_px or args.aug_scale or args.aug_rot_deg) else None)
    if args.img_px and not (32 <= args.img_px <= N.TRAIN_SIDE and args.img_px % 32 == 0):
        ap.error(f"--img-px {args.img_px}: must be a multiple of 32 between 32 and the cache's "
                 f"{N.TRAIN_SIDE}")
    if args.degrade_mm and N.MM_PER_PX != 0.45:
        ap.error("--degrade-mm is a diagnostic of the 0.45 mm cache only")
    if args.degrade_mm and args.degrade_mm <= 0.45:
        ap.error("--degrade-mm must be above the cache's 0.45 mm (or 0 for off)")
    if args.ctx_init == "centre" and (args.slice_ctx != 1 or args.backbone != M.RADIMAGENET_R50):
        ap.error("--ctx-init centre needs --slice-ctx 1 and --backbone radimagenet_resnet50")
    if args.resume and not args.run_id:
        ap.error("--resume needs --run-id: the default run id contains the start time")
    if args.overfit or args.lr_find or args.probe_every:
        ap.error("--overfit, --lr-find and --probe-every are not supported by train_ddp.py; use train.py")
    aug = T.augment_kwargs(args, ap)
    T.check_head_args(args, ap)

    world, rank, local = dist_env()
    dev_type = T.pick_device(args.device)
    if world > 1 and dev_type == "mps":
        ap.error("MPS has no collective backend; run several processes on CUDA (nccl) or CPU (gloo)")
    if world > 1 and not args.run_id:
        ap.error("several processes need --run-id: the default contains each process's start time")
    if dev_type == "cuda":
        torch.cuda.set_device(local)
        dev = f"cuda:{local}"
    else:
        dev = dev_type
    if world > 1:
        dist.init_process_group("nccl" if dev_type == "cuda" else "gloo",
                                timeout=datetime.timedelta(minutes=30),
                                device_id=torch.device(dev) if dev_type == "cuda" else None)
    if rank != 0:
        # Only process 0 reports. Errors still reach stderr from every process.
        sys.stdout = open(os.devnull, "w")
    # Nothing is replicated inside a process; the flag is kept so a train.py command runs unchanged.
    args.multi_gpu = False
    # Images per micro-batch, and here that is also per card: a micro-batch never leaves its process.
    if not args.img_budget:
        args.img_budget = 160
    # In argv, so that a resume with another process count is refused, by this script and by train.py.
    args.world_size = world

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    run_id = args.run_id or f"f{args.fold}_{args.folds_file.split('.')[0]}_{int(time.time())}"
    run_dir = os.path.join(_REPO, "runs", run_id)
    if rank == 0:
        os.makedirs(run_dir, exist_ok=True)
        if args.resume:
            for f in os.listdir(run_dir):
                if f.endswith(".tmp"):              # a write the last process did not finish
                    os.remove(os.path.join(run_dir, f))
    if world > 1:
        dist.barrier()
    resume_ck = None
    if args.resume:
        resume_ck = T.load_resume_point(run_dir)
        if resume_ck is None:
            print(f"  resume: no checkpoint in {run_dir}, starting fresh")
        else:
            print(f"  resume: from ckpt_e{resume_ck['epoch']}.pt (step {resume_ck['step']}), "
                  f"continuing at epoch {resume_ck['epoch'] + 1}")

    d = D.KneeData()
    if args.shuffle_labels:
        # The negative control (see train.py). Seeded, so every process permutes alike.
        perm = np.random.default_rng(args.seed).permutation(len(d.labels))
        d.labels = d.labels.set_axis(d.labels.index[perm])
        d.mask = d.mask.set_axis(d.mask.index[perm])
        print(f"  SHUFFLED LABELS: {len(perm)} study->label pairings permuted "
              f"(seed {args.seed}). Validation macro must land in [0.45, 0.55].")
    folds = __import__("pandas").read_csv(
        os.path.join(_REPO, "data", args.folds_file)).set_index("StudyInstanceUID")
    col = args.fold_col or ("fold5" if "fold5" in folds.columns else "fold")
    keep = [s for s in d.studies if s in folds.index]
    fv = folds.loc[keep, col].values
    tr_ids = [s for s, f in zip(keep, fv) if f != args.fold]
    va_ids = [s for s, f in zip(keep, fv) if f == args.fold]

    train_labels_md5 = tl_path = None
    if args.train_labels:
        if args.shuffle_labels:
            ap.error("--train-labels and --shuffle-labels together are not supported")
        tl_path = (args.train_labels if os.path.isabs(args.train_labels)
                   else os.path.join(_REPO, "data", args.train_labels))
        train_labels_md5 = T.file_md5(tl_path)
        changed = T.apply_train_labels(d.labels, tr_ids, tl_path)
        print(f"  training labels from {args.train_labels} (md5 {train_labels_md5}) on the "
              f"{len(tr_ids)} training studies; validation keeps labels_v1. Cells changed: "
              + (", ".join(f"{c} {n}" for c, n in changed.items()) or "none"))

    y_tr = d.labels.loc[tr_ids].values.astype(np.float64)
    y_va = d.labels.loc[va_ids].values.astype(np.float64)
    prior = y_tr.mean(0)
    exp_train = L.constant_prior_loss(y_tr)
    exp_val = L.constant_prior_loss(y_va, prior=prior)
    floor = L.soft_target_entropy(y_tr)

    net = T.build_net(args, M.head_bias_from_targets(y_tr)).to(dev)
    print(f"  head {args.head} | augmentation: rigid on a series with p {args.aug_geom_p:g}, gain "
          f"{args.aug_gain}, brightness/contrast {args.aug_bc:g} with p {args.aug_bc_p:g} | memory layout "
          f"{'channels-last' if args.channels_last else 'NCHW'} | drop path {args.drop_path:g}")
    if args.mixer_layers or args.label_heads > 1 or args.per_label_values:
        n_mix = sum(p.numel() for p in net.mixer.parameters()) if net.mixer is not None else 0
        n_pl = net.v_delta.numel() if "v_delta" in net._parameters else 0
        print(f"  attention head: mixer {args.mixer_layers} layer(s) x {args.mixer_heads} heads over each "
              f"{args.mixer_scope}, rel-bias {'on' if not args.no_mixer_rel_bias else 'off'} "
              f"({n_mix:,} params) | label heads {args.label_heads} | per-label values "
              f"{'on' if args.per_label_values else 'off'} ({n_pl:,} params) | identity at step 0")
    if args.slice_ctx:
        print(f"  slice context {args.slice_ctx}: every sampled slice enters with its "
              f"{2 * args.slice_ctx} z neighbours as {net.in_chans} input channels")
    if args.ctx_init == "centre":
        print(f"  first layer split (--ctx-init centre): summed filter on the centre slice at the "
              f"encoder rate, neighbour weights from zero at {args.lr if args.lr_ctx is None else args.lr_ctx:g}; "
              f"step 0 is the single-slice model")
    if args.s_ladder:
        print(f"  S ladder {args.s_ladder} (default {D.S_LADDER}); K ladder {D.K_LADDER}")
    if args.degrade_mm:
        print(f"  DIAGNOSTIC: every training and validation image blurred to an effective "
              f"{args.degrade_mm:g} mm (antialiased down, bilinear up, on the device); this "
              f"checkpoint is not for inference")
    if args.img_px:
        fm = args.img_px // 32
        print(f"  input resized to {args.img_px} px on the device (cache {N.TRAIN_SIDE} px / 144 mm -> "
              f"{144 / args.img_px:.3f} mm/px); feature map {fm}x{fm} -> 5x5 grid"
              f"{' with OVERLAPPING cells' if fm % 5 else ''}; recorded in the manifest, infer.py applies it")
    if args.train_K:
        print(f"  training K fixed at {args.train_K} (default: K ladder {D.K_LADDER}); "
              f"a series shorter than that gives all its slices")
    if geom is not None:
        # One OpenCV thread per warp: the Batcher already runs --workers threads (see train.py).
        import cv2
        cv2.setNumThreads(1)
        print(f"  geometry augmentation ON, per series: shift up to {args.aug_shift_px:g} px, "
              f"scale in [{1 - args.aug_scale:g}, {1 + args.aug_scale:g}], rotation up to "
              f"{args.aug_rot_deg:g} deg; validation unaugmented")
    if args.cell_bias:
        print(f"  cell bias ON, scale {args.cell_bias_scale}: a per-label bias over the "
              f"{net.grid * net.grid} grid cells, added to the attention logits. The four "
              f"lateralised labels start antisymmetric, the other eight at zero.")
    if args.grad_ckpt:
        net.enc.set_grad_checkpointing(True)
    bn_frozen = (args.bn_stats == "frozen" or
                 (args.bn_stats == "auto" and args.backbone == M.RADIMAGENET_R50))
    if bn_frozen:
        net.freeze_bn_stats(True)
    print(f"  batchnorm statistics: {'FIXED (weights and gamma/beta still train)' if bn_frozen else 'batch'}"
          f"  [--bn-stats {args.bn_stats}]")
    if args.freeze_enc_stages:
        net.freeze_encoder_stages([x for x in args.freeze_enc_stages.split(",") if x])
        print(f"  froze encoder stages {net._frozen_stages}: "
              f"{sum(p.numel() for p in net.enc.parameters() if p.requires_grad):,} of "
              f"{sum(p.numel() for p in net.enc.parameters()):,} encoder params still train")
    if world > 1 and not bn_frozen:
        print(f"  NOTE: batch-statistics BatchNorm normalises over each process's own micro-batch, "
              f"as train.py's two-card runs normalise over each card's half")
    print(f"  {world} process(es), one card each | img-budget {args.img_budget} per micro-batch "
          f"(= per card) | accum {args.accum_images} images per step over all processes | "
          f"prefetch {args.prefetch} | workers {args.workers} per process")
    for n_, p_ in net.named_parameters():
        if p_.dtype == torch.float64:
            raise RuntimeError(f"{n_} is float64; MPS has no float64 at all")

    groups = T.param_groups(net, args)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    print("  optimiser groups: " + " | ".join(
        f"{g['tag']} {sum(p.numel() for p in g['params']):,}p lr {g['base_lr']:.2g}"
        f"{' wd0' if g['weight_decay'] == 0.0 else ''}" for g in groups))
    scaler = torch.amp.GradScaler(dev_type, enabled=args.amp)
    start_ep, step = 0, 0
    if resume_ck is not None:
        net.load_state_dict(resume_ck["model"])
        opt.load_state_dict(resume_ck["opt"])
        scaler.load_state_dict(resume_ck["scaler"])
        start_ep, step = int(resume_ck["epoch"]) + 1, int(resume_ck["step"])
        # Process 0's random states, restored on every process as train.py restores them. No data
        # draw uses them: the Batcher draws everything from (seed, epoch).
        if resume_ck.get("torch_rng") is not None:
            torch.set_rng_state(resume_ck["torch_rng"])
        cuda_rng = resume_ck.get("cuda_rng")
        if dev_type == "cuda" and cuda_rng is not None:
            if len(cuda_rng) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_rng)
            else:
                print(f"  resume: checkpoint holds {len(cuda_rng)} CUDA random states, this "
                      f"machine has {torch.cuda.device_count()} cards; CUDA random state not restored")
    if args.amp:
        # The scaler creates its scale lazily, on its first scale() call. A process whose first step is
        # empty would reach unscale_() before any scale() and fail; one call on a zero here creates the
        # scale from the same initial value (or the resumed one) that train.py's first real call uses.
        scaler.scale(torch.zeros((), device=dev))
    broadcast_model(net, world)
    params = [p for p in net.parameters() if p.requires_grad]

    tr_batcher = RankBatcher(rank, world, d, tr_ids, args.img_budget, args.seed, True,
                             mode=args.mode, workers=args.workers, prefetch=args.prefetch,
                             K=args.train_K or None, accum_images=args.accum_images,
                             ctx=args.slice_ctx,
                             s_ladder=[int(s) for s in args.s_ladder.split(",")] if args.s_ladder else None,
                             geom=geom, **aug)
    va_shard = va_ids[rank::world]
    va_batcher = D.Batcher(d, va_shard, args.img_budget, args.seed, False,
                           S=args.eval_S, K=args.eval_K, mode=args.mode,
                           workers=args.workers, prefetch=args.prefetch,
                           accum_images=args.img_budget, ctx=args.slice_ctx)

    manifest = dict(run_id=run_id, argv=vars(args), device=dev_type,
                    torch=torch.__version__, timm=getattr(sys.modules.get("timm"), "__version__", None),
                    n_train=len(tr_ids), n_val=len(va_ids),
                    params=sum(p.numel() for p in net.parameters()),
                    expected_step0_train=exp_train, expected_step0_val=exp_val,
                    entropy_floor=floor, head_bias=prior.tolist(),
                    findings=d.findings, train_labels_md5=train_labels_md5,
                    geometry=N.P.geometry(),
                    trainer="train_ddp.py", world_size=world)
    if resume_ck is not None:
        saved = resume_ck["manifest"]
        bad = T.argv_mismatch(saved["argv"], vars(args), arg_defaults)
        bad += [k for k in ("n_train", "n_val", "params", "findings", "train_labels_md5")
                if json.loads(json.dumps(saved.get(k))) != json.loads(json.dumps(manifest[k]))]
        if N.P.manifest_mm(saved) != N.MM_PER_PX:
            bad.append("geometry")
        if bad:
            raise RuntimeError(
                f"--resume refused: {run_id} was started with a different command, split or number of "
                f"processes. Differs: " + ", ".join(f"{k} (saved {saved['argv'].get(k, saved.get(k))!r}, "
                                                    f"now {vars(args).get(k, manifest.get(k))!r})" for k in bad)
                + ". Use a new --run-id, or the original command.")
        manifest = saved
        manifest.setdefault("resumes", []).append(dict(
            from_epoch=start_ep, step=step, torch=torch.__version__, device=dev_type,
            world_size=world, time=time.strftime("%Y-%m-%d %H:%M:%S")))
    def precise_bn_phase(ep):
        """PreciseBN after epoch `ep`: re-estimate the BatchNorm statistics, score the validation
        studies, and (process 0) save oof_pbn.npz and ckpt_e<ep>_pbn.pt. The checkpoint holds no
        optimiser state and its name does not match a resume point."""
        t0 = time.time()
        # Epoch index args.epochs: a fresh data draw, not one of the trained epochs.
        n = T.precise_bn(net, tr_batcher, dev, args.epochs, args.amp,
                         all_reduce=dist.all_reduce if world > 1 else None,
                         degrade_mm=args.degrade_mm, img_px=args.img_px)
        p_r, y_r, w_r, l_r = T.evaluate(net, va_batcher, dev, None, args.degrade_mm, args.img_px)
        p, y, w, vloss, _ = gather_validation(p_r, y_r, w_r, l_r, None, len(va_ids), world)
        if rank == 0:
            sc = S.score((y >= 0.5).astype(int), p, np.zeros(len(y), int))
            T.atomic_savez(os.path.join(run_dir, "oof_pbn.npz"), p=p, y=y, w=w, epoch=ep,
                           studies=np.array(va_ids), findings=np.array(d.findings))
            T.atomic_save({"epoch": ep, "step": step, "model": net.state_dict(), "manifest": manifest,
                           "precise_bn_images_per_process": n}, os.path.join(run_dir, f"ckpt_e{ep}_pbn.pt"))
            print(f"[{run_id}] PreciseBN over {n} images per process: val loss {vloss:.4f} | val macro "
                  f"{sc['macro']:.4f} (labels_v1) | {time.time() - t0:.0f} s -> ckpt_e{ep}_pbn.pt, oof_pbn.npz")
        if world > 1:
            dist.barrier()

    if start_ep >= args.epochs:
        # A finished run without its PreciseBN output (for example, killed during that pass) runs only the pass.
        if args.precise_bn and not os.path.exists(os.path.join(run_dir, "oof_pbn.npz")):
            precise_bn_phase(args.epochs - 1)
        else:
            print(f"run {run_id} already holds all {args.epochs} epochs; nothing to train")
        if world > 1:
            dist.destroy_process_group()
        return
    resuming = resume_ck is not None
    last_ep = start_ep - 1
    if rank == 0:
        with open(os.path.join(run_dir, "manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=2)
        steps_fh, steps = T.open_log(
            os.path.join(run_dir, "steps.csv"),
            ["step", "epoch", "S", "K", "mode", "images", "lr", "loss",
             "grad_norm", "scaler_scale", "seconds", "wait_s", "sync_s"],
            resuming, lambda r: int(r[1]) <= last_ep)
        attn_fh, attn_w = T.open_log(
            os.path.join(run_dir, "attention.csv"),
            ["epoch", "pair_or_label", "axis", "n", "mean_or_ppl", "sd", "t_or_maxxn", "sign_agree"],
            resuming, lambda r: int(r[0]) <= last_ep)
        epochs_fh, ep_w = T.open_log(
            os.path.join(run_dir, "epochs.csv"),
            ["epoch", "train_loss", "val_loss", "macro", "sd", "seconds"] + list(d.findings),
            resuming, lambda r: int(r[0]) <= last_ep)
        extra = ExtraScores(d.findings, va_ids, tl_path)
        scores_fh, scores_w = T.open_log(os.path.join(run_dir, "scores.csv"), extra.header,
                                         resuming, lambda r: int(r[0]) <= last_ep)
    ctx_stem = net.enc.conv1 if isinstance(getattr(net.enc, "conv1", None), M.ContextStem) else None
    if ctx_stem is not None and rank == 0:
        ctx_fh, ctx_w = T.open_log(os.path.join(run_dir, "context.csv"), T.CONTEXT_LOG_HEADER,
                                   resuming, lambda r: int(r[0]) <= last_ep)
        if not resuming:
            ctx_w.writerow(["-1"] + T.context_stats(ctx_stem)); ctx_fh.flush()   # step 0
    print(f"run {run_id} | {dev_type} x {world} | train {len(tr_ids)} val {len(va_ids)} | "
          f"params {manifest['params']:,}")
    print(f"  expect step-0 train {exp_train:.6f}, val {exp_val:.6f}, floor {floor:.6f}")
    print(f"  epoch lines: train loss, val loss and val macro, all against the training labels "
          f"({os.path.basename(tl_path) if tl_path else 'labels_v1.csv'}); epochs.csv and scores.csv keep every key")

    # Progress in studies consumed by all processes, as train.py counts it on one.
    n_tr = max(1, len(tr_ids))
    total_studies = args.epochs * n_tr
    checked = resuming
    t_start = time.time()
    pv = yv = wv = None
    last_macro = None

    for ep in range(start_ep, args.epochs):
        T.seed_dropout(args, ep, rank)
        t_ep = time.time()
        run_loss = run_w = 0.0
        opt.zero_grad(set_to_none=True)
        acc_loss_w, acc_w, acc_imgs, seen_local, seen = [], 0.0, 0, 0, 0
        step_S = step_K = 0
        t_prev = t_win = time.time()
        wait = 0.0

        for raw in tr_batcher.epoch(ep):
            wait += time.time() - t_prev
            step_S, step_K = raw["S"], raw["K"]      # constant within a step, empty item included
            if not raw.get("empty"):
                b = T.to_device(raw, dev, args.degrade_mm, args.img_px)
                with torch.autocast(device_type=dev_type, enabled=args.amp):
                    if checked:
                        logits, loss, ws = T.forward_loss(net, b)
                        net_attn_dev = 0.0
                    else:
                        logits, loss, ws, net_attn_dev = T.forward_loss(net, b, attn=True)

                lv = float(loss.detach())
                if not checked:
                    # train.py's step-0 checks, on this process's first micro-batch.
                    want = L.constant_prior_loss(raw["y"], raw["w"], prior=prior)
                    if abs(lv - want) > L.STEP0_TOL:
                        raise RuntimeError(
                            f"step-0 loss {lv:.6f} != {want:.6f} on these {raw['B']} studies "
                            f"(tol {L.STEP0_TOL}). The head bias, the soft targets or the mask "
                            f"is wrong. Attention is uniform at q=0, so this number is forced.")
                    if net_attn_dev > 1e-6:
                        raise RuntimeError(
                            f"step-0 attention deviates from uniform by {net_attn_dev:.3e}; "
                            f"with q = 0 every score is 0 and the softmax must be exactly 1/n")
                    print(f"  step-0 loss {lv:.6f} vs prior {want:.6f} OK | "
                          f"attn dev from 1/n {net_attn_dev:.2e} | population ref {exp_train:.6f}")
                    checked = True
                fl = L.soft_target_entropy(raw["y"], raw["w"])
                if lv < fl - 1e-6:
                    raise RuntimeError(f"loss {lv:.6f} is below this batch's soft-target "
                                       f"entropy floor {fl:.6f}; that is impossible")

                scaler.scale(loss * ws).backward()
                acc_loss_w.append(lv * float(ws.detach())); acc_w += float(ws.detach())
                acc_imgs += raw["imgs"].shape[0]
                seen_local += raw["B"]

            if raw["last_of_step"]:
                t_sync = time.time()
                g_loss_w, g_w, g_imgs, g_seen = sum_step(
                    params, [sum(acc_loss_w), acc_w, acc_imgs, seen_local], world, dev)
                if world == 1:
                    g_loss_w = sum(acc_loss_w)        # train.py's own float, bit for bit
                sync = time.time() - t_sync
                seen += int(round(g_seen))
                scaler.unscale_(opt)
                for p_ in net.parameters():
                    if p_.grad is not None:
                        p_.grad /= max(g_w, 1.0)
                gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0))
                frac = min(1.0, (ep * n_tr + seen) / total_studies)
                mult = T.lr_mult(frac, args.warmup_frac, args.hold_frac)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * mult
                lr = opt.param_groups[-1]["lr"]
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                run_loss += g_loss_w; run_w += g_w
                step += 1
                if dev_type == "cuda":
                    torch.cuda.synchronize(dev)
                t_now = time.time()
                if rank == 0:
                    if step % 25 == 0:
                        steps_fh.flush()
                    steps.writerow([step, ep, step_S, step_K, tr_batcher.mode, int(round(g_imgs)),
                                    f"{lr:.3e}", f"{g_loss_w/max(g_w,1):.6f}",
                                    f"{gn:.4f}", f"{float(scaler.get_scale()):.1f}",
                                    f"{t_now-t_win:.3f}", f"{wait:.3f}", f"{sync:.3f}"])
                t_win, wait = t_now, 0.0
                acc_loss_w, acc_w, acc_imgs, seen_local = [], 0.0, 0, 0
                if args.max_steps and step >= args.max_steps:
                    break
            t_prev = time.time()
        hit_cap = bool(args.max_steps and step >= args.max_steps)

        if not bn_frozen:
            average_bn_stats(net, world)            # every validation shard sees the same statistics
        check_in_sync(net, world, dev)
        acc = A.Accumulator(d.findings) if args.attn_log and args.head == "kneemil" else None
        pv_r, yv_r, wv_r, vl_r = T.evaluate(net, va_batcher, dev, acc, args.degrade_mm, args.img_px)
        if acc is not None and len(acc.rows) != len(va_shard):
            raise RuntimeError(f"attention rows {len(acc.rows)} != validation studies {len(va_shard)}; "
                               f"the gather needs one row per study")
        pv, yv, wv, val_loss, rows = gather_validation(pv_r, yv_r, wv_r, vl_r,
                                                       acc.rows if acc is not None else None,
                                                       len(va_ids), world)
        if dev_type == "cuda":
            peak = torch.tensor([torch.cuda.max_memory_allocated(dev) / 2**30], device=dev)
            peaks = [torch.zeros_like(peak) for _ in range(world)]
            if world > 1:
                dist.all_gather(peaks, peak)
            else:
                peaks = [peak]
            torch.cuda.reset_peak_memory_stats(dev)

        if rank == 0:
            if acc is not None:
                acc.rows = rows
                sm = acc.summary()
                for a_, b_, ax in [("Medial OA", "Lateral OA", "col"),
                                   ("Medial OA", "Lateral OA", "row"),
                                   ("Medial OA", "Lateral OA", "stack"),
                                   ("Medial Meniscus", "Lateral Meniscus", "col"),
                                   ("Medial Meniscus", "Lateral Meniscus", "stack"),
                                   ("Effusion", "Synovitis", "col"),
                                   ("ACL", "MCL", "col")]:
                    c = acc.contrast(a_, b_, ax)
                    if c:
                        attn_w.writerow([ep, f"{a_} vs {b_}", ax, c["n"],
                                         f"{c['mean']:.6f}", f"{c['sd']:.6f}",
                                         f"{c['t']:.3f}", f"{c['agree']:.4f}"])
                for i, f_ in enumerate(d.findings):
                    attn_w.writerow([ep, f_, "sharpness", len(acc.rows),
                                     f"{sm['ppl_frac'][i]:.6f}", "",
                                     f"{sm['max_x_n'][i]:.3f}", ""])
                attn_fh.flush()
            sc = S.score((yv >= 0.5).astype(int), pv, np.zeros(len(yv), int))
            if ep == 0:
                print(f"  step-0-ish val loss on labels_v1 {val_loss:.6f} (expect ~{exp_val:.6f}; a sanity check)")
            ep_w.writerow([ep, f"{run_loss/max(run_w,1):.6f}", f"{val_loss:.6f}",
                           f"{sc['macro']:.6f}", f"{sc['sd']:.6f}",
                           f"{time.time()-t_ep:.1f}"]
                          + [f"{sc['per_column'].get(c, float('nan')):.6f}" for c in d.findings])
            epochs_fh.flush()
            xrows, _ = extra.rows(ep, pv, wv)
            for r_ in xrows:
                scores_w.writerow(r_)
            scores_fh.flush()
            # Put every step row on disk before the checkpoint that a resume starts from. The rows are
            # otherwise flushed every 25 steps, and when torchrun kills the processes (a crash in any one
            # ends all of them) the rest are lost; a resume does not replay a finished epoch, so those
            # rows would be missing for good.
            steps_fh.flush()
            if ctx_stem is not None:
                row = T.context_stats(ctx_stem)
                ctx_w.writerow([ep] + row); ctx_fh.flush()
                print(f"  context: neighbour/centre weight size {row[0]}, z-1 vs z+1 correlation {row[4]}")
            T.atomic_savez(os.path.join(run_dir, "oof.npz"), p=pv, y=yv, w=wv, epoch=ep,
                           studies=np.array(va_ids), findings=np.array(d.findings))
            T.atomic_save({"epoch": ep, "step": step, "model": net.state_dict(),
                           "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                           "manifest": manifest, "torch_rng": torch.get_rng_state(),
                           "cuda_rng": torch.cuda.get_rng_state_all() if dev_type == "cuda" else None},
                          os.path.join(run_dir, f"ckpt_e{ep}.pt"))
            if args.keep_ckpt == "last":
                for e_old, p_old in T.checkpoints(run_dir):
                    if e_old < ep:
                        os.remove(p_old)
            if dev_type == "cuda":
                cap = torch.cuda.get_device_properties(dev).total_memory / 2**30
                if max(float(g) for g in peaks) > 0.9 * cap:
                    print(f"  WARNING peak CUDA memory per card this epoch: "
                          + " ".join(f"{float(g):.2f}G" for g in peaks) + f" of {cap:.1f}G")
            # One line per epoch, every number against the training labels: train loss on the training
            # studies, val loss and macro on the validation studies. Without --train-labels those labels
            # are labels_v1, which val_loss and sc already use.
            t_loss, t_macro = extra.train_labels if extra.train_labels else (val_loss, float(sc["macro"]))
            last_macro = t_macro
            done_eps = ep - start_ep + 1
            eta = time.gmtime(time.time() + (time.time() - t_start) / done_eps * (args.epochs - 1 - ep))
            print(f"[{run_id}] epoch {ep}/{args.epochs - 1} | train loss {run_loss/max(run_w,1):.4f} | "
                  f"val loss {t_loss:.4f} | val macro {t_macro:.4f} | {time.time()-t_ep:.0f} s | "
                  f"ETA {time.strftime('%H:%M', eta)} UTC")
        if world > 1:
            dist.barrier()                          # the checkpoint is on disk before anyone goes on
        if args.precise_bn and ep == args.epochs - 1 and not hit_cap:
            precise_bn_phase(ep)
        if hit_cap:
            print(f"  stopping at --max-steps {args.max_steps}")
            break

    if rank == 0:
        if args.epochs > 0 and pv is not None:
            T.atomic_savez(os.path.join(run_dir, "oof.npz"), p=pv, y=yv, w=wv,
                           studies=np.array(va_ids), findings=np.array(d.findings))
        steps_fh.close(); epochs_fh.close(); scores_fh.close()
        if ctx_stem is not None:
            ctx_fh.close()
        tail = f" | final val macro (training labels) {last_macro:.4f}" if last_macro is not None else ""
        print(f"done in {(time.time()-t_start)/60:.1f} min -> {run_dir}{tail}")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
