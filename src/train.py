"""Train one fold of the KneeMIL model (or the StandardMIL baseline with --head standard).

Usage:
    python src/train.py --fold 0 --device mps
    python src/train.py --fold 0 --overfit 8          # check that gradients reach the encoder
    python src/train.py --run-id f0_x --resume --keep-ckpt last
    KNEE_MM_PER_PX=0.375 python src/train.py --fold 0   # train on the 0.375 mm cache

Each run writes manifest.json, steps.csv, epochs.csv, attention.csv, oof.npz (the out-of-fold
validation predictions) and the checkpoints to runs/<run-id>/. Metrics go to CSV files because
Kaggle truncates long cell output.

The run checks itself. At step 0 the loss must equal the constant-prior loss of the same studies,
because the head bias is logit(mean target) and the attention starts uniform; any other value
means the head bias, the soft targets or the mask is wrong. No loss may fall below the
soft-target entropy floor. With --overfit 8 the loss must fall toward that floor; a flat loss
means gradients do not reach the encoder.

--resume continues from the newest readable checkpoint at the next epoch boundary. Every data
draw comes from (seed, epoch), so the restarted epoch replays the same studies, windows and
augmentation (CUDA results are not bit-identical: cuDNN is not deterministic). It refuses a
changed split, cache geometry or command, except for --resume, --keep-ckpt, --workers and
--prefetch.
Keep every tensor float32: MPS has no float64.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import losses as L
import model as M
import normalise as N
import preprocess as P
import attn as A
import scoring as S

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pick_device(name):
    """`name`, or for 'auto' the first available of cuda, mps and cpu."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def lr_mult(frac, warmup_frac, hold_frac=0.0):
    """
    Learning-rate multiplier on every group's base rate, given the fraction `frac` of the run done.

    warmup  linear ramp over the first `warmup_frac` of the run
    hold    the peak, until `hold_frac` of the run is done
    decay   cosine from the peak to zero over the remainder

    hold_frac=0 gives plain warmup plus cosine decay. A hold moves the weights further for the
    same number of steps.
    """
    warm = min(1.0, frac / max(warmup_frac, 1e-9))
    if frac < hold_frac:
        return warm
    decay = 0.5 * (1.0 + math.cos(math.pi * (frac - hold_frac) / max(1.0 - hold_frac, 1e-9)))
    return warm * decay


_CKPT = re.compile(r"^ckpt_e(\d+)\.pt$")

# Flags that may differ between the original command and a resumed one. None of them changes
# the maths or the data order: the Batcher's plan depends on the seed, never on the threads.
RESUME_FREE_ARGS = ("resume", "keep_ckpt", "workers", "prefetch")


def checkpoints(run_dir):
    """[(epoch, path)] of the checkpoints in a run folder, newest epoch first."""
    if not os.path.isdir(run_dir):
        return []
    found = [(int(m.group(1)), os.path.join(run_dir, f))
             for f in os.listdir(run_dir) if (m := _CKPT.match(f))]
    return sorted(found, reverse=True)


def load_resume_point(run_dir):
    """The newest checkpoint that loads and holds every training key, or None. A file that fails
    to load is reported and skipped, so a damaged newest checkpoint falls back to the one before it."""
    for ep, path in checkpoints(run_dir):
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:                      # noqa: BLE001 -- any unreadable file
            print(f"  resume: {os.path.basename(path)} does not load ({type(e).__name__}: {e}); "
                  f"trying the previous checkpoint")
            continue
        need = ("epoch", "step", "model", "opt", "scaler", "manifest")
        if isinstance(ck, dict) and all(k in ck for k in need) and int(ck["epoch"]) == ep:
            return ck
        print(f"  resume: {os.path.basename(path)} is not a full training checkpoint; skipped")
    return None


def argv_mismatch(saved, current, defaults=None):
    """Flag names whose values differ between two argv dicts, ignoring RESUME_FREE_ARGS.
    Both go through JSON first, so they compare as manifest.json stores them (a tuple equals a list).

    `defaults` is the parser's default per flag. A flag missing from the saved argv was added to
    the parser after the run started. At its default it cannot have changed the run, so it is not
    a mismatch; otherwise every new flag would block the resume of every run in progress. At any
    other value it is a mismatch."""
    s, c = json.loads(json.dumps(saved)), json.loads(json.dumps(current))
    d = json.loads(json.dumps(defaults or {}))
    return sorted(k for k in set(s) | set(c)
                  if k not in RESUME_FREE_ARGS and s.get(k, "<absent>") != c.get(k, "<absent>")
                  and not (k not in s and k in d and c.get(k) == d[k]))


def open_log(path, header, resume, keep):
    """
    Open a CSV log; return (file, csv.writer). Fresh: truncate and write the header. Resume: keep
    the header and the rows where keep(row) is True, then append. The dropped rows belong to the
    interrupted epoch, which the resumed run trains again.
    """
    if resume and os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline="") as fh:
            rows = list(csv.reader(fh))
        kept = [rows[0]] + [r for r in rows[1:] if r and keep(r)]
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as fh:
            csv.writer(fh).writerows(kept)
        os.replace(tmp, path)
        if len(rows) != len(kept):
            print(f"  resume: {os.path.basename(path)} dropped {len(rows) - len(kept)} rows "
                  f"of the interrupted epoch")
        fh = open(path, "a", newline="")
        return fh, csv.writer(fh)
    fh = open(path, "w", newline="")
    w = csv.writer(fh)
    w.writerow(header)
    return fh, w


def atomic_save(obj, path):
    """torch.save to a temporary name, then rename. A crash while writing leaves the previous
    file intact and a .tmp behind, never a truncated file under the real name."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_savez(path, **arrays):
    """np.savez with the same write-then-rename protection as atomic_save."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def degrade_input(x, mm, base=0.45):
    """
    Remove detail finer than `mm` while keeping the pixel grid: antialiased bilinear down, bilinear up.

    A diagnostic for the effect of input resolution on the 0.45 mm cache, not a model to submit:
    infer.load_model refuses a checkpoint trained with it. Down-then-up keeps the pixel scale and
    the feature map size; only the detail in the image changes. `x` is [N, C, H, W]; `base` is the
    cache's pixel size in mm, and at mm <= base the input is returned unchanged.
    """
    if not mm or mm <= base:
        return x
    side = x.shape[-1]
    small = max(8, int(round(side * base / mm)))
    lo = torch.nn.functional.interpolate(x, size=(small, small), mode="bilinear", antialias=True,
                                         align_corners=False)
    return torch.nn.functional.interpolate(lo, size=(side, side), mode="bilinear", align_corners=False)


def to_device(batch, dev, degrade_mm=0.0, img_px=0):
    """One Batcher micro-batch as tensors on `dev`, with the optional blur and resize applied."""
    t = lambda a, d: torch.as_tensor(a, dtype=d, device=dev)
    imgs = t(batch["imgs"], torch.float32)
    if degrade_mm:
        imgs = degrade_input(imgs, degrade_mm)
    if img_px:
        imgs = M.resize_input(imgs, img_px)      # after the blur, before the model; identity at the cache's side
    return dict(imgs=imgs, valid=t(batch["valid"], torch.bool),
                plane=t(batch["plane"], torch.long), fat=t(batch["fat"], torch.long),
                tcode=t(batch["tcode"], torch.float32),
                tfrac=t(batch["tfrac"], torch.float32),
                study_of_img=t(batch["study_of_img"], torch.long),
                y=t(batch["y"], torch.float32), w=t(batch["w"], torch.float32),
                B=batch["B"])


def forward_loss(net, b, attn=False):
    """(logits, loss, weight sum) for one micro-batch. With attn=True, also the largest deviation
    of the attention from its forced step-0 distribution (uniform without a cell bias)."""
    out = net(b["imgs"], b["valid"], b["plane"], b["fat"], b["tcode"],
              b["study_of_img"], b["B"], return_attn=attn, tfrac=b["tfrac"])
    logits, dev = out if attn else (out, 0.0)
    loss, ws = L.masked_bce(logits, b["y"], b["w"])
    return (logits, loss, ws, dev) if attn else (logits, loss, ws)


@torch.no_grad()
def evaluate(net, batcher, dev, acc=None, degrade_mm=0.0, img_px=0):
    """Score every study of `batcher` once; return (P, Y, W, weighted mean loss).

    `acc` is an optional attn.Accumulator. Filling it costs one extra softmax read per study."""
    net.eval()
    P_all, Y_all, W_all, tot, wtot = [], [], [], 0.0, 0.0
    for raw in batcher.epoch(0):
        b = to_device(raw, dev, degrade_mm, img_px)
        if acc is None:
            logits, loss, ws = forward_loss(net, b)
        else:
            aw = []
            logits = net(b["imgs"], b["valid"], b["plane"], b["fat"], b["tcode"],
                         b["study_of_img"], b["B"], attn_out=aw, tfrac=b["tfrac"])
            loss, ws = L.masked_bce(logits, b["y"], b["w"])
            keep = b["valid"].nonzero(as_tuple=True)[0].cpu().numpy()
            pl, tf, st = raw["plane"][keep], raw["tfrac"][keep], raw["study_of_img"][keep]
            for bi, w_ in enumerate(aw):
                r = np.where(st == bi)[0]
                if len(r):
                    acc.add(w_.float().cpu().numpy(), pl[r], tf[r])
        tot += float(loss) * float(ws); wtot += float(ws)  # no-grad context
        P_all.append(torch.sigmoid(logits.float()).cpu().numpy())
        Y_all.append(raw["y"]); W_all.append(raw["w"])
    net.train()
    return (np.concatenate(P_all), np.concatenate(Y_all),
            np.concatenate(W_all), tot / max(wtot, 1.0))


def file_md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def apply_train_labels(labels, tr_ids, path):
    """
    Replace the labels of the training studies with the rows of another label file, in place.

    Validation keeps its labels, so the validation macro stays comparable with runs on the default
    labels (scripts/compare_oof.py refuses two runs scored against different labels). Typical input:
    a severity-aware file from scripts/build_labels_severity.py.

    `labels` is KneeData.labels (StudyInstanceUID index, finding columns). Returns {column: cells
    changed among the training studies}. Raises ValueError when the columns differ or a training
    study is missing, rather than training on a silent mix.
    """
    new = pd.read_csv(path).set_index("StudyInstanceUID")
    if list(new.columns) != list(labels.columns):
        raise ValueError(f"{path}: columns {list(new.columns)} differ from the training labels {list(labels.columns)}")
    missing = [s for s in tr_ids if s not in new.index]
    if missing:
        raise ValueError(f"{path}: {len(missing)} training studies missing (first {missing[0]})")
    before = labels.loc[tr_ids].to_numpy(copy=True)
    labels.loc[tr_ids] = new.loc[tr_ids, labels.columns].to_numpy()
    after = labels.loc[tr_ids].to_numpy()
    return {c: int(n) for c, n in zip(labels.columns, (before != after).sum(0)) if n}


CONTEXT_LOG_HEADER = ["epoch", "side_over_centre", "prev_norm", "next_norm", "centre_norm",
                      "corr_prev_next", "median_filter_corr"]


def context_stats(stem):
    """
    How much a split 2.5D stem (model.ContextStem) uses the neighbour slices, as one context.csv row.

    side_over_centre   |side weights| / |centre weights|. 0 at step 0; near 0 at the end means the
                       model ignored the neighbours.
    corr_prev_next     correlation of the z-1 and z+1 weight grids over all filters. Positive: the
                       neighbours are added (smoothing along z). Negative: they are subtracted
                       (detectors of where a structure starts or ends).
    median_filter_corr the same correlation per filter, median over filters.
    """
    c = stem.centre.weight.detach().float().cpu()
    s = stem.side.weight.detach().float().cpu()
    prev, nxt = s[:, 0].flatten(1), s[:, 1].flatten(1)

    def corr(a, b):
        a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
        den = a.norm(dim=-1) * b.norm(dim=-1)
        return (a * b).sum(-1) / den.clamp_min(1e-12), den > 0
    pooled, ok = corr(prev.flatten()[None], nxt.flatten()[None])
    per, ok_f = corr(prev, nxt)
    return [f"{float(s.norm() / c.norm().clamp_min(1e-12)):.6f}", f"{float(prev.norm()):.6f}",
            f"{float(nxt.norm()):.6f}", f"{float(c.norm()):.6f}",
            f"{float(pooled[0]):.4f}" if bool(ok[0]) else "nan",
            f"{float(per[ok_f].median()):.4f}" if bool(ok_f.any()) else "nan"]


def param_groups(net, args):
    """
    AdamW parameter groups by role: encoder, cell bias, token mixer, context stem and readout.

    One rate cannot serve them all. The pretrained encoder wants a small rate and the randomly
    initialised readout a large one. A zero-initialised scalar such as the cell bias moves at most
    sum(lr) over the run (about 0.3 at the default rate), far short of the O(1) it needs.

    Each group carries its own `base_lr`, which the schedule multiplies. With the default flags
    every base_lr is args.lr, so the optimiser behaves exactly like a single group.
    """
    enc, cell, mix, rest, nodecay, ctx = [], [], [], [], [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if args.wd_exempt_1d and p.ndim <= 1:
            nodecay.append((n, p)); continue
        # The zero-initialised neighbour weights of a split 2.5D stem (model.ContextStem). Checked
        # before "enc." because they live inside the encoder but must not get the encoder rate:
        # at an encoder rate such as 2e-5 they would barely leave zero.
        if n.startswith("enc.conv1.side."):
            ctx.append(p); continue
        if n.startswith("enc."):
            enc.append(p)
        elif n == "cell_bias":
            cell.append(p)
        elif n.startswith("mixer."):
            mix.append(p)
        else:
            rest.append(p)
    lr_e = args.lr if args.lr_encoder is None else args.lr_encoder
    lr_c = args.lr if args.lr_cell_bias is None else args.lr_cell_bias
    g = []
    if enc:  g.append(dict(params=enc,  base_lr=lr_e,    weight_decay=args.weight_decay, tag="encoder"))
    # No weight decay on the cell bias: it is a spatial prior, not a weight, and decay would pull
    # it back toward zero, against its seed. At a cell-bias rate of 1e-2 decay would dominate.
    if cell: g.append(dict(params=cell, base_lr=lr_c,    weight_decay=0.0, tag="cell_bias"))
    # The token mixer has its own group, at the readout rate unless --lr-mixer is given.
    if mix:  g.append(dict(params=mix,  base_lr=args.lr_mixer or args.lr, weight_decay=args.weight_decay, tag="mixer"))
    if ctx:  g.append(dict(params=ctx,  base_lr=args.lr if args.lr_ctx is None else args.lr_ctx,
                           weight_decay=args.weight_decay, tag="context"))
    if rest: g.append(dict(params=rest, base_lr=args.lr, weight_decay=args.weight_decay, tag="readout"))
    if nodecay:
        # 1-D params keep the readout rate unless they are the cell bias.
        g.append(dict(params=[p for n, p in nodecay if n != "cell_bias"],
                      base_lr=args.lr, weight_decay=0.0, tag="no-decay"))
        cb = [p for n, p in nodecay if n == "cell_bias"]
        if cb:
            g.append(dict(params=cb, base_lr=lr_c, weight_decay=0.0, tag="cell_bias"))
    g = [x for x in g if len(x["params"])]
    for x in g:
        x["lr"] = x["base_lr"]                      # AdamW needs lr present at construction
    return g


def augment_kwargs(args, ap):
    """Batcher augmentation kwargs from the --aug-* flags; exits through `ap.error` on a bad value.
    The defaults give the loader's standard augmentation: rigid transform on every series, gain
    0.85-1.15, no brightness/contrast."""
    try:
        lo, hi = (float(v) for v in args.aug_gain.split(","))
    except ValueError:
        ap.error(f"--aug-gain {args.aug_gain!r}: expected lo,hi")
    if not (0.0 < lo <= hi and 0.0 < args.aug_geom_p <= 1.0 and args.aug_bc >= 0.0 and 0.0 <= args.aug_bc_p <= 1.0):
        ap.error("--aug-gain needs 0 < lo <= hi, --aug-geom-p in (0, 1], --aug-bc >= 0, --aug-bc-p in [0, 1]")
    return dict(geom_p=args.aug_geom_p, gain=(lo, hi),
                bc=(args.aug_bc, args.aug_bc_p) if args.aug_bc > 0 else None)


def check_head_args(args, ap):
    """Exit through `ap.error` on a --drop-path outside [0, 1) or a KneeMIL-only option under --head standard."""
    if not 0.0 <= args.drop_path < 1.0:
        ap.error(f"--drop-path {args.drop_path:g}: must be in [0, 1)")
    if args.head == "standard" and (args.cell_bias or args.mixer_layers or args.label_heads > 1
                                    or args.per_label_values or args.ctx_init == "centre"):
        ap.error("--head standard has no cell bias, token mixer, label heads, per-label values or split stem")


def build_net(args, head_bias):
    """The model the flags describe (KneeMIL or StandardMIL) on the CPU, channels-last under --channels-last."""
    if args.head == "standard":
        net = M.StandardMIL(backbone=args.backbone, pretrained=not args.no_pretrained,
                            weights=args.encoder_weights or None, in_chans=2 * args.slice_ctx + 1,
                            head_bias=head_bias, drop_path=args.drop_path)
    else:
        net = M.KneeMIL(backbone=args.backbone, pretrained=not args.no_pretrained,
                        weights=args.encoder_weights or None,
                        cell_bias=args.cell_bias,
                        cell_bias_scale=args.cell_bias_scale,
                        in_chans=2 * args.slice_ctx + 1,
                        mixer_layers=args.mixer_layers, mixer_heads=args.mixer_heads,
                        mixer_scope=args.mixer_scope, mixer_rel_bias=not args.no_mixer_rel_bias,
                        mixer_dropout=args.mixer_dropout, label_heads=args.label_heads,
                        per_label_values=args.per_label_values, ctx_init=args.ctx_init,
                        head_bias=head_bias, drop_path=args.drop_path)
    return net.to(memory_format=torch.channels_last) if args.channels_last else net


def seed_dropout(args, ep, rank=0):
    """Seed torch's random stream for the training-time noise (the standard head's dropout, the
    encoder's drop path) from (seed, epoch, rank). Each process then draws different masks, and a
    resumed run replays the same ones. A run with neither noise source does not touch the stream."""
    if args.head == "standard" or args.drop_path > 0:
        torch.manual_seed(int(np.random.SeedSequence([args.seed, ep, rank]).generate_state(1)[0]))


@torch.no_grad()
def precise_bn(net, batcher, dev, epoch_idx, amp, all_reduce=None, degrade_mm=0.0, img_px=0):
    """
    Set every BatchNorm's running statistics to the exact mean and unbiased variance of its input
    over one pass of `batcher` (PreciseBN). BatchNorm layers run in training mode, everything else in
    eval mode, and no weight changes. With `all_reduce`, the sums of all processes are combined
    first, so every process ends with the same statistics. Returns the images this process fed.
    """
    bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    dev_type = str(dev).split(":")[0]
    acc = torch.float32 if dev_type == "mps" else torch.float64      # MPS has no float64
    sums = {m: None for m in bns}

    # Per layer: [sum per channel, sum of squares per channel, elements per channel].
    def hook(m, inp):
        x = inp[0].detach().float()
        dims = [0] + list(range(2, x.ndim))
        s = torch.cat([x.sum(dims, dtype=acc), (x * x).sum(dims, dtype=acc),
                       torch.tensor([x.numel() / x.shape[1]], dtype=acc, device=x.device)])
        sums[m] = s if sums[m] is None else sums[m] + s

    handles = [m.register_forward_pre_hook(hook) for m in bns]
    net.eval()
    for m in bns:
        m.train()
    n_img = 0
    try:
        for raw in batcher.epoch(epoch_idx):
            if raw.get("empty"):
                continue
            b = to_device(raw, dev, degrade_mm, img_px)
            with torch.autocast(device_type=dev_type, enabled=amp):
                net(b["imgs"], b["valid"], b["plane"], b["fat"], b["tcode"], b["study_of_img"], b["B"],
                    tfrac=b["tfrac"])
            n_img += int(raw["valid"].sum())
    finally:
        for h in handles:
            h.remove()
        net.train()
    # Zeros for a layer this process never reached, so every process reduces a vector of the same length.
    flat = torch.cat([sums[m] if sums[m] is not None
                      else torch.zeros(2 * m.num_features + 1, dtype=acc, device=m.running_mean.device)
                      for m in bns])
    if all_reduce is not None:
        all_reduce(flat)
    off = 0
    for m in bns:
        c = m.num_features
        s1, s2, n = flat[off:off + c], flat[off + c:off + 2 * c], flat[off + 2 * c]
        off += 2 * c + 1
        if float(n) < 2:
            continue
        mean = s1 / n
        var = (s2 / n - mean * mean).clamp_min(0.0) * n / (n - 1)
        m.running_mean.copy_(mean.to(m.running_mean.dtype))
        m.running_var.copy_(var.to(m.running_var.dtype))
    return n_img


def main():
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
    args = ap.parse_args()
    arg_defaults = vars(ap.parse_args([]))
    if args.aug_shift_px < 0 or args.aug_rot_deg < 0 or not 0.0 <= args.aug_scale < 1.0:
        ap.error("--aug-shift-px and --aug-rot-deg must be >= 0, --aug-scale in [0, 1)")
    geom = ((args.aug_shift_px, args.aug_scale, args.aug_rot_deg)
            if (args.aug_shift_px or args.aug_scale or args.aug_rot_deg) else None)
    if args.degrade_mm and N.MM_PER_PX != 0.45:
        ap.error("--degrade-mm is a diagnostic of the 0.45 mm cache only")
    if args.degrade_mm and args.degrade_mm <= 0.45:
        ap.error("--degrade-mm must be above the cache's 0.45 mm (or 0 for off)")
    if args.ctx_init == "centre" and (args.slice_ctx != 1 or args.backbone != M.RADIMAGENET_R50):
        ap.error("--ctx-init centre needs --slice-ctx 1 and --backbone radimagenet_resnet50")
    if args.resume and not args.run_id:
        ap.error("--resume needs --run-id: the default run id contains the start time")
    if args.resume and args.lr_find:
        ap.error("--resume does not apply to --lr-find, which writes no checkpoints")
    if args.precise_bn:
        ap.error("--precise-bn runs in train_ddp.py (one process works too)")
    aug = augment_kwargs(args, ap)
    check_head_args(args, ap)

    dev = pick_device(args.device)

    # Resolve the image budget before anything reads it. It is a total across cards; the
    # default keeps 160 images per card so the BatchNorm statistics match a single-card run.
    n_gpu = torch.cuda.device_count() if dev == "cuda" else 0
    use_mg = bool(args.multi_gpu and n_gpu > 1)
    if not args.img_budget:
        args.img_budget = 160 * (n_gpu if use_mg else 1)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    run_id = args.run_id or f"f{args.fold}_{args.folds_file.split('.')[0]}_{int(time.time())}"
    run_dir = os.path.join(_REPO, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    resume_ck = None
    if args.resume:
        for f in os.listdir(run_dir):
            if f.endswith(".tmp"):                  # a write the last process did not finish
                os.remove(os.path.join(run_dir, f))
        resume_ck = load_resume_point(run_dir)
        if resume_ck is None:
            print(f"  resume: no checkpoint in {run_dir}, starting fresh")
        else:
            print(f"  resume: from ckpt_e{resume_ck['epoch']}.pt (step {resume_ck['step']}), "
                  f"continuing at epoch {resume_ck['epoch'] + 1}")

    d = D.KneeData()

    if args.shuffle_labels:
        # Negative control: permute which study carries which label vector. The images no
        # longer predict the labels, so the validation macro must land at chance. A
        # permutation keeps every marginal (column prevalences, correlations between columns,
        # the head bias), so the step-0 check still passes. The training loss can still fall
        # by memorisation; only the validation macro shows a leak.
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
    if args.overfit:
        tr_ids = tr_ids[:args.overfit]; va_ids = tr_ids

    train_labels_md5 = None
    if args.train_labels:
        if args.shuffle_labels:
            ap.error("--train-labels and --shuffle-labels together are not supported")
        tl_path = (args.train_labels if os.path.isabs(args.train_labels)
                   else os.path.join(_REPO, "data", args.train_labels))
        train_labels_md5 = file_md5(tl_path)
        changed = apply_train_labels(d.labels, tr_ids, tl_path)
        print(f"  training labels from {args.train_labels} (md5 {train_labels_md5}) on the "
              f"{len(tr_ids)} training studies; validation keeps labels_v1. Cells changed: "
              + (", ".join(f"{c} {n}" for c, n in changed.items()) or "none"))

    y_tr = d.labels.loc[tr_ids].values.astype(np.float64)
    y_va = d.labels.loc[va_ids].values.astype(np.float64)
    prior = y_tr.mean(0)
    exp_train = L.constant_prior_loss(y_tr)
    exp_val = L.constant_prior_loss(y_va, prior=prior)
    floor = L.soft_target_entropy(y_tr)

    net = build_net(args, M.head_bias_from_targets(y_tr)).to(dev)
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
    if args.train_K:
        print(f"  training K fixed at {args.train_K} (default: K ladder {D.K_LADDER}); "
              f"a series shorter than that gives all its slices")
    if geom is not None:
        # The Batcher already runs `--workers` threads, each warping its own study, so OpenCV's
        # own thread pool inside every warp only adds contention (about 2x the CPU time per
        # image, same output). macOS builds use GCD and ignore this call.
        import cv2
        cv2.setNumThreads(1)
        print(f"  geometry augmentation ON, per series: shift up to {args.aug_shift_px:g} px, "
              f"scale in [{1 - args.aug_scale:g}, {1 + args.aug_scale:g}], rotation up to "
              f"{args.aug_rot_deg:g} deg{' (off under --overfit)' if args.overfit else ''}; "
              f"validation unaugmented")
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

    # Replicate only the encoder across cards. The attention, the pooling and the head stay
    # on cuda:0, where they are about 1/20,000 of the FLOPs. This is not the one-card run at
    # a higher speed: each card computes BatchNorm statistics over its own shard, so compare
    # a two-card result only with another two-card result.
    if use_mg:
        net.data_parallel(range(n_gpu))
    print(f"  {n_gpu if use_mg else 1} card(s) | img-budget {args.img_budget} total, "
          f"{args.img_budget // max(1, n_gpu if use_mg else 1)} per card | "
          f"prefetch {args.prefetch} | workers {args.workers}")
    for n_, p_ in net.named_parameters():
        if p_.dtype == torch.float64:
            raise RuntimeError(f"{n_} is float64; MPS has no float64 at all")

    groups = param_groups(net, args)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    print("  optimiser groups: " + " | ".join(
        f"{g['tag']} {sum(p.numel() for p in g['params']):,}p lr {g['base_lr']:.2g}"
        f"{' wd0' if g['weight_decay'] == 0.0 else ''}" for g in groups))
    scaler = torch.amp.GradScaler(dev, enabled=args.amp)
    start_ep, step = 0, 0
    if resume_ck is not None:
        net.load_state_dict(resume_ck["model"])
        opt.load_state_dict(resume_ck["opt"])
        scaler.load_state_dict(resume_ck["scaler"])
        start_ep, step = int(resume_ck["epoch"]) + 1, int(resume_ck["step"])
        if resume_ck.get("torch_rng") is not None:
            torch.set_rng_state(resume_ck["torch_rng"])
        cuda_rng = resume_ck.get("cuda_rng")
        if dev == "cuda" and cuda_rng is not None:
            if len(cuda_rng) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_rng)
            else:
                print(f"  resume: checkpoint holds {len(cuda_rng)} CUDA random states, this "
                      f"machine has {torch.cuda.device_count()} cards; CUDA random state not restored")

    # --overfit fixes S and K and turns augmentation and shuffling off, so the model sees the
    # same bags every epoch. Otherwise a flat loss could not be told apart from gradients
    # that do not reach the encoder (for example, a zero-initialised w_out).
    tr_batcher = D.Batcher(d, tr_ids, args.img_budget, args.seed, True,
                           mode=args.mode, workers=args.workers,
                           prefetch=args.prefetch,
                           S=args.eval_S if args.overfit else None,
                           K=args.eval_K if args.overfit else (args.train_K or None),
                           augment=not args.overfit, shuffle=not args.overfit,
                           accum_images=args.accum_images, ctx=args.slice_ctx,
                           s_ladder=[int(s) for s in args.s_ladder.split(",")] if args.s_ladder else None,
                           geom=geom, **aug)
    va_batcher = D.Batcher(d, va_ids, args.img_budget, args.seed, False,
                           S=args.eval_S, K=args.eval_K, mode=args.mode,
                           workers=args.workers, prefetch=args.prefetch,
                           accum_images=args.img_budget, ctx=args.slice_ctx)

    # The range test scores one fixed held-out batch at every reading. The loss of each step's
    # own random batch varies about 10x more from step to step than it moves over 200 steps,
    # so it hides the elbow. On a fixed batch only the model changes between readings.
    lr_probe = None
    if args.lr_find or args.probe_every:
        pb = D.Batcher(d, va_ids[:args.lr_find_probe], args.img_budget, args.seed, False,
                       S=args.eval_S, K=args.eval_K, mode=args.mode,
                       workers=args.workers, prefetch=args.prefetch,
                       accum_images=args.img_budget)
        lr_probe = [to_device(r, dev, args.degrade_mm, args.img_px) for r in pb.epoch(0)]
        print(f"  lr-find: fixed probe batch of {len(va_ids[:args.lr_find_probe])} held-out "
              f"studies in {len(lr_probe)} micro-batches, evaluated every "
              f"{args.lr_find_every} steps")

    manifest = dict(run_id=run_id, argv=vars(args), device=dev,
                    torch=torch.__version__, timm=getattr(sys.modules.get("timm"), "__version__", None),
                    n_train=len(tr_ids), n_val=len(va_ids),
                    params=sum(p.numel() for p in net.parameters()),
                    expected_step0_train=exp_train, expected_step0_val=exp_val,
                    entropy_floor=floor, head_bias=prior.tolist(),
                    findings=d.findings, train_labels_md5=train_labels_md5,
                    geometry=N.P.geometry())
    if resume_ck is not None:
        saved = resume_ck["manifest"]
        bad = argv_mismatch(saved["argv"], vars(args), arg_defaults)
        bad += [k for k in ("n_train", "n_val", "params", "findings", "train_labels_md5")
                if json.loads(json.dumps(saved.get(k))) != json.loads(json.dumps(manifest[k]))]
        if N.P.manifest_mm(saved) != N.MM_PER_PX:           # a checkpoint of another pixel size
            bad.append("geometry")
        if bad:
            raise RuntimeError(
                f"--resume refused: {run_id} was started with a different command or split. "
                f"Differs: " + ", ".join(f"{k} (saved {saved['argv'].get(k, saved.get(k))!r}, "
                                         f"now {vars(args).get(k, manifest.get(k))!r})" for k in bad)
                + ". Use a new --run-id, or the original command.")
        # The saved manifest stays the run's record; each resume is appended to it.
        manifest = saved
        manifest.setdefault("resumes", []).append(dict(
            from_epoch=start_ep, step=step, torch=torch.__version__, device=dev,
            time=time.strftime("%Y-%m-%d %H:%M:%S")))
    if start_ep >= args.epochs:
        print(f"run {run_id} already holds all {args.epochs} epochs; nothing to train")
        return
    with open(os.path.join(run_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    # Every log is opened only after the resume checks pass, so a refused resume leaves the
    # run folder exactly as it found it (apart from unfinished .tmp writes).
    resuming = resume_ck is not None
    last_ep, last_step = start_ep - 1, step
    if lr_probe is not None:
        lrf, lrf_w = open_log(os.path.join(run_dir, "lrfind.csv"), ["step", "lr", "probe_loss"],
                              resuming, lambda r: int(r[0]) <= last_step)
    print(f"run {run_id} | {dev} | train {len(tr_ids)} val {len(va_ids)} | "
          f"params {manifest['params']:,}")
    print(f"  expect step-0 train {exp_train:.6f}, val {exp_val:.6f}, floor {floor:.6f}")

    # `seconds` is the whole optimiser step, from the end of the previous step: every
    # micro-batch of the accumulation window, the loader waits between them, and the optimiser
    # step. `wait_s` is the part of `seconds` spent blocked on the loader. On CUDA the step ends
    # with a synchronize, so queued GPU work counts in the step that launched it.
    steps_fh, steps = open_log(
        os.path.join(run_dir, "steps.csv"),
        ["step", "epoch", "S", "K", "mode", "images", "lr", "loss",
         "grad_norm", "scaler_scale", "seconds", "wait_s"],
        resuming, lambda r: int(r[1]) <= last_ep)
    attn_fh, attn_w = open_log(
        os.path.join(run_dir, "attention.csv"),
        ["epoch", "pair_or_label", "axis", "n", "mean_or_ppl", "sd", "t_or_maxxn", "sign_agree"],
        resuming, lambda r: int(r[0]) <= last_ep)
    epochs_fh, ep_w = open_log(
        os.path.join(run_dir, "epochs.csv"),
        ["epoch", "train_loss", "val_loss", "macro", "sd", "seconds"] + list(d.findings),
        resuming, lambda r: int(r[0]) <= last_ep)
    ctx_stem = net.enc.conv1 if isinstance(getattr(net.enc, "conv1", None), M.ContextStem) else None
    if ctx_stem is not None:
        ctx_fh, ctx_w = open_log(os.path.join(run_dir, "context.csv"), CONTEXT_LOG_HEADER,
                                 resuming, lambda r: int(r[0]) <= last_ep)
        if not resuming:
            ctx_w.writerow(["-1"] + context_stats(ctx_stem)); ctx_fh.flush()   # step 0

    # Progress is measured in studies consumed, which is exact. The number of optimiser steps
    # depends on the (S, K) draws, and an estimate of it that is wrong silently stretches the
    # warmup and stops the cosine short of zero.
    n_tr = max(1, len(tr_ids))
    total_studies = args.epochs * n_tr
    # The step-0 checks assert the untrained model's forced values (loss = constant prior,
    # uniform attention), so a resumed run skips them. The entropy-floor check runs every step.
    checked = resuming
    t_start = time.time()

    for ep in range(start_ep, args.epochs):
        seed_dropout(args, ep)
        t_ep, run_loss, run_w, acc_imgs = time.time(), 0.0, 0.0, 0
        opt.zero_grad(set_to_none=True)
        acc_loss_w, acc_w, seen, step_S, step_K = [], 0.0, 0, 0, 0
        t_prev = t_win = time.time()
        wait = 0.0

        for raw in tr_batcher.epoch(ep):
            wait += time.time() - t_prev
            b = to_device(raw, dev, args.degrade_mm, args.img_px)
            with torch.autocast(device_type=dev, enabled=args.amp):
                if checked:
                    logits, loss, ws = forward_loss(net, b)
                    net_attn_dev = 0.0
                else:
                    logits, loss, ws, net_attn_dev = forward_loss(net, b, attn=True)

            lv = float(loss.detach())
            if not checked:
                # Compare with the constant-prior loss of exactly the studies in this
                # micro-batch, not the population figure: a micro-batch holds 2-6 studies,
                # so the population figure differs from it by sampling noise alone.
                want = L.constant_prior_loss(raw["y"], raw["w"], prior=prior)
                if abs(lv - want) > L.STEP0_TOL:
                    raise RuntimeError(
                        f"step-0 loss {lv:.6f} != {want:.6f} on these {raw['B']} studies "
                        f"(tol {L.STEP0_TOL}). The head bias, the soft targets or the mask "
                        f"is wrong. Attention is uniform at q=0, so this number is forced.")
                # Check the forced attention directly. A bound on max|logit - b| would bound
                # |w_out| instead, which varies with the seed (about 0.03 to 0.08), so no
                # threshold on it is safe.
                if net_attn_dev > 1e-6:
                    raise RuntimeError(
                        f"step-0 attention deviates from uniform by {net_attn_dev:.3e}; "
                        f"with q = 0 every score is 0 and the softmax must be exactly 1/n")
                print(f"  step-0 loss {lv:.6f} vs prior {want:.6f} OK | "
                      f"attn dev from 1/n {net_attn_dev:.2e} | population ref {exp_train:.6f}")
                checked = True
            # This micro-batch's own floor, not the run-level one: a batch of 1-6 studies has
            # its own entropy, below the population figure about half the time, so even a
            # perfect model would fail a comparison with the population figure.
            fl = L.soft_target_entropy(raw["y"], raw["w"])
            if lv < fl - 1e-6:
                raise RuntimeError(f"loss {lv:.6f} is below this batch's soft-target "
                                   f"entropy floor {fl:.6f}; that is impossible")

            # Weight each micro-batch by its own w.sum(), not by 1/accum; the step divides by
            # the total weight below.
            scaler.scale(loss * ws).backward()
            acc_loss_w.append(lv * float(ws.detach())); acc_w += float(ws.detach())
            acc_imgs += raw["imgs"].shape[0]
            seen += raw["B"]
            step_S, step_K = raw["S"], raw["K"]      # constant within an accumulation window

            # The Batcher flags the last micro-batch of each accumulation window, so the
            # optimiser step boundary and the (S,K) draw boundary are the same event.
            if raw["last_of_step"]:
                scaler.unscale_(opt)
                for p_ in net.parameters():
                    if p_.grad is not None:
                        p_.grad /= max(acc_w, 1.0)
                gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0))
                frac = min(1.0, (ep * n_tr + seen) / total_studies)
                if args.lr_find:
                    # Log-uniform ramp from --lr-find-lo to --lr-find-hi over N steps. Read the
                    # answer at the elbow (the last rate before the loss stops falling), not at
                    # the minimum, which is about 10x too large.
                    t = min(1.0, step / max(args.lr_find - 1, 1))
                    mult = (args.lr_find_lo *
                            (args.lr_find_hi / args.lr_find_lo) ** t) / max(args.lr, 1e-12)
                else:
                    mult = lr_mult(frac, args.warmup_frac, args.hold_frac)
                # Scale each group's own base rate; one shared value would make the groups useless.
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * mult
                lr = opt.param_groups[-1]["lr"]          # the readout rate, for the log
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                _every = args.probe_every or args.lr_find_every
                if lr_probe is not None and step % _every == 0:
                    net.eval()
                    with torch.no_grad():
                        tot_, w_ = 0.0, 0.0
                        for b_ in lr_probe:
                            _, l_, ws_ = forward_loss(net, b_)
                            tot_ += float(l_) * float(ws_); w_ += float(ws_)
                    net.train()
                    lrf_w.writerow([step, f"{opt.param_groups[-1]['lr']:.6e}",
                                    f"{tot_/max(w_,1.0):.6f}"]); lrf.flush()
                run_loss += sum(acc_loss_w); run_w += acc_w
                step += 1
                if step % 25 == 0:
                    steps_fh.flush()
                if dev == "cuda":
                    torch.cuda.synchronize()
                t_now = time.time()
                steps.writerow([step, ep, step_S, step_K, tr_batcher.mode, acc_imgs,
                                f"{lr:.3e}", f"{sum(acc_loss_w)/max(acc_w,1):.6f}",
                                f"{gn:.4f}", f"{float(scaler.get_scale()):.1f}",
                                f"{t_now-t_win:.3f}", f"{wait:.3f}"])
                t_win, wait = t_now, 0.0
                acc_loss_w, acc_w, acc_imgs = [], 0.0, 0
                if args.max_steps and step >= args.max_steps:
                    break
            t_prev = time.time()
        hit_cap = bool(args.max_steps and step >= args.max_steps)

        acc = A.Accumulator(d.findings) if args.attn_log and args.head == "kneemil" else None
        pv, yv, wv, val_loss = evaluate(net, va_batcher, dev, acc, args.degrade_mm, args.img_px)
        if acc is not None:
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
            print(f"  step-0-ish val loss {val_loss:.6f} (expect ~{exp_val:.6f})")
        ep_w.writerow([ep, f"{run_loss/max(run_w,1):.6f}", f"{val_loss:.6f}",
                       f"{sc['macro']:.6f}", f"{sc['sd']:.6f}",
                       f"{time.time()-t_ep:.1f}"]
                      # scoring.score omits degenerate columns rather than scoring them
                      # 0.5; on a small --overfit run most columns are single-class.
                      + [f"{sc['per_column'].get(c, float('nan')):.6f}" for c in d.findings])
        epochs_fh.flush()
        if ctx_stem is not None:
            row = context_stats(ctx_stem)
            ctx_w.writerow([ep] + row); ctx_fh.flush()
            print(f"  context: neighbour/centre weight size {row[0]}, z-1 vs z+1 correlation {row[4]}")
        # Write the validation predictions every epoch, overwriting the last, so a run killed
        # late keeps its last completed epoch. The write after the loop repeats the last one
        # without the `epoch` field.
        atomic_savez(os.path.join(run_dir, "oof.npz"), p=pv, y=yv, w=wv, epoch=ep,
                     studies=np.array(va_ids), findings=np.array(d.findings))
        atomic_save({"epoch": ep, "step": step, "model": net.state_dict(),
                     "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                     "manifest": manifest, "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if dev == "cuda" else None},
                    os.path.join(run_dir, f"ckpt_e{ep}.pt"))
        if args.keep_ckpt == "last":
            # Only after the new checkpoint is complete under its real name, so at every moment
            # the run folder holds at least one checkpoint that loads.
            for e_old, p_old in checkpoints(run_dir):
                if e_old < ep:
                    os.remove(p_old)
        if dev == "cuda":
            peaks = [torch.cuda.max_memory_allocated(i) / 2**30
                     for i in range(torch.cuda.device_count())]
            print(f"  peak CUDA memory per card this epoch: "
                  + " ".join(f"{g:.2f}G" for g in peaks))
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
        print(f"  epoch {ep}: train {run_loss/max(run_w,1):.4f}  val {val_loss:.4f}  "
              f"macro {sc['macro']:.4f}  {time.time()-t_ep:.0f}s")
        if hit_cap:
            # `step` is not reset between epochs; without this outer break every later epoch
            # would add one more optimiser step and a full validation pass.
            print(f"  stopping at --max-steps {args.max_steps}")
            break

    # Study ids and finding names go next to the predictions: a bare (n_val, 12) array can be
    # misaligned silently and still give a plausible macro AUC.
    if args.epochs > 0:
        atomic_savez(os.path.join(run_dir, "oof.npz"), p=pv, y=yv, w=wv,
                     studies=np.array(va_ids), findings=np.array(d.findings))
    steps_fh.close(); epochs_fh.close()
    if ctx_stem is not None:
        ctx_fh.close()
    print(f"done in {(time.time()-t_start)/60:.1f} min -> {run_dir}")


if __name__ == "__main__":
    main()
