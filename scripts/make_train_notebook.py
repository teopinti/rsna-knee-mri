#!/usr/bin/env python
"""Generate the Kaggle notebook that trains a group of folds.

Usage:
    python scripts/make_train_notebook.py --folds 0,1,2    # writes kaggle/kaggle_push_train/f012/
    python scripts/make_train_notebook.py --folds 3,4      # writes kaggle/kaggle_push_train/f34/
    cd kaggle/kaggle_push_train/f012 && kaggle kernels push -p .
    kaggle kernels output teopinti/rsna-knee-train-folds-012 -p kaggle/kaggle_push_train/f012/out

One kernel trains its folds one after another. The account allows two concurrent GPU
sessions, so five folds split 3 + 2: about 4.3 h and 2.9 h at 86 min per fold, under the
12 h session limit. A failed fold does not stop the next, and the last cell lists what
each fold wrote, so a missing oof.npz is visible. Kaggle keeps the output only when the
session finishes. By default --img-budget is not passed, so train.py uses 160 images per
card (320 on two T4s); passing 160 would give 80 per card, which trains worse.

The src/*.py files are embedded in the notebook; the 208 GB cache is mounted from the
cache kernels' outputs. train.py and data.py resolve every path from the repo root, so
the notebook rebuilds the repo layout instead of patching paths:

    /kaggle/working/repo/src/*.py                     written from the embedded source
    /kaggle/working/repo/data/cache/{cache,index}_s*  symlinks into /kaggle/input
    /kaggle/working/repo/data/*.csv                   symlinks into /kaggle/input
    /kaggle/working/repo/kaggle/kaggle_push_harvest/  symlink to series_metadata.csv
    /kaggle/working/repo/runs/<id>/                   real directory, saved as output

train.py then runs with the same arguments it takes locally.
"""
from __future__ import annotations

import argparse
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(REPO, "kaggle", "kaggle_push_train")
INPUTS = "teopinti/rsna-knee-train-inputs"

# Shard s01 has no shard kernel; its files come from the original rsna-knee-build-cache run.
CACHE_KERNELS = ["teopinti/rsna-knee-build-cache"] + [
    f"teopinti/rsna-knee-cache-s{i:02d}" for i in range(13) if i != 1]

# train.py and every module it imports. A module missing here fails at import on Kaggle,
# after the 208 GB mount.
SRC = ["model.py", "normalise.py", "preprocess.py", "scoring.py",
       "losses.py", "data.py", "attn.py", "train.py"]

ap = argparse.ArgumentParser()
ap.add_argument("--folds", default="0", help="comma-separated fold ids, trained in order")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--amp", action="store_true", default=True)
ap.add_argument("--img-budget", type=int, default=0,
                help="0 = let train.py choose 160 per card (320 on two T4s)")
ap.add_argument("--tag", default="ungrouped", help="run id is f<k>_<tag>")
ap.add_argument("--lr", type=float, default=0.0, help="0 = leave train.py's default")
ap.add_argument("--lr-encoder", type=float, default=0.0)
ap.add_argument("--lr-cell-bias", type=float, default=0.0)
ap.add_argument("--backbone", default="", help="'' leaves train.py's resnet18 default")
ap.add_argument("--grad-ckpt", action="store_true")
ap.add_argument("--bn-stats", default="", help="auto | frozen | train; '' leaves the default")
ap.add_argument("--slice-ctx", type=int, default=0,
                help="z neighbours per side as input channels; 0 = single slice")
ap.add_argument("--hold-frac", type=float, default=0.0,
                help="hold the peak rate until this fraction of the run; 0 = cosine from step one")
ap.add_argument("--s-ladder", default="", help="training S rungs, e.g. 3,4,5; '' = (2,3,4,5)")
ap.add_argument("--train-labels", default="",
                help="label file for training studies; the Kaggle train-inputs dataset must carry it")
ap.add_argument("--ctx-init", default="", help="'' leaves train.py's release conv1; 'centre' splits it")
ap.add_argument("--lr-ctx", type=float, default=0.0, help="0 = leave train.py's default")
ap.add_argument("--aug-shift-px", type=float, default=0.0, help="geometry augmentation; 0 = off")
ap.add_argument("--aug-scale", type=float, default=0.0)
ap.add_argument("--aug-rot-deg", type=float, default=0.0)
ap.add_argument("--mixer-layers", type=int, default=0, help="token mixer layers in the attention head; 0 = none")
ap.add_argument("--mixer-heads", type=int, default=4)
ap.add_argument("--mixer-scope", default="series")
ap.add_argument("--label-heads", type=int, default=1)
ap.add_argument("--per-label-values", action="store_true")
ap.add_argument("--cell-bias", action="store_true",
                help="per-label bias over the grid cells on the attention logits")
ap.add_argument("--cell-bias-scale", type=float, default=0.5)
ap.add_argument("--folds-md5", default="477df84187ca19e37f515a23f1e51676",
                help="the split this run must train on; the kernel asserts it")
args = ap.parse_args()
FOLDS = [int(x) for x in args.folds.split(",")]
GROUP = "".join(str(k) for k in FOLDS)
run_ids = {k: f"f{k}_{args.tag}" for k in FOLDS}
DIR = os.path.join(BASE, f"f{GROUP}" if args.tag == "ungrouped"
                   else f"f{GROUP}_{args.tag}")
# Kaggle derives a new kernel's slug from its title, not from the id ("RSNA Knee Train
# Folds 0,1,2" becomes rsna-knee-train-folds-0-1-2). The id must equal that slug, or every
# push creates another kernel.
_STEM = '-'.join(str(k) for k in FOLDS)
if args.tag != "ungrouped":
    _STEM += "-" + args.tag.replace("_", "-")
SLUG = f"teopinti/rsna-knee-train-folds-{_STEM}"
TITLE = ("RSNA Knee Train Folds " + args.folds
         + ("" if args.tag == "ungrouped" else f" {args.tag}"))

_N = [0]


def _id():
    _N[0] += 1
    return f"train{_N[0]:02d}"


def md(s):
    return {"cell_type": "markdown", "id": _id(), "metadata": {},
            "source": s.splitlines(True)}


def code(s):
    return {"cell_type": "code", "id": _id(), "execution_count": None, "metadata": {},
            "outputs": [], "source": s.splitlines(True)}


parts = ["import os\nos.makedirs('/kaggle/working/repo/src', exist_ok=True)\n"]
for name in SRC:
    body = open(os.path.join(REPO, "src", name)).read()
    parts.append(
        f"\n_S = r'''{body}'''\n"
        f"open('/kaggle/working/repo/src/{name}', 'w').write(_S)\n")

layout = '''
import glob, os

REPO = "/kaggle/working/repo"
os.makedirs(f"{REPO}/data/cache", exist_ok=True)
os.makedirs(f"{REPO}/kaggle/kaggle_push_harvest", exist_ok=True)


def find(pattern, want=None):
    """
    Locate files under /kaggle/input without knowing the mount depth -- it is
    /kaggle/input/<slug>/ for some sources and /kaggle/input/<owner>/<slug>/ for others,
    which is why every notebook in this repo globs rather than hard-coding a path.
    """
    for depth in range(1, 5):
        hits = sorted(glob.glob("/kaggle/input/" + "*/" * depth + pattern))
        if hits:
            return hits
    raise RuntimeError(f"nothing matched {pattern}; /kaggle/input holds "
                       f"{sorted(os.listdir('/kaggle/input'))}")


def link(hits, dest):
    n = 0
    for h in hits:
        d = os.path.join(dest, os.path.basename(h))
        if not os.path.lexists(d):
            os.symlink(h, d)
            n += 1
    return n


npy = find("cache_s*_p*.npy")
idx = find("index_s*.csv")
link(npy, f"{REPO}/data/cache")
link(idx, f"{REPO}/data/cache")
print(f"cache: {len(npy)} npy, {len(idx)} index")

for f in ["folds.csv", "folds_site.csv", "labels_v1.csv", "labels_v1_unk_mask.csv"]:
    link(find(f)[:1], f"{REPO}/data")
link(find("series_metadata.csv")[:1], f"{REPO}/kaggle/kaggle_push_harvest")

# Check that the whole cache is mounted before spending GPU hours. A missing shard does
# not raise in data.py: the index lists fewer studies, the fold trains on a subset, and
# the validation AUC drops with no error in the log.
shards = sorted({os.path.basename(p)[7:9] for p in npy})
assert len(npy) == 117, f"expected 117 cache files, mounted {len(npy)}"
assert len(idx) == 13, f"expected 13 index files, mounted {len(idx)}"
assert len(shards) == 13, f"expected shards 00-12, got {shards}"
print("shards:", " ".join(shards))
print("data/ :", sorted(os.listdir(f"{REPO}/data")))
'''

ENCODER_DS = "teopinti/rsna-knee-encoder-weights"
RIN = args.backbone == "radimagenet_resnet50"
if RIN:
    # RadImageNet is not a timm model, so its weights come from the mounted encoder dataset,
    # found by glob because the mount depth varies. The train cell reads `RIN_PT` through
    # IPython's {var} expansion.
    layout += """
RIN_PT = find("RadImageNet_ResNet50.pt")[0]
assert os.path.getsize(RIN_PT) == 94345733, f"unexpected RadImageNet file size {os.path.getsize(RIN_PT)}"
print("RadImageNet weights:", RIN_PT)
"""

check = '''
import subprocess, sys
sys.path.insert(0, "/kaggle/working/repo/src")
import pandas as pd

import hashlib
_p = "/kaggle/working/repo/data/folds.csv"
_h = hashlib.md5(open(_p, "rb").read()).hexdigest()
folds = pd.read_csv(_p)
print("folds.csv:", len(folds), "studies, md5", _h)
# The mounted dataset version decides the split, and a stale version trains on the wrong
# fold assignment with no error. The default md5 (477df84...) is the ungrouped split.
assert _h == "FOLDS_MD5", f"folds.csv md5 {_h}; expected FOLDS_MD5 -- old dataset version mounted?"
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.device_count(),
      torch.cuda.get_device_name(0), "| capability",
      torch.cuda.get_device_capability(0))
'''

check = check.replace("FOLDS_MD5", args.folds_md5)

run = ("# -u: unbuffered output. train.py prints one line per epoch, about ten minutes apart,\n"
       "# and a buffered log looks empty for hours. A failed fold does not stop the next\n"
       "# (`!` never raises); the last cell shows which folds finished.\n"
       + "".join(
           f"!cd /kaggle/working/repo && python -u src/train.py \\\n"
           f"    --fold {k} --device cuda{' --amp' if args.amp else ''} \\\n"
           f"    --epochs {args.epochs}"
           f"{f' --img-budget {args.img_budget}' if args.img_budget else ''}"
           f"{f' --cell-bias --cell-bias-scale {args.cell_bias_scale}' if args.cell_bias else ''}"
           f"{f' --lr {args.lr}' if args.lr else ''}"
           f"{f' --lr-encoder {args.lr_encoder}' if args.lr_encoder else ''}"
           f"{f' --lr-cell-bias {args.lr_cell_bias}' if args.lr_cell_bias else ''}"
           f"{f' --backbone {args.backbone}' if args.backbone else ''}"
           f"{' --encoder-weights \"{RIN_PT}\"' if RIN else ''}"
           f"{' --grad-ckpt' if args.grad_ckpt else ''}"
           f"{f' --bn-stats {args.bn_stats}' if args.bn_stats else ''}"
           f"{f' --slice-ctx {args.slice_ctx}' if args.slice_ctx else ''}"
           f"{f' --hold-frac {args.hold_frac}' if args.hold_frac else ''}"
           f"{f' --s-ladder {args.s_ladder}' if args.s_ladder else ''}"
           f"{f' --train-labels {args.train_labels}' if args.train_labels else ''}"
           f"{f' --ctx-init {args.ctx_init}' if args.ctx_init else ''}"
           f"{f' --lr-ctx {args.lr_ctx:g}' if args.lr_ctx else ''}"
           f"{f' --aug-shift-px {args.aug_shift_px:g}' if args.aug_shift_px else ''}"
           f"{f' --aug-scale {args.aug_scale:g}' if args.aug_scale else ''}"
           f"{f' --aug-rot-deg {args.aug_rot_deg:g}' if args.aug_rot_deg else ''}"
           f"{f' --mixer-layers {args.mixer_layers} --mixer-heads {args.mixer_heads} --mixer-scope {args.mixer_scope}' if args.mixer_layers else ''}"
           f"{f' --label-heads {args.label_heads}' if args.label_heads > 1 else ''}"
           f"{' --per-label-values' if args.per_label_values else ''} \\\n"
           f"    --run-id {run_ids[k]}\n"
           for k in FOLDS))

tail = '''
import os, shutil
d = "/kaggle/working/repo/runs"
for r, _, fs in os.walk(d):
    for f in sorted(fs):
        p = os.path.join(r, f)
        print(f"{os.path.relpath(p, d):<28}{os.path.getsize(p)/2**20:8.1f} MB")

# Kaggle saves /kaggle/working. Copy each fold's CSVs, oof.npz and manifest to
# /kaggle/working/<run_id>/, so they are easy to find in `kaggle kernels output`.
missing = []
for rid in RUN_IDS:
    os.makedirs(f"/kaggle/working/{rid}", exist_ok=True)
    for f in ["epochs.csv", "steps.csv", "oof.npz", "manifest.json"]:
        s = f"{d}/{rid}/{f}"
        if os.path.exists(s):
            shutil.copy(s, f"/kaggle/working/{rid}/{f}")
        else:
            missing.append(f"{rid}/{f}")
print("\\ncopied to /kaggle/working/<run_id>/ for pull")
if missing:
    print("MISSING -- that fold did not finish:", missing)
'''.replace("RUN_IDS", repr(list(run_ids.values())))

nb = {
    "cells": [
        md(f"# RSNA Knee — folds {args.folds} on CUDA, AMP {'on' if args.amp else 'off'}\n"
           "\n"
           f"Run ids `{'`, `'.join(run_ids.values())}`, trained in that order, about\n"
           f"{len(FOLDS) * 86} min in all. The {len(SRC)} `src/*.py` files are embedded verbatim; the\n"
           "208 GB cache is mounted from the thirteen cache kernels; folds and labels come\n"
           "from the `rsna-knee-train-inputs` dataset, and the kernel asserts the folds md5\n"
           f"`{args.folds_md5}` before training.\n"
           "\n"
           "**Config.** AMP (1.8x throughput and 0.55x memory on a T4), encoder replicated\n"
           "across both T4s, 160 images per card, prefetch 8: about 515 s per epoch, 86 min\n"
           "per fold. Each fold is one of the five folds of the ungrouped split; the scorecard\n"
           "reads all five together.\n"),
        code("".join(parts)),
        md("## Mount the cache and rebuild the repo layout\n"),
        code(layout),
        md("## Preflight\n"),
        code(check),
        md("## Train\n"),
        code(run),
        md("## What came out\n"),
        code(tail),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

os.makedirs(DIR, exist_ok=True)
out = os.path.join(DIR, "kaggle_train_fold.ipynb")
with open(out, "w") as fh:
    json.dump(nb, fh, indent=1)

meta = {
    "id": SLUG,
    "title": TITLE,
    "code_file": "kaggle_train_fold.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "machine_shape": "NvidiaTeslaT4",
    "enable_tpu": False,
    # Training needs internet: train.py builds KneeMIL(pretrained=True), and timm downloads
    # the ImageNet weights (resnet18.a1_in1k) from Hugging Face. Without internet the run
    # fails at model construction. The submission kernel runs offline.
    "enable_internet": True,
    "dataset_sources": [INPUTS] + ([ENCODER_DS] if RIN else []),
    "competition_sources": [],
    "kernel_sources": CACHE_KERNELS,
    "model_sources": [],
}
with open(os.path.join(DIR, "kernel-metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=2)

print(f"wrote {out}  ({os.path.getsize(out)/1024:.0f} KB)")
print(f"\n  cd {os.path.relpath(DIR, REPO)} && kaggle kernels push -p .")
