#!/usr/bin/env python
"""Strip training checkpoints down to the weights the submission loads.

Usage:
    python scripts/strip_checkpoint.py runs/f0/ckpt_e9.pt [runs/f1/ckpt_e9.pt ...] [--out DIR]

A ckpt_e*.pt is ~137 MB because AdamW's two moment buffers triple the 45.8 MB of weights,
and inference does not need them. The output takes the source's name with "ckpt" replaced
by "weights" (ckpt_e9.pt -> weights_e9.pt, ckpt_e14_pbn.pt -> weights_e14_pbn.pt). It keeps
the model state_dict, the run manifest (head bias = training prior, the three fingerprints,
the fold), the epoch and the step. Each output is loaded back into a fresh KneeMIL with a
strict load before its size is printed, so a file that does not load raises at once.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
import model as M   # noqa: E402


def strip(path, out_dir=None):
    """Write the stripped copy of checkpoint `path` to out_dir (default: beside it); return its path."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v.detach().cpu().contiguous() for k, v in ck["model"].items()}
    out = {"model": sd, "manifest": ck.get("manifest"), "epoch": ck.get("epoch"),
           "step": ck.get("step"), "source": os.path.basename(path),
           "stripped_keys": sorted(k for k in ck if k != "model")}
    ep = ck.get("epoch")
    # Name the output after the source file, not the epoch: ckpt_e14.pt and its --precise-bn
    # copy ckpt_e14_pbn.pt have the same epoch and would overwrite each other.
    m = re.match(r"^ckpt_(.+)\.pt$", os.path.basename(path))
    name = (f"weights_{m.group(1)}.pt" if m else
            f"weights_e{ep}.pt" if ep is not None else "weights.pt")
    dst = os.path.join(out_dir or os.path.dirname(os.path.abspath(path)), name)
    torch.save(out, dst)

    # Use the factory, which builds the model the checkpoint describes. A bare
    # KneeMIL(pretrained=False) is a resnet18 with no input affine and would reject, for
    # example, a RadImageNet checkpoint.
    net = M.KneeMIL.from_state_dict(
        torch.load(dst, map_location="cpu", weights_only=False)["model"])
    n = sum(p.numel() for p in net.parameters())
    print(f"{path}  {os.path.getsize(path)/2**20:7.1f} MB  ->  {dst}  "
          f"{os.path.getsize(dst)/2**20:6.1f} MB   epoch {ep}  params {n:,}  "
          f"dropped {out['stripped_keys']}")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", default=None, help="directory; default beside the source")
    args = ap.parse_args()
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    for p in args.ckpts:
        strip(p, args.out)


if __name__ == "__main__":
    main()
