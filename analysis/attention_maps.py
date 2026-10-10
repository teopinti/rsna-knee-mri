#!/usr/bin/env python
"""Check whether paired medial and lateral label queries attend to different parts of the knee.

Usage:
    python analysis/attention_maps.py --ckpt runs/<id>/ckpt_e8.pt --studies 60
    python analysis/attention_maps.py --ckpt runs/f0/ckpt_e8.pt --folds-file folds_grouped.csv

Writes <out>/attention.npz (per-label mean 5x5 attention grid over coronal and axial
slices, per-label 10-bin profile through the sagittal stack) and <out>/grid.png.

Use --folds-file folds_grouped.csv for checkpoints trained on the older split, which grouped
studies by report hash. Most studies change fold between the two files, so reading such a
checkpoint against folds.csv is not a held-out evaluation.

Attention is the only part of the model that chooses where to look: if Medial OA and
Lateral OA attend to the same places, they differ only through w_out. The medial-lateral
axis depends on the plane (see preprocess.canonicalise): it is the grid column for coronal
and axial slices and the slice position for sagittal ones, so the two are reduced
separately. Grid rows (anterior-posterior) are the control axis, and control pairs such as
Effusion vs Synovitis (diffuse, whole-joint findings) show the separation a pair has
without compartment information.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
_REPO = os.path.dirname(_HERE)

import attn as A          # noqa: E402
import data as D          # noqa: E402
import model as M         # noqa: E402
import train as T         # noqa: E402

SAG, COR, AX = 0, 1, 2
GRID = 5


def render_grid(grid, findings, path, title):
    """Plot one panel per label on a shared colour scale, so a flat panel reads as flat."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lo, hi = float(np.nanmin(grid)), float(np.nanmax(grid))
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.5))
    for i, (f, ax) in enumerate(zip(findings, axes.ravel())):
        ax.imshow(grid[i], vmin=lo, vmax=hi, cmap="magma")
        ax.set_title(f, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{title}  |  shared scale {lo:.4f}..{hi:.4f}, uniform = {1/GRID**2:.4f}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/f0/ckpt_e8.pt")
    ap.add_argument("--folds-file", default="folds.csv",
                    help="split file in data/ that the checkpoint was trained on. Use "
                         "folds_grouped.csv for checkpoints from the older grouped split.")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--studies", type=int, default=60)
    ap.add_argument("--S", type=int, default=5)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="runs/m5")
    args = ap.parse_args()

    dev = T.pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)

    d = D.KneeData()
    folds = pd.read_csv(os.path.join(_REPO, "data", args.folds_file)).set_index("StudyInstanceUID")
    col = "fold5" if "fold5" in folds.columns else "fold"
    va = [s for s in folds.index[folds[col] == args.fold] if s in d.labels.index][:args.studies]

    ck = torch.load(os.path.join(_REPO, args.ckpt), map_location="cpu", weights_only=False)
    # Build the architecture the checkpoint describes (for example, with or without the
    # cell bias), so the maps come from the trained model and not a default one.
    net = M.KneeMIL.from_state_dict(ck["model"]).to(dev)
    net.eval()
    F = d.findings
    print(f"{args.ckpt}  epoch {ck.get('epoch')}  |  {len(va)} held-out studies "
          f"from {args.folds_file} fold {args.fold}  |  S={args.S} K={args.K}")

    acc = A.Accumulator(F)
    n_cor = n_sag = 0
    b = D.Batcher(d, va, args.S * args.K, 0, False, S=args.S, K=args.K,
                  mode="grid", workers=8, prefetch=8, accum_images=args.S * args.K)
    for raw in b.epoch(0):
        bt = T.to_device(raw, dev)
        aw = []
        net(bt["imgs"], bt["valid"], bt["plane"], bt["fat"], bt["tcode"],
            bt["study_of_img"], bt["B"], attn_out=aw, tfrac=bt["tfrac"])
        keep = bt["valid"].nonzero(as_tuple=True)[0].cpu().numpy()
        pl, tf, st = raw["plane"][keep], raw["tfrac"][keep], raw["study_of_img"][keep]
        for bi, w_ in enumerate(aw):
            r = np.where(st == bi)[0]
            if not len(r):
                continue
            acc.add(w_.float().cpu().numpy(), pl[r], tf[r])
            n_cor += int(np.isin(pl[r], (A.COR, A.AX)).sum())
            n_sag += int((pl[r] == A.SAG).sum())

    sm = acc.summary()
    print(f"\n{len(acc.rows)} studies | {n_cor} coronal/axial slices, {n_sag} sagittal")

    print("\nAttention concentration: ppl/n = 1.000 means exactly uniform (query never moved)")
    print(f"  {'label':<18}{'ppl/n':>9}{'max w x n':>11}")
    for i, f in enumerate(F):
        print(f"  {f:<18}{sm['ppl_frac'][i]:>9.4f}{sm['max_x_n'][i]:>11.2f}")

    print("\nPaired within study: centre of attention on each axis")
    print("  col   = grid column, coronal+axial. Medial/lateral IS this axis.")
    print("  stack = position through the slices, sagittal. Medial/lateral IS this axis.")
    print("  row   = grid row. CONTROL: anterior-posterior carries no compartment meaning,")
    print("          so a pair that separates on rows as much as on columns is showing a")
    print("          generic per-label offset, not spatial preference.")
    PAIRS = [("Medial OA", "Lateral OA", "compartment"),
             ("Medial Meniscus", "Lateral Meniscus", "compartment"),
             ("Effusion", "Synovitis", "CONTROL pair"),
             ("ACL", "MCL", "CONTROL pair")]
    print(f"\n  {'pair':<36}{'axis':>7}{'mean d':>10}{'in mm':>8}{'|t|':>8}{'agree':>8}")
    for a_, b_, tag in PAIRS:
        for ax in ("col", "row", "stack"):
            c = acc.contrast(a_, b_, ax)
            if not c:
                continue
            # 144.0: side of the training crop in mm (preprocess.TRAIN_MM).
            mm = c["mean"] * 144.0 if ax in ("col", "row") else float("nan")
            mmt = f"{mm:>8.2f}" if ax in ("col", "row") else f"{'-':>8}"
            star = "  <-- control axis" if ax == "row" else ""
            print(f"  {a_+' vs '+b_:<24}{tag[:11]:<12}{ax:>7}{c['mean']:>+10.5f}{mmt}"
                  f"{c['t']:>8.2f}{c['agree']:>7.0%}{star}")

    grid, stack = sm["mean_grid"], sm["mean_stack"]
    np.savez(os.path.join(_REPO, args.out, "attention.npz"),
             grid=grid, stack=stack, findings=np.array(F),
             n_studies=len(acc.rows), ckpt=args.ckpt, folds_file=args.folds_file,
             S=args.S, K=args.K)
    print(f"\nwrote {args.out}/attention.npz")
    render_grid(grid, F, os.path.join(_REPO, args.out, "grid.png"),
                f"Per-label attention, coronal + axial slices, {GRID}x{GRID} grid | "
                f"{os.path.basename(os.path.dirname(args.ckpt))} epoch {ck.get('epoch')} | "
                f"{len(acc.rows)} studies")
    print(f"wrote {args.out}/grid.png")



if __name__ == "__main__":
    main()
