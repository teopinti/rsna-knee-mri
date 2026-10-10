#!/usr/bin/env python
"""Blend the severity-aware training labels with pooled five-fold out-of-fold (OOF) predictions.

Usage:
    python scripts/build_labels_oof.py --tag <run tag>                     # mean rule, alpha 0.5
    python scripts/build_labels_oof.py --tag <run tag> --rule confident

The OOF predictions come from runs/cloud/f<k>_<tag>/oof_k32.npz; the folds must hold disjoint studies, with
findings in the label column order. The 58 expert-labelled studies keep their labels. Every other study gets:

    mean:       new = (1 - alpha) * base + alpha * OOF
    confident:  new = OOF where the model is confident (OOF < 0.2 or OOF > 0.8) and 0.3 < |OOF - base| < 0.8;
                the mean rule elsewhere

On the expert-labelled studies the pooled OOF predictions rank closer to the expert labels than the
report-derived labels do, so the blend halves the gradient from a misread report. It cannot remove a
systematic bias, because the OOF inherits it. CV of a model trained on these labels is optimistic: the OOF
value of a study outside fold k comes from a model that trained on fold k. Compare such models on the
public leaderboard.

Values are rounded to 4 decimals so the CSV round trip is exact. A .meta.json (md5s, per-column counts)
goes next to the output. The script does not overwrite a file without --force.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
DATA = os.path.join(_REPO, "data")


# Confident-rule thresholds. The model counts as confident outside (CONF_LO, CONF_HI). The OOF value replaces
# the target only when the gap is above GAP_LO (a real disagreement, not smoothing) and below GAP_HI (a hedged
# target). In the expert labels the confident model was right in 32 of 33 cells against a hedged target, but in
# only 6 of 12 against a confident report target (gap >= GAP_HI), so those cells keep the mean.
CONF_LO, CONF_HI = 0.2, 0.8
GAP_LO, GAP_HI = 0.3, 0.8
RULES = ("mean", "confident")


def blend(base, oof, alpha, rule):
    """Return the new targets for the eligible rows and the masks that the meta file reports.

    base, oof: arrays of the same shape. Returns (new, replaced, coin_flip): new is clipped to [0, 1] but not
    rounded; replaced marks the cells that took the OOF value; coin_flip marks the cells with a confident model
    at a gap >= GAP_HI, which the confident rule leaves at the mean. Under rule "mean" both masks are all False."""
    assert rule in RULES, rule
    new = (1.0 - alpha) * base + alpha * oof
    replaced = np.zeros(base.shape, dtype=bool)
    coin_flip = np.zeros(base.shape, dtype=bool)
    if rule == "confident":
        gap = np.round(np.abs(oof - base), 6)      # a band edge decided by the values, not by float noise
        conf = (oof < CONF_LO) | (oof > CONF_HI)
        replaced = conf & (gap > GAP_LO) & (gap < GAP_HI)
        coin_flip = conf & (gap >= GAP_HI)
        new = np.where(replaced, oof, new)
    return np.clip(new, 0.0, 1.0), replaced, coin_flip


def md5(path):
    """Return the hex MD5 digest of a file."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", default=os.path.join(_REPO, "runs", "cloud"))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--file", default="oof_k32.npz")
    ap.add_argument("--base", default=os.path.join(DATA, "labels_v1_sev2_oaA.csv"))
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rule", choices=RULES, default="mean")
    ap.add_argument("--out", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    folds = [int(k) for k in args.folds.split(",")]
    if args.out:
        out_path = args.out
    elif args.rule == "confident":
        out_path = os.path.join(DATA, "labels_v1_sev2_oaA_oofc.csv")
    else:
        out_path = os.path.join(DATA, f"labels_v1_sev2_oaA_oof{int(round(args.alpha * 100)):02d}.csv")
    if os.path.exists(out_path) and not args.force:
        sys.exit(f"{out_path} exists; refusing to overwrite without --force (its md5 identifies the labels)")

    base = pd.read_csv(args.base).set_index("StudyInstanceUID")
    cols = list(base.columns)
    train = pd.read_csv(os.path.join(DATA, "train.csv")).set_index("StudyInstanceUID")
    gold_ids = set(train.index[train.drop(columns=["Report"]).notna().any(axis=1)])

    # Pool the per-fold OOF predictions by study.
    P, srcs = {}, {}
    findings = None
    for k in folds:
        p = os.path.join(args.root, f"f{k}_{args.tag}", args.file)
        z = np.load(p, allow_pickle=True)
        f = [str(x) for x in z["findings"]]
        if findings is None:
            findings = f
        assert f == findings == cols, f"fold {k}: findings {f} do not match the label columns {cols}"
        for s, row in zip((str(x) for x in z["studies"]), z["p"].astype(np.float64)):
            assert s not in P, f"study {s} appears in two folds"
            P[s] = row
        srcs[f"f{k}"] = {"path": os.path.relpath(p, _REPO), "md5": md5(p), "studies": int(len(z["studies"]))}
    missing = [s for s in base.index if s not in P]
    assert not missing, f"{len(missing)} studies have no OOF prediction, e.g. {missing[:3]}"

    oof = np.stack([P[s] for s in base.index])
    out = base.copy()
    eligible = ~base.index.isin(gold_ids)
    new, replaced, coin_flip = blend(base.values[eligible], oof[eligible], args.alpha, args.rule)
    out.loc[eligible, cols] = np.round(new, 4)

    # Checks: gold rows unchanged, replaced cells equal the OOF value, every other cell equals the alpha mean.
    diff = out.values != base.values
    assert not diff[~eligible].any(), "a gold row changed"
    gold_rows = [s for s in base.index if s in gold_ids]
    assert np.array_equal(out.loc[gold_rows, cols].values, train.loc[gold_rows, cols].values), "gold rows must equal the expert labels"
    mean = np.round(np.clip((1.0 - args.alpha) * base.values[eligible] + args.alpha * oof[eligible], 0.0, 1.0), 4)
    got = out.values[eligible]
    assert np.array_equal(got[replaced], np.round(oof[eligible][replaced], 4)), "a replaced cell is not the OOF value"
    assert np.array_equal(got[~replaced], mean[~replaced]), "a non-replaced cell is not the alpha mean"
    assert not (replaced & coin_flip).any() and (coin_flip <= ~replaced).all()
    d = out.values - base.values
    per = {}
    for j, c in enumerate(cols):
        dj = d[eligible, j]
        per[c] = {"cells_changed": int((np.abs(dj) > 0).sum()), "mean_abs_delta": round(float(np.abs(dj).mean()), 4),
                  "moved_down_by_0.2": int((dj < -0.2).sum()), "moved_up_by_0.2": int((dj > 0.2).sum()),
                  "base_mean": round(float(base.values[eligible, j].mean()), 4), "new_mean": round(float(out.values[eligible, j].mean()), 4)}
        if args.rule == "confident":
            per[c].update(replaced=int(replaced[:, j].sum()), replaced_model_low=int((replaced[:, j] & (oof[eligible][:, j] < CONF_LO)).sum()),
                          coin_flip_kept_at_mean=int(coin_flip[:, j].sum()))
    out.reset_index().to_csv(out_path, index=False)
    back = pd.read_csv(out_path).set_index("StudyInstanceUID")
    assert back.index.equals(out.index) and np.array_equal(back.values, out.values), "CSV round trip changed values"
    mean_rule = (f"new = {1 - args.alpha:g} * base + {args.alpha:g} * pooled OOF on non-gold studies, clipped to [0,1], "
                 f"rounded to 4 decimals; the 58 expert-labelled rows keep their labels")
    if args.rule == "confident":
        rule = (f"where {GAP_LO} < |OOF - base| < {GAP_HI} and (OOF < {CONF_LO} or OOF > {CONF_HI}): new = OOF; "
                f"elsewhere {mean_rule}")
    else:
        rule = mean_rule
    meta = {"file": os.path.relpath(out_path, _REPO), "md5": md5(out_path), "rows": int(len(out)), "alpha": args.alpha,
            "rule_name": args.rule, "base": {"path": os.path.relpath(args.base, _REPO), "md5": md5(args.base)}, "oof_sources": srcs,
            "rule": rule, "cells_changed": int(diff.sum()), "studies_changed": int(diff.any(axis=1).sum()), "per_column": per,
            "evaluate_on": "the public leaderboard; CV is optimistic because the OOF teacher saw the validation studies",
            "built_by": "scripts/build_labels_oof.py"}
    if args.rule == "confident":
        meta["thresholds"] = {"conf_lo": CONF_LO, "conf_hi": CONF_HI, "gap_lo": GAP_LO, "gap_hi": GAP_HI}
        meta["replaced_cells"] = int(replaced.sum()); meta["coin_flip_cells_kept_at_mean"] = int(coin_flip.sum())
        meta["gold_evidence"] = ("58 gold studies, target rebuilt from each report: model confident vs hedged target (gap 0.3-0.8) "
                                 "right 32/33, CI 90-100%; vs confident target (gap >= 0.8) right 6/12, CI 25-75%; Fisher p 0.0007")
    with open(out_path.replace(".csv", ".meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"{os.path.basename(out_path)}: rule {args.rule}, alpha {args.alpha:g}, {meta['cells_changed']} cells on "
          f"{meta['studies_changed']} studies changed, md5 {meta['md5']}")
    if args.rule == "confident":
        print(f"  replaced with the OOF value: {int(replaced.sum())} cells; confident-vs-confident kept at the mean: {int(coin_flip.sum())}")
    extra = f" {'replaced':>8s} {'coinflip':>8s}" if args.rule == "confident" else ""
    print(f"  {'column':18s} {'changed':>7s} {'mean|d|':>8s} {'down>0.2':>8s} {'up>0.2':>7s} {'base mean':>9s} {'new mean':>8s}{extra}")
    for c, v in per.items():
        line = (f"  {c:18s} {v['cells_changed']:7d} {v['mean_abs_delta']:8.4f} {v['moved_down_by_0.2']:8d} {v['moved_up_by_0.2']:7d} "
                f"{v['base_mean']:9.4f} {v['new_mean']:8.4f}")
        if args.rule == "confident":
            line += f" {v['replaced']:8d} {v['coin_flip_kept_at_mean']:8d}"
        print(line)


if __name__ == "__main__":
    main()
