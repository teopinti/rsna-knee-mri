"""Build labels_v1.csv: the public LLM report labels with two corrections.

Usage:
    python scripts/build_labels_v1.py
    python scripts/build_labels_v1.py --out-dir /tmp/check    # write somewhere else

Input is `llm_labels_v4_blend.csv` from the public Kaggle dataset
stevenleehans/rsna-knee-llm-report-labels (soft labels for all 4,407 training studies).

1. Not-mentioned cells. The source encodes "the report does not mention this finding" as
   0.25. In the 58 expert-labelled studies these cells are 7.0% positive, close to the
   4.2% of confidently absent cells, so they move from 0.25 to 0.07. The value stays above
   the confident-absent band, so the order confident-no < not mentioned < mentioned holds.
2. Expert rows. The 58 studies with expert labels in train.csv take those labels.

Writes labels_v1.csv, labels_v1_unk_mask.csv (the not-mentioned cells) and a .meta.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(REPO, "data")
SRC = os.path.join(D, "labels", "stevenleehans_rsna-knee-llm-report-labels")

UNK_VALUE = 0.07        # new target for not-mentioned cells
UNK_MARKER = 0.25       # what the v4 blend writes for "not mentioned"
V2_UNK = 0.50           # the v2 value behind it (the blend halves it)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=D)
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    args = ap.parse_args()

    out = os.path.join(args.out_dir, "labels_v1.csv")
    mask_out = os.path.join(args.out_dir, "labels_v1_unk_mask.csv")
    meta_out = os.path.join(args.out_dir, "labels_v1.meta.json")
    existing = [p for p in (out, mask_out, meta_out) if os.path.exists(p)]
    if existing and not args.force:
        raise SystemExit("refusing to overwrite (pass --force):\n  " + "\n  ".join(existing))

    v0 = pd.read_csv(os.path.join(SRC, "llm_labels_v4_blend.csv")).set_index("StudyInstanceUID")
    C = list(v0.columns)
    tr = pd.read_csv(os.path.join(D, "train.csv")).set_index("StudyInstanceUID")
    v2 = pd.read_csv(os.path.join(SRC, "llm_labels_v2.csv")).set_index("StudyInstanceUID").reindex(v0.index)[C]
    assert len(v0) == 4407 and not v2.isna().any().any()

    # A cell is "not mentioned" when the blend is 0.25 AND v2 is 0.50. The value alone
    # also catches 8 cells that came from other v2 values.
    loose = np.isclose(v0[C].values, UNK_MARKER)
    unk = loose & np.isclose(v2.values, V2_UNK)
    print(f"not-mentioned cells: {int(unk.sum()):,} ({int((loose & ~unk).sum())} rejected by the v2 check)")

    v1 = v0.copy()
    v1[C] = np.where(unk, UNK_VALUE, v0[C].values)

    # Expert labels win, applied after the substitution.
    gold = tr[C].dropna()
    before = (v0.loc[gold.index, C].values >= 0.5).astype(int)
    g = gold.values.astype(int)
    v1.loc[gold.index, C] = g.astype(float)
    unk[[v0.index.get_loc(s) for s in gold.index], :] = False
    print(f"expert rows: {len(gold)} studies, {int((before != g).sum())} of {g.size} cells corrected")

    assert v1.shape == v0.shape and list(v1.columns) == C
    assert v1.index.equals(v0.index) and v1.index.is_unique
    assert v1[C].values.min() >= 0.0 and v1[C].values.max() <= 1.0
    assert not v1[C].isna().any().any()
    changed = ~np.isclose(v1[C].values, v0[C].values)

    # 0.07 must sit above the confident-absent bulk and below the mid band.
    nonsilent = v0[C].values[~loose]
    bulk_absent = float(np.median(nonsilent[nonsilent <= 0.03]))
    assert bulk_absent < UNK_VALUE < 0.20

    # The folds were stratified on the source labels; check they still balance these.
    F = pd.read_csv(os.path.join(D, "folds.csv")).set_index("StudyInstanceUID")
    Y = (v1[C] >= 0.5).astype(int)
    f = F.loc[Y.index, "fold5"].values
    worst = max(abs(Y[f == k].mean() - Y.mean()).max() for k in sorted(set(f)))
    assert worst * 100 <= 4.0, "folds.csv no longer stratifies these labels"

    os.makedirs(args.out_dir, exist_ok=True)
    v1.to_csv(out)
    pd.DataFrame(unk, index=v0.index, columns=C).to_csv(mask_out)
    json.dump({
        "file": "labels_v1.csv",
        "source": "stevenleehans/rsna-knee-llm-report-labels llm_labels_v4_blend.csv",
        "source_md5": md5(os.path.join(SRC, "llm_labels_v4_blend.csv")),
        "rows": int(len(v1)), "columns": C,
        "not_mentioned": {"from": UNK_MARKER, "to": UNK_VALUE, "cells": int(unk.sum())},
        "expert_rows": {"studies": int(len(gold)), "cells_corrected": int((before != g).sum())},
        "cells_changed": int(changed.sum()),
        "worst_fold5_deviation_pp": round(100 * worst, 2),
    }, open(meta_out, "w"), indent=2)
    for p in (out, mask_out):
        print(f"wrote {p}  md5 {md5(p)}")


if __name__ == "__main__":
    main()
