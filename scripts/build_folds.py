#!/usr/bin/env python
"""Assign every study to one of 20 nested folds, stratified on the label profile.

Usage:
    python scripts/build_folds.py              # writes data/folds.csv and data/folds.meta.json
    python scripts/build_folds.py --dry-run    # report the split without writing

`bin` is the fold20 index; fold10 = bin // 2 and fold5 = bin // 4, so the 5-, 10- and
20-fold splits always agree on which side of a split a study is on.

The split uses iterative multilabel stratification (Sechidis et al.): take the label with
the fewest remaining positives and give its studies to the folds that need that label
most. Rarest-first keeps the per-fold rate of rare labels such as Fracture (7.2%) even.

Studies are not grouped by report_hash. Most studies that share a report hash are
all-negative: two different knees with the same "normal" report have the same targets
but no shared pixels, so nothing leaks across folds. A report hash cannot detect the same
knee scanned twice. report_hash is carried over from an existing folds.csv for reference.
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

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="labels_v0.csv")
ap.add_argument("--n-bins", type=int, default=20)
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=20260823)
ap.add_argument("--tol-pp", type=float, default=4.0)
ap.add_argument("--out", default="folds.csv")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

lab = pd.read_csv(os.path.join(D, args.labels))
sid = "StudyInstanceUID"
cols = [c for c in lab.columns if c != sid]
Y = (lab[cols].values >= args.threshold).astype(np.int64)
studies = lab[sid].tolist()
n, L = Y.shape
K = args.n_bins
rng = np.random.default_rng(args.seed)

# --- iterative multilabel stratification -----------------------------------
want_fold = np.full(K, n / K, dtype=np.float64)                 # capacity per fold
want_lab = Y.sum(0)[None, :] / K * np.ones((K, 1))              # per fold, per label
remaining = Y.sum(0).astype(np.float64)                         # per label, unassigned
assigned = np.full(n, -1, dtype=np.int64)
free = np.ones(n, dtype=bool)

order = rng.permutation(n)
while free.any():
    live = np.where(remaining > 0)[0]
    if len(live) == 0:
        # No positives left anywhere: the rest are all-negative studies. Spread them over
        # whichever folds are furthest below capacity.
        for i in order:
            if not free[i]:
                continue
            f = int(np.argmax(want_fold))
            assigned[i] = f; free[i] = False
            want_fold[f] -= 1
        break
    lab_i = live[np.argmin(remaining[live])]                    # rarest label first
    rows = [i for i in order if free[i] and Y[i, lab_i]]
    for i in rows:
        need = want_lab[:, lab_i]
        best = np.flatnonzero(need == need.max())
        if len(best) > 1:                                       # tie: emptiest fold wins
            cap = want_fold[best]
            best = best[np.flatnonzero(cap == cap.max())]
        f = int(best[0] if len(best) == 1 else rng.choice(best))
        assigned[i] = f; free[i] = False
        want_fold[f] -= 1
        want_lab[f] -= Y[i]
        remaining -= Y[i]
    remaining[lab_i] = 0

assert (assigned >= 0).all(), "a study was left unassigned"

out = pd.DataFrame({sid: studies, "bin": assigned})
out["fold5"] = out["bin"] // (K // 5)
out["fold10"] = out["bin"] // (K // 10)
out["fold20"] = out["bin"]

# carry report_hash forward if the old file had it, for reference only
old = os.path.join(D, "folds.csv")
if os.path.exists(old):
    prev = pd.read_csv(old)
    if "report_hash" in prev.columns:
        out = out.merge(prev[[sid, "report_hash"]], on=sid, how="left")
out = out[[sid] + (["report_hash"] if "report_hash" in out.columns else [])
          + ["bin", "fold5", "fold10", "fold20"]]

# --- report ----------------------------------------------------------------
print(f"{len(out)} studies, {K} bins, seed {args.seed}, labels {args.labels}")
print("\nfold5 sizes:", out.fold5.value_counts().sort_index().to_dict())
ymap = dict(zip(studies, Y))
YY = np.stack([ymap[s] for s in out[sid]])
print(f"\n{'finding':<18}{'corpus':>8}" + "".join(f"{'f'+str(k):>8}" for k in range(5)) + f"{'spread':>9}")
worst = 0.0
for j, c in enumerate(cols):
    p = [YY[out.fold5.values == k, j].mean() for k in range(5)]
    spread = (max(p) - min(p)) * 100
    worst = max(worst, spread)
    print(f"{c:<18}{YY[:,j].mean():>8.3f}" + "".join(f"{v:>8.3f}" for v in p) + f"{spread:>8.2f}pp")
print(f"\nworst per-column spread across fold5: {worst:.2f}pp   tolerance {args.tol_pp}pp   "
      f"{'OK' if worst <= args.tol_pp else 'OVER TOLERANCE'}")

if "report_hash" in out.columns:
    span = out.groupby("report_hash")["fold5"].nunique()
    print(f"report_hash groups spanning >1 fold5: {(span > 1).sum()} "
          f"(expected: the split does not group by report_hash)")

if args.dry_run:
    print("\n--dry-run: nothing written")
else:
    p = os.path.join(D, args.out)
    out.to_csv(p, index=False)
    meta = {"seed": args.seed, "n_bins": K, "strat_threshold": args.threshold,
            "balance_tol_pp": args.tol_pp, "labels_source": f"data/{args.labels}",
            "grouping": "none",
            "worst_column_spread_pp": round(worst, 3),
            "md5": hashlib.md5(open(p, "rb").read()).hexdigest()}
    json.dump(meta, open(os.path.join(D, args.out.replace(".csv", ".meta.json")), "w"), indent=2)
    print(f"\nwrote {p}")
