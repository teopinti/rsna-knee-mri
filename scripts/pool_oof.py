#!/usr/bin/env python
"""Score the five folds' out-of-fold (OOF) predictions as one pooled held-out set.

Usage:
    python scripts/pool_oof.py --tag <run tag>                     # folds 0-4, oof_k32.npz
    python scripts/pool_oof.py --tag <run tag> --json runs/cloud/pooled_<tag>.json

Each study is in exactly one fold's validation split, so the five files give one prediction per training
study from a model that did not train on it. The pool gives a much smaller bootstrap SD than one fold, and
enough rubric-key positives to score MCL (one fold can have fewer than MIN_GROUP). "host" in the output is
the rubric-key AUC from severity_check.py, an approximation of the expert labelling rubric.

Report sections:
    members   each fold's labels_v1 and host macro on its own studies, and their spread
    pooled    labels_v1 and host macro on the pool with study-bootstrap intervals, then per column
    gold      on the 58 expert-labelled studies: AUC of the pooled OOF against the expert labels, beside the
              AUC of the two report readings (lixin73, pilkwang) against the same labels
    curve     the mean per-epoch host macro across folds (K=16, from scores.csv) and its peak epoch

This script scores one model. To compare two models fold by fold, use scripts/compare_oof.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "src"))
from severity_check import PILKWANG, STATE, auc, rubric_positive, MIN_GROUP   # noqa: E402
from sklearn.metrics import roc_auc_score                                   # noqa: E402


def load_pool(root, tag, folds, fname):
    """Concatenate the per-fold OOF files. Returns (studies, P [n, 12], findings, {fold: (studies, P)})."""
    studies, P, findings, per_fold = [], [], None, {}
    for k in folds:
        z = np.load(os.path.join(root, f"f{k}_{tag}", fname), allow_pickle=True)
        s = np.array([str(x) for x in z["studies"]]); p = z["p"].astype(np.float64)
        f = [str(x) for x in z["findings"]]
        if findings is None:
            findings = f
        assert f == findings, f"fold {k}: findings differ"
        assert not set(s) & set(studies), f"fold {k}: a study appears in two folds' validation splits"
        studies.extend(s); P.append(p); per_fold[k] = (s, p)
    return np.array(studies), np.concatenate(P), findings, per_fold


def v1_macro(T, P):
    """Macro ROC-AUC against binary targets T, skipping single-class columns. Returns (macro, {column: AUC})."""
    per = {}
    for j in range(T.shape[1]):
        if len(np.unique(T[:, j])) < 2:
            continue
        per[j] = float(roc_auc_score(T[:, j], P[:, j]))
    return float(np.mean(list(per.values()))), per


def host_scores(P, states, findings, idx, min_group=MIN_GROUP):
    """Rubric-key AUCs on the rows `idx`. Returns (macro over the scorable columns, {finding: AUC or nan})."""
    per, vals = {}, []
    for j, f in enumerate(findings):
        st = states[f][idx]; pos = rubric_positive(st, f)
        a = auc(P[idx, j][pos], P[idx, j][~pos], min_group)
        per[f] = a
        if np.isfinite(a):
            vals.append(a)
    return float(np.mean(vals)) if vals else float("nan"), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", default=os.path.join(_REPO, "runs", "cloud"))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--file", default="oof_k32.npz")
    ap.add_argument("--labels", default=os.path.join(_REPO, "data", "labels_v1.csv"))
    ap.add_argument("--train-labels", default=os.path.join(_REPO, "data", "labels_v1_sev2_oaA.csv"),
                    help="the targets the folds trained on, for the gold check")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    folds = [int(k) for k in args.folds.split(",")]

    studies, P, findings, per_fold = load_pool(args.root, args.tag, folds, args.file)
    lab = pd.read_csv(args.labels).set_index("StudyInstanceUID")
    tl = pd.read_csv(args.train_labels).set_index("StudyInstanceUID")
    pk = pd.read_csv(PILKWANG).set_index("StudyInstanceUID")
    train = pd.read_csv(os.path.join(_REPO, "data", "train.csv")).set_index("StudyInstanceUID")
    gold_ids = set(train.index[train.drop(columns=["Report"]).notna().any(axis=1)])
    T = (lab.loc[studies, findings].values >= 0.5).astype(int)
    keep = np.array([s in pk.index and s not in gold_ids for s in studies])
    idx = np.where(keep)[0]
    states = {f: pk.reindex(studies)[f].round(2).map(STATE).fillna("unk").values for f in findings}
    out = {"tag": args.tag, "folds": folds, "file": args.file, "n_pool": int(len(studies)), "n_host": int(len(idx))}

    print(f"{args.tag}: {len(folds)} folds, {len(studies)} studies pooled, {len(idx)} on the rubric key\n")
    print("MEMBERS (each fold on its own validation studies)")
    print(f"  {'fold':>4s} {'n':>5s} {'labels_v1':>9s} {'host':>8s}")
    mem = {}
    for k, (s, p) in per_fold.items():
        Tk = (lab.loc[s, findings].values >= 0.5).astype(int)
        kk = np.array([x in pk.index and x not in gold_ids for x in s])
        stk = {f: pk.reindex(s)[f].round(2).map(STATE).fillna("unk").values for f in findings}
        h, _ = host_scores(p, stk, findings, np.where(kk)[0])
        v, _ = v1_macro(Tk, p)
        mem[k] = {"n": int(len(s)), "labels_v1": v, "host": h}
        print(f"  {k:4d} {len(s):5d} {v:9.4f} {h:8.4f}")
    hs = [m["host"] for m in mem.values()]; vs = [m["labels_v1"] for m in mem.values()]
    print(f"  member spread: host mean {np.mean(hs):.4f} sd {np.std(hs, ddof=1):.4f} range {min(hs):.4f}-{max(hs):.4f} | "
          f"labels_v1 mean {np.mean(vs):.4f} sd {np.std(vs, ddof=1):.4f}")
    out["members"] = mem

    print("\nPOOLED")
    v, vper = v1_macro(T, P)
    h, hper = host_scores(P, states, findings, idx)
    rng = np.random.default_rng(0)
    bv, bh = [], []
    for _ in range(args.boot):
        sb = rng.integers(0, len(studies), len(studies)); bv.append(v1_macro(T[sb], P[sb])[0])
        si = idx[rng.integers(0, len(idx), len(idx))]; bh.append(host_scores(P, states, findings, si)[0])
    print(f"  labels_v1 macro {v:.4f}  [{np.percentile(bv, 2.5):.4f}, {np.percentile(bv, 97.5):.4f}]  sd {np.std(bv):.4f}   (12 columns)")
    ncol = sum(np.isfinite(list(hper.values())))
    print(f"  host macro      {h:.4f}  [{np.percentile(bh, 2.5):.4f}, {np.percentile(bh, 97.5):.4f}]  sd {np.std(bh):.4f}   ({ncol} columns)")
    print(f"  {'column':18s} {'labels_v1':>9s} {'host':>8s} {'host pos':>8s}")
    for j, f in enumerate(findings):
        pos = int(rubric_positive(states[f][idx], f).sum())
        print(f"  {f:18s} {vper.get(j, float('nan')):9.4f} {hper[f]:8.4f} {pos:8d}")
    out["pooled"] = {"labels_v1": v, "host": h, "labels_v1_ci": [float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5))],
                     "host_ci": [float(np.percentile(bh, 2.5)), float(np.percentile(bh, 97.5))],
                     "per_column": {f: {"labels_v1": vper.get(j, float("nan")), "host": hper[f]} for j, f in enumerate(findings)}}

    print("\nGOLD: on the expert-labelled studies in the pool, AUC against the expert labels")
    g = [i for i, s in enumerate(studies) if s in gold_ids]
    if g:
        gs = studies[g]; Y = train.loc[gs, findings].values.astype(float)
        def gold_macro(M):
            vals = []
            for j in range(len(findings)):
                y = Y[:, j]
                if len(np.unique(y)) < 2 or min((y == 1).sum(), (y == 0).sum()) < 3:
                    continue
                vals.append(float(roc_auc_score(y, M[:, j])))
            return float(np.mean(vals)), len(vals)
        # The training label files hold the expert labels on these rows, so scoring them would give 1.000.
        # The baseline is the LLM reading of the same reports, which is what the other studies train on:
        # lixin73's binary reading (labels_v1 equals it at the 0.5 cut on 99.2% of cells) and pilkwang's
        # graded reading.
        oof_m, nc = gold_macro(P[g])
        lx = pd.read_csv(os.path.join(_REPO, "data", "labels", "lixin73_rsna-knee-llm-report-labels-sol56",
                                      "labels_llm_gpt56sol.csv")).set_index("StudyInstanceUID")
        lx_m, _ = gold_macro(lx.reindex(gs)[findings].fillna(0.0).values)
        pk_m, _ = gold_macro(pk.reindex(gs)[findings].fillna(0.28).values)
        print(f"  n gold in pool {len(g)} | columns scored {nc} (>= 3 positives and negatives)")
        print(f"  pooled OOF vs expert labels           {oof_m:.4f}")
        print(f"  lixin73 reading vs expert labels      {lx_m:.4f}   (the report labels the other studies train on)")
        print(f"  pilkwang graded reading vs expert     {pk_m:.4f}")
        print(f"  OOF - lixin73 reading                 {oof_m - lx_m:+.4f}   (> 0: the model ranks closer to the expert labels)")
        out["gold"] = {"n": len(g), "oof": oof_m, "lixin73": lx_m, "pilkwang": pk_m}
    else:
        print("  no gold studies in the pool")

    print("\nCURVE: mean host macro per epoch across folds (K=16, scores.csv)")
    curves = []
    for k in folds:
        p_ = os.path.join(args.root, f"f{k}_{args.tag}", "scores.csv")
        if os.path.exists(p_):
            s = pd.read_csv(p_); s = s[s.key == "host"].set_index("epoch").macro; curves.append(s)
    if curves:
        C = pd.concat(curves, axis=1); m = C.mean(axis=1); sd = C.std(axis=1)
        best = int(m.idxmax())
        for e in list(range(0, len(m), 3)) + [len(m) - 1]:
            if e < len(m):
                print(f"  epoch {e:2d}: mean {m[e]:.4f} sd {sd[e]:.4f}   per fold {' '.join(f'{x:.4f}' for x in C.loc[e].values)}")
        seg = m.loc[max(0, len(m) - 8):]
        print(f"  mean curve peaks at epoch {best} ({m[best]:.4f}); final {m.iloc[-1]:.4f}; slope over the last 8 epochs "
              f"{np.polyfit(seg.index, seg.values, 1)[0] * 10:+.4f}/10 epochs; per-fold peak epochs {[int(c.idxmax()) for c in curves]}")
        out["curve"] = {"mean": m.tolist(), "peak_epoch": best, "per_fold_peak": [int(c.idxmax()) for c in curves]}

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
