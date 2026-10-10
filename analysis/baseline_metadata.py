"""Measure how well the 12 findings can be predicted from series metadata alone, without a
pixel model.

Usage:
    python analysis/baseline_metadata.py                       # labels_v0.csv
    python analysis/baseline_metadata.py --labels labels_v1.csv

Writes out-of-fold probabilities to data/baseline_metadata<tag>.csv (folds.csv) and
data/baseline_metadata<tag>_site.csv (folds_site.csv), plus
data/baseline_metadata<tag>.meta.json with the scores; <tag> names a non-default labels
file. scripts/scorecard.py reads the CSVs as the metadata-only baseline.

One gradient-boosted classifier per finding uses only the cache index sidecars: slice
counts, pixel spacing, pad fraction, plane counts, side, the fat-suppression flag, and the
intensity statistics preprocess.py computed from the decoded pixels (27 of the 75
features). No image is opened here, but each series' intensity distribution is in the
features, so this is stronger than a headers-only baseline. The gap between the folds.csv
and folds_site.csv scores is the share of the signal that comes from scanner identity, and
the per-finding scores show which findings metadata alone can reach. Pixel models report
their own macro AUC first, then the difference from this baseline. Same cache, labels and
folds give the same numbers.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import scoring as S

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(REPO, "data")
SEED = 20260824
LABEL_THRESHOLD = 0.5   # soft labels are binarised for AUC; the threshold only decides
                        # which studies count as positive.

# Per-series sidecar fields. preprocess.py computes each from the DICOM, so each exists at
# test time. Cache bookkeeping (shard, part, offset, contract hashes) is excluded: it
# describes the build, not the study.
SERIES_NUM = ["n_slices", "quant_lo", "quant_hi", "clipped_frac", "pad_frac",
              "p01", "p50", "p99", "p999", "mean", "std",
              "src_mm_per_px_row", "src_mm_per_px_col", "slice_spacing_mm",
              "centre_x_mm", "rescale_slope", "pixel_representation"]


def build_features(ix: pd.DataFrame) -> pd.DataFrame:
    """One row per study. Series are aggregated by mean/min/max, plus plane counts."""
    d = ix.copy()
    for p in ("Sagittal", "Coronal", "Axial"):
        d[f"is_{p}"] = (d.plane == p).astype(int)
    d["unknown_side"] = (d.side == "unknown").astype(int)
    d["side_is_L"] = (d.side == "L").astype(int)
    # `fat_suppression` is int64 {0, 1} in the cache index. Parse it as a number, with a
    # string fallback because the hidden test set may type it differently.
    _fs = pd.to_numeric(d.fat_suppression, errors="coerce")
    d["fat_sup"] = _fs.fillna(
        d.fat_suppression.astype(str).str.lower().isin(("true", "yes", "y", "t")).astype(int)
    ).astype(int)
    cols = SERIES_NUM + ["is_Sagittal", "is_Coronal", "is_Axial",
                         "unknown_side", "side_is_L", "fat_sup"]
    g = d.groupby("study")[cols].agg(["mean", "min", "max"])
    g.columns = [f"{a}__{b}" for a, b in g.columns]
    g["n_series"] = d.groupby("study").size()
    for p in ("Sagittal", "Coronal", "Axial"):
        g[f"n_{p}"] = d[d.plane == p].groupby("study").size().reindex(g.index).fillna(0)
    g["n_slices__total"] = d.groupby("study").n_slices.sum()
    g["centre_x__spread"] = (d.groupby("study").centre_x_mm.max()
                             - d.groupby("study").centre_x_mm.min())
    return g


def fit_oof(X, Y, fold):
    """Return OOF probabilities: one model per fold and finding, each scoring its held-out fold."""
    oof = np.zeros((X.shape[0], Y.shape[1]), dtype=np.float64)
    for f in sorted(np.unique(fold)):
        tr, te = fold != f, fold == f
        for j in range(Y.shape[1]):
            m = HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.08, max_depth=4,
                random_state=SEED).fit(X[tr], Y[tr, j])
            oof[te, j] = m.predict_proba(X[te])[:, 1]
    return oof


def main():
    ix = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(D, "cache", "index_s*.csv")))],
                   ignore_index=True)
    ix = ix[ix.split == "train_series"]
    feat = build_features(ix)

    labels_file = "labels_v0.csv"
    if "--labels" in sys.argv:
        labels_file = sys.argv[sys.argv.index("--labels") + 1]
    tag = "" if labels_file == "labels_v0.csv" else "_" + labels_file.replace("labels_", "").replace(".csv", "")
    print(f"labels: {labels_file}")
    lab = pd.read_csv(os.path.join(D, labels_file)).set_index("StudyInstanceUID")
    C = list(lab.columns)
    assert C == S.FINDINGS, "label columns drifted from scoring.FINDINGS"
    idx = [s for s in lab.index if s in feat.index]
    assert len(idx) == len(lab), f"{len(lab) - len(idx)} studies missing from the cache"

    X = feat.loc[idx].values.astype(np.float32)
    Y = (lab.loc[idx].values >= LABEL_THRESHOLD).astype(int)
    print(f"{X.shape[0]:,} studies  {X.shape[1]} sidecar features "
          f"(no image opened; 27 of them are statistics OF decoded pixels)")
    print(f"positives per finding: "
          + ", ".join(f"{c} {100*Y[:, j].mean():.0f}%" for j, c in enumerate(C)))

    results, preds = {}, {}
    for fname, fcol in (("folds.csv", "fold5"), ("folds_site.csv", "fold")):
        F = pd.read_csv(os.path.join(D, fname)).set_index("StudyInstanceUID")
        fold = F.loc[idx, fcol].values
        oof = fit_oof(X, Y, fold)
        s = S.score(Y, oof, fold, columns=C)
        results[fname] = s
        preds[fname] = oof
        print("\n" + S.report(f"metadata-only, {fname}", s))

    prim, site = results["folds.csv"], results["folds_site.csv"]
    print(f"\nSITE-CORRELATED SHARE: {prim['macro']:.4f} primary - {site['macro']:.4f} "
          f"site-grouped = {prim['macro'] - site['macro']:.4f} of the signal is scanner "
          f"identity.\n{site['macro'] - 0.5:.4f} above chance survives the site split "
          f"and is protocol physics, which exists at test time too.")

    out = pd.DataFrame(preds["folds.csv"], index=idx, columns=C)
    out.index.name = "StudyInstanceUID"
    out.to_csv(os.path.join(D, f"baseline_metadata{tag}.csv"))
    site_out = pd.DataFrame(preds["folds_site.csv"], index=idx, columns=C)
    site_out.index.name = "StudyInstanceUID"
    site_out.to_csv(os.path.join(D, f"baseline_metadata{tag}_site.csv"))

    meta = {"seed": SEED, "n_features": int(X.shape[1]), "n_studies": int(X.shape[0]),
            "label_threshold": LABEL_THRESHOLD,
            "labels_file": labels_file,
            "labels_md5": hashlib.md5(open(os.path.join(D, labels_file), "rb").read()).hexdigest(),
            "scoring_rule": "mean-per-fold macro ROC-AUC, SD reported, degenerate columns skipped",
            "results": {k: {kk: vv for kk, vv in v.items()} for k, v in results.items()},
            "note": "THE NULL for every pixel model. Report own AUC first, then the delta."}
    json.dump(meta, open(os.path.join(D, f"baseline_metadata{tag}.meta.json"), "w"), indent=2)
    for p in (f"baseline_metadata{tag}.csv", f"baseline_metadata{tag}_site.csv"):
        h = hashlib.md5(open(os.path.join(D, p), "rb").read()).hexdigest()
        print(f"  {h}  data/{p}")


if __name__ == "__main__":
    main()
