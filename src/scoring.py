"""The project scoring rule: macro ROC-AUC per fold, averaged over folds, with its SD.

Compute every AUC in the project with this module, so all results follow one rule.

Usage:
    s = score(y_true, oof_pred, fold)             # y_true, oof_pred [n, 12]; fold [n]
    print(report("model", s, baseline=s_base))

With K models that each predict their own held-out fold, there are two ways to get one
number:

  pooled-OOF     concatenate the out-of-fold (OOF) predictions of all K folds, take one AUC
  mean-per-fold  take the AUC inside each fold, average the K values

Pooled-OOF ranks the predictions of different models against each other, so a calibration
offset between the fold models changes the score even when the ranking inside each fold
does not. The rule is therefore mean-per-fold, which also matches the competition (one
model against one held-out set), always reported with the SD over folds. The SD shows how
large a difference must be before it means anything; it is much larger on the site-grouped
folds than on the primary folds.

A column with no positives (or no negatives) in a fold is skipped for that fold, not scored
as 0.5, which would pull the mean toward chance because of fold composition.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

FINDINGS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA",
            "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's",
            "Contusion", "Fracture"]


def macro_auc(y_true, y_pred, *, columns=None):
    """Macro ROC-AUC over one set of studies, without folds. Returns (macro, {column: AUC}).

    Columns with only one class in the set are skipped; macro is NaN if none is left.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    per = {}
    for j in range(y_true.shape[1]):
        col = columns[j] if columns is not None else j
        yj = y_true[:, j]
        if len(np.unique(yj)) < 2:
            continue                      # degenerate in this set: skip, do not score 0.5
        per[col] = float(roc_auc_score(yj, y_pred[:, j]))
    return (float(np.mean(list(per.values()))) if per else float("nan")), per


def score(y_true, y_pred, fold, *, columns=None):
    """Score out-of-fold predictions with the project rule. Returns a dict.

    Args:
        y_true: (n, 12) binary labels.
        y_pred: (n, 12) out-of-fold scores.
        fold: (n,) integer fold id, from data/folds.csv or data/folds_site.csv.

    `macro` (mean over folds) and `sd` are the numbers to report and compare. The dict
    also holds per_fold, per_column and per_column_sd (the same rule per column), n_folds,
    and `pooled` for reference only; never compare a pooled number with a mean-per-fold one.
    """
    columns = list(columns) if columns is not None else FINDINGS
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    fold = np.asarray(fold)

    per_fold, per_fold_cols = [], []
    for f in sorted(np.unique(fold)):
        m = fold == f
        macro_f, cols_f = macro_auc(y_true[m], y_pred[m], columns=columns)
        per_fold.append(macro_f)
        per_fold_cols.append(cols_f)

    # per-column mean across folds, so a per-column comparison uses the same rule
    per_column, per_column_sd = {}, {}
    for c in columns:
        vals = [d[c] for d in per_fold_cols if c in d]
        if vals:
            per_column[c] = float(np.mean(vals))
            per_column_sd[c] = float(np.std(vals))

    pooled, _ = macro_auc(y_true, y_pred, columns=columns)
    return {"macro": float(np.mean(per_fold)),
            "sd": float(np.std(per_fold)),
            "per_fold": [float(x) for x in per_fold],
            "per_column": per_column,
            "per_column_sd": per_column_sd,
            "pooled": pooled,
            "n_folds": int(len(per_fold))}


def report(name, s, baseline=None):
    """Format one model's score as text: its own macro AUC first, then the difference to `baseline`.

    The absolute AUC always comes first, because a difference alone hides whether a model
    is at 0.71 or at 0.85.
    """
    lines = [f"{name}", f"  macro AUC   {s['macro']:.4f} +/- {s['sd']:.4f} "
                        f"(mean over {s['n_folds']} folds)"]
    if baseline is not None:
        d = s["macro"] - baseline["macro"]
        # SD of the difference as if the two means were independent. The models share
        # folds, so this overstates the spread: treat it as an upper bound.
        sd = float(np.hypot(s["sd"], baseline["sd"]))
        lines.append(f"  vs baseline {d:+.4f}   (baseline {baseline['macro']:.4f}, "
                     f"pooled SD ceiling {sd:.4f})")
    lines.append("  per fold    " + "  ".join(f"{v:.3f}" for v in s["per_fold"]))
    lines.append("  per column")
    order = sorted(s["per_column"], key=lambda c: -s["per_column"][c])
    for c in order:
        row = f"    {c:18s} {s['per_column'][c]:.4f} +/- {s['per_column_sd'][c]:.4f}"
        if baseline is not None and c in baseline["per_column"]:
            row += f"   {s['per_column'][c] - baseline['per_column'][c]:+.4f}"
        lines.append(row)
    return "\n".join(lines)
