"""Masked BCE on soft targets, and the reference losses that the step-0 checks compare against.

Each target cell has a weight w. Cells where the radiology report is silent (18.8% of
cells, soft target 0.07) get weight 1.0, not 0 (data.KneeData.load_study). Every silent
cell is a negative, so masking them would remove only negatives and inflate the training
prevalence (Baker's 0.25 -> 0.47, Fracture 0.07 -> 0.12). Report silence also depends on
the report language, which follows the site, so masking would remove negatives unevenly
by site. The weight stays a per-cell tensor so that the silent-cell weight can change in
one place.

There is no pos_weight, focal loss or class balancing. The 12 targets belong to one study,
so a study cannot be resampled for one label alone, and macro AUC depends only on the
ranking inside each column, which class re-weighting does not target. The label prior
enters through the head bias instead (model.head_bias_from_targets).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# Reference values for fold 0 of folds.csv. The BCE cannot go below the entropy of the
# soft targets, so a lower loss means a bug. At step 0 the loss must equal the
# constant-prior loss; train.py recomputes both per fold and checks within STEP0_TOL.
SOFT_TARGET_ENTROPY_FLOOR = 0.212098
STEP0_TRAIN_LOSS = 0.571590
STEP0_VAL_LOSS = 0.577093
STEP0_TOL = 0.005


def masked_bce(logits, y, w):
    """Weighted BCE-with-logits, normalised by the sum of the weights.

    Returns (loss, weight_sum). Under gradient accumulation, weight each micro-batch loss by
    its own weight_sum and divide by the step's total, not by 1/accum; otherwise studies in
    a small micro-batch get more gradient than studies in a full one.
    """
    per = F.binary_cross_entropy_with_logits(logits.float(), y.float(), reduction="none")
    ws = w.float().sum()
    return (per * w.float()).sum() / ws.clamp_min(1.0), ws


def soft_target_entropy(y, w=None):
    """Entropy of the soft targets, H(t) = -[t log t + (1-t) log(1-t)], weighted as the loss is.

    With soft targets this is the lowest BCE any model can reach, not 0. The gap between
    the loss and this value is the part of the loss that training can still reduce.
    """
    t = np.clip(np.asarray(y, dtype=np.float64), 1e-12, 1 - 1e-12)
    h = -(t * np.log(t) + (1 - t) * np.log(1 - t))
    if w is None:
        return float(h.mean())
    w = np.asarray(w, dtype=np.float64)
    return float((h * w).sum() / max(w.sum(), 1.0))


def constant_prior_loss(y, w=None, prior=None):
    """BCE of a model that predicts only the base rate of each label.

    The loss at step 0 must equal this, because the head bias starts at logit(soft mean)
    and attention starts uniform. A mismatch means the head bias, the target handling or
    the mask is wrong, which a falling loss curve does not show.

    For a validation split, pass `prior` = the training split's mean, because the head bias
    comes from the training split. The validation split's own mean gives a value within
    STEP0_TOL of the right one, so the check would pass while it compares the wrong thing.
    """
    y = np.asarray(y, dtype=np.float64)
    p = y.mean(0, keepdims=True) if prior is None else np.asarray(prior, dtype=np.float64).reshape(1, -1)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    per = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if w is None:
        return float(per.mean())
    w = np.asarray(w, dtype=np.float64)
    return float((per * w).sum() / max(w.sum(), 1.0))
