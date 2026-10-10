"""Reduce per-study attention weights to a few numbers per label, cheap enough to log every epoch.

The raw weights are [12, n_tok] per study, up to 24,000 floats. This module keeps how
concentrated each label's attention is and where it sits on the medial-lateral axis. That
axis depends on the plane (after preprocess.canonicalise):

    coronal, axial : an in-plane axis -> the grid column
    sagittal       : the slice axis   -> the position through the stack

The two groups are reduced separately, because one map over both would cancel the signal.
Grid rows (anterior-posterior) are the control axis: they carry no compartment meaning, so
a label pair that separates as much on rows as on columns shows a per-label offset, not a
spatial preference.

Usage:
    acc = Accumulator(FINDINGS)
    acc.add(w, plane, tfrac)                          # once per study
    acc.contrast("Medial OA", "Lateral OA", "col")    # paired medial-lateral difference
"""
from __future__ import annotations

import numpy as np

GRID = 5
SAG, COR, AX = 0, 1, 2
N_BIN = 10


def reduce_study(w, plane, tfrac):
    """Reduce one study's attention weights to small per-label arrays.

    Args:
        w: [12, n_slice * 25] softmax weights for one study; each row sums to 1.
        plane: [n_slice] int plane id (SAG, COR, AX), in the slice order of w.
        tfrac: [n_slice] position of each slice in its own series, in [0, 1].

    Returns a dict: ppl_frac and max_x_n [12] (concentration); col, row [12, 5] and grid
    [12, 5, 5] from coronal and axial slices; stack [12, N_BIN] from sagittal slices (NaN
    when the study has no slice of that group). col, row, grid and stack are renormalised
    to sum to 1 per label, so they describe shape, not how much mass the plane group has.
    """
    L = w.shape[0]
    n = len(plane)
    g = w.reshape(L, n, GRID, GRID)

    # Perplexity is the effective number of tokens attended to, so ppl / n_tok is 1.0 for
    # a uniform softmax and falls as attention concentrates. max_x_n is 1.0 when uniform.
    e = -(w * np.log(np.clip(w, 1e-12, None))).sum(1)
    out = {"ppl_frac": np.exp(e) / max(w.shape[1], 1),
           "max_x_n": w.max(1) * w.shape[1]}

    ca = np.isin(plane, (COR, AX))
    if ca.any():
        out["col"] = _norm(g[:, ca].sum((1, 2)))     # medial/lateral for coronal + axial
        out["row"] = _norm(g[:, ca].sum((1, 3)))     # the control axis
        # The full 5x5 map per label, which analysis/attention_maps.py saves and renders;
        # col and row are its marginals.
        out["grid"] = _norm(g[:, ca].sum(1).reshape(L, GRID * GRID)).reshape(L, GRID, GRID)
    else:
        out["col"] = out["row"] = np.full((L, GRID), np.nan)
        out["grid"] = np.full((L, GRID, GRID), np.nan)

    sg = plane == SAG
    if sg.any():
        b = np.clip((np.asarray(tfrac)[sg] * N_BIN).astype(int), 0, N_BIN - 1)
        s = w.reshape(L, n, GRID * GRID).sum(2)[:, sg]
        acc = np.zeros((L, N_BIN)); cnt = np.zeros(N_BIN)
        for j, bi in enumerate(b):
            acc[:, bi] += s[:, j]; cnt[bi] += 1
        out["stack"] = _norm(acc / np.clip(cnt, 1, None)[None, :])
    else:
        out["stack"] = np.full((L, N_BIN), np.nan)
    return out


def _norm(a):
    """Rescale each row to sum to 1."""
    return a / np.clip(a.sum(1, keepdims=True), 1e-12, None)


def centre(profile):
    """Centre of mass of each label's profile, on a 0..1 axis."""
    k = profile.shape[-1]
    idx = np.arange(k, dtype=np.float64)
    return (profile * idx).sum(-1) / max(k - 1, 1)


class Accumulator:
    """Collects per-study reductions and reports paired label contrasts."""

    def __init__(self, findings):
        self.F = list(findings)
        self.rows = []

    def add(self, w, plane, tfrac):
        self.rows.append(reduce_study(w, plane, tfrac))

    def summary(self):
        """Mean concentration per label, per-study centres of mass (c_col, c_row, c_stack) and mean maps."""
        if not self.rows:
            return {}
        out = {}
        for k in ("ppl_frac", "max_x_n"):
            out[k] = np.nanmean(np.stack([r[k] for r in self.rows]), 0)
        for k in ("col", "row", "stack"):
            A = np.stack([centre(r[k]) for r in self.rows])       # [n_study, 12]
            out["c_" + k] = A
        # Mean maps over studies, for saving and rendering. A study with no slice of the
        # relevant plane contributes NaN and is skipped by nanmean.
        for k in ("grid", "stack"):
            out["mean_" + k] = np.nanmean(np.stack([r[k] for r in self.rows]), 0)
        return out

    def contrast(self, a, b, axis="col"):
        """Paired within-study difference in centre of mass (label a minus label b) on one axis.

        Returns n, mean, sd, the paired t statistic and `agree` (the share of studies with
        the majority sign), or None with fewer than two finite differences.
        """
        s = self.summary()
        if not s:
            return None
        ia, ib = self.F.index(a), self.F.index(b)
        d = s["c_" + axis][:, ia] - s["c_" + axis][:, ib]
        d = d[np.isfinite(d)]
        if len(d) < 2:
            return None
        sd = d.std(ddof=1)
        return {"n": len(d), "mean": float(d.mean()), "sd": float(sd),
                "t": float(abs(d.mean()) / max(sd / np.sqrt(len(d)), 1e-12)),
                "agree": float(max((d > 0).mean(), (d < 0).mean()))}
