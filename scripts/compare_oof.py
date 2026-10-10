#!/usr/bin/env python
"""Compare one run with a control on the same validation studies, with a paired study bootstrap.

Usage:
    python scripts/compare_oof.py runs/cloud/f0_<tag>/oof.npz --control runs/cloud/f0_<base>/oof.npz
    python scripts/compare_oof.py runs/cloud/f0_<tag>/oof_k32.npz --control runs/cloud/f0_<base>/oof_k32.npz --json out.json

Both files are in train.py's oof.npz format and must cover the same fold: studies are aligned by ID, and a
study missing from either side stops the comparison. The report gives each run's macro AUC, the paired
bootstrap of the difference (2.5th and 97.5th percentiles, SD, share positive), the per-column deltas, and
each run's collapse measure: the mean |Spearman| over the 66 column pairs of the predictions.

Both files must be scored on the same bags (same S, K and grid phases). train.py validates at --eval-K (16 by
default) while the submission uses K=32, and K alone changes the AUC; the probabilities do not show which K
made them. scoring_config reads the bags from the file's eval_S / eval_K / eval_phases keys (written by
scripts/slice_sweep.py) or, for a run's own oof.npz, from the manifest.json beside it. A file with neither,
or a mismatch, is refused.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
import scoring as S      # noqa: E402


def scoring_config(path):
    """Return the (S, K, grid phases) that an OOF file was scored with, or None when it cannot tell.

    Order: the file's own eval_S / eval_K / eval_phases keys; then, only for a file named oof.npz, the
    manifest.json beside it. train.py validates in grid mode at phase 0.5 (data.Batcher forces both when
    augmentation is off), with S = eval_S and K = eval_K.
    """
    z = np.load(path, allow_pickle=True)
    if "eval_K" in z.files:
        return int(z["eval_S"]), int(z["eval_K"]), tuple(float(p) for p in np.atleast_1d(z["eval_phases"]))
    man = os.path.join(os.path.dirname(os.path.abspath(path)), "manifest.json")
    if os.path.basename(path) == "oof.npz" and os.path.exists(man):
        argv = json.load(open(man)).get("argv", {})
        if "eval_S" in argv and "eval_K" in argv:
            return int(argv["eval_S"]), int(argv["eval_K"]), (0.5,)
    return None


def describe(cfg):
    """Format a scoring config for messages."""
    return f"S={cfg[0]} K={cfg[1]} grid phase {'/'.join(f'{p:g}' for p in cfg[2])}"


def require_same_scoring(run, control):
    """Exit unless both files were scored on the same bags. Returns the shared config."""
    a, b = scoring_config(run), scoring_config(control)
    for path, cfg in ((run, a), (control, b)):
        if cfg is None:
            sys.exit(f"cannot tell which bags {path} was scored with: it has no eval_K key and is not an "
                     f"oof.npz with a manifest.json beside it; refusing to compare")
    if a != b:
        sys.exit(f"the two files were scored on different bags: run {describe(a)}, control {describe(b)}. "
                 f"Rescore so both match (scripts/slice_sweep.py --arms k32 --oof-dir <run> writes oof_k32.npz)")
    return a


def load(path):
    """Return (studies, P, binary labels, findings, epoch or None) from an OOF file."""
    z = np.load(path, allow_pickle=True)
    return ([str(s) for s in z["studies"]], z["p"].astype(np.float64),
            (z["y"] >= 0.5).astype(int), list(z["findings"]), int(z["epoch"]) if "epoch" in z else None)


def collapse(P):
    """Mean |Spearman| over all column pairs of P; a high value means the columns rank studies alike."""
    n = P.shape[1]
    r = [abs(spearmanr(P[:, i], P[:, j]).correlation) for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(r))


def paired(Y, P, Q, F, boot=2000, seed=20260913):
    """Paired study bootstrap of macro AUC(P) - macro AUC(Q): 2.5/97.5 percentiles, SD and share > 0."""
    rng = np.random.default_rng(seed)
    d = np.empty(boot)
    for b in range(boot):
        ix = rng.integers(0, len(Y), len(Y))
        d[b] = S.macro_auc(Y[ix], P[ix], columns=F)[0] - S.macro_auc(Y[ix], Q[ix], columns=F)[0]
    return dict(lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                sd=float(d.std()), p_pos=float(np.mean(d > 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--control", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    cfg = require_same_scoring(a.run, a.control)
    s_r, P, Y, F, ep_r = load(a.run)
    s_c, Q, Yc, Fc, ep_c = load(a.control)
    if F != Fc:
        sys.exit(f"findings differ: {F} vs {Fc}")
    idx = {s: i for i, s in enumerate(s_c)}
    missing = [s for s in s_r if s not in idx]
    if missing or len(s_r) != len(s_c):
        sys.exit(f"study sets differ: {len(missing)} of the run's {len(s_r)} studies are not in the "
                 f"control's {len(s_c)}; the two runs are not on the same fold")
    order = [idx[s] for s in s_r]
    Q, Yc = Q[order], Yc[order]
    if not (Y == Yc).all():
        sys.exit("labels differ for the same studies; different label files?")

    m_r, per_r = S.macro_auc(Y, P, columns=F)
    m_c, per_c = S.macro_auc(Y, Q, columns=F)
    pb = paired(Y, P, Q, F, boot=a.boot)
    c_r, c_c = collapse(P), collapse(Q)

    name_r, name_c = a.run, a.control
    print(f"run      {name_r}  epoch {ep_r}  macro {m_r:.4f}  collapse {c_r:.3f}")
    print(f"control  {name_c}  epoch {ep_c}  macro {m_c:.4f}  collapse {c_c:.3f}")
    print(f"paired   {m_r - m_c:+.4f}  [{pb['lo']:+.4f}, {pb['hi']:+.4f}]  sd {pb['sd']:.4f}  "
          f"P(>0) {pb['p_pos']:.3f}  n {len(Y)}  boot {a.boot}")
    print(f"bags     {describe(cfg)}, both files")
    print(f"  {'column':<18}{'run':>8}{'control':>9}{'delta':>9}")
    for f in sorted(F, key=lambda f: per_r.get(f, 0) - per_c.get(f, 0)):
        print(f"  {f:<18}{per_r.get(f, float('nan')):>8.4f}{per_c.get(f, float('nan')):>9.4f}"
              f"{per_r.get(f, float('nan')) - per_c.get(f, float('nan')):>+9.4f}")
    if a.json:
        out = dict(run=name_r, control=name_c, epoch_run=ep_r, epoch_control=ep_c,
                   bags=dict(S=cfg[0], K=cfg[1], phases=list(cfg[2])),
                   macro_run=m_r, macro_control=m_c, delta=m_r - m_c, paired=pb,
                   collapse_run=c_r, collapse_control=c_c, n=int(len(Y)),
                   per_column={f: dict(run=per_r.get(f), control=per_c.get(f)) for f in F})
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
