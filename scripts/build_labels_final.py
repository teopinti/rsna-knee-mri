"""Build the final training labels: severity labels, LLM re-read and out-of-fold predictions.

Usage:
    python scripts/build_labels_final.py --reread data/labels/reread.csv

For the 4,349 studies without expert labels, each cell is

    round(clip(0.25 * severity + 0.25 * reread + 0.5 * oof, 0, 1), 4)

  severity  labels_v1_sev2_oaA.csv from scripts/build_labels_severity.py
  reread    the LLM re-read of the reports against the host's rubric (docs/reread_prompt.md):
            per finding, the model's probability that the expert label is positive
  oof       pooled five-fold out-of-fold predictions (K=32 slices) of a model trained on
            the severity labels

The 58 expert-labelled studies keep their expert labels. Because half of every target is a
model prediction, cross-validation of a model trained on this file is optimistic; compare
such models on the public leaderboard instead.

Writes data/labels_v1_sev2_oaA_rrA_oof50.csv.
"""
import argparse
import hashlib
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(REPO, "data")
KEYS = ["acl", "mcl", "medial_meniscus", "lateral_meniscus", "medial_oa", "lateral_oa", "pf_oa",
        "effusion", "synovitis", "bakers", "contusion", "fracture"]       # re-read column names
TEACHER = os.path.join(REPO, "runs", "cloud", "f{k}_rinb_hold90_e30_s345_geom_sev2A_enc5e5", "oof_k32.npz")
W_SEVERITY, W_REREAD, W_OOF = 0.25, 0.25, 0.5


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reread", required=True, help="CSV with StudyInstanceUID and one probability column per finding")
    ap.add_argument("--teacher", default=TEACHER, help="OOF file per fold; {k} is the fold number")
    ap.add_argument("--out", default=os.path.join(D, "labels_v1_sev2_oaA_rrA_oof50.csv"))
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    base = pd.read_csv(os.path.join(D, "labels_v1_sev2_oaA.csv")).set_index("StudyInstanceUID")
    cols = list(base.columns)
    train = pd.read_csv(os.path.join(D, "train.csv")).set_index("StudyInstanceUID")
    gold = set(train.index[train[cols].notna().all(axis=1)])
    assert len(gold) == 58
    rr = pd.read_csv(args.reread).set_index("StudyInstanceUID")

    oof = {}
    for k in range(5):
        z = np.load(args.teacher.format(k=k), allow_pickle=True)
        assert [str(x) for x in z["findings"]] == cols
        for s, row in zip(z["studies"], z["p"]):
            assert str(s) not in oof
            oof[str(s)] = row.astype(float)

    ng = [s for s in base.index if s not in gold]
    assert set(ng) == set(rr.index) and len(ng) == 4349
    S = base.loc[ng, cols].values
    R = rr.loc[ng, KEYS].values
    O = np.stack([oof[s] for s in ng])
    new = np.round(np.clip(W_SEVERITY * S + W_REREAD * R + W_OOF * O, 0, 1), 4)

    lab = base.copy()
    lab.loc[ng, cols] = new
    assert np.array_equal(lab.loc[sorted(gold), cols].values, train.loc[sorted(gold), cols].values.astype(float))
    lab.reset_index().to_csv(args.out, index=False)
    back = pd.read_csv(args.out).set_index("StudyInstanceUID")
    assert np.array_equal(back.values, lab.values)
    print(f"wrote {args.out}  md5 {md5(args.out)}  mean target {new.mean():.4f}")


if __name__ == "__main__":
    main()
