"""Check how well a model ranks severe report findings above mild ones, from saved OOF predictions.

Usage:
    python scripts/severity_check.py runs/cloud/f0_<tag>/oof.npz [more oof.npz ...]
    python scripts/severity_check.py runs/cloud/f0_<tag>/oof.npz --control runs/cloud/f0_<base>/oof.npz [--key recut]

The expert annotators set the positive line higher than the reports do (grade 1-2 sprains are never
positive in the 58 expert-labelled studies), but labels_v1 gives a grade 1 MCL sprain 0.91 and a complete
tear 0.97. The severity grades come from the pilkwang report-label dataset (report_labels_v2.csv), a second
LLM reading of the same reports, not ground truth:

    0.08 no   0.28 unk   0.68 mild   0.82 moderate or unqualified   0.94 marked

Default mode, per column, on the OOF studies without the expert-labelled ones:
    marked>mild   AUC of the model score, marked against mild
    mod+>mild     AUC, moderate or marked against mild
    mild>no       AUC, mild against no: how far the model lifts a mild mention above a denial
    lenient       AUC with positive = any mention, negative = no or unk
    strict        AUC with positive = moderate or marked, negative = everything else
    target m>m    the marked>mild AUC of the training target (labels_v1)

--control mode compares each run with a control on the same studies, with a paired bootstrap: per-column
AUCs against an approximation of the expert rubric (the "host" scores) and severity-order AUCs.
Intervals are 95% study bootstrap. An AUC needs at least MIN_GROUP studies in each group.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_oof import describe, require_same_scoring   # noqa: E402

PILKWANG = os.path.join(_REPO, "data", "labels", "pilkwang_rsna-knee-llm-labels", "report_labels_v2.csv")
STATE = {0.08: "no", 0.28: "unk", 0.68: "mild", 0.82: "mod", 0.94: "marked"}
MIN_GROUP = 10


def auc(pos, neg, min_group=MIN_GROUP):
    """Mann-Whitney AUC with average ranks for ties; nan when a group is too small."""
    if len(pos) < min_group or len(neg) < min_group:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(score, state, target):
    """score, target: [n] floats; state: [n] strings. One dict of AUCs."""
    yes = np.isin(state, ["mild", "mod", "marked"])
    sev = np.isin(state, ["mod", "marked"])
    return {
        "marked>mild": auc(score[state == "marked"], score[state == "mild"]),
        "mod+>mild": auc(score[sev], score[state == "mild"]),
        "mild>no": auc(score[state == "mild"], score[state == "no"]),
        "lenient": auc(score[yes], score[~yes]),
        "strict": auc(score[sev], score[~sev]),
        "target m>m": auc(target[state == "marked"], target[state == "mild"]),
    }


# The expert rubric: ACL and MCL need a high-grade tear, the three OA columns >50% cartilage loss over about
# 1 cm, Effusion and Baker's a moderate or large amount; borderline findings are negative. Approximated with
# the report grades: marked for the first five columns, moderate-or-marked for the next two, any mention for
# the rest (their rule is not a severity grade).
RUBRIC_MARKED = ("ACL", "MCL", "Medial OA", "Lateral OA", "PF OA")
RUBRIC_MODPLUS = ("Effusion", "Baker's")
OA = ("Medial OA", "Lateral OA", "PF OA")
# The recut key also puts Contusion and Fracture at moderate-or-marked. The rubric defines those two by type,
# not grade, so the standard key counts any mention. But in the expert labels a report-mild contusion is positive
# in 2/9 studies and a report-mild fracture in 1/4, so "any mention" puts a mostly negative group on the positive
# side. The recut key agrees better with the public leaderboard; "standard" stays the default so that earlier
# results stay comparable.
RECUT_MODPLUS = RUBRIC_MODPLUS + ("Contusion", "Fracture")
KEYS = {"standard": RUBRIC_MODPLUS, "recut": RECUT_MODPLUS}
KEY = {"name": "standard", "modplus": RUBRIC_MODPLUS}


def set_key(name):
    """Set the rubric key that rubric_positive uses: 'standard' or 'recut' (Contusion and Fracture at mod+)."""
    KEY["name"] = name
    KEY["modplus"] = KEYS[name]


def rubric_positive(state, finding):
    """Return a boolean mask of the grades that count as positive for `finding` under the active key."""
    if finding in RUBRIC_MARKED:
        return state == "marked"
    if finding in KEY["modplus"]:
        return np.isin(state, ["mod", "marked"])
    return np.isin(state, ["mild", "mod", "marked"])


def paired_scores(P, states, findings, idx, min_group=MIN_GROUP):
    """Return the rubric-key AUCs ("host ...", per column, macro and OA mean) and severity-order AUCs on `idx`."""
    out = {}
    host = []
    for j, f in enumerate(findings):
        st, p = states[f][idx], P[idx, j]
        pos = rubric_positive(st, f)
        a = auc(p[pos], p[~pos], min_group)
        out[f"host {f}"] = a
        if np.isfinite(a):
            host.append(a)
    out["host macro"] = float(np.mean(host)) if host else float("nan")
    oa = [out[f"host {f}"] for f in OA]
    out["host OA mean"] = float(np.mean(oa)) if all(np.isfinite(oa)) else float("nan")
    for f in OA:
        st, p = states[f][idx], P[idx, findings.index(f)]
        out[f"order {f}: marked>moderate"] = auc(p[st == "marked"], p[st == "mod"])
        out[f"order {f}: moderate>mild"] = auc(p[st == "mod"], p[st == "mild"])
    st, p = states["Effusion"][idx], P[idx, findings.index("Effusion")]
    out["order Effusion: moderate+>mild"] = auc(p[np.isin(st, ["mod", "marked"])], p[st == "mild"])
    # Baker's and MCL have mild lowered in the severity labels, as Effusion, so check their order too.
    for f in ("Baker's", "MCL"):
        st, p = states[f][idx], P[idx, findings.index(f)]
        out[f"order {f}: moderate+>mild"] = auc(p[np.isin(st, ["mod", "marked"])], p[st == "mild"])
    return out


def paired_report(run_path, control_path, pk, gold_ids, boot, seed, lang_path):
    """Compare a run with a control on the same studies: rubric-key and severity-order AUCs, paired bootstrap.

    Both files must be scored on the same bags (S, K, grid phases); compare_oof.require_same_scoring exits
    otherwise. Returns {score name: run, control, delta, ci, p_gt_0}."""
    bags = require_same_scoring(run_path, control_path)

    def load(path):
        z = np.load(path, allow_pickle=True)
        s = np.array([str(x) for x in z["studies"]])
        return s, z["p"].astype(np.float64), [str(f) for f in z["findings"]]
    s_r, P_r, F = load(run_path)
    s_c, P_c, F_c = load(control_path)
    if F != F_c or set(s_r) != set(s_c):
        sys.exit("run and control differ in findings or studies; they must share a fold")
    order = {s: i for i, s in enumerate(s_c)}
    P_c = P_c[[order[s] for s in s_r]]
    keep = np.array([s in pk.index and s not in gold_ids for s in s_r])
    studies, P_r, P_c = s_r[keep], P_r[keep], P_c[keep]
    states = {f: pk.loc[studies, f].round(2).map(STATE).fillna("unk").values for f in F}
    full = np.arange(len(studies))
    r, c = paired_scores(P_r, states, F, full), paired_scores(P_c, states, F, full)
    rng = np.random.default_rng(seed)
    deltas = {k: [] for k in r}
    for _ in range(boot):
        idx = rng.integers(0, len(studies), len(studies))
        rb, cb = paired_scores(P_r, states, F, idx), paired_scores(P_c, states, F, idx)
        for k in r:
            deltas[k].append(rb[k] - cb[k])
    print(f"\nrun     {run_path}\ncontrol {control_path}\n{len(studies)} studies (gold and the study "
          f"without a pilkwang grade dropped), paired bootstrap x{boot}, bags {describe(bags)}")
    print(f"  {'score':44s} {'run':>7s} {'control':>7s}   {'delta':>7s}  95% interval       P(>0)")
    result = {}
    for k in r:
        if not (np.isfinite(r[k]) and np.isfinite(c[k])):
            print(f"  {k:44s} {'n/a':>7s} {'n/a':>7s}   fewer than {MIN_GROUP} studies in a group on this fold")
            result[k] = dict(run=None, control=None, delta=None, ci=None, p_gt_0=None)
            continue
        d = np.array(deltas[k], dtype=np.float64)
        d = d[np.isfinite(d)]
        lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
        pgt = float((d > 0).mean())
        print(f"  {k:44s} {r[k]:7.4f} {c[k]:7.4f}   {r[k]-c[k]:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {pgt:.3f}")
        result[k] = dict(run=r[k], control=c[k], delta=r[k] - c[k], ci=[lo, hi], p_gt_0=pgt)
    if lang_path and os.path.exists(lang_path):
        lang = pd.read_csv(lang_path).set_index("StudyInstanceUID")["lang"].reindex(studies).values
        print("  host OA mean by report language, groups of at least 5 (point estimates, noisy):")
        for l in pd.Series(lang).value_counts().index:
            idx = np.where(lang == l)[0]
            rr = paired_scores(P_r, states, F, idx, min_group=5)
            cc = paired_scores(P_c, states, F, idx, min_group=5)
            a, b = rr["host OA mean"], cc["host OA mean"]
            print(f"    {l}  n {len(idx):4d}  " + (f"run {a:.4f}  control {b:.4f}  delta {a - b:+.4f}"
                                                   if np.isfinite(a) and np.isfinite(b) else "too few marked OA"))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oof", nargs="+")
    ap.add_argument("--pilkwang", default=PILKWANG)
    ap.add_argument("--labels", default=os.path.join(_REPO, "data", "labels_v1.csv"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    ap.add_argument("--control", default="",
                    help="oof.npz of the control run: switch to the paired rubric-key report for each oof")
    ap.add_argument("--key", choices=sorted(KEYS), default="standard",
                    help="rubric key: 'standard' or 'recut' (Contusion and Fracture positive only at moderate or marked)")
    args = ap.parse_args()
    set_key(args.key)
    if args.key != "standard":
        print(f"rubric key: {args.key} (moderate-or-marked for {', '.join(KEY['modplus'])}); not the standard key")

    pk = pd.read_csv(args.pilkwang).set_index("StudyInstanceUID")
    lab = pd.read_csv(args.labels).set_index("StudyInstanceUID")
    gold = pd.read_csv(os.path.join(_REPO, "data", "train.csv")).set_index("StudyInstanceUID")
    gold_ids = set(gold.index[gold.drop(columns=["Report"]).notna().any(axis=1)])
    out = {}

    if args.control:
        for path in args.oof:
            out[path] = paired_report(path, args.control, pk, gold_ids, args.boot, args.seed,
                                      os.path.join(_REPO, "data", "report_language.csv"))
        if args.json:
            with open(args.json, "w") as fh:
                json.dump(out, fh, indent=1, default=float)
            print(f"\nwrote {args.json}")
        return

    for path in args.oof:
        z = np.load(path, allow_pickle=True)
        studies = np.array([str(s) for s in z["studies"]])
        findings = [str(f) for f in z["findings"]]
        keep = np.array([s in pk.index and s not in gold_ids for s in studies])
        studies, P = studies[keep], z["p"][keep].astype(np.float64)
        T = lab.loc[studies, findings].values.astype(np.float64)
        rng = np.random.default_rng(args.seed)
        boots = [rng.integers(0, len(studies), len(studies)) for _ in range(args.boot)]
        name = os.path.basename(os.path.dirname(path))
        print(f"\n{name}: {len(studies)} studies ({int((~keep).sum())} dropped: gold or no pilkwang row), "
              f"{args.boot} bootstrap resamples")
        counts_hdr = "  n no/unk/mild/mod/marked"
        print(f"  {'column':17s} {'marked>mild':>19s} {'mod+>mild':>19s} {'mild>no':>19s} "
              f"{'lenient':>7s} {'strict':>7s} {'strict-len':>19s} {'target m>m':>10s}{counts_hdr}")
        out[name] = {}
        for j, f in enumerate(findings):
            st = pk.loc[studies, f].round(2).map(STATE).fillna("unk").values
            m = metrics(P[:, j], st, T[:, j])
            bs = []
            for idx in boots:
                b = metrics(P[idx, j], st[idx], T[idx, j])
                bs.append([b["marked>mild"], b["mod+>mild"], b["mild>no"], b["strict"] - b["lenient"]])
            bs = np.array(bs)
            lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
            gap = m["strict"] - m["lenient"]
            n = {k: int((st == k).sum()) for k in ["no", "unk", "mild", "mod", "marked"]}

            def ci(v, i):
                return f"{v:.3f} [{lo[i]:.2f},{hi[i]:.2f}]" if np.isfinite(v) else f"{'n/a':>19s}"
            print(f"  {f:17s} {ci(m['marked>mild'], 0):>19s} {ci(m['mod+>mild'], 1):>19s} "
                  f"{ci(m['mild>no'], 2):>19s} {m['lenient']:7.3f} {m['strict']:7.3f} "
                  f"{gap:+.3f} [{lo[3]:+.2f},{hi[3]:+.2f}] {m['target m>m']:10.3f}  "
                  f"{n['no']}/{n['unk']}/{n['mild']}/{n['mod']}/{n['marked']}")
            out[name][f] = dict(m, n=n, ci_marked_mild=[lo[0], hi[0]], ci_mod_mild=[lo[1], hi[1]],
                                ci_mild_no=[lo[2], hi[2]], ci_strict_minus_lenient=[lo[3], hi[3]])
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    sys.exit(main())
