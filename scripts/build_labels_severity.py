"""Build severity-aware training labels from labels_v1.csv and per-finding report severity grades.

Usage:
    python scripts/build_labels_severity.py                       # stops at the first file that exists
    python scripts/build_labels_severity.py --only labels_v1_sev2_oaA.csv --force

labels_v1 follows the reports, so a mild OA mention gets about 0.91 and a marked one 0.98. The expert
rubric is stricter: OA needs >50% cartilage thickness loss over about 1 cm, effusion must be moderate
or large. The pilkwang report-label dataset (report_labels_v2.csv) grades each report-positive cell as
mild (0.68), moderate or unqualified (0.82) or marked (0.94). For a mapped grade the new label is
min(labels_v1, cap), so labels only go down (the Fracture silence floor is the one exception). Other
cells, the 58 expert-labelled studies and the one study without a grade row are copied unchanged.

Each file goes to data/ with a .meta.json (md5s, mapping, per-grade counts):

    labels_v1_oa_sev.csv          Medial, Lateral and PF OA: mild -> 0.10, moderate -> 0.35
    labels_v1_eff_sev.csv         Effusion: mild -> 0.50
    labels_v1_oaeff_sev.csv       both of the above
    labels_v1_sev2_oaA.csv        Effusion and Baker's mild -> 0.50, MCL mild -> 0.40, OA as oa_sev,
                                  Lateral OA leak cells capped at 0.10
    labels_v1_sev2_oaB.csv        as oaA with OA mild -> 0.50, moderate -> 0.65, leak cap 0.50
    labels_v1_sev2_oaC.csv        Effusion, Baker's and MCL only; OA as labels_v1
    labels_v1_sev3_acl.csv        oaA plus ACL mild -> 0.10, moderate -> 0.35, order-preserving
    labels_v1_sev2_oaA_cfrac.csv  oaA plus Contusion and Fracture, order-preserving, Fracture silence floor

train.py --train-labels <file> applies a file to the fold's training studies only; validation keeps
labels_v1, so CV stays comparable across label files. The script does not overwrite a file without
--force, because the md5 in its meta file identifies the labels a run trained on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(_REPO, "data")
LABELS = os.path.join(DATA, "labels_v1.csv")
PILKWANG = os.path.join(DATA, "labels", "pilkwang_rsna-knee-llm-labels", "report_labels_v2.csv")
GRADE = {0.08: "denied", 0.28: "unmentioned", 0.68: "mild", 0.82: "moderate", 0.94: "marked"}

# Grade -> cap maps. Each *_RULE string gives the reason for its map and is written to the meta file.
OA_MAP = {"mild": 0.10, "moderate": 0.35}
OA_MAP_B = {"mild": 0.50, "moderate": 0.65}
EFF_MAP = {"mild": 0.50}
BAKER_MAP = {"mild": 0.50}
MCL_MAP = {"mild": 0.40}
ACL_MAP = {"mild": 0.10, "moderate": 0.35}
OA_RULE = "host: OA positive only with >50% cartilage thickness loss over ~1 cm or more"
OA_B_RULE = ("gentler OA map: mild 0.50 and moderate 0.65 keep the grade order, above "
             "silence and below marked, where 0.10/0.35 put both next to silence")
EFF_RULE = ("host: effusion positive only when moderate or large; report-mild effusion is close "
            "to a coin flip for the annotators, so mild goes to 0.50, not lower")
BAKER_RULE = ("host: Baker's positive only for a moderate or large collection; a small cyst is negative, so "
              "mild goes to 0.50, as effusion")
MCL_RULE = ("host: MCL positive only for a high-grade partial or complete acute tear, low-grade sprains negative "
            "(gold audit: grade 1-2 sprains 0 of 11 positive); mild goes to 0.40, not lower, because MCL 'mild' "
            "follows site style")
LEAK_RULE = ("leak cap: Lateral OA cells where labels_v1 >= 0.5 but pilkwang grades the "
             "column unmentioned or denied keep the report labeller's positive while every graded mild cell is "
             "lowered; they are capped at the variant's mild value")
LEAK_GRADES = ("unmentioned", "denied")
ACL_RULE = ("host: ACL positive only for a high-grade or complete tear. The 58 expert-labelled studies put the "
            "line at moderate|marked: mild 0/5 positive, moderate 1/5, marked 22/22, and ACL is the one column "
            "where the rubric approximation is verified correct. ACL keeps the flat report values today, so it "
            "gets the OA ladder's values, mild 0.10 and moderate 0.35")
SQUASH_RULE = ("order-preserving instead of min(): ACL's mild band spans p10 0.04 to p90 0.91, so a flat cap "
               "collapses 289 cells onto one constant and destroys the report labeller's within-grade ordering "
               "(measured worth AUC 0.621 inside the effusion group). Each mapped grade's cells are mapped by "
               "rank into [previous cap, this cap], then min() with the old value so labels still only go down")
OA_COLS = ["Medial OA", "Lateral OA", "PF OA"]
SEV2_BASE = {"Effusion": EFF_MAP, "Baker's": BAKER_MAP, "MCL": MCL_MAP}
GRADE_ORDER = ["denied", "unmentioned", "mild", "moderate", "marked"]

# Contusion and Fracture: each cap is that grade's positive rate in the 58 expert-labelled studies, applied
# as order-preserving bands (squash) as for ACL. Marked cells stay unchanged.
CONT_MAP = {"mild": 0.22, "moderate": 0.46}          # gold: mild 2/9, moderate 11/24, marked 3/3
FRAC_MAP = {"mild": 0.25, "moderate": 0.77}          # gold: mild 1/4, moderate 10/13, marked 2/2
CF_RULE = ("expert labels: report-mild contusion is positive in 2/9 and report-mild fracture 1/4; "
           "moderate 11/24 and 10/13; marked 3/3 and 2/2. Mild and moderate take the gold rates as order-preserving "
           "bands; marked untouched. Evaluated on fold-0 CV with severity_check.py --key recut")
# The mild band starts above the silence cells, not at 0.0, so a report-mild finding stays ranked above an
# unmentioned one (expert-label positive rate: denied 4% < unmentioned 15% < mild).
CF_BAND_FLOOR = {"Contusion": {"mild": 0.10}, "Fracture": {"mild": 0.1667}}
# Fracture silence floor, the only upward edit. Unmentioned and denied cells have the same low labels (about
# 0.02-0.10), but in the expert labels silence is positive in 4/26 studies and denial in 4%. Unmentioned cells
# at or below 0.10 are rank-mapped into (0.10, 0.1667]. 0.1667 = (4 + 0.5) / (26 + 1), the silence rate with
# a Jeffreys prior. The same floor did not help the OA columns or Contusion.
FRAC_FLOOR = {"grade": "unmentioned", "below": 0.10, "cap": 0.1667}
FLOOR_RULE = ("Fracture silence floor: unmentioned cells at or below 0.10 are rank-mapped into (0.10, 0.1667]; "
              "gold: silence 4/26 positive against 7/190 for explicit denial")

# Output file -> spec. "maps": column -> {grade: cap}. Optional keys: "leak_cap", "squash" (order-preserving
# columns), "band_floor", "floor". "rule" is copied into the meta file. A new optional key must default to no
# change, so that the files built before it keep their md5.
VARIANTS = {
    "labels_v1_oa_sev.csv": {
        "maps": {c: OA_MAP for c in ["Medial OA", "Lateral OA", "PF OA"]},
        "rule": OA_RULE,
    },
    "labels_v1_eff_sev.csv": {
        "maps": {"Effusion": EFF_MAP},
        "rule": EFF_RULE,
    },
    # Cell for cell this equals the OA columns of labels_v1_oa_sev.csv plus the Effusion column of
    # labels_v1_eff_sev.csv, with every other column from labels_v1.
    "labels_v1_oaeff_sev.csv": {
        "maps": {**{c: OA_MAP for c in ["Medial OA", "Lateral OA", "PF OA"]}, "Effusion": EFF_MAP},
        "rule": OA_RULE + "; " + EFF_RULE,
    },
    # Effusion, Baker's and MCL mapped to the rubric, with three OA choices: (A) the oa_sev map, (B) a gentler map
    # that keeps mild and moderate above silence, (C) no OA change. A and B cap the Lateral OA leak cells at their
    # own mild value.
    "labels_v1_sev2_oaA.csv": {
        "maps": {**{c: OA_MAP for c in OA_COLS}, **SEV2_BASE},
        "leak_cap": {"Lateral OA": OA_MAP["mild"]},
        "rule": "; ".join([OA_RULE, EFF_RULE, BAKER_RULE, MCL_RULE, LEAK_RULE]),
    },
    "labels_v1_sev2_oaB.csv": {
        "maps": {**{c: OA_MAP_B for c in OA_COLS}, **SEV2_BASE},
        "leak_cap": {"Lateral OA": OA_MAP_B["mild"]},
        "rule": "; ".join([OA_B_RULE, EFF_RULE, BAKER_RULE, MCL_RULE, LEAK_RULE]),
    },
    "labels_v1_sev2_oaC.csv": {
        "maps": dict(SEV2_BASE),
        "rule": "; ".join([EFF_RULE, BAKER_RULE, MCL_RULE]),
    },
    # sev2_oaA plus ACL; equal to sev2_oaA everywhere except ACL. "squash" makes the ACL map order-preserving.
    "labels_v1_sev3_acl.csv": {
        "maps": {**{c: OA_MAP for c in OA_COLS}, **SEV2_BASE, "ACL": ACL_MAP},
        "leak_cap": {"Lateral OA": OA_MAP["mild"]},
        "squash": ["ACL"],
        "rule": "; ".join([OA_RULE, EFF_RULE, BAKER_RULE, MCL_RULE, LEAK_RULE, ACL_RULE, SQUASH_RULE]),
    },
    # sev2_oaA plus Contusion and Fracture; equal to sev2_oaA everywhere except those two columns.
    "labels_v1_sev2_oaA_cfrac.csv": {
        "maps": {**{c: OA_MAP for c in OA_COLS}, **SEV2_BASE, "Contusion": CONT_MAP, "Fracture": FRAC_MAP},
        "leak_cap": {"Lateral OA": OA_MAP["mild"]},
        "squash": ["Contusion", "Fracture"],
        "band_floor": CF_BAND_FLOOR,
        "floor": {"Fracture": FRAC_FLOOR},
        "rule": "; ".join([OA_RULE, EFF_RULE, BAKER_RULE, MCL_RULE, LEAK_RULE, CF_RULE, SQUASH_RULE, FLOOR_RULE]),
    },
}


def md5(path):
    """Return the hex MD5 digest of a file."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(name, spec, lab, grades, gold_ids):
    """Apply one VARIANTS spec to labels_v1 and assert that only the allowed cells changed.

    Returns (new labels, per-column per-grade counts, number of changed cells).
    """
    out = lab.copy()
    counts, changed_total = {}, 0
    eligible = lab.index.isin(grades.index) & ~lab.index.isin(gold_ids)
    squash = set(spec.get("squash", []))
    for col, cmap in spec["maps"].items():
        g = pd.Series("absent", index=lab.index)
        g[lab.index.isin(grades.index)] = grades.loc[lab.index[lab.index.isin(grades.index)], col].values
        # Band floors, used only by a squashed column: each mapped grade's cells land between the previous
        # mapped grade's cap and its own, so the grade ladder holds and the order inside a grade survives.
        floors, prev = {}, 0.0
        for grade in [gr for gr in GRADE_ORDER if gr in cmap]:
            floors[grade], prev = prev, cmap[grade]
        # A spec may lift the first band's floor above the silence cells ("band_floor"); a floor must stay
        # below its own cap.
        for grade, fl in spec.get("band_floor", {}).get(col, {}).items():
            assert grade in cmap and fl < cmap[grade], f"{col} {grade}: band floor {fl} is not below the cap"
            floors[grade] = fl
        per = {}
        for grade in GRADE_ORDER:
            m = eligible & (g.values == grade)
            entry = {"studies": int(m.sum()), "label_median_before": round(float(lab.loc[m, col].median()), 4)}
            if grade in cmap:
                v = lab.loc[m, col].values
                if col in squash and len(v) > 1:
                    u = (rankdata(v) - 1) / (len(v) - 1)          # [0, 1], non-decreasing in v, ties averaged
                    # Rounded to 4 decimals so the CSV round trip is exact. The smallest band step (0.10/288,
                    # ACL mild) is 35 times 1e-4, so the rank order survives the rounding.
                    target = np.round(floors[grade] + (cmap[grade] - floors[grade]) * u, 4)
                    entry["map_kind"] = "order-preserving"
                    entry["band"] = [floors[grade], cmap[grade]]
                else:
                    target = cmap[grade]
                new = np.minimum(v, target)                        # labels only ever go down
                n_changed = int((new != v).sum())
                out.loc[m, col] = new
                entry.update(new_value=cmap[grade], cells_changed=n_changed)
                changed_total += n_changed
            per[grade] = entry
        counts[col] = per

    # Leak cap: cells that labels_v1 calls positive (>= 0.5) while the grades say unmentioned or denied.
    # Downward only, on eligible studies only.
    leak = spec.get("leak_cap", {})
    for col, value in leak.items():
        g = grades.reindex(lab.index)[col].values
        m = eligible & np.isin(g, LEAK_GRADES) & (lab[col].values >= 0.5)
        new = np.minimum(lab.loc[m, col].values, value)
        n_changed = int((new != lab.loc[m, col].values).sum())
        out.loc[m, col] = new
        counts[col]["leak_cap"] = {"studies": int(m.sum()), "new_value": value, "cells_changed": n_changed}
        changed_total += n_changed

    # Silence floor, the one upward edit: cells of one grade at or below `below` are rank-mapped into
    # (below, cap], so their order survives and every one rises. Eligible studies only. These cells are disjoint
    # from the grade maps (a different grade) and from the leak cap (which needs labels_v1 >= 0.5).
    # `floor_cells` marks them for the checks below.
    floor_cells = np.zeros(lab.shape, dtype=bool)
    for col, fl in spec.get("floor", {}).items():
        assert fl["below"] < fl["cap"], f"{col}: floor below {fl['below']} is not under cap {fl['cap']}"
        assert col not in leak or fl["cap"] < 0.5, f"{col}: a floor cell could also be a leak cell"
        g = grades.reindex(lab.index)[col].values
        m = eligible & (g == fl["grade"]) & (lab[col].values <= fl["below"])
        v = lab.loc[m, col].values
        u = rankdata(v) / len(v)                                   # (0, 1], non-decreasing in v, ties averaged
        new = np.round(fl["below"] + (fl["cap"] - fl["below"]) * u, 4)
        assert (new > v).all() and (new <= fl["cap"]).all(), f"{col}: floor did not raise every cell into the band"
        out.loc[m, col] = new
        floor_cells[m, lab.columns.get_loc(col)] = True
        counts[col]["floor"] = {"grade": fl["grade"], "studies": int(m.sum()), "band": [fl["below"], fl["cap"]],
                                "cells_changed": int(m.sum()), "label_median_before": round(float(np.median(v)), 4)}
        changed_total += int(m.sum())

    # Checks: every change is a decrease (or a floor cell, which rises and stays at or under its cap), in a
    # mapped column, on an eligible study, for a mapped grade (or, in a leak-capped column, a leak cell).
    diff = out.values != lab.values
    touched = set(spec["maps"]) | set(leak) | set(spec.get("floor", {}))
    assert not diff[:, [lab.columns.get_loc(c) for c in lab.columns if c not in touched]].any(), \
        "a column outside the mapping changed"
    assert not diff[~eligible].any(), "a gold study or a study without a pilkwang grade changed"
    down = diff & ~floor_cells
    assert (out.values[down] < lab.values[down]).all(), "a label went up outside the floor"
    assert (out.values[floor_cells] > lab.values[floor_cells]).all(), "a floor cell did not go up"
    for col in touched:
        j = lab.columns.get_loc(col)
        changed_rows = diff[:, j]
        g_changed = grades.reindex(lab.index)[col].values[changed_rows]
        allowed = set(spec["maps"].get(col, {})) | (set(LEAK_GRADES) if col in leak else set())
        if col in spec.get("floor", {}):
            allowed |= {spec["floor"][col]["grade"]}
            assert (out.values[floor_cells[:, j], j] <= spec["floor"][col]["cap"]).all(), f"{col}: a floor cell is above the cap"
        assert set(g_changed) <= allowed, f"{col}: changed a grade outside the mapping"
        if col in leak:
            lk = changed_rows & np.isin(grades.reindex(lab.index)[col].values, LEAK_GRADES)
            assert (lab.values[lk, j] >= 0.5).all(), f"{col}: leak cap touched a cell below 0.5"
    assert int(diff.sum()) == changed_total
    return out, counts, changed_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", choices=list(VARIANTS), help="build this one file and leave the others alone")
    args = ap.parse_args()

    lab = pd.read_csv(LABELS).set_index("StudyInstanceUID")
    pk = pd.read_csv(PILKWANG).set_index("StudyInstanceUID")
    gold = pd.read_csv(os.path.join(DATA, "train.csv")).set_index("StudyInstanceUID")
    gold_ids = set(gold.index[gold.drop(columns=["Report"]).notna().any(axis=1)])
    assert len(gold_ids) == 58, len(gold_ids)
    cols = sorted({c for s in VARIANTS.values() for c in s["maps"]})
    raw = pk[cols].round(2)
    unknown = set(np.unique(raw.values)) - set(GRADE)
    assert not unknown, f"pilkwang values outside the five grades: {unknown}"
    grades = raw.apply(lambda s: s.map(GRADE))

    for name, spec in VARIANTS.items():
        if args.only and name != args.only:
            continue
        dst = os.path.join(DATA, name)
        if os.path.exists(dst) and not args.force:
            sys.exit(f"{dst} exists; refusing to overwrite without --force (its md5 identifies the labels)")
        out, counts, changed = build(name, spec, lab, grades, gold_ids)
        out.reset_index().to_csv(dst, index=False)
        back = pd.read_csv(dst).set_index("StudyInstanceUID")
        assert back.index.equals(out.index) and np.array_equal(back.values, out.values), "CSV round trip changed values"
        meta = {
            "file": f"data/{name}", "md5": md5(dst), "rows": int(len(out)),
            "derived_from": {"data/labels_v1.csv": md5(LABELS),
                             "data/labels/pilkwang_rsna-knee-llm-labels/report_labels_v2.csv": md5(PILKWANG)},
            "columns_changed": sorted(set(spec["maps"]) | set(spec.get("leak_cap", {}))), "mapping": spec["maps"],
            "leak_cap": spec.get("leak_cap", {}), "squash": spec.get("squash", []),
            "band_floor": spec.get("band_floor", {}), "floor": spec.get("floor", {}),
            "rule": "new label = min(labels_v1, mapped value) for the mapped pilkwang grades, or for a "
                    "squashed column min(labels_v1, rank-mapped value inside the grade's band); "
                    + ("a floor column's unmentioned cells at or below `below` are rank-mapped UP into (below, cap]; "
                       if spec.get("floor") else "")
                    + "everything else copied; gold studies and the study without a pilkwang row untouched",
            "reason": spec["rule"], "cells_changed": changed, "per_column": counts,
            "use": "train.py --train-labels applies it to the fold's training studies only; validation keeps labels_v1",
            "built_by": "scripts/build_labels_severity.py",
        }
        with open(dst.replace(".csv", ".meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
        print(f"{name}: {changed} cells changed, md5 {meta['md5']}")
        for col, per in counts.items():
            # per holds one entry per grade, and in a leak-capped column one extra "leak_cap" entry that
            # carries no grade median: print the grades first, then the cap.
            print("  " + col + ": " + "; ".join(
                f"{g} {per[g]['studies']} (median {per[g]['label_median_before']}"
                + (f" -> {per[g]['new_value']}, {per[g]['cells_changed']} changed)" if "new_value" in per[g] else ")")
                for g in GRADE_ORDER if g in per))
            if "leak_cap" in per:
                lk = per["leak_cap"]
                print(f"    leak cap: {lk['studies']} studies -> {lk['new_value']}, {lk['cells_changed']} changed")
            if "floor" in per:
                fl = per["floor"]
                print(f"    floor: {fl['studies']} {fl['grade']} studies (median {fl['label_median_before']}) -> "
                      f"({fl['band'][0]}, {fl['band'][1]}], {fl['cells_changed']} changed, UP")


if __name__ == "__main__":
    main()
