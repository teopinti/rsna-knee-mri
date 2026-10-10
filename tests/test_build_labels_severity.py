"""Tests for build() in scripts/build_labels_severity.py on a hand-built label table.

Usage:
    python tests/test_build_labels_severity.py

Runs as a plain script (no pytest). Checks the severity ladder bands, the band floor and the upward
silence floor on the Fracture and Contusion columns.
"""
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))
from build_labels_severity import CF_BAND_FLOOR, CONT_MAP, FRAC_FLOOR, FRAC_MAP, VARIANTS, build  # noqa: E402

full = VARIANTS["labels_v1_sev2_oaA_cfrac.csv"]
assert full["squash"] == ["Contusion", "Fracture"] and full["band_floor"] == CF_BAND_FLOOR and full["floor"] == {"Fracture": FRAC_FLOOR}
assert full["maps"]["Contusion"] == CONT_MAP and full["maps"]["Fracture"] == FRAC_MAP
# the same spec restricted to Contusion and Fracture (the hand-built table has no OA, Effusion, Baker's or MCL)
spec = {**full, "maps": {"Contusion": CONT_MAP, "Fracture": FRAC_MAP}, "leak_cap": {}}

# 14 studies. s0 is one of the 58 expert-labelled (gold) studies and s13 has no severity-grade row; neither may change.
# Columns: Fracture, Contusion and ACL (ACL is never mapped here).
ids = [f"s{i}" for i in range(14)]
cols = ["Fracture", "Contusion", "ACL"]
lab = pd.DataFrame(0.5, index=pd.Index(ids, name="StudyInstanceUID"), columns=cols)
grades = pd.DataFrame("denied", index=pd.Index(ids[:13], name="StudyInstanceUID"), columns=["Fracture", "Contusion"])
# Fracture: four unmentioned cells at or under the floor (0.02, 0.05, 0.10, 0.05), one unmentioned above it
# (0.30, must not move), one denied at 0.05 (must not move), three mild (0.90, 0.60, 0.12), two moderate
# (0.95, 0.85) and one marked (0.97).
frac = {"s1": ("unmentioned", 0.02), "s2": ("unmentioned", 0.05), "s3": ("unmentioned", 0.10), "s4": ("unmentioned", 0.30),
        "s5": ("denied", 0.05), "s6": ("mild", 0.90), "s7": ("mild", 0.60), "s8": ("moderate", 0.95), "s9": ("moderate", 0.85),
        "s10": ("marked", 0.97), "s11": ("mild", 0.12), "s12": ("unmentioned", 0.05)}
for s, (g, v) in frac.items():
    grades.loc[s, "Fracture"] = g; lab.loc[s, "Fracture"] = v
lab.loc["s0", "Fracture"] = 0.03; grades.loc["s0", "Fracture"] = "unmentioned"      # gold: under the floor, must not move
lab.loc["s13", "Fracture"] = 0.03                                                     # no grade row: must not move
# Contusion: two mild (0.7, 0.3), one moderate (0.8), one unmentioned at 0.05 (no floor on Contusion: must not move)
cont = {"s1": ("mild", 0.70), "s2": ("mild", 0.30), "s3": ("moderate", 0.80), "s4": ("unmentioned", 0.05)}
for s, (g, v) in cont.items():
    grades.loc[s, "Contusion"] = g; lab.loc[s, "Contusion"] = v

out, counts, changed = build("test", spec, lab, grades, gold_ids={"s0"})

# untouched: the ACL column, the gold row, the study without a grade, denied cells, unmentioned cells above
# the floor, and Contusion silence
assert np.array_equal(out["ACL"].values, lab["ACL"].values)
assert out.loc["s0"].equals(lab.loc["s0"]) and out.loc["s13"].equals(lab.loc["s13"])
for s in ("s4", "s5"):
    assert out.loc[s, "Fracture"] == lab.loc[s, "Fracture"], s
assert out.loc["s4", "Contusion"] == 0.05

# the Fracture silence floor: s1 < s2 = s12 < s3 before; after, all lie in (0.10, 0.1667], order kept, ties equal
f = out.loc[["s1", "s2", "s12", "s3"], "Fracture"].values
assert (f > 0.10).all() and (f <= FRAC_FLOOR["cap"]).all(), f
assert f[0] < f[1] == f[2] < f[3], f
assert counts["Fracture"]["floor"]["cells_changed"] == 4

# the Fracture ladder: mild band [0.1667, 0.25], moderate band [0.25, 0.77] (squash bands are closed at the floor,
# so the lowest cell of a grade ties with the cap below it), marked untouched, min() with the old value
m = out.loc[["s7", "s6"], "Fracture"].values                       # mild 0.60 < 0.90 -> ranks 1, 2 inside the band
assert (m >= CF_BAND_FLOOR["Fracture"]["mild"]).all() and (m <= FRAC_MAP["mild"]).all() and m[0] < m[1], m
assert out.loc["s11", "Fracture"] == 0.12                          # mild at 0.12 is already under its band value: unchanged (min)
mo = out.loc[["s9", "s8"], "Fracture"].values                      # moderate 0.85 < 0.95
assert (mo >= FRAC_MAP["mild"]).all() and (mo <= FRAC_MAP["moderate"]).all() and mo[0] < mo[1], mo
assert out.loc["s10", "Fracture"] == 0.97
# every ladder cell went down (the floor cells went up, checked above)
assert (out.loc[["s6", "s7", "s8", "s9"], "Fracture"].values < lab.loc[["s6", "s7", "s8", "s9"], "Fracture"].values).all()

# the Contusion ladder: mild band [0.10, 0.22], moderate [0.22, 0.46]
c = out.loc[["s2", "s1"], "Contusion"].values                      # mild 0.30 < 0.70
assert (c >= CF_BAND_FLOOR["Contusion"]["mild"]).all() and (c <= CONT_MAP["mild"]).all() and c[0] < c[1], c
assert CONT_MAP["mild"] <= out.loc["s3", "Contusion"] <= CONT_MAP["moderate"]

# the count of changed cells matches the diff
assert changed == int((out.values != lab.values).sum()) == 4 + 4 + 3
print("test_build_labels_severity: ok")
