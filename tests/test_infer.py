"""Tests for src/infer.py on synthetic studies written to disk as real DICOM files.

Usage:
    python -m pytest tests/test_infer.py

A randomly initialised KneeMIL is enough to check the path from a directory of .dcm files to
twelve probabilities, the prior fallback for a study with no files, and the study-level
laterality decision. No cache and no trained model are needed. Numeric equality with train.py
is checked separately by `infer.py --check-oof`, which needs the cache.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pydicom
from pydicom.uid import generate_uid

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
import infer as I        # noqa: E402
import model as M        # noqa: E402

_spec = importlib.util.spec_from_file_location("tp", os.path.join(_HERE, "test_preprocess.py"))
TP = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(TP)

MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4"


def write_series(root, study, uid, datasets):
    d = os.path.join(root, study, uid)
    os.makedirs(d, exist_ok=True)
    for ds in datasets:
        ds.SOPClassUID = MR_STORAGE
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPClassUID = MR_STORAGE
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.save_as(os.path.join(d, ds.SOPInstanceUID + ".dcm"),
                   implicit_vr=False, little_endian=True, enforce_file_format=True)


def synthetic_study(root, study, centre_x=-85.0):
    """Three planes, right knee by geometry (centre_x < -20 mm), 8-12 slices each."""
    rows = []
    for plane, n, fat in (("Sagittal", 12, 0), ("Coronal", 10, 1), ("Axial", 8, 1)):
        uid = generate_uid()
        ser = TP.make_series(plane=plane, n=n, side_px=192, mm_per_px=0.75,
                             centre_x=centre_x, shuffle=True)
        write_series(root, study, uid, ser)
        rows.append(dict(StudyInstanceUID=study, SeriesInstanceUID=uid,
                         Fluid_Sensitive=fat, Fat_Suppression=fat, Anatomical_Plane=plane))
    return rows


def test_dicom_to_probabilities():
    """infer.run maps DICOM directories to 12 probabilities per study; a study with no files gets the prior."""
    torch = __import__("torch")
    torch.manual_seed(0)
    net = M.KneeMIL(pretrained=False).eval()
    man = {"head_bias": [0.2, 0.15, 0.4, 0.2, 0.37, 0.27, 0.45, 0.6, 0.13, 0.25, 0.18, 0.07]}
    with tempfile.TemporaryDirectory() as root:
        rows = synthetic_study(root, "study.A", centre_x=-85.0)
        rows += synthetic_study(root, "study.B", centre_x=+85.0)
        # study.C is in the csv but has no directory: it must get the prior
        rows.append(dict(StudyInstanceUID="study.C", SeriesInstanceUID="1.2.3",
                         Fluid_Sensitive=0, Fat_Suppression=0, Anatomical_Plane="Sagittal"))
        series_df = pd.DataFrame(rows)
        out, tally, reasons = I.run([net], [man], root, series_df,
                                    ["study.A", "study.B", "study.C"],
                                    S=3, K=4, mode="grid", device="cpu", workers=2)
    assert out.shape == (3, 12), out.shape
    assert list(out.columns) == I.FINDINGS
    assert np.isfinite(out.values).all() and (out.values >= 0).all() and (out.values <= 1).all()
    assert np.allclose(out.loc["study.C"].values, man["head_bias"]), "no files -> the prior"
    assert "study.C" in reasons and "study.A" not in reasons
    assert tally.slices_read == 2 * (12 + 10 + 8), tally.report()
    # study.C counts as seen (it is in the csv) and as degraded (nothing on disk, so it gets the prior)
    assert tally.studies_seen == 3 and tally.studies_degraded == 1, tally.report()
    # study.A is a right knee and study.B a left knee of the same phantom. Both are canonicalised
    # to one side convention, so the model sees the same image and the two rows agree closely.
    assert np.abs(out.loc["study.A"].values - out.loc["study.B"].values).max() < 0.05
    return f"3 studies -> {out.shape}, prior on the missing one, {tally.slices_read} slices read"


def test_side_decision_uses_the_study():
    """All series of a study are canonicalised to the study-level side, and the bag has the expected shape."""
    torch = __import__("torch")
    net = M.KneeMIL(pretrained=False).eval()
    with tempfile.TemporaryDirectory() as root:
        rows = synthetic_study(root, "study.M", centre_x=-85.0)
        series_df = pd.DataFrame(rows)
        tally = I.P.RunTally()
        series = I.read_study(root, "study.M", series_df, 3, tally)
        sides = {s["side"] for s in series}
        assert sides == {"R"}, sides
        rows_df = I.series_frame(series)
        assert I.D.study_side(rows_df) == "R"
        imgs, plane_id, fat_id, tfrac, y, w, n = I.study_images(series, 3, 4, "grid")
        # Slice context: the z neighbours become channels; the centre channel is the
        # single-slice input, bit for bit, whatever the study-side flips did.
        imgs3 = I.study_images(series, 3, 4, "grid", ctx=1)[0]
    assert imgs.shape == (12, 1, 320, 320) and n == 3
    assert imgs3.shape == (12, 3, 320, 320)
    assert (imgs3[:, 1] == imgs[:, 0]).all()
    assert set(plane_id.tolist()) == {0, 1, 2} and set(fat_id.tolist()) == {0, 1}
    assert tfrac.min() > 0 and tfrac.max() < 1
    return "study side R, three planes, 3x4 bag, context channels"
