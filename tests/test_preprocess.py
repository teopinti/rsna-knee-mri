"""Tests for src/preprocess.py, the contract that turns DICOM series into cached volumes.

Usage:
    python tests/test_preprocess.py

The tests build synthetic DICOM series with known geometry, so every assertion has a known answer
and no real data is needed. The key test is test_scale_invariance: the same phantom acquired at
different pixel spacings and matrix sizes must come out nearly identical. This is why the contract
fixes mm/px instead of the pixel count.
"""

import os
import sys

import cv2
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import preprocess as P


# ---------------------------------------------------------------------------
# Synthetic DICOM
# ---------------------------------------------------------------------------

def make_slice(pixels, *, ipp, iop, spacing, signed=False, slope=1.0, bits=16):
    """A minimal but genuine DICOM Dataset, decodable by pydicom.pixel_array."""
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds.Rows, ds.Columns = pixels.shape
    ds.PixelSpacing = [float(spacing[0]), float(spacing[1])]
    ds.ImagePositionPatient = [float(v) for v in ipp]
    ds.ImageOrientationPatient = [float(v) for v in iop]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = bits
    ds.HighBit = bits - 1
    ds.PixelRepresentation = 1 if signed else 0
    ds.RescaleSlope = float(slope)
    ds.RescaleIntercept = 0.0
    dtype = np.int16 if signed else np.uint16
    ds.PixelData = pixels.astype(dtype).tobytes()
    return ds


class RaisingSlice:
    """A Dataset-like object whose pixel_array raises a chosen exception.

    Real pydicom objects cannot produce these failures: pydicom validates RescaleSlope on
    assignment, and with every decode plugin installed a missing codec cannot be provoked. The
    messages used with it are copied from real failures, because the classifier matches on them.
    """

    def __init__(self, exc, *, arr=None, transfer_syntax="1.2.840.10008.1.2.1", **tags):
        self.file_meta = type("fm", (), {"TransferSyntaxUID": transfer_syntax})()
        self._exc, self._arr, self.calls = exc, arr, 0
        for k, v in tags.items():
            setattr(self, k, v)

    @property
    def pixel_array(self):
        self.calls += 1
        exc = self._exc(self) if callable(self._exc) else self._exc
        if exc is not None:
            raise exc
        return self._arr


# The exact text pydicom emits when no plugin can handle a compressed transfer syntax.
NO_CODEC_MSG = ("Unable to decompress as the following plugins are missing dependencies:\n"
                "    gdcm, pylibjpeg")


def phantom(side_px, mm_per_px):
    """A knee-like phantom (concentric rings plus an off-centre bright blob) drawn in physical
    space, so the same object can be rendered at any pixel spacing."""
    # Exact mm_per_px sample spacing, centred on 0. linspace(-half, half, n) would give a
    # spacing of mm_per_px * n/(n-1): a scale error that varies with n and looks like a
    # contract failure.
    ax = (np.arange(side_px) - (side_px - 1) / 2) * mm_per_px
    xx, yy = np.meshgrid(ax, ax)
    r = np.hypot(xx, yy)
    img = 400 + 300 * np.cos(r / 9.0)                      # rings, ~9mm period
    img += 900 * np.exp(-(((xx - 26) ** 2 + (yy + 14) ** 2) / (2 * 7.0 ** 2)))  # blob at (+26,-14)mm
    return np.clip(img, 0, 4095)


# Standard orientations. First triplet = direction of increasing column index.
IOP = {
    "Sagittal": [0, 1, 0, 0, 0, -1],
    "Coronal":  [1, 0, 0, 0, 0, -1],
    "Axial":    [1, 0, 0, 0, 1, 0],
}


def make_series(plane="Sagittal", n=12, side_px=256, mm_per_px=0.5,
                centre_x=80.0, signed=False, slope=1.0, gap=3.0, shuffle=False):
    """A full series with correct geometry, positioned so its centre lands at centre_x."""
    iop = IOP[plane]
    normal = np.cross(np.array(iop[:3], float), np.array(iop[3:], float))
    half = (side_px - 1) * mm_per_px / 2
    # place the volume centre at (centre_x, 0, 0) by backing out the in-plane offset
    centre = np.array([centre_x, 0.0, 0.0])
    origin0 = centre - half * np.array(iop[:3], float) - half * np.array(iop[3:], float)
    origin0 = origin0 - normal * (gap * (n - 1) / 2)

    base = phantom(side_px, mm_per_px)
    out = []
    for k in range(n):
        # a slice-varying component, so reversing the slice order is detectable
        img = base * (0.6 + 0.4 * k / max(1, n - 1))
        out.append(make_slice(img / slope, ipp=origin0 + normal * gap * k, iop=iop,
                              spacing=(mm_per_px, mm_per_px), signed=signed, slope=slope))
    if shuffle:
        rng = np.random.default_rng(0)
        out = [out[i] for i in rng.permutation(len(out))]
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_slice_ordering():
    """order_slices sorts shuffled slices along the slice normal and recovers the 3 mm spacing."""
    ser = make_series(n=15, gap=3.0, shuffle=True)
    ordered, spacing = P.order_slices(ser)
    n = P.slice_normal(ordered[0].ImageOrientationPatient)
    proj = [float(np.dot(np.asarray(d.ImagePositionPatient, float), n)) for d in ordered]
    assert all(b > a for a, b in zip(proj, proj[1:])), "not monotonically ordered"
    assert abs(spacing - 3.0) < 1e-6, f"spacing {spacing} != 3.0"
    return f"15 shuffled slices reordered, spacing recovered as {spacing:.3f}mm"


def test_signed_and_slope():
    """decode keeps signed negatives, applies RescaleSlope and leaves unsigned data unchanged."""
    raw = np.array([[-1000, 0], [1000, 2000]], dtype=np.int16)
    ds = make_slice(raw, ipp=[0, 0, 0], iop=IOP["Axial"], spacing=(1, 1),
                    signed=True, slope=3.5)
    got = P.decode(ds)
    want = raw.astype(np.float32) * 3.5
    assert np.allclose(got, want), f"{got} != {want}"
    assert got.min() < 0, "negative values did not survive — signed data was misread"

    unsigned = P.decode(make_slice(np.array([[0, 65535]], dtype=np.uint16),
                                   ipp=[0, 0, 0], iop=IOP["Axial"], spacing=(1, 1)))
    assert unsigned.max() == 65535, "unsigned top of range corrupted"
    return "signed negatives preserved, RescaleSlope 3.5 applied, unsigned untouched"


def test_scale_invariance():
    """One phantom from three scanners with different FOVs agrees after the contract, not after a fixed-pixel resize."""
    import cv2
    # Three scanners image the same knee, at this dataset's spread of geometry:
    #   A: 512 x 512 @ 0.3125 mm/px -> 160 mm FOV   (modal matrix, median spacing)
    #   B: 320 x 320 @ 0.5906 mm/px -> 189 mm FOV   (p95 FOV)
    #   C: 256 x 256 @ 0.5469 mm/px -> 140 mm FOV   (p5 FOV)
    # The FOVs must differ: with a shared FOV a fixed-pixel resize also aligns the images.
    scanners = [(512, 0.3125), (320, 189 / 320), (256, 140 / 256)]
    fovs = [px * mm for px, mm in scanners]
    assert max(fovs) - min(fovs) > 40, f"FOVs {fovs} too similar; the test would be vacuous"

    contract = [P.resample_and_crop(phantom(px, mm), mm, mm) for px, mm in scanners]
    naive = [cv2.resize(phantom(px, mm), (P.SIDE, P.SIDE), interpolation=cv2.INTER_AREA)
             for px, mm in scanners]

    # Scanner C covers less than the stored crop, so the contract zero-pads its border (about 5%
    # of studies need this). Compare over the central 128 mm, inside every scanner's FOV, and
    # check the padding separately so that it cannot look like a scale error.
    m = int(round(((P.CROP_MM - 128.0) / 2) / P.MM_PER_PX))
    core = lambda im: im[m:-m, m:-m]

    def spread(imgs):
        """Worst pairwise disagreement over the core, as nrmse and correlation."""
        worst_n, worst_c = 0.0, 1.0
        for i in range(len(imgs)):
            for k in range(i + 1, len(imgs)):
                a, b = core(imgs[i]), core(imgs[k])
                worst_n = max(worst_n, float(np.sqrt(np.mean((a - b) ** 2)) / max(a.std(), 1e-6)))
                worst_c = min(worst_c, float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
        return worst_n, worst_c

    c_nrmse, c_corr = spread(contract)
    n_nrmse, n_corr = spread(naive)

    assert all(i.shape == (P.SIDE, P.SIDE) for i in contract)
    assert c_corr > 0.99, f"contract correlation {c_corr:.4f} too low"
    assert c_nrmse < 0.10, f"contract nrmse {c_nrmse:.4f} too high"
    assert n_nrmse > 3 * c_nrmse, (
        f"naive resize nrmse {n_nrmse:.3f} is not materially worse than the contract's "
        f"{c_nrmse:.3f} — the FOVs are too similar and this test proves nothing")

    # The 140mm scanner must be padded at the border; the 189mm one must not be.
    pad = int(round(((P.CROP_MM - 140.0) / 2) / P.MM_PER_PX)) - 1
    assert pad >= 1 and contract[2][0, :pad].max() == 0, "narrow FOV was not zero-padded"
    assert contract[1][0, :pad].max() > 0, "wide FOV was padded when it should not be"

    return (f"3 scanners, FOV {min(fovs):.0f}-{max(fovs):.0f}mm, compared over the shared "
            f"128mm core: contract corr {c_corr:.4f} nrmse {c_nrmse:.3f}  |  naive "
            f"fixed-pixel corr {n_corr:.4f} nrmse {n_nrmse:.3f}, {n_nrmse / c_nrmse:.0f}x worse")


def test_crop_is_physical():
    """resample_and_crop returns a STORE_SIDE square at 0.45 mm/px (STORE_MM across) for any source spacing."""
    for src in (0.2, 0.3125, 0.45, 0.6, 0.8):
        img = P.resample_and_crop(phantom(400, src), src, src)
        assert img.shape == (P.STORE_SIDE, P.STORE_SIDE)
    span = P.STORE_SIDE * P.MM_PER_PX
    assert abs(span - P.STORE_MM) < 1e-9, f"{span} != {P.STORE_MM}"
    return f"{P.STORE_SIDE}px x {P.MM_PER_PX}mm = {span:.1f}mm stored, {P.TRAIN_SIDE}px train window"


def test_laterality():
    """derive_side uses geometry beyond the 20 mm margin, the series description inside it, and abstains otherwise."""
    left = P.derive_side(make_series(centre_x=+82.0))
    right = P.derive_side(make_series(centre_x=-82.0))
    assert left[:2] == ("L", "geometry"), left
    assert right[:2] == ("R", "geometry"), right

    # inside the margin, geometry must abstain and the description must take over
    mid = make_series(centre_x=+5.0)
    assert P.derive_side(mid, "SAG PD FSE RT KNEE")[:2] == ("R", "description")
    assert P.derive_side(mid, "SAG PD FSE")[:2] == ("unknown", "none")
    # an ambiguous description mentioning both sides must not guess
    assert P.derive_side(mid, "L AND R COMPARISON")[:2] == ("unknown", "none")
    return "geometry beyond 20mm, description inside it, abstains otherwise"


def test_canonicalise():
    """canonicalise reverses right sagittal slices, mirrors right coronal in plane, and leaves L and unknown alone."""
    vol = np.arange(4 * 6 * 6, dtype=np.float32).reshape(4, 6, 6)

    assert np.array_equal(P.canonicalise(vol, "Sagittal", "L")[0], vol), "left knee touched"

    sag, flipped, rev = P.canonicalise(vol, "Sagittal", "R")
    assert rev and not flipped, "sagittal must reverse slices, not mirror in plane"
    assert np.array_equal(sag, vol[::-1])

    cor, flipped, rev = P.canonicalise(vol, "Coronal", "R")
    assert flipped and not rev, "coronal must mirror in plane, not reverse slices"
    assert np.array_equal(cor, vol[:, :, ::-1])

    unk, f, r = P.canonicalise(vol, "Sagittal", "unknown")
    assert not f and not r and np.array_equal(unk, vol), "unknown side must be left alone"
    return "sagittal reverses slices, coronal/axial mirror, L and unknown untouched"


def test_quantise_roundtrip():
    """quantise to uint16 inverts to within one step, and the percentile anchors ignore a hot voxel."""
    rng = np.random.default_rng(0)
    vol = rng.normal(500, 120, size=(8, 64, 64)).astype(np.float32)
    vol[0, 0, 0] = 50_000.0                       # one hot voxel: why the anchors are percentiles 0.02/99.98
    codes, lo, hi, clipped = P.quantise(vol)
    assert codes.dtype == np.uint16
    back = codes.astype(np.float32) / 65535.0 * (hi - lo) + lo

    body = (vol >= lo) & (vol <= hi)
    err = float(np.abs(back[body] - vol[body]).max())
    step = (hi - lo) / 65535.0
    assert err <= step, f"round-trip error {err:.6f} exceeds one quantisation step {step:.6f}"
    assert clipped < 0.001, f"clipped {clipped:.4%} — anchors are too tight"
    assert hi < 50_000, "the hot voxel set the anchor; percentiles are not doing their job"
    return (f"invertible to {err:.2e} (one step = {step:.2e}), "
            f"hot voxel excluded, {clipped:.4%} clipped")


def test_end_to_end():
    """series_to_cache turns a shuffled, signed, rescaled right-knee series into a uint16 volume and a valid sidecar."""
    ser = make_series(plane="Sagittal", n=20, side_px=512, mm_per_px=0.3125,
                      centre_x=-85.0, signed=True, slope=2.5, shuffle=True)
    vol, car = P.series_to_cache(ser, "1.2.3", "Sagittal", "SAG PD")

    assert vol.shape == (20, P.STORE_SIDE, P.STORE_SIDE), vol.shape
    assert vol.dtype == np.uint16
    assert car.side == "R" and car.side_source == "geometry"
    assert car.slice_order_reversed and not car.flipped
    assert car.rescale_slope == 2.5 and car.pixel_representation == 1
    assert abs(car.slice_spacing_mm - 3.0) < 1e-6
    assert car.p01 < car.p50 < car.p99 <= car.p999
    assert 0.0 <= car.clipped_frac < 0.01
    import json
    json.loads(car.to_json())                     # sidecar must survive serialisation
    return (f"20 shuffled signed slices -> {vol.shape} uint16, side R by geometry, "
            f"slices reversed, {vol.nbytes / 1e6:.1f} MB")
def test_pad_fraction_is_geometric():
    """crop_pad_fraction comes from geometry: zero for a large FOV, the exact area ratio otherwise, monotone in FOV."""
    # Counting zero pixels is wrong: a round knee in a square crop leaves about half of an axial slice as air.
    # FOV larger than the stored crop (STORE_MM): no padding
    assert P.crop_pad_fraction(512, 512, 0.40, 0.40) == 0.0            # 205mm
    assert P.crop_pad_fraction(320, 320, 0.75, 0.75) == 0.0            # 240mm, the GE case

    # FOV smaller than the crop: the pad fraction is exactly the area ratio
    got = P.crop_pad_fraction(400, 400, 0.25, 0.25)                    # 100mm square
    assert abs(got - (1 - (100 / P.STORE_MM) ** 2)) < 1e-9, got

    # Rectangular FOV: the short axis pads, the long axis does not
    rows, cols, mm = 256, 512, 0.45
    short = rows * mm                                                  # 115.2mm
    rect = P.crop_pad_fraction(rows, cols, mm, mm)
    assert abs(rect - (1 - short / P.STORE_MM)) < 1e-9, (rect, short)

    # It must be monotone in FOV, or it cannot be used as a quality signal
    fovs = [P.crop_pad_fraction(n, n, 1.0, 1.0) for n in (60, 100, 168, 200)]
    assert fovs == sorted(fovs, reverse=True) and fovs[-1] == 0.0, fovs
    return "0 when the FOV covers the stored crop, exact area ratio when it does not, monotone"


def test_ffp_flips_the_side():
    """Feet-first prone (FFP) inverts the left/right sign; feet-first and head-first supine do not."""
    # This dataset's scanners do not correct for FFP: all 6 FFP series contradict their Laterality tag,
    # while the other 54 tagged series agree with it.
    ser = make_series(centre_x=+82.0)                 # +x is the patient's left
    for d in ser:
        d.PatientPosition = "FFS"
    assert P.derive_side(ser)[:2] == ("L", "geometry")

    for d in ser:
        d.PatientPosition = "FFP"
    assert P.derive_side(ser)[:2] == ("R", "geometry"), "FFP did not flip"

    for d in ser:                                     # head-first supine must behave like FFS
        d.PatientPosition = "HFS"
    assert P.derive_side(ser)[:2] == ("L", "geometry"), "HFS was wrongly flipped"
    return "FFP inverts the sign; FFS and HFS do not"


def test_corrupt_slice_is_survivable():
    """One truncated slice is dropped and counted; a mostly corrupt or empty series raises SeriesUnreadable."""
    # Two of 24,386 training series hold half the pixel bytes their header declares (8 bits behind a
    # 16-bit BitsAllocated), so pixel_array raises ValueError. Over about 7,190 hidden series the chance
    # of at least one such series is about 45%, and an uncaught exception in the submission notebook
    # fails every study, not only the broken one.
    ser = make_series(n=16)
    good_vol, good_car = P.series_to_cache(ser, "clean", "Sagittal")
    assert good_car.n_slices_dropped == 0

    # exactly the observed corruption: half the bytes the header promises
    ser = make_series(n=16)
    ser[7].PixelData = ser[7].PixelData[:len(ser[7].PixelData) // 2]
    vol, car = P.series_to_cache(ser, "one-truncated", "Sagittal")
    assert car.n_slices_dropped == 1, f"drop not recorded: {car.n_slices_dropped}"
    assert vol.shape[0] == 15, f"expected 15 surviving slices, got {vol.shape[0]}"
    assert car.n_slices == 15

    # a mostly corrupt series raises a typed, catchable exception
    ser = make_series(n=16)
    for d in ser[:12]:
        d.PixelData = d.PixelData[:8]
    try:
        P.series_to_cache(ser, "mostly-dead", "Sagittal")
        raise AssertionError("a 12/16-corrupt series was accepted")
    except P.SeriesUnreadable:
        pass

    try:
        P.series_to_cache([], "empty", "Sagittal")
        raise AssertionError("an empty series was accepted")
    except P.SeriesUnreadable:
        pass

    # the guard does not change the pixels of a healthy series
    again, _ = P.series_to_cache(make_series(n=16), "clean", "Sagittal")
    assert np.array_equal(again, good_vol), "guard altered output for a healthy series"
    return ("1 truncated slice dropped and counted, 12/16 corrupt raises "
            "SeriesUnreadable, healthy output bit-identical")


def test_missing_headers_do_not_raise():
    """A series without IOP, IPP and PixelSpacing is cached with fallback values instead of raising."""
    # Every training series has these tags, so only the hidden test set can reach these paths.
    ser = make_series(n=10)
    for d in ser:
        del d.ImageOrientationPatient
        del d.ImagePositionPatient
        del d.PixelSpacing
    vol, car = P.series_to_cache(ser, "no-headers", "Coronal")
    assert vol.shape == (10, P.STORE_SIDE, P.STORE_SIDE)
    assert car.side == "unknown" and car.side_source == "none", (car.side, car.side_source)
    assert car.src_mm_per_px_row == P.FALLBACK_MM_PER_PX
    assert np.isfinite(car.slice_spacing_mm) and car.slice_spacing_mm > 0
    return (f"no IOP/IPP/PixelSpacing -> {vol.shape}, side abstains, "
            f"spacing {car.slice_spacing_mm:.2f}")
def test_environment_fault_is_not_a_slice_drop():
    """A missing codec raises CodecMissing and is tallied as a run-level fault, not as dropped slices."""
    # A missing codec fails every file in that transfer syntax. Counted as slice drops, it would skip
    # every series, every study would get the prior, and the notebook would still exit 0.
    ser = [RaisingSlice(RuntimeError(NO_CODEC_MSG),
                        transfer_syntax="1.2.840.10008.1.2.4.90") for _ in range(16)]

    tally = P.RunTally()
    try:
        P.series_to_cache(ser, "no-codec", "Sagittal", tally=tally)
        raise AssertionError("a series with no usable codec was accepted")
    except P.CodecMissing:
        pass
    except P.SeriesUnreadable as e:
        raise AssertionError(f"codec fault was demoted to a series drop: {e}")

    assert tally.by_fault["CodecMissing"] >= 1, f"not tallied: {dict(tally.by_fault)}"
    assert not tally.by_fault.get("TruncatedPixelData"), "misclassified as truncation"
    assert "1.2.840.10008.1.2.4.90" in tally.codec_missing, tally.codec_missing
    assert tally.degraded, "a run missing a codec must report itself degraded"
    assert tally.slices_read == 0

    # the decode was attempted before the fault propagated
    assert ser[0].calls >= 1
    return (f"CodecMissing propagates and is tallied, syntax "
            f"{sorted(tally.codec_missing)[0]} recorded, run flagged degraded")


def test_taxonomy_classifies_the_measured_failures():
    """classify maps each raw decode exception to the right fault class and scope (slice or run)."""
    # Each message is copied from a real failure; the classifier matches on the text.
    cases = [
        (ValueError("The number of bytes of pixel data is less than expected "
                    "(65536 vs 131072 bytes)"), P.TruncatedPixelData, "slice"),
        (AttributeError("The dataset has no 'Pixel Data' element"), P.MissingPixelData, "slice"),
        (RuntimeError("Unable to decompress as the following plugins are missing "
                      "dependencies"), P.CodecMissing, "run"),
        (MemoryError("Unable to allocate"), P.ResourceExhausted, "run"),
        (cv2.error("bad input"), P.ArrayShapeFault, "slice"),
        (ZeroDivisionError("division by zero"), P.UnknownSliceFault, "slice"),
    ]
    for exc, want, scope in cases:
        got = P.classify(exc, index=0)
        assert isinstance(got, want), \
            f"{type(exc).__name__} -> {type(got).__name__}, want {want.__name__}"
        assert got.scope == scope, f"{want.__name__}.scope is {got.scope}, want {scope}"
    assert type(P.classify(P.TruncatedPixelData("x"))) is P.TruncatedPixelData, "re-wrapped"
    assert issubclass(P.SeriesUnreadable, RuntimeError), \
        "existing `except RuntimeError` must still catch"
    return f"{len(cases)} raw exceptions mapped to the right class and scope"


TESTS = [test_slice_ordering, test_signed_and_slope, test_scale_invariance,
         test_crop_is_physical, test_laterality, test_canonicalise,
         test_quantise_roundtrip, test_pad_fraction_is_geometric,
         test_ffp_flips_the_side, test_end_to_end,
         test_corrupt_slice_is_survivable, test_missing_headers_do_not_raise,
         test_taxonomy_classifies_the_measured_failures,
         test_environment_fault_is_not_a_slice_drop]

if __name__ == "__main__":
    print(f"{P.SIDE}px @ {P.MM_PER_PX}mm/px = {P.CROP_MM:.0f}mm crop"
          f" | pydicom {pydicom.__version__}\n")
    failed = 0
    for t in TESTS:
        try:
            print(f"  PASS  {t.__name__:26s} {t()}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__:26s} {e}")
        except Exception as e:
            failed += 1
            print(f" ERROR  {t.__name__:26s} {type(e).__name__}: {e}")
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
