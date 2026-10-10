"""Turn a DICOM series into the uint16 volume and sidecar that the cache stores.

The cache builder (notebooks/kaggle_build_cache.ipynb) and the inference path
(src/infer.py) both import this module, so training and inference apply the same pixel
arithmetic. No other module decodes or resamples DICOM pixels.

Usage:
    import preprocess as P
    tally = P.RunTally()
    codes, sidecar = P.series_to_cache(datasets, series_uid, plane, description, tally=tally)
    print(tally.report())

Each series becomes a uint16 volume [n, STORE_SIDE, STORE_SIDE] plus a Sidecar that holds
the quantisation range and per-series statistics; train_window takes the TRAIN_SIDE window
the network sees. The environment variable KNEE_MM_PER_PX selects the pixel grid and its
cache directory (0.45 mm by default; see _GEOMETRIES). Set it before the first import.
Checkpoints record the grid, and inference refuses a checkpoint from a different grid. A
change to any other constant below changes the cache contents without such a check, so
rebuild the cache after it.
"""

from __future__ import annotations

import json
import os
import traceback
from collections import Counter
from dataclasses import dataclass, asdict, field

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Geometry and quantisation constants
# ---------------------------------------------------------------------------

# Pixel grid. KNEE_MM_PER_PX selects one row, once per process, at import. Default 0.45.
#
#   KNEE_MM_PER_PX   train window        stored window       cache dir
#   0.45             320 px / 144 mm     374 px / 168.3 mm   data/cache
#   0.375            384 px / 144 mm     448 px / 168.0 mm   data/cache_0375
#
# At 0.45 mm, 320 px across a 144 mm knee keeps fine structures legible. The native in-plane
# median is 0.3125 mm and 86.5% of series are finer than 0.45 mm; 0.375 mm is an experimental
# finer grid that keeps more of that detail. The table is explicit, not computed: each row is
# a cache that was built, and any other value raises here instead of reading a cache made at
# another spacing.
_GEOMETRIES = {
    0.45: dict(train_side=320, store_mm=168.3, store_side=374, cache="cache"),
    0.375: dict(train_side=384, store_mm=168.0, store_side=448, cache="cache_0375"),
}
MM_PER_PX = float(os.environ.get("KNEE_MM_PER_PX", "0.45"))
if MM_PER_PX not in _GEOMETRIES:
    raise ValueError(f"KNEE_MM_PER_PX={MM_PER_PX}: no geometry for it; known {sorted(_GEOMETRIES)}")
_G = _GEOMETRIES[MM_PER_PX]
CACHE_NAME = _G["cache"]

# Training window: what the network sees.
TRAIN_MM = 144.0
TRAIN_SIDE = _G["train_side"]    # 144.0 / MM_PER_PX, exactly

# Stored window: wider than the training window, so the crop centre stays a train-time
# choice (see train_window). An image-centred 144 mm crop loses almost no foreground on the
# medial-lateral and anterior-posterior axes, and the small loss that remains does not
# correlate with vendor, so no localiser is needed. At 0.45 mm, 12.15 mm of margin per side
# covers the p95 shift of 9.9 mm needed to centre the joint. At 0.375 mm the margin is
# 32 px = 12.0 mm, the whole-pixel margin nearest to 12.15 mm.
STORE_MM = _G["store_mm"]
STORE_SIDE = _G["store_side"]    # STORE_MM / MM_PER_PX. STORE_SIDE - TRAIN_SIDE is even, so the
                                 # centre crop is symmetric.


def geometry() -> dict:
    """Constants that decide what the cache holds. The training scripts store this dict in
    each checkpoint manifest, so a model records the grid it was trained on."""
    return dict(mm_per_px=MM_PER_PX, train_mm=TRAIN_MM, train_side=TRAIN_SIDE,
                store_mm=STORE_MM, store_side=STORE_SIDE)


def manifest_mm(manifest: dict) -> float:
    """Pixel spacing (mm) a checkpoint was trained at. A manifest without `geometry` is older
    than the grid switch, and every such model was trained on the 0.45 mm cache."""
    return float(((manifest or {}).get("geometry") or {}).get("mm_per_px", 0.45))

# Aliases for the stored geometry, which is what the cache builder writes.
CROP_MM = STORE_MM
SIDE = STORE_SIDE

# Minimum |centre_x| from the midline for a geometric laterality decision. With this
# margin, geometry agrees with the DICOM Laterality tag on 98.61% of tagged series (97.51%
# without it) and still decides 97.4% of series.
SIDE_MARGIN_MM = 20.0

# uint16 quantisation range, as percentiles of the rescaled series. Not 0/100: one hot
# voxel would compress all other values into a few hundred levels.
QUANT_LO_PCT, QUANT_HI_PCT = 0.02, 99.98

# INTER_AREA to downsample, INTER_LINEAR to upsample. A different flag gives a different
# cache.
_INTERP_DOWN, _INTERP_UP = cv2.INTER_AREA, cv2.INTER_LINEAR

# ---------------------------------------------------------------------------
# Failure policy
# ---------------------------------------------------------------------------
#
# Some DICOMs do not decode: 2 of 24,386 training series hold truncated pixel data (the
# header declares 16 bits per pixel, the file holds 8). At that rate the ~7,190 hidden test
# series have about a 45% chance of at least one such file, and an uncaught exception in
# the submission notebook scores the whole submission zero. The policy, in order of
# preference:
#   1. one bad slice   -> drop the slice, keep the series, count it in n_slices_dropped
#   2. too few left    -> raise SeriesUnreadable; the caller drops the series from the bag
#   3. whole study bad -> raise StudyUnreadable; the caller emits the training prior
#
# Series hold 24-40 slices and the model samples a subset, so dropping a slice is safe.
# Every drop is counted, in the Sidecar and in RunTally.
#
# Fault taxonomy. Only per-slice faults are dropped:
#
#   truncated pixel data   per-slice, recoverable           -> drop the slice
#   missing PixelData      per-slice, recoverable           -> drop the slice
#   mistyped header tag    per-slice, recoverable by retry  -> coerce, retry, then drop
#   wrong-shaped array     per-slice, a bug in this code    -> drop, tallied by name
#   missing codec          per-run, hits every slice        -> announce and re-raise
#   MemoryError            per-run, worse on each retry     -> announce and re-raise
#
# A per-run fault must never count as a per-slice drop: a missing codec would then drop
# every series, put every study on the prior, and still exit 0.
#
# PreprocessFault derives from RuntimeError, so `except RuntimeError` also catches it.

class PreprocessFault(RuntimeError):
    """Base class of every fault this module raises.

    `scope` says how far the fault reaches; `recovery` says what the caller does.
    """
    scope = "unknown"
    recovery = "drop"


# --- per-slice, recoverable by dropping ------------------------------------

class SliceFault(PreprocessFault):
    scope = "slice"
    recovery = "drop"

    def __init__(self, msg, *, index=None, cause=None):
        super().__init__(msg)
        self.index, self.cause = index, cause


class TruncatedPixelData(SliceFault):
    """The header declares more pixel bytes than the file holds."""


class MissingPixelData(SliceFault):
    """No PixelData element, or no TransferSyntaxUID to decode it with."""


class MalformedHeader(SliceFault):
    """A tag has the wrong Python type. Coerce the tag and retry before dropping."""
    recovery = "retry-then-drop"


class ArrayShapeFault(SliceFault):
    """pixel_array returned an array resample_and_crop cannot take (multi-frame data, or
    BitsAllocated disagrees with the payload). This points to a bug, not a bad file."""


class UnknownSliceFault(SliceFault):
    """An unclassified slice fault. Dropped, and tallied under its raw exception type so
    that a new kind of failure shows by name in the report."""


# --- per-run, not recoverable by dropping ----------------------------------

class EnvironmentFault(PreprocessFault):
    """The environment is wrong, not the file. Dropping slices cannot fix it: it would
    drop the whole test set and still exit cleanly."""
    scope = "run"
    recovery = "none"


class CodecMissing(EnvironmentFault):
    """No installed plugin can decode this compressed transfer syntax.

    Per-run: every file with the same transfer syntax fails the same way. RunTally prints
    the first one in full, with the syntax UID and the installed plugins.
    """
    def __init__(self, msg, *, transfer_syntax=None, cause=None):
        super().__init__(msg)
        self.transfer_syntax, self.cause = transfer_syntax, cause


class ResourceExhausted(EnvironmentFault):
    """MemoryError. Per-run, because the next allocation has the same size.

    If it were swallowed, every slice would fail, each series would be dropped as
    unreadable, and the run would report corrupt data when the cause is a K that is too
    large.
    """
    recovery = "reduce-then-abort"


# --- aggregate scopes ------------------------------------------------------

class SeriesUnreadable(PreprocessFault):
    """The series gives no volume. The caller skips it and continues."""
    scope = "series"
    recovery = "drop"


class StudyUnreadable(PreprocessFault):
    """No series in this study gave a volume. The caller emits the training prior."""
    scope = "study"
    recovery = "prior"


class RunAborted(PreprocessFault):
    """Stop decoding. The caller must still write a valid submission, using the prior for
    the remaining studies."""
    scope = "run"
    recovery = "prior-for-remainder"


MIN_SLICES_PER_SERIES = 4   # a volume with fewer slices is not worth a forward pass
MAX_DROPPED_FRAC = 0.25     # more drops than this point to a bad series, not a bad slice
MAX_MEMORY_FAULTS = 2       # stop at the second OOM instead of retrying
COVERAGE_FLOOR = 0.90       # a lower read fraction marks the run as degraded

# Decode plugins, tried in order. "" is pydicom's default choice. The plugin changes only
# whether a slice decodes, never the decoded pixels, so it is not part of the cache
# contract.
DECODER_LADDER = ("", "pylibjpeg", "gdcm")

# Dataset medians, used only when the tag is absent.
FALLBACK_MM_PER_PX = 0.3125
FALLBACK_SPACING_MM = 3.0

assert TRAIN_SIDE == int(round(TRAIN_MM / MM_PER_PX))
assert STORE_SIDE == int(round(STORE_MM / MM_PER_PX))
assert (STORE_SIDE - TRAIN_SIDE) % 2 == 0, "centre crop would be asymmetric by half a pixel"
assert STORE_SIDE >= TRAIN_SIDE


# ---------------------------------------------------------------------------
# Sidecar
# ---------------------------------------------------------------------------

@dataclass
class Sidecar:
    """Per-series metadata stored next to each cached volume.

    It holds what is needed to invert the quantisation and to normalise at train time.
    With quant_lo/quant_hi stored, normalisation stays a train-time choice; without them
    a change of normalisation would need a full cache rebuild.
    """
    series_uid: str
    plane: str
    n_slices: int
    # affine map back to rescaled DICOM units:  value = code / 65535 * (hi - lo) + lo
    quant_lo: float
    quant_hi: float
    clipped_frac: float
    pad_frac: float
    # per-series statistics, measured on rescaled units before quantisation
    p01: float
    p50: float
    p99: float
    p999: float
    mean: float
    std: float
    # provenance
    src_mm_per_px_row: float
    src_mm_per_px_col: float
    slice_spacing_mm: float
    side: str          # "L", "R", or "unknown"
    side_source: str   # "geometry", "description", or "none"
    centre_x_mm: float
    rescale_slope: float
    pixel_representation: int
    flipped: bool
    slice_order_reversed: bool
    # Slices dropped because their pixel data did not decode; almost always 0. The
    # default keeps index files written before this field readable.
    n_slices_dropped: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


# ---------------------------------------------------------------------------
# Slice ordering
# ---------------------------------------------------------------------------

def slice_normal(iop) -> np.ndarray:
    """Unit vector along which slices advance: the cross product of the in-plane axes."""
    iop = np.asarray(iop, dtype=np.float64)
    n = np.cross(iop[:3], iop[3:])
    return n / np.linalg.norm(n)


def order_slices(datasets):
    """Sort slices by position along the slice normal, not by filename or InstanceNumber.

    InstanceNumber order depends on the vendor. Sagittal canonicalisation reverses the
    slice axis, so a wrong order mirrors the knee, and the error looks like label noise.

    Returns (ordered_datasets, spacing_mm). spacing_mm is the median gap along the normal;
    SpacingBetweenSlices is often absent.
    """
    # Every training series has geometry, so these fallbacks never fire in training. They
    # protect the hidden test set: InstanceNumber order is worse, but an AttributeError
    # here would stop the submission.
    try:
        n = slice_normal(datasets[0].ImageOrientationPatient)
        pos = [float(np.dot(np.asarray(d.ImagePositionPatient, dtype=np.float64), n))
               for d in datasets]
    except Exception:
        try:
            pos = [float(getattr(d, "InstanceNumber", i)) for i, d in enumerate(datasets)]
        except Exception:
            pos = list(range(len(datasets)))
    order = np.argsort(pos)
    ordered = [datasets[i] for i in order]
    gaps = np.diff(np.asarray(pos, dtype=np.float64)[order])
    spacing = float(np.median(gaps)) if len(gaps) else float(
        getattr(datasets[0], "SliceThickness", FALLBACK_SPACING_MM) or FALLBACK_SPACING_MM)
    if not np.isfinite(spacing) or spacing == 0.0:
        spacing = FALLBACK_SPACING_MM
    return ordered, abs(spacing)


def slice_centre_mm(ds) -> np.ndarray:
    """Centre of one slice in LPS patient coordinates, in mm.

    IOP[:3] is the direction of increasing column index and pairs with PixelSpacing[1];
    IOP[3:] is the direction of increasing row index and pairs with PixelSpacing[0]. The
    SIDE_MARGIN_MM value was measured with this formula, so a change here invalidates it.
    """
    origin = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
    iop = np.asarray(ds.ImageOrientationPatient, dtype=np.float64)
    ps = [float(v) for v in ds.PixelSpacing]
    return (origin
            + ((int(ds.Columns) - 1) / 2) * ps[1] * iop[:3]
            + ((int(ds.Rows) - 1) / 2) * ps[0] * iop[3:])


# ---------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------

def decode(ds) -> np.ndarray:
    """One slice to float32 in rescaled DICOM units.

    Two header details give no error when handled wrong:

    1. PixelRepresentation. About a quarter of series are signed 16-bit, by vendor (GE,
       Toshiba and Canon signed; Siemens, Philips and others unsigned). Signed data read
       as unsigned wraps negatives to ~65535. `ds.pixel_array` honours the tag; raw byte
       reads do not.
    2. RescaleSlope. Not 1 on 4,181 Philips series (1.20 to 262.43); the intercept is 0
       everywhere. Per-series normalisation cancels the slope, but the quantisation range
       is computed after this step, so the slope is applied here.
    """
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    if slope != 1.0 or intercept != 0.0:
        arr = arr * slope + intercept
    return arr



# ---------------------------------------------------------------------------
# Fault classification, the run tally, and the decode ladder
# ---------------------------------------------------------------------------

_TRUNCATED = ("number of bytes of pixel data is less than expected",
              "number of bytes of pixel data is a multiple of",
              "is not sufficient")
_NO_PIXELS = ("no pixel data to decode",
              "has no 'Pixel Data'",
              "no (0002,0010) 'Transfer Syntax UID'",
              "has no 'file_meta'")
_NO_CODEC = ("plugins are missing dependencies",
             "no plugins are available",
             "requires one of the following packages",
             "unable to decompress")
_BAD_TAG = ("' value of '", "is invalid, it must be", "could not convert string to float",
            "invalid value for vr")


def _has(msg: str, needles) -> bool:
    m = msg.lower()
    return any(n.lower() in m for n in needles)


def classify(exc: BaseException, *, index=None) -> PreprocessFault:
    """Map a raw exception from the decode path to a PreprocessFault subclass.

    The order of the checks matters. MemoryError comes first, because a wrong guess there
    cannot be undone. The codec check comes before truncation, because a missing plugin
    can raise a length error on a compressed stream.
    """
    if isinstance(exc, PreprocessFault):
        return exc                                   # already typed; do not re-wrap
    msg = str(exc)

    if isinstance(exc, MemoryError):
        return ResourceExhausted(f"out of memory while decoding: {msg}")
    if _has(msg, _NO_CODEC):
        return CodecMissing(msg, cause=exc)
    if isinstance(exc, AttributeError) or _has(msg, _NO_PIXELS):
        return MissingPixelData(msg, index=index, cause=exc)
    if _has(msg, _TRUNCATED):
        return TruncatedPixelData(msg, index=index, cause=exc)
    if _has(msg, _BAD_TAG):
        return MalformedHeader(msg, index=index, cause=exc)
    if isinstance(exc, cv2.error) or "broadcast input array" in msg:
        return ArrayShapeFault(msg, index=index, cause=exc)
    return UnknownSliceFault(f"{type(exc).__name__}: {msg}", index=index, cause=exc)


def _ts_name(uid) -> str:
    try:
        import pydicom
        return pydicom.uid.UID(str(uid)).name
    except Exception:
        return "?"


def available_codecs() -> list:
    """Decode plugins this interpreter can import, for the fault report."""
    out = []
    for mod, label in (("pylibjpeg", "pylibjpeg"), ("libjpeg", "pylibjpeg-libjpeg"),
                       ("openjpeg", "pylibjpeg-openjpeg"), ("gdcm", "python-gdcm"),
                       ("PIL", "pillow")):
        try:
            __import__(mod)
            out.append(label)
        except Exception:
            pass
    return out


@dataclass
class RunTally:
    """Run-wide decode counters: faults by type, dropped slices, series and studies, and
    the fraction of expected slices read.

    Without it, a degraded run and a clean run give the same output: a submission file.
    """
    slices_expected: int = 0
    slices_read: int = 0
    slices_dropped: int = 0
    series_seen: int = 0
    series_dropped: int = 0
    studies_seen: int = 0
    studies_degraded: int = 0

    by_fault: Counter = field(default_factory=Counter)      # taxonomy class name
    by_exception: Counter = field(default_factory=Counter)  # raw exception type
    by_transfer_syntax: Counter = field(default_factory=Counter)

    codec_missing: set = field(default_factory=set)
    memory_faults: int = 0
    announced: set = field(default_factory=set)
    examples: dict = field(default_factory=dict)

    def note_transfer_syntax(self, uid):
        self.by_transfer_syntax[str(uid)] += 1

    def record(self, fault: PreprocessFault) -> None:
        cls = type(fault).__name__
        self.by_fault[cls] += 1
        raw = fault.cause if getattr(fault, "cause", None) is not None else fault
        self.by_exception[type(raw).__name__] += 1
        self.examples.setdefault(cls, str(fault)[:200])

        if isinstance(fault, CodecMissing) and fault.transfer_syntax:
            self.codec_missing.add(str(fault.transfer_syntax))
        if isinstance(fault, ResourceExhausted):
            self.memory_faults += 1

        # Print a per-run fault in full the first time it occurs, so the log shows the cause.
        if isinstance(fault, EnvironmentFault) and cls not in self.announced:
            self.announced.add(cls)
            self._announce(fault)

    def _announce(self, fault: PreprocessFault) -> None:
        bar = "!" * 78
        print(bar)
        print(f"!! {type(fault).__name__}: this is an ENVIRONMENT fault, not a bad file.")
        print(f"!! {fault}")
        if isinstance(fault, CodecMissing):
            print(f"!! transfer syntax  : {fault.transfer_syntax}")
            print(f"!! installed plugins: {available_codecs()}")
            print("!! Every file in this syntax will fail identically. Dropping them")
            print("!! would delete the test set and still exit 0.")
        if getattr(fault, "cause", None) is not None:
            print("!! original traceback:")
            traceback.print_exception(type(fault.cause), fault.cause,
                                      fault.cause.__traceback__, limit=4)
        print(bar, flush=True)

    @property
    def read_fraction(self) -> float:
        return self.slices_read / self.slices_expected if self.slices_expected else 0.0

    @property
    def degraded(self) -> bool:
        return (self.read_fraction < COVERAGE_FLOOR
                or bool(self.codec_missing)
                or self.memory_faults > 0
                or self.studies_degraded > 0)

    def check_fatal(self) -> None:
        """Raise RunAborted when continuing can only make things worse."""
        if self.memory_faults >= MAX_MEMORY_FAULTS:
            raise RunAborted(
                f"{self.memory_faults} MemoryErrors. Stopping the decode loop while there "
                f"is still memory to write a submission from the prior.")

    def report(self) -> str:
        L = ["=" * 70, "DECODE TALLY", "=" * 70,
             f"  studies      {self.studies_seen:6d} seen   {self.studies_degraded:6d} on the prior",
             f"  series       {self.series_seen:6d} seen   {self.series_dropped:6d} dropped",
             f"  slices       {self.slices_expected:6d} expected {self.slices_read:6d} read "
             f"{self.slices_dropped:6d} dropped",
             f"  read fraction {self.read_fraction:.4f}   floor {COVERAGE_FLOOR:.2f}   "
             f"{'DEGRADED' if self.degraded else 'ok'}"]
        if self.by_transfer_syntax:
            L.append("  transfer syntaxes seen:")
            for uid, n in self.by_transfer_syntax.most_common():
                L.append(f"      {n:7d}  {uid}  {_ts_name(uid)}")
        if self.by_fault:
            L.append("  faults by taxonomy class:")
            for k, n in self.by_fault.most_common():
                L.append(f"      {n:7d}  {k:22s} e.g. {self.examples.get(k, '')[:90]}")
            L.append("  faults by raw exception type:")
            for k, n in self.by_exception.most_common():
                L.append(f"      {n:7d}  {k}")
        else:
            L.append("  faults: none")
        if self.codec_missing:
            L.append(f"  !! MISSING CODECS FOR: {sorted(self.codec_missing)}")
            L.append(f"  !! installed plugins : {available_codecs()}")
        L.append("=" * 70)
        return "\n".join(L)


def _coerce_numeric_tags(ds) -> bool:
    """Cast integer header tags that arrived as str/bytes, in place.

    Implicit VR Little Endian and VR UN can return str/bytes where the standard says int.
    A RescaleSlope or RescaleIntercept that does not parse as float is reset to 1.0 or
    0.0. Returns True if a tag changed, so the caller retries only when a retry can help.
    """
    changed = False
    for tag, cast in (("PixelRepresentation", int), ("BitsAllocated", int),
                      ("BitsStored", int), ("HighBit", int), ("Rows", int),
                      ("Columns", int), ("SamplesPerPixel", int)):
        v = getattr(ds, tag, None)
        if v is None or isinstance(v, int):
            continue
        try:
            if isinstance(v, (bytes, bytearray)):
                v = int.from_bytes(bytes(v)[:2], "little")
            setattr(ds, tag, cast(v))
            changed = True
        except Exception:
            pass
    for tag in ("RescaleSlope", "RescaleIntercept"):
        v = getattr(ds, tag, None)
        if v is None:
            continue
        try:
            float(v)
        except Exception:
            setattr(ds, tag, 1.0 if tag == "RescaleSlope" else 0.0)
            changed = True
    return changed


def decode_slice(ds, *, index=None, tally: "RunTally | None" = None) -> np.ndarray:
    """One slice to float32 in rescaled units, with retries. Same pixels as decode().

    Tries each plugin in DECODER_LADDER. Raises a PreprocessFault subclass, never a bare
    Exception, and never returns a wrong array: a pixel_array of the wrong rank raises
    ArrayShapeFault.
    """
    if tally is not None:
        try:
            tally.note_transfer_syntax(ds.file_meta.TransferSyntaxUID)
        except Exception:
            tally.note_transfer_syntax("<no file_meta>")

    # Two separate retry loops. A missing codec moves to the next plugin. A mistyped tag
    # is coerced once and retried with the same plugin, so that the retry changes only the
    # header.
    first = None
    coerced = False
    for plugin in DECODER_LADDER:
        while True:
            try:
                if plugin:
                    from pydicom.pixels import pixel_array
                    arr = pixel_array(ds, decoding_plugin=plugin)
                else:
                    arr = ds.pixel_array
                if getattr(arr, "ndim", 2) != 2:
                    raise ArrayShapeFault(
                        f"pixel_array returned rank {arr.ndim} {arr.shape}; the contract "
                        f"takes one 2-D slice per Dataset (multi-frame file, or "
                        f"BitsAllocated disagrees with the payload)", index=index)
                arr = arr.astype(np.float32)
                slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
                inter = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
                if slope != 1.0 or inter != 0.0:
                    arr = arr * slope + inter
                return arr
            except MemoryError as e:                   # never retried, never swallowed
                raise ResourceExhausted(f"out of memory decoding slice {index}: {e}") from e
            except ArrayShapeFault:
                raise
            except Exception as e:
                fault = classify(e, index=index)
                if first is None:
                    first = fault
                if isinstance(fault, CodecMissing):
                    try:
                        fault.transfer_syntax = str(ds.file_meta.TransferSyntaxUID)
                    except Exception:
                        pass
                    break                              # next plugin on the ladder
                if (isinstance(fault, MalformedHeader) and not coerced
                        and _coerce_numeric_tags(ds)):
                    coerced = True
                    continue                           # same plugin, corrected header
                raise first                            # nothing on the ladder helps
    raise first if first is not None else UnknownSliceFault(
        "decode failed silently", index=index)


# ---------------------------------------------------------------------------
# Geometry: resample and crop
# ---------------------------------------------------------------------------

def crop_pad_fraction(rows: int, cols: int, mm_per_px_row: float, mm_per_px_col: float) -> float:
    """Fraction of the stored crop (CROP_MM square) that is zero padding, from geometry.

    A count of zero pixels cannot separate padding from background air: a knee is round
    and the crop is square, so a series with no padding can still be ~37% zero pixels.
    """
    covered_r = min(rows * mm_per_px_row, CROP_MM)
    covered_c = min(cols * mm_per_px_col, CROP_MM)
    return float(1.0 - (covered_r * covered_c) / (CROP_MM * CROP_MM))


def resample_and_crop(img: np.ndarray, mm_per_px_row: float, mm_per_px_col: float) -> np.ndarray:
    """Resample to MM_PER_PX, then take a centred SIDE x SIDE crop, zero-padded.

    A fixed physical scale matters: in-plane spacing spans 3.37x across the dataset, so a
    resize to a fixed pixel count would show the same meniscus at different scales.

    The crop is centred on the image centre, not the joint centre. The stored margin
    (STORE_MM) lets train_window move the training window without a cache rebuild.
    """
    scale_r = mm_per_px_row / MM_PER_PX
    scale_c = mm_per_px_col / MM_PER_PX
    new_h = max(1, int(round(img.shape[0] * scale_r)))
    new_w = max(1, int(round(img.shape[1] * scale_c)))

    interp = _INTERP_DOWN if (new_h < img.shape[0] or new_w < img.shape[1]) else _INTERP_UP
    img = cv2.resize(img, (new_w, new_h), interpolation=interp)

    # Centre crop; zero-pad where the acquired field of view is smaller than CROP_MM.
    out = np.zeros((SIDE, SIDE), dtype=np.float32)
    sy = (img.shape[0] - SIDE) // 2
    sx = (img.shape[1] - SIDE) // 2
    src_y0, dst_y0 = (sy, 0) if sy >= 0 else (0, -sy)
    src_x0, dst_x0 = (sx, 0) if sx >= 0 else (0, -sx)
    h = min(SIDE - dst_y0, img.shape[0] - src_y0)
    w = min(SIDE - dst_x0, img.shape[1] - src_x0)
    out[dst_y0:dst_y0 + h, dst_x0:dst_x0 + w] = img[src_y0:src_y0 + h, src_x0:src_x0 + w]
    return out


# ---------------------------------------------------------------------------
# Laterality
# ---------------------------------------------------------------------------

def derive_side(datasets, series_description: str | None = None):
    """Which knee, from inputs that exist at test time.

    Reports state the side but are not available at test time, so this uses geometry
    first and SeriesDescription second. DICOM patient coordinates are LPS, so +x is the
    patient's left. Geometry and the Laterality tag disagree mostly near the midline,
    hence SIDE_MARGIN_MM.

    Returns (side, source, centre_x): side is "L", "R" or "unknown"; source is
    "geometry", "description" or "none"; centre_x is in mm.
    """
    try:
        c0, c1 = slice_centre_mm(datasets[0]), slice_centre_mm(datasets[-1])
        centre_x = float((c0[0] + c1[0]) / 2)
    except Exception:
        # No geometry: only the SeriesDescription check below can decide. "unknown" is a
        # valid result.
        centre_x = 0.0

    # A prone patient is flipped about the long axis, and the scanners did not compensate:
    # all 6 FFP series in the training set disagree with their Laterality tag. Negate x.
    pos = str(getattr(datasets[0], "PatientPosition", "") or "").upper()
    if pos.endswith("P"):
        centre_x = -centre_x

    if abs(centre_x) >= SIDE_MARGIN_MM:
        return ("L" if centre_x > 0 else "R"), "geometry", centre_x

    if series_description:
        import re
        t = " " + series_description.upper().replace("_", " ").replace("-", " ") + " "
        has_l = bool(re.search(r"\b(L|LT|LEFT)\b", t))
        has_r = bool(re.search(r"\b(R|RT|RIGHT)\b", t))
        if has_l != has_r:
            return ("L" if has_l else "R"), "description", centre_x

    return "unknown", "none", centre_x


def canonicalise(vol: np.ndarray, plane: str, side: str):
    """Map right knees onto the left-knee orientation.

    Medial/Lateral Meniscus and Medial/Lateral OA are a left-right distinction in image
    space. Without this step the network learns two mirrored conventions for the same
    finding, and the error looks like label noise, not like a preprocessing bug.

    The medial-lateral axis depends on the plane:
      coronal, axial : in-plane axis -> mirror the image
      sagittal       : slice axis    -> reverse the slice order (mirroring a sagittal
                       image would swap anterior and posterior)

    side == "unknown" (about 2.5% of studies) leaves the volume unchanged; the Sidecar
    records it, so downstream code can drop or down-weight those studies.

    Returns (vol, flipped, slice_order_reversed).
    """
    if side != "R":
        return vol, False, False

    p = (plane or "").strip().lower()
    if p == "sagittal":
        return vol[::-1].copy(), False, True
    if p in ("coronal", "axial"):
        return vol[:, :, ::-1].copy(), True, False
    # Unknown plane: leave it; a wrong flip cannot be detected downstream.
    return vol, False, False


# ---------------------------------------------------------------------------
# Quantisation
# ---------------------------------------------------------------------------

def quantise(vol: np.ndarray):
    """float32 -> uint16 with an exactly invertible per-series affine map.

    The range is per series because MR has no absolute intensity scale and Philips
    RescaleSlope reaches 262x: one global range would put most series into a few hundred
    of the 65,536 levels. lo and hi go into the Sidecar, so the rescaled values can be
    recovered and normalisation stays a train-time choice.

    Returns (uint16 volume, lo, hi, clipped_fraction).
    """
    lo = float(np.percentile(vol, QUANT_LO_PCT))
    hi = float(np.percentile(vol, QUANT_HI_PCT))
    if hi <= lo:
        hi = lo + 1.0
    clipped = float(np.mean((vol < lo) | (vol > hi)))
    codes = np.clip((vol - lo) / (hi - lo), 0.0, 1.0) * 65535.0
    return np.rint(codes).astype(np.uint16), lo, hi, clipped


# ---------------------------------------------------------------------------
# The entry point
# ---------------------------------------------------------------------------

def series_to_cache(datasets, series_uid: str, plane: str,
                    series_description: str | None = None,
                    *, tally: "RunTally | None" = None):
    """One series to (uint16 volume [n, STORE_SIDE, STORE_SIDE], Sidecar).

    `datasets` are pydicom Datasets with pixel data, in any order. `plane` is the
    organisers' Anatomical_Plane, which matched computed geometry on every training
    series, so it is used as given. `tally` accumulates counts across calls; None uses a
    private one.

    Slices with a per-slice fault are dropped. Raises SeriesUnreadable when fewer than
    MIN_SLICES_PER_SERIES slices decode or more than MAX_DROPPED_FRAC fail, and re-raises
    EnvironmentFault.
    """
    t = tally if tally is not None else RunTally()
    t.series_seen += 1
    if not datasets:
        t.series_dropped += 1
        raise SeriesUnreadable(f"{series_uid}: no slices")

    t.slices_expected += len(datasets)
    ordered, spacing = order_slices(datasets)
    ref = ordered[0]
    try:
        ps = [float(v) for v in ref.PixelSpacing]
        assert all(np.isfinite(v) and v > 0 for v in ps)
    except Exception:
        ps = [FALLBACK_MM_PER_PX, FALLBACK_MM_PER_PX]

    # Classify each decode failure first. A per-slice fault drops the slice. A per-run
    # fault (EnvironmentFault) is recorded and re-raised; dropping it instead would drop
    # every series and still exit 0.
    planes, dropped = [], []
    for i, d in enumerate(ordered):
        try:
            planes.append(resample_and_crop(decode_slice(d, index=i, tally=t), ps[0], ps[1]))
        except Exception as e:
            fault = e if isinstance(e, PreprocessFault) else classify(e, index=i)
            if isinstance(fault, EnvironmentFault):
                # Per-run fault: no slice of this series reaches the model.
                t.record(fault)
                t.slices_dropped += len(ordered)
                t.series_dropped += 1
                t.check_fatal()
                raise fault
            t.record(fault)
            dropped.append((i, fault))

    # slices_read counts only slices that reach the model, so the counters change only
    # after the series passes both checks.
    if len(planes) < MIN_SLICES_PER_SERIES:
        t.slices_dropped += len(ordered)
        t.series_dropped += 1
        raise SeriesUnreadable(
            f"{series_uid}: only {len(planes)} of {len(ordered)} slices decoded "
            f"(need {MIN_SLICES_PER_SERIES}); first fault "
            f"{type(dropped[0][1]).__name__ if dropped else 'none'}: "
            f"{dropped[0][1] if dropped else ''}")
    if len(dropped) / len(ordered) > MAX_DROPPED_FRAC:
        t.slices_dropped += len(ordered)
        t.series_dropped += 1
        raise SeriesUnreadable(
            f"{series_uid}: {len(dropped)} of {len(ordered)} slices failed to decode "
            f"({100*len(dropped)/len(ordered):.0f}% > {100*MAX_DROPPED_FRAC:.0f}%); "
            f"first fault {type(dropped[0][1]).__name__}: {dropped[0][1]}")

    t.slices_read += len(planes)
    t.slices_dropped += len(dropped)

    vol = np.stack(planes)
    if not np.isfinite(vol).all():
        # NaN or inf (e.g. from a bad RescaleSlope) would make the percentiles NaN and
        # quantise the whole volume to a constant.
        vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)

    side, side_source, centre_x = derive_side(ordered, series_description)
    vol, flipped, reversed_ = canonicalise(vol, plane, side)

    # Statistics in rescaled DICOM units, before quantisation.
    p01, p50, p99, p999 = (float(x) for x in np.percentile(vol, [1, 50, 99, 99.9]))
    codes, lo, hi, clipped = quantise(vol)

    return codes, Sidecar(
        series_uid=series_uid,
        plane=plane,
        n_slices=int(codes.shape[0]),
        quant_lo=lo, quant_hi=hi, clipped_frac=clipped,
    pad_frac=crop_pad_fraction(int(getattr(ref, "Rows", 0) or vol.shape[1]),
                                   int(getattr(ref, "Columns", 0) or vol.shape[2]),
                                   ps[0], ps[1]),
        p01=p01, p50=p50, p99=p99, p999=p999,
        mean=float(vol.mean()), std=float(vol.std()),
        src_mm_per_px_row=ps[0], src_mm_per_px_col=ps[1],
        slice_spacing_mm=spacing,
        side=side, side_source=side_source, centre_x_mm=centre_x,
        rescale_slope=float(getattr(ref, "RescaleSlope", 1.0) or 1.0),
        pixel_representation=int(getattr(ref, "PixelRepresentation", 0) or 0),
        flipped=flipped, slice_order_reversed=reversed_,
        n_slices_dropped=len(dropped),
    )


def study_to_bag(series_list, tally: RunTally):
    """All series of one study to [(volume, sidecar), ...].

    series_list is [(uid, datasets, plane, description), ...] for one study. Unreadable
    series are skipped. Raises StudyUnreadable when no series survives, so the caller
    emits the training prior for that study only. EnvironmentFault propagates: one study
    must not absorb a broken environment and report it as a bad study.
    """
    tally.studies_seen += 1
    bag = []
    for uid, datasets, plane, desc in series_list:
        try:
            bag.append(series_to_cache(datasets, uid, plane, desc, tally=tally))
        except EnvironmentFault:
            tally.studies_degraded += 1
            raise
        except SeriesUnreadable:
            continue
    if not bag:
        tally.studies_degraded += 1
        raise StudyUnreadable(
            f"no readable series in this study ({len(series_list)} tried)")
    return bag


def train_window(vol: np.ndarray, shift_px: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Take the TRAIN_SIDE training window out of a STORE_SIDE stored volume.

    `shift_px` (row, col) moves the window off centre, so re-centring can be tried at
    train time without a cache rebuild. The shift is clamped to keep the window inside
    the stored array.
    """
    m = (STORE_SIDE - TRAIN_SIDE) // 2
    dy = int(np.clip(shift_px[0], -m, m))
    dx = int(np.clip(shift_px[1], -m, m))
    y0, x0 = m + dy, m + dx
    return vol[..., y0:y0 + TRAIN_SIDE, x0:x0 + TRAIN_SIDE]
