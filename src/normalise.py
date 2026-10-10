"""Turn cached uint16 codes into float32 network inputs.

`context_to_tensor` (and its single-slice form `bag_to_tensor`) holds all the intensity
arithmetic. The training loader and the inference path both call it, so the model sees
the same inputs in both.

Usage:
    import normalise as N
    x = N.bag_to_tensor(codes, quant_lo, quant_hi, rows, cols, mm_row, mm_col)
    x, sel = N.train_path(part, offset, n_written, quant_lo, quant_hi, rows, cols,
                          mm_row, mm_col, K=16, mode="random", rng=rng)

The path, in order (sizes for the default 0.45 mm grid; the 0.375 mm grid uses
STORE_SIDE 448, TRAIN_SIDE 384 and MARGIN 32):
  1  slice selection  grid: stride n/K at phase p; random: K without replacement, sorted.
                      n <= K takes every slice.
  2  memmap read      part[offset + sel]                      -> uint16 [K, 374, 374]
  3  window           [..., 27+dy : 347+dy, 27+dx : 347+dx]   -> uint16 [K, 320, 320]
  4  inversion        v = code * ((hi - lo) / 65535) + lo     -> float32, DICOM units
  5  anchors          integer code quantiles at 0.5 / 99.5 over these K slices and the
                      320 window, with the geometric zero pad excluded
  6  normalise        x = clip((v - lo_a) / (hi_a - lo_a), 0.0, 3.0)
  7  augment (train)  x = x * g, g ~ U(0.85, 1.15); after step 6, or the anchors cancel it.
                      Optional brightness/contrast after the gain: x = clip(x * a + b, 0.0, 3.0)
  8  network affine   x = (x - 0.449) / 0.226                 -> float32 [K, 320, 320]
Optional rigid augmentation (train only) replaces step 3 with one warp per series (3b);
the anchors still come from the centre window, so only geometry changes.

Design notes:
  - Anchors come from the K sampled slices on both paths, so train and inference agree by
    construction. Per-slice anchors would add ~20% slice-to-slice gain jitter and remove
    the within-series brightness order that makes an effusion bright.
  - p0.5/p99.5, not a z-score: the z-score scale moves with the field of view, which is
    a scanner choice and therefore a site shortcut. The top 0.5% is kept because fluid
    lives there.
  - The zero pad is excluded because its share differs by vendor; with it, the anchors
    would apply a vendor-dependent contrast gain.
"""

from __future__ import annotations


import cv2
import numpy as np

import preprocess as P

# Imported, never redeclared: the window arithmetic must use the cache geometry.
MM_PER_PX = P.MM_PER_PX
STORE_SIDE = P.STORE_SIDE
TRAIN_SIDE = P.TRAIN_SIDE
MARGIN = (STORE_SIDE - TRAIN_SIDE) // 2          # 27 px = 12.15 mm per side at 0.45 mm/px
CODE_MAX = 65535.0

ANCHOR_LO_PCT = 0.5
ANCHOR_HI_PCT = 99.5
CLIP_LO, CLIP_HI = 0.0, 3.0
NET_MEAN, NET_STD = 0.449, 0.226                 # ImageNet grayscale equivalent

# Minimum side, not area, of the anchor region; see _anchor_region.
MIN_ANCHOR_SIDE = 64

GAIN_LO, GAIN_HI = 0.85, 1.15                    # intensity augmentation, train only
SAMPLER_MODES = ("grid", "random")

# Rigid geometry augmentation (train only, opt-in). Pixel centres of the two grids, in the
# (x = column, y = row) convention of cv2. The identity transform maps output pixel u to
# stored pixel u + MARGIN, which is the centre window of step 3.
_CU = (TRAIN_SIDE - 1) / 2.0                      # output centre (159.5 at 0.45 mm/px)
_CP = (STORE_SIDE - 1) / 2.0                      # stored-array centre (186.5 at 0.45 mm/px)
GEOM_INTERP = cv2.INTER_CUBIC                     # bilinear blurs; thin findings need detail


def draw_rigid(rng: np.random.Generator, max_shift_px: float, max_scale: float,
               max_rot_deg: float):
    """One random rigid transform, or None when every range is zero.

      translation  tx, ty ~ U(-max_shift_px, +max_shift_px), independent, in output pixels
      scale        log s ~ U(log(1 - max_scale), log(1 + max_scale))
      rotation     theta ~ U(-max_rot_deg, +max_rot_deg), in degrees

    Returns (ty, tx, s, theta_deg). The draws happen in that order and only for non-zero
    ranges, so a zero range consumes no random numbers.
    """
    if not (max_shift_px > 0 or max_scale > 0 or max_rot_deg > 0):
        return None
    if not 0.0 <= max_scale < 1.0:
        raise ValueError(f"max_scale must be in [0, 1), got {max_scale}")
    ty = tx = 0.0
    if max_shift_px > 0:
        ty = float(rng.uniform(-max_shift_px, max_shift_px))
        tx = float(rng.uniform(-max_shift_px, max_shift_px))
    s = 1.0
    if max_scale > 0:
        s = float(np.exp(rng.uniform(np.log1p(-max_scale), np.log1p(max_scale))))
    th = float(rng.uniform(-max_rot_deg, max_rot_deg)) if max_rot_deg > 0 else 0.0
    return ty, tx, s, th


def draw_bc(rng: np.random.Generator, limit: float):
    """(contrast, brightness) = (1 + U(-limit, limit), U(-limit, limit)), drawn in that order."""
    alpha = float(rng.uniform(1.0 - limit, 1.0 + limit))
    return alpha, float(rng.uniform(-limit, limit))


def apply_bc(x: np.ndarray, bc) -> np.ndarray:
    """clip(x * contrast + brightness, CLIP_LO, CLIP_HI) on the anchored scale; bc=None returns x.

    On the anchored scale the p0.5 anchor is 0.0 and the p99.5 anchor is 1.0; brightness is
    in those units.
    """
    if bc is None:
        return x
    x = x * np.float32(bc[0]) + np.float32(bc[1])
    np.clip(x, np.float32(CLIP_LO), np.float32(CLIP_HI), out=x)
    return x


def rigid_matrix(ty: float, tx: float, scale: float, rot_deg: float) -> np.ndarray:
    """The 2x3 inverse map (output pixel -> stored pixel) for cv2.warpAffine with
    WARP_INVERSE_MAP.

    The forward model, in (x = column, y = row) pixel coordinates, is

        u = s * R(theta) * (p - c_store) + c_out + t

    with c_store = _CP, c_out = _CU, t = (tx, ty) and R the usual rotation matrix. So a
    structure at the stored centre lands at the output centre shifted by t, scaled about that
    point by s (s > 1 enlarges) and rotated by theta. The inverse is

        p = R(theta)^T * (u - c_out - t) / s + c_store

    At (0, 0, 1, 0) this is p = u + MARGIN: exactly the centre window.
    """
    th = np.deg2rad(rot_deg)
    c, sn = np.cos(th), np.sin(th)
    A = np.array([[c, sn], [-sn, c]], dtype=np.float64) / float(scale)   # R^T / s
    b = np.array([_CP, _CP]) - A @ np.array([_CU + tx, _CU + ty])
    return np.hstack([A, b[:, None]])


def sample_slice_indices(n_slices: int, K: int, phase: float = 0.5,
                         mode: str = "random", rng: np.random.Generator | None = None):
    """Which K of the n stored slices this bag sees, sorted ascending.

    `grid`   stride n/K at `phase` in [0, 1). Deterministic in (n, K, phase), so train and
             inference agree given the same three numbers. Best z coverage, but at
             inference it needs the true slice order: one DICOM header read per file.
    `random` K drawn without replacement, then sorted. Needs no header pass, because the
             K decoded slices carry their own positions. Leaves larger z gaps than grid
             (worst gap 16.5 mm against 9.0 mm at K=16).

    Training uses `random`: a model trained on random subsets has also seen grid-like
    draws, but a grid-trained model has never seen a random subset's large gaps. The mode
    at inference can then be chosen without a retrain.

    The output is sorted because the position code `t` (data.py) is the index among the
    sampled slices; an unsorted bag would teach the model a z order that does not exist.
    """
    n = int(n_slices)
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}")
    if n <= K:
        return np.arange(n, dtype=np.int64)
    if mode == "grid":
        t = (np.arange(K, dtype=np.float64) + float(phase)) / float(K)
        return np.clip(np.floor(t * n), 0, n - 1).astype(np.int64)
    if mode == "random":
        r = rng if rng is not None else np.random.default_rng()
        return np.sort(r.choice(n, size=K, replace=False)).astype(np.int64)
    raise ValueError(f"mode must be one of {SAMPLER_MODES}, got {mode!r}")


def content_bounds(rows: int, cols: int, mm_per_px_row: float, mm_per_px_col: float):
    """Rows/cols of the stored array that hold acquired pixels, not zero pad.

    The exact inverse of the centre-crop arithmetic in preprocess.resample_and_crop,
    including its floor division, so the boundary row lands on the same side. Returns
    (y0, y1, x0, x1), half-open, in stored-array coordinates.

    Inputs are the source DICOM Rows/Columns and PixelSpacing: from the DICOM header at
    inference, from the cache index plus the series metadata at train time.
    """
    out = []
    for n_src, mm in ((rows, mm_per_px_row), (cols, mm_per_px_col)):
        new = max(1, int(round(float(n_src) * float(mm) / MM_PER_PX)))
        start = (new - STORE_SIDE) // 2
        if start >= 0:
            out += [0, STORE_SIDE]
        else:
            d = -start
            out += [d, min(STORE_SIDE, d + new)]
    return tuple(out)


def window_content_bounds(rows, cols, mm_per_px_row, mm_per_px_col, shift_px=(0, 0)):
    """content_bounds intersected with the training window, in window coordinates."""
    y0, y1, x0, x1 = content_bounds(rows, cols, mm_per_px_row, mm_per_px_col)
    dy = int(np.clip(shift_px[0], -MARGIN, MARGIN))
    dx = int(np.clip(shift_px[1], -MARGIN, MARGIN))
    oy, ox = MARGIN + dy, MARGIN + dx
    return (max(y0, oy) - oy, min(y1, oy + TRAIN_SIDE) - oy,
            max(x0, ox) - ox, min(x1, ox + TRAIN_SIDE) - ox)


def code_quantiles(codes: np.ndarray, qs=(ANCHOR_LO_PCT, ANCHOR_HI_PCT)) -> np.ndarray:
    """Exact quantiles of uint16 codes from a 65,536-bin histogram.

    For each q, returns the smallest code c with count(values <= c) >= q/100 * N. Integer
    in, integer out, with no float interpolation, so the result does not change between
    numpy builds or hosts.
    """
    flat = np.ascontiguousarray(codes).ravel()
    if flat.size == 0:
        raise ValueError("code_quantiles received an empty array")
    h = np.bincount(flat, minlength=65536)
    cs = np.cumsum(h)
    targets = np.asarray(qs, dtype=np.float64) / 100.0 * float(cs[-1])
    return np.searchsorted(cs, targets, side="left").astype(np.int64)


def _anchor_region(codes, w, rows, cols, mm_row, mm_col, dy, dx):
    """Pixels for the intensity anchors: the training window minus the geometric zero pad,
    or a fallback.

    The fallbacks never trigger on training data (the smallest content side is 156 px at
    0.45 mm/px), so they run only on unusual test geometry; the tests cover them with
    synthetic geometry.

    - The size check uses the minimum side, not the area. If the content rectangle misses
      the window, both side lengths are negative and their product is positive, so an
      area check would accept an empty region and give a saturated constant image.
    - The first fallback is the content rectangle over the whole stored array, not the
      pad-inclusive window, so the pad stays excluded on the series with the most pad.
    """
    cy0, cy1, cx0, cx1 = window_content_bounds(rows, cols, mm_row, mm_col, (dy, dx))
    if min(cy1 - cy0, cx1 - cx0) >= MIN_ANCHOR_SIDE:
        return w[:, cy0:cy1, cx0:cx1]

    # Fallback 1: the content rectangle over the whole stored array. Still pad-excluding.
    y0, y1, x0, x1 = content_bounds(rows, cols, mm_row, mm_col)
    y0, x0 = max(0, y0), max(0, x0)
    y1, x1 = min(STORE_SIDE, y1), min(STORE_SIDE, x1)
    if min(y1 - y0, x1 - x0) >= MIN_ANCHOR_SIDE:
        return codes[:, y0:y1, x0:x1]

    # Fallback 2: the window itself. Reached only if the declared geometry is inconsistent;
    # a vendor-dependent anchor is better than a saturated image.
    return w


def context_indices(sel, n_slices: int, ctx: int) -> np.ndarray:
    """[K] sampled slice indices -> [K, 2*ctx+1] indices of each slice and its z neighbours.

    Column c holds slice `sel + (c - ctx)`, clamped to [0, n-1], so the centre column is
    `sel` and the first and last slices repeat as their own missing neighbour. ctx=0
    returns `sel[:, None]`. Neighbours are adjacent stored slices, one slice spacing
    apart whatever that spacing is; no physical distance is involved.
    """
    sel = np.asarray(sel, dtype=np.int64)
    if ctx < 0:
        raise ValueError(f"ctx must be >= 0, got {ctx}")
    d = np.arange(-ctx, ctx + 1, dtype=np.int64)
    return np.clip(sel[:, None] + d[None, :], 0, int(n_slices) - 1)


def context_to_tensor(codes: np.ndarray,
                      quant_lo: float,
                      quant_hi: float,
                      rows: int,
                      cols: int,
                      mm_per_px_row: float,
                      mm_per_px_col: float,
                      shift_px=(0, 0),
                      gain: float = 1.0,
                      geometry=None,
                      bc=None) -> np.ndarray:
    """uint16 codes [K, C, STORE_SIDE, STORE_SIDE] -> float32 input [K, C, TRAIN_SIDE, TRAIN_SIDE].

    Channel C//2 is the sampled slice; the other channels are its z neighbours from
    `context_indices`. The anchors come from the centre channel only and every channel
    goes through the same affine, so a neighbour is normalised on its centre slice's
    scale, not its own. `bag_to_tensor` is this function at C=1.

    Args:
        quant_lo, quant_hi: invert the codes to rescaled DICOM units; from the index
            sidecar at train time, from preprocess.quantise at inference.
        rows, cols, mm_per_px_row, mm_per_px_col: source DICOM geometry, used only to
            locate the zero pad.
        shift_px: (row, col) window shift, clamped to the margin.
        gain: multiplicative intensity augmentation; 1.0 at inference.
        geometry: None (all paths except augmented training) or (ty, tx, scale, rot_deg)
            from `draw_rigid`. The same transform applies to every slice and channel, so
            the z neighbours stay aligned. The anchors still come from the centre window,
            so the intensity scale is the inference scale. The whole stored array is
            normalised, then resampled into the TRAIN_SIDE output (GEOM_INTERP); output
            pixels outside the stored array read 0.0 before the network affine, the value of
            the zero pad. Cannot be combined with a non-zero shift_px.
        bc: None (inference) or (contrast, brightness) from `draw_bc`, applied after
            `gain` by `apply_bc`.

    All operations are float32 in a fixed order, so equal arguments give bit-identical
    output on the same machine. The tests rely on this to check train/serve equality.
    """
    codes = np.asarray(codes)
    if codes.ndim != 4 or codes.shape[-2:] != (STORE_SIDE, STORE_SIDE):
        raise ValueError(f"expected [K,C,{STORE_SIDE},{STORE_SIDE}] uint16, got {codes.shape}")
    if geometry is not None:
        if tuple(shift_px) != (0, 0):
            raise ValueError("geometry and shift_px are exclusive; put the shift in geometry")
        return _geometry_tensor(codes, quant_lo, quant_hi, rows, cols,
                                mm_per_px_row, mm_per_px_col, gain, geometry, bc)
    c = codes.shape[1] // 2

    dy = int(np.clip(shift_px[0], -MARGIN, MARGIN))
    dx = int(np.clip(shift_px[1], -MARGIN, MARGIN))
    oy, ox = MARGIN + dy, MARGIN + dx
    w = codes[:, :, oy:oy + TRAIN_SIDE, ox:ox + TRAIN_SIDE]

    # 4. inversion. One multiply, one add, fixed order.
    scale = np.float32((float(quant_hi) - float(quant_lo)) / CODE_MAX)
    v = w.astype(np.float32) * scale + np.float32(quant_lo)

    # 5. anchors over the K centre slices, pad excluded, integer code quantiles.
    valid = _anchor_region(codes[:, c], w[:, c], rows, cols, mm_per_px_row, mm_per_px_col, dy, dx)
    c_lo, c_hi = code_quantiles(valid, (ANCHOR_LO_PCT, ANCHOR_HI_PCT))
    lo_a = np.float32(c_lo) * scale + np.float32(quant_lo)
    hi_a = np.float32(c_hi) * scale + np.float32(quant_lo)
    hi_a = np.float32(max(float(hi_a), float(lo_a) + 1e-6))

    # 6. normalise. The upper clip is only a guard: on training data the window maximum
    #    stays below 2.75, so 3.0 only bounds a hot voxel in unseen data.
    x = (v - lo_a) / (hi_a - lo_a)
    np.clip(x, np.float32(CLIP_LO), np.float32(CLIP_HI), out=x)

    # 7. intensity augmentation (gain, then brightness/contrast); after the anchors, or the
    #    anchors cancel it
    if gain != 1.0:
        x *= np.float32(gain)
    x = apply_bc(x, bc)

    # 8. network affine
    x -= np.float32(NET_MEAN)
    x /= np.float32(NET_STD)
    return x


def _geometry_tensor(codes, quant_lo, quant_hi, rows, cols, mm_per_px_row, mm_per_px_col,
                     gain, geometry, bc=None):
    """context_to_tensor with a rigid transform. Steps 4-6 and 8 are the same expressions in
    the same order; step 3's fixed window is replaced by one warp per slice and channel."""
    K, C = codes.shape[:2]
    c = C // 2
    m = MARGIN

    # 5. anchors over the centre window of the centre channel, as on the inference path.
    scale = np.float32((float(quant_hi) - float(quant_lo)) / CODE_MAX)
    valid = _anchor_region(codes[:, c], codes[:, c, m:m + TRAIN_SIDE, m:m + TRAIN_SIDE],
                           rows, cols, mm_per_px_row, mm_per_px_col, 0, 0)
    c_lo, c_hi = code_quantiles(valid, (ANCHOR_LO_PCT, ANCHOR_HI_PCT))
    lo_a = np.float32(c_lo) * scale + np.float32(quant_lo)
    hi_a = np.float32(c_hi) * scale + np.float32(quant_lo)
    hi_a = np.float32(max(float(hi_a), float(lo_a) + 1e-6))

    # 4 and 6 over the whole stored array, so the transform can reach the margin.
    v = codes.astype(np.float32) * scale + np.float32(quant_lo)
    full = (v - lo_a) / (hi_a - lo_a)
    np.clip(full, np.float32(CLIP_LO), np.float32(CLIP_HI), out=full)

    # 3b. the warp. One matrix for the whole series.
    M = rigid_matrix(*geometry)
    flat = full.reshape(K * C, STORE_SIDE, STORE_SIDE)
    x = np.empty((K * C, TRAIN_SIDE, TRAIN_SIDE), np.float32)
    for i in range(K * C):
        cv2.warpAffine(flat[i], M, (TRAIN_SIDE, TRAIN_SIDE), dst=x[i],
                       flags=GEOM_INTERP | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    # Cubic interpolation overshoots at edges; the clip keeps step 6's bounds.
    np.clip(x, np.float32(CLIP_LO), np.float32(CLIP_HI), out=x)
    x = x.reshape(K, C, TRAIN_SIDE, TRAIN_SIDE)

    # 7. intensity augmentation, 8. network affine
    if gain != 1.0:
        x *= np.float32(gain)
    x = apply_bc(x, bc)
    x -= np.float32(NET_MEAN)
    x /= np.float32(NET_STD)
    return x


def bag_to_tensor(codes: np.ndarray,
                  quant_lo: float,
                  quant_hi: float,
                  rows: int,
                  cols: int,
                  mm_per_px_row: float,
                  mm_per_px_col: float,
                  shift_px=(0, 0),
                  gain: float = 1.0) -> np.ndarray:
    """uint16 codes [K, STORE_SIDE, STORE_SIDE] -> float32 input [K, TRAIN_SIDE, TRAIN_SIDE].

    The single-slice case (C=1) of `context_to_tensor`.
    """
    codes = np.asarray(codes)
    if codes.ndim != 3 or codes.shape[-2:] != (STORE_SIDE, STORE_SIDE):
        raise ValueError(f"expected [K,{STORE_SIDE},{STORE_SIDE}] uint16, got {codes.shape}")
    return context_to_tensor(codes[:, None], quant_lo, quant_hi, rows, cols,
                             mm_per_px_row, mm_per_px_col, shift_px, gain)[:, 0]


def train_path(part_memmap, offset, n_written, quant_lo, quant_hi,
               rows, cols, mm_per_px_row, mm_per_px_col,
               K, phase=0.5, mode="random", rng=None, shift_px=(0, 0), gain=1.0, ctx=0,
               geometry=None, bc=None):
    """Training read path: sample K slices of a cached series and build the input tensor.

    Reads only the sampled slices and their z neighbours from the memmap. Returns
    (x [K, 2*ctx+1, TRAIN_SIDE, TRAIN_SIDE], sel [K]). `geometry` and `bc` go to
    context_to_tensor unchanged.
    """
    n = int(n_written)
    sel = sample_slice_indices(n, K, phase, mode, rng)
    nbr = context_indices(sel, n, ctx)                       # [K, C]
    # One memmap read of the distinct slices in stored order, then a gather: neighbours of
    # consecutive sampled slices overlap, and a memmap fancy index must be sorted.
    uniq, inv = np.unique(nbr.ravel(), return_inverse=True)
    codes = np.asarray(part_memmap[int(offset) + uniq])[inv.reshape(nbr.shape)]
    x = context_to_tensor(codes, quant_lo, quant_hi, rows, cols,
                          mm_per_px_row, mm_per_px_col, shift_px, gain, geometry, bc)
    return x, sel
