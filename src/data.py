"""Load study bags from the cache and batch them: the training loop's only pixel source.

One example is one study: S series x K slices, padded to a dense tensor. The labels
belong to the study and the evidence lies in single slices, so this is multiple-instance
learning.

Usage:
    import data as D
    d = D.KneeData()
    batcher = D.Batcher(d, train_ids, img_budget=160, seed=0, train=True)
    for batch in batcher.epoch(0):
        ...

Notes:
  - S (from S_LADDER) and K (from K_LADDER) are drawn once per optimiser step, not per
    study, so every bag in a step has the same shape. K=8 is not on the ladder: 30-45%
    of its z gaps exceed 15 mm, so the model would learn to answer from bags that never
    loaded the evidence.
  - Loading uses a ThreadPoolExecutor, not DataLoader workers. Memmap reads and astype
    release the GIL, so threads are faster on this cache, and one in-process RNG makes
    an epoch reproducible from its seed on both macOS (spawn) and Linux (fork).
  - The cache index has no source Rows/Columns, which normalise.content_bounds needs to
    locate the zero pad. KneeData joins them from the series metadata CSV. At inference
    they come from the DICOM header.
"""

from __future__ import annotations

import glob
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import normalise as N

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The cache directory follows the pixel grid (preprocess.CACHE_NAME): data/cache at
# 0.45 mm/px, data/cache_0375 at 0.375 mm/px.
DEFAULT_CACHE = os.path.join(_REPO, "data", N.P.CACHE_NAME)
DEFAULT_GEOM = os.path.join(_REPO, "kaggle", "kaggle_push_harvest", "series_metadata.csv")

# (plane, fat suppression) cells, most common first: the share of studies that hold each
# cell falls from 99.98% (Axial|1) to 19.45% (Axial|0). choose_series takes cells
# round-robin in this order, so a 2-series bag gets the two most common views.
SLOT_ORDER = [("Axial", 1), ("Sagittal", 0), ("Coronal", 1),
              ("Sagittal", 1), ("Coronal", 0), ("Axial", 0)]

PLANE_ID = {"Sagittal": 0, "Coronal": 1, "Axial": 2}      # 3 used, embedding sized 4
N_PLANE, N_FAT = 4, 3                                     # last id of each is "absent"

S_LADDER = (2, 3, 4, 5)
K_LADDER = (12, 16, 24, 32)

# Laterality precedence thresholds, in mm of |centre_x| from the patient midline.
BILATERAL_SPREAD_MM = 100.0
STRONG_GEOM_MM = 40.0
WEAK_GEOM_MM = 20.0


def choose_series(rows: pd.DataFrame, S: int) -> list:
    """Which S series represent this study, as index labels of `rows`.

    Deterministic and metadata-only (no DICOM reads). Round-robin over (Anatomical_Plane x
    Fat_Suppression) cells in SLOT_ORDER; inside a cell, n_slices descending, then
    series_uid ascending. Truncated at S.

    Train and inference use the same rule, so a bag with smaller S is a prefix of the
    bag with larger S, and training sees the series that inference uses. A random draw
    in training would pick different series for the ~1/3 of studies with more than 5.
    """
    buckets = {}
    for cell, grp in rows.groupby(["anatomical_plane", "fat_suppression"], sort=False):
        key = (str(cell[0]), int(cell[1]))
        buckets[key] = grp.sort_values(["n_written", "series_uid"],
                                       ascending=[False, True]).index.tolist()

    picked, depth = [], 0
    while len(picked) < S:
        took = False
        for cell in SLOT_ORDER:
            b = buckets.get(cell)
            if b and depth < len(b):
                picked.append(b[depth]); took = True
                if len(picked) == S:
                    return picked
        # Cells named in SLOT_ORDER are exhausted at this depth; sweep any cell not named
        # there (an unexpected plane string at inference) before giving up.
        for cell, b in buckets.items():
            if cell not in SLOT_ORDER and depth < len(b):
                picked.append(b[depth]); took = True
                if len(picked) == S:
                    return picked
        if not took:
            break
        depth += 1
    return picked


def study_side(rows: pd.DataFrame) -> str:
    """One laterality decision per study ("L", "R" or "native"), applied to all its series.

    preprocess.canonicalise flips right knees per series. A study whose series disagree
    would then hold two mirrored conventions in one bag, and Medial/Lateral Meniscus and
    Medial/Lateral OA are a left-right distinction in image space.

    Precedence, the same at train and inference:
      1. centre_x spread > 100 mm -> bilateral study, "native". canonicalise already put
         both knees in one convention, and the labels cover both knees.
      2. unanimous geometry at |centre_x| >= 40 mm -> that side
      3. unanimous non-geometry source -> that side. This is derive_side's
         SeriesDescription match (derive_side never reads the DICOM Laterality tag). An
         explicit "LEFT KNEE" outranks a 20-40 mm offset.
      4. unanimous geometry at |centre_x| >= 20 mm -> that side
      5. otherwise "native": leave each series as the cache stored it
    """
    cx = pd.to_numeric(rows.centre_x_mm, errors="coerce")
    if cx.notna().any() and float(cx.max() - cx.min()) > BILATERAL_SPREAD_MM:
        return "native"

    for thresh in (STRONG_GEOM_MM, None, WEAK_GEOM_MM):
        if thresh is None:
            sub = rows[rows.side_source.astype(str) != "geometry"]
        else:
            sub = rows[cx.abs() >= thresh]
        sides = set(sub.side.astype(str)) - {"unknown", "nan"}
        if len(sides) == 1:
            return sides.pop()
    return "native"


class KneeData:
    """Cache index, labels and memmaps. Built once and shared by all loader threads.

    Memmaps open lazily and are cached per (shard, part); opening one per study would
    rebuild the page table for every study.
    """

    def __init__(self, cache_dir=DEFAULT_CACHE, geom_csv=DEFAULT_GEOM,
                 labels_csv=None, mask_csv=None, split="train_series"):
        d = os.path.join(_REPO, "data")
        idx = pd.concat([pd.read_csv(f) for f in
                         sorted(glob.glob(os.path.join(cache_dir, "index_s*.csv")))],
                        ignore_index=True)
        idx = idx[idx.split == split].copy()

        geom = pd.read_csv(geom_csv, low_memory=False)[["SeriesInstanceUID", "Rows", "Columns"]]
        idx = idx.merge(geom, left_on="series_uid", right_on="SeriesInstanceUID", how="left")
        missing = int(idx.Rows.isna().sum())
        if missing:
            raise RuntimeError(f"{missing} series have no source Rows/Columns; "
                               f"normalise.content_bounds cannot locate the zero pad")

        self.cache_dir = cache_dir
        self.idx = idx.reset_index(drop=True)
        self.by_study = {s: g for s, g in self.idx.groupby("study", sort=False)}
        self._side = {s: study_side(g) for s, g in self.by_study.items()}
        self._mm = {}

        lab = pd.read_csv(labels_csv or os.path.join(d, "labels_v1.csv")
                          ).set_index("StudyInstanceUID")
        self.findings = list(lab.columns)
        self.labels = lab
        msk = pd.read_csv(mask_csv or os.path.join(d, "labels_v1_unk_mask.csv")
                          ).set_index("StudyInstanceUID")
        self.mask = msk.reindex(columns=self.findings).astype(bool)
        self.studies = [s for s in lab.index if s in self.by_study]

    def _part(self, shard, part):
        key = (int(shard), int(part))
        if key not in self._mm:
            self._mm[key] = np.load(
                os.path.join(self.cache_dir, f"cache_s{key[0]:02d}_p{key[1]:03d}.npy"),
                mmap_mode="r")
        return self._mm[key]

    def load_study(self, study, S, K, mode="random", rng=None, augment=True, ctx=0, geom=None,
                   geom_p=1.0, gain=None, bc=None):
        """One study -> (imgs, plane_id, fat_id, tfrac, y, w, n_series).

        imgs is float32 [n, 2*ctx+1, TRAIN_SIDE, TRAIN_SIDE]; plane_id, fat_id and tfrac are
        [n]; y and w are [n_findings]. n is n_series * K, which is below S*K when the study
        has fewer than S series; the caller pads to S*K and masks the padding out of the
        attention.

        Args:
            ctx: z neighbours on each side, stacked as input channels around every sampled
                slice (normalise.context_indices); 0 gives a single-slice input.
            geom: None or (max_shift_px, max_scale, max_rot_deg) for rigid geometry
                augmentation, used only when `augment` is on. One transform per series,
                applied to all its slices and channels. The draws come from a child
                generator spawned from `rng` (spawn does not change the parent's draws), so
                slice draws, gains and phases match the same study without geometry.
            geom_p: probability that a series gets a rigid transform. At 1.0 every series
                gets one and no extra number is drawn.
            gain: (lo, hi) range of the multiplicative gain; None uses
                (normalise.GAIN_LO, normalise.GAIN_HI).
            bc: None or (limit, p). With probability p per series, a (contrast, brightness)
                pair from normalise.draw_bc(limit). The draws come from a second spawned
                generator, so they do not change the slice, gain, phase or geometry draws.
        """
        rng = rng if rng is not None else np.random.default_rng()
        rows = self.by_study[study]
        picked = choose_series(rows, S)
        side = self._side[study]
        geo_rng = rng.spawn(1)[0] if (augment and geom is not None) else None
        bc_rng = rng.spawn(1)[0] if (augment and bc is not None) else None
        g_lo, g_hi = gain if gain is not None else (N.GAIN_LO, N.GAIN_HI)

        imgs, plane_id, fat_id, tfrac = [], [], [], []
        for ridx in picked:
            r = self.idx.loc[ridx]
            g = float(rng.uniform(g_lo, g_hi)) if augment else 1.0
            phase = float(rng.uniform(0.0, 1.0)) if augment else 0.5
            geometry = None
            if geo_rng is not None and (geom_p >= 1.0 or geo_rng.random() < geom_p):
                geometry = N.draw_rigid(geo_rng, *geom)
            bc_s = N.draw_bc(bc_rng, bc[0]) if bc_rng is not None and bc_rng.random() < bc[1] else None
            x, sel = N.train_path(
                self._part(r.shard, r.part), r.offset, r.n_written,
                r.quant_lo, r.quant_hi, int(r.Rows), int(r.Columns),
                float(r.src_mm_per_px_row), float(r.src_mm_per_px_col),
                K=K, phase=phase, mode=mode, rng=rng, gain=g, ctx=ctx,
                geometry=geometry, bc=bc_s)

            # Re-orient to the study decision. The flip is its own inverse, so it also
            # undoes a per-series flip the cache made on a different decision.
            if side != "native" and (str(r.side) == "R") != (side == "R"):
                p = str(r.plane).strip().lower()
                if p == "sagittal":
                    # medial/lateral is the slice axis. Reverse the bag and the context
                    # channels, so channel 0 stays "the previous slice in bag order".
                    x = x[::-1, ::-1].copy()
                elif p in ("coronal", "axial"):
                    x = x[..., ::-1].copy()            # medial/lateral is in-plane

            k = x.shape[0]
            imgs.append(x)
            plane_id.append(np.full(k, PLANE_ID.get(str(r.anatomical_plane), N_PLANE - 1),
                                    dtype=np.int64))
            fat_id.append(np.full(k, int(r.fat_suppression), dtype=np.int64))
            # t is the position within this series, in [0, 1): one ramp per series, so the
            # aggregator sees within-series order with no cross-series scale. It is never
            # physical z in mm, because slice spacing and extent identify the scanner and
            # so give the model a site shortcut.
            tfrac.append(((np.arange(k, dtype=np.float32) + 0.5) / max(k, 1)))

        y = self.labels.loc[study].values.astype(np.float32)
        # Per-finding weight 1 - mask * (1 - W_SILENT). With W_SILENT = 1.0, cells the
        # report is silent on keep full weight (see losses.py).
        w = 1.0 - self.mask.loc[study].values.astype(np.float32) * 0.0   # W_SILENT = 1.0
        return (np.concatenate(imgs), np.concatenate(plane_id),
                np.concatenate(fat_id), np.concatenate(tfrac), y, w, len(picked))


def _sincos(t, n_freq=8):
    """16-dim positional code for t in [0,1). Fixed basis, no learned frequency."""
    t = t[:, None].astype(np.float32)
    f = (2.0 ** np.arange(n_freq, dtype=np.float32)) * np.pi
    return np.concatenate([np.sin(t * f), np.cos(t * f)], axis=1)


class Batcher:
    """Studies -> micro-batches, with (S, K) drawn once per optimiser step and threads
    building batches ahead.

    `img_budget` caps images per micro-batch. A study is never split across micro-batches:
    the aggregator's softmax normalises over all of a study's tokens, so half a study
    would be scored on a different scale.
    """

    def __init__(self, data: KneeData, studies, img_budget=160, seed=0,
                 train=True, S=None, K=None, mode="random", workers=8, prefetch=8,
                 augment=None, shuffle=None, accum_images=None, ctx=0, s_ladder=None,
                 geom=None, geom_p=1.0, gain=None, bc=None):
        self.d, self.studies = data, list(studies)
        self.img_budget, self.train, self.ctx = img_budget, train, int(ctx)
        # Augmentation settings, passed to KneeData.load_study: geom is (max_shift_px,
        # max_scale, max_rot_deg) or None; geom_p, gain and bc as in load_study. They act only
        # where `augment` is on, so validation and the overfit check never see them.
        self.geom = tuple(float(g) for g in geom) if geom is not None else None
        self.geom_p, self.gain, self.bc = geom_p, gain, bc
        # S values a training step draws from (default S_LADDER). An S=2 bag almost never
        # holds a coronal series, while MCL and both OA labels are still supervised;
        # (3, 4, 5) removes that value. Inference always uses S=5.
        self.s_ladder = tuple(int(s) for s in (s_ladder or S_LADDER))
        # One accumulation window is one optimiser step, so (S, K) is drawn once per window
        # and all its micro-batches share them; steps.csv records one (S, K) per step.
        self.accum_images = accum_images or img_budget
        # `augment` and `shuffle` default to `train` but can be set apart: the overfit check
        # needs gradients on and all input randomness off. Otherwise a loss that does not
        # fall looks the same as gradients that do not reach the encoder.
        self.augment = train if augment is None else augment
        self.shuffle = train if shuffle is None else shuffle
        # With augmentation off, each epoch must see the same bags. `random` cannot do that
        # (epoch() reseeds from [seed, epoch_idx], so each epoch draws a different subset);
        # `grid` at the fixed phase 0.5 can.
        self.mode = mode if self.augment else "grid"
        self.fixed_S, self.fixed_K = S, K
        self.seed, self.workers, self.prefetch = seed, workers, prefetch

    def _draw(self, rng):
        S = self.fixed_S or (int(rng.choice(self.s_ladder)) if self.train else 5)
        K = self.fixed_K or (int(rng.choice(K_LADDER)) if self.train else 16)
        return S, K

    def epoch(self, epoch_idx=0):
        """Yield the epoch's micro-batch dicts in order (layout: see assemble_bag).

        Each dict also holds `studies` and `last_of_step`, which is True on the last
        micro-batch of an optimiser step. Seeded from (seed, epoch_idx), so a rerun of an
        epoch draws the same bags.
        """
        rng = np.random.default_rng([self.seed, epoch_idx])
        order = list(self.studies)
        if self.shuffle:
            rng.shuffle(order)

        pool = ThreadPoolExecutor(max_workers=self.workers)
        try:
            # Plan the epoch first, so (S,K) is fixed per accumulation window and the
            # last micro-batch of each window is flagged for the optimiser step.
            plan, i = [], 0
            while i < len(order):
                S, K = self._draw(rng)
                per = max(1, self.img_budget // (S * K))
                window, n_img = [], 0
                while i < len(order) and n_img < self.accum_images:
                    chunk = order[i:i + per]; i += len(chunk)
                    window.append((chunk, rng.integers(0, 2**63 - 1, size=len(chunk))))
                    n_img += len(chunk) * S * K
                for j, (chunk, seeds) in enumerate(window):
                    plan.append((chunk, S, K, seeds, j == len(window) - 1))

            pending, j = [], 0
            while j < len(plan) or pending:
                while len(pending) < self.prefetch and j < len(plan):
                    c, S, K, sd, last = plan[j]; j += 1
                    pending.append((pool.submit(self._build, c, S, K, sd), last))
                fut, last = pending.pop(0)
                out = fut.result(); out["last_of_step"] = last
                yield out
        finally:
            pool.shutdown(wait=False)

    def _build(self, chunk, S, K, seeds):
        out = [self.d.load_study(s, S, K, self.mode, np.random.default_rng(int(sd)),
                                 self.augment, ctx=self.ctx, geom=self.geom,
                                 geom_p=self.geom_p, gain=self.gain, bc=self.bc)
               for s, sd in zip(chunk, seeds)]
        b = assemble_bag(out, S, K, len(self.d.findings))
        b["studies"] = list(chunk)
        return b


def assemble_bag(out, S, K, n_findings):
    """Studies -> one padded micro-batch dict.

    `out` is a list of load_study() tuples (imgs [n, C, TRAIN_SIDE, TRAIN_SIDE], plane_id [n],
    fat_id [n], tfrac [n], y [12], w [12], n_series), with the same C = 2*ctx+1 for every
    study. Each study gets S*K image slots; `valid` marks the filled ones.

    This is the only definition of the padded layout. src/infer.py calls it too, so a
    layout change reaches training and inference together.
    """
    B, W = len(out), S * K
    C = int(out[0][0].shape[1])
    imgs = np.zeros((B, W, C, N.TRAIN_SIDE, N.TRAIN_SIDE), np.float32)
    valid = np.zeros((B, W), bool)
    plane = np.full((B, W), N_PLANE - 1, np.int64)
    fat = np.full((B, W), N_FAT - 1, np.int64)
    tfr = np.zeros((B, W), np.float32)
    y = np.zeros((B, n_findings), np.float32)
    w = np.zeros_like(y)
    for b, (x, p, f, t, yy, ww, _ns) in enumerate(out):
        k = x.shape[0]
        imgs[b, :k] = x; valid[b, :k] = True
        plane[b, :k] = p; fat[b, :k] = f; tfr[b, :k] = t
        y[b], w[b] = yy, ww
    return {"imgs": imgs.reshape(B * W, C, N.TRAIN_SIDE, N.TRAIN_SIDE),
            "valid": valid.reshape(B * W), "plane": plane.reshape(B * W),
            "fat": fat.reshape(B * W), "tcode": _sincos(tfr.reshape(B * W)),
            "study_of_img": np.repeat(np.arange(B), W), "y": y, "w": w,
            "tfrac": tfr.reshape(B * W), "B": B, "S": S, "K": K}
