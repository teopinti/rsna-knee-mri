#!/usr/bin/env python
"""Repack the shard plan for another cache grid: same series, same order, new shard/part/offset.

Usage:
    KNEE_MM_PER_PX=0.375 python scripts/make_shard_plan.py \\
        --out kaggle/kaggle_push_contract_0375/shard_plan.csv

A finer grid makes every slice larger (448 x 448 px at 0.375 mm against 374 x 374 at 0.45),
so the plan is repacked to keep the two size limits of the 0.45 mm build:
  shard  <= 17.6 GB   Kaggle keeps about 20 GB of output per kernel.
  part   <= 2.0 GB    the Kaggle CLI holds a whole file in memory while it downloads it.
A series is never split across parts, because the loader addresses it as (shard, part, offset).
The old order interleaves studies, so every shard keeps a similar mix.
"""
import argparse
import os
import sys

import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "src"))
import preprocess as P  # noqa: E402

SRC = os.path.join(_REPO, "kaggle", "kaggle_push_contract", "shard_plan.csv")


def repack(plan: pd.DataFrame, slice_bytes: int, shard_bytes: float, part_bytes: float) -> pd.DataFrame:
    part_cap = int(part_bytes // slice_bytes)
    shard_cap = int(shard_bytes // slice_bytes)
    p = plan.sort_values(["shard", "part", "offset"]).reset_index(drop=True).copy()
    shard = part = offset = shard_offset = 0
    rows = []
    for n in p.n_slices.astype(int):
        if n > part_cap:
            raise ValueError(f"a series of {n} slices is larger than one part ({part_cap})")
        if offset + n > part_cap:                      # close the part
            part, offset = part + 1, 0
        if shard_offset + n > shard_cap:               # close the shard
            shard, part, offset, shard_offset = shard + 1, 0, 0, 0
        rows.append((shard, part, offset, shard_offset))
        offset += n
        shard_offset += n
    p[["shard", "part", "offset", "shard_offset"]] = pd.DataFrame(rows, index=p.index)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-gb", type=float, default=17.6)
    ap.add_argument("--part-gb", type=float, default=2.0)
    a = ap.parse_args()

    old = pd.read_csv(a.src)
    slice_bytes = P.STORE_SIDE * P.STORE_SIDE * 2
    new = repack(old, slice_bytes, a.shard_gb * 1e9, a.part_gb * 1e9)

    assert len(new) == len(old) and set(new.SeriesInstanceUID) == set(old.SeriesInstanceUID)
    assert int(new.n_slices.sum()) == int(old.n_slices.sum())
    for (s, pt), g in new.groupby(["shard", "part"]):
        g = g.sort_values("offset")
        want = g.n_slices.cumsum().shift(fill_value=0).values
        assert (g.offset.values == want).all(), f"s{s} p{pt}: offsets do not tile"

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    new.to_csv(a.out, index=False)
    per_shard = new.groupby("shard").n_slices.sum() * slice_bytes / 1e9
    per_part = new.groupby(["shard", "part"]).n_slices.sum() * slice_bytes / 1e9
    print(f"geometry {P.geometry()}")
    print(f"{len(new):,} series, {int(new.n_slices.sum()):,} slices, "
          f"{new.n_slices.sum() * slice_bytes / 1e9:.1f} GB")
    print(f"{new.shard.nunique()} shards (max {per_shard.max():.2f} GB), {len(per_part)} parts "
          f"(max {per_part.max():.2f} GB) -> {a.out}")


if __name__ == "__main__":
    main()
