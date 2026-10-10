#!/usr/bin/env python
"""Check a pulled cache against the shard kernels' summaries, without reading pixel data.

Usage:
    python scripts/verify_cache.py [--cache data/cache] [--md5 FILE ...]
    KNEE_MM_PER_PX=0.375 python scripts/verify_cache.py --shards 19

KNEE_MM_PER_PX (src/preprocess.py) sets the default cache directory and shard count, and
the expected slice side: 13 shards of 374 px slices in data/cache at 0.45 mm/px, 19 shards
of 448 px slices in data/cache_0375 at 0.375 mm/px.

Checks:
1. Every shard has its index file and its summary. A summary that records a geometry must
   record the geometry of this process.
2. Every part named in a summary exists with exactly the recorded byte count.
3. Every part opens as a .npy memmap with slices of the geometry's side, and the index rows
   fit inside it (offset + n_written).
4. --md5 hashes the named parts, to compare them with the same parts on another machine.

Exits 0 only when checks 1-3 pass and every cache part on disk is named by a summary.
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "src"))
import preprocess as P  # noqa: E402


def md5(path, chunk=64 << 20):
    """MD5 hex digest of a file, read in 64 MB chunks."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(_REPO, "data", P.CACHE_NAME))
    ap.add_argument("--shards", type=int, default=13 if P.MM_PER_PX == 0.45 else 19)
    ap.add_argument("--md5", nargs="*", default=[], help="part file names to hash")
    args = ap.parse_args()

    bad = []
    n_parts = n_bytes = 0
    for s in range(args.shards):
        summ = os.path.join(args.cache, f"shard_s{s:02d}_summary.json")
        idx_p = os.path.join(args.cache, f"index_s{s:02d}.csv")
        if not os.path.exists(summ) or not os.path.exists(idx_p):
            bad.append(f"s{s:02d}: summary or index missing")
            continue
        summary = json.load(open(summ))
        if "geometry" in summary and float(summary["geometry"]["mm_per_px"]) != P.MM_PER_PX:
            bad.append(f"s{s:02d}: built at {summary['geometry']['mm_per_px']} mm/px, this process is {P.MM_PER_PX}")
        parts = summary["part_bytes"]
        idx = pd.read_csv(idx_p, usecols=["part", "offset", "n_written"])
        for name, want in parts.items():
            p = os.path.join(args.cache, name)
            if not os.path.exists(p):
                bad.append(f"{name}: missing")
                continue
            got = os.path.getsize(p)
            if got != want:
                bad.append(f"{name}: {got} bytes, summary says {want}")
                continue
            arr = np.load(p, mmap_mode="r")
            if arr.shape[1:] != (P.STORE_SIDE, P.STORE_SIDE):
                bad.append(f"{name}: slices are {arr.shape[1:]}, geometry says {P.STORE_SIDE} px")
            part = int(name[-7:-4])
            rows = idx[idx.part == part]
            end = int((rows.offset + rows.n_written).max()) if len(rows) else 0
            if end > arr.shape[0]:
                bad.append(f"{name}: index reaches slice {end}, array has {arr.shape[0]}")
            n_parts += 1
            n_bytes += got
        print(f"s{s:02d}: {len(parts)} parts checked")

    stray = sorted(set(os.path.basename(p) for p in glob.glob(os.path.join(args.cache, "cache_s*_p*.npy")))
                   - {n for s in range(args.shards) if os.path.exists(os.path.join(args.cache, f"shard_s{s:02d}_summary.json"))
                      for n in json.load(open(os.path.join(args.cache, f"shard_s{s:02d}_summary.json")))["part_bytes"]})
    if stray:
        bad.append(f"parts not named by any summary: {stray}")

    print(f"\n{n_parts} parts, {n_bytes / 1e9:.1f} GB checked")
    for name in args.md5:
        print(f"md5 {md5(os.path.join(args.cache, name))}  {name}")
    if bad:
        print("\nFAILED:")
        for b in bad:
            print("  " + b)
        sys.exit(1)
    print("cache OK")


if __name__ == "__main__":
    main()
