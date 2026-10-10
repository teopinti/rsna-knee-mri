"""Download cache shards from Kaggle one file at a time, skipping files already complete.

Usage:
    python scripts/pull_cache.py 2,3,5,7-12
    python scripts/pull_cache.py all
    python scripts/pull_cache.py 2 --dry-run

`kaggle kernels output` does one GET that cannot resume and keeps nothing on failure, so
each shard is written as ~2 GB parts and fetched file by file. Each file is checked
against the minimum byte count implied by shard_plan.csv; a short file is deleted and
fetched again, up to RETRIES times.

Shards 0 and 1 come from the original shared kernel (OLD_SLUG). Shard 0 may be one file
instead of parts, and its index is Parquet instead of CSV.
"""
import argparse, os, subprocess, sys
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(REPO, "data", "cache")
PLAN = os.path.join(REPO, "kaggle", "kaggle_push_contract", "shard_plan.csv")
BPS = 374 * 374 * 2
OLD_SLUG = "teopinti/rsna-knee-build-cache"      # shards 0 and 1
RETRIES = 5

def slug_for(shard):
    return OLD_SLUG if shard in (0, 1) else f"teopinti/rsna-knee-cache-s{shard:02d}"

def parse_spec(spec, all_shards):
    if spec.strip().lower() == "all":
        return list(all_shards)
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return sorted(set(out))

def expected(plan, shard):
    "Return [(filename, minimum_bytes)] for one shard; 0 means any non-empty file."
    g = plan[plan.shard == shard]
    files = []
    if shard == 0 and not os.path.exists(os.path.join(DEST, "cache_s00_p000.npy")):
        # built as a single file, before the cache was split into parts
        files.append((f"cache_s00.npy", int(g.n_slices.sum()) * BPS))
    else:
        for p, gp in g.groupby("part"):
            files.append((f"cache_s{shard:02d}_p{int(p):03d}.npy",
                          int(gp.n_slices.sum()) * BPS))
    # Shard 0 was built before the index switched from Parquet to CSV.
    files.append((f"index_s{shard:02d}.parquet" if shard == 0
                  else f"index_s{shard:02d}.csv", 0))
    files.append((f"shard_s{shard:02d}_summary.json", 0))
    return files

def have(name):
    p = os.path.join(DEST, name)
    return os.path.getsize(p) if os.path.exists(p) else 0

def fetch(slug, name):
    subprocess.run(["kaggle", "kernels", "output", slug, "-p", DEST,
                    "--file-pattern", f"^{name}$"],
                   capture_output=True, text=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", help="e.g. 2,3,5,7-12  or  all")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    os.makedirs(DEST, exist_ok=True)
    plan = pd.read_csv(PLAN)
    shards = parse_spec(a.spec, sorted(plan.shard.unique()))
    print(f"shards: {shards}\n")

    todo, skip_bytes, need_bytes = [], 0, 0
    for s in shards:
        for name, minb in expected(plan, s):
            h = have(name)
            if h >= minb and h > 0:
                skip_bytes += h
            else:
                todo.append((s, name, minb)); need_bytes += minb
    print(f"already complete: {skip_bytes/1e9:7.2f} GB")
    print(f"to download     : {need_bytes/1e9:7.2f} GB in {len(todo)} files\n")
    if a.dry_run or not todo:
        for s, n, m in todo:
            print(f"  would fetch shard {s:2d}  {n}  ({m/1e9:.2f} GB)")
        return 0

    failed = []
    for i, (s, name, minb) in enumerate(todo, 1):
        slug = slug_for(s)
        for attempt in range(1, RETRIES + 1):
            h = have(name)
            if h >= minb and h > 0:
                break
            if attempt > 1:
                print(f"      retry {attempt}: had {h/1e9:.2f} GB, want {minb/1e9:.2f} GB")
            p = os.path.join(DEST, name)
            if os.path.exists(p):
                os.remove(p)               # a short file is worse than none
            fetch(slug, name)
        h = have(name)
        ok = h >= minb and h > 0
        if not ok:
            failed.append(name)
        print(f"  [{i:3d}/{len(todo)}] shard {s:2d} {name:28s} "
              f"{h/1e9:6.2f} GB {'ok' if ok else 'FAILED'}", flush=True)

    print(f"\ndone. failed: {failed if failed else 'none'}")
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
