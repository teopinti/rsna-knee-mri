"""Build the uint16 slice cache on Kaggle: one kernel per shard, at most --max-inflight at a time.

Usage:
    python scripts/build_cache.py 2 12
    python scripts/build_cache.py 2 12 --max-inflight 5
    python scripts/build_cache.py 7 12 --no-pull      # build only
    KNEE_MM_PER_PX=0.375 python scripts/build_cache.py 0 18 --no-pull

Kaggle limits concurrent notebook sessions (5 on this account) and rejects a push above
the limit instead of queueing it. A shard whose push is refused stays in the to-do list
and is pushed again at the next poll. A pushed shard whose kernel status later shows an
error, a cancel or no kernel is reported as failed. Finished shards are downloaded with
scripts/pull_cache.py one at a time, because parallel 18 GB transfers saturate the link
and fail with IncompleteRead. The downloads run on a background thread, so they never
delay the next push.

KNEE_MM_PER_PX (src/preprocess.py) selects the geometry. At 0.45 the kernels, the notebook
folder and the contract dataset keep their original names. Any other geometry uses its own
names (for example rsna-knee-cache-375-s00), so its build never overwrites the 0.45 cache.
"""
import argparse, json, os, queue, re, subprocess, sys, threading, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import preprocess as P  # noqa: E402

_TAG = "" if P.MM_PER_PX == 0.45 else f"{int(round(P.MM_PER_PX * 1000)):d}"[:3]   # 0.375 -> "375"
DIR = os.path.join(REPO, "kaggle", "kaggle_push_cache" + (f"_0{_TAG}" if _TAG else ""))
NB = os.path.join(DIR, "kaggle_build_cache.ipynb")
CONTRACT = "teopinti/rsna-knee-preprocess-" + (f"0{_TAG}" if _TAG else "contract")

# Kaggle derives the kernel slug from the title ("RSNA Knee Cache 375 s00" ->
# rsna-knee-cache-375-s00), so the id must match the title, or status() polls a slug that
# does not exist.
def slug(s):  return f"teopinti/rsna-knee-cache{"-" + _TAG if _TAG else ""}-s{s:02d}"

def run(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True,
                          text=True, **kw)

def status(s):
    r = run(["kaggle", "kernels", "status", slug(s)])
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"KernelWorkerStatus\.(\w+)", out)
    if m:
        return m.group(1)
    if "404" in out or "Not Found" in out:
        return "ABSENT"
    return "UNKNOWN"

def push(s):
    "Set SHARD in the notebook, write the kernel metadata and push. Returns (ok, message)."
    nb = json.load(open(NB))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            if src.lstrip().startswith("SHARD ="):
                c["source"] = re.sub(r"^SHARD = \d+", f"SHARD = {s}", src, count=1,
                                     flags=re.M).splitlines(keepends=True)
    json.dump(nb, open(NB, "w"), indent=1)
    json.dump({
        "id": slug(s), "title": f"RSNA Knee Cache{' ' + _TAG if _TAG else ''} s{s:02d}",
        "code_file": "kaggle_build_cache.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": [CONTRACT],
        "competition_sources": ["rsna-knee-abnormality-detection"],
        "kernel_sources": [], "model_sources": [],
    }, open(os.path.join(DIR, "kernel-metadata.json"), "w"), indent=2)

    r = run(["kaggle", "kernels", "push", "-p", DIR])
    out = ((r.stdout or "") + (r.stderr or "")).strip()
    ok = r.returncode == 0 and "successfully pushed" in out.lower()
    return ok, out.replace("\n", " ")[:200]

def pull(s):
    r = run([sys.executable, os.path.join(REPO, "src", "pull_cache.py"), str(s)])
    return r.returncode == 0, ((r.stdout or "") + (r.stderr or "")).strip()[-400:]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first", type=int); ap.add_argument("last", type=int)
    ap.add_argument("--max-inflight", type=int, default=5)
    ap.add_argument("--poll", type=int, default=45)
    ap.add_argument("--no-pull", action="store_true")
    a = ap.parse_args()

    todo = list(range(a.first, a.last + 1))
    inflight, failed, built = {}, [], []
    pullq, pulled, pull_failed = queue.Queue(), [], []

    def puller():
        while True:
            s = pullq.get()
            if s is None:
                pullq.task_done(); return
            print(f"    [pull] shard {s} starting", flush=True)
            ok, msg = pull(s)
            (pulled if ok else pull_failed).append(s)
            print(f"    [pull] shard {s} {'OK' if ok else 'FAILED: ' + msg}", flush=True)
            pullq.task_done()

    t = threading.Thread(target=puller, daemon=True)
    if not a.no_pull:
        t.start()

    # Adopt anything already running so a re-run does not double-push.
    for s in list(todo):
        st = status(s)
        if st in ("RUNNING", "QUEUED"):
            inflight[s] = st; todo.remove(s)
            print(f"  adopted shard {s} ({st})")
        elif st == "COMPLETE":
            todo.remove(s); built.append(s)
            print(f"  shard {s} already COMPLETE")
            if not a.no_pull: pullq.put(s)

    while todo or inflight:
        for s in list(inflight):
            st = status(s)
            if st == "COMPLETE":
                del inflight[s]; built.append(s)
                print(f"  shard {s} COMPLETE", flush=True)
                if not a.no_pull: pullq.put(s)
            elif st in ("ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED", "ABSENT"):
                del inflight[s]; failed.append(s)
                print(f"  shard {s} FAILED ({st})", flush=True)
            else:
                inflight[s] = st

        while todo and len(inflight) < a.max_inflight:
            s = todo[0]
            ok, msg = push(s)
            if ok:
                todo.pop(0); inflight[s] = "PUSHED"
                print(f"  pushed shard {s}  [{len(inflight)}/{a.max_inflight} in flight]", flush=True)
                time.sleep(3)          # let Kaggle register the session before the next push
            else:
                # Usually the concurrency limit. Keep the shard in todo and retry at the next poll.
                print(f"  push shard {s} refused, will retry: {msg}", flush=True)
                break

        if todo or inflight:
            print(f"  inflight={sorted(inflight)} todo={todo} built={sorted(built)}", flush=True)
            time.sleep(a.poll)

    if not a.no_pull:
        pullq.join(); pullq.put(None)
        print("\nwaiting for the last download...")
        t.join(timeout=3600)

    print(f"\nbuilt   : {sorted(built)}")
    print(f"pulled  : {sorted(pulled)}")
    if pull_failed: print(f"PULL FAILED: {sorted(pull_failed)}  -> scripts/pull_cache.py <s>")
    if failed:      print(f"BUILD FAILED: {sorted(failed)}")
    return 1 if (failed or pull_failed) else 0

if __name__ == "__main__":
    sys.exit(main())
