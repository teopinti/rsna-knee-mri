#!/usr/bin/env python
"""Generate the Kaggle submission notebook: internet off, stripped weights, src/infer.py.

Usage:
    python scripts/make_submit_notebook.py          # writes kaggle/kaggle_push_submit/
    python scripts/make_submit_notebook.py --mm-per-px 0.375    # models trained at 0.375 mm/px
    cd kaggle/kaggle_push_submit && kaggle kernels push -p .

The notebook mounts the competition test data (test.csv, test_series.csv, test_series/),
an offline codec wheels dataset (pydicom cannot decode a compressed transfer syntax
without them) and a weights dataset (weights_*.pt from scripts/strip_checkpoint.py, each
with its manifest). It mounts no training data. infer.py and the five src modules it
imports are embedded verbatim.

The notebook always writes a valid submission.csv. It writes the training prior first; if
inference raises (EnvironmentFault, out of memory, a bug), it prints the traceback and
every study keeps the prior. A file of priors scores ~0.5 macro AUC; a missing file
scores 0. The run tally and read fraction are printed, so a degraded run shows in the log.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(REPO, "kaggle", "kaggle_push_submit")
SLUG = "teopinti/rsna-knee-submit"          # Kaggle derives the slug from TITLE; keep them in step
TITLE = "RSNA Knee Submit"
COMPETITION = "rsna-knee-abnormality-detection"
WHEELS = "teopinti/rsna-knee-offline-wheels"
WEIGHTS = "teopinti/rsna-knee-weights"

SRC = ["preprocess.py", "normalise.py", "data.py", "model.py", "scoring.py", "infer.py"]

ap = argparse.ArgumentParser()
ap.add_argument("--S", type=int, default=5)
ap.add_argument("--K", type=int, default=32,
                help="slices per series (see the --K note in src/infer.py)")
ap.add_argument("--mode", default="grid")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--weights-dataset", default=WEIGHTS,
                help="Kaggle dataset holding the *_e*.pt files; every one found is averaged")
ap.add_argument("--cpu", action="store_true",
                help="build a separate CPU-only kernel (-cpu slug, own directory, enable_gpu false). "
                     "The commit run uses no GPU quota, and the scoring rerun uses the same CPU "
                     "machine")
ap.add_argument("--skip-commit-inference", action="store_true",
                help="predict only in Kaggle's scoring rerun (KAGGLE_IS_COMPETITION_RERUN set, or more than the "
                     "3 visible studies); the commit run writes the prior file and skips inference")
ap.add_argument("--hybrid-from", default="",
                help="column swap: a second weights dataset whose models supply --hybrid-cols; "
                     "every other column comes from --weights-dataset. Runs two inference passes. The metric is a "
                     "mean of per-column AUCs, so the score minus the base submission's score is exactly the "
                     "swapped columns' effect on the public leaderboard")
ap.add_argument("--mm-per-px", type=float, default=0.45,
                help="preprocessing geometry (KNEE_MM_PER_PX in src/preprocess.py), set before any src import. "
                     "Every model must be trained at this spacing; infer.load_model refuses any other")
ap.add_argument("--img-budget", type=int, default=160,
                help="images per forward pass in infer.run; lower it for larger inputs (384 px is 1.44x the pixels)")
ap.add_argument("--hybrid-cols", default="Medial OA,Lateral OA,PF OA",
                help="comma-separated findings taken from --hybrid-from")
args = ap.parse_args()
HYB_COLS = []
if args.hybrid_from:
    sys.path.insert(0, os.path.join(REPO, "src"))
    from scoring import FINDINGS
    HYB_COLS = [c.strip() for c in args.hybrid_cols.split(",") if c.strip()]
    unknown = [c for c in HYB_COLS if c not in FINDINGS]
    if unknown or not HYB_COLS:
        ap.error(f"--hybrid-cols: unknown findings {unknown}; choose from {FINDINGS}")
    if args.hybrid_from.strip("/") == args.weights_dataset.strip("/"):
        ap.error("--hybrid-from must be a different dataset from --weights-dataset")
    if args.skip_commit_inference or args.cpu:
        ap.error("--hybrid-from needs the commit run to predict on the visible studies (no "
                 "--skip-commit-inference) and the GPU notebook (no --cpu)")
if args.skip_commit_inference and args.cpu:
    ap.error("--skip-commit-inference with --cpu would score the hidden set on CPU and time out "
             "(~52 s per study, ~15-19 h against the 9 h limit). Use it with the GPU notebook.")
if args.cpu:
    DIR, SLUG, TITLE = DIR + "_cpu", SLUG + "-cpu", TITLE + " CPU"

_N = [0]


def _id():
    _N[0] += 1
    return f"submit{_N[0]:02d}"


def md(s):
    return {"cell_type": "markdown", "id": _id(), "metadata": {}, "source": s.splitlines(True)}


def code(s):
    return {"cell_type": "code", "id": _id(), "execution_count": None, "metadata": {},
            "outputs": [], "source": s.splitlines(True)}


parts = ["import os\nos.makedirs('/kaggle/working/repo/src', exist_ok=True)\n"]
for name in SRC:
    body = open(os.path.join(REPO, "src", name)).read()
    parts.append(f"\n_S = r'''{body}'''\n"
                 f"open('/kaggle/working/repo/src/{name}', 'w').write(_S)\n")
parts.append("print('wrote', sorted(os.listdir('/kaggle/working/repo/src')))\n")

locate = '''
import glob, os, sys, time
T0 = time.time()


def find(pattern, want_dir=False):
    """Locate under /kaggle/input without knowing the mount depth (varies by environment)."""
    for depth in range(1, 5):
        hits = sorted(glob.glob("/kaggle/input/" + "*/" * depth + pattern))
        hits = [h for h in hits if os.path.isdir(h) == want_dir]
        if hits:
            return hits
    raise RuntimeError(f"nothing matched {pattern}; /kaggle/input holds "
                       f"{sorted(os.listdir('/kaggle/input'))}")


COMP = os.path.dirname(find("test_series.csv")[0])
SERIES_CSV = os.path.join(COMP, "test_series.csv")
STUDIES_CSV = os.path.join(COMP, "test.csv")
DICOM_ROOT = os.path.join(COMP, "test_series")
WHEEL_DIR = os.path.dirname(find("pylibjpeg-*.whl")[0])
WEIGHTS = find("*_e*.pt")
print("competition :", COMP)
print("dicom root  :", DICOM_ROOT, "->", len(os.listdir(DICOM_ROOT)), "study dirs")
print("wheels      :", WHEEL_DIR)
print("weights     :", *[os.path.basename(w) for w in WEIGHTS])
assert os.path.isdir(DICOM_ROOT), DICOM_ROOT
assert len(WEIGHTS) >= 1, "no weights mounted"
'''

install = '''
import subprocess
# The training DICOMs are all uncompressed, but the competition data page lists JPEG
# Lossless and JPEG 2000, and pydicom raises on a compressed file without a decoder
# plugin. With these wheels installed, five compressed transfer syntaxes decode.
r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index",
                    f"--find-links={WHEEL_DIR}", "pylibjpeg", "pylibjpeg-libjpeg",
                    "pylibjpeg-openjpeg", "python-gdcm"], capture_output=True, text=True)
print("pip install --no-index:", "OK" if r.returncode == 0 else "FAILED")
if r.returncode != 0:
    print(r.stdout[-2000:], r.stderr[-2000:])
sys.path.insert(0, "/kaggle/working/repo/src")
# preprocess reads KNEE_MM_PER_PX once, at its first import, so set it before the import.
os.environ["KNEE_MM_PER_PX"] = "{args.mm_per_px}"
import preprocess as P
print("codecs:", P.available_codecs(), "| geometry", P.geometry())
'''
install = install.replace("{args.mm_per_px}", str(args.mm_per_px))

preflight = '''
import torch, timm, pandas as pd
import infer as I
# timm builds every encoder (the RadImageNet ResNet-50 and EfficientNetV2-S). This notebook does not pin
# Kaggle's timm version, so it is printed beside the version each model was trained with (manifest "timm";
# older manifests do not have it). A strict state_dict load still refuses a different architecture.
print("torch", torch.__version__, "| timm", timm.__version__, "| cuda devices", torch.cuda.device_count(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
dev = I.pick_device("auto")
nets, mans = I.load_models(WEIGHTS, dev, multi_gpu=True)
for w, m in zip(WEIGHTS, mans):
    a = m.get("argv", {})
    print(f"  {os.path.basename(w):<24} fold {a.get('fold')} of {a.get('folds_file')}  {a.get('backbone')}  "
          f"torch {m.get('torch')}  timm {m.get('timm', '?')}  device {m.get('device')}")
prior = I.prior_of(mans)
print("prior (mean head bias):", " ".join(f"{p:.3f}" for p in prior))
series_df = pd.read_csv(SERIES_CSV)
study_ids = pd.read_csv(STUDIES_CSV)["StudyInstanceUID"].astype(str).tolist()
print(f"{len(study_ids)} studies, {len(series_df)} series | S={S} K={K} {MODE} | "
      f"{len(nets)} models | {time.time()-T0:.0f}s so far")
'''.replace("S=", "S=").replace("{S}", "{" + str(args.S) + "}").replace("{K}", "{" + str(args.K) + "}").replace("{MODE}", args.mode)

run = f'''
import traceback, numpy as np
OUT = "/kaggle/working/submission.csv"
t1 = time.time()
out = tally = reasons = None
# Write the prior file first, so a valid file exists even if the kernel is killed
# mid-run (out of memory, time limit).
pd.DataFrame(np.tile(prior, (len(study_ids), 1)), columns=I.FINDINGS,
             index=pd.Index(study_ids, name="StudyInstanceUID")).to_csv(OUT)
try:
    out, tally, reasons = I.run(nets, mans, DICOM_ROOT, series_df, study_ids,
                                S={args.S}, K={args.K}, mode="{args.mode}", device=dev,
                                workers={args.workers}, img_budget={args.img_budget})
except Exception:
    traceback.print_exc()

# THE FILE: the predictions if they came back, otherwise the prior. The diagnostics
# below run in their own try, so an error there cannot replace the predictions.
if out is not None:
    out.to_csv(OUT)
    print(f"\\ninference {{time.time()-t1:.0f}}s | prior rows {{len(reasons)}}"
          + (f" e.g. {{next(iter(reasons.values()))}}" if reasons else ""))
else:
    pd.DataFrame(np.tile(prior, (len(study_ids), 1)), columns=I.FINDINGS,
                 index=pd.Index(study_ids, name="StudyInstanceUID")).to_csv(OUT)
    print("\\n!!! INSURANCE SUBMISSION: the training prior for every study")

try:
    if tally is not None:
        print(tally.report())
        if tally.degraded:
            print("!! DEGRADED: read fraction below the coverage floor")
except Exception:
    traceback.print_exc()
'''

# --skip-commit-inference. The commit run and the scoring rerun use the same machine type, so only the
# commit's work can be cut. The condition wraps the inference call alone: the commit still installs the
# codecs and loads the weights on the GPU, which checks the mounts and checkpoints before a submission is used.
GATE = '''# Commit run or scoring rerun (make_submit_notebook.py --skip-commit-inference). The commit run sees only
# the visible studies; Kaggle then reruns this notebook on the hidden test set and sets
# KAGGLE_IS_COMPETITION_RERUN. Inference runs only in the rerun, so the commit run spends its GPU session on
# setup and submission.csv holds the prior written above. More than VISIBLE studies also counts as the
# rerun, in case the variable is missing.
VISIBLE = 3
RERUN = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN")) or len(study_ids) > VISIBLE
print(f"KAGGLE_IS_COMPETITION_RERUN={os.environ.get('KAGGLE_IS_COMPETITION_RERUN')!r} | "
      f"{len(study_ids)} studies -> " + ("scoring rerun: inference" if RERUN else "commit: inference skipped"))
'''
if args.skip_commit_inference:
    import textwrap
    # Wrap the inference call, from "try:" up to the "# THE FILE" comment, in `if RERUN:`.
    call = run[run.index("try:\n    out, tally"):run.index("# THE FILE")]
    assert run.count(call) == 1
    run = run.replace(call, GATE + "if RERUN:\n" + textwrap.indent(call, "    "))
    old_else = 'else:\n    pd.DataFrame(np.tile(prior'
    assert run.count(old_else) == 1
    run = run.replace(old_else, 'elif not RERUN:\n    print("\\nCOMMIT RUN: inference skipped by design; submission.csv '
                               'holds the training prior. The scoring rerun predicts.")\n' + old_else)

# --hybrid-from: the locate cell also splits the weights by dataset, and the model and inference cells are
# replaced. The other cells are unchanged.
if args.hybrid_from:
    base_dir = args.weights_dataset.strip("/").split("/")[-1]
    col_dir = args.hybrid_from.strip("/").split("/")[-1]
    locate += f'''
# Column swap: split base and column weights by dataset directory. Match "/name/" with both slashes, because
# one dataset name can be a prefix of another (rsna-knee-weights-e30, rsna-knee-weights-e30-oaeff).
HYB_COLS = {HYB_COLS!r}
BASE_W = [w for w in WEIGHTS if "/{base_dir}/" in w]
COL_W = [w for w in WEIGHTS if "/{col_dir}/" in w]
print("base weights  :", *[os.path.basename(w) for w in BASE_W])
print("column weights:", *[os.path.basename(w) for w in COL_W], "->", HYB_COLS)
assert BASE_W and COL_W, "a weights dataset is not mounted"
assert not set(BASE_W) & set(COL_W) and sorted(BASE_W + COL_W) == sorted(WEIGHTS), "unexpected weights files"
'''
    preflight = f'''
import torch, timm, pandas as pd, numpy as np
import infer as I
print("torch", torch.__version__, "| timm", timm.__version__, "| cuda devices", torch.cuda.device_count(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
dev = I.pick_device("auto")
nets_b, mans_b = I.load_models(BASE_W, dev, multi_gpu=True)
nets_c, mans_c = I.load_models(COL_W, dev, multi_gpu=True)
for tag, ws, ms in (("base", BASE_W, mans_b), ("cols", COL_W, mans_c)):
    for w, m in zip(ws, ms):
        a = m.get("argv", {{}})
        print(f"  {{tag}}  {{os.path.basename(w)}}  fold {{a.get('fold')}}  train_labels {{a.get('train_labels') or 'labels_v1'}}  "
              f"torch {{m.get('torch')}}  device {{m.get('device')}}")
CI = [I.FINDINGS.index(c) for c in HYB_COLS]
prior_b, prior_c = I.prior_of(mans_b), I.prior_of(mans_c)
prior = prior_b.copy()
prior[CI] = prior_c[CI]
print("hybrid prior:", " ".join(f"{{p:.3f}}" for p in prior))
series_df = pd.read_csv(SERIES_CSV)
study_ids = pd.read_csv(STUDIES_CSV)["StudyInstanceUID"].astype(str).tolist()
print(f"{{len(study_ids)}} studies, {{len(series_df)}} series | S={args.S} K={args.K} {args.mode} | "
      f"base {{len(nets_b)}} + column {{len(nets_c)}} model(s), two passes | {{time.time()-T0:.0f}}s so far")
'''
    run = f'''
import traceback
OUT = "/kaggle/working/submission.csv"
t1 = time.time()
# Write the hybrid prior file first, so a valid file exists even if the kernel is killed mid-run.
pd.DataFrame(np.tile(prior, (len(study_ids), 1)), columns=I.FINDINGS,
             index=pd.Index(study_ids, name="StudyInstanceUID")).to_csv(OUT)
outs = {{}}
try:
    for tag, nets_, mans_ in (("base", nets_b, mans_b), ("cols", nets_c, mans_c)):
        t = time.time()
        outs[tag] = I.run(nets_, mans_, DICOM_ROOT, series_df, study_ids, S={args.S}, K={args.K},
                          mode="{args.mode}", device=dev, workers={args.workers}, img_budget={args.img_budget})
        print(f"{{tag}} pass: {{time.time()-t:.0f}}s | prior rows {{len(outs[tag][2])}}")
except Exception:
    traceback.print_exc()

# Write the hybrid only when both passes returned and the columns check out. A half-finished hybrid would score
# like a single model and look like a result; the prior (about 0.5 on the public leaderboard) is an obvious failure.
hyb = None
try:
    if len(outs) == 2:
        ob, oc = outs["base"][0], outs["cols"][0]
        assert list(ob.index) == list(oc.index) == study_ids, "study order differs between passes"
        assert list(ob.columns) == list(oc.columns) == list(I.FINDINGS), "columns differ between passes"
        hyb = ob.copy()
        hyb[HYB_COLS] = oc[HYB_COLS]
        rest = [c for c in I.FINDINGS if c not in HYB_COLS]
        assert np.array_equal(hyb[HYB_COLS].values, oc[HYB_COLS].values)
        assert np.array_equal(hyb[rest].values, ob[rest].values)
        hyb.to_csv(OUT)
        print(f"\\nHYBRID written: {{HYB_COLS}} from the column models, the other {{len(rest)}} columns from the "
              f"base | inference {{time.time()-t1:.0f}}s")
        if len(study_ids) <= 3:
            for name, frame in (("base", ob), ("column models", oc), ("hybrid", hyb)):
                print(f"\\n{{name}}:\\n{{frame.round(4).to_string()}}")
except Exception:
    traceback.print_exc()
    hyb = None
if hyb is None:
    pd.DataFrame(np.tile(prior, (len(study_ids), 1)), columns=I.FINDINGS,
                 index=pd.Index(study_ids, name="StudyInstanceUID")).to_csv(OUT)
    print("\\n!!! HYBRID INCOMPLETE: the training prior for every study (both passes are needed)")

try:
    for tag, (o_, tally, reasons) in outs.items():
        print(f"\\n{{tag}} pass:")
        print(tally.report())
        if tally.degraded:
            print("!! DEGRADED: read fraction below the coverage floor")
except Exception:
    traceback.print_exc()
'''

validate = '''
sub = pd.read_csv(OUT)
sample = pd.read_csv(os.path.join(COMP, "sample_submission.csv"))
assert list(sub.columns) == list(sample.columns), (list(sub.columns), list(sample.columns))
assert set(sub.StudyInstanceUID) == set(study_ids), "row set differs from test.csv"
assert len(sub) == len(study_ids), (len(sub), len(study_ids))
v = sub[I.FINDINGS].values
assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
print(sub.head(3).to_string())
print(f"\\n{len(sub)} rows x {v.shape[1]} findings | column means:",
      " ".join(f"{m:.3f}" for m in v.mean(0)))
print(f"total {time.time()-T0:.0f}s")
'''

nb = {
    "cells": [
        md(f"# RSNA Knee — submission{' (CPU)' if args.cpu else ''}"
           f"{' — inference in the scoring rerun only' if args.skip_commit_inference else ''}"
           f"\n\nInternet off. Every fold model in "
           f"`{args.weights_dataset}` averaged; codecs from `{WHEELS}`; `infer.py` embedded with the "
           f"five modules it imports. S={args.S}, K={args.K}, `{args.mode}` sampling. "
           f"A submission.csv is written whatever happens.\n"
           + (f"\n**Column swap:** {', '.join(HYB_COLS)} from `{args.hybrid_from}`; every other column from "
              f"`{args.weights_dataset}`. Two inference passes; the prior unless both return.\n"
              if args.hybrid_from else "")),
        code("".join(parts)),
        md("## Locate the inputs\n"), code(locate),
        md("## Codecs\n"), code(install),
        md("## Models\n"), code(preflight),
        md("## Inference\n"), code(run),
        md("## Validate the file\n"), code(validate),
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
os.makedirs(DIR, exist_ok=True)
out = os.path.join(DIR, "kaggle_submit.ipynb")
json.dump(nb, open(out, "w"), indent=1)
meta = {"id": SLUG, "title": TITLE, "code_file": "kaggle_submit.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": not args.cpu,
        "enable_tpu": False, "enable_internet": False,
        "dataset_sources": [WHEELS, args.weights_dataset] + ([args.hybrid_from] if args.hybrid_from else []),
        "competition_sources": [COMPETITION],
        "kernel_sources": [], "model_sources": []}
if not args.cpu:
    meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(DIR, "kernel-metadata.json"), "w"), indent=2)
print(f"wrote {out} ({os.path.getsize(out)/1024:.0f} KB)\n  cd {os.path.relpath(DIR, REPO)} && kaggle kernels push -p .")
