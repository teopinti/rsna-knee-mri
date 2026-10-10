"""Run trained KneeMIL models on DICOM studies and write twelve probabilities per study.

Usage:
    python src/infer.py --weights runs/f0/weights_e9.pt [more weights ...] \\
        --dicom-root /kaggle/input/rsna-knee-abnormality-detection/test_series \\
        --series-csv /kaggle/input/rsna-knee-abnormality-detection/test_series.csv \\
        --studies-csv /kaggle/input/rsna-knee-abnormality-detection/test.csv \\
        --out submission.csv
    python src/infer.py --check-oof runs/f0 --studies 24     # train/serve equality check

A study takes the same numeric path as in training:

    DICOM files --preprocess.series_to_cache--> uint16 codes [n,374,374] + Sidecar
        (resample to 0.45 mm/px, 168.3 mm crop, per-series canonicalise and quantise)
    codes --normalise.sample_slice_indices / context_indices--> K sorted slices, each
        with 2*ctx z neighbours (ctx comes from the checkpoint's input channels)
    codes[K,C] --normalise.context_to_tensor--> float32 [K,C,320,320]
    series --data.choose_series / data.study_side--> S series, one study-level side
    study --data.assemble_bag--> the padded bag the model was trained on

Sizes are for the default geometry, 0.45 mm/px. With KNEE_MM_PER_PX=0.375 the cache holds
448 px slices and the network sees 384 px. Each model must run at the spacing it was
trained at; load_model refuses a mismatch.

--check-oof rebuilds validation bags from the cache through this module and compares the
predictions with the run's oof.npz.

Every slice of the S chosen series is decoded, not only the K sampled ones, so the
per-series quantisation matches the cache and side detection reads the true first and
last slice. Only the S chosen series are opened, so `study_side` sees a subset of the
study: a second knee that appears only in an unpicked series can go undetected.

Failures: an undecodable slice is dropped, a series with too few slices is skipped, and a
study with no readable series gets the training prior (the manifest's head bias). An
EnvironmentFault (missing codec, out of memory) propagates, because it means the run is
broken, not the study. The RunTally with the read fraction is printed at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D            # noqa: E402
import model as M           # noqa: E402
import normalise as N       # noqa: E402
import preprocess as P      # noqa: E402
import scoring as S         # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINDINGS = S.FINDINGS
# Competition layout: test_series/<study>/<series>/<sop>.dcm beside test.csv and
# test_series.csv. The mount depth varies, so the submission notebook finds the root by
# glob and passes it in.
KAGGLE = "/kaggle/input/rsna-knee-abnormality-detection"


# ----------------------------------------------------------------------------- model
def _rss_gb():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**30 if sys.platform == "darwin" else r / 2**20   # bytes vs kB
    except Exception:
        return float("nan")


def pick_device(name="auto"):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(path, device):
    """Load a stripped weights file (scripts/strip_checkpoint.py) or a full ckpt_e*.pt.

    Returns (net in eval mode, manifest dict). Raises ValueError for a --degrade-mm model
    and for a model trained at a spacing other than this process's KNEE_MM_PER_PX.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    man = ck.get("manifest") or {} if isinstance(ck, dict) else {}
    # A train.py --degrade-mm model learned on blurred images. It would run without error on
    # sharp ones, so refuse it here.
    if float((man.get("argv") or {}).get("degrade_mm") or 0.0) > 0:
        raise ValueError(f"{path}: trained with --degrade-mm {man['argv']['degrade_mm']} (a resolution "
                         f"diagnostic on blurred input); not for inference")
    # A model trained at 0.375 mm/px runs without error on 0.45 mm/px images (and the reverse),
    # so refuse the mismatch. KNEE_MM_PER_PX (preprocess.py) sets the spacing of this process
    # and must be set before import.
    if P.manifest_mm(man) != P.MM_PER_PX:
        raise ValueError(f"{path}: trained at {P.manifest_mm(man)} mm/px, but this process preprocesses at "
                         f"{P.MM_PER_PX} mm/px; set KNEE_MM_PER_PX={P.manifest_mm(man)} before import")
    # The checkpoint, not the caller, sets the architecture, input affine and cell bias; a
    # wrong guess fails silently (see KneeMIL.from_state_dict).
    net = M.KneeMIL.from_state_dict(sd).to(device)
    # Input side the weights were trained at (train.py --img-px); 0 means no resize (the
    # geometry's train side). predict_batch resizes the bag per net, so 224 px and 320 px
    # models can share a bag.
    net.img_px = int((man.get("argv") or {}).get("img_px") or 0)
    net.eval()
    return net, man


def load_models(paths, device, multi_gpu=False):
    """Load every weights file and return (nets, manifests).

    With multi_gpu and more than one CUDA device, each encoder is replicated across the
    cards as train.py does; the state_dict is unchanged.
    """
    loaded = [load_model(w, device) for w in paths]
    n_gpu = torch.cuda.device_count() if device == "cuda" else 0
    if multi_gpu and n_gpu > 1:
        for net, _ in loaded:
            net.data_parallel(range(n_gpu))
    return [n for n, _ in loaded], [m for _, m in loaded]


def ctx_of(nets):
    """Return the slice context the models were trained with, read from their input channels.

    A model given another context runs without error on inputs it never saw, so the
    checkpoint decides. Raises ValueError if the models disagree; `run` uses ctx_groups to
    serve a mixed ensemble.
    """
    ctx = {(int(n.in_chans) - 1) // 2 for n in nets}
    if len(ctx) != 1:
        raise ValueError(f"models disagree on slice context: {sorted(ctx)}; use ctx_groups")
    return ctx.pop()


def ctx_groups(nets):
    """Group the models by slice context: {ctx: [nets]}. Each group gets its own bag of
    the same slices."""
    g = {}
    for n in nets:
        g.setdefault((int(n.in_chans) - 1) // 2, []).append(n)
    return g


def predict_groups(groups, outs_by_ctx, S, K, device):
    """Return the [B, 12] probability averaged over every model, one vote per model.

    outs_by_ctx: {ctx: [study tuples]}, the same studies in the same order for every ctx.
    """
    n_models = sum(len(g) for g in groups.values())
    acc = 0.0
    for c, nets in groups.items():
        acc = acc + predict_batch(nets, outs_by_ctx[c], S, K, device) * len(nets)
    return acc / n_models


def prior_of(manifests):
    """Mean training prior across the loaded models, one probability per finding."""
    ps = [np.asarray(m["head_bias"], np.float64) for m in manifests if m.get("head_bias")]
    return np.mean(ps, 0) if ps else np.full(len(FINDINGS), 0.5)


def to_device(b, dev):
    t = lambda a, d: torch.as_tensor(a, dtype=d, device=dev)
    return dict(imgs=t(b["imgs"], torch.float32), valid=t(b["valid"], torch.bool),
                plane=t(b["plane"], torch.long), fat=t(b["fat"], torch.long),
                tcode=t(b["tcode"], torch.float32), tfrac=t(b["tfrac"], torch.float32),
                study_of_img=t(b["study_of_img"], torch.long), B=b["B"])


@torch.no_grad()
def predict_batch(nets, outs, S, K, device):
    """Return the [B, 12] probability averaged over `nets`; `outs` holds study_images() tuples.

    Runs in float32 without autocast on purpose. In fp16 (or channels-last), PyTorch sends
    depthwise convolutions to cuDNN on Volta and later GPUs, and cuDNN 9.10 builds a plan for
    each new number of images (about 1.4 s of forward each on a V100). The image count of a
    bag changes with almost every study, so an EfficientNetV2-S served in fp16 on Kaggle's T4
    GPUs would pay that cost again and again. In fp32 NCHW the depthwise layers use PyTorch's
    own kernel. Training avoids the cost with an unbounded cuDNN plan cache instead.
    """
    b = to_device(D.assemble_bag(outs, S, K, len(FINDINGS)), device)
    ps = []
    for net in nets:
        imgs = M.resize_input(b["imgs"], getattr(net, "img_px", 0))
        logits = net(imgs, b["valid"], b["plane"], b["fat"], b["tcode"],
                     b["study_of_img"], b["B"], tfrac=b["tfrac"])
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.mean(ps, 0)


# ----------------------------------------------------------------------------- bags
def series_frame(series):
    """The per-series table data.choose_series and data.study_side read."""
    return pd.DataFrame({
        "series_uid": [s["uid"] for s in series],
        "anatomical_plane": [s["plane"] for s in series],
        "fat_suppression": [int(s["fat"]) for s in series],
        "n_written": [int(s["n"]) for s in series],
        "side": [s.get("side", "unknown") for s in series],
        "side_source": [s.get("side_source", "none") for s in series],
        "centre_x_mm": [s.get("centre_x_mm", np.nan) for s in series],
    })


def study_images(series, S, K, mode="grid", rng=None, ctx=0, phase=0.5):
    """Build the load_study() tuple for one study from its decoded series.

    series: one dict per decoded series, with keys uid, plane, fat, n, codes ([n,374,374]
    uint16), quant_lo, quant_hi, rows, cols, mm_row, mm_col, side, side_source, centre_x_mm.

    Returns (imgs [n,2*ctx+1,320,320], plane_id, fat_id, tfrac, y, w, n_series) with y = 0
    and w = 1, because there is no label. Matches data.KneeData.load_study with
    augmentation off (phase 0.5, gain 1.0). scripts/slice_sweep.py sets other `phase`
    values; the submission uses 0.5.
    """
    rows = series_frame(series)
    picked = D.choose_series(rows, S)
    side = D.study_side(rows)
    rng = rng if rng is not None else np.random.default_rng(0)
    imgs, plane_id, fat_id, tfrac = [], [], [], []
    for ridx in picked:
        r = series[ridx]
        n = int(r["n"])
        sel = N.sample_slice_indices(n, K, phase, mode, rng)
        nbr = N.context_indices(sel, n, ctx)                     # [K, C]
        x = N.context_to_tensor(np.asarray(r["codes"])[nbr], r["quant_lo"], r["quant_hi"],
                                int(r["rows"]), int(r["cols"]),
                                float(r["mm_row"]), float(r["mm_col"]))
        # Flip to the study-level side, as load_study does.
        if side != "native" and (str(r.get("side")) == "R") != (side == "R"):
            p = str(r["plane"]).strip().lower()
            if p == "sagittal":
                x = x[::-1, ::-1].copy()
            elif p in ("coronal", "axial"):
                x = x[..., ::-1].copy()
        k = x.shape[0]
        imgs.append(x)
        plane_id.append(np.full(k, D.PLANE_ID.get(str(r["plane"]), D.N_PLANE - 1), np.int64))
        fat_id.append(np.full(k, int(r["fat"]), np.int64))
        tfrac.append((np.arange(k, dtype=np.float32) + 0.5) / max(k, 1))
    L = len(FINDINGS)
    return (np.concatenate(imgs), np.concatenate(plane_id), np.concatenate(fat_id),
            np.concatenate(tfrac), np.zeros(L, np.float32), np.ones(L, np.float32),
            len(picked))


# ----------------------------------------------------------------------------- DICOM
def list_series(root, study_uid, meta):
    """Candidate series with their file lists. Zero DICOM opens."""
    out = []
    for m in meta.itertuples(index=False):
        d = os.path.join(root, study_uid, str(m.SeriesInstanceUID))
        files = sorted(os.path.join(d, f) for f in os.listdir(d)) if os.path.isdir(d) else []
        out.append(dict(uid=str(m.SeriesInstanceUID), plane=str(m.Anatomical_Plane),
                        fat=int(m.Fat_Suppression), n=len(files), files=files))
    return out


def read_study(root, study_uid, meta, S, tally):
    """Decode one study's DICOM into the series dicts that study_images() takes.

    The S series are chosen by file count before any decode, with the rule the trainer
    applies to slice counts; only those S are opened. Raises P.StudyUnreadable or
    P.EnvironmentFault.
    """
    import pydicom
    cands = [c for c in list_series(root, study_uid, meta) if c["n"] > 0]
    tally.studies_seen += 1
    if not cands:
        tally.studies_degraded += 1
        raise P.StudyUnreadable(f"{study_uid}: no series directories under {root}")
    picked = D.choose_series(series_frame(cands), S)
    series = []
    for i in picked:
        c = cands[i]
        datasets = []
        for j, f in enumerate(c["files"]):
            try:
                datasets.append(pydicom.dcmread(f))
            except Exception as e:                       # the file does not parse
                tally.record(P.classify(e, index=j))
        if not datasets:
            tally.series_seen += 1; tally.series_dropped += 1
            continue
        ref = datasets[0]
        desc = str(getattr(ref, "SeriesDescription", "") or "") or None
        try:
            codes, car = P.series_to_cache(datasets, c["uid"], c["plane"], desc, tally=tally)
        except P.EnvironmentFault:
            tally.studies_degraded += 1
            raise
        except P.SeriesUnreadable:
            continue
        series.append(dict(uid=c["uid"], plane=c["plane"], fat=c["fat"], n=codes.shape[0],
                           codes=codes, quant_lo=car.quant_lo, quant_hi=car.quant_hi,
                           rows=int(getattr(ref, "Rows", 0) or codes.shape[1]),
                           cols=int(getattr(ref, "Columns", 0) or codes.shape[2]),
                           mm_row=car.src_mm_per_px_row, mm_col=car.src_mm_per_px_col,
                           side=car.side, side_source=car.side_source,
                           centre_x_mm=car.centre_x_mm))
    if not series:
        tally.studies_degraded += 1
        raise P.StudyUnreadable(f"{study_uid}: none of {len(picked)} chosen series decoded")
    return series


# ----------------------------------------------------------------------------- run
def run(nets, manifests, dicom_root, series_df, study_ids, *, S=5, K=32, mode="grid",
        device="cpu", workers=4, img_budget=160, log=print):
    """Predict every study in `study_ids`.

    Returns (out, tally, reasons): out is a DataFrame [n_studies, 12] indexed by
    StudyInstanceUID, tally is the P.RunTally, and reasons maps each study that got the
    training prior to the cause.
    """
    tally = P.RunTally()
    prior = prior_of(manifests)
    # Models with different slice contexts cannot share a bag (1 vs 3 input channels), so
    # each context gets its own bag of the same slices. Each study is decoded once.
    groups = ctx_groups(nets)
    by_study = {s: g for s, g in series_df.groupby("StudyInstanceUID", sort=False)}
    per = max(1, img_budget // (S * K))
    rows, reasons = {}, {}
    t0 = time.time()

    def load(sid):
        meta = by_study.get(sid)
        if meta is None:
            return sid, None, "not in series csv"
        try:
            return sid, read_study(dicom_root, sid, meta, S, tally), None
        except P.EnvironmentFault:
            raise
        except P.StudyUnreadable as e:
            return sid, None, str(e)

    # Keep at most `window` studies decoded ahead of the GPU and drop each Future after use.
    # A decoded study holds ~45 MB of uint16 codes, so keeping all ~1,300 hidden test
    # studies referenced would need ~58 GB and exceed the Kaggle kernel's memory.
    window = max(2 * max(1, workers), per)
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        from collections import deque
        queue = deque()
        todo = iter(study_ids)
        n_done = 0
        pending = []                                   # (sid, {ctx: study tuple})

        def top_up():
            while len(queue) < window:
                sid = next(todo, None)
                if sid is None:
                    return
                queue.append(pool.submit(load, sid))

        top_up()
        while queue:
            fut = queue.popleft()
            sid, series, why = fut.result()             # EnvironmentFault propagates here
            del fut
            top_up()
            if series is None:
                rows[sid] = prior.copy(); reasons[sid] = why
            else:
                pending.append((sid, {c: study_images(series, S, K, mode, ctx=c) for c in groups}))
                del series
            n_done += 1
            if len(pending) >= per or (not queue and pending):
                p = predict_groups(groups, {c: [o[c] for _, o in pending] for c in groups},
                                   S, K, device)
                for (sid_, _), row in zip(pending, p):
                    rows[sid_] = row
                pending = []
            if n_done % 50 == 0:
                log(f"  {n_done}/{len(study_ids)} studies  {time.time()-t0:.0f}s  "
                    f"rss {_rss_gb():.1f} GB")
    finally:
        pool.shutdown(wait=False)

    out = pd.DataFrame([rows[s] for s in study_ids], index=pd.Index(study_ids, name="StudyInstanceUID"),
                       columns=FINDINGS).clip(0.0, 1.0)
    return out, tally, reasons


# ----------------------------------------------------------------------------- check
def check_oof(run_dir, n_studies, device, weights=None):
    """Check train/serve equality on the cache and return the max absolute difference.

    Rebuilds validation bags from the cached codes through study_images() and compares
    the predictions with those train.py wrote to oof.npz. Grid mode, S and K from the
    manifest, no augmentation: the inputs are identical, so any difference above float
    noise is a bug.
    """
    run_dir = run_dir if os.path.isabs(run_dir) else os.path.join(_REPO, run_dir)
    man = json.load(open(os.path.join(run_dir, "manifest.json")))
    z = np.load(os.path.join(run_dir, "oof.npz"), allow_pickle=True)
    S_, K_ = int(man["argv"]["eval_S"]), int(man["argv"]["eval_K"])
    ep = int(man["argv"]["epochs"]) - 1
    w = weights or os.path.join(run_dir, f"ckpt_e{ep}.pt")
    net, _ = load_model(w, device)
    ctx = ctx_of([net])
    d = D.KneeData()
    studies = [str(s) for s in z["studies"][:n_studies]]
    P_ref = z["p"][:n_studies].astype(np.float64)
    print(f"{w} | {len(studies)} studies | S={S_} K={K_} grid | ctx {ctx} | {device}")
    outs = []
    for sid in studies:
        g = d.by_study[sid]
        series = []
        for ridx, r in g.iterrows():
            part = d._part(r.shard, r.part)
            series.append(dict(uid=r.series_uid, plane=str(r.anatomical_plane),
                               fat=int(r.fat_suppression), n=int(r.n_written),
                               codes=np.asarray(part[int(r.offset):int(r.offset) + int(r.n_written)]),
                               quant_lo=r.quant_lo, quant_hi=r.quant_hi,
                               rows=int(r.Rows), cols=int(r.Columns),
                               mm_row=float(r.src_mm_per_px_row), mm_col=float(r.src_mm_per_px_col),
                               side=str(r.side), side_source=str(r.side_source),
                               centre_x_mm=float(r.centre_x_mm)))
        outs.append(study_images(series, S_, K_, "grid", ctx=ctx))
    per = max(1, 160 // (S_ * K_))
    P_new = np.concatenate([predict_batch([net], outs[i:i + per], S_, K_, device)
                            for i in range(0, len(outs), per)])
    diff = np.abs(P_new - P_ref)
    print(f"max |p_infer - p_train| = {diff.max():.2e}   mean {diff.mean():.2e}   "
          f"studies with max > 1e-4: {int((diff.max(1) > 1e-4).sum())}")
    for j, f in enumerate(FINDINGS):
        print(f"  {f:<18} max {diff[:, j].max():.2e}")
    return float(diff.max())


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="*", default=[], help="one or more; probabilities are averaged")
    ap.add_argument("--dicom-root", default=os.path.join(KAGGLE, "test_series"))
    ap.add_argument("--series-csv", default=os.path.join(KAGGLE, "test_series.csv"))
    ap.add_argument("--studies-csv", default=os.path.join(KAGGLE, "test.csv"),
                    help="every StudyInstanceUID here gets a row; omit to use the series csv")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--S", type=int, default=5)
    # 32: scripts/slice_sweep.py scored K=32 about 0.002 AUC above K=16 on the fold-0
    # baseline. Decode cost is unchanged; only the encoder sees twice the slices.
    # --check-oof ignores this and uses the run's eval_K.
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--mode", default="grid", choices=list(N.SAMPLER_MODES))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--img-budget", type=int, default=160)
    ap.add_argument("--multi-gpu", action="store_true",
                    help="replicate the encoder across every visible CUDA device")
    ap.add_argument("--check-oof", default=None, help="run dir: train/serve equality on the cache")
    ap.add_argument("--studies", type=int, default=24, help="for --check-oof")
    args = ap.parse_args()
    dev = pick_device(args.device)

    if args.check_oof:
        check_oof(args.check_oof, args.studies, dev, args.weights[0] if args.weights else None)
        return

    if not args.weights:
        raise SystemExit("--weights is required")
    nets, mans = load_models(args.weights, dev, args.multi_gpu)
    series_df = pd.read_csv(args.series_csv)
    if args.studies_csv and os.path.exists(args.studies_csv):
        study_ids = pd.read_csv(args.studies_csv)["StudyInstanceUID"].astype(str).tolist()
    else:
        study_ids = series_df["StudyInstanceUID"].astype(str).drop_duplicates().tolist()
    print(f"{len(nets)} model(s) | {len(study_ids)} studies | S={args.S} K={args.K} "
          f"{args.mode} | {dev} | codecs {P.available_codecs()}")
    t0 = time.time()
    out, tally, reasons = run(nets, mans, args.dicom_root, series_df, study_ids,
                              S=args.S, K=args.K, mode=args.mode, device=dev,
                              workers=args.workers, img_budget=args.img_budget)
    out.to_csv(args.out)
    print(f"\nwrote {args.out}: {len(out)} rows in {time.time()-t0:.0f}s")
    print(f"prior rows: {len(reasons)}" + (f"  e.g. {next(iter(reasons.values()))}" if reasons else ""))
    # `degraded` is a property, not a method.
    print(tally.report())
    if tally.degraded:
        print("!! DEGRADED: read fraction below the coverage floor; the submission is "
              "valid but part of it is the prior")


if __name__ == "__main__":
    main()
