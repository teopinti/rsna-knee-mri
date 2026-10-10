#!/usr/bin/env python
"""Test whether a trained model scores higher when inference sees more slices of each series.

Usage:
    python scripts/slice_sweep.py --run runs/<id> --weights <ckpt> --out runs/slice_sweep_<id>.npz
    python scripts/slice_sweep.py --run runs/<id> --weights <ckpt> --arms k16,k32 --oof-dir runs/<id>
    python scripts/slice_sweep.py --run runs/<id> --weights <ckpt> --report-only

Writes <out>.npz (probabilities per sampling setting) and <out>.json (macro and per-finding
AUC, with paired bootstrap 95% CIs). infer.py decodes every slice of a series and then keeps
K of them, so a larger K costs only encoder time. Each setting named in --arms uses the same
weights on the same validation studies, so the comparisons are paired:

    k16     K=16, grid phase 0.5             control for runs validated at --eval-K 16 (most runs)
    k32     K=32, grid phase 0.5             the extra slices in one bag; control for runs
                                             validated at --eval-K 32 (the EfficientNetV2-S runs)
    k16x2   K=16 at phases 0.25 and 0.75,    the same grid positions as k32 (for series of
            probabilities averaged           more than 32 slices) as two bags

For series of 32 slices or fewer, K=32 takes every slice and the two K=16 bags overlap.

The control is the setting whose bags equal the run's own validation bags: S=5, grid phase
0.5 and K = the manifest's eval_K. It must reproduce the run's oof.npz to float noise, or
the script stops, because then the other settings mean nothing.

With --oof-dir, and only after the control reproduces oof.npz, the script also writes
<dir>/oof_<arm>.npz in train.py's oof.npz format plus the bag settings (eval_S, eval_K,
eval_phases, eval_mode) and the weights path. scripts/compare_oof.py and
scripts/severity_check.py read these keys and refuse to pair files scored on different
bags. Studies stream one at a time; only their probabilities are kept.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "src"))
import data as D        # noqa: E402
import infer as I       # noqa: E402
import scoring as S     # noqa: E402

ARMS = {"k16": [(16, 0.5)], "k32": [(32, 0.5)], "k16x2": [(16, 0.25), (16, 0.75)]}


def control_arm(run_dir, S_=5):
    """Return the arm that rebuilds the run's own validation bags (eval_S, eval_K, grid phase 0.5).

    Reads the manifest.json beside oof.npz; a run without one is taken as eval_K 16, the
    trainer's default. Exits if no single-bag arm matches.
    """
    man = os.path.join(run_dir, "manifest.json")
    argv = json.load(open(man)).get("argv", {}) if os.path.exists(man) else {}
    k, s = int(argv.get("eval_K", 16)), int(argv.get("eval_S", S_))
    if s != S_ or f"k{k}" not in ARMS or len(ARMS[f"k{k}"]) != 1:
        raise SystemExit(f"{run_dir}: validated at S={s} K={k}; no arm here reproduces those bags")
    return f"k{k}"


def series_of(d, sid):
    """Build the series dicts infer.study_images() reads, from the cache as infer.check_oof does."""
    out = []
    for _, r in d.by_study[sid].iterrows():
        part = d._part(r.shard, r.part)
        out.append(dict(uid=r.series_uid, plane=str(r.anatomical_plane), fat=int(r.fat_suppression),
                        n=int(r.n_written),
                        codes=np.asarray(part[int(r.offset):int(r.offset) + int(r.n_written)]),
                        quant_lo=r.quant_lo, quant_hi=r.quant_hi, rows=int(r.Rows), cols=int(r.Columns),
                        mm_row=float(r.src_mm_per_px_row), mm_col=float(r.src_mm_per_px_col),
                        side=str(r.side), side_source=str(r.side_source),
                        centre_x_mm=float(r.centre_x_mm)))
    return out


def sweep(run_dir, weights, device, out_path, limit=0, S_=5, arms=tuple(ARMS), oof_dir=None, control="k16"):
    """Score every study under each arm, check the `control` arm against oof.npz, write results."""
    z = np.load(os.path.join(run_dir, "oof.npz"), allow_pickle=True)
    if [str(f) for f in z["findings"]] != list(I.FINDINGS):
        raise SystemExit(f"oof.npz findings {list(z['findings'])} are not infer.FINDINGS {list(I.FINDINGS)}")
    studies = [str(s) for s in z["studies"]]
    if limit:
        studies = studies[:limit]
    net, _ = I.load_model(weights, device)
    ctx = I.ctx_of([net])
    d = D.KneeData()
    P = {a: np.zeros((len(studies), len(I.FINDINGS)), np.float64) for a in arms}
    n_img = 0
    t0 = time.time()
    print(f"{weights} | {len(studies)} studies | S={S_} | ctx {ctx} | {device} | arms {list(arms)}",
          flush=True)
    for i, sid in enumerate(studies):
        series = series_of(d, sid)
        for arm in arms:
            bags = ARMS[arm]
            ps = []
            for K, phase in bags:
                o = I.study_images(series, S_, K, "grid", ctx=ctx, phase=phase)
                ps.append(I.predict_batch([net], [o], S_, K, device)[0])
                n_img += o[0].shape[0]
            P[arm][i] = np.mean(ps, 0)
        del series
        if (i + 1) % 50 == 0 or i + 1 == len(studies):
            dt = time.time() - t0
            print(f"  {i+1}/{len(studies)}  {dt:.0f}s  {n_img/dt:.0f} img/s", flush=True)

    Y = (z["y"][:len(studies)] >= 0.5).astype(int)
    ref = z["p"][:len(studies)].astype(np.float64)
    dp = np.abs(P[control] - ref)
    ctrl, ctrl_mean = float(dp.max()), float(dp.mean())
    # Two tolerances. A run trained without TF32 (for example on a T4) reproduces to about 1e-6
    # on any device. A run trained on an Ampere/Ada GPU validated with TF32 convolutions
    # (cudnn.allow_tf32 defaults to True), so its oof.npz carries float noise of up to about
    # 4e-4 (mean about 5e-5) that this path does not. A code-path error (other slices, other
    # anchors) moves probabilities by about 1e-2, so the noise tolerance bounds the mean too.
    if ctrl <= 1e-4:
        verdict = "reproduces"
    elif ctrl <= 2e-3 and ctrl_mean <= 2e-4:
        verdict = "reproduces within device float noise (TF32 on the training GPU)"
    else:
        verdict = None
    print(f"\ncontrol {control} vs oof.npz: max |dp| = {ctrl:.2e}, mean {ctrl_mean:.2e}: "
          f"{verdict or 'DOES NOT REPRODUCE'}", flush=True)
    np.savez_compressed(out_path, y=Y, studies=np.array(studies), findings=np.array(I.FINDINGS),
                        ctrl_max_dp=ctrl, ctrl_mean_dp=ctrl_mean, **{f"p_{a}": P[a] for a in arms})
    if verdict is None:
        raise SystemExit("the control arm does not reproduce the training run; the sweep code is "
                         "wrong and the other arms mean nothing")
    if oof_dir:
        n = len(studies)
        for arm in arms:
            path = os.path.join(oof_dir, f"oof_{arm}.npz")
            keys = dict(p=P[arm].astype(np.float32), y=z["y"][:n], studies=z["studies"][:n],
                        findings=z["findings"], eval_S=S_, eval_K=ARMS[arm][0][0],
                        eval_phases=np.array([ph for _, ph in ARMS[arm]]), eval_mode="grid",
                        weights=os.path.abspath(weights), ctrl_max_dp=ctrl, ctrl_mean_dp=ctrl_mean)
            if "w" in z.files:
                keys["w"] = z["w"][:n]
            tmp = path + ".tmp.npz"                      # np.savez appends .npz to a name without it
            np.savez(tmp, **keys)
            os.replace(tmp, path)
            print(f"wrote {path}  (S={S_} K={ARMS[arm][0][0]}, {len(ARMS[arm])} bag(s), {n} studies)", flush=True)
    report(P, Y, out_path)


def report(P, Y, out_path, boot=1000, seed=20260913):
    """Print macro and per-finding AUC with paired bootstrap CIs; write <out>.json."""
    F = list(I.FINDINGS)
    macro = {a: S.macro_auc(Y, P[a], columns=F) for a in P}
    print("\nSLICE SWEEP -- one model, same studies, paired\n")
    print(f"{'arm':8}{'macro':>9}")
    for a in P:
        print(f"{a:8}{macro[a][0]:9.4f}")
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for a, b in [("k32", "k16"), ("k16x2", "k16"), ("k16x2", "k32")] if a in P and b in P]
    diffs = {p: [] for p in pairs}
    col = {p: {c: [] for c in F} for p in pairs}
    n = len(Y)
    for _ in range(boot):
        ix = rng.integers(0, n, n)
        m = {a: S.macro_auc(Y[ix], P[a][ix], columns=F) for a in P}
        for a, b in pairs:
            diffs[(a, b)].append(m[a][0] - m[b][0])
            for c in F:
                if c in m[a][1] and c in m[b][1]:
                    col[(a, b)][c].append(m[a][1][c] - m[b][1][c])
    summary = {}
    print(f"\n{'comparison':16}{'delta':>9}{'95% CI':>22}{'SD':>8}{'P(>0)':>8}")
    for a, b in pairs:
        dd = np.array(diffs[(a, b)]); pt = macro[a][0] - macro[b][0]
        lo, hi = np.percentile(dd, [2.5, 97.5])
        print(f"{a+' - '+b:16}{pt:+9.4f}   [{lo:+.4f}, {hi:+.4f}]{dd.std():8.4f}{np.mean(dd > 0):8.3f}")
        summary[f"{a}-{b}"] = dict(delta=float(pt), lo=float(lo), hi=float(hi), sd=float(dd.std()))
    print(f"\n{'finding':18}" + "".join(f"{a+'-'+b:>16}" for a, b in pairs) + "   (delta [95% CI])")
    for c in F:
        cells = []
        for a, b in pairs:
            v = np.array(col[(a, b)][c])
            cells.append(f"{macro[a][1][c]-macro[b][1][c]:+.4f} [{np.percentile(v,2.5):+.3f},{np.percentile(v,97.5):+.3f}]"
                         if len(v) else "n/a")
        print(f"{c:18}" + "".join(f"{x:>32}" for x in cells))
    json.dump(dict(macro={a: m[0] for a, m in macro.items()},
                   per_column={a: m[1] for a, m in macro.items()}, paired=summary),
              open(out_path.replace(".npz", ".json"), "w"), indent=1)
    print(f"\n-> {out_path}, {out_path.replace('.npz', '.json')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir holding oof.npz (the validation studies)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="first N studies only (smoke test)")
    ap.add_argument("--report-only", action="store_true", help="re-score an existing --out file")
    ap.add_argument("--arms", default=",".join(ARMS),
                    help="comma list from k16,k32,k16x2; must include the control, the arm at the run's own "
                         "eval_K (k16 for most runs, k32 for a run validated at --eval-K 32)")
    ap.add_argument("--oof-dir", default=None,
                    help="also write oof_<arm>.npz per arm here (oof.npz format plus the bags scored)")
    args = ap.parse_args()
    out = args.out or os.path.join(_REPO, "runs", f"slice_sweep_{os.path.basename(args.run.rstrip('/'))}.npz")
    if args.report_only:
        z = np.load(out, allow_pickle=True)
        report({k[2:]: z[k] for k in z.files if k.startswith("p_")}, z["y"], out)
        return
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    unknown = [a for a in arms if a not in ARMS]
    control = control_arm(args.run)
    if unknown or control not in arms:
        ap.error(f"--arms must name arms from {list(ARMS)} and include {control} (the control: this run was "
                 f"validated with those bags); got {list(arms)}")
    sweep(args.run, args.weights, I.pick_device(args.device), out, args.limit, arms=arms, oof_dir=args.oof_dir,
          control=control)


if __name__ == "__main__":
    main()
