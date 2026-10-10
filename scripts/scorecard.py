#!/usr/bin/env python
"""Score a set of fold runs against PASS / FAIL checks derived from the metadata-only baseline.

Usage:
    python scripts/scorecard.py runs/f0 runs/f1 runs/f2 runs/f3 runs/f4
    python scripts/scorecard.py runs/f0 --folds-file folds_grouped.csv --null baseline_metadata_v1_grouped.csv
    python scripts/scorecard.py runs/f* runs/s* --out runs/scorecard.json

Each run directory needs the oof.npz and manifest.json that train.py writes. Runs whose manifest names
--site-folds (folds_site.csv) form the site OOF; all other runs form the primary OOF, scored against
--folds-file. One run per fold.

"null" in the output is the metadata-only baseline (--null, written by analysis/baseline_metadata.py).
Most thresholds are relative to it: macro >= null + 0.0255, per-finding discrimination and Effusion AUC
>= the null's own, OA compartment >= null + 2 bootstrap SD. The null changes with the folds and labels,
so it is scored on exactly the model's studies and folds. Fixed thresholds are marked "plan".

A single shared "how abnormal is this knee" score with no per-finding information already reaches a
high macro AUC, so the card adds three diagnostics:

    per-finding discrimination   macro minus the macro after every column is replaced by the
                                 within-fold mean of the rank-normalised columns
    compartment discrimination   on studies where exactly one of Medial / Lateral OA (or meniscus) is
                                 positive, the AUC of rank(P_medial) - rank(P_lateral). Printed per fold
                                 and pooled, because the two forms can differ a lot; the pooled one is gated
    burden sweep                 per column, the AUC of rank - b * c for b from 0 to 1.5, where c is the
                                 within-fold mean rank column. b = 0 is the model, b = 1 the residual. A
                                 best b well above 0 means the column leans on the shared score more than
                                 its own ranking warrants; the gain is the AUC that costs

With fewer than five folds every row is still computed, and each result is marked "k/5 folds".
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
_REPO = os.path.dirname(_HERE)
import scoring as S   # noqa: E402

D = os.path.join(_REPO, "data")
PRIMARY, SITE = "folds.csv", "folds_site.csv"

# Fixed thresholds, marked "plan" in the table. Every other threshold is derived from the null.
PLAN = {"macro_margin": 0.0255, "site_5fold": 0.638, "syno_gap": 0.1156,
        "within_site": 0.6385, "within_lang": 0.6552,
        "target_macro": 0.7500, "target_acl": 0.8000, "target_disc": 0.050,
        "target_meniscus": 0.569}
MIN_GROUP = 30          # studies a site or a language needs before it is scored on its own


# ----------------------------------------------------------------------------- loading
def load_runs(run_dirs):
    """Load each run's oof.npz and manifest; group the runs by the folds file the manifest names.

    Skips directories without both files and shuffled-label controls.
    """
    groups = {}
    for d in run_dirs:
        d = d if os.path.isabs(d) else os.path.join(_REPO, d)
        mp, zp = os.path.join(d, "manifest.json"), os.path.join(d, "oof.npz")
        if not (os.path.exists(mp) and os.path.exists(zp)):
            print(f"  skip {d}: no manifest.json + oof.npz")
            continue
        man = json.load(open(mp))
        z = np.load(zp, allow_pickle=True)
        r = dict(run=os.path.basename(d.rstrip("/")), fold=int(man["argv"]["fold"]),
                 ff=man["argv"].get("folds_file", PRIMARY),
                 studies=z["studies"].astype(str), p=z["p"].astype(np.float64),
                 y=z["y"].astype(np.float64), findings=[str(f) for f in z["findings"]],
                 shuffled=bool(man["argv"].get("shuffle_labels", False)))
        if r["shuffled"]:
            print(f"  skip {r['run']}: a shuffled-label control is not an OOF")
            continue
        groups.setdefault(r["ff"], []).append(r)
    return groups


def assemble(runs, folds_file):
    """Concatenate one group's runs into one OOF and check every run against the split."""
    runs = sorted(runs, key=lambda r: r["fold"])
    folds = [r["fold"] for r in runs]
    if len(set(folds)) != len(folds):
        raise SystemExit(f"two runs claim the same fold in {folds_file}: {folds}")
    F = pd.read_csv(os.path.join(D, folds_file)).set_index("StudyInstanceUID")
    col = "fold5" if "fold5" in F.columns else "fold"
    n_total = int(F[col].nunique())
    notes = []
    for r in runs:
        want = set(F.index[F[col] == r["fold"]])
        have = set(r["studies"])
        if want != have:
            notes.append(f"{r['run']}: {len(have)} studies, {len(have - want)} not in "
                         f"{folds_file} fold {r['fold']} ({len(want)}). SPLIT MISMATCH -- "
                         f"the run was trained on a different split.")
    findings = runs[0]["findings"]
    for r in runs:
        assert r["findings"] == findings, "finding order differs between runs"
    return dict(studies=np.concatenate([r["studies"] for r in runs]),
                p=np.concatenate([r["p"] for r in runs]),
                y=np.concatenate([r["y"] for r in runs]),
                fold=np.concatenate([np.full(len(r["studies"]), r["fold"]) for r in runs]),
                folds_present=folds, n_total=n_total, findings=findings,
                runs=[r["run"] for r in runs], notes=notes)


def load_null(path, studies, findings):
    """Return the null's predictions for `studies` in `findings` order, or None if the file is missing."""
    p = path if os.path.isabs(path) else os.path.join(D, path)
    if not os.path.exists(p):
        return None
    n = pd.read_csv(p).set_index("StudyInstanceUID")
    n = n.reindex(studies)[findings]
    if n.isna().any().any():
        raise SystemExit(f"{path} lacks {int(n.isna().any(axis=1).sum())} of the scored studies")
    return n.values.astype(np.float64)


# ----------------------------------------------------------------------------- diagnostics
def rank_within_fold(P, fold):
    """Every column rank-normalised to (0, 1] inside its own fold. Folds never rank against each other."""
    R = np.empty_like(P)
    for f in np.unique(fold):
        m = fold == f
        R[m] = rankdata(P[m], axis=0) / m.sum()
    return R


def ablate(P, fold):
    """Replace every column by the within-fold mean of the rank-normalised columns.

    This does not reuse `rank_within_fold`: the mean of a per-fold slice differs from the mean of
    the full array by one ulp, and the separate loop keeps results bit-identical to earlier cards.
    """
    out = np.empty_like(P)
    for f in np.unique(fold):
        m = fold == f
        R = rankdata(P[m], axis=0) / m.sum()
        out[m] = np.broadcast_to(R.mean(1, keepdims=True), R.shape)
    return out


#: The b grid of the burden sweep: 0.00, 0.05, ..., 1.50. It holds 1.0 exactly, which the
#: residual column reads from.
SWEEP_WEIGHTS = tuple(round(0.05 * i, 2) for i in range(31))


def burden_sweep(Yb, P, fold, findings, weights=SWEEP_WEIGHTS):
    """Subtract b times the model's own common factor from every column and rescore, for each b.

    The common factor is the within-fold mean of the rank-normalised columns, the same vector
    `ablate` broadcasts. Scoring goes through scoring.score, so every AUC is the mean over folds
    with degenerate columns skipped, as for the card's other numbers.

    Per column: `auc` at b=0 (the model), `residual` at b=1, `best_b`, `auc_best` and
    `gain` = auc_best - auc. `label_burden` is the AUC of the count of the other eleven positive
    labels, a label-only reference for how much of the column the shared burden explains.
    """
    weights = [float(b) for b in weights]
    R = rank_within_fold(P, fold)
    c = R.mean(1, keepdims=True)
    macro, per = [], {f: [] for f in findings}
    # Rounded at 1e-12 before scoring. Ranks are spaced at least 1/n apart (n <= 4,407), so
    # this changes no ordering; it only removes the sub-ulp noise that the mean of twelve
    # identical floats leaves behind, which would otherwise rank a constant residual.
    for b in weights:
        s = S.score(Yb, np.round(R - b * c, 12), fold, columns=findings)
        macro.append(float(s["macro"]))
        for f in findings:
            per[f].append(float(s["per_column"].get(f, float("nan"))))
    other = (Yb.sum(1, keepdims=True) - Yb).astype(np.float64)
    lab = S.score(Yb, other, fold, columns=findings)
    i1 = int(np.argmin(np.abs(np.array(weights) - 1.0)))
    nan = float("nan")
    cols = {}
    for f in findings:
        a = np.array(per[f], dtype=float)
        lb = float(lab["per_column"].get(f, nan))
        if np.isfinite(a).any():
            k = int(np.nanargmax(a))
            cols[f] = dict(auc=float(a[0]), residual=float(a[i1]), best_b=weights[k],
                           auc_best=float(a[k]), gain=float(a[k] - a[0]), label_burden=lb)
        else:
            cols[f] = dict(auc=nan, residual=nan, best_b=nan, auc_best=nan, gain=nan, label_burden=lb)
    return dict(weights=weights, macro=macro, columns=cols, label_burden_macro=float(lab["macro"]))


def compartment(Yb, P, fold, ia, ib, boot, rng):
    """rank(P_a) - rank(P_b) on studies where exactly one of a, b is positive."""
    e = Yb[:, ia] != Yb[:, ib]
    t = (Yb[e, ia] == 1).astype(int)
    fe = fold[e]
    Pa, Pb = P[e, ia], P[e, ib]
    per_fold = []
    for f in np.unique(fe):
        m = fe == f
        if len(np.unique(t[m])) < 2:
            continue
        d = rankdata(Pa[m]) - rankdata(Pb[m])
        per_fold.append(float(roc_auc_score(t[m], d)))
    d_pool = rankdata(Pa) - rankdata(Pb)
    pooled = float(roc_auc_score(t, d_pool)) if len(np.unique(t)) > 1 else float("nan")
    raw = float(roc_auc_score(t, Pa - Pb)) if len(np.unique(t)) > 1 else float("nan")
    bs = []
    for _ in range(boot):
        ix = rng.integers(0, len(t), len(t))
        if len(np.unique(t[ix])) > 1:
            bs.append(roc_auc_score(t[ix], d_pool[ix]))
    return dict(n=int(e.sum()), n_pos_a=int(t.sum()), n_pos_b=int((1 - t).sum()),
                per_fold=per_fold, mean=float(np.mean(per_fold)) if per_fold else float("nan"),
                sd=float(np.std(per_fold)) if per_fold else float("nan"),
                pooled=pooled, pooled_boot_sd=float(np.std(bs)) if bs else float("nan"),
                raw=raw)


def within_group(Yb, P, key, findings, min_n=MIN_GROUP):
    """Unweighted mean of the macro AUC inside each group with at least min_n studies."""
    vals, used, skipped = {}, 0, 0
    for g in pd.unique(key):
        m = key == g
        if m.sum() < min_n:
            skipped += 1
            continue
        macro, per = S.macro_auc(Yb[m], P[m], columns=findings)
        if np.isfinite(macro) and len(per) >= 6:      # at least half the columns scorable
            vals[str(g)] = dict(n=int(m.sum()), macro=macro, n_cols=len(per)); used += 1
        else:
            skipped += 1
    mean = float(np.mean([v["macro"] for v in vals.values()])) if vals else float("nan")
    return dict(mean=mean, n_groups=used, n_skipped=skipped, groups=vals)


def paired_boot(Yb, P, Q, fold, findings, boot, rng):
    """Study-level bootstrap, stratified by fold, of macro(P) - macro(Q)."""
    diffs = []
    idx_by_fold = {f: np.where(fold == f)[0] for f in np.unique(fold)}
    for _ in range(boot):
        ix = np.concatenate([rng.choice(v, len(v), replace=True) for v in idx_by_fold.values()])
        sp = S.score(Yb[ix], P[ix], fold[ix], columns=findings)["macro"]
        sq = S.score(Yb[ix], Q[ix], fold[ix], columns=findings)["macro"]
        diffs.append(sp - sq)
    diffs = np.array(diffs)
    return dict(mean=float(diffs.mean()), sd=float(diffs.std()),
                ci=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))])


# ----------------------------------------------------------------------------- the card
def verdict(ok, partial):
    """Return PASS or FAIL (with the partial-fold note), or NOT EVALUABLE when ok is None."""
    if ok is None:
        return "NOT EVALUABLE"
    v = "PASS" if ok else "FAIL"
    return f"{v} ({partial})" if partial else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories, or globs")
    ap.add_argument("--folds-file", default=PRIMARY)
    ap.add_argument("--site-folds", default=SITE)
    ap.add_argument("--null", default="baseline_metadata_v1.csv")
    ap.add_argument("--null-site", default="baseline_metadata_v1_site.csv")
    ap.add_argument("--language", default="report_language.csv")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20260827)
    ap.add_argument("--out", default=None, help="write the full card as JSON")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    run_dirs = []
    for pat in args.runs:
        hits = sorted(glob.glob(pat if os.path.isabs(pat) else os.path.join(_REPO, pat)))
        run_dirs += hits or [pat]
    groups = load_runs(run_dirs)
    # Every run that is not a site-fold run is scored against --folds-file. The manifest
    # records only the file name the run used, and a regenerated folds file can keep the
    # name of an older split, so the split comes from the command line.
    site_runs = groups.get(args.site_folds, [])
    prim_runs = [r for g, rs in groups.items() if g != args.site_folds for r in rs]
    if not prim_runs:
        raise SystemExit(f"no primary runs; found {sorted(groups)}")
    other = sorted({r["ff"] for r in prim_runs} - {args.folds_file})
    if other:
        print(f"  manifest names {other}; scoring against --folds-file {args.folds_file}")
    card = {"args": vars(args), "gates": [], "targets": [], "anti_shortcut": []}

    # ---- primary -------------------------------------------------------------------
    A = assemble(prim_runs, args.folds_file)
    F, P, Yb, fold = A["findings"], A["p"], (A["y"] >= 0.5).astype(int), A["fold"]
    k, n_tot = len(A["folds_present"]), A["n_total"]
    partial = f"{k}/{n_tot} folds" if k < n_tot else ""
    print(f"PRIMARY  {args.folds_file}  runs {A['runs']}  folds {A['folds_present']} of "
          f"{n_tot}  studies {len(P):,}")
    for n_ in A["notes"]:
        print(f"  !! {n_}")
    if partial:
        print(f"  !! {partial}: every result below is partial, not a five-fold result")
    if not np.isfinite(P).all():
        print("  !! NaN or inf in predictions")

    N = load_null(args.null, A["studies"], F)
    if N is None:
        raise SystemExit(f"null not found: data/{args.null}")
    sm, sn = S.score(Yb, P, fold, columns=F), S.score(Yb, N, fold, columns=F)
    print("\n" + S.report("model", sm, baseline=sn))
    pb = paired_boot(Yb, P, N, fold, F, args.boot, rng)
    print(f"  model - null, paired study bootstrap x{args.boot}: {pb['mean']:+.4f} "
          f"+/- {pb['sd']:.4f}, 95% CI [{pb['ci'][0]:+.4f}, {pb['ci'][1]:+.4f}]")

    disc_m = sm["macro"] - S.score(Yb, ablate(P, fold), fold, columns=F)["macro"]
    disc_n = sn["macro"] - S.score(Yb, ablate(N, fold), fold, columns=F)["macro"]
    ia, ib = F.index("Medial OA"), F.index("Lateral OA")
    ja, jb = F.index("Medial Meniscus"), F.index("Lateral Meniscus")
    oa_m = compartment(Yb, P, fold, ia, ib, args.boot, rng)
    oa_n = compartment(Yb, N, fold, ia, ib, args.boot, rng)
    me_m = compartment(Yb, P, fold, ja, jb, args.boot, rng)
    me_n = compartment(Yb, N, fold, ja, jb, args.boot, rng)
    top = max(sm["per_column"], key=sm["per_column"].get)

    print(f"\nDIAGNOSTICS (model | null)")
    print(f"  per-finding discrimination      {disc_m:.4f} | {disc_n:.4f}")
    for nm, m_, n_ in (("OA compartment", oa_m, oa_n), ("meniscus compartment", me_m, me_n)):
        print(f"  {nm:<28}  per-fold {m_['mean']:.4f} +/- {m_['sd']:.4f} | "
              f"{n_['mean']:.4f} +/- {n_['sd']:.4f}   pooled {m_['pooled']:.4f} | "
              f"{n_['pooled']:.4f} (+/- {n_['pooled_boot_sd']:.4f})   raw {m_['raw']:.4f} | "
              f"{n_['raw']:.4f}   n={m_['n']}")
    print(f"  top column                      {top} {sm['per_column'][top]:.4f} | "
          f"{max(sn['per_column'], key=sn['per_column'].get)}")

    bs_m, bs_n = burden_sweep(Yb, P, fold, F), burden_sweep(Yb, N, fold, F)
    w = bs_m["weights"]
    pick = [w.index(b) for b in (0.0, 0.25, 0.5, 1.0)]
    print(f"\nBURDEN SWEEP  each column rescored as rank - b x (mean of the twelve rank columns), "
          f"within fold (model | null)")
    print("  macro at b = " + "   ".join(f"{w[i]:.2f}: {bs_m['macro'][i]:.4f} | {bs_n['macro'][i]:.4f}"
                                        for i in pick))
    print(f"  {'column':<18}{'AUC':>8}{'b=1':>8}{'best b':>8}{'gain':>9}   |  null {'best b':>6}{'gain':>9}   "
          f"label burden")
    for f in F:
        m_, n_ = bs_m["columns"][f], bs_n["columns"][f]
        print(f"  {f:<18}{m_['auc']:8.4f}{m_['residual']:8.4f}{m_['best_b']:8.2f}{m_['gain']:+9.4f}   |  "
              f"     {n_['best_b']:6.2f}{n_['gain']:+9.4f}   {m_['label_burden']:.4f}")
    print(f"  {'label burden macro':<18}{'':>33}   |{'':>25}   {bs_m['label_burden_macro']:.4f}")
    print("  best b near 0: the column's own mix of burden and residual is already the best linear "
          "mix. A gain at b > 0 is the AUC that leaning on burden costs that column.")

    # ---- groups: site and language ----------------------------------------------------
    Fs = pd.read_csv(os.path.join(D, args.site_folds)).set_index("StudyInstanceUID")
    site_key = Fs.reindex(A["studies"])["site_key"].astype(str).values
    lang = pd.read_csv(os.path.join(D, args.language)).set_index("StudyInstanceUID")
    lang_key = lang.reindex(A["studies"])["lang"].astype(str).values
    ws_m, ws_n = within_group(Yb, P, site_key, F), within_group(Yb, N, site_key, F)
    wl_m, wl_n = within_group(Yb, P, lang_key, F), within_group(Yb, N, lang_key, F)
    print(f"  within-site macro ({ws_m['n_groups']} sites >= {MIN_GROUP})      "
          f"{ws_m['mean']:.4f} | {ws_n['mean']:.4f}")
    print(f"  within-language macro ({wl_m['n_groups']} langs)     "
          f"{wl_m['mean']:.4f} | {wl_n['mean']:.4f}")
    for g, v in sorted(wl_m["groups"].items(), key=lambda kv: -kv[1]["n"]):
        print(f"      {g:<4} n={v['n']:<5} model {v['macro']:.4f}  null "
              f"{wl_n['groups'][g]['macro']:.4f}")

    # ---- site half ---------------------------------------------------------------------
    site = None
    if site_runs:
        B = assemble(site_runs, args.site_folds)
        Pb_, Yb_, fb = B["p"], (B["y"] >= 0.5).astype(int), B["fold"]
        Nb = load_null(args.null_site, B["studies"], F)
        ss = S.score(Yb_, Pb_, fb, columns=F)
        sns = S.score(Yb_, Nb, fb, columns=F) if Nb is not None else None
        # Leak-free subset: studies whose report-hash group does not span two site folds.
        # Span is judged on the full folds_site.csv assignment over all 4,407 studies, not on
        # the loaded runs: with one site fold loaded, every group sits in one fold and the
        # subset would be the whole fold.
        Fp = pd.read_csv(os.path.join(D, PRIMARY)).set_index("StudyInstanceUID")
        Fs_all = pd.read_csv(os.path.join(D, args.site_folds)).set_index("StudyInstanceUID")
        if "report_hash" in Fp.columns:
            full = Fp[["report_hash"]].join(Fs_all["fold"], how="inner")
            span = full.groupby("report_hash")["fold"].nunique()
            rh = Fp.reindex(B["studies"])["report_hash"]
            clean = ~rh.map(span).gt(1).fillna(False).values
            ss_clean = S.score(Yb_[clean], Pb_[clean], fb[clean], columns=F)
        else:
            clean, ss_clean = None, None
        kb = len(B["folds_present"])
        site = dict(runs=B["runs"], folds=B["folds_present"], n_total=B["n_total"],
                    score=ss, null=sns, clean=ss_clean,
                    n_clean=int(clean.sum()) if clean is not None else None, notes=B["notes"])
        print(f"\nSITE  {args.site_folds}  runs {B['runs']}  folds {B['folds_present']} of "
              f"{B['n_total']}")
        for n_ in B["notes"]:
            print(f"  !! {n_}")
        print(S.report("model, site folds", ss, baseline=sns))
        if ss_clean:
            print(f"  leak-free subset ({site['n_clean']} studies): macro {ss_clean['macro']:.4f} "
                  f"+/- {ss_clean['sd']:.4f}")
    else:
        print(f"\nSITE  no runs on {args.site_folds}")

    # ---- the table -------------------------------------------------------------------
    rows = []

    def gate(section, name, thr, src, val, ok, note=""):
        rows.append(dict(section=section, gate=name, threshold=thr, source=src,
                         measured=val, result=verdict(ok, partial), note=note))

    thr = sn["macro"] + PLAN["macro_margin"]
    gate("hard", "macro", thr, f"null {sn['macro']:.4f} + {PLAN['macro_margin']}",
         sm["macro"], sm["macro"] >= thr)
    gate("hard", "per-finding discrimination", disc_n, "null's own", disc_m, disc_m >= disc_n)
    eff_n = sn["per_column"].get("Effusion", float("nan"))
    gate("hard", "Effusion", eff_n, "null's own column", sm["per_column"].get("Effusion"),
         sm["per_column"].get("Effusion", 0) >= eff_n)
    thr = oa_n["pooled"] + 2 * oa_n["pooled_boot_sd"]
    gate("hard", "OA compartment discrimination", thr,
         f"null pooled {oa_n['pooled']:.4f} + 2 x {oa_n['pooled_boot_sd']:.4f}",
         oa_m["pooled"], oa_m["pooled"] >= thr,
         f"per-fold mean {oa_m['mean']:.4f}; raw form {oa_m['raw']:.4f}; n={oa_m['n']}")

    gate("anti-shortcut", "top column is not Synovitis", None, "plan", top, top != "Synovitis")
    gate("anti-shortcut", "within-site unweighted macro", ws_n["mean"],
         f"null's own (plan constant {PLAN['within_site']})", ws_m["mean"],
         ws_m["mean"] >= ws_n["mean"], f"{ws_m['n_groups']} sites with >= {MIN_GROUP} studies")
    gate("anti-shortcut", "within-language unweighted macro", wl_n["mean"],
         f"null's own (plan constant {PLAN['within_lang']})", wl_m["mean"],
         wl_m["mean"] >= wl_n["mean"], f"{wl_m['n_groups']} languages")
    if site:
        full = site["folds"] and len(site["folds"]) == site["n_total"]
        gate("anti-shortcut", "folds_site macro", PLAN["site_5fold"], "plan",
             site["score"]["macro"], site["score"]["macro"] >= PLAN["site_5fold"],
             f"{len(site['folds'])}/{site['n_total']} site folds")
        if site["clean"]:
            gate("anti-shortcut", "folds_site macro, leak-free subset", PLAN["site_5fold"],
                 "plan", site["clean"]["macro"], site["clean"]["macro"] >= PLAN["site_5fold"],
                 f"{site['n_clean']} studies")
        gap = sm["per_column"].get("Synovitis", np.nan) - site["score"]["per_column"].get(
            "Synovitis", np.nan)
        gate("anti-shortcut", "Synovitis primary-minus-site gap", PLAN["syno_gap"], "plan",
             gap, (gap < PLAN["syno_gap"]) if full else None,
             "gated only on 5 site folds; printed otherwise")
    else:
        for nm in ("folds_site macro", "folds_site macro, leak-free subset",
                   "Synovitis primary-minus-site gap"):
            gate("anti-shortcut", nm, None, "plan", None, None, "no site-fold runs")

    gate("target", "macro", PLAN["target_macro"], "plan", sm["macro"],
         sm["macro"] >= PLAN["target_macro"])
    gate("target", "ACL", PLAN["target_acl"], "plan", sm["per_column"].get("ACL"),
         sm["per_column"].get("ACL", 0) >= PLAN["target_acl"])
    thr = me_n["pooled"] + 2 * me_n["pooled_boot_sd"]
    gate("target", "meniscus compartment discrimination", thr,
         f"null pooled {me_n['pooled']:.4f} + 2 SD (plan constant {PLAN['target_meniscus']})",
         me_m["pooled"], me_m["pooled"] >= thr, f"per-fold mean {me_m['mean']:.4f}; n={me_m['n']}")
    gate("target", "per-finding discrimination", PLAN["target_disc"], "plan", disc_m,
         disc_m >= PLAN["target_disc"])

    print("\nTHE CARD" + (f"   [{partial}, partial result]" if partial else ""))
    print(f"  {'section':<14}{'gate':<40}{'threshold':>10}{'measured':>10}  result")
    for r in rows:
        t = "-" if r["threshold"] is None else (f"{r['threshold']:.4f}"
                                                if isinstance(r["threshold"], float) else str(r["threshold"]))
        v = "-" if r["measured"] is None else (f"{r['measured']:.4f}"
                                               if isinstance(r["measured"], float) else str(r["measured"]))
        print(f"  {r['section']:<14}{r['gate']:<40}{t:>10}{v:>10}  {r['result']}")
        print(f"  {'':<14}  threshold from: {r['source']}" + (f"   [{r['note']}]" if r["note"] else ""))

    hard_fail = [r["gate"] for r in rows if r["section"] == "hard" and r["result"].startswith("FAIL")]
    anti_fail = [r["gate"] for r in rows if r["section"] == "anti-shortcut" and r["result"].startswith("FAIL")]
    print(f"\n  hard gates failing: {hard_fail or 'none'}")
    print(f"  anti-shortcut failing: {anti_fail or 'none'}")
    if partial:
        print(f"  {partial}: run all five folds before acting on this card")

    card.update(primary=dict(runs=A["runs"], folds=A["folds_present"], n_total=n_tot,
                             notes=A["notes"], model=sm, null=sn, paired_boot=pb,
                             disc=dict(model=disc_m, null=disc_n),
                             oa=dict(model=oa_m, null=oa_n), meniscus=dict(model=me_m, null=me_n),
                             within_site=dict(model=ws_m, null=ws_n),
                             within_language=dict(model=wl_m, null=wl_n), top_column=top,
                             burden_sweep=dict(model=bs_m, null=bs_n)),
                site=site, rows=rows)
    if args.out:
        op = args.out if os.path.isabs(args.out) else os.path.join(_REPO, args.out)
        json.dump(card, open(op, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        print(f"\nwrote {op}")


if __name__ == "__main__":
    main()
