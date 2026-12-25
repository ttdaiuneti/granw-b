"""E1o runner (e1o_config.md): three further checks of OEFRSI+GranW on the folds of E1j.
  log2     : logarithm base 2 in Eqs. 18-19 (OFI and SIG divided by ln 2), retuned jointly as in E1l
  rowperm  : V0 with the configuration E1j chose per block, outer-training rows permuted (r = 0 identity, 1..3)
  codeperm : V7 with the configuration E1l chose per block, nominal codes permuted (r = 0 identity, 1..3)
One CSV per (dataset, seed, check) in e1o_out/; reruns skip finished blocks.
usage: python3 e1o_run.py [--workers N] [--checks C ...] [--smoke NAME SEED FOLD CHECK] [NAME ...]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import ast  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import e1_core as C  # noqa: E402
import e1j_reducers as RD  # noqa: E402
import e1j_run as J  # noqa: E402   (helpers only; its output folder is not written)
import e1l_oefrsi_variants as V  # noqa: E402
from e1_data import all_loaders, HERE  # noqa: E402

OUT = Path(os.environ.get("E1O_OUT", str(HERE / "e1o_out")))
OUT.mkdir(exist_ok=True)
CHECKS = ["log2", "rowperm", "codeperm"]
NPERM = 3
FIELDS = ["dataset", "group", "seed", "fold", "check", "perm", "method", "reducer_cfg", "clf_cfg", "reduct",
          "reduct_size", "n_attr", "empty_reduct", "accuracy", "gmean", "worst_recall", "macro_f1",
          "time_tune_s", "time_reduct_s"]
LN2 = np.log(2.0)


class OEFRSILog2(RD.OEFRSI):
    """V8: base-2 logarithms; every self-information (and so every SIG) is the natural one divided by ln 2."""

    def ofi(self, d):
        return super().ofi(d) / LN2


def finish(B, n_attr):
    empty = len(B) == 0
    if empty:                                  # as in E1j: the classifier uses every attribute
        B = list(range(n_attr))
    return sorted(int(b) for b in B), empty


def reduce_log2(cfg, arr_rows, y_rows, is_cat, seed):
    t0 = time.perf_counter()
    _, Z, _, _ = J.imputed(arr_rows, is_cat, seed)
    kf, dl = cfg
    B, empty = finish(OEFRSILog2(Z, y_rows, is_cat, kf * len(y_rows), dl).select(), arr_rows.shape[1])
    return B, empty, time.perf_counter() - t0


def fold_log2(name, group, Xdf, arr, is_cat, types, y, seed, fold, tr, te):
    """Same as e1l_run.run_fold, with the base-2 reducer."""
    cols = list(Xdf.columns)
    grid, deltas = J.OEF_GRID, J.DELTAS
    inner = list(StratifiedKFold(3, shuffle=True, random_state=seed * 100 + fold).split(arr[tr], y[tr]))
    t0 = time.perf_counter()
    score = np.zeros((len(grid), len(deltas)))
    for itr, iva in inner:
        a, b = tr[itr], tr[iva]
        labels = np.unique(y[a])
        for ri, rcfg in enumerate(grid):
            B, _, _ = reduce_log2(rcfg, arr[a], y[a], is_cat, seed)
            for ci, dg in enumerate(deltas):
                pr = J.evaluate("GranW", dg, B, Xdf, arr, is_cat, types, cols, y, a, b, seed)
                score[ri, ci] += C.metrics(y[b], pr, labels)[1]
    t_tune = time.perf_counter() - t0
    ri, ci = np.unravel_index(int(np.argmax(score)), score.shape)
    B, empty, t_red = reduce_log2(grid[ri], arr[tr], y[tr], is_cat, seed)
    pred = J.evaluate("GranW", deltas[ci], B, Xdf, arr, is_cat, types, cols, y, tr, te, seed)
    acc, gm, wr, f1 = C.metrics(y[te], pred, np.unique(y[tr]))
    return [dict(dataset=name, group=group, seed=seed, fold=fold, check="log2", perm=0, method="OEFRSI+GranW",
                 reducer_cfg=str(grid[ri]), clf_cfg=str(deltas[ci]), reduct=json.dumps(B), reduct_size=len(B),
                 n_attr=arr.shape[1], empty_reduct=empty, accuracy=acc, gmean=gm, worst_recall=wr, macro_f1=f1,
                 time_tune_s=t_tune, time_reduct_s=t_red)]


def chosen(check, name, seed, fold):
    """(k fraction, delta, delta_G) chosen for this block by E1j (V0) or by E1l (V7)."""
    if check == "rowperm":
        t = pd.read_csv(HERE / "e1j_out" / f"{name}__s{seed}.csv")
        t = t[(t.method == "OEFRSI+GranW") & (t.fold == fold)]
    else:
        t = pd.read_csv(HERE / "e1l_out" / f"{name}__s{seed}__nominal_ordinal.csv")
        t = t[t.fold == fold]
    assert len(t) == 1, (check, name, seed, fold)
    r = t.iloc[0]
    kf, dl = ast.literal_eval(r.reducer_cfg)
    return (kf, dl), float(r.clf_cfg), r


def permute_codes(Z, is_cat, rng):
    """Each nominal attribute: its distinct (imputed) codes are mapped to a random permutation of themselves."""
    Z = Z.copy()
    for a in np.where(is_cat)[0]:
        vals = np.unique(Z[:, a])
        perm = rng.permutation(vals)
        Z[:, a] = perm[np.searchsorted(vals, Z[:, a])]
    return Z


def fold_perm(check, name, group, Xdf, arr, is_cat, types, y, seed, fold, tr, te):
    cols = list(Xdf.columns)
    (kf, dl), dg, ref = chosen(check, name, seed, fold)
    rows = []
    for r in range(NPERM + 1):
        t0 = time.perf_counter()
        base = 10000 if check == "rowperm" else 20000
        rng = np.random.default_rng(base * seed + 100 * fold + r)
        if check == "rowperm":
            p = np.arange(len(tr)) if r == 0 else rng.permutation(len(tr))
            _, Z, _, _ = J.imputed(arr[tr][p], is_cat, seed)
            Bsel = RD.OEFRSI(Z, y[tr][p], is_cat, kf * len(tr), dl).select()
        else:
            _, Z, _, _ = J.imputed(arr[tr], is_cat, seed)
            if r > 0:
                Z = permute_codes(Z, is_cat, rng)
            Zo, ic = V.ordinal_view(Z, is_cat)
            Bsel = RD.OEFRSI(Zo, y[tr], ic, kf * len(tr), dl).select()
        B, empty = finish(Bsel, arr.shape[1])
        t_red = time.perf_counter() - t0
        pred = J.evaluate("GranW", dg, B, Xdf, arr, is_cat, types, cols, y, tr, te, seed)
        acc, gm, wr, f1 = C.metrics(y[te], pred, np.unique(y[tr]))
        if r == 0:                            # identity must reproduce the locked block exactly
            assert json.loads(ref.reduct) == B and abs(gm - ref.gmean) < 1e-12, (check, name, seed, fold, B)
        rows.append(dict(dataset=name, group=group, seed=seed, fold=fold, check=check, perm=r,
                         method="OEFRSI+GranW", reducer_cfg=str((kf, dl)), clf_cfg=str(dg), reduct=json.dumps(B),
                         reduct_size=len(B), n_attr=arr.shape[1], empty_reduct=empty, accuracy=acc, gmean=gm,
                         worst_recall=wr, macro_f1=f1, time_tune_s=0.0, time_reduct_s=t_red))
    return rows


def run_task(name, group, seed, check, only_fold=None):
    warnings.filterwarnings("ignore")
    import e1_run as R
    X, y, types = {n: ld for n, g, ld in all_loaders()}[name]()
    Xdf, arr, is_cat = R._prep(X, types)
    is_cat = np.array(is_cat)
    yv = np.asarray(y)
    f = OUT / f"{name}__s{seed}__{check}.csv"
    done = J.done_blocks(f)
    new = not f.exists()
    t_all = time.perf_counter()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            if (seed, fold) in done or (only_fold and fold != only_fold):
                continue
            if check == "log2":
                rows = fold_log2(name, group, Xdf, arr, is_cat, types, yv, seed, fold, tr, te)
            else:
                rows = fold_perm(check, name, group, Xdf, arr, is_cat, types, yv, seed, fold, tr, te)
            for r in rows:
                w.writerow(r)
            fh.flush()
    return time.perf_counter() - t_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--checks", nargs="*", default=CHECKS)
    ap.add_argument("--smoke", nargs=4, metavar=("NAME", "SEED", "FOLD", "CHECK"))
    a = ap.parse_args()
    L = {n: g for n, g, l in all_loaders() if g in ("A", "B")}
    if a.smoke:
        n, s, fo, c = a.smoke
        print(run_task(n, L[n], int(s), c, int(fo)))
        return
    names = a.names or list(L)
    sizes = {n: len(l()[0]) ** 2 * l()[0].shape[1] for n, g, l in all_loaders() if n in names}
    tasks = sorted(((n, s, c) for n in names for s in J.SEEDS for c in a.checks), key=lambda t: -sizes[t[0]])
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_task, n, L[n], s, c): (n, s, c) for n, s, c in tasks}
        for fu in as_completed(futs):
            try:
                print(f"DONE {futs[fu]} {fu.result()/60:.1f} min", flush=True)
            except Exception as e:     # report and keep the other tasks running
                print(f"FAILED {futs[fu]}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
