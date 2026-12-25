"""E1l runner (e1l_config.md): OEFRSI+GranW under each reading of the source, retuned jointly per reading on the
same folds as E1j. One CSV per (dataset, seed, variant) in e1l_out/; reruns skip finished blocks.

usage: python3 e1l_run.py [--workers N] [--variants V ...] [--smoke NAME SEED FOLD VARIANT] [NAME ...]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import e1_core as C  # noqa: E402
import e1j_run as J  # noqa: E402   (helpers only: imputed, evaluate, grids; its output folder is not written)
import e1l_oefrsi_variants as V  # noqa: E402
from e1_data import all_loaders, HERE  # noqa: E402

OUT = Path(os.environ.get("E1L_OUT", str(HERE / "e1l_out")))
OUT.mkdir(exist_ok=True)
FIELDS = ["dataset", "group", "seed", "fold", "variant", "method", "reducer_cfg", "clf_cfg", "reduct",
          "reduct_size", "n_attr", "empty_reduct", "accuracy", "gmean", "worst_recall", "macro_f1",
          "time_tune_s", "time_reduct_s"]


def reduce_v(variant, cfg, arr_rows, y_rows, is_cat, seed):
    t0 = time.perf_counter()
    _, Z, _, _ = J.imputed(arr_rows, is_cat, seed)
    kf, dl = cfg
    B = V.select(Z, y_rows, is_cat, kf * len(y_rows), dl, variant)
    empty = len(B) == 0
    if empty:                      # as in E1j: the classifier uses every attribute
        B = list(range(arr_rows.shape[1]))
    return sorted(int(b) for b in B), empty, time.perf_counter() - t0


def run_fold(name, group, Xdf, arr, is_cat, types, y, seed, fold, tr, te, variant):
    cols = list(Xdf.columns)
    grid, deltas = J.OEF_GRID, J.DELTAS
    inner = list(StratifiedKFold(3, shuffle=True, random_state=seed * 100 + fold).split(arr[tr], y[tr]))
    t0 = time.perf_counter()
    score = np.zeros((len(grid), len(deltas)))
    for itr, iva in inner:
        a, b = tr[itr], tr[iva]
        labels = np.unique(y[a])
        for ri, rcfg in enumerate(grid):
            B, _, _ = reduce_v(variant, rcfg, arr[a], y[a], is_cat, seed)
            for ci, dg in enumerate(deltas):
                pr = J.evaluate("GranW", dg, B, Xdf, arr, is_cat, types, cols, y, a, b, seed)
                score[ri, ci] += C.metrics(y[b], pr, labels)[1]
    t_tune = time.perf_counter() - t0
    ri, ci = np.unravel_index(int(np.argmax(score)), score.shape)
    B, empty, t_red = reduce_v(variant, grid[ri], arr[tr], y[tr], is_cat, seed)
    pred = J.evaluate("GranW", deltas[ci], B, Xdf, arr, is_cat, types, cols, y, tr, te, seed)
    acc, gm, wr, f1 = C.metrics(y[te], pred, np.unique(y[tr]))
    return dict(dataset=name, group=group, seed=seed, fold=fold, variant=variant, method="OEFRSI+GranW",
                reducer_cfg=str(grid[ri]), clf_cfg=str(deltas[ci]), reduct=json.dumps(B), reduct_size=len(B),
                n_attr=arr.shape[1], empty_reduct=empty, accuracy=acc, gmean=gm, worst_recall=wr, macro_f1=f1,
                time_tune_s=t_tune, time_reduct_s=t_red)


def run_task(name, group, seed, variant, only_fold=None):
    warnings.filterwarnings("ignore")
    import e1_run as R
    X, y, types = {n: l for n, g, l in all_loaders()}[name]()
    Xdf, arr, is_cat = R._prep(X, types)
    is_cat = np.array(is_cat)
    yv = np.asarray(y)
    f = OUT / f"{name}__s{seed}__{variant}.csv"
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
            w.writerow(run_fold(name, group, Xdf, arr, is_cat, types, yv, seed, fold, tr, te, variant))
            fh.flush()
    return time.perf_counter() - t_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--variants", nargs="*", default=V.VARIANTS)
    ap.add_argument("--smoke", nargs=4, metavar=("NAME", "SEED", "FOLD", "VARIANT"))
    a = ap.parse_args()
    L = {n: g for n, g, l in all_loaders() if g in ("A", "B")}
    if a.smoke:
        n, s, fo, v = a.smoke
        print(run_task(n, L[n], int(s), v, int(fo)))
        return
    names = a.names or list(L)
    sizes = {n: len(l()[0]) ** 2 * l()[0].shape[1] for n, g, l in all_loaders() if n in names}
    tasks = sorted(((n, s, v) for n in names for s in J.SEEDS for v in a.variants), key=lambda t: -sizes[t[0]])
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_task, n, L[n], s, v): (n, s, v) for n, s, v in tasks}
        for fu in as_completed(futs):
            try:
                print(f"DONE {futs[fu]} {fu.result()/60:.1f} min", flush=True)
            except Exception as e:     # report and keep the other tasks running
                print(f"FAILED {futs[fu]}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
