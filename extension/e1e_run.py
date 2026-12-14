"""E1e (e1_config.md §13): reduct criterion = 1 - balanced leave-one-out error of GranW itself.
P5   : criterion 'ber0'  (same LOO granules/weights/ties as gamma^w_0; empty granule => error)
P5fb : criterion 'berfb' (LOO rule with the k0 fallback, i.e. GranW as deployed)
Everything else (17 real datasets, folds, delta grid, inner CV, search, classifier) is E1.
Writes e1e_out/<name>.csv with the E1 columns. e1_core.py is not modified (it is under E1_LOCK).

usage: python3 e1e_run.py [--workers N] [--smoke NAME SEED FOLD] [NAME ...]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import e1_core as C  # noqa: E402
import e1_run as R  # noqa: E402
from e1_data import all_loaders, HERE  # noqa: E402

OUT = HERE / "e1e_out"
OUT.mkdir(exist_ok=True)


def _bal_acc(T, y, thr, fallback):
    classes, oh, mass = C._masses(T, y, thr, loo=True, fallback=fallback, weighted=True)
    pred = C.argmax_lowest(mass)
    hit = (pred == np.argmax(oh, axis=1)) & (mass.sum(axis=1) > 0)   # empty granule => error
    return float(np.mean([hit[oh[:, k] > 0].mean() for k in range(oh.shape[1])]))


def ber0(T, y, thr):
    return _bal_acc(T, y, thr, fallback=False)


def berfb(T, y, thr):
    return _bal_acc(T, y, thr, fallback=True)


C.CRITERIA["ber0"] = ber0
C.CRITERIA["berfb"] = berfb
PIPES = {"P5": "ber0", "P5fb": "berfb"}


def tune(arr, y, tr, is_cat, Xdf, types, seed, fold):
    inner = StratifiedKFold(3, shuffle=True, random_state=seed * 100 + fold)   # same as E1
    score = {p: np.zeros(len(R.DELTAS)) for p in PIPES}
    for itr, iva in inner.split(arr[tr], y[tr]):
        a, b = tr[itr], tr[iva]
        sigma, _ = R._sigma(Xdf.iloc[a], types)
        S = C.build_S(arr[a], is_cat, sigma)
        labels = np.unique(y[a])
        for di, d in enumerate(R.DELTAS):
            for p, crit in PIPES.items():
                B, *_ = C.backward_search(S, y[a], d, crit)
                pred = C.granule_predict(arr[a], y[a], arr[b], B, is_cat, sigma, d, True)
                score[p][di] += C.metrics(y[b], pred, labels)[1]
        del S
    return {p: R.DELTAS[int(np.argmax(score[p]))] for p in PIPES}


def run_fold(name, group, X, y, types, seed, fold, tr, te):
    Xdf, arr, is_cat = R._prep(X, types)
    yv = np.asarray(y)
    base = {"dataset": name, "group": group, "seed": seed, "fold": fold, "n_attr": arr.shape[1]}
    t0 = time.perf_counter()
    dstar = tune(arr, yv, tr, is_cat, Xdf, types, seed, fold)
    t_tune = time.perf_counter() - t0
    sigma, _ = R._sigma(Xdf.iloc[tr], types)
    S = C.build_S(arr[tr], is_cat, sigma)
    labels = np.unique(yv[tr])
    rows = []
    for p, crit in PIPES.items():
        d = dstar[p]
        t1 = time.perf_counter()
        B, *_ = C.backward_search(S, yv[tr], d, crit)
        t_red = time.perf_counter() - t1
        t1 = time.perf_counter()
        pred = C.granule_predict(arr[tr], yv[tr], arr[te], B, is_cat, sigma, d, True)
        acc, gm, wr, f1 = C.metrics(yv[te], pred, labels)
        row = dict(base, method=p, delta=d, reduct=json.dumps(sorted(B)), reduct_size=len(B),
                   accuracy=acc, gmean=gm, worst_recall=wr, macro_f1=f1, time_tune_s=t_tune,
                   time_reduct_s=t_red, time_eval_s=time.perf_counter() - t1)
        row.update(R.diagnostics(S, yv[tr], d, B, crit))
        rows.append(row)
    del S
    return rows


def run_dataset(name, group, loader=None, only_block=None):
    warnings.filterwarnings("ignore")
    if loader is None:
        loader = {n: l for n, g, l in all_loaders()}[name]
    X, y, types = loader()
    f = OUT / f"{name}.csv"
    done = R.done_blocks(f)
    new = not f.exists()
    t_all = time.perf_counter()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=R.FIELDS)
        if new:
            w.writeheader()
        for seed in R.SEEDS:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(cv.split(X, y), 1):
                if (seed, fold) in done or (only_block and (seed, fold) != only_block):
                    continue
                for r in run_fold(name, group, X, y, types, seed, fold, tr, te):
                    w.writerow({k: r.get(k, "") for k in R.FIELDS})
                fh.flush()
    return name, time.perf_counter() - t_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", nargs=3, metavar=("NAME", "SEED", "FOLD"))
    a = ap.parse_args()
    L = {n: (g, l) for n, g, l in all_loaders() if g in ("A", "B")}
    if a.smoke:
        n, s, fo = a.smoke[0], int(a.smoke[1]), int(a.smoke[2])
        print(run_dataset(n, L[n][0], L[n][1], only_block=(s, fo)))
        return
    names = a.names or list(L)
    big_first = sorted(names, key=lambda n: -(len(L[n][1]()[0]) ** 2))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_dataset, n, L[n][0]) for n in big_first]
        for fu in as_completed(futs):
            n, t = fu.result()
            print(f"DONE {n} {t/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
