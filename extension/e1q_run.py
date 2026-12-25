"""E1q runner (e1q_config.md): groups C and D under two further realisations of the injected missingness
(injection seeds 2027, 2028). Same outer folds (seeds 42-46), inner folds, grids and code as the locked runs;
external methods without the global min-max, as in E1p.
Per block: the COFRS/GranW pipelines (R.run_fold for group C, e1b_run.cofrs_rows for group D), the eight tuned
external methods (e1b_baselines.run_fair_baselines), IFROWANN (group C: untuned list of R.run_baselines; group D:
as e1b_ifrowann_d.py), and Lenz et al. (e1d_lenz.run_dataset).
Output: e1q_out/r<inj>/<name>__s<seed>.csv and e1q_out/r<inj>/lenz/<name>.csv; reruns skip finished blocks.
usage: python3 e1q_run.py [--workers N] [--inj 2027 2028] [--smoke INJ NAME SEED FOLD] [NAME ...]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse  # noqa: E402
import csv  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("E1Q_OUT", str(HERE / "e1q_out")))
TUNED = ["kNN_T", "SVM_T", "SVM_bal_T", "SMOTE_kNN_T", "SMOTE_SVM_T", "MICE_SMOTE_SVM_T", "kNN_polar_T", "SVM_polar_T"]
FIELDS = ["dataset", "group", "inj", "seed", "fold", "source", "method", "config", "delta", "reduct", "reduct_size",
          "accuracy", "gmean", "worst_recall", "macro_f1", "time_tune_s", "time_reduct_s", "time_eval_s"]


def setup(inj):
    __import__("e1_run")                                 # import path of the shared helpers
    import e1q_inject
    from r020_const_rerun import patch
    e1q_inject.patch(inj)                                # injection seed `inj`, MAR with average ranks
    patch()                                              # no global min-max (as E1p)


def loaders():
    from e1b_data import all_loaders_b
    return {n: (g, ld) for n, g, ld in all_loaders_b() if g in ("C", "D")}


def done_blocks(f):
    if not f.exists():
        return set()
    with open(f) as fh:
        return {(int(r["seed"]), int(r["fold"])) for r in csv.DictReader(fh)}


def block_rows(name, group, X, y, types, seed, fold, tr, te):
    import e1_run as R
    import e1b_baselines as Bl
    import e1b_run as BR
    Xdf, arr, is_cat = R._prep(X, types)
    cols, yv, is_cat = list(Xdf.columns), np.asarray(y), np.array(is_cat)
    rows = []
    main = BR.cofrs_rows(name, group, X, y, types, seed, fold, tr, te) if group == "D" else \
        R.run_fold(name, group, X, y, types, seed, fold, tr, te)          # group C: includes the untuned list
    rows += [dict(r, source="main") for r in main
             if r["method"] in ("P1", "P2", "P3", "P4", "A1", "A2", "SM_random", "SM_topk_soft")]
    rows += [dict(r, source="ifrowann") for r in main if r["method"] == "IFROWANN"]
    Bl.MODELS = TUNED
    for r in Bl.run_fair_baselines(arr, yv, tr, te, is_cat, types, cols, seed, fold):
        rows.append(dict(r, source="tuned", reduct="all", reduct_size=arr.shape[1]))
    if group == "D":                                     # as e1b_ifrowann_d.py / e1p_run.py
        import e1_core as C
        from baseline_ifrowann_faithful import ifrowann_best_predict, compute_sigma_and_range
        _, ranges = compute_sigma_and_range(Xdf.iloc[tr], types)
        cnt = np.unique(yv[tr], return_counts=True)[1]
        t0 = time.perf_counter()
        pr = np.asarray(ifrowann_best_predict(Xdf.iloc[tr], pd.Series(yv[tr], index=Xdf.index[tr]), Xdf.iloc[te],
                                              list(range(arr.shape[1])), ranges, types, cnt.max() / cnt.min()))
        acc, gm, wr, f1 = C.metrics(yv[te], pr, np.unique(yv[tr]))
        rows.append(dict(source="ifrowann", method="IFROWANN", reduct="all", reduct_size=arr.shape[1], accuracy=acc,
                         gmean=gm, worst_recall=wr, macro_f1=f1, time_eval_s=time.perf_counter() - t0))
    base = dict(dataset=name, group=group, seed=seed, fold=fold)
    return [dict(r, **base) for r in rows]


def run_task(inj, name, seed, only_fold=None):
    warnings.filterwarnings("ignore")
    setup(inj)
    group, ld = loaders()[name]
    X, y, types = ld()
    d = OUT / f"r{inj}"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}__s{seed}.csv"
    done = done_blocks(f)
    new = not f.exists()
    t0 = time.perf_counter()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            if (seed, fold) in done or (only_fold and fold != only_fold):
                continue
            for r in block_rows(name, group, X, y, types, seed, fold, tr, te):
                w.writerow({k: r.get(k, "") for k in FIELDS} | {"inj": inj})
            fh.flush()
    return time.perf_counter() - t0


def run_lenz(inj, name):
    warnings.filterwarnings("ignore")
    setup(inj)
    import e1d_lenz as ED
    ED.OUT = OUT / f"r{inj}" / "lenz"
    ED.OUT.mkdir(parents=True, exist_ok=True)
    return ED.run_dataset(name)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--inj", type=int, nargs="+", default=[2027, 2028])
    ap.add_argument("--smoke", nargs=4, metavar=("INJ", "NAME", "SEED", "FOLD"))
    a = ap.parse_args()
    if a.smoke:
        i, n, s, fo = a.smoke
        print(run_task(int(i), n, int(s), int(fo)))
        return
    for i in a.inj:                                      # generate every injected table before any worker starts
        setup(i)
        for g, ld in loaders().values():
            ld()
    setup(a.inj[0])
    names = a.names or list(loaders())
    tasks = [(i, n, s) for i in a.inj for n in names for s in range(42, 47)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_task, i, n, s): (i, n, s) for i, n, s in tasks}
        futs.update({ex.submit(run_lenz, i, n): (i, n, "lenz") for i in a.inj for n in names})
        for fu in as_completed(futs):
            try:
                print(f"DONE {futs[fu]} {fu.result()/60:.1f} min", flush=True)
            except Exception as e:     # report and keep the other tasks running
                print(f"FAILED {futs[fu]}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
