"""E1p runner (e1p_config.md): every external method rerun on the table WITHOUT the global min-max of
e1_run._prep (continuous columns raw; each method scales on its own training rows only). Same outer and inner folds.
Output: e1p_out/<name>__s<seed>.csv (tuned, @B4, untuned) and e1p_out/lenz/<name>.csv; reruns skip finished blocks.
usage: python3 e1p_run.py [--workers N] [--smoke NAME SEED FOLD] [NAME ...]"""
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
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("E1P_OUT", str(HERE / "e1p_out")))
(OUT / "lenz").mkdir(parents=True, exist_ok=True)
TUNED = ["kNN_T", "SVM_T", "SVM_bal_T", "SMOTE_kNN_T", "SMOTE_SVM_T", "MICE_SMOTE_SVM_T", "kNN_polar_T", "SVM_polar_T"]
B4 = ["SVM_bal_T", "SMOTE_SVM_T", "kNN_T"]
UNTUNED = ["kNN", "SVM", "SVM_bal", "SMOTE_kNN", "SMOTE_SVM", "MICE_SMOTE_SVM", "IFROWANN"]   # polar: e1n
FIELDS = ["dataset", "group", "seed", "fold", "source", "method", "config", "reduct", "reduct_size", "accuracy",
          "gmean", "worst_recall", "macro_f1", "time_tune_s", "time_eval_s"]


def setup():
    """Import path + switch off the global min-max (continuous columns raw)."""
    __import__("e1_run")                                 # sets the import path of the shared helpers
    import mar_avg
    from r020_const_rerun import patch
    mar_avg.patch()                                      # group-C MAR as reported: average ranks (e1h)
    patch()


def done_blocks(f):
    if not f.exists():
        return set()
    with open(f) as fh:
        return {(int(r["seed"]), int(r["fold"])) for r in csv.DictReader(fh)}


def block_rows(name, group, X, y, types, seed, fold, tr, te):
    import e1_run as R
    import e1b_baselines as Bl
    Xdf, arr, is_cat = R._prep(X, types)
    cols, yv, is_cat = list(Xdf.columns), np.asarray(y), np.array(is_cat)
    base = dict(dataset=name, group=group, seed=seed, fold=fold)
    rows = []
    Bl.MODELS = TUNED
    for r in Bl.run_fair_baselines(arr, yv, tr, te, is_cat, types, cols, seed, fold):
        rows.append(dict(base, source="e1b_out", **r, reduct="all", reduct_size=arr.shape[1]))
    src = (HERE / "e1h" / "e1_out" if name.endswith("_MAR") else
           HERE / ("e1b_out_full" if group == "D" else "e1_out")) / f"{name}.csv"
    p4 = pd.read_csv(src)
    B = sorted(json.loads(p4[(p4.method == "P4") & (p4.seed == seed) & (p4.fold == fold)].reduct.iloc[0]))
    Bl.MODELS = B4
    for r in Bl.run_fair_baselines(arr[:, B], yv, tr, te, is_cat[B], {cols[i]: types[cols[i]] for i in B},
                                   [cols[i] for i in B], seed, fold):
        rows.append(dict(base, source="e1c_out", **dict(r, method=r["method"] + "@B4"), reduct=json.dumps(B),
                         reduct_size=len(B)))
    if group != "D":
        for r in R.run_baselines(Xdf, arr, yv, tr, te, is_cat, types, seed):
            if r["method"] in UNTUNED:
                rows.append(dict(base, source="e1_out", **r))
    else:                                  # group D: IFROWANN as in e1b_ifrowann_d.py (stored in e1b_out)
        import e1_core as C
        from baseline_ifrowann_faithful import ifrowann_best_predict, compute_sigma_and_range
        _, ranges = compute_sigma_and_range(Xdf.iloc[tr], types)
        cnt = np.unique(yv[tr], return_counts=True)[1]
        t0 = time.perf_counter()
        pr = np.asarray(ifrowann_best_predict(Xdf.iloc[tr], pd.Series(yv[tr], index=Xdf.index[tr]), Xdf.iloc[te],
                                              list(range(arr.shape[1])), ranges, types, cnt.max() / cnt.min()))
        acc, gm, wr, f1 = C.metrics(yv[te], pr, np.unique(yv[tr]))
        rows.append(dict(base, source="e1b_out", method="IFROWANN", reduct="all", reduct_size=arr.shape[1],
                         accuracy=acc, gmean=gm, worst_recall=wr, macro_f1=f1, time_eval_s=time.perf_counter() - t0))
    return rows


def run_task(name, group, seed, only_fold=None):
    warnings.filterwarnings("ignore")
    setup()
    from e1b_data import all_loaders_b
    X, y, types = {n: ld for n, g, ld in all_loaders_b()}[name]()
    f = OUT / f"{name}__s{seed}.csv"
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
                w.writerow({k: r.get(k, "") for k in FIELDS})
            fh.flush()
    return time.perf_counter() - t0


def run_lenz(name):
    warnings.filterwarnings("ignore")
    setup()
    import e1d_lenz as ED
    ED.OUT = OUT / "lenz"
    return ED.run_dataset(name)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", nargs=3, metavar=("NAME", "SEED", "FOLD"))
    a = ap.parse_args()
    setup()
    from e1b_data import all_loaders_b
    L = {n: g for n, g, l in all_loaders_b()}
    if a.smoke:
        n, s, fo = a.smoke
        print(run_task(n, L[n], int(s), int(fo)))
        return
    names = a.names or list(L)
    cost = {n: (260 if n == "Cylinder_Bands" else 1) for n in names}    # MICE on Cylinder Bands dominates
    tasks = sorted(((n, s) for n in names for s in range(42, 47)), key=lambda t: -cost[t[0]])
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_task, n, L[n], s): (n, s) for n, s in tasks}
        futs.update({ex.submit(run_lenz, n): (n, "lenz") for n in names})
        for fu in as_completed(futs):
            try:
                print(f"DONE {futs[fu]} {fu.result()/60:.1f} min", flush=True)
            except Exception as e:     # report and keep the other tasks running
                print(f"FAILED {futs[fu]}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
