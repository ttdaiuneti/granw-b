"""E1 runner (config: e1_config.md). One CSV per dataset in e1_out/, appended one
(seed, fold) block at a time; rerunning skips finished blocks.

usage: python3 e1_run.py [--workers N] [--smoke NAME SEED FOLD] [NAME ...]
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
from e1_data import all_loaders, HERE  # noqa: E402

OUT = HERE / "e1_out"
OUT.mkdir(exist_ok=True)
SEEDS = [42, 43, 44, 45, 46]
DELTAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
PIPELINES = {"P1": ("soft", False), "P2": ("soft", True), "P3": ("w0", False),
             "P4": ("w0", True), "A1": ("wfb", True), "A2": ("wself", True)}
N_RANDOM = 30
FIELDS = ["dataset", "group", "seed", "fold", "method", "delta", "reduct", "reduct_size",
          "n_attr", "accuracy", "gmean", "worst_recall", "macro_f1", "time_tune_s",
          "time_reduct_s", "time_eval_s", "gw_A", "gw_B", "min_gw_k_B", "ber_loo",
          "min_recall_loo", "bound_ber_ok", "bound_recall_ok", "bound_worst_ok",
          "guarantee_ok", "bound_informative"]


def _prep(X, types):
    from baseline_ifrowann_faithful import preprocess_minmax
    Xp = preprocess_minmax(X, types)
    return Xp, Xp.values.astype(float), [types[c] == "categorical" for c in Xp.columns]


def _sigma(Xdf_tr, types):
    from baseline_ifrowann_faithful import compute_sigma_and_range
    sig, rng = compute_sigma_and_range(Xdf_tr, types)
    return [sig[c] for c in range(Xdf_tr.shape[1])], rng


def tune_deltas(arr, y, tr, is_cat, Xdf, types, seed, fold):
    """Inner 3-fold CV on the outer-training indices; returns {pipeline: delta*}."""
    inner = StratifiedKFold(3, shuffle=True, random_state=seed * 100 + fold)
    score = {p: np.zeros(len(DELTAS)) for p in PIPELINES}
    for itr, iva in inner.split(arr[tr], y[tr]):
        a, b = tr[itr], tr[iva]
        sigma, _ = _sigma(Xdf.iloc[a], types)
        S = C.build_S(arr[a], is_cat, sigma)
        labels = np.unique(y[a])
        for di, d in enumerate(DELTAS):
            for crit in ("soft", "w0", "wfb", "wself"):
                B, *_ = C.backward_search(S, y[a], d, crit)
                for p, (pc, wtd) in PIPELINES.items():
                    if pc != crit:
                        continue
                    pred = C.granule_predict(arr[a], y[a], arr[b], B, is_cat, sigma, d, wtd)
                    score[p][di] += C.metrics(y[b], pred, labels)[1]
        del S
    return {p: DELTAS[int(np.argmax(score[p]))] for p in PIPELINES}


def diagnostics(S, ytr, delta, B, crit):
    m = S.shape[0]
    thr = delta * m - C.TOL
    TA = S.sum(axis=0, dtype=np.float64)
    TB = S[B].sum(axis=0, dtype=np.float64)
    gA = C.gamma_w0(TA, ytr, thr)
    gk = C.per_class_gamma_w0(TB, ytr, thr)
    gB = float(np.mean(gk))
    rec = C.loo_recalls(TB, ytr, thr)
    ber = 1 - float(np.mean(rec))
    ok_rec = all(1 - r <= 2 * (1 - g) + 1e-12 for r, g in zip(rec, gk))
    return {"gw_A": gA, "gw_B": gB, "min_gw_k_B": min(gk), "ber_loo": ber,
            "min_recall_loo": min(rec), "bound_ber_ok": ber <= 2 * (1 - gB) + 1e-12,
            "bound_recall_ok": ok_rec, "bound_worst_ok": min(rec) >= 2 * min(gk) - 1 - 1e-12,
            "guarantee_ok": (ber <= 2 * (1 - gA + C.EPS) + 1e-12) if crit == "w0" else "",
            "bound_informative": gB > 0.5}


# ----------------------------------------------------------------- external baselines
def _impute_scale(Xdf, tr, te, is_cat, kind, seed):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import MinMaxScaler
    A, Bm = Xdf.values[tr].astype(float), Xdf.values[te].astype(float)
    cat = np.array(is_cat)
    if kind == "mice":
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        imp = IterativeImputer(max_iter=10, random_state=seed)
        A2, B2 = imp.fit_transform(A), imp.transform(Bm)
    else:
        A2, B2 = A.copy(), Bm.copy()
        for mask, strat in ((~cat, "median"), (cat, "most_frequent")):
            if mask.any():
                imp = SimpleImputer(strategy=strat)
                A2[:, mask] = imp.fit_transform(A[:, mask])
                B2[:, mask] = imp.transform(Bm[:, mask])
    sc = MinMaxScaler().fit(A2)
    return sc.transform(A2), np.clip(sc.transform(B2), -1, 2)


def run_baselines(Xdf, arr, y, tr, te, is_cat, types, seed):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from imblearn.over_sampling import SMOTE
    from baseline_ifrowann_faithful import ifrowann_best_predict, compute_sigma_and_range
    from pp2_polar_encoding import polar_encode
    labels = np.unique(y[tr])
    allB = list(range(arr.shape[1]))
    rows = []

    def rec(method, fn):
        t0 = time.perf_counter()
        try:
            pred = fn()
            acc, gm, wr, f1 = C.metrics(y[te], pred, labels)
        except Exception as e:  # recorded, never silently dropped
            warnings.warn(f"{method} failed: {e}")
            acc = gm = wr = f1 = float("nan")
        rows.append({"method": method, "accuracy": acc, "gmean": gm, "worst_recall": wr,
                     "macro_f1": f1, "time_eval_s": time.perf_counter() - t0,
                     "reduct": json.dumps(allB), "reduct_size": len(allB)})

    Atr, Ate = _impute_scale(Xdf, tr, te, is_cat, "simple", seed)
    rec("kNN", lambda: KNeighborsClassifier(5).fit(Atr, y[tr]).predict(Ate))
    rec("SVM", lambda: SVC(kernel="rbf", gamma="scale").fit(Atr, y[tr]).predict(Ate))
    rec("SVM_bal", lambda: SVC(kernel="rbf", gamma="scale", class_weight="balanced").fit(Atr, y[tr]).predict(Ate))
    counts = np.unique(y[tr], return_counts=True)[1]
    kn = int(min(5, counts.min() - 1))

    def smote(A, clf):
        As, ys = SMOTE(k_neighbors=kn, random_state=seed).fit_resample(A, y[tr])
        return clf.fit(As, ys)
    rec("SMOTE_kNN", lambda: smote(Atr, KNeighborsClassifier(5)).predict(Ate))
    rec("SMOTE_SVM", lambda: smote(Atr, SVC(kernel="rbf", gamma="scale")).predict(Ate))
    Mtr, Mte = _impute_scale(Xdf, tr, te, is_cat, "mice", seed)
    rec("MICE_SMOTE_SVM", lambda: smote(Mtr, SVC(kernel="rbf", gamma="scale")).predict(Mte))
    Ptr, Pte = polar_encode(Xdf.iloc[tr], Xdf.iloc[te], allB, types)
    rec("kNN_polar", lambda: KNeighborsClassifier(5).fit(Ptr, y[tr]).predict(Pte))
    rec("SVM_polar", lambda: SVC(kernel="rbf", gamma="scale").fit(Ptr, y[tr]).predict(Pte))
    _, ranges = compute_sigma_and_range(Xdf.iloc[tr], types)
    ir_tr = counts.max() / counts.min()
    import pandas as pd
    rec("IFROWANN", lambda: np.asarray(ifrowann_best_predict(
        Xdf.iloc[tr], pd.Series(y[tr], index=Xdf.index[tr]), Xdf.iloc[te], allB, ranges, types, ir_tr)))
    return rows


# ----------------------------------------------------------------- one fold
def run_fold(name, group, X, y, types, seed, fold, tr, te):
    Xdf, arr, is_cat = _prep(X, types)
    yv = np.asarray(y)
    base = {"dataset": name, "group": group, "seed": seed, "fold": fold, "n_attr": arr.shape[1]}
    t0 = time.perf_counter()
    dstar = tune_deltas(arr, yv, tr, is_cat, Xdf, types, seed, fold)
    t_tune = time.perf_counter() - t0
    sigma, _ = _sigma(Xdf.iloc[tr], types)
    S = C.build_S(arr[tr], is_cat, sigma)
    labels = np.unique(yv[tr])
    rows, red_cache = [], {}
    for p, (crit, wtd) in PIPELINES.items():
        d = dstar[p]
        key = (crit, d)
        if key not in red_cache:
            t1 = time.perf_counter()
            B, *_ = C.backward_search(S, yv[tr], d, crit)
            red_cache[key] = (B, time.perf_counter() - t1)
        B, t_red = red_cache[key]
        t1 = time.perf_counter()
        pred = C.granule_predict(arr[tr], yv[tr], arr[te], B, is_cat, sigma, d, wtd)
        acc, gm, wr, f1 = C.metrics(yv[te], pred, labels)
        row = dict(base, method=p, delta=d, reduct=json.dumps(sorted(B)), reduct_size=len(B),
                   accuracy=acc, gmean=gm, worst_recall=wr, macro_f1=f1, time_tune_s=t_tune,
                   time_reduct_s=t_red, time_eval_s=time.perf_counter() - t1)
        if wtd:
            row.update(diagnostics(S, yv[tr], d, B, crit))
        rows.append(row)
    # size-matched controls for P4
    d4 = dstar["P4"]
    B4 = red_cache[("w0", d4)][0]
    k = len(B4)
    m = arr.shape[1]
    rng = np.random.default_rng(seed * 1000 + fold)
    sm = []
    for _ in range(N_RANDOM):
        Br = sorted(rng.choice(m, size=k, replace=False).tolist())
        pr = C.granule_predict(arr[tr], yv[tr], arr[te], Br, is_cat, sigma, d4, True)
        sm.append(C.metrics(yv[te], pr, labels))
    sm = np.array(sm)
    rows.append(dict(base, method="SM_random", delta=d4, reduct="", reduct_size=k,
                     accuracy=sm[:, 0].mean(), gmean=sm[:, 1].mean(), worst_recall=sm[:, 2].mean(),
                     macro_f1=sm[:, 3].mean()))
    thr = d4 * m - C.TOL
    TA = S.sum(axis=0, dtype=np.float64)
    imp = np.array([C.gamma_soft(TA - S[a], yv[tr], thr) for a in range(m)])
    Btop = sorted(np.argsort(imp, kind="stable")[:k].tolist())
    pr = C.granule_predict(arr[tr], yv[tr], arr[te], Btop, is_cat, sigma, d4, True)
    acc, gm, wr, f1 = C.metrics(yv[te], pr, labels)
    rows.append(dict(base, method="SM_topk_soft", delta=d4, reduct=json.dumps(Btop), reduct_size=k,
                     accuracy=acc, gmean=gm, worst_recall=wr, macro_f1=f1))
    del S
    for r in run_baselines(Xdf, arr, yv, tr, te, is_cat, types, seed):
        rows.append(dict(base, **r))
    return rows


def done_blocks(f):
    if not f.exists():
        return set()
    with open(f) as fh:
        return {(int(r["seed"]), int(r["fold"])) for r in csv.DictReader(fh)}


def run_dataset(name, group, loader=None, only_block=None):
    warnings.filterwarnings("ignore")
    if loader is None:
        loader = {n: l for n, g, l in all_loaders()}[name]
    X, y, types = loader()
    f = OUT / f"{name}.csv"
    done = done_blocks(f)
    new = not f.exists()
    t_all = time.perf_counter()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for seed in SEEDS:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(cv.split(X, y), 1):
                if (seed, fold) in done or (only_block and (seed, fold) != only_block):
                    continue
                rows = run_fold(name, group, X, y, types, seed, fold, tr, te)
                for r in rows:
                    w.writerow({k: r.get(k, "") for k in FIELDS})
                fh.flush()
    return name, time.perf_counter() - t_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", nargs=3, metavar=("NAME", "SEED", "FOLD"))
    a = ap.parse_args()
    L = {n: (g, l) for n, g, l in all_loaders()}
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
