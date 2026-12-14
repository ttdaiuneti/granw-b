"""Reduct search with the soft dependency degree (best-improvement backward elimination with
tolerance and degeneracy floor) and the inner tuning of delta, used as a library by the
experiment scripts in extension/. The similarity and gamma_soft come from cofrs_code/."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import recall_score

CODE_DIR = Path(__file__).resolve().parent / "cofrs_code"
import netcache  # noqa: E402,F401  (local copies of the UCI files, uci_cache/)
sys.path.insert(0, str(CODE_DIR))

from prototype_medical_compare import (  # noqa: E402
    preprocess_minmax,
    compute_R_J,
    compute_sigma_and_range,
    compute_gamma_soft,
    load_hepatitis,
    load_horse_colic,
    DELTAS,
)
from datasets import load_hypothyroid  # noqa: E402


# ---------------------------------------------------------------------------
# The one substantive change: class-balanced (macro-averaged) soft dependency.
# ---------------------------------------------------------------------------
def compute_gamma_soft_balanced(R: np.ndarray, y: pd.Series, delta: float) -> float:
    """gamma_soft^bal(B) = mean over CLASSES of (mean over objects in that class
    of soft consistency), vs. vanilla compute_gamma_soft which is a mean over
    OBJECTS directly (so majority-class objects dominate under imbalance).
    Empty-granule convention (consistency=0) preserved per idea_frame.md.
    """
    yv = y.values
    classes = np.unique(yv)
    class_avgs = []
    for k in classes:
        idx_k = np.where(yv == k)[0]
        if len(idx_k) == 0:
            continue
        total_k = 0.0
        for i in idx_k:
            g = np.where(R[i] >= delta)[0]
            if len(g) == 0:
                continue
            w = R[i, g]
            den = np.sum(w)
            if den <= 1e-12:
                continue
            num = np.sum(w * (yv[g] == yv[i]).astype(float))
            total_k += num / den
        class_avgs.append(total_k / len(idx_k))
    return float(np.mean(class_avgs)) if class_avgs else 0.0


def greedy_reduct_JFRS_generic(X, y, sigma, delta, attr_types, gamma_fn,
                                epsilon: float = 0.001, mu_mode: str = "gaussian",
                                value_ranges=None, tau: float = 0.05):
    """M2-corrected backward-elimination loop (fixed gamma_A reference + tau degeneracy
    guard + best-improvement), parameterised by gamma_fn so gamma_soft and
    gamma_soft_balanced share one code path. Mirrors the restored
    prototype_medical_compare.py::greedy_reduct_JFRS, INCLUDING its Scache
    performance trick (precompute each attribute's masked term once, sum over the
    candidate subset) -- without it, best-improvement's full per-round scan recomputes
    compute_R_J from scratch for every candidate and is far too slow on Hypothyroid."""
    m_total = X.shape[1]
    n = len(X)
    arr = X.values.astype(float)
    cols = X.columns.tolist()
    Scache = {}
    for c in range(m_total):
        col = arr[:, c]
        ci = col[:, None]
        cj = col[None, :]
        both = (~np.isnan(ci)) & (~np.isnan(cj))
        if attr_types[cols[c]] == "categorical":
            sim = (ci == cj).astype(float)
        else:
            d = np.abs(ci - cj)
            if mu_mode == "linear":
                vr = (value_ranges or {}).get(c, 1.0)
                sim = (d == 0).astype(float) if vr <= 1e-12 else np.maximum(0.0, 1.0 - d / vr)
            else:
                s = sigma.get(c, 1.0)
                sim = (d == 0).astype(float) if s <= 1e-12 else np.exp(-(d ** 2) / (s ** 2))
        Scache[c] = np.where(both, sim, 0.0)

    def _R(subset):
        R = np.zeros((n, n), dtype=float)
        for c in subset:
            R += Scache[c]
        return R / m_total

    B = list(range(m_total))
    gamma_full = gamma_fn(_R(B), y, delta)
    gamma_best = gamma_full
    improved = True
    while improved and len(B) > 1:
        improved = False
        best_a, best_g = None, -1.0
        for a in B:
            g2 = gamma_fn(_R([b for b in B if b != a]), y, delta)
            if g2 > best_g:
                best_a, best_g = a, g2
        if best_g >= gamma_full - epsilon and best_g > tau:
            B = [b for b in B if b != best_a]
            gamma_best = best_g
            improved = True
    return B, float(gamma_best)


def evaluate_with_worst_recall(X_train, y_train, X_test, y_test, reduct, classifier="knn", k=5):
    if len(reduct) == 0:
        reduct = list(range(X_train.shape[1]))
    Xtr = X_train.iloc[:, reduct]
    Xte = X_test.iloc[:, reduct]
    imp = SimpleImputer(strategy="median")
    Xtr_imp = imp.fit_transform(Xtr)
    Xte_imp = imp.transform(Xte)

    if classifier == "knn":
        clf = KNeighborsClassifier(n_neighbors=k)
    elif classifier == "svm":
        clf = SVC(kernel="rbf", gamma="scale")
    else:
        raise ValueError(classifier)

    clf.fit(Xtr_imp, y_train.values)
    pred = clf.predict(Xte_imp)

    labels = np.unique(y_train.values)
    recalls = recall_score(y_test.values, pred, average=None, labels=labels, zero_division=0)
    acc = float(np.mean(pred == y_test.values))
    gmean = float(np.exp(np.mean(np.log(np.maximum(recalls, 1e-12)))))
    return {
        "accuracy": acc,
        "gmean": gmean,
        "worst_class_recall": float(np.min(recalls)),
        "per_class_recall": recalls.tolist(),
    }


def tune_delta(X, y, attr_types, deltas, gamma_fn, k_knn=5, inner_seed=100):
    """Nested 5-fold CV, select delta maximising G-mean — same criterion for both
    variants (only the reduct-search objective inside differs via gamma_fn)."""
    best_delta, best_gmean = deltas[0], -1.0
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=inner_seed)
    for d in deltas:
        gmeans = []
        for tr, val in inner_cv.split(X, y):
            Xt, Xv = X.iloc[tr], X.iloc[val]
            yt, yv = y.iloc[tr], y.iloc[val]
            sigma, ranges = compute_sigma_and_range(Xt, attr_types)
            red, _ = greedy_reduct_JFRS_generic(Xt, yt, sigma, d, attr_types, gamma_fn,
                                                 value_ranges=ranges)
            m = evaluate_with_worst_recall(Xt, yt, Xv, yv, red, classifier="knn", k=k_knn)
            gmeans.append(m["gmean"])
        mg = float(np.mean(gmeans))
        if mg > best_gmean:
            best_delta, best_gmean = d, mg
    return best_delta


def run_variant(name, X, y, attr_types, gamma_fn, k_knn=5, deltas_per_fold=None):
    """If deltas_per_fold is given (one delta per outer fold, e.g. reused from the
    main pipeline's already-tuned chosen_delta/delta_per_fold for the SAME seed=42
    StratifiedKFold split), skip the expensive nested-CV retuning -- this pilot only
    needs to compare vanilla vs. balanced at a realistic delta, not re-derive delta*
    from scratch."""
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_rows = []
    for fold, (tr, te) in enumerate(outer_cv.split(X, y), start=1):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        if deltas_per_fold is not None:
            best_delta = deltas_per_fold[fold - 1]
        else:
            best_delta = tune_delta(Xtr, ytr, attr_types, DELTAS, gamma_fn, k_knn=k_knn,
                                     inner_seed=100 + fold)
        sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
        t0 = time.perf_counter()
        red, g_soft = greedy_reduct_JFRS_generic(Xtr, ytr, sigma, best_delta, attr_types,
                                                  gamma_fn, value_ranges=ranges)
        rt = time.perf_counter() - t0
        knn_m = evaluate_with_worst_recall(Xtr, ytr, Xte, yte, red, classifier="knn", k=k_knn)
        svm_m = evaluate_with_worst_recall(Xtr, ytr, Xte, yte, red, classifier="svm")
        fold_rows.append({
            "fold": fold, "delta": best_delta, "reduct_size": len(red),
            "gamma_soft": g_soft, "runtime_s": rt,
            "knn": knn_m, "svm": svm_m,
        })
        print(f"  [{name}] fold {fold}: delta*={best_delta:.2f} |B*|={len(red)} "
              f"gamma={g_soft:.3f}  kNN(acc={knn_m['accuracy']:.3f} gmean={knn_m['gmean']:.3f} "
              f"worst_recall={knn_m['worst_class_recall']:.3f})  "
              f"SVM(acc={svm_m['accuracy']:.3f} gmean={svm_m['gmean']:.3f} "
              f"worst_recall={svm_m['worst_class_recall']:.3f})  [{rt:.2f}s]")
    return fold_rows


def summarize(fold_rows, clf):
    def agg(key, sub=None):
        vals = [f[clf][sub] if sub else f[key] for f in fold_rows] if sub is None else \
               [f[clf][sub] for f in fold_rows]
        return float(np.mean(vals)), float(np.std(vals))
    reduct_m, reduct_s = agg("reduct_size")
    acc_m, acc_s = agg(None, "accuracy")
    gmean_m, gmean_s = agg(None, "gmean")
    wr_m, wr_s = agg(None, "worst_class_recall")
    return {
        "reduct_size": (reduct_m, reduct_s),
        "accuracy": (acc_m, acc_s),
        "gmean": (gmean_m, gmean_s),
        "worst_class_recall": (wr_m, wr_s),
    }


def main():
    # Deltas per outer fold reused from the already-tuned main pipeline run
    # (code/results/results_final_11datasets.json, same seed=42 StratifiedKFold split)
    # so this pilot skips re-deriving delta* via nested CV -- it only needs to compare
    # vanilla vs. balanced gamma at a realistic delta, not re-optimise delta itself.
    KNOWN_DELTAS = {
        "Hepatitis":   [0.30, 0.05, 0.25, 0.30, 0.30],
        "Horse_Colic": [0.15, 0.25, 0.30, 0.15, 0.30],
        "Hypothyroid": [0.10, 0.15, 0.10, 0.05, 0.15],
    }
    datasets = [
        ("Hepatitis", load_hepatitis),
        ("Horse_Colic", load_horse_colic),
        ("Hypothyroid", load_hypothyroid),
    ]
    all_out = {}
    for name, loader in datasets:
        X, y, attr_types = loader()
        X = preprocess_minmax(X, attr_types)
        print(f"\n=== {name}  (n={len(X)}, classes={dict(y.value_counts())}) ===")

        deltas = KNOWN_DELTAS[name]
        print(f"-- vanilla gamma_soft --")
        vanilla_rows = run_variant(f"{name}/vanilla", X, y, attr_types, compute_gamma_soft,
                                    deltas_per_fold=deltas)

        print(f"-- class-balanced gamma_soft^bal --")
        balanced_rows = run_variant(f"{name}/balanced", X, y, attr_types, compute_gamma_soft_balanced,
                                     deltas_per_fold=deltas)

        all_out[name] = {"vanilla": vanilla_rows, "balanced": balanced_rows}

        for clf in ["knn", "svm"]:
            vs = summarize(vanilla_rows, clf)
            bs = summarize(balanced_rows, clf)
            print(f"\n  [{name}] {clf.upper()} summary (mean±std over 5 folds):")
            print(f"    {'metric':<20}{'vanilla':>18}{'balanced':>18}")
            for metric in ["reduct_size", "accuracy", "gmean", "worst_class_recall"]:
                vm, vsd = vs[metric]
                bm, bsd = bs[metric]
                print(f"    {metric:<20}{vm:>10.3f}±{vsd:<6.3f}{bm:>10.3f}±{bsd:<6.3f}")

    import json
    out_path = Path(__file__).resolve().parent / "pilot_results.json"
    with open(out_path, "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved raw fold-level pilot results -> {out_path}")


if __name__ == "__main__":
    main()
