"""E1 (experiment-pipeline) deliverable: assemble the single canonical, fold-level
`raw_results.csv` for PP2's method comparison, superseding the scattered per-script
JSON/log outputs used earlier in this project (pilot_results.json,
pilot_granule_full11_results.json, baseline_ifrowann_faithful.log, ...). From this point
on, every number quoted in the manuscript's Experiments section must be computed FROM this
file (or from results-integrity stats derived from it), never retyped from an older log.

Design: reuses baseline_ifrowann_faithful.py's fold loop (same StratifiedKFold seed=42,
same delta selection -- KNOWN_DELTAS cache with tune_delta fallback -- same reduct search)
so the reduct B* and delta* are IDENTICAL across all 7 methods within a given
(dataset, fold): a fairness requirement that quoting numbers from separate historical pilot
scripts could not guarantee, since each script may have called tune_delta with a different
inner seed or grid position.

Methods (columns `method`):
  - kNN, SVM, SVM_balanced       -- external classifiers on the COFRS reduct (imputed
                                     median for the classifier's sake; COFRS/GranW never
                                     impute, they use R_CO's native missing-value handling)
  - kNN_polar, SVM_polar          -- the same two external classifiers, but on polar-encoded
                                     features (Lenz, Peralta, Cornelis 2024, IEEE TFS, DOI
                                     10.1109/TFUZZ.2024.3367419 -- PDF in PP2/ref/, faithfully
                                     implemented in pp2_polar_encoding.py and unit-verified
                                     against the paper's own stated distance properties)
                                     instead of median imputation -- a second, independently
                                     verified "no imputation needed" comparison point
                                     alongside GranW's own native missing-value handling.
  - Granule_unweighted            -- Proposition~unweighted (theory.tex): w_k=1 ablation
  - GranW                         -- Definition~classifier (theory.tex): the paper's proposal
  - IFROWANN                      -- faithful reimplementation (baseline_ifrowann_faithful.py)
  - Lenz_approx                   -- UNVERIFIED approximation of Lenz et al. 2021's own FRNN
                                     adaptation (method_verified=False below; source paper
                                     unobtainable). Computed and stored for the internal
                                     record only -- excluded from the manuscript's reported
                                     methods and statistics (pp2_stats_full.py,
                                     pp2_generate_tables_cd.py) entirely.
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from baseline_ifrowann_faithful import (
    LOADERS, KNOWN_DELTAS, IR, DELTAS,
    preprocess_minmax, compute_sigma_and_range, greedy_reduct_JFRS_generic,
    compute_gamma_soft, tune_delta, ifrowann_best_predict, lenz_approx_predict,
)
from pilot_granule_classifier import granule_predict, eval_external, metrics_from_pred
from pp2_polar_encoding import polar_encode

OUT = Path(__file__).resolve().parent / "raw_results.csv"

VERIFIED = {
    "kNN": True, "SVM": True, "SVM_balanced": True,
    "kNN_polar": True, "SVM_polar": True,
    "Granule_unweighted": True, "GranW": True,
    "IFROWANN": True, "Lenz_approx": False,
}


def eval_polar(Xtr, ytr, Xte, yte, reduct, attr_types, classifier, k=5):
    if len(reduct) == 0:
        reduct = list(range(Xtr.shape[1]))
    Atr, Ate = polar_encode(Xtr, Xte, reduct, attr_types)
    clf = KNeighborsClassifier(n_neighbors=k) if classifier == "knn" else SVC(kernel="rbf", gamma="scale")
    clf.fit(Atr, ytr.values)
    pred = clf.predict(Ate)
    labels = np.unique(ytr.values)
    return metrics_from_pred(yte.values, pred, labels)


def run_dataset(name, loader):
    X, y, attr_types = loader()
    X = preprocess_minmax(X, attr_types)
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    deltas = KNOWN_DELTAS.get(name)
    ir = IR[name]
    rows = []
    for fold, (tr, te) in enumerate(outer_cv.split(X, y), start=1):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        if deltas is not None:
            best_delta = deltas[fold - 1]
        else:
            best_delta = tune_delta(Xtr, ytr, attr_types, DELTAS, compute_gamma_soft,
                                     k_knn=5, inner_seed=100 + fold)
        sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
        red, _ = greedy_reduct_JFRS_generic(Xtr, ytr, sigma, best_delta, attr_types,
                                             compute_gamma_soft, value_ranges=ranges)
        labels = np.unique(ytr.values)
        reduct_size = len(red)

        def add(method, acc, gmean, worst_recall):
            rows.append({
                "dataset": name, "method": method, "method_verified": VERIFIED[method],
                "fold": fold, "seed": 42, "ir": ir, "delta": best_delta,
                "reduct_size": reduct_size, "accuracy": acc, "gmean": gmean,
                "worst_recall": worst_recall,
            })

        acc, gm, wr = eval_external(Xtr, ytr, Xte, yte, red, "knn")
        add("kNN", acc, gm, wr)
        acc, gm, wr = eval_external(Xtr, ytr, Xte, yte, red, "svm")
        add("SVM", acc, gm, wr)
        acc, gm, wr = eval_external(Xtr, ytr, Xte, yte, red, "svm", class_weight="balanced")
        add("SVM_balanced", acc, gm, wr)

        acc, gm, wr = eval_polar(Xtr, ytr, Xte, yte, red, attr_types, "knn")
        add("kNN_polar", acc, gm, wr)
        acc, gm, wr = eval_polar(Xtr, ytr, Xte, yte, red, attr_types, "svm")
        add("SVM_polar", acc, gm, wr)

        pred_gu = granule_predict(Xtr, ytr, Xte, red, sigma, attr_types, best_delta, weighted=False)
        acc, gm, wr = metrics_from_pred(yte.values, pred_gu, labels)
        add("Granule_unweighted", acc, gm, wr)

        pred_gw = granule_predict(Xtr, ytr, Xte, red, sigma, attr_types, best_delta, weighted=True)
        acc, gm, wr = metrics_from_pred(yte.values, pred_gw, labels)
        add("GranW", acc, gm, wr)

        pred_if = ifrowann_best_predict(Xtr, ytr, Xte, red, ranges, attr_types, ir)
        acc, gm, wr = metrics_from_pred(yte.values, pred_if, labels)
        add("IFROWANN", acc, gm, wr)

        pred_lz = lenz_approx_predict(Xtr, ytr, Xte, red, sigma, attr_types, best_delta)
        acc, gm, wr = metrics_from_pred(yte.values, pred_lz, labels)
        add("Lenz_approx", acc, gm, wr)

        print(f"  [{name}] fold {fold}: delta*={best_delta:.2f} |B*|={reduct_size}")
    return rows


def main():
    all_rows = []
    for name, loader in LOADERS:
        print(f"{name} ...")
        all_rows.extend(run_dataset(name, loader))

    fieldnames = ["dataset", "method", "method_verified", "fold", "seed", "ir", "delta",
                  "reduct_size", "accuracy", "gmean", "worst_recall"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nWrote {len(all_rows)} rows ({len(LOADERS)} datasets x 5 folds x 9 methods) "
          f"to {OUT}")


if __name__ == "__main__":
    main()
