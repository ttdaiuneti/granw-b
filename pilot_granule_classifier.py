"""D2c follow-up pilot: a classifier built NATIVELY from the COFRS delta-granule /
positive-region membership (POS_delta), class-weighted by inverse class frequency at
PREDICTION time -- instead of calling an external kNN/SVM on the COFRS reduct.

Mechanism (ties back to Definition~cofrs_approx / Proposition~gamma_pos in the COFRS
paper): for a test point x, compute R_CO(x, x_j) against every training point x_j
restricted to the reduct B*, form its delta-granule, and predict the class that
maximises the INVERSE-CLASS-FREQUENCY-WEIGHTED granule mass -- i.e. cost-sensitivity is
injected at the SAME place the theory already defines class purity (POS_delta), not via
an external ML classifier's class_weight parameter.

Compares 4 settings on the SAME vanilla-COFRS reduct + delta* (already shown in
pilot_report.md / pilot_classifier_fix.py not to matter which gamma_soft variant chose
it):
  (a) external kNN (k=5, unweighted)             -- existing COFRS baseline
  (b) external SVM (default)                     -- existing COFRS baseline (collapses)
  (c) external SVM (class_weight='balanced')     -- pilot_classifier_fix.py result
  (d) granule classifier, UNWEIGHTED vote        -- native, no cost-sensitivity
  (e) granule classifier, inverse-freq WEIGHTED  -- native, cost-sensitive (the proposal)
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.metrics import recall_score

CODE_DIR = Path(__file__).resolve().parent / "cofrs_code"
import netcache  # noqa: E402,F401  (local copies of the UCI files, uci_cache/)
sys.path.insert(0, str(CODE_DIR))

from prototype_medical_compare import (  # noqa: E402
    preprocess_minmax,
    compute_sigma_and_range,
    compute_gamma_soft,
    load_hepatitis,
    load_horse_colic,
)
from datasets import load_hypothyroid  # noqa: E402
from pilot_gamma_balanced import greedy_reduct_JFRS_generic, tune_delta  # noqa: E402

DELTAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def cross_R_CO(Xtr, Xte, B, sigma, attr_types, m_total):
    """R_CO(test_i, train_j) restricted to attributes in B. Shapes: (n_te, n_tr)."""
    cols = Xtr.columns.tolist()
    arr_tr = Xtr.values.astype(float)
    arr_te = Xte.values.astype(float)
    n_te, n_tr = arr_te.shape[0], arr_tr.shape[0]
    R = np.zeros((n_te, n_tr), dtype=float)
    if len(B) == 0:
        return R
    for c in B:
        col_tr = arr_tr[:, c][None, :]      # (1, n_tr)
        col_te = arr_te[:, c][:, None]      # (n_te, 1)
        common = (~np.isnan(col_tr)) & (~np.isnan(col_te))
        if attr_types[cols[c]] == "categorical":
            sim = (col_tr == col_te).astype(float)
        else:
            d = np.abs(col_tr - col_te)
            s = sigma.get(c, 1.0)
            if s <= 1e-12:
                sim = (d == 0).astype(float)
            else:
                sim = np.exp(-(d ** 2) / (s ** 2))
        # bugfix (matches compute_R_J): np.where, not `sim * common` -- 0 * NaN = NaN
        # under IEEE-754, so a missing attribute would otherwise poison the whole pair.
        R += np.where(common, sim, 0.0)
    R /= m_total
    return R


def granule_predict(Xtr, ytr, Xte, B, sigma, attr_types, delta, weighted: bool,
                     m_floor: int = 5, k_fallback: int = 5):
    """COFRS class-balanced positive-region classification rule (theory_to_experiment.md
    Section 2). w_k = 1/max(|D_k|, m_floor) -- the m_floor guard caps how much an
    extremely rare class's weight can amplify a single noisy neighbour (Section 5's
    degeneracy concern: w_k -> infinity as |D_k| -> 0). Fallback for an empty granule
    now applies the SAME weighted-mass rule to the k_fallback nearest training points by
    R_CO (previously fell back to an unweighted single-nearest-neighbour rule, which was
    inconsistent with the weighted mechanism being evaluated)."""
    yv = ytr.values
    classes = np.unique(yv)
    class_w = {k: (1.0 / max(np.sum(yv == k), m_floor) if weighted else 1.0) for k in classes}
    R = cross_R_CO(Xtr, Xte, B, sigma, attr_types, m_total=Xtr.shape[1])  # (n_te, n_tr)
    preds = []
    for i in range(R.shape[0]):
        row = R[i]
        g = np.where(row >= delta)[0]
        if len(g) == 0:
            g = np.argsort(row)[-k_fallback:]  # k nearest by R_CO, ignoring delta
        mass = {}
        for k in classes:
            idx_k = g[yv[g] == k]
            mass[k] = class_w[k] * float(np.sum(row[idx_k]))
        preds.append(max(mass, key=mass.get))
    return np.array(preds)


def metrics_from_pred(y_test, pred, labels):
    recalls = recall_score(y_test, pred, average=None, labels=labels, zero_division=0)
    acc = float(np.mean(pred == y_test))
    gmean = float(np.exp(np.mean(np.log(np.maximum(recalls, 1e-12)))))
    return acc, gmean, float(np.min(recalls))


def eval_external(Xtr, ytr, Xte, yte, reduct, classifier, class_weight=None, k=5):
    if len(reduct) == 0:
        reduct = list(range(Xtr.shape[1]))
    A = Xtr.iloc[:, reduct]
    Bx = Xte.iloc[:, reduct]
    imp = SimpleImputer(strategy="median")
    A_imp = imp.fit_transform(A)
    B_imp = imp.transform(Bx)
    if classifier == "knn":
        clf = KNeighborsClassifier(n_neighbors=k)
    else:
        clf = SVC(kernel="rbf", gamma="scale", class_weight=class_weight)
    clf.fit(A_imp, ytr.values)
    pred = clf.predict(B_imp)
    labels = np.unique(ytr.values)
    return metrics_from_pred(yte.values, pred, labels)


KNOWN_DELTAS = {
    "Hepatitis":   [0.30, 0.05, 0.25, 0.30, 0.30],
    "Horse_Colic": [0.15, 0.25, 0.30, 0.15, 0.30],
    "Hypothyroid": [0.10, 0.15, 0.10, 0.05, 0.15],
}


def run(name, loader):
    X, y, attr_types = loader()
    X = preprocess_minmax(X, attr_types)
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"\n=== {name} (n={len(X)}) ===")
    rows = []
    deltas = KNOWN_DELTAS[name]
    for fold, (tr, te) in enumerate(outer_cv.split(X, y), start=1):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        best_delta = deltas[fold - 1]  # reused from the main pipeline's already-tuned delta*
        sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
        red, _ = greedy_reduct_JFRS_generic(Xtr, ytr, sigma, best_delta, attr_types,
                                             compute_gamma_soft, value_ranges=ranges)

        knn_m = eval_external(Xtr, ytr, Xte, yte, red, "knn")
        svm_d = eval_external(Xtr, ytr, Xte, yte, red, "svm", class_weight=None)
        svm_b = eval_external(Xtr, ytr, Xte, yte, red, "svm", class_weight="balanced")

        labels = np.unique(ytr.values)
        pred_gu = granule_predict(Xtr, ytr, Xte, red, sigma, attr_types, best_delta, weighted=False)
        gr_unw = metrics_from_pred(yte.values, pred_gu, labels)
        pred_gw = granule_predict(Xtr, ytr, Xte, red, sigma, attr_types, best_delta, weighted=True)
        gr_w = metrics_from_pred(yte.values, pred_gw, labels)

        rows.append((fold, len(red), knn_m, svm_d, svm_b, gr_unw, gr_w))
        print(f"  fold {fold} |B*|={len(red):>2} delta={best_delta:.2f}  "
              f"kNN(gm={knn_m[1]:.3f} wr={knn_m[2]:.3f})  "
              f"SVM-def(gm={svm_d[1]:.3f} wr={svm_d[2]:.3f})  "
              f"SVM-bal(gm={svm_b[1]:.3f} wr={svm_b[2]:.3f})  "
              f"Granule-unw(gm={gr_unw[1]:.3f} wr={gr_unw[2]:.3f})  "
              f"Granule-W(gm={gr_w[1]:.3f} wr={gr_w[2]:.3f})")

    def mean_of(idx, metric_idx):
        return np.mean([r[idx][metric_idx] for r in rows])

    print(f"  MEAN gmean:        kNN={mean_of(2,1):.3f}  SVM-def={mean_of(3,1):.3f}  "
          f"SVM-bal={mean_of(4,1):.3f}  Granule-unw={mean_of(5,1):.3f}  Granule-W={mean_of(6,1):.3f}")
    print(f"  MEAN worst_recall: kNN={mean_of(2,2):.3f}  SVM-def={mean_of(3,2):.3f}  "
          f"SVM-bal={mean_of(4,2):.3f}  Granule-unw={mean_of(5,2):.3f}  Granule-W={mean_of(6,2):.3f}")
    print(f"  MEAN accuracy:     kNN={mean_of(2,0):.3f}  SVM-def={mean_of(3,0):.3f}  "
          f"SVM-bal={mean_of(4,0):.3f}  Granule-unw={mean_of(5,0):.3f}  Granule-W={mean_of(6,0):.3f}")
    return rows


if __name__ == "__main__":
    run("Hepatitis", load_hepatitis)
    run("Horse_Colic", load_horse_colic)
    run("Hypothyroid", load_hypothyroid)
