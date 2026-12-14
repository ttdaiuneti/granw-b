"""E1f (e1_config.md §14): the reduct-quality probe of e1_harness.py / e1_harness_bal.py (3-NN and
RBF-SVM, default hyper-parameters, same stored E1 reducts, same folds) with median/mode imputation and
min-max scaling FITTED ON THE TRAINING FOLD ONLY (the original probe fits them on the whole dataset).
Output: e1f_harness_infold.csv (accuracy and balanced accuracy)."""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from e1_data import all_loaders, HERE
from e1_harness import METHODS
from e1_run import _prep


def infold_input(Xdf, is_cat, tr):
    A = Xdf.values.astype(float).copy()
    for j in range(A.shape[1]):
        col = A[:, j]
        obs = col[tr][~np.isnan(col[tr])]
        if len(obs) == 0:
            fill = 0.0
        elif is_cat[j]:
            vals, cnt = np.unique(obs, return_counts=True)
            fill = vals[np.argmax(cnt)]
        else:
            fill = np.median(obs)
        col[np.isnan(col)] = fill
        lo, hi = col[tr].min(), col[tr].max()
        A[:, j] = np.clip((col - lo) / (hi - lo), -1, 2) if hi > lo else 0.0
    return A


def main():
    warnings.filterwarnings("ignore")
    rows = []
    for name, group, loader in all_loaders():
        if group not in ("A", "B"):
            continue
        X, y, types = loader()
        Xdf, arr, is_cat = _prep(X, types)
        yv = np.asarray(y)
        e1 = pd.read_csv(HERE / "e1_out" / f"{name}.csv").set_index(["seed", "fold", "method"])
        for seed in sorted(e1.index.get_level_values(0).unique()):
            for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(arr, yv), 1):
                H = infold_input(Xdf, is_cat, tr)
                for meth in METHODS + ["ALL"]:
                    B = list(range(H.shape[1])) if meth == "ALL" else json.loads(e1.loc[(seed, fold, meth)].reduct)
                    k = KNeighborsClassifier(n_neighbors=3).fit(H[tr][:, B], yv[tr])
                    s = SVC(kernel="rbf").fit(H[tr][:, B], yv[tr])
                    pk, ps = k.predict(H[te][:, B]), s.predict(H[te][:, B])
                    rows.append(dict(dataset=name, group=group, seed=seed, fold=fold, method=meth,
                                     n_features_reduced=len(B), reduction_ratio=len(B) / H.shape[1],
                                     acc_3nn=float(np.mean(pk == yv[te])), acc_svm_rbf=float(np.mean(ps == yv[te])),
                                     bacc_3nn=balanced_accuracy_score(yv[te], pk),
                                     bacc_svm_rbf=balanced_accuracy_score(yv[te], ps)))
        print(name, flush=True)
    pd.DataFrame(rows).to_csv(HERE / "e1f_harness_infold.csv", index=False)


if __name__ == "__main__":
    main()
