"""Balanced-accuracy companion to e1_harness.py (review E-7): the same probe classifiers as
eval_harness_v1/protocol.py (3-NN, RBF-SVM with default hyper-parameters), the same input
(e1_harness.harness_input), the same folds and the same stored reducts, scored by balanced
accuracy instead of accuracy. Output: e1_harness_bal.csv."""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from e1_data import all_loaders, HERE
from e1_harness import harness_input, METHODS
from e1_run import _prep


def main():
    warnings.filterwarnings("ignore")
    rows = []
    for name, group, loader in all_loaders():
        X, y, types = loader()
        Xdf, arr, is_cat = _prep(X, types)
        H = harness_input(Xdf, is_cat)
        yv = np.asarray(y)
        e1 = pd.read_csv(HERE / "e1_out" / f"{name}.csv").set_index(["seed", "fold", "method"])
        for seed in sorted(e1.index.get_level_values(0).unique()):
            for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(H, yv), 1):
                for meth in METHODS + ["ALL"]:
                    B = list(range(H.shape[1])) if meth == "ALL" else json.loads(e1.loc[(seed, fold, meth)].reduct)
                    k = KNeighborsClassifier(n_neighbors=3).fit(H[tr][:, B], yv[tr])
                    s = SVC(kernel="rbf").fit(H[tr][:, B], yv[tr])
                    rows.append(dict(dataset=name, group=group, seed=seed, fold=fold, method=meth,
                                     bacc_3nn=balanced_accuracy_score(yv[te], k.predict(H[te][:, B])),
                                     bacc_svm_rbf=balanced_accuracy_score(yv[te], s.predict(H[te][:, B]))))
        print(name, flush=True)
    pd.DataFrame(rows).to_csv(HERE / "e1_harness_bal.csv", index=False)


if __name__ == "__main__":
    main()
