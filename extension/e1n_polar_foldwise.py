"""Check for the review point on scaling before the folds: the two untuned polar-encoding baselines of
e1_out (kNN_polar, SVM_polar; used only in the shared-reduct comparison of the Discussion) read the
globally min-max scaled table. Rerun them with min-max fitted on the training fold, on all attributes and
on GranW's reduct, same folds; write e1n_polar_foldwise.csv. Every other method already rescales on the
training fold or is invariant to affine rescaling.   usage: python3 e1n_polar_foldwise.py"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

import e1_core as C  # noqa: E402
from e1_data import all_loaders, HERE  # noqa: E402
from e1_run import _prep  # noqa: E402
from pp2_polar_encoding import polar_encode  # noqa: E402


def foldwise(Xdf, tr, te, types):
    A, Bt = Xdf.iloc[tr].copy(), Xdf.iloc[te].copy()
    for c in Xdf.columns:
        if types[c] != "categorical":
            lo, hi = np.nanmin(A[c].values), np.nanmax(A[c].values)
            lo = 0.0 if np.isnan(lo) else lo
            rng = 1.0 if (np.isnan(hi) or hi - lo <= 0) else hi - lo
            A[c], Bt[c] = (A[c] - lo) / rng, (Bt[c] - lo) / rng
    return A, Bt


def run_one(name):
    warnings.filterwarnings("ignore")
    X, y, types = {n: l for n, g, l in all_loaders()}[name]()
    Xdf, arr, is_cat = _prep(X, types)
    yv = np.asarray(y)
    e1 = pd.read_csv(HERE / "e1_out" / f"{name}.csv").set_index(["seed", "fold", "method"])
    rows = []
    for seed in (42, 43, 44, 45, 46):
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            A, Bt = foldwise(Xdf, tr, te, types)
            labels = np.unique(yv[tr])
            B = json.loads(e1.loc[(seed, fold, "P2")].reduct)
            for tag, cols in (("", list(range(Xdf.shape[1]))), ("@B", B)):
                Ptr, Pte = polar_encode(A, Bt, cols, types)
                for m, clf in (("kNN_polar", KNeighborsClassifier(5)), ("SVM_polar", SVC(kernel="rbf", gamma="scale"))):
                    pred = clf.fit(Ptr, yv[tr]).predict(Pte)
                    _, gm, wr, _ = C.metrics(yv[te], pred, labels)
                    rows.append(dict(dataset=name, seed=seed, fold=fold, method=m + tag, gmean=gm, worst_recall=wr))
    return rows


if __name__ == "__main__":
    names = [n for n, g, l in all_loaders() if g in ("A", "B")]
    with ProcessPoolExecutor(max_workers=2) as ex:
        rows = [r for rs in ex.map(run_one, names) for r in rs]
    pd.DataFrame(rows).to_csv(HERE / "e1n_polar_foldwise.csv", index=False)
