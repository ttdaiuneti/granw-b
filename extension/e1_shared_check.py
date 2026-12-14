"""Diagnostic for the rank drop of P2 between the locked PP2 protocol and E1: rerun the
external baselines on the P2 reduct B* (the locked paper's shared-reduct convention)
instead of on all attributes, same E1 folds; compare ranks. Output e1_shared_check.csv."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from e1_data import all_loaders, HERE  # noqa: E402
from e1_run import _prep, run_baselines  # noqa: E402


def run_one(name):
    warnings.filterwarnings("ignore")
    L = {n: l for n, g, l in all_loaders()}
    X, y, types = L[name]()
    Xdf, arr, is_cat = _prep(X, types)
    yv = np.asarray(y)
    e1 = pd.read_csv(HERE / "e1_out" / f"{name}.csv").set_index(["seed", "fold", "method"])
    rows = []
    for seed in sorted(e1.index.get_level_values(0).unique()):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X, y), 1):
            B = json.loads(e1.loc[(seed, fold, "P2")].reduct)
            cols = [Xdf.columns[c] for c in B]
            sub_types = {c: types[c] for c in cols}
            out = run_baselines(Xdf[cols], arr[:, B], yv, tr, te, [is_cat[c] for c in B],
                                sub_types, seed)
            for r in out:
                assert r["reduct_size"] == len(B)
                rows.append(dict(dataset=name, seed=seed, fold=fold, method=r["method"] + "@B",
                                 gmean=r["gmean"], worst_recall=r["worst_recall"]))
    return rows


def main():
    names = sys.argv[1:] or [n for n, g, l in all_loaders() if g in ("A", "B")]
    with ProcessPoolExecutor(max_workers=min(4, len(names))) as ex:
        rows = [r for rs in ex.map(run_one, names) for r in rs]
    pd.DataFrame(rows).to_csv(HERE / ("e1_shared_check.csv" if len(sys.argv) == 1 else "e1_shared_check_test.csv"), index=False)


if __name__ == "__main__":
    main()
