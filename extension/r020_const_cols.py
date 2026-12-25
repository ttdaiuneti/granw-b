"""R020 round 2, C4 exception: count continuous attributes that are constant on the training rows of a split
(after the split's median imputation) but take a different observed value on the evaluated rows. Only such
attributes make a global min-max step before the split change the output of a fold-wise MinMaxScaler.
Checks every outer split (seeds 42-46, StratifiedKFold(5)) and every inner split (StratifiedKFold(3),
seed*100+fold) of every dataset used by the experiments.   usage: python3 r020_const_cols.py"""
import os
import warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import e1_run as R  # noqa: E402
from e1b_data import all_loaders_b  # noqa: E402

warnings.filterwarnings("ignore")


def bad_cols(A, tr, te, con):
    out = []
    for c in con:
        a = A[tr, c]
        a = a[~np.isnan(a)]
        b = A[te, c]
        b = b[~np.isnan(b)]
        if (len(a) == 0 or a.min() == a.max()) and len(b) and (len(a) == 0 or np.any(b != a[0])):
            out.append(c)
    return out


def main():
    import mar_avg
    mar_avg.patch()                        # group-C MAR as reported (average ranks)
    tot_splits = tot_hits = 0
    for name, group, loader in all_loaders_b():
        X, y, types = loader()
        _, arr, is_cat = R._prep(X, types)
        y = np.asarray(y)
        con = np.where(~np.asarray(is_cat))[0]
        hits = []
        for seed in range(42, 47):
            for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(arr, y), 1):
                splits = [("outer", tr, te)]
                inner = StratifiedKFold(3, shuffle=True, random_state=seed * 100 + fold).split(arr[tr], y[tr])
                splits += [(f"inner{i}", tr[a], tr[b]) for i, (a, b) in enumerate(inner, 1)]
                for lab, a, b in splits:
                    tot_splits += 1
                    for c in bad_cols(arr, a, b, con):
                        hits.append((seed, fold, lab, int(c)))
        tot_hits += len(hits)
        print(f"{name:22s} group {group} continuous {len(con):3d} hits {len(hits)}"
              + ("" if not hits else f"  e.g. {hits[:4]}"), flush=True)
    print(f"TOTAL splits {tot_splits} hits {tot_hits}")


if __name__ == "__main__":
    main()
