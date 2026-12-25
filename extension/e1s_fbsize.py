"""Post hoc addendum to E1s (e1s_config.md section 4): for the test points that use the fallback at B*, the share
whose k0-th similarity is 0 and the number of fallback points with positive similarity. Output: e1s_fbsize.csv."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    warnings.filterwarnings("ignore")
    import e1_core as C
    import e1_run as R
    from e1s_run import loaders
    rows = []
    for name, ld in loaders().items():
        X, y, types = ld()
        Xdf, arr, is_cat = R._prep(X, types)
        lk = pd.read_csv(HERE / "e1_out" / f"{name}.csv")
        lk = lk[lk.method == "P4"].set_index(["seed", "fold"])
        m = arr.shape[1]
        for seed in range(42, 47):
            for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
                L = lk.loc[(seed, fold)]
                d, B = float(L["delta"]), sorted(json.loads(L["reduct"]))
                sigma, _ = R._sigma(Xdf.iloc[tr], types)
                T = C.cross_T(arr[tr], arr[te], B, is_cat, sigma)
                empty = np.where(~(T >= d * m - C.TOL).any(axis=1))[0]
                if not len(empty):
                    rows.append(dict(dataset=name, seed=seed, fold=fold, n_fb=0, n_zero_kth=0, pos_sum=0, pos_max=0))
                    continue
                nn = C.topk_with_ties(T[empty], C.K0)
                kth = np.partition(T[empty], -C.K0, axis=1)[:, -C.K0]
                pos = [int((T[i, v] > 0).sum()) for i, v in zip(empty, nn)]
                rows.append(dict(dataset=name, seed=seed, fold=fold, n_fb=len(empty), n_zero_kth=int((kth <= 0).sum()),
                                 pos_sum=int(sum(pos)), pos_max=int(max(pos))))
    pd.DataFrame(rows).to_csv(HERE / "e1s_fbsize.csv", index=False)


if __name__ == "__main__":
    main()
