"""Shared reduct-quality probe (research-commons eval_harness v1, copied to
eval_harness_v1/protocol.py) applied to the reducts stored by E1.

Harness input: attributes imputed (median continuous / mode categorical) and min-max
scaled on the whole dataset, the commons `standardized/` convention; the harness folds
are StratifiedKFold(5, shuffle, seed), identical to E1's outer folds, and reduct_fn
returns the stored E1 reduct of the corresponding fold (asserted by training-set size and
row membership). time_reduct_sec is replaced by E1's measured reduct time.
Output: e1_harness.csv (schema.md columns + E1 delta)."""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from e1_data import all_loaders, HERE
from e1_run import _prep

sys.path.insert(0, str(HERE / "eval_harness_v1"))
from protocol import evaluate_reduct  # noqa: E402

METHODS = ["P1", "P2", "P3", "P4", "A1", "A2"]


def harness_input(Xdf, is_cat):
    A = Xdf.values.astype(float).copy()
    for j in range(A.shape[1]):
        col = A[:, j]
        obs = col[~np.isnan(col)]
        if is_cat[j]:
            vals, cnt = np.unique(obs, return_counts=True)
            fill = vals[np.argmax(cnt)]
        else:
            fill = np.median(obs)
        col[np.isnan(col)] = fill
        lo, hi = col.min(), col.max()
        A[:, j] = (col - lo) / (hi - lo) if hi > lo else 0.0
    return A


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
            splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(H, yv))
            for meth in METHODS + ["ALL"]:
                state = {"k": 0}

                def reduct_fn(Xtr, ytr, _s=seed, _m=meth, _st=state):
                    fold = _st["k"] + 1
                    tr = splits[fold - 1][0]
                    assert Xtr.shape[0] == len(tr) and np.array_equal(Xtr, H[tr]), (name, _s, fold)
                    _st["k"] += 1
                    B = list(range(H.shape[1])) if _m == "ALL" else json.loads(e1.loc[(_s, fold, _m)].reduct)
                    return Xtr[:, B], (lambda Xte, B=B: Xte[:, B]), B

                out = evaluate_reduct(H, yv, reduct_fn, dataset=name, method=meth, seed=seed)
                for r in out:
                    if meth != "ALL":
                        rec = e1.loc[(seed, r["fold"], meth)]
                        r["time_reduct_sec"] = float(rec.time_reduct_s)
                        r["delta"] = float(rec.delta)
                    r["group"] = group
                    rows.append(r)
        print(name, flush=True)
    pd.DataFrame(rows).to_csv(HERE / "e1_harness.csv", index=False)


if __name__ == "__main__":
    main()
