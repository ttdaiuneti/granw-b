"""IFROWANN (faithful, unchanged from E1) on the group-D conditions, same folds; rows appended
to e1b_out/<name>.csv as method IFROWANN (E1b section 10.1 keeps IFROWANN as in E1)."""
import csv, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
import e1_core as C, e1_run as R
from e1b_data import group_d
from e1b_run import OUT, FIELDS
from baseline_ifrowann_faithful import ifrowann_best_predict, compute_sigma_and_range

def run(name, loader):
    warnings.filterwarnings("ignore")
    X, y, types = loader(); Xdf, arr, is_cat = R._prep(X, types); yv = np.asarray(y)
    f = OUT / f"{name}.csv"
    have = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["method","seed","fold"])
    done = set(map(tuple, have[have.method == "IFROWANN"][["seed","fold"]].astype(int).values))
    rows = []
    for seed in R.SEEDS:
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            if (seed, fold) in done: continue
            _, ranges = compute_sigma_and_range(Xdf.iloc[tr], types)
            cnt = np.unique(yv[tr], return_counts=True)[1]
            t0 = time.perf_counter()
            pr = np.asarray(ifrowann_best_predict(Xdf.iloc[tr], pd.Series(yv[tr], index=Xdf.index[tr]), Xdf.iloc[te],
                            list(range(arr.shape[1])), ranges, types, cnt.max()/cnt.min()))
            acc, gm, wr, f1 = C.metrics(yv[te], pr, np.unique(yv[tr]))
            rows.append(dict(dataset=name, group="D", seed=seed, fold=fold, method="IFROWANN", reduct="all",
                             reduct_size=arr.shape[1], accuracy=acc, gmean=gm, worst_recall=wr, macro_f1=f1,
                             time_eval_s=time.perf_counter()-t0))
    return name, rows

if __name__ == "__main__":
    out = [run(n, l) for n, g, l in group_d()]
    for name, rows in out:
        with open(OUT / f"{name}_ifrowann.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()
            for r in rows: w.writerow({k: r.get(k, "") for k in FIELDS})
        print(name, len(rows), flush=True)
