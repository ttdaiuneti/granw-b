"""E1c (e1_config.md §11): baseline E1b chạy trên reduct B4 của GranW-B (P4) — không đổi gì khác.
usage: python3 e1c_run.py [--workers N] [NAME ...]"""
import argparse, csv, json, os, time, warnings
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
OUT = HERE / "e1c_out"; OUT.mkdir(exist_ok=True)
MODELS_B4 = ["SVM_bal_T", "SMOTE_SVM_T", "kNN_T"]


def run_dataset(name):
    warnings.filterwarnings("ignore")
    import e1_run as R, e1b_baselines as Bl
    from e1b_data import all_loaders_b
    from e1b_run import FIELDS, done_blocks
    L = {n: (g, l) for n, g, l in all_loaders_b()}
    group, loader = L[name]
    X, y, types = loader()
    Xdf, arr, is_cat = R._prep(X, types)
    cols = list(Xdf.columns); yv = np.asarray(y); is_cat = np.array(is_cat)
    src = HERE / ("e1b_out_full" if group == "D" else "e1_out") / f"{name}.csv"
    p4 = pd.read_csv(src); p4 = p4[p4.method == "P4"].set_index(["seed", "fold"])
    fout = OUT / f"{name}.csv"; done = done_blocks(fout)
    Bl.MODELS = MODELS_B4  # chỉ ba mô hình đã đăng ký
    t0 = time.perf_counter()
    for seed in R.SEEDS:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X, y), 1):
            if (seed, fold) in done:
                continue
            B = sorted(json.loads(p4.loc[(seed, fold)].reduct))
            sub = arr[:, B]
            rows = Bl.run_fair_baselines(sub, yv, tr, te, is_cat[B], {c: types[c] for c in [cols[i] for i in B]},
                                         [cols[i] for i in B], seed, fold)
            new = not fout.exists()
            with open(fout, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                for r in rows:
                    r = dict(r, method=r["method"] + "@B4", dataset=name, group=group, seed=seed, fold=fold,
                             reduct=json.dumps(B), reduct_size=len(B))
                    w.writerow({k: r.get(k, "") for k in FIELDS})
    return name, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="*"); ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    from e1b_data import all_loaders_b
    names = a.names or [n for n, g, l in all_loaders_b()]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for fu in as_completed([ex.submit(run_dataset, n) for n in names]):
            n, t = fu.result(); print(f"DONE {n} {t/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
