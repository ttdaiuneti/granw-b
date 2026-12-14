"""E1b driver (e1_config.md section 10). For every condition and (seed, fold) block:
  * fair, tuned external baselines (e1b_baselines.py);
  * P2atP4delta: GranW on a gamma_soft reduct searched at GranW-B's selected delta;
  * fallback statistics of the P2 / P4 test predictions.
For the new group-D conditions the six COFRS pipelines are run first, exactly as in E1
(e1_run.run_fold with its default baselines disabled), into e1b_out_full/ in E1 schema.
Output: e1b_out/<name>.csv. Append-only, resumable per block.

usage: python3 e1b_run.py [--workers N] [--smoke NAME SEED FOLD] [NAME ...]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import e1_core as C  # noqa: E402
import e1_run as R  # noqa: E402
from e1_data import HERE  # noqa: E402
from e1b_data import all_loaders_b  # noqa: E402
from e1b_baselines import run_fair_baselines  # noqa: E402

OUT = HERE / "e1b_out"
FULL = HERE / "e1b_out_full"
OUT.mkdir(exist_ok=True)
FULL.mkdir(exist_ok=True)
FIELDS = ["dataset", "group", "seed", "fold", "method", "config", "delta", "reduct",
          "reduct_size", "accuracy", "gmean", "worst_recall", "macro_f1", "time_tune_s",
          "time_reduct_s", "time_eval_s", "frac_fallback", "frac_zero_mass",
          "mean_fallback_size"]


def fallback_stats(arr, y, tr, te, B, is_cat, sigma, delta):
    m = arr.shape[1]
    T = C.cross_T(arr[tr], arr[te], B, is_cat, sigma)
    empty = ~(T >= delta * m - C.TOL).any(axis=1)
    zero = ~(T > 0).any(axis=1)
    sizes = [len(s) for s in C.topk_with_ties(T[empty], C.K0)] if empty.any() else []
    return float(empty.mean()), float(zero.mean()), float(np.mean(sizes)) if sizes else 0.0


def done_blocks(f):
    if not f.exists():
        return set()
    with open(f) as fh:
        return {(int(r["seed"]), int(r["fold"])) for r in csv.DictReader(fh)}


def cofrs_rows(name, group, X, y, types, seed, fold, tr, te):
    """Group D: the six COFRS pipelines + size-matched controls exactly as E1."""
    orig = R.run_baselines
    R.run_baselines = lambda *a, **k: []
    try:
        return R.run_fold(name, group, X, y, types, seed, fold, tr, te)
    finally:
        R.run_baselines = orig


def run_dataset(name, only_block=None):
    warnings.filterwarnings("ignore")
    L = {n: (g, l) for n, g, l in all_loaders_b()}
    group, loader = L[name]
    X, y, types = loader()
    Xdf, arr, is_cat = R._prep(X, types)
    cols = list(Xdf.columns)
    yv = np.asarray(y)
    fout = OUT / f"{name}.csv"
    ffull = FULL / f"{name}.csv"
    done = done_blocks(fout)
    if group != "D":
        e1 = pd.read_csv(HERE / "e1_out" / f"{name}.csv").set_index(["seed", "fold", "method"])
    t_all = time.perf_counter()
    for seed in R.SEEDS:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X, y), 1):
            if (seed, fold) in done or (only_block and (seed, fold) != only_block):
                continue
            if group == "D":
                full_done = done_blocks(ffull)
                if (seed, fold) not in full_done:
                    rows_full = cofrs_rows(name, group, X, y, types, seed, fold, tr, te)
                    new = not ffull.exists()
                    with open(ffull, "a", newline="") as fh:
                        w = csv.DictWriter(fh, fieldnames=R.FIELDS)
                        if new:
                            w.writeheader()
                        for r in rows_full:
                            w.writerow({k: r.get(k, "") for k in R.FIELDS})
                cof = pd.read_csv(ffull).set_index(["seed", "fold", "method"])
            else:
                cof = e1
            base = {"dataset": name, "group": group, "seed": seed, "fold": fold}
            out = []
            for r in run_fair_baselines(arr, yv, tr, te, np.array(is_cat), types, cols, seed, fold):
                out.append(dict(base, **r, reduct="all", reduct_size=arr.shape[1]))
            sigma, _ = R._sigma(Xdf.iloc[tr], types)
            d4 = float(cof.loc[(seed, fold, "P4")].delta)
            t1 = time.perf_counter()
            S = C.build_S(arr[tr], is_cat, sigma)
            Bc, *_ = C.backward_search(S, yv[tr], d4, "soft")
            t_red = time.perf_counter() - t1
            del S
            pr = C.granule_predict(arr[tr], yv[tr], arr[te], Bc, is_cat, sigma, d4, True)
            acc, gm, wr, f1 = C.metrics(yv[te], pr, np.unique(yv[tr]))
            fb = fallback_stats(arr, yv, tr, te, Bc, is_cat, sigma, d4)
            out.append(dict(base, method="P2atP4delta", delta=d4, reduct=json.dumps(sorted(Bc)),
                            reduct_size=len(Bc), accuracy=acc, gmean=gm, worst_recall=wr,
                            macro_f1=f1, time_reduct_s=t_red, frac_fallback=fb[0],
                            frac_zero_mass=fb[1], mean_fallback_size=fb[2]))
            for p in ("P2", "P4"):
                rec = cof.loc[(seed, fold, p)]
                B = json.loads(rec.reduct)
                fb = fallback_stats(arr, yv, tr, te, B, is_cat, sigma, float(rec.delta))
                out.append(dict(base, method=f"{p}_fallback", delta=float(rec.delta),
                                reduct=rec.reduct, reduct_size=len(B), frac_fallback=fb[0],
                                frac_zero_mass=fb[1], mean_fallback_size=fb[2]))
            new = not fout.exists()
            with open(fout, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                for r in out:
                    w.writerow({k: r.get(k, "") for k in FIELDS})
    return name, time.perf_counter() - t_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", nargs=3, metavar=("NAME", "SEED", "FOLD"))
    a = ap.parse_args()
    if a.smoke:
        print(run_dataset(a.smoke[0], only_block=(int(a.smoke[1]), int(a.smoke[2]))))
        return
    L = {n: (g, l) for n, g, l in all_loaders_b()}
    names = a.names or list(L)
    sizes = {n: len(L[n][1]()[0]) for n in names}
    order = sorted(names, key=lambda n: -(sizes[n] ** 2) * (5 if L[n][0] == "D" else 1))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_dataset, n) for n in order]
        for fu in as_completed(futs):
            n, t = fu.result()
            print(f"DONE {n} {t/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
