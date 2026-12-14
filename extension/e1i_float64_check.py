"""Precision check: e1_core stores each s_a in float32 (sums are float64). Rebuild the per-attribute
similarities in float64 and rerun the gamma_soft (GranW) and gamma^w (GranW-B) searches at the
delta stored in e1_out/ for every (dataset, seed, fold) block of the 17 real-world datasets.
Reports: reduct equal to the stored one, and the number of training pairs whose granule membership
on the full attribute set differs between float32 and float64 storage.
Output: e1i_float64_check.csv.  usage: python3 e1i_float64_check.py [--workers N]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["GRANWB_OFFLINE"] = "1"
import netcache  # noqa: E402,F401  (local copies of the UCI files, no download)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import e1_core as C  # noqa: E402
import e1_run as R  # noqa: E402
from e1_data import HERE, all_loaders  # noqa: E402

OUT = HERE / "e1i_float64_check.csv"
FIELDS = ["dataset", "seed", "fold", "pipeline", "delta", "stored_reduct", "float64_reduct", "equal",
          "pairs_flip_A", "pairs_A"]


def build_S64(arr, is_cat, sigma):
    m = arr.shape[1]
    S = np.empty((m, arr.shape[0], arr.shape[0]), dtype=np.float64)
    for c in range(m):
        S[c] = C.attr_sim(arr[:, c], arr[:, c], is_cat[c], sigma[c])
    return S


def run(name, loader):
    X, y, types = loader()
    Xdf, arr, is_cat = R._prep(X, types)
    yv = np.asarray(y)
    e1 = pd.read_csv(HERE / "e1_out" / f"{name}.csv").set_index(["seed", "fold", "method"])
    rows = []
    for seed in R.SEEDS:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X, y), 1):
            sigma, _ = R._sigma(Xdf.iloc[tr], types)
            S32 = C.build_S(arr[tr], is_cat, sigma)
            S64 = build_S64(arr[tr], is_cat, sigma)
            m = arr.shape[1]
            T32, T64 = S32.sum(axis=0, dtype=np.float64), S64.sum(axis=0, dtype=np.float64)
            del S32
            for p, crit in (("P2", "soft"), ("P4", "w0")):
                rec = e1.loc[(seed, fold, p)]
                d = float(rec.delta)
                thr = d * m - C.TOL
                flips = int(((T32 >= thr) != (T64 >= thr)).sum())
                B, *_ = C.backward_search(S64, yv[tr], d, crit)
                stored = sorted(json.loads(rec.reduct))
                rows.append(dict(dataset=name, seed=seed, fold=fold, pipeline=p, delta=d,
                                 stored_reduct=json.dumps(stored), float64_reduct=json.dumps(sorted(B)),
                                 equal=sorted(B) == stored, pairs_flip_A=flips, pairs_A=T64.size))
            del S64
    return name, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    L = [(n, l) for n, g, l in all_loaders() if g in ("A", "B")]
    with open(OUT, "w", newline="") as fh, ProcessPoolExecutor(max_workers=a.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for fu in as_completed([ex.submit(run, n, l) for n, l in L]):
            name, rows = fu.result()
            for r in rows:
                w.writerow(r)
            fh.flush()
            print(name, "equal", sum(r["equal"] for r in rows), "/", len(rows),
                  "flips", sum(r["pairs_flip_A"] for r in rows), flush=True)
