"""Sensitivity check: MAR with ties on the driver column
sharing one probability (average rank) instead of row order (rank method="first").
Only the two datasets whose driver is a 0/1 column, where row order changes the
probabilities materially (solar_flare_m0, car_eval_4). Same seed, rate, folds and
pipelines as E1 group C; output goes to e1h_out/ (E1 results stay untouched).

usage: python3 e1h_mar_avgrank.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import csv  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from e1_data import HERE, INJECT_RATE, INJECT_SEED, _imblearn_complete  # noqa: E402
from e1_run import FIELDS, SEEDS, done_blocks, run_fold  # noqa: E402

OUT = HERE / "e1h_out"
OUT.mkdir(exist_ok=True)
NAMES = ["solar_flare_m0", "car_eval_4"]


def inject_mar_avg(X, rate=INJECT_RATE, seed=INJECT_SEED):
    """As e1_data.inject(MAR) but tied driver values share their average rank."""
    rng = np.random.default_rng(seed)
    n, m = X.shape
    r = X.iloc[:, 0].rank(method="average").values / n
    p = np.clip(2 * rate * r, 0, 1)[:, None]
    mask = rng.random((n, m)) < p
    mask[:, 0] = False
    return X.mask(mask)


def run(name):
    warnings.filterwarnings("ignore")
    X, y, types = _imblearn_complete(name)
    Xm = inject_mar_avg(X)
    tag = f"{name}_MARavg"
    f = OUT / f"{tag}.csv"
    done = done_blocks(f)
    new = not f.exists()
    t0 = time.perf_counter()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for seed in SEEDS:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(cv.split(Xm, y), 1):
                if (seed, fold) in done:
                    continue
                for r in run_fold(tag, "C", Xm, y, types, seed, fold, tr, te):
                    w.writerow({k: r.get(k, "") for k in FIELDS})
                fh.flush()
    return tag, time.perf_counter() - t0, float(Xm.isna().values.mean())


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as ex:
        for fu in as_completed([ex.submit(run, n) for n in NAMES]):
            tag, t, miss = fu.result()
            print(f"DONE {tag} {t/60:.1f} min missing={miss:.4f}", flush=True)
