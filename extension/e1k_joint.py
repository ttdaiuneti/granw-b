"""E1k (e1k_config.md): epsilon, tau, m0 and k0 changed together to the two corners of
the E1g grid, at the delta selected in each fold. Same folds, same reproduction check as E1g.
One CSV per dataset in e1k_out/; rerunning skips finished blocks.

usage: python3 e1k_joint.py [--workers N] [NAME ...]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import e1_core as C  # noqa: E402
from e1_data import all_loaders, HERE  # noqa: E402
from e1_run import _prep, _sigma, SEEDS  # noqa: E402
from e1g_sens import set_consts, selected_delta, PIPES, FIELDS, done_blocks  # noqa: E402

OUT = HERE / "e1k_out"
OUT.mkdir(exist_ok=True)
CORNERS = {"joint_low": {"EPS": 0.0, "TAU": 0.0, "M0": 1, "K0": 1},
           "joint_high": {"EPS": 0.01, "TAU": 0.10, "M0": 10, "K0": 10}}


def run_fold(name, X, y, types, seed, fold, tr, te, sel):
    Xdf, arr, is_cat = _prep(X, types)
    yv = np.asarray(y)
    sigma, _ = _sigma(Xdf.iloc[tr], types)
    S = C.build_S(arr[tr], is_cat, sigma)
    labels = np.unique(yv[tr])
    rows = []

    def emit(p, param, d):
        t0 = time.perf_counter()
        B, *_ = C.backward_search(S, yv[tr], d, PIPES[p])
        t = time.perf_counter() - t0
        B = sorted(B)
        pred = C.granule_predict(arr[tr], yv[tr], arr[te], B, is_cat, sigma, d, True)
        acc, gm, wr, _ = C.metrics(yv[te], pred, labels)
        rows.append({"dataset": name, "seed": seed, "fold": fold, "method": p, "param": param, "value": "",
                     "delta": d, "reduct": json.dumps(B), "reduct_size": len(B), "accuracy": acc,
                     "gmean": gm, "worst_recall": wr, "time_reduct_s": t})
        return B, gm

    set_consts()
    for p in PIPES:
        d0, B0, g0 = sel[(seed, fold, p)]
        B, gm = emit(p, "default", d0)
        if B != sorted(B0) or abs(gm - g0) > 1e-12:
            raise RuntimeError(f"reproduction check failed: {name} {seed} {fold} {p}")
    for corner, consts in CORNERS.items():
        set_consts(**consts)
        for p in PIPES:
            emit(p, corner, sel[(seed, fold, p)][0])
    set_consts()
    return rows


def run_dataset(name):
    warnings.filterwarnings("ignore")
    X, y, types = {n: l for n, g, l in all_loaders()}[name]()
    sel = selected_delta(name)
    f = OUT / f"{name}.csv"
    done = done_blocks(f)
    new = not f.exists()
    t0 = time.perf_counter()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for seed in SEEDS:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(cv.split(X, y), 1):
                if (seed, fold) in done:
                    continue
                w.writerows(run_fold(name, X, y, types, seed, fold, tr, te, sel))
                fh.flush()
    return f"{name}: done ({time.perf_counter() - t0:.0f}s)"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    names = a.names or [n for n, g, l in all_loaders() if g in ("A", "B")]
    order = ["Sick", "Hypothyroid", "Mushroom", "Cylinder_Bands", "Anneal", "Credit", "Pima", "Mammographic"]
    names = sorted(names, key=lambda n: order.index(n) if n in order else len(order))
    with ProcessPoolExecutor(a.workers) as ex:
        for fu in as_completed([ex.submit(run_dataset, n) for n in names]):
            print(fu.result(), flush=True)
