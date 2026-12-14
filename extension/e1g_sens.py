"""E1g sensitivity runner (config: e1g_config.md). One CSV per dataset in e1g_out/,
appended one (seed, fold) block at a time; rerunning skips finished blocks.

usage: python3 e1g_sens.py [--workers N] [--check NAME] [NAME ...]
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
from e1_data import all_loaders, HERE  # noqa: E402
from e1_run import _prep, _sigma, SEEDS, DELTAS  # noqa: E402

OUT = HERE / "e1g_out"
OUT.mkdir(exist_ok=True)
DEFAULTS = {"M0": 5, "K0": 5, "EPS": 0.001, "TAU": 0.05}
PIPES = {"P2": "soft", "P4": "w0"}
GRID = [("m0", "M0", 1), ("m0", "M0", 10), ("k0", "K0", 1), ("k0", "K0", 3), ("k0", "K0", 10),
        ("eps", "EPS", 0.0), ("eps", "EPS", 0.01), ("tau", "TAU", 0.0), ("tau", "TAU", 0.10)]
FIELDS = ["dataset", "seed", "fold", "method", "param", "value", "delta", "reduct", "reduct_size",
          "accuracy", "gmean", "worst_recall", "time_reduct_s"]


def set_consts(**kw):
    for k, v in DEFAULTS.items():
        setattr(C, k, kw.get(k, v))


def selected_delta(name):
    d = pd.read_csv(HERE / "e1_out" / f"{name}.csv")
    d = d[d.method.isin(list(PIPES))]
    return {(int(r.seed), int(r.fold), r.method): (float(r.delta), json.loads(r.reduct), float(r.gmean))
            for r in d.itertuples()}


def run_fold(name, X, y, types, seed, fold, tr, te, sel):
    Xdf, arr, is_cat = _prep(X, types)
    yv = np.asarray(y)
    sigma, _ = _sigma(Xdf.iloc[tr], types)
    S = C.build_S(arr[tr], is_cat, sigma)
    labels = np.unique(yv[tr])
    rows, cache = [], {}

    def search(crit, d):
        key = (crit, d, C.EPS, C.TAU, C.M0 if crit == "w0" else None)
        if key not in cache:
            t0 = time.perf_counter()
            B, *_ = C.backward_search(S, yv[tr], d, crit)
            cache[key] = (sorted(B), time.perf_counter() - t0)
        return cache[key]

    def emit(p, param, value, d):
        B, t = search(PIPES[p], d)
        pred = C.granule_predict(arr[tr], yv[tr], arr[te], B, is_cat, sigma, d, True)
        acc, gm, wr, _ = C.metrics(yv[te], pred, labels)
        rows.append({"dataset": name, "seed": seed, "fold": fold, "method": p, "param": param,
                     "value": value, "delta": d, "reduct": json.dumps(B), "reduct_size": len(B),
                     "accuracy": acc, "gmean": gm, "worst_recall": wr, "time_reduct_s": t})
        return B, gm

    set_consts()
    for p in PIPES:
        d0, B0, g0 = sel[(seed, fold, p)]
        B, gm = emit(p, "default", "", d0)
        if B != sorted(B0) or abs(gm - g0) > 1e-12:
            raise RuntimeError(f"reproduction check failed: {name} {seed} {fold} {p}: {B} vs {B0}, {gm} vs {g0}")
        for d in DELTAS:
            emit(p, "delta", d, d)
    for param, const, v in GRID:
        set_consts(**{const: v})
        for p in PIPES:
            emit(p, param, v, sel[(seed, fold, p)][0])
    set_consts()
    return rows


def done_blocks(f):
    if not f.exists():
        return set()
    with open(f) as fh:
        return {(int(r["seed"]), int(r["fold"])) for r in csv.DictReader(fh)}


def run_dataset(name, only_first=False):
    warnings.filterwarnings("ignore")
    loader = {n: l for n, g, l in all_loaders()}[name]
    X, y, types = loader()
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
                if only_first:
                    return f"{name}: first block ok ({time.perf_counter() - t0:.1f}s)"
    return f"{name}: done ({time.perf_counter() - t0:.0f}s)"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check", default=None)
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    if a.check:
        print(run_dataset(a.check, only_first=True))
        raise SystemExit
    names = a.names or [n for n, g, l in all_loaders() if g in ("A", "B")]
    # largest first so the long datasets start early
    order = ["Sick", "Hypothyroid", "Mushroom", "Cylinder_Bands", "Anneal", "Credit", "Pima", "Mammographic"]
    names = sorted(names, key=lambda n: order.index(n) if n in order else len(order))
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_dataset, n): n for n in names}
        for fu in as_completed(futs):
            print(fu.result(), flush=True)
