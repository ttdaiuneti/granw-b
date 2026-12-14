"""E1d (e1_config.md section 12): faithful re-implementation of Lenz, Peralta & Cornelis (2021),
interval-valued FRNN-OWA for missing values. Variants LENZ_mean (lambda=0.5) and LENZ_opt (lambda by
leave-one-out AUROC on the training fold, 21-point grid).
usage: python3 e1d_lenz.py [--workers N] [NAME ...]"""
import argparse, csv, os, time, warnings
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "e1d_out"; OUT.mkdir(exist_ok=True)
LAMBDAS = np.linspace(0.0, 1.0, 21)
KMAX = 20


def relations(A, B, is_cat, rng):
    """Pessimistic and optimistic mean-aggregated relations between rows of A (queries) and B (train)."""
    m = A.shape[1]
    Rmin = np.zeros((len(A), len(B)))
    Rmax = np.zeros((len(A), len(B)))
    for j in range(m):
        a, b = A[:, j][:, None], B[:, j][None, :]
        miss = np.isnan(a) | np.isnan(b)
        if is_cat[j]:
            r = (a == b).astype(float)
        else:
            r = np.clip(1.0 - np.abs(a - b) / rng[j], 0.0, 1.0)
        r = np.where(miss, 0.0, r)
        Rmin += r
        Rmax += np.where(miss, 1.0, r)
    return Rmin / m, Rmax / m


def owa_upper(R, y_tr, classes, exclude_self=False):
    """Upper-approximation membership per class: OWA (linearly decreasing weights) of the k largest
    similarities to members of the class; with exclude_self, R is square train x train and the diagonal
    (each training point's similarity to itself) is removed."""
    S = np.empty((R.shape[0], len(classes)))

    def owa(rows, k):
        w = np.arange(k, 0, -1, dtype=float); w /= w.sum()
        top = -np.sort(-rows, axis=1)[:, :k]
        return np.where(np.isfinite(top), top, 0.0) @ w

    for c, cl in enumerate(classes):
        cols = np.where(y_tr == cl)[0]
        Rc = R[:, cols].copy()
        if not exclude_self:
            S[:, c] = owa(Rc, max(1, min(KMAX, len(cols))))
            continue
        Rc[cols, np.arange(len(cols))] = -np.inf  # drop each training point's similarity to itself
        inside = np.zeros(R.shape[0], bool); inside[cols] = True
        S[~inside, c] = owa(Rc[~inside], max(1, min(KMAX, len(cols))))
        S[inside, c] = owa(Rc[inside], max(1, min(KMAX, len(cols) - 1)))
    return S


def auroc(y, S, classes):
    if len(classes) == 2:
        return roc_auc_score((y == classes[1]).astype(int), S[:, 1] - S[:, 0])
    P = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    return roc_auc_score(y, P, multi_class="ovo", labels=classes)  # Hand-Till


def predict(S, classes):
    return classes[np.argmax(S, axis=1)]  # argmax returns first max -> lowest class index on ties


def run_dataset(name):
    warnings.filterwarnings("ignore")
    import e1_run as R, e1_core as C
    from e1b_data import all_loaders_b
    from e1b_run import FIELDS, done_blocks
    L = {n: (g, l) for n, g, l in all_loaders_b()}
    group, loader = L[name]
    X, y, types = loader()
    Xdf, arr, is_cat = R._prep(X, types)
    yv = np.asarray(y); is_cat = np.array(is_cat)
    fout = OUT / f"{name}.csv"; done = done_blocks(fout)
    t0 = time.perf_counter()
    for seed in R.SEEDS:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X, y), 1):
            if (seed, fold) in done:
                continue
            classes = np.unique(yv[tr])
            Atr, Ate = arr[tr], arr[te]
            rng = np.nanmax(Atr, 0) - np.nanmin(Atr, 0)
            rng = np.where(~np.isfinite(rng) | (rng <= 0), 1.0, rng)
            t1 = time.perf_counter()
            # lambda by leave-one-out AUROC on the training fold
            Tmin, Tmax = relations(Atr, Atr, is_cat, rng)
            Smin, Smax = owa_upper(Tmin, yv[tr], classes, True), owa_upper(Tmax, yv[tr], classes, True)
            scores = [auroc(yv[tr], (1 - l) * Smin + l * Smax, classes) for l in LAMBDAS]
            lam = float(LAMBDAS[int(np.argmax(scores))])
            t_tune = time.perf_counter() - t1
            Qmin, Qmax = relations(Ate, Atr, is_cat, rng)
            Pmin, Pmax = owa_upper(Qmin, yv[tr], classes), owa_upper(Qmax, yv[tr], classes)
            rows = []
            for meth, l in (("LENZ_mean", 0.5), ("LENZ_opt", lam)):
                t2 = time.perf_counter()
                pr = predict((1 - l) * Pmin + l * Pmax, classes)
                acc, gm, wr, f1 = C.metrics(yv[te], pr, classes)
                rows.append(dict(dataset=name, group=group, seed=seed, fold=fold, method=meth, config=f"{l:.2f}",
                                 reduct="all", reduct_size=arr.shape[1], accuracy=acc, gmean=gm, worst_recall=wr,
                                 macro_f1=f1, time_tune_s=t_tune if meth == "LENZ_opt" else 0.0,
                                 time_eval_s=time.perf_counter() - t2))
            new = not fout.exists()
            with open(fout, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                for r in rows:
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
