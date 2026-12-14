"""E1 datasets: D-A (15 PP2 benchmarks, unchanged loaders), D-B (natural missingness,
OpenML), D-C (imbalanced-learn benchmark, complete, with injected MCAR/MAR at 20%).
Every loader returns (X: DataFrame with NaN, y: Series of ints, attr_types: col->type),
type in {"continuous", "categorical"}, matching the PP2 loaders."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
CACHE = HERE / "data_cache"
CACHE.mkdir(exist_ok=True)

from baseline_ifrowann_faithful import LOADERS as DA_LOADERS  # noqa: E402

INJECT_SEED = 2026
INJECT_RATE = 0.20


def _encode_y(y):
    codes, _ = pd.factorize(pd.Series(y).astype(str), sort=True)
    return pd.Series(codes, name="y")


def _drop_uninformative(X, attr_types):
    """New datasets only: drop columns that are entirely missing or constant on observed
    values -- they add a fixed term to |A| (R_CO normalisation) without carrying signal."""
    keep = [c for c in X.columns if X[c].notna().any() and X[c].dropna().nunique() > 1]
    return X[keep].copy(), {c: attr_types[c] for c in keep}


def _openml(data_id):
    from sklearn.datasets import fetch_openml
    b = fetch_openml(data_id=data_id, as_frame=True, data_home=str(CACHE / "openml"),
                     parser="auto")
    X = b.data.copy()
    types = {}
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            types[c] = "continuous"
        else:
            types[c] = "categorical"
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    X, types = _drop_uninformative(X, types)
    return X.reset_index(drop=True), _encode_y(b.target), types


def load_sick():
    return _openml(38)


def load_anneal():
    return _openml(2)


DC_NAMES = ["ecoli", "yeast_me2", "solar_flare_m0", "oil", "car_eval_4", "libras_move"]


def _imblearn_complete(name):
    from imblearn.datasets import fetch_datasets
    d = fetch_datasets(filter_data=(name,), data_home=str(CACHE / "imblearn"))[name]
    X = pd.DataFrame(d.data, columns=[f"a{j}" for j in range(d.data.shape[1])])
    types = {c: ("categorical" if set(np.unique(X[c])) <= {0.0, 1.0} else "continuous")
             for c in X.columns}
    X, types = _drop_uninformative(X, types)
    return X, _encode_y(d.target), types


def inject(X, mechanism, rate=INJECT_RATE, seed=INJECT_SEED):
    """MCAR: each cell missing independently with probability `rate`.
    MAR: column 0 (driver) is never masked; cell (i, j), j>0, is missing with probability
    2*rate*r_i where r_i in (0,1] is the rank of row i on the driver column divided by n,
    so the expected rate is `rate` and missingness depends only on an observed value."""
    rng = np.random.default_rng(seed)
    Xm = X.copy()
    n, m = X.shape
    if mechanism == "MCAR":
        mask = rng.random((n, m)) < rate
    elif mechanism == "MAR":
        r = X.iloc[:, 0].rank(method="first").values / n
        p = np.clip(2 * rate * r, 0, 1)[:, None]
        mask = rng.random((n, m)) < p
        mask[:, 0] = False
    else:
        raise ValueError(mechanism)
    Xm = Xm.mask(mask)
    return Xm


def _dc_loader(name, mechanism):
    def load():
        f = CACHE / f"{name}_{mechanism}_{int(INJECT_RATE*100)}.csv"
        X, y, types = _imblearn_complete(name)
        if f.exists():
            Xm = pd.read_csv(f)
        else:
            Xm = inject(X, mechanism)
            Xm.to_csv(f, index=False)
        return Xm, y, types
    return load


def all_loaders():
    """[(name, group, loader)] in a fixed order."""
    out = [(n, "A", l) for n, l in DA_LOADERS]
    out += [("Sick", "B", load_sick), ("Anneal", "B", load_anneal)]
    for nm in DC_NAMES:
        for mech in ("MCAR", "MAR"):
            out.append((f"{nm}_{mech}", "C", _dc_loader(nm, mech)))
    return out


if __name__ == "__main__":
    for name, g, load in all_loaders():
        X, y, t = load()
        c = np.bincount(y.values)
        print(f"{g} {name:22s} n={len(X):5d} m={X.shape[1]:3d} K={len(c)} "
              f"IR={c.max()/c.min():6.2f} miss={X.isna().values.mean():6.2%} "
              f"cat={sum(v=='categorical' for v in t.values())}")
