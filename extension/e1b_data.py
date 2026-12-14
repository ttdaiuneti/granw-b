"""E1b datasets (e1_config.md section 10.3): the six group-C benchmarks with MNAR 20% and
MCAR 40% missingness (group "D"). Does not modify the locked e1_data.py."""
import numpy as np
import pandas as pd

from e1_data import CACHE, DC_NAMES, INJECT_SEED, _imblearn_complete, all_loaders


def inject_v2(X, mechanism, rate, seed=INJECT_SEED):
    """MCAR: each cell missing with probability `rate`.
    MNAR: cell (i, j) missing with probability 2*rate*r_ij, r_ij = rank of x_ij within
    column j divided by n (tied values share their average rank), so larger values are more likely
    to be missing and the expected rate is `rate`; every column is affected."""
    rng = np.random.default_rng(seed)
    n, m = X.shape
    if mechanism == "MCAR":
        mask = rng.random((n, m)) < rate
    elif mechanism == "MNAR":
        r = X.rank(method="average").values / n
        mask = rng.random((n, m)) < np.clip(2 * rate * r, 0, 1)
    else:
        raise ValueError(mechanism)
    return X.mask(mask)


def _loader(name, mechanism, rate):
    def load():
        f = CACHE / f"{name}_{mechanism}_{int(rate * 100)}.csv"
        X, y, types = _imblearn_complete(name)
        if f.exists():
            Xm = pd.read_csv(f)
        else:
            Xm = inject_v2(X, mechanism, rate)
            Xm.to_csv(f, index=False)
        return Xm, y, types
    return load


def group_d():
    out = []
    for nm in DC_NAMES:
        out.append((f"{nm}_MNAR", "D", _loader(nm, "MNAR", 0.20)))
        out.append((f"{nm}_MCAR40", "D", _loader(nm, "MCAR", 0.40)))
    return out


def all_loaders_b():
    return all_loaders() + group_d()


if __name__ == "__main__":
    for name, g, load in group_d():
        X, y, t = load()
        c = np.bincount(y.values)
        rows_all_missing = int(X.isna().all(axis=1).sum())
        print(f"{g} {name:22s} n={len(X):5d} m={X.shape[1]:3d} IR={c.max()/c.min():6.2f} "
              f"miss={X.isna().values.mean():6.2%} rows_all_missing={rows_all_missing}")
