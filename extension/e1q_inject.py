"""E1q (e1q_config.md): groups C and D with another realisation of the injected missingness.

Path map, no locked file is touched: patch(seed) replaces the group-C loader of e1_data and the group-D loader of
e1b_data so that every injection uses `seed` instead of INJECT_SEED = 2026, with the same mechanisms as the paper
(MCAR 20%, MAR 20% with average ranks on the driver column as in mar_avg.py, MNAR 20%, MCAR 40%). Injected tables
are cached in e1q/cache/s<seed>/. patch(2026) must reproduce the cached tables of the locked runs (check_identity).
"""
import os

import numpy as np
import pandas as pd

import e1_data
import e1b_data
import mar_avg
from e1_data import HERE, INJECT_RATE, _imblearn_complete

ROOT = HERE / "e1q"


def cache_dir(seed):
    p = ROOT / "cache" / f"s{seed}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _cached(f, make):
    """Atomic: the table is written to a temporary file and renamed, so a parallel reader never sees a partial file."""
    if not f.exists():
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        make().to_csv(tmp, index=False)
        os.replace(tmp, f)
    return pd.read_csv(f)          # same dtype round trip as the locked loaders


def patch(seed):
    cdir = cache_dir(seed)

    def _dc_loader(name, mechanism):
        def load():
            X, y, types = _imblearn_complete(name)
            if mechanism == "MAR":
                Xm = _cached(cdir / f"{name}_MARavg_{int(INJECT_RATE * 100)}.csv",
                             lambda: mar_avg.inject_mar_avg(X, seed=seed))
            else:
                Xm = _cached(cdir / f"{name}_{mechanism}_{int(INJECT_RATE * 100)}.csv",
                             lambda: e1_data.inject(X, mechanism, seed=seed))
            return Xm, y, types
        return load

    def _loader(name, mechanism, rate):
        def load():
            X, y, types = _imblearn_complete(name)
            Xm = _cached(cdir / f"{name}_{mechanism}_{int(rate * 100)}.csv",
                         lambda: e1b_data.inject_v2(X, mechanism, rate, seed=seed))
            return Xm, y, types
        return load

    e1_data._dc_loader = _dc_loader
    e1b_data._loader = _loader


def check_identity():
    """Injection with seed 2026 through this module equals the cached tables of the locked runs."""
    out = []
    for nm in e1_data.DC_NAMES:
        X, _, _ = _imblearn_complete(nm)
        pairs = [(mar_avg.inject_mar_avg(X, seed=2026), mar_avg.CACHE / f"{nm}_MARavg_20.csv"),
                 (e1_data.inject(X, "MCAR", seed=2026), e1_data.CACHE / f"{nm}_MCAR_20.csv"),
                 (e1b_data.inject_v2(X, "MNAR", 0.20, seed=2026), e1_data.CACHE / f"{nm}_MNAR_20.csv"),
                 (e1b_data.inject_v2(X, "MCAR", 0.40, seed=2026), e1_data.CACHE / f"{nm}_MCAR_40.csv")]
        for new, f in pairs:
            old = pd.read_csv(f)
            same = (new.isna().values == old.isna().values).all() and \
                np.allclose(new.fillna(-9).values.astype(float), old.fillna(-9).values.astype(float))
            out.append((f.name, bool(same)))
    return out


if __name__ == "__main__":
    res = check_identity()
    for f, ok in res:
        print(("OK  " if ok else "DIFF"), f)
    print(sum(ok for _, ok in res), "of", len(res), "identical")
