"""MAR with average ranks on the driver column.

The locked E1 code (e1_data.inject) breaks ties on the driver by row order. The paper uses
average ranks, so tied rows share one removal probability, as in MNAR.
This module is a path map: it patches the group-C MAR loader at run time and keeps every
MAR result under extension/e1h/, so no locked file is touched.

patch()          -> MAR loaders inject with average ranks, cached in e1h/cache/
outdir(stage)    -> e1h/<stage>  (stage in e1_out, e1b_out, e1c_out, e1d_out)
swap_mar(df, st) -> replace the *_MAR rows of a result frame by those in e1h/<stage>
"""
import glob

import numpy as np
import pandas as pd

import e1_data
from e1_data import HERE, INJECT_RATE, INJECT_SEED, _imblearn_complete

ROOT = HERE / "e1h"
CACHE = ROOT / "cache"


def outdir(stage):
    p = ROOT / stage
    p.mkdir(parents=True, exist_ok=True)
    return p


def inject_mar_avg(X, rate=INJECT_RATE, seed=INJECT_SEED):
    """As e1_data.inject(X, "MAR") except that tied driver values share their average rank."""
    rng = np.random.default_rng(seed)
    n, m = X.shape
    r = X.iloc[:, 0].rank(method="average").values / n
    p = np.clip(2 * rate * r, 0, 1)[:, None]
    mask = rng.random((n, m)) < p
    mask[:, 0] = False
    return X.mask(mask)


def patch():
    orig = e1_data._dc_loader
    CACHE.mkdir(parents=True, exist_ok=True)

    def _dc_loader(name, mechanism):
        if mechanism != "MAR":
            return orig(name, mechanism)

        def load():
            f = CACHE / f"{name}_MARavg_{int(INJECT_RATE * 100)}.csv"
            X, y, types = _imblearn_complete(name)
            if f.exists():
                Xm = pd.read_csv(f)
            else:
                Xm = inject_mar_avg(X)
                Xm.to_csv(f, index=False)
            return Xm, y, types
        return load

    e1_data._dc_loader = _dc_loader


def swap_mar(df, stage):
    """Drop the *_MAR rows of df and append the average-rank rows of e1h/<stage>."""
    fs = sorted(glob.glob(str(ROOT / stage / "*_MAR.csv")))
    if df.empty:
        return df
    assert len(fs) == 6, f"e1h/{stage}: {len(fs)} of 6 MAR conditions"
    new = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    keep = ~df.dataset.astype(str).str.endswith("_MAR")
    return pd.concat([df[keep], new], ignore_index=True)
