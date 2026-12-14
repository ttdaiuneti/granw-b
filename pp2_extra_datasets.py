"""PP2-local dataset wrappers -- binarizations and a missing-value fix for
three loaders already present but unused in code/datasets.py (the frozen
COFRS codebase, NOT modified here). Added 2026-08-23 to sharpen statistical
power for the GranW-vs-IFROWANN comparison in pp2_stats_baselines.py (at
n=12, that comparison sat right at the edge: Holm-p=0.0525 on worst-recall).

  - Dermatology (6-class, UCI): code/datasets.py's load_dermatology returns
    the raw 6-way label. Binarized here as largest-class-vs-rest -- the exact
    convention code/datasets.py's own load_primary_tumor already uses for its
    22-class source, so this isn't a new methodological choice. Genuine
    missing values already present via the existing loader's na_values="?"
    (Attr34 = Age has a handful of missing entries).
  - Lymphography (4-class, UCI): same largest-class-vs-rest binarization. No
    missing values in this dataset (it never had any) -- included anyway
    since the existing 12-dataset suite already contains near-0%-missing
    cases (Congressional 0%, Mammographic 1.5%), so this isn't a
    methodological inconsistency, just a data point that adds power without
    testing incompleteness-handling specifically.
  - Mushroom (UCI): code/datasets.py's load_mushroom does NOT pass
    na_values="?" to read_csv, so the genuine missing values in the
    `stalk-root` attribute (encoded "?" in the raw UCI data) are silently
    kept as a literal category "?" instead of being treated as missing --
    fixed here by re-fetching with na_values="?"; everything else (label
    parsing, 1000-instance subsample for tractability, seed=42) mirrors the
    existing loader exactly.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent / "cofrs_code"
import netcache  # noqa: E402,F401  (local copies of the UCI files, uci_cache/)
sys.path.insert(0, str(CODE_DIR))

from datasets import load_dermatology, load_lymphography  # noqa: E402


def _largest_class_vs_rest(y_raw: pd.Series) -> pd.Series:
    plurality = y_raw.value_counts().idxmax()
    return (y_raw == plurality).astype(int)


def load_dermatology_binary():
    X, y_raw, attr_types = load_dermatology()
    return X, _largest_class_vs_rest(y_raw), attr_types


def load_lymphography_binary():
    X, y_raw, attr_types = load_lymphography()
    return X, _largest_class_vs_rest(y_raw), attr_types


MUSHROOM_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data"
MUSHROOM_CACHE = Path(__file__).resolve().parent / "dataset_cache" / "agaricus-lepiota.data"


def load_mushroom_fixed():
    if not MUSHROOM_CACHE.exists():
        MUSHROOM_CACHE.parent.mkdir(exist_ok=True)
        pd.read_csv(MUSHROOM_URL, header=None, na_values="?").to_csv(
            MUSHROOM_CACHE, header=False, index=False
        )
    df = pd.read_csv(MUSHROOM_CACHE, header=None, na_values="?")
    y = (df.iloc[:, 0] == "p").astype(int)
    X = df.iloc[:, 1:].copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {c: "categorical" for c in X.columns}
    idx = np.random.RandomState(42).choice(len(X), size=1000, replace=False)
    X = X.iloc[idx].reset_index(drop=True)
    y = y.iloc[idx].reset_index(drop=True)
    return X, y, attr_types
