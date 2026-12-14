"""Faithful implementation of polar encoding (Lenz, Peralta, Cornelis, 2024, IEEE TFS,
DOI 10.1109/TFUZZ.2024.3367419, "Polar Encoding: A Simple Baseline Approach for
Classification With Missing Values" -- PDF in PP2/ref/, read in full before implementing).

Used as an alternative to median imputation for the external kNN/SVM baselines: unlike
imputation, polar encoding requires no imputed value and needs no parameter choice, so it
gives a second, independently-verified "no imputation" comparison point alongside GranW's
own native (COFRS-similarity-based) missing-value handling.

Two encodings from the paper (Section III):
  - Categorical attributes: one-hot encoding; a missing value is the all-zero vector
    (eq. 1's categorical case, stated in the surrounding text -- "For categorical
    attributes, polar encoding corresponds exactly to one-hot encoding, with missing
    values represented as zero vectors").
  - [0,1]-scaled numerical attributes, EUCLIDEAN variant (eq. 3 -- used, not the
    Boscovich/eq. 1 variant, because this project's external classifiers are both
    Euclidean-distance-based: sklearn's KNeighborsClassifier defaults to Minkowski p=2,
    and SVC's RBF kernel is a function of squared Euclidean distance):
        x |-> (sin(x*pi/2), cos(x*pi/2)),   missing |-> (0, 0).

Both attribute types map to exactly 2 output columns in this project's Euclidean setting,
consistent with the paper's own observation that categorical (one-hot per category, k
columns) and numerical (2 columns) polar encodings are instances of the same underlying
"map onto a subset of the unit sphere, missing -> origin" scheme; here all reduct
attributes are either continuous or categorical, so no attribute has more than 2 levels
after preprocessing except where genuinely categorical with >2 categories (handled by
plain one-hot below, not forced to 2 columns).

Input `X` is assumed already preprocess_minmax'd (continuous columns scaled to [0,1],
categorical columns integer-coded, matching how every other method in this project
consumes data) -- see prototype_medical_compare.py::preprocess_minmax.
"""
import numpy as np
import pandas as pd


def polar_encode(Xtr: pd.DataFrame, Xte: pd.DataFrame, B, attr_types):
    """Encode the reduct columns B of Xtr/Xte via polar encoding. Returns (Atr, Ate) as
    plain float ndarrays, safe to feed directly to sklearn's KNeighborsClassifier / SVC
    (no NaNs remain -- polar encoding is precisely what makes imputation unnecessary)."""
    cols = Xtr.columns.tolist()
    arr_tr = Xtr.values.astype(float)
    arr_te = Xte.values.astype(float)
    blocks_tr, blocks_te = [], []
    for c in B:
        col_name = cols[c]
        col_tr = arr_tr[:, c]
        col_te = arr_te[:, c]
        if attr_types[col_name] == "categorical":
            categories = sorted(set(col_tr[~np.isnan(col_tr)].tolist()))
            k = len(categories)
            cat_index = {v: i for i, v in enumerate(categories)}
            def onehot(col, k=k, cat_index=cat_index):
                out = np.zeros((len(col), max(k, 1)), dtype=float)
                for i, v in enumerate(col):
                    if not np.isnan(v) and v in cat_index:
                        out[i, cat_index[v]] = 1.0
                    # missing (or an unseen category) -> zero vector, eq. (1)
                return out
            blocks_tr.append(onehot(col_tr))
            blocks_te.append(onehot(col_te))
        else:
            def polar(col):
                out = np.zeros((len(col), 2), dtype=float)
                observed = ~np.isnan(col)
                x = col[observed]
                out[observed, 0] = np.sin(x * np.pi / 2)
                out[observed, 1] = np.cos(x * np.pi / 2)
                # missing -> (0, 0), eq. (3)
                return out
            blocks_tr.append(polar(col_tr))
            blocks_te.append(polar(col_te))
    Atr = np.concatenate(blocks_tr, axis=1) if blocks_tr else np.zeros((len(Xtr), 0))
    Ate = np.concatenate(blocks_te, axis=1) if blocks_te else np.zeros((len(Xte), 0))
    return Atr, Ate
