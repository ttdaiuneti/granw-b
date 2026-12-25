"""Fold-wise scaling layer (e1p_config.md). The external methods were rerun on the table without the global min-max
of e1_run._prep (E1p, e1p_out/). apply(df, stage) replaces, in a result frame read from a locked folder, the
accuracy, G-mean, worst-class recall, macro-F1 and configuration of every external-method row by its E1p value.
Run times and every other column are kept. Locked files are not touched.

stage: "e1_out" (untuned external methods; kNN_polar/SVM_polar excluded, see e1n_polar_foldwise), "e1b_out" (tuned,
and IFROWANN of group D), "e1c_out" (on the GranW-B reduct), "e1d_out" (Lenz et al.).
"""
import glob
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE / "e1p_out"
KEY = ["dataset", "seed", "fold", "method"]
VALS = ["accuracy", "gmean", "worst_recall", "macro_f1", "config"]
METHODS = {
    "e1_out": {"kNN", "SVM", "SVM_bal", "SMOTE_kNN", "SMOTE_SVM", "MICE_SMOTE_SVM", "IFROWANN"},
    "e1b_out": {"kNN_T", "SVM_T", "SVM_bal_T", "SMOTE_kNN_T", "SMOTE_SVM_T", "MICE_SMOTE_SVM_T", "kNN_polar_T",
                "SVM_polar_T", "IFROWANN"},
    "e1c_out": {"SVM_bal_T@B4", "SMOTE_SVM_T@B4", "kNN_T@B4"},
    "e1d_out": {"LENZ_mean", "LENZ_opt"},
}


@lru_cache(maxsize=None)
def _rows(stage):
    if stage == "e1d_out":
        fs = sorted(glob.glob(str(P / "lenz" / "*.csv")))
        d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    else:
        fs = sorted(glob.glob(str(P / "*.csv")))
        d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        d = d[d.source == stage]
    d = d[d.method.isin(METHODS[stage])]
    assert not d.duplicated(KEY).any(), f"duplicate E1p rows in {stage}"
    return d[KEY + [c for c in VALS if c in d.columns]].copy()


def apply(df, stage):
    """Replace the external-method rows of df (read from the locked folder `stage`) by their E1p values.
    Every such row must have an E1p counterpart; rows of other methods are returned unchanged."""
    if df.empty or stage not in METHODS:
        return df
    new = _rows(stage)
    mask = df.method.isin(METHODS[stage])
    tgt = df[mask].drop(columns=[c for c in VALS if c in new.columns and c in df.columns])
    merged = tgt.merge(new, on=KEY, how="left", validate="one_to_one", indicator=True)
    miss = int((merged._merge != "both").sum())
    assert miss == 0, f"{stage}: {miss} external rows without an E1p value"
    merged = merged.drop(columns="_merge")
    merged = merged[df.columns.intersection(merged.columns).tolist() +
                    [c for c in merged.columns if c not in df.columns]]
    out = pd.concat([df[~mask], merged], ignore_index=True)
    return out[[c for c in df.columns] + [c for c in out.columns if c not in df.columns]]
