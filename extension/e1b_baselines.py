"""Fair external baselines (e1_config.md section 10.1): nominal attributes one-hot
encoded, SMOTE-NC / SMOTEN for mixed / all-nominal data, MICE conditioned on the one-hot
nominals, polar encoding on fold-wise scaled values, and the same six-configuration
inner-CV budget that delta receives in the COFRS pipelines. All preprocessing and
oversampling is fit on the (inner or outer) training part only."""
import time
import warnings

import numpy as np
from sklearn.model_selection import StratifiedKFold

import e1_core as C

SVM_GRID = [(c, g) for c in (0.1, 1.0, 10.0) for g in ("scale", 0.1)]
KNN_GRID = [1, 3, 5, 7, 9, 11]
MODELS = ["kNN_T", "SVM_T", "SVM_bal_T", "SMOTE_kNN_T", "SMOTE_SVM_T", "MICE_SMOTE_SVM_T",
          "kNN_polar_T", "SVM_polar_T"]


class Prep:
    """Fold-wise preprocessing. impute: 'simple' (median / mode) or 'mice'."""

    def __init__(self, A, is_cat, impute, seed):
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
        self.cat = np.where(is_cat)[0]
        self.con = np.where(~np.asarray(is_cat))[0]
        self.impute = impute
        if len(self.cat):
            self.cat_imp = SimpleImputer(strategy="most_frequent").fit(A[:, self.cat])
            self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
                self.cat_imp.transform(A[:, self.cat]))
        if len(self.con):
            if impute == "mice":
                from sklearn.experimental import enable_iterative_imputer  # noqa: F401
                from sklearn.impute import IterativeImputer
                self.mice = IterativeImputer(max_iter=10, random_state=seed).fit(self._mice_in(A))
                Acon = self.mice.transform(self._mice_in(A))[:, :len(self.con)]
            else:
                self.con_imp = SimpleImputer(strategy="median").fit(A[:, self.con])
                Acon = self.con_imp.transform(A[:, self.con])
            self.sc = MinMaxScaler().fit(Acon)

    def _mice_in(self, A):
        parts = [A[:, self.con]]
        if len(self.cat):
            parts.append(self.ohe.transform(self.cat_imp.transform(A[:, self.cat])))
        return np.hstack(parts)

    def parts(self, A):
        """(continuous imputed+scaled, nominal imputed codes)."""
        con = np.empty((len(A), 0))
        cat = np.empty((len(A), 0))
        if len(self.con):
            if self.impute == "mice":
                raw = self.mice.transform(self._mice_in(A))[:, :len(self.con)]
            else:
                raw = self.con_imp.transform(A[:, self.con])
            con = np.clip(self.sc.transform(raw), -1, 2)
        if len(self.cat):
            cat = self.cat_imp.transform(A[:, self.cat])
        return con, cat

    def encode(self, con, cat):
        if cat.shape[1]:
            return np.hstack([con, self.ohe.transform(cat)])
        return con


def _smote(con, cat, y, seed):
    from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC
    k = int(min(5, np.unique(y, return_counts=True)[1].min() - 1))
    if k < 1:
        return con, cat, y
    if cat.shape[1] and con.shape[1]:
        Z = np.hstack([con, cat])
        s = SMOTENC(categorical_features=list(range(con.shape[1], Z.shape[1])), k_neighbors=k,
                    random_state=seed)
        Zr, yr = s.fit_resample(Z, y)
        return Zr[:, :con.shape[1]], Zr[:, con.shape[1]:], yr
    if cat.shape[1]:
        catr, yr = SMOTEN(k_neighbors=k, random_state=seed).fit_resample(cat, y)
        return np.empty((len(yr), 0)), catr, yr
    conr, yr = SMOTE(k_neighbors=k, random_state=seed).fit_resample(con, y)
    return conr, np.empty((len(yr), 0)), yr


def _clf(model, cfg):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    if model.startswith(("kNN", "SMOTE_kNN")):
        return KNeighborsClassifier(n_neighbors=cfg)
    c, g = cfg
    return SVC(kernel="rbf", C=c, gamma=g,
               class_weight="balanced" if model == "SVM_bal_T" else None)


def _fit_predict(model, cfg, A, ytr, B, is_cat, types, cols, seed):
    """Train `model` with configuration `cfg` on rows A (raw coded matrix), predict B."""
    if model.endswith("polar_T"):
        import pandas as pd
        from pp2_polar_encoding import polar_encode
        Atr, Bte = A.copy(), B.copy()
        con = np.where(~np.asarray(is_cat))[0]
        if len(con):
            lo = np.nanmin(A[:, con], axis=0)
            rng = np.nanmax(A[:, con], axis=0) - lo
            lo = np.where(np.isnan(lo), 0.0, lo)
            rng = np.where(np.isnan(rng) | (rng <= 0), 1.0, rng)
            Atr[:, con] = (A[:, con] - lo) / rng
            Bte[:, con] = (B[:, con] - lo) / rng
        Ptr, Pte = polar_encode(pd.DataFrame(Atr, columns=cols), pd.DataFrame(Bte, columns=cols),
                                list(range(A.shape[1])), types)
        return _clf(model.replace("_polar", ""), cfg).fit(Ptr, ytr).predict(Pte)
    # Tiền xử lý (điền khuyết, SMOTE) không phụ thuộc cfg: lưu đệm theo dữ liệu để không tính lại cho
    # từng cấu hình của lưới. Kết quả giống hệt (cùng đầu vào, cùng random_state).
    impute = "mice" if model.startswith("MICE") else "simple"
    key = (impute, "SMOTE" in model, seed, A.shape, B.shape,
           hash(np.ascontiguousarray(A).tobytes()), hash(np.ascontiguousarray(B).tobytes()),
           hash(np.ascontiguousarray(ytr).tobytes()))
    if key not in _PREP_CACHE:
        p = Prep(A, is_cat, impute, seed)
        con, cat = p.parts(A)
        yfit = ytr
        if "SMOTE" in model:
            con, cat, yfit = _smote(con, cat, ytr, seed)
        cb, kb = p.parts(B)
        _PREP_CACHE[key] = (p.encode(con, cat), yfit, p.encode(cb, kb))
    Xtr, yfit, Xte = _PREP_CACHE[key]
    return _clf(model, cfg).fit(Xtr, yfit).predict(Xte)


def grid(model):
    return KNN_GRID if "kNN" in model else SVM_GRID


_PREP_CACHE = {}


def run_fair_baselines(arr, y, tr, te, is_cat, types, cols, seed, fold):
    """Rows (one per model) for one outer fold; arr is the coded matrix with NaN."""
    warnings.filterwarnings("ignore")
    _PREP_CACHE.clear()
    labels = np.unique(y[tr])
    inner = list(StratifiedKFold(3, shuffle=True, random_state=seed * 100 + fold).split(arr[tr], y[tr]))
    rows = []
    for model in MODELS:
        t0 = time.perf_counter()
        scores = []
        for cfg in grid(model):
            s = 0.0
            for itr, iva in inner:
                a, b = tr[itr], tr[iva]
                try:
                    pr = _fit_predict(model, cfg, arr[a], y[a], arr[b], is_cat, types, cols, seed)
                    s += C.metrics(y[b], pr, np.unique(y[a]))[1]
                except Exception as e:  # recorded, not silently dropped
                    warnings.warn(f"{model} {cfg} inner failed: {e}")
                    s += -1.0
            scores.append(s)
        best = grid(model)[int(np.argmax(scores))]
        t_tune = time.perf_counter() - t0
        t1 = time.perf_counter()
        try:
            pred = _fit_predict(model, best, arr[tr], y[tr], arr[te], is_cat, types, cols, seed)
            acc, gm, wr, f1 = C.metrics(y[te], pred, labels)
        except Exception as e:
            warnings.warn(f"{model} outer failed: {e}")
            acc = gm = wr = f1 = float("nan")
        rows.append({"method": model, "config": str(best), "accuracy": acc, "gmean": gm,
                     "worst_recall": wr, "macro_f1": f1, "time_tune_s": t_tune,
                     "time_eval_s": time.perf_counter() - t1})
    return rows
