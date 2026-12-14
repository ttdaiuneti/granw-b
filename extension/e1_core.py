"""E1 core: per-attribute similarity cache, the four reduct criteria, the
epsilon-tolerant backward search with the O(m^2 n^2) subtraction update, and the GranW /
unweighted granule classifier.

T denotes the UNNORMALISED similarity sum, T = |A| * R_CO^B; the granule test
R_CO^B >= delta is evaluated as T >= delta*|A| - TOL, so categorical ties at the
boundary do not depend on floating-point round-off (theory_balanced_reduct.tex, Alg. 2).
"""
import numpy as np

TOL = 1e-9
REL_TIE = 1e-12


def topk_with_ties(rows, k):
    """Per row, the indices whose value is >= the k-th largest value (up to REL_TIE):
    the k nearest points together with every point tied with the k-th one. Order-free,
    so the neighbourhood does not depend on how a sort breaks ties."""
    out = []
    for r in range(rows.shape[0]):
        row = rows[r]
        kk = min(k, row.shape[0])
        kth = np.partition(row, -kk)[-kk]
        out.append(np.where(row >= kth - REL_TIE * max(abs(kth), 1e-300))[0])
    return out


def argmax_lowest(mass):
    """Arg-max per row; classes within REL_TIE (relative) of the maximum tie, lowest wins."""
    mx = mass.max(axis=1, keepdims=True)
    return np.argmax(mass >= mx - REL_TIE * np.abs(mx), axis=1)
M0, K0 = 5, 5
EPS, TAU = 0.001, 0.05


def attr_sim(col_a, col_b, is_cat, sigma):
    """s_a(x, y) for all pairs (rows of col_a vs rows of col_b); 0 when either missing."""
    a = col_a[:, None]
    b = col_b[None, :]
    both = ~np.isnan(a) & ~np.isnan(b)
    if is_cat:
        s = (a == b).astype(float)
    else:
        d = np.abs(a - b)
        s = (d == 0).astype(float) if sigma <= 1e-12 else np.exp(-(d ** 2) / (sigma ** 2))
    return np.where(both, s, 0.0)


def build_S(arr, is_cat, sigma):
    """(m, n, n) float32 cache of s_a on the training set."""
    m = arr.shape[1]
    S = np.empty((m, arr.shape[0], arr.shape[0]), dtype=np.float32)
    for c in range(m):
        S[c] = attr_sim(arr[:, c], arr[:, c], is_cat[c], sigma[c])
    return S


def _onehot(y):
    classes = np.unique(y)
    return classes, (y[:, None] == classes[None, :]).astype(float)


def _masses(T, y, thr, loo, fallback, weighted):
    """Per-object class masses on the training set. loo: exclude self from the granule and
    from the class counts; fallback: k0 nearest when the granule is empty."""
    classes, oh = _onehot(y)
    n = len(y)
    mask = T >= thr
    if loo:
        np.fill_diagonal(mask, False)
    W = np.where(mask, T, 0.0)
    if fallback:
        empty = np.where(~mask.any(axis=1))[0]
        if len(empty):
            Tl = T[empty].copy()
            if loo:
                Tl[np.arange(len(empty)), empty] = -np.inf
            nn = topk_with_ties(Tl, K0)
            for r, i in enumerate(empty):
                W[i, nn[r]] = T[i, nn[r]]
    with np.errstate(all="ignore"):
        mass = W @ oh
    if weighted:
        counts = oh.sum(axis=0)[None, :] - (oh if loo else 0.0)
        mass = mass / np.maximum(counts, M0)
    return classes, oh, mass


def _mu_true(oh, mass):
    tot = mass.sum(axis=1)
    num = (mass * oh).sum(axis=1)
    return np.where(tot > 0, num / np.where(tot > 0, tot, 1.0), 0.0)


def gamma_soft(T, y, thr):
    classes, oh, mass = _masses(T, y, thr, loo=False, fallback=False, weighted=False)
    return float(_mu_true(oh, mass).mean())


def _macro(oh, mu):
    return float(np.mean([mu[oh[:, k] > 0].mean() for k in range(oh.shape[1])]))


def gamma_w0(T, y, thr):
    classes, oh, mass = _masses(T, y, thr, loo=True, fallback=False, weighted=True)
    return _macro(oh, _mu_true(oh, mass))


def gamma_wfb(T, y, thr):
    classes, oh, mass = _masses(T, y, thr, loo=True, fallback=True, weighted=True)
    return _macro(oh, _mu_true(oh, mass))


def gamma_wself(T, y, thr):
    classes, oh, mass = _masses(T, y, thr, loo=False, fallback=False, weighted=True)
    return _macro(oh, _mu_true(oh, mass))


CRITERIA = {"soft": gamma_soft, "w0": gamma_w0, "wfb": gamma_wfb, "wself": gamma_wself}


def per_class_gamma_w0(T, y, thr):
    classes, oh, mass = _masses(T, y, thr, loo=True, fallback=False, weighted=True)
    mu = _mu_true(oh, mass)
    return [float(mu[oh[:, k] > 0].mean()) for k in range(oh.shape[1])]


def loo_recalls(T, y, thr):
    """LOO class recalls of the GranW rule (with fallback) on the training set."""
    classes, oh, mass = _masses(T, y, thr, loo=True, fallback=True, weighted=True)
    pred = argmax_lowest(mass)
    true = np.argmax(oh, axis=1)
    return [float(np.mean(pred[true == k] == k)) for k in range(oh.shape[1])]


def backward_search(S, y, delta, crit):
    """epsilon-tolerant best-improvement backward elimination (Alg. 2). Returns
    (B, g_full, g_final, first_round_scores) where first_round_scores[a] is
    crit(A \\ {a}), used for the size-matched top-k control."""
    fn = CRITERIA[crit]
    m = S.shape[0]
    thr = delta * m - TOL
    B = list(range(m))
    T = S.sum(axis=0, dtype=np.float64)
    g_full = fn(T, y, thr)
    g_cur = g_full
    first = None
    while len(B) > 1:
        best_a, best_g = None, -1.0
        scores = {}
        for a in B:
            g = fn(T - S[a], y, thr)
            scores[a] = g
            if g > best_g:
                best_a, best_g = a, g
        if first is None:
            first = scores
        if best_g >= g_full - EPS and best_g > TAU:
            B.remove(best_a)
            T = S[B].sum(axis=0, dtype=np.float64)
            g_cur = best_g
        else:
            break
    return B, g_full, g_cur, first or {}


def cross_T(arr_tr, arr_te, B, is_cat, sigma):
    T = np.zeros((arr_te.shape[0], arr_tr.shape[0]))
    for c in B:
        T += attr_sim(arr_te[:, c], arr_tr[:, c], is_cat[c], sigma[c])
    return T


def granule_predict(arr_tr, y_tr, arr_te, B, is_cat, sigma, delta, weighted):
    """GranW (weighted=True) / unweighted granule rule; same rule as
    pilot_granule_classifier.granule_predict except that exact ties (up to REL_TIE) are
    broken by lowest class index, and the empty-granule fallback takes the k0 nearest
    points TOGETHER WITH all points tied with the k0-th (order-free), instead of an
    argsort-dependent arbitrary subset."""
    m = arr_tr.shape[1]
    T = cross_T(arr_tr, arr_te, B, is_cat, sigma)
    classes, oh = _onehot(y_tr)
    w = (1.0 / np.maximum(oh.sum(axis=0), M0)) if weighted else np.ones(len(classes))
    mask = T >= delta * m - TOL
    W = np.where(mask, T, 0.0)
    empty = np.where(~mask.any(axis=1))[0]
    if len(empty):
        nn = topk_with_ties(T[empty], K0)
        for r, i in enumerate(empty):
            W[i, nn[r]] = T[i, nn[r]]
    with np.errstate(all="ignore"):
        mass = (W @ oh) * w[None, :]
    return classes[argmax_lowest(mass)]


def metrics(y_true, pred, labels):
    from sklearn.metrics import recall_score, f1_score
    rec = recall_score(y_true, pred, average=None, labels=labels, zero_division=0)
    acc = float(np.mean(pred == y_true))
    gm = float(np.exp(np.mean(np.log(np.maximum(rec, 1e-12)))))
    f1 = float(f1_score(y_true, pred, average="macro", labels=labels, zero_division=0))
    return acc, gm, float(np.min(rec)), f1
