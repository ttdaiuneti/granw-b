"""E1j (e1_config.md section 15): two published imbalance-aware attribute reducers, run on the
same folds as the COFRS pipelines.

* OEFRSI  -- Pan, Chen, Xu, "An overlap-extended fuzzy rough self-information measure for feature
  selection and imbalanced data classification", Fuzzy Sets and Systems 523 (2026) 109639,
  Definitions 1-11 and Algorithm 1.
* SMOTE-NDERR -- Zhang, Wang, Yang, Chen, Wang, "Neighborhood attribute reduction for imbalanced
  data", Granular Computing (2018), Eq. (6)-(9) and Algorithms 1-2.

Both sources assume complete data; the input here is the fold-wise median/mode-imputed, MinMax-scaled
table of e1b_baselines.Prep. Reduction works on the ORIGINAL attributes: the per-attribute distance is
|x_a - y_a| for a scaled continuous attribute and 1[x_a != y_a] for a nominal one (our choice for nominal
attributes; neither source has them). Readings of points the sources leave open are listed in
e1_config.md section 15 and marked "READING" below.
"""
import numpy as np

# ----------------------------------------------------------------------------- distances


def attr_dist(Z, is_cat, a, rows=None, cols=None):
    """(len(rows), len(cols)) distance on attribute a; Z is the imputed matrix (scaled continuous
    values, nominal codes)."""
    x = Z[:, a] if rows is None else Z[rows, a]
    z = Z[:, a] if cols is None else Z[cols, a]
    if is_cat[a]:
        return (x[:, None] != z[None, :]).astype(np.float64)
    return np.clip(np.abs(x[:, None] - z[None, :]), 0.0, 1.0)


# ----------------------------------------------------------------------------- OEFRSI


class OEFRSI:
    """Overlap-extended fuzzy rough self-information on a fixed training set."""

    def __init__(self, Z, y, is_cat, k, delta):
        self.Z, self.y, self.is_cat = Z, np.asarray(y), np.asarray(is_cat)
        self.n = len(self.y)
        self.classes, self.yi = np.unique(self.y, return_inverse=True)
        self.q = len(self.classes)
        self.sizes = np.bincount(self.yi, minlength=self.q)
        self.k = max(1, int(round(k)))
        self.delta = float(delta)
        self.minority = self.sizes < self.n / self.q            # Section 3.1
        self.members = [np.where(self.yi == i)[0] for i in range(self.q)]

    @staticmethod
    def _nearest(drow, k):
        """indices of the k smallest entries of drow (k <= len(drow)), sorted by distance;
        ties broken by index (stable)."""
        k = int(min(max(1, round(k)), len(drow)))
        idx = np.argsort(drow, kind="stable")[:k]
        return idx

    def overlap_eps_loop(self, d):
        """Given the n x n Chebyshev distance d on a subset, return the matrix E (n x n) of
        overlap-extended factors eps^x_y (Def. 6); 1 everywhere except overlapping pairs."""
        n, yi, k = self.n, self.yi, self.k
        E = np.ones((n, n))
        # K_A(x): k nearest including x itself (reflexive, Eq. 1-2)
        kk = min(k, n)
        order = np.argsort(d, axis=1, kind="stable")
        # make x first in its own row (distance 0, may tie with duplicates)
        Kset = order[:, :kk]
        has_self = (Kset == np.arange(n)[:, None]).any(axis=1)
        if not has_self.all():
            bad = np.where(~has_self)[0]
            for r in bad:
                row = [r] + [j for j in order[r] if j != r]
                Kset[r] = np.array(row[:kk])
        other = yi[Kset] != yi[:, None]
        iov = np.where(other.any(axis=1))[0]              # IOverlap
        if len(iov) == 0:
            return E
        SD = np.full(n, np.inf)
        for x in iov:
            ci = yi[x]
            sds = []
            for cj in range(self.q):
                if cj == ci:
                    continue
                si, sj = self.sizes[ci], self.sizes[cj]
                ir = max(si, sj) / min(si, sj)
                k_hit = k / ir if si < sj else k
                k_miss = k / ir if sj < si else k
                own = self.members[ci][self.members[ci] != x]
                if len(own) == 0:
                    continue
                hidx = own[self._nearest(d[x, own], k_hit)]
                midx = self.members[cj][self._nearest(d[x, self.members[cj]], k_miss)]
                dh, dm = d[x, hidx], d[x, midx]
                kmiss = len(midx)
                mh = dh.max()
                moh = dm[dm > mh]
                mih = dm[dm <= mh]
                od = 0.0 if len(moh) == 0 else (mh / moh.min()) * (kmiss - len(moh)) / kmiss \
                    if moh.min() > 0 else np.inf
                if len(mih) == 0:
                    idv = np.inf
                else:
                    idv = (mih.min() / mh if mh > 0 else (0.0 if mih.min() == 0 else np.inf)) \
                        * (kmiss - len(mih)) / kmiss
                if idv == 0.0:
                    sd = 0.0                                   # READING: 0/0 := 0
                elif od == 0.0:
                    sd = np.inf
                else:
                    sd = idv / od
                sds.append(sd)
            if sds:
                SD[x] = min(sds)
        overlap = np.zeros(n, bool)
        overlap[iov] = SD[iov] <= 1.0
        if not overlap.any():
            return E
        # Sim(y, X) of Eq. 14 for y in Overlap: own class via hit(y), other class via miss(y)
        for x in np.where(overlap)[0]:
            ci = yi[x]
            if not self.minority[ci]:
                continue
            nb = Kset[x]
            for yv in nb:
                cj = yi[yv]
                if cj == ci or not overlap[yv]:
                    continue
                si, sj = self.sizes[ci], self.sizes[cj]
                ir = max(si, sj) / min(si, sj)
                # Sim(y, D_j): y's own class (hit of y); Sim(y, D_i): y's misses in D_i
                own = self.members[cj][self.members[cj] != yv]
                k_own = k / ir if sj < si else k
                k_oth = k / ir if si < sj else k
                s_own = 0.0
                if len(own):
                    h = own[self._nearest(d[yv, own], k_own)]
                    s_own = np.mean(np.exp(-d[yv, h] ** 2 / self.delta))
                m_ = self.members[ci][self._nearest(d[yv, self.members[ci]], k_oth)]
                s_oth = np.mean(np.exp(-d[yv, m_] ** 2 / self.delta))
                E[x, yv] = min(1.0, (1.0 + s_own) / (1.0 + s_oth))
        return E

    @staticmethod
    def _kint(k, size):
        return int(min(max(1, round(k)), size))

    def overlap_eps(self, d):
        """Vectorised overlap_eps_loop (same readings, same index tie-break for K_A); O(n^2) per call.
        Only distance VALUES of hit/miss/Sim neighbours are needed, so np.partition suffices there."""
        n, yi, k = self.n, self.yi, self.k
        E = np.ones((n, n))
        kk = min(k, n)
        # K_A(x) = {x} + the kk-1 nearest other points, ties broken by index
        off = d.copy()
        np.fill_diagonal(off, np.inf)
        memK = np.zeros((n, n), bool)
        if kk > 1:
            v = np.partition(off, kk - 2, axis=1)[:, kk - 2]
            less = off < v[:, None]
            eq = off == v[:, None]
            need = (kk - 1) - less.sum(axis=1)
            memK = less | (eq & (np.cumsum(eq, axis=1) <= need[:, None]))
        np.fill_diagonal(memK, True)
        diffc = yi[None, :] != yi[:, None]
        iov_mask = (memK & diffc).any(axis=1)
        if not iov_mask.any():
            return E
        SD = np.full(n, np.inf)
        for ci in range(self.q):
            X = np.where(iov_mask & (yi == ci))[0]
            if len(X) == 0 or self.sizes[ci] < 2:
                continue
            own = self.members[ci]
            Dh = d[np.ix_(X, own)].copy()
            Dh[X[:, None] == own[None, :]] = np.inf
            for cj in range(self.q):
                if cj == ci:
                    continue
                si, sj = self.sizes[ci], self.sizes[cj]
                ir = max(si, sj) / min(si, sj)
                kh = self._kint(k / ir if si < sj else k, si - 1)
                km = self._kint(k / ir if sj < si else k, sj)
                mh = np.partition(Dh, kh - 1, axis=1)[:, kh - 1]
                dm = np.partition(d[np.ix_(X, self.members[cj])], km - 1, axis=1)[:, :km]
                out = dm > mh[:, None]
                n_moh = out.sum(axis=1)
                n_mih = km - n_moh
                min_moh = np.where(out, dm, np.inf).min(axis=1)
                min_mih = np.where(~out, dm, np.inf).min(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    od = np.where(n_moh == 0, 0.0,
                                  np.where(min_moh > 0, mh / min_moh * (km - n_moh) / km, np.inf))
                    base = np.where(mh > 0, min_mih / mh, np.where(min_mih == 0, 0.0, np.inf))
                    idv = np.where(n_mih == 0, np.inf, base * (km - n_mih) / km)
                    sd = np.where(idv == 0.0, 0.0, np.where(od == 0.0, np.inf, idv / od))
                SD[X] = np.minimum(SD[X], sd)
        overlap = iov_mask & (SD <= 1.0)
        if not overlap.any():
            return E
        for ci in range(self.q):
            if not self.minority[ci]:
                continue
            Xs = np.where(overlap & (yi == ci))[0]
            if len(Xs) == 0:
                continue
            for cj in range(self.q):
                if cj == ci:
                    continue
                Ys = np.where(overlap & (yi == cj))[0]
                if len(Ys) == 0:
                    continue
                pair = memK[np.ix_(Xs, Ys)]
                if not pair.any():
                    continue
                si, sj = self.sizes[ci], self.sizes[cj]
                ir = max(si, sj) / min(si, sj)
                s_own = np.zeros(len(Ys))
                if sj > 1:
                    ko = self._kint(k / ir if sj < si else k, sj - 1)
                    own = self.members[cj]
                    Do = d[np.ix_(Ys, own)].copy()
                    Do[Ys[:, None] == own[None, :]] = np.inf
                    vo = np.partition(Do, ko - 1, axis=1)[:, :ko]
                    s_own = np.exp(-vo ** 2 / self.delta).mean(axis=1)
                kt = self._kint(k / ir if si < sj else k, si)
                vt = np.partition(d[np.ix_(Ys, self.members[ci])], kt - 1, axis=1)[:, :kt]
                s_oth = np.exp(-vt ** 2 / self.delta).mean(axis=1)
                fac = np.minimum(1.0, (1.0 + s_own) / (1.0 + s_oth))
                sub = E[np.ix_(Xs, Ys)]
                sub = np.where(pair, fac[None, :], sub)
                E[np.ix_(Xs, Ys)] = sub
        return E

    def ofi(self, d):
        """OFI_A(D) (Eq. 18-19) for the subset whose Chebyshev distance matrix is d."""
        R = 1.0 - d
        E = self.overlap_eps(d)
        ER = E * R
        n = self.n
        total = 0.0
        for i in range(self.q):
            inn = self.yi == i
            # lower (Eq. 16): inf over y not in D_i of 1 - eps R(x,y); D_i(y)=1 terms give 1
            low = np.min(np.where(inn[None, :], 1.0, 1.0 - ER), axis=1)
            up = np.max(np.where(inn[None, :], ER, 0.0), axis=1)
            alpha, beta = low.sum() / n, up.sum() / n
            p = self.sizes[i] / n
            r = alpha / beta if beta > 0 else 0.0
            if r <= 0.0 or r >= 1.0:
                return np.inf
            total += -p * np.log(r) - (1 - p) * np.log(1 - r)
        return total

    def select(self):
        """Algorithm 1. Returns the selected attribute indices (in order of selection)."""
        m = self.Z.shape[1]

        def da(a):                 # recomputed on demand: an m x n x n cache does not fit in memory
            return attr_dist(self.Z, self.is_cat, a)
        red, d_red, ofi_red = [], None, np.inf
        while len(red) < m:
            best, best_sig, best_ofi, best_d = None, self.delta, None, None
            first = [] if not red else None
            for a in range(m):
                if a in red:
                    continue
                dn = da(a) if d_red is None else np.maximum(d_red, da(a))
                o = self.ofi(dn)
                if not red:
                    first.append((o, a, dn))       # READING: first round = min OFI_{a}
                    continue
                sig = ofi_red - o
                if sig > best_sig:
                    best, best_sig, best_ofi, best_d = a, sig, o, dn
            if not red:
                fin = [t for t in first if np.isfinite(t[0])]
                if not fin:
                    break
                o, a, dn = min(fin, key=lambda t: (t[0], t[1]))
                red, d_red, ofi_red = [a], dn, o
                continue
            if best is None:
                break
            red.append(best)
            d_red, ofi_red = best_d, best_ofi
        return red


# ----------------------------------------------------------------------------- SMOTE-NDERR


def nec_loo_errors(D2, yi, delta):
    """NDER (Eq. 8) of the neighbourhood classifier with the radius of Eq. 6 and the neighbourhood of
    Eq. 7 (self excluded); D2 holds SQUARED Euclidean distances. Ties in the class vote go to the
    lowest class index."""
    D = np.sqrt(np.maximum(D2, 0.0))
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    lo = Dm.min(axis=1)
    Dx = D.copy()
    np.fill_diagonal(Dx, -np.inf)
    hi = Dx.max(axis=1)
    rad = lo + delta * (hi - lo)
    mask = Dm <= rad[:, None] + 1e-12
    q = yi.max() + 1
    votes = np.stack([mask[:, yi == c].sum(axis=1) for c in range(q)], axis=1)
    pred = np.argmax(votes >= votes.max(axis=1, keepdims=True), axis=1)
    return float(np.mean(pred != yi)), pred


def smote_nderr(Z, yi, is_cat, delta):
    """Algorithm 2 on an (already oversampled) training set Z with integer labels yi."""
    m = Z.shape[1]

    def d2(a):                     # recomputed on demand (memory)
        return attr_dist(Z, is_cat, a) ** 2
    full = np.zeros((len(yi), len(yi)))
    for a in range(m):
        full += d2(a)
    nder_at, _ = nec_loo_errors(full, yi, delta)
    A, cur = [], np.zeros_like(full)
    while len(A) < m:
        best, best_e, best_d = None, np.inf, None
        for a in range(m):
            if a in A:
                continue
            dn = cur + d2(a)
            e, _ = nec_loo_errors(dn, yi, delta)
            if e < best_e:
                best, best_e, best_d = a, e, dn
        A.append(best)
        cur = best_d
        if best_e <= nder_at:
            break
    return A
