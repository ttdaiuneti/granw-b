"""OEFRSI under alternative readings of the source (e1l_config.md, item 3). Each variant changes ONE point of
e1j_reducers.OEFRSI (locked; not edited). V0 'literal' is the E1j class itself.

The 0/0 variant needs a one-line change inside the vectorised overlap_eps; to guarantee that nothing else
differs, that method is rebuilt from the locked source with exactly one string replacement (asserted).
"""
import inspect
import textwrap

import numpy as np

import e1j_reducers as RD

VARIANTS = ["literal", "kceil", "kfloor", "zz_inf", "kw1", "first_index", "finite_log", "nominal_ordinal"]

# ---- the 0/0 := +inf version of overlap_eps (one replaced line)
_SRC = textwrap.dedent(inspect.getsource(RD.OEFRSI.overlap_eps))
_OLD = "sd = np.where(idv == 0.0, 0.0, np.where(od == 0.0, np.inf, idv / od))"
_NEW = ("sd = np.where((idv == 0.0) & (od == 0.0), np.inf, "
        "np.where(idv == 0.0, 0.0, np.where(od == 0.0, np.inf, idv / od)))")
assert _SRC.count(_OLD) == 1
_ns = {"np": np}
exec(_SRC.replace(_OLD, _NEW), _ns)          # noqa: S102  (source of the locked file, one asserted change)
_overlap_eps_zz_inf = _ns["overlap_eps"]


class OEFRSIVar(RD.OEFRSI):
    def __init__(self, Z, y, is_cat, k, delta, variant="literal"):
        assert variant in VARIANTS, variant
        super().__init__(Z, y, is_cat, k, delta)
        self.variant = variant

    # V1 / V2: number of neighbours in the smaller class
    def _kint(self, k, size):
        if self.variant == "kceil":
            return int(min(max(1, np.ceil(k - 1e-12)), size))
        if self.variant == "kfloor":
            return int(min(max(1, np.floor(k + 1e-12)), size))
        return int(min(max(1, round(k)), size))

    def overlap_eps(self, d):
        if self.variant == "zz_inf":                       # V3
            return _overlap_eps_zz_inf(self, d)
        if self.variant == "kw1":                          # V4: kernel width 1, delta only stops the search
            stop = self.delta
            self.delta = 1.0
            try:
                return super().overlap_eps(d)
            finally:
                self.delta = stop
        return super().overlap_eps(d)

    def ofi(self, d):
        if self.variant != "finite_log":
            return super().ofi(d)
        R = 1.0 - d                                        # V6: same as the locked ofi, r clipped
        ER = self.overlap_eps(d) * R
        n, total = self.n, 0.0
        for i in range(self.q):
            inn = self.yi == i
            low = np.min(np.where(inn[None, :], 1.0, 1.0 - ER), axis=1)
            up = np.max(np.where(inn[None, :], ER, 0.0), axis=1)
            alpha, beta = low.sum() / n, up.sum() / n
            p = self.sizes[i] / n
            r = alpha / beta if beta > 0 else 0.0
            r = min(max(r, 1e-12), 1 - 1e-12)
            total += -p * np.log(r) - (1 - p) * np.log(1 - r)
        return total

    def select(self):
        if self.variant != "first_index":
            return super().select()
        m = self.Z.shape[1]                                # V5: first round = first attribute with finite OFI
        red, d_red, ofi_red = [], None, np.inf
        for a in range(m):
            dn = RD.attr_dist(self.Z, self.is_cat, a)
            o = self.ofi(dn)
            if np.isfinite(o):
                red, d_red, ofi_red = [a], dn, o
                break
        if not red:
            return red
        while len(red) < m:
            best, best_sig, best_ofi, best_d = None, self.delta, None, None
            for a in range(m):
                if a in red:
                    continue
                dn = np.maximum(d_red, RD.attr_dist(self.Z, self.is_cat, a))
                o = self.ofi(dn)
                sig = ofi_red - o
                if sig > best_sig:
                    best, best_sig, best_ofi, best_d = a, sig, o, dn
            if best is None:
                break
            red.append(best)
            d_red, ofi_red = best_d, best_ofi
        return red


def ordinal_view(Z, is_cat):
    """V7: nominal codes scaled to [0, 1] by (max - min) on the given rows and treated as continuous."""
    Z = Z.astype(float).copy()
    for a in np.where(is_cat)[0]:
        lo, hi = Z[:, a].min(), Z[:, a].max()
        Z[:, a] = 0.0 if hi == lo else (Z[:, a] - lo) / (hi - lo)
    return Z, np.zeros(len(is_cat), bool)


def select(Z, y, is_cat, k, delta, variant):
    if variant == "nominal_ordinal":
        Z, is_cat = ordinal_view(Z, np.asarray(is_cat))
        return RD.OEFRSI(Z, y, is_cat, k, delta).select()
    return OEFRSIVar(Z, y, is_cat, k, delta, variant).select()
