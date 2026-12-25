"""Independent audit of Section 4.6 (published reducers, Table reducers), the joint-corner paragraph and every
number macro used in the Abstract, Introduction, Discussion and Conclusion.

Recomputes each value from the fold-level CSVs (e1j_out, e1k_out, e1_out, e1c_out, e1_shared_check.csv,
datasets meta) with its own statistics code: no function is imported from e1jk_tables, e2b_tables or e1_stats.
Wilcoxon signed-rank (zsplit) is implemented here: exact null distribution when there are no zeros and no ties,
normal approximation with tie correction otherwise (the rule scipy 1.13 applies). Holm and Hodges-Lehmann are
also implemented here; the HL interval uses the exact critical value of the signed-rank statistic.

Also checks the raw files: 25 distinct (seed, fold) blocks per dataset and method, no duplicate rows, no NaN in
the outcome columns. Exits with status 1 on any mismatch.   usage: python3 audit_jk.py
"""
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MS = HERE.parent / "generated"
problems, checked = [], []


def read(d):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / d / "*.csv")))], ignore_index=True)


def macros(fname):
    return dict(re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}\{([^}]*)\}", (MS / fname).read_text()))


MAC = {**macros("numbers.tex"), **macros("numbers_jk.tex"), **macros("numbers_l.tex"),
       **(macros("numbers_q.tex") if (MS / "numbers_q.tex").exists() else {})}


def check(name, value, fmt=None):
    printed = MAC.get(name)
    got = value if fmt is None else fmt.format(value)
    checked.append(name)
    if printed != got:
        problems.append(f"{name}: printed {printed!r}, recomputed {got!r}")
        print("MISMATCH", name, printed, got)


# ---------------------------------------------------------------- statistics (own code)
def ranks(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def exact_cdf(n):
    """counts[t] = number of sign patterns with W+ = t, for ranks 1..n."""
    c = np.zeros(n * (n + 1) // 2 + 1)
    c[0] = 1
    for k in range(1, n + 1):
        c[k:] = c[k:] + c[:-k].copy()
    return c / 2 ** n


def wilcoxon_p(x):
    x = np.asarray(x, float)
    n = len(x)
    r = ranks(np.abs(x))
    zeros = x == 0
    wp = r[x > 0].sum() + r[zeros].sum() / 2
    ties = len(np.unique(np.abs(x))) < n
    if not zeros.any() and not ties:
        pmf = exact_cdf(n)
        t = int(round(min(wp, n * (n + 1) / 2 - wp)))
        return float(min(1.0, 2 * pmf[: t + 1].sum()))
    mean = n * (n + 1) / 4
    _, cnt = np.unique(r, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (cnt ** 3 - cnt).sum() / 48
    z = (wp - mean) / math.sqrt(var)
    return float(math.erfc(abs(z) / math.sqrt(2)))


def holm(ps):
    ps = np.asarray(ps, float)
    m = len(ps)
    out = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(np.argsort(ps)):
        prev = max(prev, min(1.0, (m - rank) * ps[i]))
        out[i] = prev
    return out


def hl(x):
    x = np.asarray(x, float)
    n = len(x)
    w = np.sort([(x[i] + x[j]) / 2 for i in range(n) for j in range(i, n)])
    pmf = exact_cdf(n)
    cdf = np.cumsum(pmf)
    tcrit = int(np.max(np.where(cdf <= 0.025)[0]))      # largest T with P(W+ <= T) <= 0.025
    return float(np.median(w)), float(w[tcrit]), float(w[len(w) - 1 - tcrit])


def wtl(v):
    return f"{int((v > 1e-9).sum())}/{int((np.abs(v) <= 1e-9).sum())}/{int((v < -1e-9).sum())}"


# ---------------------------------------------------------------- data
import foldwise_override as FO  # noqa: E402
e1, j, c = FO.apply(read("e1_out"), "e1_out"), read("e1j_out"), FO.apply(read("e1c_out"), "e1c_out")  # E1p
k = read("e1k_out")
names = sorted(e1.loc[e1.group.isin(["A", "B"]), "dataset"].unique())
assert len(names) == 17


def blocks_ok(df, methods, label, extra_keys=()):
    for m in methods:
        for nm in names:
            s = df[(df.method == m) & (df.dataset == nm)]
            keys = ["seed", "fold", *extra_keys]
            nb = s[["seed", "fold"]].drop_duplicates().shape[0]
            if nb != 25 or s.duplicated(keys).any():
                problems.append(f"{label} {m} {nm}: {nb} blocks, duplicated={s.duplicated(keys).any()}")
            if s[["gmean", "worst_recall"]].isna().any().any():
                problems.append(f"{label} {m} {nm}: NaN outcome")
    checked.append(f"blocks:{label}")


JM = ["OEFRSI+GranW", "OEFRSI+SVMbal", "NDERR+GranW", "NDERR+SVMbal"]
blocks_ok(j, JM, "e1j")
blocks_ok(e1, ["P4", "P2"], "e1")
blocks_ok(c, ["SVM_bal_T@B4"], "e1c")
for corner in ("default", "joint_low", "joint_high"):
    blocks_ok(k[k.param == corner], ["P4", "P2"], f"e1k-{corner}")
if len(j) != 17 * 25 * 4:
    problems.append(f"e1j rows {len(j)} != 1700")


def mean_by_ds(df, method, col):
    s = df[(df.method == method) & df.dataset.isin(names)]
    return s.groupby("dataset")[col].mean().reindex(names).to_numpy()


SRC = {"P4": e1, "P2": e1, "SVM_bal_T@B4": c, **{m: j for m in JM}}


def m(method, col):
    return mean_by_ds(SRC[method], method, col)


# ---------------------------------------------------------------- Table reducers + family macros
FAMS = {"GranW": [("oefgw", "P4", "OEFRSI+GranW"), ("ndegw", "P4", "NDERR+GranW")],
        "SVM": [("oefsv", "SVM_bal_T@B4", "OEFRSI+SVMbal"), ("ndesv", "SVM_bal_T@B4", "NDERR+SVMbal")]}
rows = {}
for fam, items in FAMS.items():
    for col, mk in (("gmean", "G"), ("worst_recall", "W")):
        diffs = [m(a, col) - m(b, col) for _, a, b in items]
        adj = holm([wilcoxon_p(v) for v in diffs])
        for (tag, a, b), v, p in zip(items, diffs, adj):
            est, lo, hi = hl(v)
            check(f"njk{tag}{mk}diff", v.mean(), "{:+.3f}")
            check(f"njk{tag}{mk}wtl", wtl(v))
            check(f"njk{tag}{mk}holm", p, "{:.4f}")
            check(f"njk{tag}{mk}hl", est, "{:+.3f}")
            rows.setdefault(tag, []).extend([f"{v.mean():+.3f}", wtl(v), f"{p:.4f}"] +
                                            ([f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]"] if col == "gmean" else []))
tex = (MS / "tables" / "reducers.tex").read_text()
printed_rows = [r for r in tex.splitlines() if r.startswith(r"\quad ")]
for tag, pr in zip(["oefgw", "ndegw", "oefsv", "ndesv"], printed_rows):
    cells = [x.strip() for x in pr.rstrip("\\ ").split("&")[1:]]
    checked.append(f"table row {tag}")
    if cells != rows[tag]:
        problems.append(f"Table reducers row {tag}: printed {cells}, recomputed {rows[tag]}")

WORD = {"4": "four", "2": "two"}
for meth, nm in [("P4", "granwb"), ("P2", "granw"), ("SVM_bal_T@B4", "svmbalBstar"), ("OEFRSI+GranW", "oefgw"),
                 ("OEFRSI+SVMbal", "oefsv"), ("NDERR+GranW", "ndegw"), ("NDERR+SVMbal", "ndesv")]:
    check(f"njk{nm}G", m(meth, "gmean").mean(), "{:.3f}")
    check(f"njk{nm}W", m(meth, "worst_recall").mean(), "{:.3f}")
    check(f"njk{nm}size", m(meth, "reduct_size").mean(), "{:.1f}")

# post hoc split by number of attributes
nattr = j[j.method == "OEFRSI+GranW"].groupby("dataset").n_attr.first().reindex(names).to_numpy()
wide = nattr >= 22
assert not ((nattr > 19) & (nattr < 22)).any()
check("njkwideN", str(int(wide.sum())))
check("njknarrowN", str(int((~wide).sum())))
check("njknarrowMax", str(int(nattr[~wide].max())))
check("njkwideMin", str(int(nattr[wide].min())))
g4 = m("P4", "gmean")
for meth, nm in (("OEFRSI+GranW", "oef"), ("NDERR+GranW", "nde")):
    dv = g4 - m(meth, "gmean")
    check(f"njk{nm}winsWide", str(int((dv[wide] > 1e-9).sum())))
    check(f"njk{nm}winsNarrow", str(int((dv[~wide] > 1e-9).sum())))
dv = g4 - m("OEFRSI+GranW", "gmean")
so, s4 = m("OEFRSI+GranW", "reduct_size"), m("P4", "reduct_size")
check("njkoefLossN", str(int((dv < -1e-9).sum())))
check("njkoefLossRatioMin", (so / s4)[dv < -1e-9].min(), "{:.1f}")
check("njkoefLossRatioMax", (so / s4)[dv < -1e-9].max(), "{:.1f}")
ic = names.index("Cylinder_Bands")
check("njkcylOef", m("OEFRSI+GranW", "gmean")[ic], "{:.3f}")
check("njkcylFour", g4[ic], "{:.3f}")
check("njkcylOefSize", so[ic], "{:.1f}")
oe = j[j.method.str.startswith("OEFRSI")]
check("njkoefrsiemptyN", str(len(oe)))
emp = oe[oe.empty_reduct.astype(str) == "True"]
check("njkoefrsiempty", str(len(emp)))
check("njknderrempty", str(int((j[j.method.str.startswith("NDERR")].empty_reduct.astype(str) == "True").sum())))
cnt = emp[emp.method == "OEFRSI+GranW"].groupby("dataset").size().sort_values(ascending=False)
check("njkoefemptyDs", ", ".join(f"{a.replace('_', ' ')} ({b})" for a, b in cnt.items()))
for r in ("OEFRSI", "NDERR"):
    s = j[j.method.str.startswith(r)]
    check(f"njk{r.lower()}tred", s.time_reduct_s.mean(), "{:.1f}")
    check(f"njk{r.lower()}ttune", s.drop_duplicates(["dataset", "seed", "fold"]).time_tune_s.mean(), "{:.0f}")

# ---------------------------------------------------------------- E1k joint corners
k = k[k.dataset.isin(names)]
ref = {}
for corner, ck in (("default", "def"), ("joint_low", "low"), ("joint_high", "high")):
    s = k[k.param == corner]
    a = mean_by_ds(s, "P4", "gmean")
    b = mean_by_ds(s, "P2", "gmean")
    check(f"njk{ck}Gfour", a.mean(), "{:.3f}")
    check(f"njk{ck}Gtwo", b.mean(), "{:.3f}")
    check(f"njk{ck}Wfour", mean_by_ds(s, "P4", "worst_recall").mean(), "{:.3f}")
    check(f"njk{ck}sizefour", mean_by_ds(s, "P4", "reduct_size").mean(), "{:.1f}")
    check(f"njk{ck}gap", (a - b).mean(), "{:+.3f}")
    check(f"njk{ck}gapwtl", wtl(a - b))
    check(f"njk{ck}gapp", wilcoxon_p(a - b), "{:.4f}")
    ref[corner] = s.set_index(["dataset", "seed", "fold", "method"]).reduct.sort_index()
base = mean_by_ds(k[k.param == "default"], "P4", "gmean")
for corner, ck in (("joint_low", "low"), ("joint_high", "high")):
    chg = np.abs(mean_by_ds(k[k.param == corner], "P4", "gmean") - base)
    check(f"njk{ck}maxchg", chg.max(), "{:.3f}")
    check(f"njk{ck}maxchgds", names[int(chg.argmax())].replace("_", " "))
    same = (ref[corner] == ref["default"].reindex(ref[corner].index)).mean()
    check(f"njk{ck}samereductpct", 100 * same, "{:.0f}")

# ---------------------------------------------------------------- numbers.tex macros in Abstract/Intro/Discussion/Conclusion
gap = m("P4", "gmean") - m("P2", "gmean")
check("nprGPtwodiff", gap.mean(), "{:+.3f}")
check("nnPrimary", str(len(names)))
sc = pd.read_csv(HERE / "e1p_out" / "shared" / "shared.csv")   # fold-wise scaling only (E1p)
sc = sc[sc.dataset.isin(names)]
old = ["SVM_bal", "SMOTE_SVM", "MICE_SMOTE_SVM", "IFROWANN", "kNN_polar", "SVM_polar", "SMOTE_kNN", "kNN", "SVM"]
full = {"P2": m("P2", "gmean")}
for o in old:
    full[o] = mean_by_ds(e1, o, "gmean")   # untuned external methods on all attributes (e1_out)
atB = {o: sc[sc.method == o + "@B"].groupby("dataset").gmean.mean().reindex(names).to_numpy() for o in old}
pf = pd.read_csv(HERE / "e1n_polar_foldwise.csv")       # polar encoding scaled on the training fold
for o in ("kNN_polar", "SVM_polar"):
    full[o] = mean_by_ds(pf, o, "gmean")
    atB[o] = mean_by_ds(pf, o + "@B", "gmean")
drops = [np.nanmean(atB[o] - full[o]) for o in old]
check("nsharedDropMin", min(drops), "{:+.3f}")
check("nsharedDropMax", max(drops), "{:+.3f}")
F = pd.DataFrame(full, index=names)
S = pd.DataFrame({"P2": full["P2"], **{o: atB[o] for o in old}}, index=names)
check("nrankPtwoFull", F.rank(axis=1, ascending=False).mean()["P2"], "{:.2f}")
check("nrankPtwoShared", S.rank(axis=1, ascending=False).mean()["P2"], "{:.2f}")

inj = set(e1.loc[e1.group == "C", "dataset"]) | {Path(f).stem for f in glob.glob(str(HERE / "e1b_out_full" / "*.csv"))}
check("nnInjected", str(len(inj)))          # group C in e1_out, group D in e1b_out_full
try:                                    # dataset statistics need the data loaders (offline cache)
    from e1b_data import all_loaders_b
    miss = {}
    for nm, g, loader in all_loaders_b():
        if nm in names:
            X, y, t_ = loader()
            miss[nm] = 100 * X.isna().values.mean()
    check("nmissMaxPrimary", max(miss.values()), "{:.2f}")
    check("nnNatMissDs", str(sum(v > 0 for v in miss.values())))
except Exception as exc:               # noqa: BLE001
    problems.append(f"dataset statistics not recomputed: {exc!r}")

# ---------------------------------------------------------------- readings of OEFRSI (e1l_out; V0 = e1j_out rows)
VAR = ["literal", "kceil", "kfloor", "zz_inf", "kw1", "first_index", "finite_log", "log2", "nominal_ordinal"]
lo = read("e1l_out")
eo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1o_out" / "*.csv")))
                if Path(f).stat().st_size], ignore_index=True)
lo = pd.concat([lo, eo[eo.check == "log2"].assign(variant="log2")], ignore_index=True)
rv = pd.concat([j[j.method == "OEFRSI+GranW"].assign(variant="literal"), lo], ignore_index=True)
rv = rv[rv.dataset.isin(names)]
for v in VAR:
    got = rv[rv.variant == v].drop_duplicates(["dataset", "seed", "fold"]).groupby("dataset").size()
    if len(got) != len(names) or (got != 25).any() or rv[rv.variant == v].duplicated(["dataset", "seed", "fold"]).any():
        problems.append(f"readings: incomplete or duplicated blocks for {v}")
checked.append("readings blocks")
rmean = {(v, col): rv[rv.variant == v].groupby("dataset")[col].mean().reindex(names).to_numpy()
         for v in VAR for col in ("gmean", "worst_recall", "reduct_size")}
g4r, w4r, s4r = m("P4", "gmean"), m("P4", "worst_recall"), mean_by_ds(e1, "P4", "reduct_size")
RD = {}
for col, ref4 in (("gmean", g4r), ("worst_recall", w4r)):
    dvs = {v: ref4 - rmean[(v, col)] for v in VAR}
    ps = [wilcoxon_p(dvs[v]) for v in VAR]
    for v, pa, pr in zip(VAR, holm(ps), ps):
        RD[(v, col)] = (dvs[v].mean(), wtl(dvs[v]), pa, pr)
rtex = (MS / "tables" / "oefrsi_readings.tex").read_text()
rrows = [r for r in rtex.splitlines() if r.rstrip().endswith(r"\\") and "&" in r and not r.startswith("&")
         and not r.startswith("Reading")]
for v, row in zip(VAR, rrows):
    cells = [c.strip() for c in row.rstrip().rstrip("\\").split("&")]
    emp = int((rv[rv.variant == v].empty_reduct.astype(str) == "True").sum())
    exp = [f"{rmean[(v, 'gmean')].mean():.3f}", f"{rmean[(v, 'reduct_size')].mean():.1f}", str(emp),
           f"{RD[(v, 'gmean')][0]:+.3f}", RD[(v, "gmean")][1], f"{RD[(v, 'gmean')][2]:.4f}",
           f"{RD[(v, 'worst_recall')][0]:+.3f}", f"{RD[(v, 'worst_recall')][2]:.4f}"]
    checked.append(f"readings row {v}")
    if cells[1:] != exp:
        problems.append(f"readings row {v}: printed {cells[1:]}, recomputed {exp}")
        print("MISMATCH row", v, cells[1:], exp)
if len(rrows) != len(VAR):
    problems.append(f"readings table has {len(rrows)} rows")
alt = VAR[1:]
dd = {v: RD[(v, "gmean")][0] for v in VAR}
best = max(VAR, key=lambda v: rmean[(v, "gmean")].mean())
rest = [v for v in alt if v != best]
check("nrdNvar", str(len(alt)))
check("nrdMinDiff", min(dd.values()), "{:+.3f}")
check("nrdMaxDiff", max(dd.values()), "{:+.3f}")
check("nrdMaxShift", max(abs(dd[v] - dd["literal"]) for v in VAR), "{:.3f}")
check("nrdMinHolm", min(RD[(v, "gmean")][2] for v in VAR), "{:.4f}")
check("nrdBestDiff", dd[best], "{:+.3f}")
check("nrdBestWtl", RD[(best, "gmean")][1])
check("nrdBestP", RD[(best, "gmean")][3], "{:.4f}")
check("nrdBestWdiff", RD[(best, "worst_recall")][0], "{:+.3f}")
check("nrdBestEmpty", str(int((rv[rv.variant == best].empty_reduct.astype(str) == "True").sum())))
check("nrdSameSign", str(sum(np.sign(dd[v]) == np.sign(dd["literal"]) for v in alt)))
check("nrdRestN", str(len(rest)))
check("nrdRestMin", min(dd[v] for v in rest), "{:+.3f}")
check("nrdRestMax", max(dd[v] for v in rest), "{:+.3f}")
check("nrdSizeMin", min(rmean[(v, "reduct_size")].mean() for v in alt), "{:.1f}")
check("nrdSizeMax", max(rmean[(v, "reduct_size")].mean() for v in alt), "{:.1f}")
check("nrdBestSmaller", str(int((s4r < rmean[(best, "reduct_size")] - 1e-9).sum())))
cb = rv[(rv.variant == best) & (rv.dataset == "Cylinder_Bands")]
check("nrdBestCylSize", cb.reduct_size.mean(), "{:.1f}")
check("nrdBestCylG", cb.gmean.mean(), "{:.3f}")
check("nrdBestWideWins", str(int(((g4r - rmean[(best, "gmean")])[wide] > 1e-9).sum())))
check("nrdWideN", str(int(wide.sum())))
try:
    import e1_run as R1
    from e1_data import all_loaders as al1
    Xc, _, tc = {nm: ld for nm, g, ld in al1()}["Cylinder_Bands"]()
    icb = np.array(R1._prep(Xc, tc)[2])
    for v, key in (("literal", "nrdCylNomShareVz"), (best, "nrdBestCylNomShare")):
        rs = [json.loads(r) for r in rv[(rv.variant == v) & (rv.dataset == "Cylinder_Bands")].reduct]
        check(key, float(np.mean([icb[b].mean() for b in rs if b])), "{:.2f}")
except Exception as exc:               # noqa: BLE001
    problems.append(f"nominal shares not recomputed: {exc!r}")

# ---------------------------------------------------------------- E1o row / code permutations
for chk, key, v0 in (("rowperm", "rp", "literal"), ("codeperm", "cp", "nominal_ordinal")):
    s_ = eo[(eo.check == chk) & eo.dataset.isin(names)]
    if len(s_) != len(names) * 25 * 4 or s_.duplicated(["dataset", "seed", "fold", "perm"]).any():
        problems.append(f"{chk}: incomplete or duplicated")
        continue
    lock = rv[rv.variant == v0].set_index(["dataset", "seed", "fold"])
    idn = s_[s_.perm == 0].set_index(["dataset", "seed", "fold"])
    if not (idn.reduct == lock.reduct.reindex(idn.index)).all() or \
            not np.allclose(idn.gmean, lock.gmean.reindex(idn.index)):
        problems.append(f"{chk}: identity run does not reproduce the locked rows")
    checked.append(f"{chk} identity")
    oth = s_[s_.perm > 0]
    same = np.mean([a == idn.reduct[(d, se, f)] for a, d, se, f in zip(oth.reduct, oth.dataset, oth.seed, oth.fold)])
    check(f"n{key}SameReduct", 100 * same, "{:.0f}")
    if chk == "codeperm":
        import e1_run as R2
        from e1_data import all_loaders as al2
        ldr = {nm: f for nm, g, f in al2()}
        nomds = [nm for nm in names if np.array(R2._prep(*[ldr[nm]()[i] for i in (0, 2)])[2]).any()]
        on = oth[oth.dataset.isin(nomds)]
        check("ncpSameReductNom", 100 * np.mean([a == idn.reduct[(d, se, f)] for a, d, se, f in
                                                 zip(on.reduct, on.dataset, on.seed, on.fold)]), "{:.0f}")
        check("ncpNomN", str(len(nomds)))
    dv = {r: g4r - s_[s_.perm == r].groupby("dataset").gmean.mean().reindex(names).to_numpy() for r in range(4)}
    check(f"n{key}DiffZero", dv[0].mean(), "{:+.3f}")
    check(f"n{key}DiffMin", min(dv[r].mean() for r in (1, 2, 3)), "{:+.3f}")
    check(f"n{key}DiffMax", max(dv[r].mean() for r in (1, 2, 3)), "{:+.3f}")
    check(f"n{key}Shift", max(abs(dv[r].mean() - dv[0].mean()) for r in (1, 2, 3)), "{:.3f}")
    check(f"n{key}WinsMin", str(min(int((dv[r] > 1e-9).sum()) for r in (1, 2, 3))))
    check(f"n{key}WinsMax", str(max(int((dv[r] > 1e-9).sum()) for r in (1, 2, 3))))
    check(f"n{key}PMin", min(wilcoxon_p(dv[r]) for r in (1, 2, 3)), "{:.4f}")

# ---------------------------------------------------------------- internal pipelines without global min-max
gc = pd.read_csv(HERE / "r020_global_compare.csv")
EXT = {"kNN", "SVM", "SVM_bal", "SMOTE_kNN", "SMOTE_SVM", "MICE_SMOTE_SVM", "IFROWANN", "kNN_polar", "SVM_polar"}
gi = gc[gc.src.isin(["e1_out", "e1b_out_full", "e1j_out"]) & ~gc.method.isin(EXT)]
if ((gi.dG.abs().fillna(0) > 1e-12) | (gi.dW.abs().fillna(0) > 1e-12)).any():
    problems.append("global check: an internal result changed")
check("nglobalRows", str(len(gi)))
check("nglobalBlocks", str(len(gi.groupby(["dataset", "seed", "fold"]))))
check("nglobalDatasets", str(gi.dataset.nunique()))

# ---------------------------------------------------------------- E1q: groups C/D over three realisations
if (MS / "tables" / "injected_pooled.tex").exists():
    import mar_avg as MA
    import foldwise_override as FO2
    from scipy.stats import rankdata
    QF = ["P4", "P2", "SVM_bal_T", "SMOTE_SVM_T", "MICE_SMOTE_SVM_T", "IFROWANN", "LENZ_opt", "kNN_polar_T",
          "SVM_polar_T", "SMOTE_kNN_T", "kNN_T", "SVM_T"]
    MECH = [("MCAR", "_MCAR", "MCAR"), ("MAR", "_MAR", "MAR"), ("MNAR", "_MNAR", "MNAR"), ("MCAR40", "_MCAR40", "MCARfourzero")]
    e1c = FO2.apply(MA.swap_mar(read("e1_out"), "e1_out"), "e1_out")
    b26 = FO2.apply(MA.swap_mar(read("e1b_out"), "e1b_out"), "e1b_out")
    d26 = FO2.apply(MA.swap_mar(read("e1d_out"), "e1d_out"), "e1d_out")
    r26 = pd.concat([e1c[e1c.method.isin(["P1", "P2", "P3", "P4", "IFROWANN"])], read("e1b_out_full"),
                     b26[b26.method.isin(QF)], d26[d26.method == "LENZ_opt"]], ignore_index=True)
    real = {2026: r26}
    for i in (2027, 2028):
        fs = sorted(glob.glob(str(HERE / "e1q_out" / f"r{i}" / "*.csv"))) + \
            sorted(glob.glob(str(HERE / "e1q_out" / f"r{i}" / "lenz" / "*.csv")))
        real[i] = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    allinj = sorted({n for n in real[2026].dataset.unique() if any(n.endswith(x) for _, x, _ in MECH)})
    allinj = [n for n in allinj if n.split("_")[-1] in ("MCAR", "MAR", "MNAR", "MCAR40")]
    rk, svm, unw, lz = {}, [], {"P1": [], "P3": []}, []
    p2d, othd = [], []
    for i, dfr in real.items():
        dfr = dfr[dfr.dataset.isin(allinj)]
        for meth in QF + ["P1", "P3"]:
            cnt = dfr[dfr.method == meth].drop_duplicates(["dataset", "seed", "fold"]).groupby("dataset").size()
            if len(cnt) != 24 or (cnt != 25).any():
                problems.append(f"E1q realisation {i}: {meth} incomplete")
        for mech, suf, key in MECH:
            nm = [n for n in allinj if n.endswith(suf) and not (suf == "_MCAR" and n.endswith("_MCAR40"))]
            for col in ("gmean", "worst_recall"):
                M = dfr[dfr.dataset.isin(nm) & dfr.method.isin(QF)].groupby(["dataset", "method"])[col].mean().unstack()[QF]
                rk[(i, mech, col)] = pd.Series(np.mean([rankdata(-r) for r in M.to_numpy()], axis=0), index=QF)
            G = dfr[dfr.dataset.isin(nm)].groupby(["dataset", "method"]).gmean.mean().unstack()
            svm.append((G["P4"] - G["SVM_bal_T"]).mean())
            p2d.append((G["P4"] - G["P2"]).mean())
            othd += [(G["P4"] - G[c_]).mean() for c_ in QF if c_ not in ("P4", "P2", "SVM_bal_T")]
            if mech == "MCAR":
                for c_ in ("P1", "P3"):
                    unw[c_].append(G[c_].mean())
        L = dfr[dfr.method == "LENZ_opt"]
        lz.append(int((L.groupby("dataset").worst_recall.max() == 0).sum()))
    pool = {(mech, col): sum(rk[(i, mech, col)] for i in real) / len(real) for mech, _, _ in MECH
            for col in ("gmean", "worst_recall")}
    rowsq = [r for r in (MS / "tables" / "injected_pooled.tex").read_text().splitlines() if r.rstrip().endswith(r"\\")
             and "&" in r and not r.startswith("&") and not r.startswith("Method")]
    for c_, row in zip(QF, rowsq):
        cells = [x.strip() for x in row.rstrip().rstrip("\\").split("&")][1:]
        exp = [f"{pool[(mech, col)][c_]:.2f}" for mech, _, _ in MECH for col in ("gmean", "worst_recall")]
        checked.append(f"pooled row {c_}")
        if cells != exp:
            problems.append(f"pooled row {c_}: printed {cells}, recomputed {exp}")
    for mech, _, key in MECH:
        check(f"nq{key}GrankPfour", pool[(mech, "gmean")]["P4"], "{:.2f}")
        check(f"nq{key}GrankSVMbalT", pool[(mech, "gmean")]["SVM_bal_T"], "{:.2f}")
        kb = sum(rk[(i, mech, "gmean")]["P4"] <= rk[(i, mech, "gmean")].drop("P4").min() + 1e-9 for i in real)
        check(f"nq{key}GbestK", str(int(kb)))
        if int(kb) != 1:                 # main.tex: "best or tied best rank in one of the three versions of each mechanism"
            problems.append(f"E1q {mech}: GranW-B best in {kb} versions; text says one")
        check(f"nq{key}GrankPfourMin", min(rk[(i, mech, "gmean")]["P4"] for i in real), "{:.2f}")
        check(f"nq{key}GrankPfourMax", max(rk[(i, mech, "gmean")]["P4"] for i in real), "{:.2f}")
    check("nqSVMdiffMin", min(svm), "{:+.3f}")
    check("nqSVMdiffMax", max(svm), "{:+.3f}")
    check("nqSVMdiffNeg", str(sum(v < 0 for v in svm)))
    check("nqNcases", str(len(svm)))
    check("nqPtwoDiffMin", min(p2d), "{:+.3f}")
    check("nqPtwoDiffMax", max(p2d), "{:+.3f}")
    check("nqOtherDiffMin", min(othd), "{:+.3f}")
    for c_, k_ in (("P1", "Pone"), ("P3", "Pthree")):
        check(f"nqMCARGmean{k_}", float(np.mean(unw[c_])), "{:.3f}")
        check(f"nqMCARGmean{k_}Min", min(unw[c_]), "{:.3f}")
        check(f"nqMCARGmean{k_}Max", max(unw[c_]), "{:.3f}")
    check("nqLenzZeroMin", str(min(lz)))
    check("nqLenzZeroMax", str(max(lz)))

print(f"checked {len(checked)} items; {len(problems)} problems")
for p in problems:
    print("  ", p)
sys.exit(1 if problems else 0)
