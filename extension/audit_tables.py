"""Independent audit of the manuscript tables (2026-10-04). Recomputes every printed cell of the main
tables from the locked fold-level CSVs with its own code (no function from e2b_tables.py) and reports
mismatches. usage: python3 audit_tables.py"""
import glob, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata

HERE = Path(__file__).resolve().parent
TAB = HERE.parent / "generated" / "tables"
PRIMARY_GROUPS = {"A", "B"}
FAM = ["P4", "P2", "SVM_bal_T", "SMOTE_SVM_T", "MICE_SMOTE_SVM_T", "IFROWANN", "LENZ_opt", "kNN_polar_T",
       "SVM_polar_T", "SMOTE_kNN_T", "kNN_T", "SVM_T"]
NAME = {"P4": "GranW-B", "P2": "GranW", "SVM_bal_T": r"SVM$_{\mathrm{bal}}$", "SMOTE_SVM_T": "SMOTE-SVM",
        "MICE_SMOTE_SVM_T": "MICE-SMOTE-SVM", "IFROWANN": "IFROWANN", "LENZ_opt": "Lenz et al.",
        "kNN_polar_T": "kNN-polar", "SVM_polar_T": "SVM-polar", "SMOTE_kNN_T": "SMOTE-kNN", "kNN_T": "kNN",
        "SVM_T": "SVM"}
problems = []
CHECKS = {"n": 0}


def bad(msg):
    problems.append(msg)
    print("MISMATCH:", msg)


def read(dirname):
    fs = sorted(glob.glob(str(HERE / dirname / "*.csv")))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


import mar_avg  # group-C MAR with average ranks: rows from e1h/ replace the locked *_MAR rows
import foldwise_override as FO  # external methods with fold-wise scaling only (E1p)
raw = pd.concat([FO.apply(mar_avg.swap_mar(read(s), s), s) if s != "e1b_out_full" else read(s)
                 for s in ("e1_out", "e1b_out", "e1b_out_full", "e1c_out", "e1d_out")],
                ignore_index=True)
raw = raw.drop_duplicates(subset=["dataset", "seed", "fold", "method"], keep="last")
grp = raw.groupby("dataset").group.first()
prim = sorted(grp[grp.isin(PRIMARY_GROUPS)].index)
print("primary datasets:", len(prim))


def ds_mean(method, metric, names=prim):
    sub = raw[(raw.method == method) & raw.dataset.isin(names)]
    blocks = sub.groupby("dataset").size()
    if not (blocks == 25).all():
        bad(f"{method} {metric}: blocks per dataset {blocks.to_dict()}")
    return sub.groupby("dataset")[metric].mean().reindex(names)


def holm(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def hl(x):
    x = np.asarray(x); w = [(x[i] + x[j]) / 2 for i in range(len(x)) for j in range(i, len(x))]
    return float(np.median(w))


def wtl(x):
    return f"{(x > 1e-9).sum()}/{(np.abs(x) <= 1e-9).sum()}/{(x < -1e-9).sum()}"


def tost(x, m=0.02):
    lo = wilcoxon(x + m, alternative="greater", zero_method="zsplit").pvalue
    hi = wilcoxon(x - m, alternative="less", zero_method="zsplit").pvalue
    return max(lo, hi)


def unbold(c):
    c = c.strip()
    m = re.fullmatch(r"\\textbf\{(.*)\}(.*)", c)
    return (m.group(1) + m.group(2)).strip() if m else c


def rows_of(fname):
    t = (TAB / fname).read_text()
    out = {}
    for line in t.splitlines():
        if "&" in line and line.rstrip().endswith(r"\\"):
            cells = [c.strip() for c in line.rstrip()[:-2].split("&")]
            out[unbold(cells[0])] = cells[1:]
    return out


def num(cell):
    CHECKS["n"] += 1
    m = re.search(r"[-+]?\d+\.\d+", cell.replace("$", ""))
    return float(m.group()) if m else None


# ---------- per-dataset tables + rank row
for fname, metric in (("gmean.tex", "gmean"), ("worstrecall.tex", "worst_recall")):
    t = rows_of(fname)
    header = t.pop("Dataset")
    cols = [next(k for k, v in NAME.items() if v == unbold(h)) for h in header]
    M = pd.DataFrame({c: ds_mean(c, metric) for c in FAM})
    S = pd.DataFrame({c: raw[(raw.method == c) & raw.dataset.isin(prim)].groupby("dataset")[metric].std(ddof=1) for c in cols})
    for dname, cells in t.items():
        key = dname.replace(" ", "_")
        if key in M.index:
            for c, cell in zip(cols, cells):
                v = num(cell); sd = float(re.findall(r"\d+\.\d+", cell)[1])
                if abs(v - M.loc[key, c]) > 6e-4 or abs(sd - S.loc[key, c]) > 6e-4:
                    bad(f"{fname} {dname} {c}: printed {v}±{sd}, recomputed {M.loc[key, c]:.4f}±{S.loc[key, c]:.4f}")
            shown = M.loc[key, cols]
            best = set(np.array(cols)[np.round(shown.values, 3) == round(shown.max(), 3)])
            boldc = {c for c, cell in zip(cols, cells) if r"\textbf" in cell}
            if best != boldc:
                bad(f"{fname} {dname}: bold {sorted(boldc)} but best among shown {sorted(best)} "
                    f"(values {shown.round(4).to_dict()})")
            allbest = M.loc[key].idxmax()
            if allbest not in cols:
                print(f"  note {fname} {dname}: best of all 12 is {allbest} ({M.loc[key].max():.3f}), not a shown column")
        elif dname.startswith(r"\textit{Mean"):
            for c, cell in zip(cols, cells):
                if abs(num(cell) - M[c].mean()) > 6e-4:
                    bad(f"{fname} mean {c}: {num(cell)} vs {M[c].mean():.4f}")
        elif "rank" in dname:
            R = M.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1).mean()
            for c, cell in zip(cols, cells):
                if abs(num(cell) - R[c]) > 6e-3:
                    bad(f"{fname} rank {c}: {num(cell)} vs {R[c]:.3f}")

# ---------- stats table
t = rows_of("stats_pr.tex"); t.pop("vs.", None)
for metric, off in (("gmean", 0), ("worst_recall", 5)):
    P4 = ds_mean("P4", metric)
    others = FAM[1:]
    X = {c: (P4 - ds_mean(c, metric)).values for c in others}
    praw = [wilcoxon(P4.values, ds_mean(c, metric).values, zero_method="zsplit").pvalue for c in others]
    padj = dict(zip(others, holm(praw)))
    for c in others:
        cells = t[NAME[c]][off:off + 5]
        x = X[c]
        checks = [("delta", num(cells[0]), x.mean(), 6e-4), ("holm", num(cells[2]), padj[c], 6e-4),
                  ("HL", num(cells[3]), hl(x), 6e-4), ("tost", num(cells[4]), tost(x), 6e-3)]
        for nm, pv, rv, tol in checks:
            if abs(pv - rv) > tol:
                bad(f"stats {metric} {c} {nm}: printed {pv} vs {rv:.4f}")
        if cells[1] != wtl(x):
            bad(f"stats {metric} {c} W/T/L: printed {cells[1]} vs {wtl(x)}")

# ---------- B* table
t = rows_of("bstar.tex")
pairs = {r"SVM$_{\mathrm{bal}}$ on $B^\ast$ vs.\ on all attributes": ("SVM_bal_T@B4", "SVM_bal_T"),
         r"GranW-B vs.\ SVM$_{\mathrm{bal}}$, both on $B^\ast$": ("P4", "SVM_bal_T@B4"),
         r"SMOTE-SVM on $B^\ast$ vs.\ on all attributes": ("SMOTE_SVM_T@B4", "SMOTE_SVM_T"),
         r"kNN on $B^\ast$ vs.\ on all attributes": ("kNN_T@B4", "kNN_T")}
for metric, off in (("gmean", 0), ("worst_recall", 5)):
    for label, (a, b) in pairs.items():
        cells = t[label][off:off + 5]
        x = (ds_mean(a, metric) - ds_mean(b, metric)).values
        if abs(num(cells[0]) - x.mean()) > 6e-4 or cells[1] != wtl(x) or abs(num(cells[3]) - hl(x)) > 6e-4:
            bad(f"bstar {metric} {label[:30]}: printed {cells[:2]} {cells[3]} vs {x.mean():+.4f} {wtl(x)} HL {hl(x):+.4f}")

# ---------- injected ranks
t = rows_of("injected.tex"); t.pop("Method", None)
for k, suf in enumerate(("_MCAR", "_MAR", "_MNAR", "_MCAR40")):
    names = sorted(n for n in grp.index if grp[n] in {"C", "D"} and n.endswith(suf))
    for metric, off in (("gmean", 0), ("worst_recall", 1)):
        M = pd.DataFrame({c: ds_mean(c, metric, names) for c in FAM})
        R = M.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1).mean()
        for c in FAM:
            pv = num(t[NAME[c].replace("GranW-B", "GranW-B")][2 * k + off])
            if abs(pv - R[c]) > 6e-3:
                bad(f"injected {suf} {metric} {c}: {pv} vs {R[c]:.3f}")

# ---------- ablation means and contrasts
t = rows_of("ablation.tex")
ABL = {"Gran-unw": "P1", "GranW": "P2", "Gran-unw-B": "P3", "GranW-B": "P4", r"GranW-B$_{\mathrm{fb}}$": "A1",
       r"GranW-B$_{\mathrm{self}}$": "A2", r"GranW at GranW-B's $\delta$": "P2atP4delta", "random-$k$": "SM_random",
       r"top-$k$ ($\gamma_{\mathrm{soft}}$)": "SM_topk_soft"}
for lab, code in ABL.items():
    if lab in t and len(t[lab]) >= 6:
        cells = t[lab][-4:]
        for v, metric in zip(cells, ("gmean", "worst_recall", "reduct_size")):
            pass
        g, w, sz = num(cells[1]), num(cells[2]), num(cells[3])
        for pv, metric, tol in ((g, "gmean", 6e-4), (w, "worst_recall", 6e-4), (sz, "reduct_size", 6e-3)):
            rv = ds_mean(code, metric).mean()
            if abs(pv - rv) > tol:
                bad(f"ablation {lab} {metric}: {pv} vs {rv:.4f}")
def holm_indep(ps):
    """Holm step-down adjustment written independently of e1_stats.holm."""
    ps = np.asarray(ps, float); k = len(ps); order = np.argsort(ps); out = np.empty(k); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (k - r) * ps[i])); out[i] = run
    return out


abl_rows = []
for line in (TAB / "ablation.tex").read_text().splitlines():
    if " vs " in line and line.rstrip().endswith(r"\\"):
        a, b = [s.strip() for s in re.sub(r"\\textbf\{GranW-B\}", "GranW-B", line.split("&")[0]).split(" vs ")]
        abl_rows.append((a, b, ABL.get(a), ABL.get(b), [c.strip() for c in line.rstrip()[:-2].split("&")][1:]))
for metric, off in (("gmean", 0), ("worst_recall", 3)):
    praw = []
    for a, b, ca, cb, cells in abl_rows:
        x = (ds_mean(ca, metric) - ds_mean(cb, metric)).values
        p = wilcoxon(ds_mean(ca, metric).values, ds_mean(cb, metric).values, zero_method="zsplit").pvalue
        praw.append(p)
        if abs(num(cells[off]) - x.mean()) > 6e-4 or cells[off + 1] != wtl(x):
            bad(f"ablation contrast {a} vs {b} {metric}: printed {cells[off:off+2]} vs {x.mean():+.4f} {wtl(x)}")
    for (a, b, ca, cb, cells), q in zip(abl_rows, holm_indep(praw)):
        if abs(num(cells[off + 2]) - q) > 6e-4:
            bad(f"ablation Holm {a} vs {b} {metric}: printed {cells[off + 2]} vs {q:.4f}")

# ---------- E1e exact-BER table (e1_config.md section 13)
e1e = pd.concat([pd.read_csv(f) for f in glob.glob(str(HERE / "e1e_out" / "*.csv"))], ignore_index=True)
raw = pd.concat([raw, e1e], ignore_index=True)
for line in (TAB / "exactber.tex").read_text().splitlines():
    if line.startswith("Exact,") and line.rstrip().endswith(r"\\"):
        cells = [c.strip() for c in line.rstrip()[:-2].split("&")]
        m = "P5fb" if "fallback" in cells[0] else "P5"
        for metric, off in (("gmean", 1), ("worst_recall", 6)):
            x = (ds_mean(m, metric) - ds_mean("P4", metric)).values
            if abs(num(cells[off]) - x.mean()) > 6e-4 or cells[off + 1] != wtl(x) or abs(num(cells[off + 3]) - hl(x)) > 6e-4:
                bad(f"exactber {m} {metric}: {cells[off:off+4]} vs {x.mean():+.4f} {wtl(x)} {hl(x):+.4f}")
print("cells parsed:", CHECKS["n"]); print("\nAUDIT DONE:", len(problems), "mismatch(es)")
