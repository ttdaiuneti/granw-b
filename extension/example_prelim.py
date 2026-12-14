"""Examples 1-2 of the paper (Sections 2 and 3) and the construction of the
non-monotonicity proposition. Exact fractions from the definitions, cross-checked with
e1_core (the implementation used in the experiments). Example 2 uses m0=1."""
import os, sys
from fractions import Fraction as F
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_core as C

N = None
X = [[0, 0, 1], [0, 0, 0], [0, 0, 0], [N, 1, 1], [1, 0, 0], [1, 0, 1]]
y = [1, 1, 1, 1, 2, 2]; m = 3; d = F(2, 3)

def s(i, j, a):
    return 0 if X[i][a] is None or X[j][a] is None else int(X[i][a] == X[j][a])
def R(B, i, j): return F(sum(s(i, j, a) for a in B), m)

def gsoft(B):
    tot = 0
    for i in range(6):
        g = [j for j in range(6) if R(B, i, j) >= d]
        den = sum(R(B, i, j) for j in g); num = sum(R(B, i, j) for j in g if y[j] == y[i])
        tot += num / den if den else 0
    return tot / 6

def gw(B, m0=1):
    pc = {1: [], 2: []}
    for i in range(6):
        G = [j for j in range(6) if j != i and R(B, i, j) >= d]
        M = {k: F(1, max(sum(1 for j in range(6) if y[j] == k and j != i), m0)) *
                sum(R(B, i, j) for j in G if y[j] == k) for k in (1, 2)}
        S = M[1] + M[2]; pc[y[i]].append(M[y[i]] / S if S else F(0))
    g1, g2 = sum(pc[1]) / 4, sum(pc[2]) / 2
    return g1, g2, (g1 + g2) / 2

A = [0, 1, 2]
print("Example 1: gamma_soft(A) =", gsoft(A))
for a in A: print("  gamma_soft(A minus a%d) =" % (a + 1), gsoft([b for b in A if b != a]))
print("Example 2 (m0=1): gamma_w per class, total")
for B in (A, [1, 2], [0, 2], [0, 1]): print("  B=%s" % [b + 1 for b in B], [str(v) for v in gw(B)])

arr = np.array([[np.nan if v is None else v for v in r] for r in X], float)
S = C.build_S(arr, [True] * 3, [1.0] * 3).astype(float); yy = np.array(y)
print("impl soft search:", C.backward_search(S, yy, 2 / 3, "soft")[:3])
C.M0 = 1
print("impl gamma_w search (m0=1):", C.backward_search(S, yy, 2 / 3, "w0")[:3])
thr = 2 / 3 * m - C.TOL
for B in ([0, 2], [0, 1]): print("  LOO recalls of GranW on", [b + 1 for b in B], C.loo_recalls(S[B].sum(0), yy, thr))

arr = np.array([[1, 1], [1, 0], [0, 1], [1, 0]], float); y2 = np.array([1, 1, 2, 2])
S2 = C.build_S(arr, [True, True], [1, 1]).astype(float)
print("non-monotonicity:", [C.gamma_w0(S2[B].sum(0), y2, 0.5 * 2 - C.TOL) for B in ([0, 1], [0], [1])])
