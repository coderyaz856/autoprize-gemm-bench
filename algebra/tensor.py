"""tensor.py: exact checks and costs of bilinear matrix multiplication schemes <m,k,n; r>.
A scheme is (U, V, W): product t = (sum_ij U[t][i*k+j] A_ij) * (sum_jl V[t][j*n+l] B_jl), and C_il = sum_t W[i*n+l][t] * product t.
Everything is exact rational arithmetic (fractions), so a scheme that passes brent() is a valid algorithm over the reals,
and therefore in FP32 up to rounding. A scheme valid only modulo 2 fails here.
  brent(S)        exact check of the m^2 k^2 n^2 Brent equations; returns the number of violated equations (0 = valid)
  naive_adds(S)   additions without sharing: nnz(U) - r + nnz(V) - r + nnz(W) - m n
  cse_adds(S)     additions after greedy sharing of signed pairs (an upper bound on the true additive complexity)
  stability(S)    e = max over outputs of sum_t |W| * ||U_t||_1 * ||V_t||_1  (Ballard et al. 2016; Strassen 12, Winograd 18)
"""
from fractions import Fraction as Fr
from itertools import product
import json, sys

def mat(rows): return [[Fr(x) for x in r] for r in rows]

def brent(S):
    m, k, n, U, V, W = S['m'], S['k'], S['n'], S['U'], S['V'], S['W']; r = len(U); bad = 0
    for i, j, j2, l, i2, l2 in product(range(m), range(k), range(k), range(n), range(m), range(n)):
        s = sum(U[t][i * k + j] * V[t][j2 * n + l] * W[i2 * n + l2][t] for t in range(r))
        want = 1 if (j == j2 and i == i2 and l == l2) else 0
        if s != want: bad += 1
    return bad

def nnz(M): return sum(1 for row in M for x in row if x != 0)

def naive_adds(S):
    r = len(S['U']); return nnz(S['U']) - r + nnz(S['V']) - r + nnz(S['W']) - S['m'] * S['n']

def _cse(rows):
    """greedy: repeatedly name the signed pair of terms that appears in most rows; counts additions"""
    rows = [{c: x for c, x in enumerate(r) if x != 0} for r in rows]; nxt = max(len(r) for r in [[0]] + [list(x) for x in rows]) + 1000; adds = 0
    while True:
        cnt = {}
        for r in rows:
            ks = sorted(r)
            for a in range(len(ks)):
                for b in range(a + 1, len(ks)):
                    p, q = ks[a], ks[b]; ratio = r[q] / r[p]; key = (p, q, ratio); cnt[key] = cnt.get(key, 0) + 1
        if not cnt: break
        key, c = max(cnt.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
        if c < 2: break
        p, q, ratio = key; new = nxt; nxt += 1; adds += 1
        for r in rows:
            if p in r and q in r and r[q] / r[p] == ratio: f = r.pop(p); r.pop(q); r[new] = f
    return adds + sum(max(len(r) - 1, 0) for r in rows)

def cse_adds(S):
    U, V, W = S['U'], S['V'], S['W']
    return _cse(U) + _cse(V) + _cse(W)

def stability(S):
    U, V, W = S['U'], S['V'], S['W']; a = [sum(abs(x) for x in u) for u in U]; b = [sum(abs(x) for x in v) for v in V]
    return max(sum(abs(w[t]) * a[t] * b[t] for t in range(len(U))) for w in W)

# ---- schemes. Index of A_ij is i*k+j (row-major), the same for B and C.
def classical(m, k, n):
    U, V, W = [], [], [[0] * (m * k * n) for _ in range(m * n)]; t = 0
    for i, j, l in product(range(m), range(k), range(n)):
        u = [0] * (m * k); u[i * k + j] = 1; v = [0] * (k * n); v[j * n + l] = 1; U.append(u); V.append(v); W[i * n + l][t] = 1; t += 1
    return dict(name=f'classical <{m},{k},{n}>', m=m, k=k, n=n, U=mat(U), V=mat(V), W=mat(W))

# A = [a11 a12; a21 a22] -> indices 0 1 2 3
STRASSEN = dict(name='Strassen 1969', m=2, k=2, n=2,
  U=mat([[1,0,0,1],[0,0,1,1],[1,0,0,0],[0,0,0,1],[1,1,0,0],[-1,0,1,0],[0,1,0,-1]]),
  V=mat([[1,0,0,1],[1,0,0,0],[0,1,0,-1],[-1,0,1,0],[0,0,0,1],[1,1,0,0],[0,0,1,1]]),
  W=mat([[1,0,0,1,-1,0,1],[0,0,1,0,1,0,0],[0,1,0,1,0,0,0],[1,-1,1,0,0,1,0]]))
# Winograd's variant (15 additions with its shared sums S1..S4, T1..T4, U1..U7)
WINOGRAD = dict(name='Winograd variant', m=2, k=2, n=2,
  U=mat([[1,0,0,0],[0,1,0,0],[1,1,-1,-1],[0,0,0,1],[0,0,1,1],[-1,0,1,1],[1,0,-1,0]]),
  V=mat([[1,0,0,0],[0,0,1,0],[0,0,0,1],[1,-1,-1,1],[-1,1,0,0],[1,-1,0,1],[0,-1,0,1]]),
  W=mat([[1,1,0,0,0,0,0],[1,0,1,0,1,1,0],[1,0,0,-1,0,1,1],[1,0,0,0,1,1,1]]))

if __name__ == '__main__':
    out = []
    for S in [classical(2, 2, 2), STRASSEN, WINOGRAD]:
        row = dict(name=S['name'], rank=len(S['U']), brent_violations=brent(S), naive_adds=naive_adds(S), shared_adds=cse_adds(S), stability_e=str(stability(S)))
        out.append(row); print(row)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else '/dev/null', 'w'), indent=1)
