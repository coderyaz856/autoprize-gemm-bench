"""altbasis.py: alternative-basis versions of a 7-product scheme (the idea of Karstadt and Schwartz, 2017).
The inputs are first changed to another basis, a' = phi vec(A), b' = psi vec(B), the products are formed from a' and b'
with the core scheme U' = U phi^-1, V' = V psi^-1, and C comes back through nu: C = nu^-1 c' with W' = nu W.
At every level of the recursion the core costs its own additions on the quarter blocks; the basis changes cost their
additions once per level on the whole matrix. Each side is searched on its own over all bases made of four vectors with
entries -1, 0, 1 and determinant +-1, and the result is checked exactly (tensor.brent).
Prints, per side: the cheapest core and what its basis change costs."""
import itertools, json, sys
import numpy as np
from tensor import WINOGRAD, STRASSEN, brent, cse_adds, mat, _cse
vecs = [np.array(v) for v in itertools.product((-1, 0, 1), repeat=4) if any(v)]
vecs = [v for v in vecs if v[np.nonzero(v)[0][0]] > 0]  # one of each +- pair
def best_side(M, transpose=False):
    """M: 7 x 4 rows (functionals). find phi (4 x 4, rows from vecs, det +-1) minimizing shared additions of M phi^-1"""
    res = []
    for rows in itertools.combinations(range(len(vecs)), 4):
        P = np.array([vecs[i] for i in rows]); d = round(np.linalg.det(P))
        if abs(d) != 1: continue
        Pi = np.round(np.linalg.inv(P)).astype(int); Mc = M @ Pi
        res.append((int((Mc != 0).sum()), int((P != 0).sum()) - 4, P, Mc))
    res.sort(key=lambda x: (x[0], x[1])); out = []
    for nz, tcost, P, Mc in res[:300]:
        out.append((_cse([list(r) for r in Mc.tolist()]), _cse([list(r) for r in P.tolist()]), P, Mc))
    out.sort(key=lambda x: (x[0], x[1])); return out
def run(S):
    U = np.array(S['U'], dtype=int); V = np.array(S['V'], dtype=int); W = np.array(S['W'], dtype=int)
    bu = best_side(U); bv = best_side(V); cw, tw, Ni, Wc = best_out(W)
    (cu, tu, Pu, Uc), (cv, tv, Pv, Vc) = bu[0], bv[0]
    # exactness of the whole: the core in the new bases gives back the original scheme
    full = dict(m=2, k=2, n=2, U=mat((Uc @ Pu).tolist()), V=mat((Vc @ Pv).tolist()), W=mat((Ni @ Wc).tolist()))
    return dict(scheme=S['name'], core_adds=[cu, cv, cw], basis_change_adds=[tu, tv, tw], core_total=cu + cv + cw, exact=brent(full) == 0,
                standard_adds=cse_adds(S), phi=Pu.tolist(), psi=Pv.tolist(), nu_inverse=Ni.tolist(), U_core=Uc.tolist(), V_core=Vc.tolist(), W_core=Wc.tolist())
def best_out(W):
    """output side: c' = W' m with W' = nu W (4 x 7, additions over its rows), then C = nu^-1 c' (additions over the rows of nu^-1)"""
    res = []
    for rows in itertools.combinations(range(len(vecs)), 4):
        Ni = np.array([vecs[i] for i in rows]); d = round(np.linalg.det(Ni))
        if abs(d) != 1: continue
        Nu = np.round(np.linalg.inv(Ni)).astype(int); Wc = Nu @ W
        res.append((int((Wc != 0).sum()), Ni, Wc))
    res.sort(key=lambda x: x[0]); out = [(_cse([list(r) for r in Wc.tolist()]), _cse([list(r) for r in Ni.tolist()]), Ni, Wc) for nz, Ni, Wc in res[:300]]
    out.sort(key=lambda x: (x[0], x[1])); return out[0]
if __name__ == '__main__':
    o = [run(S) for S in (WINOGRAD, STRASSEN)]
    for r in o: print({k: r[k] for k in ('scheme', 'standard_adds', 'core_adds', 'core_total', 'basis_change_adds', 'exact')})
    json.dump(o, open(sys.argv[1] if len(sys.argv) > 1 else 'altbasis.json', 'w'))
