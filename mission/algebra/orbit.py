"""orbit.py: search the family of 7-product 2x2 schemes for the best trade-off of additions and stability.
de Groote (1978): every rank-7 scheme for 2x2 matrices comes from Strassen's by A -> P^-1 A Q, B -> Q^-1 B R, C -> P C R^-1
(and transposition). Here P, Q, R run over all 2x2 integer matrices with entries -1, 0, 1 and determinant +-1, so every
scheme found has integer coefficients, is checked exactly with tensor.brent, and costs only additions and subtractions.
Writes orbit.json: the schemes on the Pareto front of (additions after sharing, stability factor e)."""
import itertools, json, sys
import numpy as np
from tensor import STRASSEN, WINOGRAD, brent, cse_adds, stability, mat
G = [np.array(m).reshape(2, 2) for m in itertools.product((-1, 0, 1), repeat=4)]
G = [g for g in G if round(abs(np.linalg.det(g))) == 1]
inv = lambda g: np.round(np.linalg.inv(g)).astype(int)
def act(S, P, Q, R):
    U = np.array(S['U'], dtype=float); V = np.array(S['V'], dtype=float); W = np.array(S['W'], dtype=float)
    U2 = U @ np.kron(inv(P), Q.T); V2 = V @ np.kron(inv(Q), R.T); W2 = np.kron(P, inv(R).T) @ W
    return np.round(U2).astype(int), np.round(V2).astype(int), np.round(W2).astype(int)
def tr(S):  # C^T = B^T A^T
    T = np.array([0, 2, 1, 3]); U = np.array(S['U']); V = np.array(S['V']); W = np.array(S['W'])
    return dict(S, name=S['name'] + ' transposed', U=mat(V[:, T].tolist()), V=mat(U[:, T].tolist()), W=mat(W[T].tolist()))
seen = {}; t = 0
for base in (STRASSEN, WINOGRAD, tr(STRASSEN), tr(WINOGRAD)):
    for P, Q, R in itertools.product(G, G, G):
        U, V, W = act(base, P, Q, R); t += 1
        nz = int((U != 0).sum() + (V != 0).sum() + (W != 0).sum()); a = np.abs(U).sum(1); b = np.abs(V).sum(1); e = int((np.abs(W) @ (a * b)).max())
        key = (nz, e, U.tobytes(), V.tobytes(), W.tobytes())
        if key not in seen: seen[key] = (U, V, W, base['name'])
print(len(G), 'unimodular 2x2 matrices,', t, 'schemes made,', len(seen), 'distinct')
# shared additions for the candidates that can be on the front (cheap filter: e and naive nonzeros)
cand = {}
for (nz, e, *_), (U, V, W, nm) in seen.items(): cand.setdefault(e, []).append((nz, U, V, W, nm))
rows = []
for e, L in sorted(cand.items()):
    L.sort(key=lambda x: x[0]); best = None
    for nz, U, V, W, nm in L[:400]:
        S = dict(m=2, k=2, n=2, U=mat(U.tolist()), V=mat(V.tolist()), W=mat(W.tolist())); a = cse_adds(S)
        if best is None or a < best[0]: best = (a, S, nm, nz)
    a, S, nm, nz = best; ok = brent(S); assert stability(S) == e
    rows.append(dict(stability_e=e, shared_adds=a, naive_nonzeros=nz, brent_violations=ok, from_=nm, U=[[int(x) for x in r] for r in S['U']], V=[[int(x) for x in r] for r in S['V']], W=[[int(x) for x in r] for r in S['W']]))
front = []; mn = 10 ** 9
for r in sorted(rows, key=lambda r: (r['stability_e'], r['shared_adds'])):
    if r['shared_adds'] < mn: front.append(r); mn = r['shared_adds']
for r in rows: print(f"e = {r['stability_e']:3d}: fewest shared additions found {r['shared_adds']:2d}, exact: {r['brent_violations'] == 0}")
print('Pareto front (e, additions):', [(r['stability_e'], r['shared_adds']) for r in front])
json.dump(dict(all_e=rows, front=front), open(sys.argv[1] if len(sys.argv) > 1 else 'orbit.json', 'w'))
