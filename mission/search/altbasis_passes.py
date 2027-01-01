"""altbasis_passes.py: what the alternative basis (Karstadt and Schwartz 2017; Schwartz, Toledo, Vaknin and Wiernik 2026) changes
in passes that stream the operand sums, as the 1024 and 2048 entries do. Uses the scheme found by algebra/altbasis.py.
1. It forms the same 7^L products as the Winograd recursion it comes from (U = U_core phi, V = V_core psi, W = nu^-1 W_core),
   checked exactly, and a full L-level product with it is checked exactly on integer matrices.
2. So a pass that forms several levels of operands at once writes the same operands: 7^k - 3^k blocks for k levels, either way.
3. Its gain comes from doing each basis change once per level on the whole matrix instead of at every node; counted here for
   the pass layout of the 2048 entry (first pass: level-1 sums, and all level-2 operands of the plain quarters; then one
   level-2 pass per level-1 sum; levels 3 and 4 inside the leaf packing)."""
import json, os, itertools
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'algebra')
K = json.load(open(os.path.join(D, 'altbasis.json')))[0]  # the Winograd variant
U = np.array([[1,0,0,0],[0,1,0,0],[1,1,-1,-1],[0,0,0,1],[0,0,1,1],[-1,0,1,1],[1,0,-1,0]])
V = np.array([[1,0,0,0],[0,0,1,0],[0,0,0,1],[1,-1,-1,1],[-1,1,0,0],[1,-1,0,1],[0,-1,0,1]])
W = np.array([[1,1,0,0,0,0,0],[1,0,1,0,1,1,0],[1,0,0,-1,0,1,1],[1,0,0,0,1,1,1]])
phi, psi, nui = (np.array(K[k]) for k in ('phi', 'psi', 'nu_inverse'))
Uc, Vc, Wc = (np.array(K[k]) for k in ('U_core', 'V_core', 'W_core'))
same = (Uc @ phi == U).all() and (Vc @ psi == V).all() and (nui @ Wc == W).all()
print('1. same products and outputs as Winograd\'s scheme:', same)
def blocks(X): h = X.shape[0] // 2; return [X[:h, :h], X[:h, h:], X[h:, :h], X[h:, h:]]
def join(b): return np.block([[b[0], b[1]], [b[2], b[3]]])
def lin(M, b): return [sum(int(c) * x for c, x in zip(row, b) if c) for row in M]
def basis(T, X, L):  # T^(kron L) on the block structure of X, done once per level
    if L == 0: return X
    b = lin(T, blocks(X)); return join([basis(T, x, L - 1) for x in b])
def core(A, B, L):
    if L == 0: return A @ B
    m = [core(a, b, L - 1) for a, b in zip(lin(Uc, blocks(A)), lin(Vc, blocks(B)))]; return join(lin(Wc, m))
rng = np.random.default_rng(1); ok = True
for L in (1, 2, 3):
    n = 4 * 2 ** L; A = rng.integers(-9, 10, (n, n)); B = rng.integers(-9, 10, (n, n))
    C = basis(nui, core(basis(phi, A, L), basis(psi, B, L), L), L); ok &= (C == A @ B).all()
print('   exact product with 1, 2 and 3 levels on integer matrices:', ok)
def unit(r): return np.count_nonzero(r) == 1 and abs(r[np.nonzero(r)[0][0]]) == 1
for k in (1, 2, 3, 4):
    Uk = U
    for _ in range(k - 1): Uk = np.kron(Uk, U)
    print(f'2. {k} level(s) in one pass: {sum(not unit(r) for r in Uk)} operand blocks to write (7^k - 3^k = {7**k - 3**k}), for both')
def per_side(raw, sums_written_per_node):  # in chunks of 256 x 256 (a 1024 operand is 16 chunks, a level-2 operand 4)
    s = 7 - raw; first = s * 16 + raw * 28; second = s * sums_written_per_node * 4; reads = 64 + s * 16
    return first + second, reads
w = per_side(3, 4); a = per_side(4, 3)
print(f'3. 2048 pass layout, one side: Winograd writes {w[0]} chunks and reads {w[1]}; alternative basis {a[0]} and {a[1]}:'
      f' {w[0]-a[0]} chunks ({(w[0]-a[0])/4:.0f} MB) fewer written and {w[1]-a[1]} ({(w[1]-a[1])/4:.0f} MB) fewer read, per side')
adds_w = 4 * 4 + 7 * 4; adds_a = 4 + 4 + 3 * 4 + 7 * 3
print(f'4. vector additions per position in a fused two-level pass: Winograd {adds_w}, alternative basis {adds_a} (with both basis changes), for 16 loads and 40 stores')
