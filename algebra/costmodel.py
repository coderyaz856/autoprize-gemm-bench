"""costmodel.py RAW_FILES... : time model of the recursive products, calibrated on Zen 3 (probes/model11.sh output).
T(n) = 7^L T_leaf(n / 2^L) + phi * sum_l 7^l * a * (n / 2^(l+1))^2 * c(block size)      (Winograd: a = 15 additions per level)
c = measured cost of one block addition per element (addbench), T_leaf = measured time of the 256 entry.
phi (how much of a separate addition pass the fused sums really cost) is fitted per size from the measured whole products.
Then: what the alternative basis (12 core additions + 3 basis changes per level) and a 4x4 scheme with 48 products and A
additions would change. Every figure printed is a model estimate built from the measured numbers above it."""
import re, statistics as st, sys
add, tm = {}, {}
for f in sys.argv[1:]:
    for l in open(f):
        p = l.split()
        if p[:2] == ['RAW', 'ADD']: add.setdefault((int(p[2]), int(p[3])), []).append(float(p[4]))
        if p[:2] == ['RAW', 'TIME']: tm.setdefault(int(p[2]), []).append(float(p[3]) * 1e-9)
        if p[:3] == ['RAW', 'SPREAD', '2048']: tm.setdefault(2048, []).append(2 * 2048 ** 3 / (float(p[6]) * 1e9))
c = {k: st.median(v) * 1e-9 for k, v in add.items()}; T = {k: st.median(v) for k, v in tm.items()}
def cblk(m, n): return c.get((m, n)) or c[min(c, key=lambda k: abs(k[0] - m) + abs(k[1] - n))]
print('measured: block addition, ns per element:', {f'{m}x{m} in {n}': round(v * 1e9, 3) for (m, n), v in sorted(c.items())})
print('measured: whole products, ms:', {n: round(v * 1e3, 3) for n, v in sorted(T.items())})
leaf = T[256]; out = {}
for n, L in ((512, 1), (1024, 2), (2048, 3)):
    adds = sum(7 ** l * 15 * (n // 2 ** (l + 1)) ** 2 * cblk(n // 2 ** (l + 1), n) for l in range(L)); base = 7 ** L * leaf; phi = (T[n] - base) / adds
    core = sum(7 ** l * (n // 2 ** (l + 1)) ** 2 * cblk(n // 2 ** (l + 1), n) for l in range(L))  # one addition per block, all levels
    basis = sum(4 ** l * (n // 2 ** (l + 1)) ** 2 * cblk(n // 2 ** (l + 1), n) for l in range(L))  # one basis-change addition, all levels
    ks = -3 * phi * core + 3 * basis  # alternative basis: 3 fewer core additions, 3 basis changes (counted as separate passes)
    ks_fused = -3 * phi * core + 3 * phi * basis
    print(f'{n}: leaves {base*1e3:.2f} ms, additions as separate passes {adds*1e3:.2f} ms, fitted phi {phi:.2f} (sums cost {phi*adds/T[n]*100:.1f}% of the product)')
    print(f'   alternative basis: {ks/T[n]*100:+.2f}% with separate basis passes, {ks_fused/T[n]*100:+.2f}% if they fuse as well as the sums do  (+ = slower)')
    if L >= 2:  # one 4x4 level with 48 products in place of two 2x2 levels (49 products)
        two = (15 * (n // 2) ** 2 * cblk(n // 2, n) + 7 * 15 * (n // 4) ** 2 * cblk(n // 4, n)) * phi; saved = T[n] - 7 ** (L - 2) * 0  # placeholder
        leafsave = 7 ** L * leaf / 49; per_add = (n // 4) ** 2 * cblk(n // 4, n) * phi
        A = (two + leafsave) / per_add
        print(f'   4x4 with 48 products: pays off only below about {A:.0f} additions per level (two Winograd levels cost {two*1e3:.2f} ms of sums, one product fewer saves {leafsave*1e3:.2f} ms)')
