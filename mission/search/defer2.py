# defer.py IN OUT MODE : entry #35386 (N = 1024) with the row and column corrections of all 49 x 7 products taken out of the tiles and added once, when a finished quarter goes to C
import re, sys
s = open(sys.argv[1]).read(); mode = sys.argv[3]
def sub(a, b, n=1):
    global s
    if s.count(a) == n: s = s.replace(a, b); return
    rx = ''.join(r'\s*' if t.isspace() else r'\s*' + re.escape(t) + r'\s*' if not (t.isalnum() or t == '_') else re.escape(t) for t in re.findall(r'\w+|\s+|[^\w\s]', a.strip())); rx = re.sub(r'^(\\s\*)+|(\\s\*)+$', '', rx); m = re.findall(rx, s)
    assert len(m) == n, (a[:60], len(m)); s = re.sub(rx, lambda _: b, s)
# tiles start from zero
sub('#define IN8(x,a,b,c,d) D(x,2,a) D(x,3,b) D(x,4,c) D(x,5,d)\n', '#define ZR(r) "vxorps %%xmm" #r ",%%xmm" #r ",%%xmm" #r "\\n\\t"\n#define IN8(x,a,b,c,d) ZR(a) ZR(b) ZR(c) ZR(d)\n')
sub('#define IN_ Q(0,0) Q(4,1) R(0,%%rcx,2) R(32,%%rcx,3) R(64,%%rcx,4) R(96,%%rcx,5) ', '#define IN_ ')
out = []; NOP = '"nop\\n\\t"' if mode == 'nop' else ''
for l in s.split('\n'):
    if re.match(r'#define Z[0-9A-Z]\(X,Y\)', l):
        l, a = re.subn(r'(W3 |W4 )?Q\(\d+,\d\)', lambda m: NOP, l); l, b = re.subn(r'(W3 |W4 )?R\(\d+,%%rcx,\d\)', lambda m: NOP, l); l, c = re.subn(r'(W3 )?\bD\(\d,\d,(\d+)\)', r'ZR(\2)', l)
        assert (a, b, c) == (2, 4, 8), (a, b, c)
    out.append(l)
s = '\n'.join(out)
# corrections of a buffer: true value = stored value + e[column] - x[row]; rows 0 and 1 of a quarter's quarter use l instead of e
rec = r"""
/* Corrections of the paired products, kept beside every buffer instead of being applied in every tile: value = stored + e[j] - x[i] (l[j] for rows 0 and 1, which partly come from plain first panels).
 * They follow the same sums as the products and are added once, when a finished quarter is copied to C. Storing products without them comes from kamenlevi's 256 leaf (#34571, MIT); here it covers all 343 products.
 * A record holds, for every 8 rows or columns, 12 vectors in a row: x, e and l of the four quarters. The guard's largest sums (KM in the base) are noted in the same pass. */
typedef struct { float v[16][12][8]; } COR;
enum { NC = 18 };
static COR CO[NC + 1] BUF; static const float *CK[NC]; static float E4[4][32] BUF, E5[4][32] BUF, E6[4][32] BUF, E7[4][32] BUF, X6[H + 8] BUF;
AI COR *co(const float *p) { int i = 0; while (i < NC - 1 && CK[i] != p) ++i; return CO + i; }
AI void c_end(const float *x1, const float *b, const float *w, const float *z, const float *r, const float *o, const char l, const char f) {
COR *c = co(w), *d = l == '5' ? co(o) : 0; const COR *cz = f == '0' ? 0 : co(z), *cr = f == 'b' ? co(r) : 0, *c3 = l == '3' ? co(o) : 0; __m256i mx = KX[0], me = KX[1]; V keep = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, -1, -1, -1, -1, -1, -1));
for (int i = 0; i < 16; ++i) { const int k = 8 * i, p = i >> 2, j = k & 31; const V x5 = VL(POOL.x3 + k), x7 = VL(POOL.x7 + k), x6 = VL(X6 + k), x3 = VL(xi + k), x2 = VL(POOL.x2 + k), x4 = VL(POOL.x4 + k), y1 = VL(x1 + k);
const V e1 = VL(b + p * PANEL + 4096 + j), e2 = VL(b + (8 + p) * PANEL + 4096 + j), e3 = VL(b + (12 + p) * PANEL + 4096 + j), e4 = VL(E4[p] + j), e5 = VL(E5[p] + j), e6 = VL(E6[p] + j), e7 = VL(E7[p] + j);
mx = MAX_(MAX_(MAX_(MAX_(mx, ABS_(x5)), MAX_(ABS_(x7), ABS_(x6))), MAX_(ABS_(x3), ABS_(x2))), MAX_(ABS_(x4), ABS_(y1))); me = MAX_(MAX_(MAX_(MAX_(me, ABS_(e1)), MAX_(ABS_(e2), ABS_(e3))), MAX_(ABS_(e4), ABS_(e5))), MAX_(ABS_(e6), ABS_(e7)));
V a1 = y1, a2 = x2, a5 = x5, a7 = x7; if (!i) { a1 = _mm256_and_ps(a1, keep); a2 = _mm256_and_ps(a2, keep); a5 = _mm256_and_ps(a5, keep); a7 = _mm256_and_ps(a7, keep); }
const V t = VA(a1, x6), u = VA(t, a7), h = VA(e1, e6), g = VA(h, e7); V q[12] = {VA(a1, a2), VA(VA(t, a5), x3), VA(u, x4), VA(u, a5), VA(e1, e2), VA(VA(h, e5), e3), VA(g, e4), VA(g, e5), _mm256_setzero_ps(), VA(e6, e3), VA(e6, e4), e6};
float *cv = c->v[i][0]; const float *zv = cz ? cz->v[i][0] : 0, *rv = cr ? cr->v[i][0] : 0, *ov = c3 ? c3->v[i][0] : 0; float *dv = d ? d->v[i][0] : 0;
_Pragma("GCC unroll 12") for (int m = 0; m < 12; ++m) { V s = q[m]; if (l == '5') VS(cv + 8 * m, s); if (f != '0') s = VA(s, VL(zv + 8 * m)); if (f == 'b') s = VA(s, VL(rv + 8 * m)); if (l == '3') s = VA(s, VL(ov + 8 * m)); VS((l == '5' ? dv : cv) + 8 * m, s); } }
KX[0] = mx; KX[1] = me; }
"""
i = s.index('#define LEAF(K,X)'); s = s[:i] + rec.lstrip('\n') + s[i:]
import re as _r
i = s.index('#define LEAF(K,X)'); e = s.index('\n', i); L = s[i:e]; n0 = L.count('KM('); L = _r.sub(r' ?KM\((?:[^()]|\([^()]*\))*\);', '', L); assert n0 == 14, n0; s = s[:i] + L + s[e:]
sub('first_panel(c22+CP(k),a11,t,ny[k]);', 'first_panel(c22+CP(k),a11,t,E5[k]);')
sub('packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k));', 'packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,E6[k],a21,c21+CP(k),E7[k]);')
sub('float *x, float *y, float *p, float *bias, const float *left, float *out) {', 'float *x, float *y, float *p, float *bias, const float *left, float *out, float *ne7) {')
sub('[e]"r"(ne_buf+16*half)', '[e]"r"(ne7+16*half)')
sub('first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12);', 'first_panel_dual(C+CP(k),p,b12+k*PANEL,E4[k],a12);')
sub('*x3 = POOL.x3, *xp = xi, *x4 = POOL.x4;', '*x3 = POOL.x3, *xp = X6, *x4 = POOL.x4;')
i = s.index('NH void sa_s312('); s = s[:i] + 'static float X6[H + 8] BUF;\n' + s[i:]; sub(', X6[H + 8] BUF;\nAI COR', ';\nAI COR')
sub('k?32:next_lb,a22,POOL.x4,64 X(DN+CP(k)));  }', 'k?32:next_lb,a22,POOL.x4,64 X(DN+CP(k))); c_end(p1xi,B,C,Z,R,O,#K[0],#K[1]);  }')
# the copy to C
sub('AI void out_(const float *restrict q, const float *restrict r, float *restrict C, const int two) {\nfloat w[2][256] BUF;',
    'AI void out_(const float *restrict q, const float *restrict r, float *restrict C, const int two) {\nfloat w[2][256] BUF; const COR *K = co(q); if (two) { const COR *a = co(r); for (int k = 0; k < 16 * 96; k += 8) VS(CO[NC].v[0][0] + k, VA(VL(K->v[0][0] + k), VL(a->v[0][0] + k))); K = CO + NC; }')
sub('for (int s = 0; s < 8; ++s) { const int k = rb + CP(s); PF0(q + k + 64);', 'for (int s = 0; s < 8; ++s) { const int k = rb + CP(s), z = (i >> 7) * 2 + (s >> 2); const float *e = K->v[(s & 3) * 4][(i & 126 ? 4 : 8) + z], *xr = K->v[(i & 127) >> 3][z] + (i & 7); const V x0 = _mm256_broadcast_ss(xr), x1 = _mm256_broadcast_ss(xr + 1); PF0(q + k + 64);')
sub('VS(w[0] + s * 32 + x, a); VS(w[1] + s * 32 + x, b); } }', 'const V h = VL(e + 12 * x); a = VA(a, VD(h, x0)); b = VA(b, VD(h, x1)); VS(w[0] + s * 32 + x, a); VS(w[1] + s * 32 + x, b); } }')
sub('for (int k = 0; k < 16; ++k) { S[k] = at(8 + (k >> 2))', 'for (int k = 0; k < NW; ++k) CK[k] = at(k); for (int k = 0; k < 4; ++k) { CK[NW + k] = X + k * PBUF; CK[NW + 4 + k] = U2 + k * PBUF; CK[NW + 8 + k] = at(11) + k * PBUF; }\nfor (int k = 0; k < 16; ++k) { S[k] = at(8 + (k >> 2))')
s = '/* autoprize-gemm-bench: from entry #35386 by Violet_Turner (MIT, credits below); change: no tile applies row or column corrections any more, see COR below. */\n' + s
open(sys.argv[2], 'w').write(s)
