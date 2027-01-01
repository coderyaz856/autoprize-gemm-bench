# robust512.py IN OUT LIMIT [probe] : entry #38717 (N = 512) with a check of all row and column sums of the paired products after the seven leaves (idea: kamenlevi's guard at 1024, #31375)
import re, sys
s = open(sys.argv[1]).read(); LIM = sys.argv[3]; probe = len(sys.argv) > 4
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a)); s = s.replace(a, b)
new = r'''
/* Large-sum check. The paired products (a+b)(c+d) are taken apart again with the row sums of a_2k a_2k+1 and the column sums of b_2k b_2k+1. Their rounding error grows with these sums. Random signs keep them small; matrices
 * whose entries lean one way (all near 1, or rows and columns of one sign) make them 5 to 30 times larger, and the result would miss the accuracy limit. KM notes the largest magnitude of every sum of all 49 leaf products,
 * and big_sums sends such inputs to the FP64 tile. Cost: about 1000 cycles of 6 million. The same idea guards kamenlevi's 1024 entry (#31375). */
static __m256i KX[2]; static float g_ab;
static inline __attribute__((always_inline)) void KM(int w, const float *x, int n) { const __m256i m = _mm256_set1_epi32(0x7fffffff); __m256i t = KX[w]; for (int i = 0; i < n; i += 8) t = _mm256_max_epu32(t, _mm256_and_si256(m, _mm256_load_si256((const __m256i *)(x + i)))); KX[w] = t; }
static __attribute__((noinline, cold, section(".text.unlikely"))) int big_sums(void) { float u[16]; _mm256_storeu_si256((__m256i *)u, KX[0]); _mm256_storeu_si256((__m256i *)(u + 8), KX[1]); float a = 0, b = 0;
    for (int i = 0; i < 8; ++i) { a = u[i] > a ? u[i] : a; b = u[8 + i] > b ? u[8 + i] : b; }
    KX[0] = KX[1] = _mm256_setzero_si256(); PROBE return !(a + b <= LIMIT * g_ab); }
'''.replace('LIMIT', LIM + '.f').replace('PROBE', '{ extern float g512_ratio; g512_ratio = (a + b) / g_ab; return 0; }' if probe else '')
sub('#define nS (POOL4M.s.saved)\n', '#define nS (POOL4M.s.saved)\n' + ('float g512_ratio;\n' if probe else '') + new)
# the lower bounds of max |A| and max |B| that near_top already has
sub('    const unsigned a0=some_top(A), b0=some_top(B); const int far=5<<21;\n', '    const unsigned a0=some_top(A), b0=some_top(B); const int far=5<<21; { float x, y; memcpy(&x,&a0,4); memcpy(&y,&b0,4); g_ab = x*y; }\n')
sub('    a=exact_top(A); b=exact_top(B);\n', '    a=exact_top(A); b=exact_top(B); { float x, y; memcpy(&x,&a,4); memcpy(&y,&b,4); g_ab = x*y; }\n')
i = s.index('static int near_top('); s = s[:i] + 'static float g_ab;\n' + s[i:]
# in every leaf (the plain one and the macro): each sum right after it is formed
for tail in ('', ' \\'):
    n = 1
    def sb(a, b): sub(a + tail + '\n', b + tail + '\n', n) if tail else sub(a + '\n', b + '\n', n)
    sb('        first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL); ROW2(vminus,C+CP(k),p+4096);', '        first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL); KM(1,p+4096,32); ROW2(vminus,C+CP(k),p+4096);')
    sb('    x3[0]=x3[1]=0;', '    x3[0]=x3[1]=0; KM(0,x1,H); KM(0,x3,H);')
    sb('        first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL); ROW2(vminus,c22+CP(k),ny[k]); vplus(__builtin_memset(nS[k],0,128),ny[k],32);', '        first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL); KM(1,ny[k],32); ROW2(vminus,c22+CP(k),ny[k]); vplus(__builtin_memset(nS[k],0,128),ny[k],32);')
    sb('    sa_s23(a11,a21,a22); POOL.x7[0]=POOL.x7[1]=0;', '    sa_s23(a11,a21,a22); POOL.x7[0]=POOL.x7[1]=0; KM(0,xi,H); KM(0,POOL.x4,H); KM(0,POOL.x7,H);')
    sub('packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k)); ROW2' if not tail else '@@', 'packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k)); KM(1,ny[k],32); KM(1,ne_buf,32); KM(1,b22+k*PANEL+4096,32); ROW2', 2 if not tail else 0)
    sb('    sa_tail(a12,a11); vminus(xi,POOL.x7,H); vplus(POOL.x2,x1,H); vminus(POOL.x4,x3,H);', '    sa_tail(a12,a11); KM(0,xi,H); KM(0,POOL.x2,H); vminus(xi,POOL.x7,H); vplus(POOL.x2,x1,H); vminus(POOL.x4,x3,H);')
    sub('first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); ROW2' if not tail else '@@', 'first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); KM(1,p+4096,32); KM(1,ny[k],32); ROW2', 2 if not tail else 0)
i = s.index('static int outer512('); j = s.index('\n    return 0;\n}', i); s = s[:j] + '\n    return __builtin_expect(big_sums(), 0);\n}' + s[j + len('\n    return 0;\n}'):]
open(sys.argv[2], 'w').write(s)
