"""range_check.py ENTRIES_DIR OUT_DIR: integer range checks before the 8 x 8 x 8 kernel and the 7, 13 and 15 cubed General tiles.
Writes n8_pc.c (check in a C wrapper), n8_pa.c (check inside the asm, the one kept) and general_pc.c. Each anchor must occur once."""
import sys
src, out = sys.argv[1].rstrip('/') + '/', sys.argv[2].rstrip('/') + '/'
def rep(s,a,b,n=1):
    assert s.count(a)==n,(a[:60],s.count(a)); return s.replace(a,b)
RANGE = r'''
/* Range check (coderyaz856, December 28, 2026). If every |a| and |b| is below 2^60, no value in this kernel can leave
 * FP32's range: a pair (a1 + b2)(a2 + b1) stays below (2^61)^2 = 2^122, a product a b below 2^120, and at most K <= 15
 * terms are added, so every partial result stays below 2^126 < FLT_MAX. The test reads the bits as integers
 * (|x| < 2^60 exactly when (bits & 0x7fffffff) <= 0x5d7fffff), which -ffast-math cannot change. Inputs outside the range
 * go to the FP64 path, where no finite FP32 input can overflow. */
#include <immintrin.h>
#include <stddef.h>
static inline int og_range(const float *a, size_t na, const float *b, size_t nb)
{
    const __m256i m = _mm256_set1_epi32(0x7fffffff); __m256i x = _mm256_setzero_si256(); size_t i = 0; unsigned t = 0;
    for (; i + 8 <= na; i += 8) x = _mm256_max_epu32(x, _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(a + i)), m));
    for (; i < na; ++i) { unsigned u; __builtin_memcpy(&u, a + i, 4); u &= 0x7fffffffu; t = u > t ? u : t; }
    for (i = 0; i + 8 <= nb; i += 8) x = _mm256_max_epu32(x, _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(b + i)), m));
    for (; i < nb; ++i) { unsigned u; __builtin_memcpy(&u, b + i, 4); u &= 0x7fffffffu; t = u > t ? u : t; }
    return _mm256_testz_si256(_mm256_cmpgt_epi32(x, _mm256_set1_epi32(0x5d7fffff)), _mm256_set1_epi32(-1)) && t <= 0x5d7fffffu;
}
'''
s=open(src+'n8.c').read()
s=rep(s,'".globl challenge_gemm\\n"\n    ".type challenge_gemm, @function\\n"\n    "challenge_gemm:\\n"','".globl kl8\\n"\n    ".hidden kl8\\n"\n    ".type kl8, @function\\n"\n    "kl8:\\n"')
s=rep(s,'".size challenge_gemm, .-challenge_gemm\\n"','".size kl8, .-kl8\\n"')
s=rep(s,'#else\nvoid challenge_gemm(','\nvoid kl8(const float*, const float*, float*, int, int, int);'+RANGE.replace('K <= 15','K = 8')+'''void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
{
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0 && !og_range(A, 64, B, 64), 0)) { plain_gemm(A, B, C, M, N, K); return; }
    kl8(A, B, C, M, N, K);
}
#else
void challenge_gemm(''')
open(out+'n8_pc.c','w').write(s)
s=open(src+'n8.c').read()
L=['vpcmpeqd %ymm0, %ymm0, %ymm0','vpsrld $1, %ymm0, %ymm0']
regs=['%ymm1','%ymm2','%ymm3','%ymm4']
for q,(base,o) in enumerate([(b,o) for b in ('rdi','rsi') for o in range(0,256,32)]):
    r=regs[q%4]
    if q<4: L.append('vpand %d(%%%s), %%ymm0, %s'%(o,base,r))
    else: L+=['vpand %d(%%%s), %%ymm0, %%ymm5'%(o,base),'vpmaxud %%ymm5, %s, %s'%(r,r)]
L+=['vpmaxud %ymm2, %ymm1, %ymm1','vpmaxud %ymm4, %ymm3, %ymm3','vpmaxud %ymm3, %ymm1, %ymm1','movl $0x5d7fffff, %eax','vmovd %eax, %xmm2','vpbroadcastd %xmm2, %ymm2','vpcmpgtd %ymm2, %ymm1, %ymm1','vptest %ymm1, %ymm1','jnz plain_gemm']
ins=''.join('    "%s\\n"\n'%x for x in L)
s=rep(s,'    "cmpl $8, %r9d\\n"\n    "jne plain_gemm\\n"\n','    "cmpl $8, %r9d\\n"\n    "jne plain_gemm\\n"\n    /* range check (coderyaz856): every |a|, |b| below 2^60 keeps every partial sum of this kernel below 2^123;\n       otherwise the FP64 path above takes the call */\n'+ins)
open(out+'n8_pa.c','w').write(s)
g=open(src+'general.c').read()
g=rep(g,'.globl challenge_gemm','.globl kl_gen\\n.hidden kl_gen'); g=rep(g,'.type challenge_gemm,','.type kl_gen,'); g=rep(g,'challenge_gemm:','kl_gen:')
g+='\nvoid kl_gen(const float*, const float*, float*, int, int, int);'+RANGE+'''void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
{
    /* the 7, 13 and 15 cubed tiles have no range test of their own; the other shapes test their pair sums (gk_) */
    if (__builtin_expect(M == N && N == K && (M == 7 || M == 13 || M == 15), 0) && !og_range(A, (size_t)M * K, B, (size_t)K * N)) { fl(A, B, C, M, N, K); return; }
    kl_gen(A, B, C, M, N, K);
}
'''
open(out+'general_pc.c','w').write(g)
