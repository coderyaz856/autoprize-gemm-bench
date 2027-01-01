"""overflow_guard.py: add an overflow guard with an exact FP64 path to entries whose fast path can overflow.
usage: python3 overflow_guard.py ENTRIES_DIR OUT_DIR
Writes, from the entries in ENTRIES_DIR:
  n8_rc.c       8:   the kernel reloads its 64 results and adds them; x - x is 0 for finite x and NaN otherwise, so a
                     non-finite sum sends the call to the existing FP64 path (asm, so no compiler can rewrite it)
  n8_mx.c       8:   MXCSR flags around the kernel (for comparison)
  general_oc.c  General: wrapper that tests C with integer operations (exponent field all ones) after the kernel
  general_mx.c  General: MXCSR flags around the kernel
  n128_mx.c, n512_mx.c, n2048_mx.c: MXCSR flags around the fast path
Every change is textual and checked: each anchor must occur exactly once."""
import os, sys
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
NOTE = """
/* Overflow guard (coderyaz856, December 28, 2026). An intermediate value that leaves FP32's range raises the IEEE 754
 * overflow flag, and an infinity meeting another raises the invalid flag. Both are sticky bits in MXCSR, so reading MXCSR
 * before and after the fast path shows whether either happened, with no pass over the data. If one did, the product is
 * computed again in FP64 (og_safe64): every product of two FP32 numbers is exact there and no finite FP32 input can
 * overflow (|a b| <= 2^256), so only the last rounding to FP32 remains, and an exact result beyond FP32's range becomes an
 * infinity of its sign. Flags set before the call are cleared for the check and put back afterwards. */
"""
SAFE = r"""
#include <stddef.h>
static inline unsigned og_get(void) { unsigned x; __asm__ volatile("vstmxcsr %0" : "=m"(x) :: "memory"); return x; }
static inline void og_set(unsigned x) { __asm__ volatile("vldmxcsr %0" :: "m"(x) : "memory"); }
static __attribute__((noinline, cold)) void og_safe64(const float *A, const float *B, float *C, int M, int N, int K)
{
    for (int i = 0; i < M; ++i) for (int j0 = 0; j0 < N; j0 += 64) {
        const int w = N - j0 < 64 ? N - j0 : 64; double t[64] = {0};
        for (int k = 0; k < K; ++k) { const double a = A[(size_t)i * K + k]; const float *b = B + (size_t)k * N + j0; for (int j = 0; j < w; ++j) t[j] += a * b[j]; }
        for (int j = 0; j < w; ++j) C[(size_t)i * N + j0 + j] = (float)t[j];
    }
}
"""
WRAP = r"""
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
{
    const unsigned f0 = og_get();
    if (__builtin_expect(f0 & 9u, 0)) og_set(f0 & ~9u);
    %s(A, B, C, M, N, K);
    if (__builtin_expect(og_get() & 9u, 0)) { og_set(f0 & ~9u); og_safe64(A, B, C, M, N, K); }
    if (__builtin_expect(f0 & 9u, 0)) og_set(og_get() | (f0 & 9u));
}
"""
def rd(n): return open(os.path.join(src, n)).read()
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:60], s.count(a)); return s.replace(a, b)
def wr(n, s): open(os.path.join(out, n), 'w').write(s)
def asm_rename(s, new):  # the asm defines challenge_gemm; give it another (hidden) name
    s = rep(s, '.globl challenge_gemm', '.globl %s\\n.hidden %s' % (new, new))
    s = rep(s, '.type challenge_gemm,', '.type %s,' % new); s = rep(s, 'challenge_gemm:', new + ':')
    return s
# 8: reload check inside the asm
s = rd('n8.c')
chk = ''.join('    "%s\\n"\n' % x for x in ["vmovups 0(%rdx), %ymm3", "vaddps 32(%rdx), %ymm3, %ymm3", "vmovups 64(%rdx), %ymm4", "vaddps 96(%rdx), %ymm4, %ymm4",
      "vmovups 128(%rdx), %ymm5", "vaddps 160(%rdx), %ymm5, %ymm5", "vmovups 192(%rdx), %ymm6", "vaddps 224(%rdx), %ymm6, %ymm6", "vaddps %ymm4, %ymm3, %ymm3",
      "vaddps %ymm6, %ymm5, %ymm5", "vaddps %ymm5, %ymm3, %ymm3", "vsubps %ymm3, %ymm3, %ymm3", "vptest %ymm3, %ymm3", "jnz plain_gemm"])
s8 = rep(s, '    "ret\\n"\n    ".size challenge_gemm, .-challenge_gemm\\n"', '    /* overflow check (coderyaz856): the sum of the 64 results minus itself is 0 only if all are finite;\n       otherwise the FP64 path above computes the product again (an overflowing sum of finite results only costs time) */\n' + chk + '    "ret\\n"\n    ".size challenge_gemm, .-challenge_gemm\\n"')
wr('n8_rc.c', s8)
# 8 with MXCSR
s = rd('n8.c'); s = rep(s, '".globl challenge_gemm\\n"\n    ".type challenge_gemm, @function\\n"\n    "challenge_gemm:\\n"', '".globl kl8\\n"\n    ".hidden kl8\\n"\n    ".type kl8, @function\\n"\n    "kl8:\\n"')
s = rep(s, '".size challenge_gemm, .-challenge_gemm\\n"', '".size kl8, .-kl8\\n"')
s = rep(s, '#else\nvoid challenge_gemm(', '\nvoid kl8(const float*, const float*, float*, int, int, int);' + NOTE + SAFE + WRAP % 'kl8' + '#else\nvoid challenge_gemm(')
wr('n8_mx.c', s)
# General: two wrappers
g = asm_rename(rd('general.c'), 'kl_gen')
OC = r"""
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
void kl_gen(const float*, const float*, float*, int, int, int);
/* Overflow check (coderyaz856, December 28, 2026). In the kernels an intermediate value beyond FP32's range becomes an
 * infinity, and an infinity can only stay infinite or turn into NaN: no later add, multiply or fused multiply-add brings it
 * back. So an overflow anywhere shows as a result whose exponent field is all ones. That is tested with integer
 * operations, which -ffast-math leaves alone; if one is found, the product is computed again in FP64 (fl), where products
 * of FP32 numbers are exact and cannot overflow. */
static inline int og_finite(const float *c, size_t n)
{
    const __m256i e = _mm256_set1_epi32(0x7f800000); __m256i x = _mm256_setzero_si256(); size_t i = 0;
    for (; i + 8 <= n; i += 8) { const __m256i v = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(c + i)), e); x = _mm256_or_si256(x, _mm256_cmpeq_epi32(v, e)); }
    int bad = !_mm256_testz_si256(x, x);
    for (; i < n; ++i) { uint32_t u; memcpy(&u, c + i, 4); bad |= (u & 0x7f800000u) == 0x7f800000u; }
    return !bad;
}
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
{
    kl_gen(A, B, C, M, N, K);
    if (__builtin_expect(M > 0 && N > 0 && !og_finite(C, (size_t)M * N), 0)) fl(A, B, C, M, N, K);
}
"""
wr('general_oc.c', g + OC)
wr('general_mx.c', g + '\nvoid kl_gen(const float*, const float*, float*, int, int, int);' + NOTE + SAFE + WRAP % 'kl_gen')
# 128: asm entry
s = asm_rename(rd('n128.c'), 'kl128')
wr('n128_mx.c', s + '\nvoid kl128(const float*, const float*, float*, int, int, int);' + NOTE + SAFE + WRAP % 'kl128')
# 512 and 2048: C entries
s = rd('n512.c'); s = rep(s, 'Xd_((hot,Xj_))void challenge_gemm(', 'static Xd_((noinline,hot,Xj_))void og_fast(')
wr('n512_mx.c', s + NOTE + SAFE + WRAP % 'og_fast')
s = rd('n2048.c'); s = rep(s, 'ATT((hot,Xj_))void challenge_gemm(', 'static ATT((noinline,hot,Xj_))void og_fast(')
s = rep(s, 'float*const X=aligned_alloc(4096,2*sizeof(float)*N*N),*const Y=X+(size_t)N*N; /* 32 MB, only for badly scaled inputs */\nif(!X){kl_plain(A,B,C,N,N,N);return;}',
       'float*const X=aligned_alloc(4096,2*sizeof(float)*N*N); /* 32 MB, only for badly scaled inputs */\nif(!X){kl_plain(A,B,C,N,N,N);return;}\nfloat*const Y=X+(size_t)N*N; /* only once X is known to exist */')
wr('n2048_mx.c', s + NOTE + SAFE + WRAP % 'og_fast')
print('written to', out)
