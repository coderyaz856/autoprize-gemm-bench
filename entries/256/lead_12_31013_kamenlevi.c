/* kamenlevi, 26 Dec 2026: guard for every finite input, no large-page request. */
/* kamenlevi: the store and P6 tile loops in new instruction orders, found by a search of our own and confirmed inside this kernel. */
/* kamenlevi, December 2026, on #28429 by saatvik-viniak (MIT); credits and license follow. Same products, new order of work: P1 with P7, P5 with P6 and P2 with P4 run
 * panel by panel, so each packed B panel is turned into the next operand while it is still in L1; the A operands of a pair are formed in one pass, four passes
 * over A instead of six (S2 = A22 - S3, S1 = S2 + A11). */
/* Derived from autoprize entry #25744 by SohaibAli9 and #27957 by tcb_dna; changes by saatvik-viniak: Opus-1 g2 rolling 2x32 tiles with tuned byte positions and contiguous 256B scratch layout. */
/*
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize contributor (work_g4_sree)
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
/*
 * Changes by SohaibAli9 (2026), starting from autoprize entry #24269 by karnati_praveen (work_g4_sree):
 * - The K positions are renumbered so that the products, pairings, xi/eta sums and the order of additions are those of
 *   tcb_dna #13343. The output is bit-identical to #13343 except in rows 0 and 1 of the first 32 columns of C12, which
 *   are summed with plain FMA here.
 * - In the three leaf kernels (store, accumulate, P6) instruction order, register use, loop alignment and the scratch
 *   prefetches were searched by timing each leaf inside the full 256x256 call on a Zen 3 (Milan) core.
 * - Each leaf enters its loop directly, so the row-pair transition code and its padding are not executed on entry.
 *
 * The one-level Winograd structure with 2x32 mixed direct/inner-product tiles is shared with these MIT-licensed
 * autoprize entries, credited here: tcb_dna #13343 #13254 #9638 #7829 #7421 #6991 #5892 #5726 #5635 #5528 #3515;
 * apullin #8952 #7676 #7652 #5937 #5908 #5893 #5825 #5771 #5717 #5647 #5577; tugay #12269 #5739 #5631 #5630;
 * Lexovian #16910 #6455; saatvik-viniak #8347 #7572 #7550 #5700 #3673; antoine-olivier #6314; CubeJerry #2311.
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
 */
/*
 * N=256 for Zen 3, one level of Winograd's variant (7 products) over a 2x32 tile that mixes direct and inner-product terms.
 * - A is packed in natural order with the rows walked upwards, so the hardware prefetchers can follow.
 * - B is packed four K positions at a time. The Winograd half pairs (0,1),(2,3).
 * - Every first row pair is computed while its B panel is packed, including all four B22 panels of P3.
 * - The order of the instructions in the leaves was tuned by timing on the target.
 */
/* kl: fixed place of the code inside its page */
__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 640,0xcc\n.text\n.p2align 12\n.skip 3840,0xcc\n");
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define H 128
#define CP(k) ((k) * 4272)
#define RT 68352
#define PAN_STRIDE 4240
#define BUF __attribute__((aligned(64)))
typedef __m256 V;
static union {
struct {
float Y[4][PAN_STRIDE] BUF;
float Bp[H * 32 + 176] BUF;
float xi[H + 8] BUF;
float ne_buf[32] BUF;
float ny[4][32] BUF;
float A_str2[H * H + 64] BUF;
float tmp[3 * RT / 4 + 64] BUF;
float a12pack[H * H + 64] BUF;
float x12[H + 8] BUF;
} s;
char _hp[2097152];
} SCR256 __attribute__((aligned(2097152)));
_Static_assert(sizeof(SCR256.s) <= sizeof(SCR256._hp), "SCR256 fits in 2MB");
#define Y      (SCR256.s.Y)
#define Bp     (SCR256.s.Bp)
#define A_str2 (SCR256.s.A_str2)
#define xi     (SCR256.s.xi)
#define ne_buf (SCR256.s.ne_buf)
#define ny     (SCR256.s.ny)
/* kamenlevi: guard for every finite input. 1. After the first pass over A: 8 entries of every row of A and 6 of every column of B. Largest ones a, b of similar size, no row under 1/48 and no column under 1/64 of the whole.
 * 2. Single large, infinite or NaN entries: S4 = A11 + A12 - A21 - A22 and T4 = B21 - B22 + B12 - B11 hold every entry; the passes that form them add up squares of weighted sums of 4 vectors, and no lane may stand far above the mean.
 * 3. The rounding error follows the largest correction sum of the seven products (rows of A, columns of B), at most 3e-6 sum / (a b), measured: C stands only if it is at most 330 a b. Otherwise kl_even. Idea of the sample: t256 guard of ours */
static float g_m; static float g_q[H / 2 * 8] BUF;
static const float g_w[3][8] BUF = {{1.3f, 1.3f, 1.3f, 1.3f, 1.3f, 1.3f, 1.3f, 1.3f}, {.8f, .8f, .8f, .8f, .8f, .8f, .8f, .8f}, {1.7f, 1.7f, 1.7f, 1.7f, 1.7f, 1.7f, 1.7f, 1.7f}};
#define ABS_(v) _mm256_and_si256(_mm256_castps_si256(v), _mm256_set1_epi32(0x7fffffff))
#define AT_(p) ABS_(_mm256_loadu_ps(p))
#define MAX_ _mm256_max_epi32
static float g_f(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static unsigned g_top(__m256i v) { __m128i q = _mm_max_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); q = _mm_max_epi32(q, _mm_shuffle_epi32(q, 0x4e)); return _mm_cvtsi128_si32(_mm_max_epi32(q, _mm_shuffle_epi32(q, 0xb1))); }
static __attribute__((noinline)) int g_front(const float *A, const float *B) {
    const __m256i ones = _mm256_set1_epi32(-1); __m256i ha = _mm256_setzero_si256(), hb = ha, la = _mm256_srli_epi32(ones, 1), lb = la;
    for (int i = 0; i < 256; i += 8) { __m256i t[4]; const float *x = i < H ? SCR256.s.a12pack + i * 128 : A + i * 256; const int m = i < H, d = m ? 256 : 512, e = m ? 8 : 256; /* 8 rows, the largest of 8 entries of each; A11 lies packed */
        _Pragma("GCC unroll 4") for (int k = 0; k < 4; ++k) { const __m256i u = AT_(x + k * d), w = AT_(x + k * d + e); t[k] = MAX_(_mm256_unpacklo_epi32(u, w), _mm256_unpackhi_epi32(u, w)); }
        const __m256i p = MAX_(_mm256_unpacklo_epi64(t[0], t[1]), _mm256_unpackhi_epi64(t[0], t[1])), q = MAX_(_mm256_unpacklo_epi64(t[2], t[3]), _mm256_unpackhi_epi64(t[2], t[3])), r = MAX_(_mm256_permute2x128_si256(p, q, 0x20), _mm256_permute2x128_si256(p, q, 0x31));
        ha = MAX_(ha, r); la = _mm256_min_epi32(la, r); }
    for (int j = 0; j < 256; j += 8) { const float *x = B + j; const __m256i r = MAX_(MAX_(MAX_(AT_(x + 3 * 256), AT_(x + 64 * 256)), AT_(x + 101 * 256)), MAX_(MAX_(AT_(x + 134 * 256), AT_(x + 197 * 256)), AT_(x + 232 * 256)));
        hb = MAX_(hb, r); lb = _mm256_min_epi32(lb, r); }
    const unsigned a = g_top(ha), b = g_top(hb), c = 0x7fffffff - g_top(_mm256_sub_epi32(_mm256_srli_epi32(ones, 1), la)), d = 0x7fffffff - g_top(_mm256_sub_epi32(_mm256_srli_epi32(ones, 1), lb));
    g_m = g_f(a) * g_f(b); __asm__ volatile("jmp 1f\n.skip 508,0xcc\n1:"); /* keeps the first tiles at their places in the page */
    return (a >> 23) - 77u < 106u && (b >> 23) - 77u < 106u && a - b + (3u << 23) <= 6u << 23 && a - c <= 11u << 22 && b - d <= 6u << 23; }
static __attribute__((noinline)) int g_flat(const float *p, int n, float f) { __m256i m = _mm256_setzero_si256(); V s = _mm256_setzero_ps(); for (int i = 0; i < n; i += 8) { const V v = _mm256_load_ps(p + i); m = MAX_(m, ABS_(v)); s = _mm256_add_ps(s, v); }
    float t[8], u = 0; _mm256_storeu_ps(t, s); for (int i = 0; i < 8; ++i) u += t[i]; const unsigned a = g_top(m); return a < 250u << 23 && g_f(a) * f <= u; }
/* ---- Compact op-cache-friendly A preparation into A_str2 ---- */
#define XI_REDUCE(OUT)  "vaddps %%ymm1, %%ymm0, %%ymm0\n\t"  "vextractf128 $1, %%ymm0, %%xmm1\n\t"  "vaddps %%xmm1, %%xmm0, %%xmm0\n\t"  "vpermilps $0x88, %%xmm0, %%xmm1\n\t"  "vpermilps $0xdd, %%xmm0, %%xmm0\n\t"  "vaddps %%xmm1, %%xmm0, %%xmm0\n\t"  "vmovlps %%xmm0, (%[" #OUT "])\n\t"
#define XI_REDUCE4(OUT)  "vaddps %%ymm2, %%ymm0, %%ymm0\n\t"  "vaddps %%ymm3, %%ymm1, %%ymm1\n\t"  XI_REDUCE(OUT)
#define PA_CP_PAIR(XI_OP, SOFF, DOFF, XREG, R0, R1, R2, R3, R4)  "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n\t"  "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n\t"  "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n\t"  "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n\t"  "vmovaps %%ymm" #R0 ", " #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[d])\n\t"  "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t"  "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R1 "\n\t"  XI_OP " %%ymm" #R1 ", %%ymm" #R4 ", %%ymm" #XREG "\n\t"
static __attribute__((noinline, aligned(32))) void prep_a_copy(const float * restrict x) {
const float *px2 = x;
const float *px0 = px2 + 64;
float *d = A_str2;
float *pxi = xi;
unsigned long rcnt = H / 2, bcnt = 0;
__asm__ __volatile__(
".p2align 4\n\t"
"1:\n\t"
PA_CP_PAIR("vmulps", 0, 0, 0, 8, 9, 10, 11, 12)
PA_CP_PAIR("vmulps", 32, 128, 1, 4, 5,  6,  7, 13)
PA_CP_PAIR("vmulps", 64, 256, 2, 8, 9, 10, 11, 12)
PA_CP_PAIR("vmulps", 96, 384, 3, 4, 5,  6,  7, 13)
PA_CP_PAIR("vfmadd231ps", 128, 512, 0, 8, 9, 10, 11, 12)
PA_CP_PAIR("vfmadd231ps", 160, 640, 1, 4, 5,  6,  7, 13)
PA_CP_PAIR("vfmadd231ps", 192, 768, 2, 8, 9, 10, 11, 12)
PA_CP_PAIR("vfmadd231ps", 224, 896, 3, 4, 5,  6,  7, 13)
XI_REDUCE4(pxi)
"addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t"
"addq $1024, %[d]\n\t"
"addq $8, %[pxi]\n\t"
"decq %[rcnt]\n\t" "jnz 1b\n\t"
: [px0]"+&r"(px0), [px2]"+&r"(px2), [d]"+&r"(d),
[pxi]"+&r"(pxi), [rcnt]"+&r"(rcnt), [bcnt]"+&r"(bcnt)
:
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","cc","memory"
);
}
#define PA_SD_PAIR(OP, SOFF, DOFF, XREG, R0, R1, R2, R3, R4)  "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n\t"  "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n\t"  "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n\t"  "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n\t"  OP " " #SOFF "(%[py0]), %%ymm" #R0 ", %%ymm" #R0 "\n\t"  OP " " #SOFF "(%[py2]), %%ymm" #R1 ", %%ymm" #R1 "\n\t"  OP " 1024+" #SOFF "(%[py0]), %%ymm" #R2 ", %%ymm" #R2 "\n\t"  OP " 1024+" #SOFF "(%[py2]), %%ymm" #R3 ", %%ymm" #R3 "\n\t"  "vmovaps %%ymm" #R0 ", " #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[d])\n\t"  "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t"  "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R1 "\n\t"  "vfmadd231ps %%ymm" #R1 ", %%ymm" #R4 ", %%ymm" #XREG "\n\t"
#define DEF_PREP_A_SD(NAME, OP)  static __attribute__((noinline, aligned(32))) void NAME(  const float * restrict x, const float * restrict y) {  const float *px2 = x, *px0 = px2 + 64;  const float *py2 = y, *py0 = py2 + 64;  float *d = A_str2;  float *pxi = xi;  unsigned long rcnt = H / 2, bcnt = 0;  __asm__ __volatile__(  ".p2align 4\n\t"  "1:\n\t"  "vxorps %%xmm0, %%xmm0, %%xmm0\n\t"  "vxorps %%xmm1, %%xmm1, %%xmm1\n\t"  PA_SD_PAIR(OP,0, 0, 0, 8, 9, 10, 11, 12)  PA_SD_PAIR(OP,32, 128, 1, 4, 5,  6,  7, 13)  PA_SD_PAIR(OP,64, 256, 0, 8, 9, 10, 11, 12)  PA_SD_PAIR(OP,96, 384, 1, 4, 5,  6,  7, 13)  PA_SD_PAIR(OP,128, 512, 0, 8, 9, 10, 11, 12)  PA_SD_PAIR(OP,160, 640, 1, 4, 5,  6,  7, 13)  PA_SD_PAIR(OP,192, 768, 0, 8, 9, 10, 11, 12)  PA_SD_PAIR(OP,224, 896, 1, 4, 5,  6,  7, 13)  XI_REDUCE(pxi)  "addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t"  "addq $2048, %[py0]\n\t" "addq $2048, %[py2]\n\t"  "addq $1024, %[d]\n\t"  "addq $8, %[pxi]\n\t"  "decq %[rcnt]\n\t" "jnz 1b\n\t"  : [px0]"+&r"(px0), [px2]"+&r"(px2), [py0]"+&r"(py0), [py2]"+&r"(py2),  [d]"+&r"(d), [pxi]"+&r"(pxi), [rcnt]"+&r"(rcnt), [bcnt]"+&r"(bcnt)  :  : "ymm0","ymm1","ymm4","ymm5","ymm6","ymm7",  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","cc","memory"  );  }
DEF_PREP_A_SD(prep_a_sum, "vaddps")
#define PA_INPL_PAIR(XI_OP, SOFF, DOFF, XREG, R0, R1, R2, R3, R4)  "vmovaps " #DOFF "(%[d]), %%ymm" #R0 "\n\t"  "vmovaps 32+" #DOFF "(%[d]), %%ymm" #R2 "\n\t"  "vmovaps 64+" #DOFF "(%[d]), %%ymm" #R1 "\n\t"  "vmovaps 96+" #DOFF "(%[d]), %%ymm" #R3 "\n\t"  "vsubps " #SOFF "(%[px0]), %%ymm" #R0 ", %%ymm" #R0 "\n\t"  "vsubps 1024+" #SOFF "(%[px0]), %%ymm" #R2 ", %%ymm" #R2 "\n\t"  "vsubps " #SOFF "(%[px2]), %%ymm" #R1 ", %%ymm" #R1 "\n\t"  "vsubps 1024+" #SOFF "(%[px2]), %%ymm" #R3 ", %%ymm" #R3 "\n\t"  "vmovaps %%ymm" #R0 ", " #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[d])\n\t"  "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t"  "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R1 "\n\t"  XI_OP " %%ymm" #R1 ", %%ymm" #R4 ", %%ymm" #XREG "\n\t"
static __attribute__((noinline, aligned(32))) void prep_a_sub_inpl(const float * restrict x) {
const float *px2 = x, *px0 = px2 + 64;
float *d = A_str2;
float *pxi = xi;
unsigned long rcnt = H / 2, bcnt = 0;
__asm__ __volatile__(
".p2align 4\n\t"
"1:\n\t"
PA_INPL_PAIR("vmulps", 0, 0, 0, 8, 9, 10, 11, 12)
PA_INPL_PAIR("vmulps", 32, 128, 1, 4, 5,  6,  7, 13)
PA_INPL_PAIR("vmulps", 64, 256, 2, 8, 9, 10, 11, 12)
PA_INPL_PAIR("vmulps", 96, 384, 3, 4, 5,  6,  7, 13)
PA_INPL_PAIR("vfmadd231ps", 128, 512, 0, 8, 9, 10, 11, 12)
PA_INPL_PAIR("vfmadd231ps", 160, 640, 1, 4, 5,  6,  7, 13)
PA_INPL_PAIR("vfmadd231ps", 192, 768, 2, 8, 9, 10, 11, 12)
PA_INPL_PAIR("vfmadd231ps", 224, 896, 3, 4, 5,  6,  7, 13)
XI_REDUCE4(pxi)
"addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t"
"addq $1024, %[d]\n\t"
"addq $8, %[pxi]\n\t"
"decq %[rcnt]\n\t" "jnz 1b\n\t"
: [px0]"+&r"(px0), [px2]"+&r"(px2), [d]"+&r"(d),
[pxi]"+&r"(pxi), [rcnt]"+&r"(rcnt), [bcnt]"+&r"(bcnt)
:
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","cc","memory"
);
}
#define S4_PAIR(SOFF, DOFF, XR12, XRS4, R0, R1, R2, R3, R4)  "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n\t"  "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n\t"  "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n\t"  "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n\t"  "vmovaps %%ymm" #R0 ", " #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[d])\n\t"  "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t"  "vsubps " #DOFF "(%[s]), %%ymm" #R0 ", %%ymm" #R0 "\n\t"  "vsubps 32+" #DOFF "(%[s]), %%ymm" #R2 ", %%ymm" #R2 "\n\t"  "vmovaps %%ymm" #R0 ", " #DOFF "(%[s])\n\t"  "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[s])\n\t"  "vmovaps %%ymm" #R0 ", %%ymm15\n\t" "vfmadd231ps (%[w]), %%ymm" #R2 ", %%ymm15\n\t"  "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R0 "\n\t"  "vfmadd231ps %%ymm" #R0 ", %%ymm" #R4 ", %%ymm" #XR12 "\n\t"  "vsubps 64+" #DOFF "(%[s]), %%ymm" #R1 ", %%ymm" #R1 "\n\t"  "vsubps 96+" #DOFF "(%[s]), %%ymm" #R3 ", %%ymm" #R3 "\n\t"  "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[s])\n\t"  "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[s])\n\t"  "vfmadd231ps 32(%[w]), %%ymm" #R1 ", %%ymm15\n\t" "vfmadd231ps 64(%[w]), %%ymm" #R3 ", %%ymm15\n\t" "vfmadd231ps %%ymm15, %%ymm15, %%ymm13\n\t"  "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t"  "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R1 "\n\t"  "vfmadd231ps %%ymm" #R1 ", %%ymm" #R4 ", %%ymm" #XRS4 "\n\t"
static __attribute__((noinline, aligned(32))) void pack_s4_a12(const float * restrict a12) { float *q = g_q;
const float *px2 = a12, *px0 = px2 + 64;
float *s = A_str2;
float *d = SCR256.s.a12pack;
float *pxi = xi, *px12 = SCR256.s.x12;
unsigned long rcnt = H / 2;
__asm__ __volatile__(
".p2align 4\n\t"
"1:\n\t"
"vxorps %%xmm0, %%xmm0, %%xmm0\n\t"
"vxorps %%xmm1, %%xmm1, %%xmm1\n\t"
"vxorps %%xmm2, %%xmm2, %%xmm2\n\t"
"vxorps %%xmm3, %%xmm3, %%xmm3\n\t"
"vxorps %%xmm4, %%xmm4, %%xmm4\n\t"
"vxorps %%xmm5, %%xmm5, %%xmm5\n\t"
"vxorps %%xmm6, %%xmm6, %%xmm6\n\t"
"vxorps %%xmm7, %%xmm7, %%xmm7\n\t"
"vxorps %%xmm13, %%xmm13, %%xmm13\n\t"
S4_PAIR(0, 0, 0, 4, 8, 9, 10, 11, 12)
S4_PAIR(32, 128, 1, 5, 8, 9, 10, 11, 12)
S4_PAIR(64, 256, 2, 6, 8, 9, 10, 11, 12)
S4_PAIR(96, 384, 3, 7, 8, 9, 10, 11, 12)
S4_PAIR(128, 512, 0, 4, 8, 9, 10, 11, 12)
S4_PAIR(160, 640, 1, 5, 8, 9, 10, 11, 12)
S4_PAIR(192, 768, 2, 6, 8, 9, 10, 11, 12)
S4_PAIR(224, 896, 3, 7, 8, 9, 10, 11, 12)
"vaddps %%ymm1, %%ymm0, %%ymm0\n\t" "vaddps %%ymm3, %%ymm2, %%ymm1\n\t"
XI_REDUCE(px12)
"vmovaps %%ymm13, (%[q])\n\t" "addq $32, %[q]\n\t"
"vaddps %%ymm5, %%ymm4, %%ymm0\n\t"
"vaddps %%ymm7, %%ymm6, %%ymm1\n\t"
"vaddps %%ymm1, %%ymm0, %%ymm0\n\t"
"vextractf128 $1, %%ymm0, %%xmm1\n\t"
"vaddps %%xmm1, %%xmm0, %%xmm0\n\t"
"vpermilps $0x88, %%xmm0, %%xmm1\n\t"
"vpermilps $0xdd, %%xmm0, %%xmm0\n\t"
"vaddps %%xmm1, %%xmm0, %%xmm0\n\t"
"vmovlps %%xmm0, (%[pxi])\n\t"
"addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t"
"addq $1024, %[s]\n\t" "addq $1024, %[d]\n\t"
"addq $8, %[pxi]\n\t" "addq $8, %[px12]\n\t"
"decq %[rcnt]\n\t" "jnz 1b\n\t"
: [px0]"+&r"(px0), [px2]"+&r"(px2), [s]"+&r"(s), [d]"+&r"(d),
[pxi]"+&r"(pxi), [px12]"+&r"(px12), [rcnt]"+&r"(rcnt), [q]"+&r"(q)
: [w]"r"(g_w)
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm15","cc","memory"
);
}
/* two A operands in one pass. AP1: Aa = X, Ab = X - Y (X, Y rows of A).  AP2: Aa = X + Y, Ab = (X + Y) - old Aa */
#define XI_RED2(OUT, P, Q)  "vaddps %%ymm" #Q ", %%ymm" #P ", %%ymm" #P "\n\t" "vextractf128 $1, %%ymm" #P ", %%xmm" #Q "\n\t"  "vaddps %%xmm" #Q ", %%xmm" #P ", %%xmm" #P "\n\t" "vpermilps $0x88, %%xmm" #P ", %%xmm" #Q "\n\t" "vpermilps $0xdd, %%xmm" #P ", %%xmm" #P "\n\t"  "vaddps %%xmm" #Q ", %%xmm" #P ", %%xmm" #P "\n\t" "vmovlps %%xmm" #P ", (%[" #OUT "])\n\t"
#define AP_LD(SOFF)  "vmovups " #SOFF "(%[px0]), %%ymm8\n\t" "vmovups " #SOFF "(%[px2]), %%ymm9\n\t"  "vmovups 1024+" #SOFF "(%[px0]), %%ymm10\n\t" "vmovups 1024+" #SOFF "(%[px2]), %%ymm11\n\t"
#define AP_STA(DOFF, XA)  "vmovaps %%ymm8, " #DOFF "(%[d])\n\t" "vmovaps %%ymm10, 32+" #DOFF "(%[d])\n\t" "vmovaps %%ymm9, 64+" #DOFF "(%[d])\n\t" "vmovaps %%ymm11, 96+" #DOFF "(%[d])\n\t"  "vshufps $0x88, %%ymm11, %%ymm9, %%ymm12\n\t" "vshufps $0xdd, %%ymm11, %%ymm9, %%ymm13\n\t" "vfmadd231ps %%ymm13, %%ymm12, %%ymm" #XA "\n\t"
#define AP_STB(DOFF, XB)  "vmovaps %%ymm8, " #DOFF "(%[s])\n\t" "vmovaps %%ymm10, 32+" #DOFF "(%[s])\n\t" "vmovaps %%ymm9, 64+" #DOFF "(%[s])\n\t" "vmovaps %%ymm11, 96+" #DOFF "(%[s])\n\t"  "vshufps $0x88, %%ymm11, %%ymm9, %%ymm12\n\t" "vshufps $0xdd, %%ymm11, %%ymm9, %%ymm13\n\t" "vfmadd231ps %%ymm13, %%ymm12, %%ymm" #XB "\n\t"
#define AP1_STEP(SOFF, DOFF, XA, XB) AP_LD(SOFF) AP_STA(DOFF, XA)  "vsubps " #SOFF "(%[py0]), %%ymm8, %%ymm8\n\t" "vsubps " #SOFF "(%[py2]), %%ymm9, %%ymm9\n\t"  "vsubps 1024+" #SOFF "(%[py0]), %%ymm10, %%ymm10\n\t" "vsubps 1024+" #SOFF "(%[py2]), %%ymm11, %%ymm11\n\t" AP_STB(DOFF, XB)
#define AP2_STEP(SOFF, DOFF, XA, XB) AP_LD(SOFF)  "vsubps " #DOFF "(%[s]), %%ymm8, %%ymm8\n\t" "vsubps 32+" #DOFF "(%[s]), %%ymm10, %%ymm10\n\t" "vsubps 64+" #DOFF "(%[s]), %%ymm9, %%ymm9\n\t" "vsubps 96+" #DOFF "(%[s]), %%ymm11, %%ymm11\n\t" AP_STB(DOFF, XB)  "vaddps " #DOFF "(%[d]), %%ymm8, %%ymm8\n\t" "vaddps 32+" #DOFF "(%[d]), %%ymm10, %%ymm10\n\t" "vaddps 64+" #DOFF "(%[d]), %%ymm9, %%ymm9\n\t" "vaddps 96+" #DOFF "(%[d]), %%ymm11, %%ymm11\n\t" AP_STA(DOFF, XA)
#define DEF_AP(NAME, STEP)  static __attribute__((noinline, aligned(32))) void NAME(const float * restrict x, const float * restrict y) {  const float *px2 = x, *px0 = px2 + 64, *py2 = y, *py0 = py2 + 64;  float *d = SCR256.s.a12pack, *s = A_str2, *pxi = xi, *px12 = SCR256.s.x12; unsigned long rcnt = H / 2;  __asm__ __volatile__(".p2align 4\n\t" "1:\n\t"  "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"  STEP(0, 0, 0, 2) STEP(32, 128, 1, 3) STEP(64, 256, 0, 2) STEP(96, 384, 1, 3)  STEP(128, 512, 0, 2) STEP(160, 640, 1, 3) STEP(192, 768, 0, 2) STEP(224, 896, 1, 3)  XI_RED2(px12, 0, 1) XI_RED2(pxi, 2, 3)  "addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t" "addq $2048, %[py0]\n\t" "addq $2048, %[py2]\n\t"  "addq $1024, %[s]\n\t" "addq $1024, %[d]\n\t" "addq $8, %[pxi]\n\t" "addq $8, %[px12]\n\t" "decq %[rcnt]\n\t" "jnz 1b\n\t"  : [px0]"+&r"(px0), [px2]"+&r"(px2), [py0]"+&r"(py0), [py2]"+&r"(py2), [s]"+&r"(s), [d]"+&r"(d), [pxi]"+&r"(pxi), [px12]"+&r"(px12), [rcnt]"+&r"(rcnt)  : : "ymm0","ymm1","ymm2","ymm3","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");  }
DEF_AP(prep_ap1, AP1_STEP)
DEF_AP(prep_ap2, AP2_STEP)
/* T4 = B21 - T2 while the packed B21 is still in L1 */
static __attribute__((noinline, aligned(32))) void prep_t4(const float * restrict b, float * restrict y, float * restrict bias, float * restrict sq) {
V e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0, g0 = e0, g1 = e0, g2 = e0, g3 = e0; const V w0 = _mm256_load_ps(g_w[0]), w1 = _mm256_load_ps(g_w[1]), w2 = _mm256_load_ps(g_w[2]);
for (int k = 0; k < H * 32; k += 128) {
/* two vectors of the unpaired rows, two of the paired; named sums: in an array GCC leaves them in memory */
#define T4_(E, G, o, p) { V u = _mm256_sub_ps(_mm256_load_ps(b + k + o), _mm256_load_ps(y + k + o)), w = _mm256_sub_ps(_mm256_load_ps(b + k + o + 64), _mm256_load_ps(y + k + o + 64)); _mm256_store_ps(y + k + o, u); _mm256_store_ps(y + k + o + 64, w); u = _mm256_fmadd_ps(w, w0, u); \
V x = _mm256_sub_ps(_mm256_load_ps(b + k + p), _mm256_load_ps(y + k + p)), z = _mm256_sub_ps(_mm256_load_ps(b + k + p + 8), _mm256_load_ps(y + k + p + 8)); _mm256_store_ps(y + k + p, x); _mm256_store_ps(y + k + p + 8, z); E = _mm256_fnmadd_ps(x, z, E); \
u = _mm256_fmadd_ps(x, w1, u); u = _mm256_fmadd_ps(z, w2, u); G = _mm256_fmadd_ps(u, u, G); }
T4_(e0, g0, 0, 32) T4_(e1, g1, 8, 48) T4_(e2, g2, 16, 96) T4_(e3, g3, 24, 112)
}
_mm256_store_ps(bias, e0); _mm256_store_ps(bias + 8, e1); _mm256_store_ps(bias + 16, e2); _mm256_store_ps(bias + 24, e3); _mm256_store_ps(sq, g0); _mm256_store_ps(sq + 8, g1); _mm256_store_ps(sq + 16, g2); _mm256_store_ps(sq + 24, g3);
}
/* ---- Fused row-pair 0 B packing + computation + direct register epilogue ---- */
#define FK_LD_RAW(O, X, D, R) "vmovups " #O "(%[" #X "]), %%ymm" #R "\n\t"
#define FK_LD_ODD(O, X, D, R) "vmovups " #O "(%[" #X "],%[step]), %%ymm" #R "\n\t"
#define FK_ST(D, R) "vmovaps %%ymm" #R ", " #D "(%[d])\n\t"
#define FK_COPY(O, X, D, R) FK_LD_RAW(O, X, D, R) FK_ST(D, R)
#define FK_COPY1(O, X, D, R) FK_LD_ODD(O, X, D, R) FK_ST(D, R)
#define FK_XMO(O, X, D, R) FK_LD_RAW(O, X, D, R) "vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n\t" FK_ST(D, R)
#define FK_XMO1(O, X, D, R) FK_LD_ODD(O, X, D, R) "vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n\t" FK_ST(D, R)
#define FK_EPI_STC(R, O)  "vmovups %%ymm" #R ", " #O "(%[c])\n\t"
#define FK_EPI_ADDC(R, O) "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n\t"
#define FK_EPI_STD(R, O)  "vmovups %%ymm" #R ", " #O "(%[cout])\n\t"
#define FK_EPI_NTD(R, O)  "vmovntps %%ymm" #R ", " #O "(%[cout])\n\t"
#define FK_SCR(E) E(0,0) E(1,32) E(2,64) E(3,96) E(4,128) E(5,160) E(6,192) E(7,224)
#define FK_DST(E) E(0,0) E(1,32) E(2,64) E(3,96) E(4,1024) E(5,1056) E(6,1088) E(7,1120)
/* Two lanes at a time: U2 from memory, then U3, U4 and C22 = U3 + P5. */
#define FK_P6_DUO(R, O, D, S, P, F, ST)  "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n\t"  "vmovaps " #O "+136704(%[c]), %%ymm15\n\t"  "vaddps " #P "(%[c]), %%ymm" #S ", %%ymm" #S "\n\t"  "vmovaps " #P "+136704(%[c]), %%ymm13\n\t"  "vaddps " #O "+68352(%[c]), %%ymm" #R ", %%ymm14\n\t"  "vaddps " #P "+68352(%[c]), %%ymm" #S ", %%ymm12\n\t"  "vaddps %%ymm" #R ", %%ymm15, %%ymm" #R "\n\t"  "vaddps %%ymm" #S ", %%ymm13, %%ymm" #S "\n\t"  "vaddps %%ymm14, %%ymm15, %%ymm15\n\t"  "vaddps %%ymm12, %%ymm13, %%ymm13\n\t"  "vmovaps %%ymm14, " #O "+68352(%[c])\n\t"  "vmovaps %%ymm12, " #P "+68352(%[c])\n\t"  ST " %%ymm15, " #D "(%[cout])\n\t"  ST " %%ymm13, " #F "(%[cout])\n\t"  "vmovaps %%ymm" #R ", " #O "+136704(%[c])\n\t"  "vmovaps %%ymm" #S ", " #P "+136704(%[c])\n\t"
#define FK_EPI_P6(ST) FK_P6_DUO(0, 0, 0, 1, 32, 32, ST) FK_P6_DUO(4, 128, 1024, 5, 160, 1056, ST) FK_P6_DUO(2, 64, 64, 3, 96, 96, ST) FK_P6_DUO(6, 192, 1088, 7, 224, 1120, ST)
#define FK_STEP(SHIFT, EV, OD)  "prefetcht0 3072(%[xs])\n\t" "prefetcht0 3136(%[xs])\n\t" "prefetcht0 4096(%[xs])\n\t" "prefetcht0 4160(%[xs])\n\t" "prefetcht0 3072(%[xp])\n\t" "prefetcht0 3136(%[xp])\n\t" "prefetcht0 4096(%[xp])\n\t" "prefetcht0 4160(%[xp])\n\t"  "vbroadcastss " #SHIFT "+64(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+96(%[ap]), %%ymm13\n\t"  EV(0, xs, 128, 14) EV(32, xs, 192, 15)  "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t"  EV(64, xs, 384, 14) EV(96, xs, 448, 15)  "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t"  "vbroadcastss " #SHIFT "+68(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+100(%[ap]), %%ymm13\n\t"  OD(0, xs, 160, 14) OD(32, xs, 224, 15)  "vfnmadd231ps 128(%[d]), %%ymm14, %%ymm8\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"  "vfnmadd231ps 192(%[d]), %%ymm15, %%ymm9\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t"  OD(64, xs, 416, 14) OD(96, xs, 480, 15)  "vfnmadd231ps 384(%[d]), %%ymm14, %%ymm10\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"  "vfnmadd231ps 448(%[d]), %%ymm15, %%ymm11\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t"  "vbroadcastss 0(%[ap]), %%ymm12\n\t" "vbroadcastss 32(%[ap]), %%ymm13\n\t"  EV(0, xp, 0, 14) EV(32, xp, 32, 15)  "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t"  EV(64, xp, 64, 14) EV(96, xp, 96, 15)  "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t"  "vbroadcastss 4(%[ap]), %%ymm12\n\t" "vbroadcastss 36(%[ap]), %%ymm13\n\t"  OD(0, xp, 256, 14) OD(32, xp, 288, 15)  "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t"  OD(64, xp, 320, 14) OD(96, xp, 352, 15)  "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t"  "addq $512, %[d]\n\t"
#define DEF_FK_FIRST(NAME, EV, OD, EPI)  static __attribute__((noinline, aligned(32))) void NAME(  const float *src, float *dst, float *bias, float *c_scr, float *c_out, const float *ap) {  const float *xs = src, *xp = src + 64 * 256;  float *d = dst;  unsigned long gc = 16;  __asm__ __volatile__(  "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t"  "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"  "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" "vxorps %%xmm5, %%xmm5, %%xmm5\n\t"  "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" "vxorps %%xmm7, %%xmm7, %%xmm7\n\t"  "vxorps %%xmm8, %%xmm8, %%xmm8\n\t" "vxorps %%xmm9, %%xmm9, %%xmm9\n\t"  "vxorps %%xmm10, %%xmm10, %%xmm10\n\t" "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"  ".p2align 5\n\t" "1:\n\t"  FK_STEP(0, EV, OD)  "addq $2048, %[xp]\n\t" "addq $2048, %[xs]\n\t" "addq $8, %[ap]\n\t"  FK_STEP(0, EV, OD)  "addq $2048, %[xp]\n\t" "addq $2048, %[xs]\n\t"  "addq $8, %[ap]\n\t" "decl %k[gc]\n\t" "jz 3f\n\t"  "testb $1, %b[gc]\n\t" "jnz 1b\n\t"  "addq $96, %[ap]\n\t" "jmp 1b\n\t"  "3:\n\t"  "vmovaps %%ymm8, 0(%[bias])\n\t" "vmovaps %%ymm9, 32(%[bias])\n\t"  "vmovaps %%ymm10, 64(%[bias])\n\t" "vmovaps %%ymm11, 96(%[bias])\n\t"  EPI  : [xp]"+&r"(xp), [xs]"+&r"(xs), [ap]"+&r"(ap), [d]"+&r"(d), [gc]"+&r"(gc)  : [c]"r"(c_scr), [cout]"r"(c_out), [bias]"r"(bias), [step]"r"((ptrdiff_t)1024)  : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");  }
DEF_FK_FIRST(first_copy_store,  FK_COPY, FK_COPY1, FK_SCR(FK_EPI_STC))
DEF_FK_FIRST(first_copy_acc,    FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_STD))
DEF_FK_FIRST(first_copy_acc_nt, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_NTD))
DEF_FK_FIRST(first_xmo_p6,      FK_XMO,  FK_XMO1,  FK_EPI_P6("vmovups"))
DEF_FK_FIRST(first_xmo_p6_nt,   FK_XMO,  FK_XMO1,  FK_EPI_P6("vmovntps"))
/* T3 = B22 - B12 -> Bp (ne_buf), T1 = B12 - B11(Y) -> Y (ny) */
#define T31_STEP(C, E, F)  "vmovups " #C "*32(%[xp]), %%ymm0\n\t"  "vmovups 1024+" #C "*32(%[xp]), %%ymm1\n\t"  "vmovups " #C "*32(%[xb22]), %%ymm2\n\t"  "vmovups 1024+" #C "*32(%[xb22]), %%ymm3\n\t"  "vsubps %%ymm0, %%ymm2, %%ymm2\n\t"  "vsubps %%ymm1, %%ymm3, %%ymm3\n\t"  "vsubps " #C "*32(%[y]), %%ymm0, %%ymm0\n\t"  "vsubps 256+" #C "*32(%[y]), %%ymm1, %%ymm1\n\t"  "vmovaps %%ymm2, " #C "*32(%[d])\n\t"  "vmovaps %%ymm3, 256+" #C "*32(%[d])\n\t"  "vmovaps %%ymm0, " #C "*32(%[y])\n\t"  "vmovaps %%ymm1, 256+" #C "*32(%[y])\n\t"  "vmovups " #C "*32(%[xs]), %%ymm0\n\t"  "vmovups 1024+" #C "*32(%[xs]), %%ymm1\n\t"  "vmovups " #C "*32(%[xs22]), %%ymm2\n\t"  "vmovups 1024+" #C "*32(%[xs22]), %%ymm3\n\t"  "vsubps %%ymm0, %%ymm2, %%ymm2\n\t"  "vsubps %%ymm1, %%ymm3, %%ymm3\n\t"  "vsubps 128+" #C "*64+" #C "/2*128(%[y]), %%ymm0, %%ymm0\n\t"  "vsubps 160+" #C "*64+" #C "/2*128(%[y]), %%ymm1, %%ymm1\n\t"  "vmovaps %%ymm2, 128+" #C "*64+" #C "/2*128(%[d])\n\t"  "vmovaps %%ymm3, 160+" #C "*64+" #C "/2*128(%[d])\n\t"  "vmovaps %%ymm0, 128+" #C "*64+" #C "/2*128(%[y])\n\t"  "vmovaps %%ymm1, 160+" #C "*64+" #C "/2*128(%[y])\n\t"  "vfnmadd231ps %%ymm3, %%ymm2, %%ymm" #E "\n\t"  "vfnmadd231ps %%ymm1, %%ymm0, %%ymm" #F "\n\t"
static __attribute__((noinline, aligned(32))) void prep_b_t31(
const float * restrict x, float * restrict y, float * restrict bias) {
const float *xs = x, *xs22 = xs + H * 256;
const float *xp = x + 64 * 256, *xb22 = xp + H * 256;
float *d = Bp;
unsigned long gc = 16;
__asm__ __volatile__(
"vxorps %%xmm8, %%xmm8, %%xmm8\n\t" "vxorps %%xmm9, %%xmm9, %%xmm9\n\t"
"vxorps %%xmm10, %%xmm10, %%xmm10\n\t" "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"
"vxorps %%xmm12, %%xmm12, %%xmm12\n\t" "vxorps %%xmm13, %%xmm13, %%xmm13\n\t"
"vxorps %%xmm14, %%xmm14, %%xmm14\n\t" "vxorps %%xmm15, %%xmm15, %%xmm15\n\t"
".p2align 4\n\t"
"1:\n\t"
T31_STEP(0,  8, 12)
T31_STEP(1,  9, 13)
T31_STEP(2, 10, 14)
T31_STEP(3, 11, 15)
"addq $512, %[d]\n\t" "addq $512, %[y]\n\t"
"addq $2048, %[xp]\n\t" "addq $2048, %[xb22]\n\t"
"addq $2048, %[xs]\n\t" "addq $2048, %[xs22]\n\t"
T31_STEP(0,  8, 12)
T31_STEP(1,  9, 13)
T31_STEP(2, 10, 14)
T31_STEP(3, 11, 15)
"addq $512, %[d]\n\t" "addq $512, %[y]\n\t"
"addq $2048, %[xp]\n\t" "addq $2048, %[xb22]\n\t"
"addq $2048, %[xs]\n\t" "addq $2048, %[xs22]\n\t"
"decl %k[gc]\n\t" "jnz 1b\n\t"
"vmovaps %%ymm8, 0(%[ne])\n\t" "vmovaps %%ymm9, 32(%[ne])\n\t"
"vmovaps %%ymm10, 64(%[ne])\n\t" "vmovaps %%ymm11, 96(%[ne])\n\t"
"vmovaps %%ymm12, 0(%[yb])\n\t" "vmovaps %%ymm13, 32(%[yb])\n\t"
"vmovaps %%ymm14, 64(%[yb])\n\t" "vmovaps %%ymm15, 96(%[yb])\n\t"
: [xp]"+&r"(xp), [xb22]"+&r"(xb22), [xs]"+&r"(xs), [xs22]"+&r"(xs22),
[d]"+&r"(d), [y]"+&r"(y), [gc]"+&r"(gc)
: [ne]"r"(ne_buf), [yb]"r"(bias)
: "ymm0","ymm1","ymm2","ymm3","ymm8","ymm9","ymm10","ymm11",
"ymm12","ymm13","ymm14","ymm15","cc","memory"
);
}
#define B21_STEP(SHIFT)  "vbroadcastss " #SHIFT "+64(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+96(%[ap]), %%ymm13\n\t"  "vmovups 0(%[xs]), %%ymm8\n\t" "vmovups 32(%[xs]), %%ymm9\n\t"  "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"  "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"  "vmovaps %%ymm8, 0(%[d1])\n\t" "vmovaps %%ymm9, 64(%[d1])\n\t"  "vsubps 0(%[y1]), %%ymm8, %%ymm10\n\t" "vsubps 64(%[y1]), %%ymm9, %%ymm11\n\t"  "vmovaps %%ymm10, 0(%[y1])\n\t" "vmovaps %%ymm11, 64(%[y1])\n\t"  "vbroadcastss " #SHIFT "+68(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+100(%[ap]), %%ymm13\n\t"  "vmovups 1024(%[xs]), %%ymm14\n\t" "vmovups 1056(%[xs]), %%ymm15\n\t"  "vfnmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" "vfnmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm2\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm3\n\t"  "vmovaps %%ymm14, 32(%[d1])\n\t" "vmovaps %%ymm15, 96(%[d1])\n\t"  "vsubps 32(%[y1]), %%ymm14, %%ymm14\n\t" "vsubps 96(%[y1]), %%ymm15, %%ymm15\n\t"  "vfnmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t" "vfnmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"  "vmovaps %%ymm14, 32(%[y1])\n\t" "vmovaps %%ymm15, 96(%[y1])\n\t"  "vbroadcastss 0(%[ap]), %%ymm12\n\t" "vbroadcastss 32(%[ap]), %%ymm13\n\t"  "vmovups 0(%[xp]), %%ymm14\n\t" "vmovups 32(%[xp]), %%ymm15\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm2\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm3\n\t"  "vmovaps %%ymm14, 0(%[d0])\n\t" "vmovaps %%ymm15, 32(%[d0])\n\t"  "vsubps 0(%[y0]), %%ymm14, %%ymm14\n\t" "vsubps 32(%[y0]), %%ymm15, %%ymm15\n\t"  "vmovaps %%ymm14, 0(%[y0])\n\t" "vmovaps %%ymm15, 32(%[y0])\n\t"  "vbroadcastss 4(%[ap]), %%ymm12\n\t" "vbroadcastss 36(%[ap]), %%ymm13\n\t"  "vmovups 1024(%[xp]), %%ymm14\n\t" "vmovups 1056(%[xp]), %%ymm15\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm2\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm3\n\t"  "vmovaps %%ymm14, 256(%[d0])\n\t" "vmovaps %%ymm15, 288(%[d0])\n\t"  "vsubps 256(%[y0]), %%ymm14, %%ymm14\n\t" "vsubps 288(%[y0]), %%ymm15, %%ymm15\n\t"  "vmovaps %%ymm14, 256(%[y0])\n\t" "vmovaps %%ymm15, 288(%[y0])\n\t"  "addq $512, %[d0]\n\t" "addq $512, %[y0]\n\t"  "addq $512, %[d1]\n\t" "addq $512, %[y1]\n\t"
#define DEF_FIRST_B21(NAME, ST)  static __attribute__((noinline, hot, aligned(32))) void NAME(  const float * restrict src, float * restrict y, float * restrict bias, float * restrict c_scr, float * restrict c_out) {  for (int col = 0; col < 32; col += 16) {  const float *xs = src + col, *xp = xs + 64 * 256, *ap = SCR256.s.a12pack;  float *d0 = Bp + col, *y0 = y + col;  float *d1 = Bp + 32 + 4 * col, *y1 = y + 32 + 4 * col;  float *cs = c_scr + col, *co = c_out + col;  unsigned long gc = 16;  __asm__ __volatile__(  "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t"  "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"  "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" "vxorps %%xmm5, %%xmm5, %%xmm5\n\t"  "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" "vxorps %%xmm7, %%xmm7, %%xmm7\n\t"  ".p2align 5\n\t" "1:\n\t"  B21_STEP(0)  "addq $2048, %[xp]\n\t" "addq $2048, %[xs]\n\t" "addq $8, %[ap]\n\t"  B21_STEP(0)  "addq $2048, %[xp]\n\t" "addq $2048, %[xs]\n\t"  "addq $8, %[ap]\n\t" "decl %k[gc]\n\t" "jz 2f\n\t"  "testb $1, %b[gc]\n\t" "jnz 1b\n\t"  "addq $96, %[ap]\n\t" "jmp 1b\n\t" "2:\n\t"  "vmovaps %%ymm4, 0(%[e])\n\t" "vmovaps %%ymm5, 32(%[e])\n\t"  "vmovaps %%ymm6, 0(%[f])\n\t" "vmovaps %%ymm7, 32(%[f])\n\t"  "vaddps 0(%[cs]), %%ymm0, %%ymm0\n\t" "vaddps 32(%[cs]), %%ymm1, %%ymm1\n\t"  "vaddps 128(%[cs]), %%ymm2, %%ymm2\n\t" "vaddps 160(%[cs]), %%ymm3, %%ymm3\n\t"  ST " %%ymm0, 0(%[co])\n\t" ST " %%ymm1, 32(%[co])\n\t"  ST " %%ymm2, 1024(%[co])\n\t" ST " %%ymm3, 1056(%[co])\n\t"  : [xp]"+&r"(xp), [xs]"+&r"(xs), [ap]"+&r"(ap),  [d0]"+&r"(d0), [y0]"+&r"(y0), [d1]"+&r"(d1), [y1]"+&r"(y1), [gc]"+&r"(gc)  : [cs]"r"(cs), [co]"r"(co), [e]"r"(ne_buf + col), [f]"r"(bias + col)  : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");  }  }
DEF_FIRST_B21(first_b21_acc,    "vmovups")
DEF_FIRST_B21(first_b21_acc_nt, "vmovntps")
/* 2x32 tiles of tcb_dna #27957 (MIT): the last group of a tile is merged with the change to the next tile.
 * Here the accumulating loops write to the caller's C. */
#define W(d,o) MV " %ymm" #d "," #o "(%r10)\n"
#define V(d,o) MV " %ymm" #d "," #o "(%r11)\n"
#define L(d,o) "vmovaps " #o "(%rdi),%ymm" #d "\n"
#define N(d,o) "vmovaps " #o "(%rsi),%ymm" #d "\n"
#define G(d,o) "vmovaps " #o "(%r10),%ymm" #d "\n"
#define K(d,o) "vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define X(d,o) "vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define A(d,a,b) "vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define U(d,a,b) "vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define F(d,a,b) "vfmadd231ps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define P(d,o) "vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Q(d,o) "vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define S(d,o) "vmovaps %ymm" #d "," #o "(%rdx)\n"
#define T(d,o) "vmovaps %ymm" #d "," #o "(%r10)\n"
#define A3(d,a,b) "{vex3} vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Kd(d,o) "{disp32} vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define L3(d,o) "{vex3} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Lb(d,o) "{vex3} {disp32} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Ld(d,o) "{disp32} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Nb(d,o) "{vex3} {disp32} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Nd(d,o) "{disp32} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define P3(d,o) "{vex3} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Pb(d,o) "{vex3} {disp32} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Pd(d,o) "{disp32} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define S3(d,o) "{vex3} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Sb(d,o) "{vex3} {disp32} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Sd(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Td(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%r10)\n"
#define U3(d,a,b) "{vex3} vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Xd(d,o) "{disp32} vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define N3(d,o) "{vex3} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Qd(d,o) "{disp32} vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define Gs(V,W,Y) \
L(4,V-192)L3(5,V-160)A(6,3,5)A3(7,2,4)F(8,7,6)A3(5,0,5)Ld(6,V-128)L(7,V-96)A(4,1,4)F(12,4,5)A(4,2,6)A3(5,3,7)F(9,4,5)L(4,V-256)K(5,W+32)A3(6,1,6) \
A(7,0,7)F(13,6,7)Kd(6,W+0)F(10,6,4)F(14,5,4)L(4,V-224)F(11,6,4)F(15,5,4)L3(4,V-320)F(12,5,4)F(8,6,4)L(4,V-288)F(13,5,4)F(9,6,4)L(4,V+64)L3(5,V+96) \
A(6,0,5)A(5,3,5)A(7,1,4)A3(4,2,4)F(14,7,6)L(6,V+128)A3(1,1,6)L(7,V+160)A3(0,0,7)A(3,3,7)Ld(7,V-32)A3(2,2,6)Kd(6,W+4)F(10,4,5)F(15,1,0)F(11,2,3) \
Ld(3,V+32)Ld(1,V-64)K(0,Y+96)Kd(4,W+36)Lb(5,V+0)F(8,6,1)F(12,4,1)F(9,6,7)F(13,4,7)F(10,6,5)K(1,Y+100)K(2,Y+68)F(14,4,5)F(11,6,3)F(15,4,3)Kd(3,Y+64)
#define Ga(V,W,Y)  L3(4,V-192)L3(5,V-160)A(6,1,4)A(7,0,5)A(5,2,5)A(4,3,4)F(12,6,5)F(8,4,7)L(4,V-128)Lb(5,V-96)A3(6,0,5)A3(7,3,4)F(9,7,6)K(6,W+0)K(7,W+32)A3(5,2,5)  A(4,1,4)F(13,4,5)L(4,V-256)F(14,7,4)F(10,6,4)L3(4,V-224)F(15,7,4)F(11,6,4)L3(4,V-288)L(5,V-320)F(8,6,5)F(12,7,5)F(13,7,4)F(9,6,4)Lb(4,V+96)A3(5,2,4)  A3(4,0,4)L(6,V+64)A(7,3,6)A(6,1,6)F(10,7,4)F(14,6,5)L3(4,V+160)L(5,V+128)A3(3,3,5)A(0,0,4)K(6,W+36)Lb(7,V-64)A3(2,2,4)A(1,1,5)F(11,3,0)F(15,1,2)  Lb(1,V-32)K(3,W+4)K(0,Y+64)L(4,V+32)F(9,3,1)F(8,3,7)F(12,6,7)F(13,6,1)K(1,Y+100)K(2,Y+96)Ld(5,V+0)F(10,3,5)F(14,6,5)F(11,3,4)F(15,6,4)K(3,Y+68)
#define Gz(V,W,Y) \
L3(4,V-192)L3(5,V-160)A3(6,3,4)A(4,0,4)A(7,1,5)A(5,2,5)F(12,4,7)Lb(4,V-128)Lb(7,V-96)F(8,6,5)A(5,3,4)A(6,2,7)F(9,5,6)A3(4,0,4)K(6,W+0)K(5,W+32) \
A3(7,1,7)F(13,4,7)L(4,V-256)F(14,5,4)F(10,6,4)L(4,V-224)F(11,6,4)F(15,5,4)L3(7,V-320)L(4,V-288)F(12,5,7)F(8,6,7)F(13,5,4)F(9,6,4)L(5,V+64)L(4,V+96) \
A3(6,1,4)A(4,2,4)A(7,0,5)A(5,3,5)F(14,7,6)F(10,5,4)L(7,V+128)L(5,V+160)A(4,0,7)A3(2,2,5)A(1,1,5)L3(5,V-64)K(0,Y+100)A3(3,3,7)F(15,4,1)F(11,3,2) \
L(2,V-32)L3(3,V+0)K(1,Y+96)K(4,W+36)Kd(6,W+4)F(12,4,5)F(8,6,5)F(9,6,2)F(13,4,2)F(14,4,3)F(10,6,3)L(2,V+32)F(15,4,2)F(11,6,2)K(3,Y+68)K(2,Y+64)
__asm__(".text\n"
".p2align 7\np128_store:\n""add $320,%rdi\n""mov 8(%rsp),%r10\n""mov 16(%rsp),%r11\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)
U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill 60,1,0xcc\n""1:\n"
"movl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 5,1,0x90\n""3:\n"
L(4,1344)L(5,1376)A(7,1,4)A(6,0,5)A3(4,2,4)A3(5,3,5)F(12,7,6)F(8,4,5)L(4,1408)A3(5,1,4)A3(7,2,4)L3(6,1440)A3(4,0,6)F(13,5,4)K(4,24)A3(5,3,6)F(9,7,5)
L(6,1312)L(5,1280)Kd(7,56)F(15,7,6)F(11,4,6)F(14,7,5)F(10,4,5)L(6,1216)"prefetcht1 (%r10)\n"F(8,4,6)L(5,1248)F(12,7,6)F(13,7,5)L(6,1600)F(9,4,5)
L(4,1632)"prefetcht0 320(%rdx)\n"A3(7,0,4)A(5,3,4)A3(4,2,6)A(6,1,6)F(10,4,5)L3(4,1696)F(14,6,7)A3(6,3,4)"prefetcht1 (%r10,%r11)\n"L3(3,1664)A3(0,0,4)
Kd(7,60)"prefetcht0 384(%rdx)\n"A3(4,2,3)Kd(2,28)F(11,4,6)L(5,1568)F(11,2,5)F(15,7,5)L3(6,1536)L3(4,1472)F(14,7,6)A3(5,1,3)L3(1,1504)X(3,8)F(8,2,4)
S(14,192)F(9,2,1)Sb(11,96)F(12,7,4)N(4,0)F(10,2,6)Sd(8,0)Nb(2,32)U(8,4,3)X(6,12)"lea (%r10,%r11,2),%r10\n"F(13,7,1)S3(9,32)Nd(1,64)U3(9,2,3)U3(14,1,6)
S(10,64)S(12,128)N(7,96)F(15,5,0)S(13,160)U3(13,2,6)U(10,1,3)S(15,224)U(15,7,6)U3(11,7,3)U3(12,4,6)
"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n"
"decl %r9d\njne 1b\nret\n"
);
#define ACC_CODE ".p2align 7\n" NM ":\n""add $320,%rdi\n""push %rbx\n""push %rbp\n""mov 24(%rsp),%rbx\n""mov 32(%rsp),%rbp\n""mov 40(%rsp),%r10\n"X(0,0)X(1,4)N(4,0)U(8,4,0)  U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill 31,1,0xcc\n""1:\n"  "movl $8,%eax\n"K(0,64)K(1,100)K(2,96)K(3,68)"2:\n"  Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 12,1,0x90\n""3:\n"  L3(4,1344)L3(5,1376)A3(6,1,4)A3(7,3,4)A(4,2,5)F(12,6,4)L3(4,1408)L3(6,1440)"prefetchw 256(%rdx)\n"A(5,0,5)"prefetchw 384(%rdx)\n"F(8,7,5)A(5,1,4)A3(7,2,6)  A3(4,3,4)F(13,5,7)L(5,1312)Pb(8,0)A(7,0,6)Kd(6,24)F(9,4,7)L(4,1280)F(11,6,5)F(10,6,4)Kd(7,56)F(14,7,4)"prefetcht1 (%rbx)\n"L3(4,1248)F(15,7,5)L(5,1216)  F(9,6,4)F(8,6,5)L(6,1632)F(12,7,5)A(5,0,6)A3(6,2,6)F(13,7,4)L3(4,1600)"prefetchw 320(%rdx)\n"A(7,3,4)F(10,7,5)A3(5,1,4)F(14,5,6)L(7,1664)L3(4,1696)A(5,1,7)  A3(6,3,7)L(1,1504)P3(12,128)A(3,2,4)P(13,160)"prefetcht1 (%rbx,%rbp)\n"K(7,60)A3(2,0,4)L(0,1472)F(12,7,0)Kd(4,28)F(8,4,0)L3(0,1568)P(14,192)F(15,5,3)X(3,12)  F(11,4,0)Nb(5,32)P(10,64)W(8,0)Pd(9,32)F(9,4,1)F(13,7,1)W(9,32)N(1,0)W(12,1024)F(15,7,0)F(11,6,2)Nd(0,64)L(2,1536)"lea (%rbx,%rbp,2),%rbx\n"Xd(6,8)W(13,1056)  "prefetchw 448(%rdx)\n"U(8,1,6)U(9,5,6)F(10,4,2)F(14,7,2)U3(13,5,3)W(14,1088)W(10,64)U(10,0,6)P(15,224)U(12,1,3)N(4,96)U3(14,0,3)P3(11,96)W(15,1120)W(11,96)  U3(11,4,6)U(15,4,3)"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""add $2048,%r10\n""decl %r9d\njne 1b\npop %rbp\npop %rbx\nret\n"
#define MV "vmovups"
#define NM "p128_acc"
__asm__(".text\n" ACC_CODE);
#undef MV
#undef NM
#define MV "vmovntps"
#define NM "p128_acc_nt"
__asm__(".text\n" ACC_CODE);
#undef MV
#undef NM
#define P6_CODE ".p2align 7\n" NM ":\n""add $320,%rdi\n""push %rbx\n""push %rbp\n""mov 24(%rsp),%rbx\n""mov 32(%rsp),%rbp\n""mov 40(%rsp),%r11\n"X(0,0)X(1,4)N(4,0)U(8,4,0)  U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)"lea 68352(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill 60,1,0xcc\n""1:\n"  "movl $8,%eax\n"K(0,100)K(1,96)K(2,64)K(3,68)"2:\n"  Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 2,1,0x90\n""3:\n"  L3(4,1344)A(5,3,4)L3(6,1376)A3(7,1,6)A3(6,2,6)A(4,0,4)F(8,5,6)F(12,4,7)L(6,1408)L3(5,1440)A(7,3,6)A(4,0,6)A(6,2,5)F(9,7,6)A(5,1,5)L3(6,1280)Kd(7,24)  F(13,4,5)F(10,7,6)K(5,56)L3(4,1216)F(8,7,4)F(12,5,4)F(14,5,6)L3(6,1312)F(15,5,6)F(11,7,6)L(4,1248)F(13,5,4)"prefetcht0 256(%rdx)\n"L3(6,1632)F(9,7,4)  A3(5,2,6)L3(4,1600)A3(7,3,4)A(6,1,6)F(10,7,5)A(5,0,4)F(14,5,6)L3(7,1696)K(4,60)A3(6,2,7)K(5,28)"prefetcht1 (%rbx)\n"A(2,1,7)"prefetcht0 68672(%r10)\n"  L3(1,1664)A(3,3,1)F(11,3,6)L3(6,1472)L3(3,1536)F(8,5,6)L(7,1504)A3(0,0,1)F(13,4,7)"prefetcht0 68800(%r10)\n"Pd(8,0)F(9,5,7)F(12,4,6)F(14,4,3)  L3(1,1568)F(15,0,2)"prefetcht0 68608(%r10)\n"G(2,68512)G(6,68384)G(0,68352)A(7,0,8)Qd(8,0)F(10,5,3)"prefetcht1 (%rbx,%rbp)\n"Pb(9,32)P(12,128)  F(11,5,1)G(3,68480)A(5,0,8)Td(8,0)A(0,3,12)Q(12,128)V(5,0)"prefetcht0 68736(%r10)\n"A(5,6,9)Q(9,32)T(12,128)A(6,6,9)V(6,32)P(13,160)P(11,96)A(6,3,12)  A(3,2,13)F(15,4,1)T(0,68480)G(0,68416)T(7,68352)P(10,64)A(1,0,10)G(4,68448)"prefetchw 64(%rdx)\n""prefetcht0 320(%rdx)\n"Q(10,64)A(7,0,10)P(15,224)  T(1,68416)T(5,68384)V(6,1024)A(0,4,11)G(6,68544)T(9,32)Q(13,160)A(1,2,13)Nb(2,32)T(13,160)"prefetcht0 576(%r10)\n"Q(11,96)A(5,4,11)V(1,1056)V(7,64)  T(3,68512)Xd(4,12)"lea (%rbx,%rbp,2),%rbx\n"P3(14,192)T(0,68448)G(1,68576)A(3,6,14)A(7,1,15)N3(0,0)V(5,96)Q(15,224)U3(13,2,4)U(12,0,4)T(15,224)X(5,8)  T(7,68576)Q(14,192)"prefetcht0 320(%r10)\n"A(1,1,15)Td(11,96)U3(8,0,5)T(14,192)T(10,64)N(7,96)U(11,7,5)V(1,1120)Nd(1,64)A(0,6,14)U3(9,2,5)T(3,68544)  U(10,1,5)U3(14,1,4)V(0,1088)U3(15,7,4)"add $-14336,%rdi\n"  "add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""add $256,%r10\n""add $2048,%r11\n""decl %r9d\njne 1b\npop %rbp\npop %rbx\nret\n"
#define MV "vmovups"
#define NM "p128_p6"
__asm__(".text\n" P6_CODE);
#undef MV
#undef NM
#define MV "vmovntps"
#define NM "p128_p6_nt"
__asm__(".text\n" P6_CODE);
#undef N
#undef K
#undef A
#undef P
#undef P3
#undef U3
void p128_storea(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long) __asm__("p128_store");
#define p128_store(B,N,C,NX,LD,I,P) p128_storea(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0)
void p128_acca(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_acc");
#define p128_acc(B,N,C,D,NX,LD,I,P) p128_acca(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_acc_nta(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_acc_nt");
#define p128_acc_nt(B,N,C,D,NX,LD,I,P) p128_acc_nta(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_p6a(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_p6");
#define p128_p6(B,N,C,D,NX,LD,I,P) p128_p6a(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_p6_nta(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_p6_nt");
#define p128_p6_nt(B,N,C,D,NX,LD,I,P) p128_p6_nta(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
#define FINISH(...) do {  if (nt) p128_acc_nt(__VA_ARGS__); else p128_acc(__VA_ARGS__);  } while (0)
static __attribute__((noinline, noclone, aligned(64), optimize("O2"))) int kl_outer(
const float * restrict A, const float * restrict B, float * restrict C, const int even) { /* even: comes from kl_even. 0: C is not right, take the slow path */
const int h = H * 256;
__m256i ra = _mm256_setzero_si256(), rb = ra; /* largest |row sum of A|, |column sum of B| */
#define KL_MX(m, p) m = MAX_(m, ABS_(_mm256_load_ps(p)));
#define KL_COL(p) { KL_MX(rb, p) KL_MX(rb, (p) + 8) KL_MX(rb, (p) + 16) KL_MX(rb, (p) + 24) }
#define KL_ROW(p) for (int i = 0; i < H; i += 16) { KL_MX(ra, (p) + i) KL_MX(ra, (p) + i + 8) }
float *t11 = SCR256.s.tmp, *t21 = t11 + RT / 4, *t22 = t21 + RT / 4;
const int nt = !even && ((uintptr_t)C & 63) == 0; /* kl_even reads C again */
    /* pair 1. P1 = A11 * B11 -> t11, then T1 = B12 - B11 (Y) and T3 = B22 - B12 (Bp) from the panel in L1, P7 = (A11 - A21) * T3 -> t21 */
prep_ap1(A, A + h);
if (!even && !g_front(A, B)) return 0;
for (int j = 96; j >= 0; j -= 32) {
float *y = Y[j / 32], *n = ny[j / 32];
first_copy_store(B + j, y, n, t11 + CP(j / 32), NULL, SCR256.s.a12pack);
p128_store(y, n, t11 + CP(j / 32), B + H + j, 256, 1, 1);
KL_COL(n)
prep_b_t31(B + H + j, y, n);
p128_store(Bp, ne_buf, t21 + CP(j / 32), j ? B + j - 32 : A + h + H, 256, 0, 0);
KL_COL(ne_buf) KL_COL(n)
}
KL_ROW(xi) KL_ROW(SCR256.s.x12)
    /* pair 2. P5 = (A21 + A22) * T1 -> t22, then T2 = B22 - T1 in the same panel, P6 = S2 * T2 -> t21 (U3), t22 (U4), C22 = U3 + P5 */
prep_ap2(A + h + H, A);
for (int j = 96; j >= 0; j -= 32) {
float *y = Y[j / 32], *n = ny[j / 32];
p128_store(y, n, t22 + CP(j / 32), B + h + H + j, 256, 0, 1);
if (nt) {
first_xmo_p6_nt(B + h + H + j, y, n, t11 + CP(j / 32), C + h + H + j, A_str2);
p128_p6_nt(y, n, t11 + CP(j / 32), C + h + H + j, j ? Y[j / 32 - 1] : A + H, j ? 32 : 256, 1, 0);
} else {
first_xmo_p6(B + h + H + j, y, n, t11 + CP(j / 32), C + h + H + j, A_str2);
p128_p6(y, n, t11 + CP(j / 32), C + h + H + j, j ? Y[j / 32 - 1] : A + H, j ? 32 : 256, 1, 0);
}
KL_COL(n)
}
KL_ROW(xi) KL_ROW(SCR256.s.x12)
    /* P3 = S4 * B22 -> C12 = U4 + P3, saves A12 into a12pack */
pack_s4_a12(A + H);
if (!even && !g_flat(g_q, H / 2 * 8, 51)) { _mm_sfence(); return 0; } /* no lane over 10 times the mean of the 512 */
for (int j = 0; j < H; j += 32) {
if (nt) first_copy_acc_nt(B + h + H + j, Bp, ne_buf, t22 + CP(j / 32), C + H + j, A_str2);
else first_copy_acc(B + h + H + j, Bp, ne_buf, t22 + CP(j / 32), C + H + j, A_str2);
FINISH(Bp, ne_buf, t22 + CP(j / 32), C + H + j, j < 96 ? B + h + H + j + 32 : B + h, 256, 1, 0);
KL_COL(ne_buf)
}
KL_ROW(xi) KL_ROW(SCR256.s.x12)
    /* pair 3. P2 = A12 * B21 -> C11 = P1 + P2, then T4 = B21 - T2 from the panel in L1, P4 = A22 * T4 -> C21 = U3 + P4 */
prep_a_copy(A + h + H);
for (int j = 0; j < H; j += 32) {
float *y = Y[j / 32], *n = ny[j / 32];
if (nt) first_copy_acc_nt(B + h + j, Bp, ne_buf, t11 + CP(j / 32), C + j, SCR256.s.a12pack);
else first_copy_acc(B + h + j, Bp, ne_buf, t11 + CP(j / 32), C + j, SCR256.s.a12pack);
FINISH(Bp, ne_buf, t11 + CP(j / 32), C + j, y, 32, 1, 1);
KL_COL(ne_buf)
prep_t4(Bp, y, n, g_q + j);
FINISH(y, n, t21 + CP(j / 32), C + h + j, j < 96 ? B + h + j + 32 : NULL, j < 96 ? 256 : 0, 0, 0);
KL_COL(n)
}
KL_ROW(xi)
_mm_sfence();
const unsigned m = g_top(MAX_(ra, rb)); return m < 250u << 23 && g_f(m) <= 330 * g_m && (even || g_flat(g_q, H, 21)); /* 6 times the mean of the 128 */
}
#define ATT __attribute__
#define CF const float
#define UN unsigned
#define LDN 256
static ATT((noinline)) void kl_plain(CF *A, CF *B, float *C, int M, int N, int K);
/* rows of A and columns of B divided by their largest elements, less their means: a_ik = f_i (x_ik + u_i), b_kj = g_j (y_kj + v_j), so c_ij = f_i g_j (sum of x y + u_i sum of y + v_j (sum of x + K u_i)). Balancing: Higham;
 * first used here by isultanov (#29169, MIT). Not finite, near the ends of the range, or large sums again: classic product */
static ATT((noinline)) void kl_even(CF *A, CF *B, float *C) { enum { N = LDN };
static float X[N * N] BUF, Z[N * N] BUF, f[N], g[N] BUF, h[N] BUF, v[N] BUF, y[N] BUF, u[N], x[N]; static __m256i m[N / 8]; int k = 1, l = 1; /* l: factors of B so ordinary that f g fits a float */
#define INV_(m, f, r) memcpy(&f, &m, 4); k &= m < 240u << 23 && (!m || m > 27u << 23); r = m ? 1 / f : 0;
memset(m, 0, sizeof m); memset(v, 0, sizeof v); memset(y, 0, sizeof y);
for (int i = 0; i < N; ++i) for (int j = 0; j < N; j += 8) { const V b = _mm256_loadu_ps(B + i * N + j); m[j / 8] = MAX_(m[j / 8], ABS_(b)); _mm256_store_ps(v + j, _mm256_add_ps(_mm256_load_ps(v + j), b)); }
for (int j = 0; j < N; ++j) { const UN w = ((UN *)m)[j]; INV_(w, g[j], h[j]) l &= !w || (w > 44u << 23 && w < 210u << 23); v[j] = v[j] * h[j] * (1.f / N); }
for (int i = 0; k && i < N; ++i) { CF *a = A + i * N; float *o = X + i * N, e; __m256i q = _mm256_setzero_si256(); V s = _mm256_setzero_ps(), z = s;
for (int j = 0; j < N; j += 8) { const V t = _mm256_loadu_ps(a + j); q = MAX_(q, ABS_(t)); s = _mm256_add_ps(s, t); }
const UN w = g_top(q); INV_(w, f[i], e) float t[8], p = 0; _mm256_storeu_ps(t, s); for (int j = 0; j < 8; ++j) p += t[j] * e; p /= N; u[i] = p;
for (int j = 0; j < N; j += 8) { const V t = _mm256_fmsub_ps(_mm256_loadu_ps(a + j), _mm256_set1_ps(e), _mm256_set1_ps(p)); _mm256_store_ps(o + j, t); z = _mm256_add_ps(z, t); }
_mm256_storeu_ps(t, z); for (int j = 0; j < 8; ++j) e = j ? e + t[j] : t[j]; x[i] = e + N * p; }
for (int i = 0; k && i < N; ++i) for (int j = 0; j < N; j += 8) { const V t = _mm256_fmsub_ps(_mm256_loadu_ps(B + i * N + j), _mm256_load_ps(h + j), _mm256_load_ps(v + j)); _mm256_store_ps(Z + i * N + j, t); _mm256_store_ps(y + j, _mm256_add_ps(_mm256_load_ps(y + j), t)); }
g_m = 1; if (k && kl_outer(X, Z, C, 1)) { for (int i = 0; i < N; ++i) { float *c = C + i * N; CF s = u[i], z = x[i], w = f[i]; const double e = w; if (l && w < 1e9f && w > 1e-9f) for (int j = 0; j < N; ++j) c[j] = (c[j] + s * y[j] + z * v[j]) * w * g[j]; else for (int j = 0; j < N; ++j) c[j] = (c[j] + s * y[j] + z * v[j]) * (e * g[j]); } return; }
kl_plain(A, B, C, N, N, N);
}
#endif
/* classic blocked product: packed, 6 x 16 registers, no Strassen, no pairs; runs of 32 steps in float, their sums in double, so that equal terms do not round the same way 1000 times. Any M, N, K; last resort and fallback */
static ATT((noinline)) void kl_plain(CF *A, CF *B, float *C, int M, int N, int K) {
enum { Q = 2048, W = 256 }; static float p[Q * W] BUF, a[6 * Q] BUF, s[96] BUF; double t[96];
if (M > 0 && N > 0) memset(C, 0, (size_t)M * N * 4);
for (int c = 0; c < N; c += W) for (int k = 0; k < K; k += Q) { const int n = K - k < Q ? K - k : Q, w = N - c < W ? N - c : W;
for (int q = 0; q < n; ++q) { CF *b = B + (size_t)(k + q) * N + c; for (int j = 0; j < w; j += 16) { float *o = p + j * Q + q * 16; if (j + 16 <= w) memcpy(o, b + j, 64); else for (int x = 0; x < 16; ++x) o[x] = j + x < w ? b[j + x] : 0; } }
for (int i = 0; i < M; i += 6) { const int m = M - i < 6 ? M - i : 6; for (int r = 0; r < 6; ++r) for (int q = 0; q < n; ++q) a[q * 6 + r] = r < m ? A[(size_t)(i + r) * K + k + q] : 0;
for (int j = 0; j < w; j += 16) { CF *b = p + j * Q, *e = a; memset(t, 0, sizeof t);
for (int q = 0; q < n;) { const int z = q + 32 < n ? q + 32 : n;
#define R6_ R_(0) R_(1) R_(2) R_(3) R_(4) R_(5)
#define R_(r) __m256 u##r = _mm256_setzero_ps(), v##r = u##r;
R6_
#undef R_
#define R_(r) { const __m256 z = _mm256_broadcast_ss(e + r); u##r = _mm256_fmadd_ps(z, x, u##r); v##r = _mm256_fmadd_ps(z, y, v##r); }
for (; q < z; ++q, b += 16, e += 6) { const __m256 x = _mm256_load_ps(b), y = _mm256_load_ps(b + 8); R6_ }
#undef R_
#define R_(r) _mm256_store_ps(s + 16 * r, u##r); _mm256_store_ps(s + 16 * r + 8, v##r);
R6_
for (int x = 0; x < 96; ++x) t[x] += s[x]; }
for (int r = 0; r < m; ++r) { float *d = C + (size_t)(i + r) * N + c + j; for (int x = 0; x < 16 && j + x < w; ++x) d[x] += t[r * 16 + x]; } } } }
}
__attribute__((hot, aligned(64))) void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 256) | (N ^ 256) | (K ^ 256)) == 0, 1)) { if (__builtin_expect(!kl_outer(A, B, C, 0), 0)) kl_even(A, B, C); return; }
#endif
    kl_plain(A, B, C, M, N, K);
}
