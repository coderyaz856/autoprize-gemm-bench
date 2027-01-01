/* AutoPrize N = 8 by coderyaz856 (MIT). This is entry #29674 by tcb_dna with two changes: other shapes than 8 x 8 x 8 are summed in FP64, and the hot code starts 1344 bytes into its page, picked from 64 places timed on Zen 3.
 * Arithmetic, order of operations, registers and guard are that entry's; results are bit-identical. Its notes and credits follow. */
/* SPDX-License-Identifier: MIT
 * tcb_dna. Derived from or crediting these autoprize entries: Alerdd #29390; apullin #5223 #7373; faddat #5459;
 * Pistacho369 #24589 #24694; saatvik-viniak #3997 #4666 #5062 #25486; SohaibAli9 #26156; tcb_dna #4287 #4711 #25538;
 * Tidepool #27100; tugay #3810. Also credited: OpenAI Codex.
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize contributors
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
__asm__(".pushsection .text\n.p2align 12\n.skip 1344,0xcc\n.popsection\n");
#include <stddef.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__ELF__)
static __attribute__((used,noinline,cold)) void plain_gemm(
    const float *restrict a, const float *restrict b, float *restrict c,
    int M, int N, int K)
{
    /* any other shape: plain sums in FP64, 64 columns at a time */
    if (M <= 0 || N <= 0) return;
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; j += 64) {
        const int w = N - j < 64 ? N - j : 64; double t[64] = {0};
        for (int p = 0; p < K; ++p) { const double x = a[(size_t)i * K + p]; const float *q = b + (size_t)p * N + j; for (int l = 0; l < w; ++l) t[l] += x * q[l]; }
        for (int l = 0; l < w; ++l) c[(size_t)i * N + j + l] = (float)t[l];
    }
}
__asm__(
    ".text\n"
    ".p2align 6\n"
    ".space 63,0x90\n"
    ".globl kl8\n"
    ".hidden kl8\n"
    ".type kl8, @function\n"
    "kl8:\n"
    "cmpl $8, %ecx\n"
    "jne plain_gemm\n"
    "cmpl $8, %r8d\n"
    "jne plain_gemm\n"
    "cmpl $8, %r9d\n"
    "jne plain_gemm\n"
    "vmovups 128(%rsi), %ymm0\n"
    "vmovups 160(%rsi), %ymm1\n"
    "vmovups 224(%rsi), %ymm2\n"
    "vpblendw $51, %ymm1, %ymm0, %ymm3\n"
    "vmovups 192(%rsi), %ymm4\n"
    "vblendps $170, %ymm1, %ymm0, %ymm0\n"
    "vshufps $177, %ymm3, %ymm3, %ymm1\n"
    "vblendps $85, %ymm2, %ymm4, %ymm3\n"
    "vmovshdup 0(%rsi), %ymm5\n"
    "vblendps $170, %ymm2, %ymm4, %ymm2\n"
    "vpshufd $177, %ymm3, %ymm3\n"
    "vmovups 0(%rsi), %ymm4\n"
    "vmovups 32(%rsi), %ymm6\n"
    "vblendps $170, %ymm6, %ymm4, %ymm4\n"
    "vmovsldup 32(%rsi), %ymm6\n"
    "vpblendw $204, %ymm6, %ymm5, %ymm5\n"
    "vbroadcastsd 16(%rdi), %ymm6\n"
    "vmulps %ymm0, %ymm6, %ymm15\n"
    "vbroadcastsd 152(%rdi), %ymm7\n"
    "vmulps %ymm1, %ymm6, %ymm14\n"
    "vbroadcastsd 240(%rdi), %ymm6\n"
    "vmulps %ymm2, %ymm7, %ymm13\n"
    "vmulps %ymm3, %ymm7, %ymm12\n"
    "vbroadcastsd 0(%rdi), %ymm7\n"
    "vmulps %ymm6, %ymm0, %ymm11\n"
    "vfmadd231ps %ymm5, %ymm7, %ymm14\n"
    "vmulps %ymm6, %ymm1, %ymm10\n"
    "{disp32} vbroadcastsd 56(%rdi), %ymm6\n"
    "vbroadcastsd 144(%rdi), %ymm8\n"
    "vmulps %ymm3, %ymm6, %ymm9\n"
    "vfmadd231ps %ymm4, %ymm7, %ymm15\n"
    "vfmadd231ps %ymm0, %ymm8, %ymm13\n"
    "vfmadd231ps %ymm1, %ymm8, %ymm12\n"
    "vmulps %ymm2, %ymm6, %ymm8\n"
    "{disp32} vbroadcastsd 24(%rdi), %ymm6\n"
    "vfmadd231ps %ymm3, %ymm6, %ymm14\n"
    "vbroadcastsd 248(%rdi), %ymm7\n"
    "vfmadd231ps %ymm3, %ymm7, %ymm10\n"
    "vfmadd231ps %ymm2, %ymm6, %ymm15\n"
    "vbroadcastsd 48(%rdi), %ymm6\n"
    "vfmadd231ps %ymm2, %ymm7, %ymm11\n"
    "vbroadcastsd 224(%rdi), %ymm7\n"
    "vfmadd231ps %ymm1, %ymm6, %ymm9\n"
    "vfmadd231ps %ymm0, %ymm6, %ymm8\n"
    "vbroadcastsd 128(%rdi), %ymm6\n"
    "vfmadd231ps %ymm4, %ymm6, %ymm13\n"
    "vfmadd231ps %ymm5, %ymm6, %ymm12\n"
    "vfmadd231ps %ymm5, %ymm7, %ymm10\n"
    "vbroadcastsd 32(%rdi), %ymm6\n"
    "vfmadd231ps %ymm5, %ymm6, %ymm9\n"
    "vfmadd231ps %ymm4, %ymm6, %ymm8\n"
    "{disp32} vmovups 64(%rsi), %ymm6\n"
    "vfmadd231ps %ymm4, %ymm7, %ymm11\n"
    "{disp32} vblendps $170, 96(%rsi), %ymm6, %ymm6\n"
    "vpermilps $177, %ymm12, %ymm7\n"
    "vaddps %ymm7, %ymm13, %ymm13\n"
    "vmovsldup 96(%rsi), %ymm7\n"
    "{disp32} vmovshdup 64(%rsi), %ymm12\n"
    "vpblendw $204, %ymm7, %ymm12, %ymm7\n"
    "vbroadcastsd 8(%rdi), %ymm12\n"
    "vfmadd231ps %ymm12, %ymm7, %ymm14\n"
    "vfmadd231ps %ymm12, %ymm6, %ymm15\n"
    "vpermilps $177, %ymm14, %ymm12\n"
    "vaddps %ymm12, %ymm15, %ymm12\n"
    "vbroadcastss 140(%rdi), %ymm14\n"
    "vbroadcastsd 232(%rdi), %ymm15\n"
    "vmovups %ymm12, 0(%rdx)\n"
    "vfmadd231ps %ymm6, %ymm15, %ymm11\n"
    "vfmadd231ps %ymm7, %ymm15, %ymm10\n"
    "vbroadcastsd 80(%rdi), %ymm12\n"
    "vpermilps $177, %ymm10, %ymm10\n"
    "vaddps %ymm10, %ymm11, %ymm10\n"
    "vmovups %ymm10, 224(%rdx)\n"
    "vbroadcastsd 40(%rdi), %ymm10\n"
    "vfmadd231ps %ymm10, %ymm7, %ymm9\n"
    "vfmadd231ps %ymm10, %ymm6, %ymm8\n"
    "vshufps $177, %ymm9, %ymm9, %ymm9\n"
    "vaddps %ymm8, %ymm9, %ymm8\n"
    "vbroadcastss 136(%rdi), %ymm9\n"
    "vmovups %ymm8, 32(%rdx)\n"
    "vfmadd231ps 96(%rsi), %ymm14, %ymm13\n"
    "vbroadcastsd 208(%rdi), %ymm8\n"
    "{disp32} vfmadd231ps 64(%rsi), %ymm9, %ymm13\n"
    "vmulps %ymm0, %ymm8, %ymm15\n"
    "{disp32} vbroadcastsd 112(%rdi), %ymm9\n"
    "vbroadcastsd 176(%rdi), %ymm10\n"
    "vbroadcastsd 64(%rdi), %ymm11\n"
    "vmulps %ymm0, %ymm12, %ymm14\n"
    "vmulps %ymm1, %ymm8, %ymm8\n"
    "vmovups %ymm13, 128(%rdx)\n"
    "vmulps %ymm1, %ymm12, %ymm13\n"
    "vmulps %ymm1, %ymm9, %ymm12\n"
    "vmulps %ymm0, %ymm9, %ymm9\n"
    "vmulps %ymm0, %ymm10, %ymm0\n"
    "vmulps %ymm1, %ymm10, %ymm10\n"
    "vbroadcastsd 104(%rdi), %ymm1\n"
    "vfmadd231ps %ymm5, %ymm11, %ymm13\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm12\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm9\n"
    "vfmadd231ps %ymm4, %ymm11, %ymm14\n"
    "vbroadcastsd 216(%rdi), %ymm1\n"
    "vfmadd231ps %ymm3, %ymm1, %ymm8\n"
    "vfmadd231ps %ymm2, %ymm1, %ymm15\n"
    "vbroadcastsd 72(%rdi), %ymm1\n"
    "vbroadcastsd 168(%rdi), %ymm11\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm14\n"
    "vfmadd231ps %ymm6, %ymm11, %ymm0\n"
    "vfmadd231ps %ymm7, %ymm11, %ymm10\n"
    "vbroadcastsd 120(%rdi), %ymm11\n"
    "vfmadd231ps %ymm2, %ymm11, %ymm9\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm13\n"
    "vbroadcastsd 200(%rdi), %ymm1\n"
    "vfmadd231ps %ymm3, %ymm11, %ymm12\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm8\n"
    "vbroadcastsd 160(%rdi), %ymm7\n"
    "vfmadd231ps %ymm5, %ymm7, %ymm10\n"
    "vfmadd231ps %ymm4, %ymm7, %ymm0\n"
    "vbroadcastsd 88(%rdi), %ymm7\n"
    "vfmadd231ps %ymm3, %ymm7, %ymm13\n"
    "vbroadcastsd 192(%rdi), %ymm11\n"
    "vfmadd231ps %ymm4, %ymm11, %ymm15\n"
    "vfmadd231ps %ymm5, %ymm11, %ymm8\n"
    "{disp32} vbroadcastsd 96(%rdi), %ymm11\n"
    "vfmadd231ps %ymm2, %ymm7, %ymm14\n"
    "vfmadd231ps %ymm5, %ymm11, %ymm12\n"
    "vfmadd231ps %ymm4, %ymm11, %ymm9\n"
    "vshufps $177, %ymm8, %ymm8, %ymm4\n"
    "vbroadcastsd 184(%rdi), %ymm5\n"
    "vfmadd231ps %ymm3, %ymm5, %ymm10\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm15\n"
    "vpshufd $177, %ymm13, %ymm1\n"
    "vaddps %ymm1, %ymm14, %ymm1\n"
    "vshufps $177, %ymm10, %ymm10, %ymm3\n"
    "vmovups %ymm1, 64(%rdx)\n"
    "vfmadd231ps %ymm2, %ymm5, %ymm0\n"
    "vaddps %ymm4, %ymm15, %ymm1\n"
    "vshufps $177, %ymm12, %ymm12, %ymm2\n"
    "vaddps %ymm3, %ymm0, %ymm0\n"
    "vaddps %ymm2, %ymm9, %ymm2\n"
    "vmovups %ymm1, 192(%rdx)\n"
    "vmovups %ymm0, 160(%rdx)\n"
    "vmovups %ymm2, 96(%rdx)\n"
    "ret\n"
    ".size kl8, .-kl8\n"
);

void kl8(const float*, const float*, float*, int, int, int);
/* Overflow guard (coderyaz856, December 28, 2026). An intermediate value that leaves FP32's range raises the IEEE 754
 * overflow flag, and an infinity meeting another raises the invalid flag. Both are sticky bits in MXCSR, so reading MXCSR
 * before and after the fast path shows whether either happened, with no pass over the data. If one did, the product is
 * computed again in FP64 (og_safe64): every product of two FP32 numbers is exact there and no finite FP32 input can
 * overflow (|a b| <= 2^256), so only the last rounding to FP32 remains, and an exact result beyond FP32's range becomes an
 * infinity of its sign. Flags set before the call are cleared for the check and put back afterwards. */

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

void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
{
    const unsigned f0 = og_get();
    if (__builtin_expect(f0 & 9u, 0)) og_set(f0 & ~9u);
    kl8(A, B, C, M, N, K);
    if (__builtin_expect(og_get() & 9u, 0)) { og_set(f0 & ~9u); og_safe64(A, B, C, M, N, K); }
    if (__builtin_expect(f0 & 9u, 0)) og_set(og_get() | (f0 & 9u));
}
#else
void challenge_gemm(
    const float *restrict a, const float *restrict b, float *restrict c,
    int m, int n, int k)
{
    for (int i = 0; i < m; ++i) {
        float *out = c + (size_t)i * n;
        for (int j = 0; j < n; ++j) out[j] = 0;
        for (int p = 0; p < k; ++p) {
            float x = a[(size_t)i*k+p];
            for (int j = 0; j < n; ++j) out[j] += x * b[(size_t)p*n+j];
        }
    }
}
#endif
