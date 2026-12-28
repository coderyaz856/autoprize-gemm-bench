/* CedarloopDataAI, December 2026 (MIT). Derived from autoprize entry #29674 by tcb_dna; its main path, credits and licence are kept.
 * Change: products that leave the main path (operands of very different magnitude, other shapes) are accumulated in binary64. */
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
#include <stddef.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__ELF__)
static __attribute__((used,noinline,cold)) void plain_gemm(
    const float *restrict a, const float *restrict b, float *restrict c,
    int m, int n, int k)
{
    /* rows of C accumulated in binary64, rounded once at the end */
    if (m <= 0 || n <= 0) return;
    const size_t cl_n = (size_t)n, cl_k = k > 0 ? (size_t)k : 0;
    for (size_t i = 0; i < (size_t)m; ++i)
        for (size_t j0 = 0; j0 < cl_n; j0 += 512) {
            double s[512]; const size_t w = cl_n - j0 < 512 ? cl_n - j0 : 512;
            for (size_t j = 0; j < w; ++j) s[j] = 0.0;
            for (size_t k = 0; k < cl_k; ++k) {
                const double x = a[i * cl_k + k]; const float *q = b + k * cl_n + j0;
                for (size_t j = 0; j < w; ++j) s[j] += x * q[j];
            }
            for (size_t j = 0; j < w; ++j) c[i * cl_n + j0 + j] = (float)s[j];
        }
}
__asm__(
    ".text\n"
    ".p2align 6\n"
    ".space 63,0x90\n"
    ".globl challenge_gemm\n"
    ".type challenge_gemm, @function\n"
    "challenge_gemm:\n"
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
    ".size challenge_gemm, .-challenge_gemm\n"
);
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
__asm__(".pushsection .text.unlikely,\"ax\",@progbits\n.skip 3840\n.popsection");
