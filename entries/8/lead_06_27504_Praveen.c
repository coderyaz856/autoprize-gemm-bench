/* n8_lex_fpblend: built on #27479 Lexovian / #26156 SohaibAli9 (MIT); replace vpblendd with FP-domain vblendps keeping .space 56 */
/* WERR Zen 3 Milan N=8 v54d (Bank-2 WAW-break + FP-domain vpermilps epilogue on SohaibAli9 #26156 contigbank, MIT) by Lexovian.
 * Built on #26156 SohaibAli9, #25538 tcb_dna, #24694/#24589 Pistacho369, #7373/#5223 apullin,
 * #3810 tugay, #3997/#4666/#5062 saatvik-viniak, #4287/#4711 tcb_dna, #5459 faddat (all MIT).
 */
/* MIT License
 *
 * Copyright (c) 2026 AutoPrize contributors
 * Copyright (c) 2026 SohaibAli9, tcb_dna, Pistacho369, apullin, tugay, saatvik-viniak, and faddat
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

/* SPDX-License-Identifier: MIT
 * Pure FP-domain contiguous-bank Rias 8x8 SGEMM for Zen 3 (AVX2+FMA).
 * Built on the packed-column 8x8 framework of tcb_dna #25538, Pistacho369 #24694/#24589,
 * apullin #7373/#5223, tugay #3810, saatvik-viniak #3997/#4666/#5062, tcb_dna #4287/#4711,
 * and faddat #5459 (all MIT).
 *
 * Architectural changes by SohaibAli9 (2026-12-23):
 * 1. Preserved multi-pipe Zen shuffle/blend port balance (vpblendw/vpblendd/vblendps + vpshufd/vshufps/vpermilps)
 *    while reorganizing all A/C memory accesses into contiguous upper/lower row halves.
 * 2. Reorganized bank execution into contiguous upper/lower row halves: Bank 1 computes
 *    rows 0, 1, 2, 3 (with row 3 early-finished in natural column order and stored 0, 1, 2, 3)
 *    and Bank 2 computes rows 4, 5, 6, 7 (stored sequentially 4, 5, 6, 7), improving sequential
 *    L1 access on A and C while preserving 64B op-cache entry alignment.
 * 3. Hardened non-positive dimension guards in the general FP32 fallback path. */
#include <stddef.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__ELF__)
static __attribute__((used,noinline,cold)) void plain_gemm_n8(
    const float *restrict a, const float *restrict b, float *restrict c,
    int m, int n, int k)
{
    if (m <= 0 || n <= 0) return;
    for (int i = 0; i < m; ++i) {
        float *out = c + (size_t)i * n;
        for (int j = 0; j < n; ++j) out[j] = 0.0f;
        for (int p = 0; p < k; ++p) {
            float x = a[(size_t)i * k + p];
            for (int j = 0; j < n; ++j) out[j] += x * b[(size_t)p * n + j];
        }
    }
}

__asm__(
    ".text\n"
    ".p2align 6\n"
    ".space 56,0x90\n"
    ".globl challenge_gemm\n"
    ".type challenge_gemm, @function\n"
    "challenge_gemm:\n"
    "cmpl $8, %ecx\n"
    "jne plain_gemm_n8\n"
    "cmpl $8, %r8d\n"
    "jne plain_gemm_n8\n"
    "cmpl $8, %r9d\n"
    "jne plain_gemm_n8\n"
    /* Pure FP-domain B-pair packing for pairs (2,3)->(ymm0,ymm1), (4,5)->(ymm2,ymm3), (6,7)->(ymm4,ymm5) */
    "vmovups 96(%rsi), %ymm0\n"
    "vmovups 64(%rsi), %ymm1\n"
    "vmovups 160(%rsi), %ymm2\n"
    "vpblendw $51, %ymm0, %ymm1, %ymm3\n"
    "vmovups 128(%rsi), %ymm4\n"
    "vpblendw $204, %ymm0, %ymm1, %ymm0\n"
    "vpshufd $177, %ymm3, %ymm1\n"
    "vblendps $85, %ymm2, %ymm4, %ymm3\n"
    "vmovshdup 192(%rsi), %ymm5\n"
    "vblendps $170, %ymm2, %ymm4, %ymm2\n"
    "vpermilps $177, %ymm3, %ymm3\n"
    "vmovups 192(%rsi), %ymm4\n"
    "vmovups 224(%rsi), %ymm6\n"
    "vblendps $85, %ymm4, %ymm6, %ymm4\n"
    "vmovsldup 224(%rsi), %ymm6\n"
    "vblendps $170, %ymm6, %ymm5, %ymm5\n"
    /* Bank 1: contiguous rows 0 (ymm15,14), 1 (ymm11,10), 2 (ymm8,9), 3 (ymm13,12; early finish) */
    "vbroadcastsd 8(%rdi), %ymm6\n"
    "vmulps %ymm0, %ymm6, %ymm15\n"
    "vbroadcastsd 112(%rdi), %ymm7\n"
    "vmulps %ymm1, %ymm6, %ymm14\n"
    "vbroadcastsd 40(%rdi), %ymm6\n"
    "vmulps %ymm2, %ymm7, %ymm13\n"
    "vmulps %ymm3, %ymm7, %ymm12\n"
    "vbroadcastsd 24(%rdi), %ymm7\n"
    "vmulps %ymm6, %ymm0, %ymm11\n"
    "vfmadd231ps %ymm5, %ymm7, %ymm14\n"
    "vmulps %ymm6, %ymm1, %ymm10\n"
    "vbroadcastsd 72(%rdi), %ymm6\n"
    "vbroadcastsd 104(%rdi), %ymm8\n"
    "vmulps %ymm6, %ymm1, %ymm9\n"
    "vfmadd231ps %ymm4, %ymm7, %ymm15\n"
    "vfmadd231ps %ymm0, %ymm8, %ymm13\n"
    "vfmadd231ps %ymm1, %ymm8, %ymm12\n"
    "vmulps %ymm6, %ymm0, %ymm8\n"
    "vbroadcastsd 16(%rdi), %ymm6\n"
    "vfmadd231ps %ymm3, %ymm6, %ymm14\n"
    "vbroadcastsd 48(%rdi), %ymm7\n"
    "vfmadd231ps %ymm3, %ymm7, %ymm10\n"
    "vfmadd231ps %ymm2, %ymm6, %ymm15\n"
    "vbroadcastsd 80(%rdi), %ymm6\n"
    "vfmadd231ps %ymm2, %ymm7, %ymm11\n"
    "vbroadcastsd 56(%rdi), %ymm7\n"
    "vfmadd231ps %ymm3, %ymm6, %ymm9\n"
    "vfmadd231ps %ymm2, %ymm6, %ymm8\n"
    "vbroadcastsd 120(%rdi), %ymm6\n"
    "vfmadd231ps %ymm4, %ymm6, %ymm13\n"
    "vfmadd231ps %ymm5, %ymm6, %ymm12\n"
    "vfmadd231ps %ymm5, %ymm7, %ymm10\n"
    "vbroadcastsd 88(%rdi), %ymm6\n"
    "vfmadd231ps %ymm4, %ymm6, %ymm8\n"
    "vfmadd231ps %ymm5, %ymm6, %ymm9\n"
    "{disp32} vmovups 0(%rsi), %ymm6\n"
    "vfmadd231ps %ymm4, %ymm7, %ymm11\n"
    /* Pack B pair (0,1) -> (ymm6,ymm7) in pure FP domain; early-fold row 3 (ymm13,ymm12) */
    "vblendps $170, 32(%rsi), %ymm6, %ymm6\n"
    "vpshufd $177, %ymm12, %ymm7\n"
    "vaddps %ymm7, %ymm13, %ymm13\n"
    "vmovsldup 32(%rsi), %ymm7\n"
    "vmovshdup 0(%rsi), %ymm12\n"
    "vblendps $170, %ymm7, %ymm12, %ymm7\n"
    /* Finish & store Bank 1 rows 0, 1, 2, 3 in sequential order */
    "vbroadcastsd 0(%rdi), %ymm12\n"
    "vfmadd231ps %ymm12, %ymm7, %ymm14\n"
    "vfmadd231ps %ymm12, %ymm6, %ymm15\n"
    "vpermilps $177, %ymm14, %ymm12\n"
    "vaddps %ymm12, %ymm15, %ymm12\n"
    "vbroadcastss 100(%rdi), %ymm14\n"
    "{disp32} vbroadcastsd 32(%rdi), %ymm15\n"
    "vmovups %ymm12, 0(%rdx)\n"
    "vfmadd231ps %ymm7, %ymm15, %ymm10\n"
    "vfmadd231ps %ymm6, %ymm15, %ymm11\n"
    "vbroadcastsd 136(%rdi), %ymm12\n"
    "vshufps $177, %ymm10, %ymm10, %ymm10\n"
    "vaddps %ymm10, %ymm11, %ymm10\n"
    "vmovups %ymm10, 32(%rdx)\n"
    "vbroadcastsd 64(%rdi), %ymm10\n"
    "vfmadd231ps %ymm10, %ymm6, %ymm8\n"
    "vfmadd231ps %ymm10, %ymm7, %ymm9\n"
    "vshufps $177, %ymm9, %ymm9, %ymm9\n"
    "vaddps %ymm8, %ymm9, %ymm8\n"
    "vbroadcastss 96(%rdi), %ymm9\n"
    "vmovups %ymm8, 64(%rdx)\n"
    "{disp32} vfmadd231ps 32(%rsi), %ymm14, %ymm13\n"
    "vbroadcastsd 168(%rdi), %ymm8\n"
    "vfmadd231ps 0(%rsi), %ymm9, %ymm13\n"
    /* Bank 2: contiguous rows 4 (ymm14,13), 5 (ymm15,8), 6 (ymm0,9), 7 (ymm10,12) */
    "vbroadcastsd 200(%rdi), %ymm9\n"
    "vbroadcastsd 232(%rdi), %ymm10\n"
    "vmulps %ymm0, %ymm8, %ymm15\n"
    "vbroadcastsd 144(%rdi), %ymm11\n"
    "vmulps %ymm0, %ymm12, %ymm14\n"
    "vmulps %ymm1, %ymm8, %ymm8\n"
    "vmovups %ymm13, 96(%rdx)\n"
    "vmulps %ymm1, %ymm12, %ymm13\n"
    "vmulps %ymm1, %ymm10, %ymm12\n"
    "vmulps %ymm0, %ymm10, %ymm10\n"
    "vmulps %ymm0, %ymm9, %ymm0\n"
    "vmulps %ymm1, %ymm9, %ymm9\n"
    "vbroadcastsd 224(%rdi), %ymm1\n"
    "vfmadd231ps %ymm2, %ymm11, %ymm14\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm12\n"
    "vfmadd231ps %ymm3, %ymm11, %ymm13\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm10\n"
    "vbroadcastsd 160(%rdi), %ymm1\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm8\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm15\n"
    "vbroadcastsd 128(%rdi), %ymm1\n"
    "vbroadcastsd 216(%rdi), %ymm11\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm14\n"
    "vfmadd231ps %ymm4, %ymm11, %ymm0\n"
    "vfmadd231ps %ymm5, %ymm11, %ymm9\n"
    "vbroadcastsd 240(%rdi), %ymm11\n"
    "vfmadd231ps %ymm2, %ymm11, %ymm10\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm13\n"
    "vbroadcastsd 176(%rdi), %ymm1\n"
    "vfmadd231ps %ymm3, %ymm11, %ymm12\n"
    "vfmadd231ps %ymm3, %ymm1, %ymm8\n"
    "vbroadcastsd 208(%rdi), %ymm11\n"
    "vfmadd231ps %ymm3, %ymm11, %ymm9\n"
    "vfmadd231ps %ymm2, %ymm11, %ymm0\n"
    "vbroadcastsd 152(%rdi), %ymm3\n"
    "vfmadd231ps %ymm5, %ymm3, %ymm13\n"
    "vbroadcastsd 184(%rdi), %ymm11\n"
    "vfmadd231ps %ymm4, %ymm11, %ymm15\n"
    "vfmadd231ps %ymm5, %ymm11, %ymm8\n"
    "vbroadcastsd 248(%rdi), %ymm11\n"
    "vfmadd231ps %ymm4, %ymm3, %ymm14\n"
    "vfmadd231ps %ymm5, %ymm11, %ymm12\n"
    "vfmadd231ps %ymm4, %ymm11, %ymm10\n"
    "vpermilps $177, %ymm8, %ymm3\n"
    "vbroadcastsd 192(%rdi), %ymm4\n"
    "vfmadd231ps %ymm7, %ymm4, %ymm9\n"
    "vfmadd231ps %ymm2, %ymm1, %ymm15\n"
    "vpermilps $177, %ymm13, %ymm1\n"
    "vaddps %ymm1, %ymm14, %ymm5\n"
    "vpermilps $177, %ymm9, %ymm2\n"
    "vmovups %ymm5, 128(%rdx)\n"
    "vfmadd231ps %ymm6, %ymm4, %ymm0\n"
    "vaddps %ymm3, %ymm15, %ymm7\n"
    "vpermilps $177, %ymm12, %ymm4\n"
    "vaddps %ymm2, %ymm0, %ymm0\n"
    "vaddps %ymm4, %ymm10, %ymm6\n"
    "vmovups %ymm7, 160(%rdx)\n"
    "vmovups %ymm0, 192(%rdx)\n"
    "vmovups %ymm6, 224(%rdx)\n"
    "ret\n"
    ".size challenge_gemm, .-challenge_gemm\n"
);
#else
void challenge_gemm(
    const float *restrict a, const float *restrict b, float *restrict c,
    int m, int n, int k)
{
    if (m <= 0 || n <= 0) return;
    for (int i = 0; i < m; ++i) {
        float *out = c + (size_t)i * n;
        for (int j = 0; j < n; ++j) out[j] = 0.0f;
        for (int p = 0; p < k; ++p) {
            float x = a[(size_t)i * k + p];
            for (int j = 0; j < n; ++j) out[j] += x * b[(size_t)p * n + j];
        }
    }
}
#endif
/*r181*/