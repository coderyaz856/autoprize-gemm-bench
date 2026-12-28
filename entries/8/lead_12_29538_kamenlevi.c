/* Changes by kamenlevi, December 2026: instruction order, registers and encodings from a timing search on Zen 3, same arithmetic. Direct source: autoprize #26156 by SohaibAli9, MIT; its credits and license follow. */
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
    ".p2align 12\n"
    ".skip 503,0x90\n"
    "Lslow: jmp plain_gemm_n8\n"
    ".skip 3,0x90\n"
    ".globl challenge_gemm\n"
    ".type challenge_gemm, @function\n"
    "challenge_gemm:\n"
    "cmp $0x8,%r8d\n"
    "jne Lslow\n"
    "cmp $0x8,%ecx\n"
    "jne Lslow\n"
    "cmp $0x8,%r9d\n"
    "jne Lslow\n"
    "{disp32} vmovdqu 64(%rsi),%ymm13\n"
    "vmovdqu 96(%rsi),%ymm2\n"
    "vmovups 128(%rsi),%ymm1\n"
    "vpblendd $0xaa,%ymm13,%ymm2,%ymm5\n"
    "vmovups 160(%rsi),%ymm3\n"
    "vpblendd $0x55,%ymm3,%ymm1,%ymm15\n"
    "{vex3} vmovups 192(%rsi),%ymm12\n"
    "{vex3} vmovups 224(%rsi),%ymm10\n"
    "vpermilps $0xb1,%ymm5,%ymm6\n"
    "vblendps $0x55,%ymm13,%ymm2,%ymm7\n"
    "vmovshdup 192(%rsi),%ymm11\n"
    "vpblendw $0x33,%ymm1,%ymm3,%ymm0\n"
    "vshufps $0xb1,%ymm15,%ymm15,%ymm3\n"
    "vpblendw $0xcc,%ymm10,%ymm12,%ymm2\n"
    "{vex3} vmovsldup 224(%rsi),%ymm5\n"
    "vpblendd $0x55,%ymm11,%ymm5,%ymm9\n"
    "vbroadcastsd 8(%rdi),%ymm10\n"
    "{disp32} vbroadcastsd 112(%rdi),%ymm12\n"
    "vmulps %ymm7,%ymm10,%ymm13\n"
    "vmulps %ymm10,%ymm6,%ymm8\n"
    "vbroadcastsd 40(%rdi),%ymm11\n"
    "vmulps %ymm0,%ymm12,%ymm10\n"
    "vmulps %ymm12,%ymm3,%ymm4\n"
    "vbroadcastsd 72(%rdi),%ymm12\n"
    "{vex3} vmulps %ymm7,%ymm11,%ymm14\n"
    "{disp32} vbroadcastsd 104(%rdi),%ymm5\n"
    "vbroadcastsd 24(%rdi),%ymm1\n"
    "vfmadd231ps %ymm1,%ymm9,%ymm8\n"
    "{vex3} vmulps %ymm6,%ymm12,%ymm15\n"
    "vmulps %ymm11,%ymm6,%ymm11\n"
    "vfmadd231ps %ymm2,%ymm1,%ymm13\n"
    "vfmadd231ps %ymm7,%ymm5,%ymm10\n"
    "vfmadd231ps %ymm5,%ymm6,%ymm4\n"
    "vmulps %ymm12,%ymm7,%ymm12\n"
    "{disp32} vbroadcastsd 16(%rdi),%ymm5\n"
    "vfmadd231ps %ymm5,%ymm3,%ymm8\n"
    "vbroadcastsd 48(%rdi),%ymm1\n"
    "vfmadd231ps %ymm1,%ymm3,%ymm11\n"
    "vfmadd231ps %ymm5,%ymm0,%ymm13\n"
    "vbroadcastsd 120(%rdi),%ymm5\n"
    "vfmadd231ps %ymm1,%ymm0,%ymm14\n"
    "vbroadcastsd 80(%rdi),%ymm1\n"
    "vfmadd231ps %ymm3,%ymm1,%ymm15\n"
    "vfmadd231ps %ymm0,%ymm1,%ymm12\n"
    "vbroadcastsd 56(%rdi),%ymm1\n"
    "vfmadd231ps %ymm5,%ymm2,%ymm10\n"
    "vfmadd231ps %ymm1,%ymm2,%ymm14\n"
    "vfmadd231ps %ymm9,%ymm1,%ymm11\n"
    "{disp32} vbroadcastsd 88(%rdi),%ymm1\n"
    "vfmadd231ps %ymm1,%ymm2,%ymm12\n"
    "vfmadd231ps %ymm9,%ymm1,%ymm15\n"
    "{vex3} {disp8} vmovups (%rsi),%ymm1\n"
    "vfmadd231ps %ymm9,%ymm5,%ymm4\n"
    "{disp32} vblendps $0xaa,32(%rsi),%ymm1,%ymm5\n"
    "vpshufd $0xb1,%ymm4,%ymm4\n"
    "{disp8} vmovshdup (%rsi),%ymm1\n"
    "vaddps %ymm4,%ymm10,%ymm10\n"
    "{disp32} vmovsldup 32(%rsi),%ymm4\n"
    "vpblendd $0x55,%ymm1,%ymm4,%ymm1\n"
    "vbroadcastsd (%rdi),%ymm4\n"
    "vfmadd231ps %ymm4,%ymm1,%ymm8\n"
    "vfmadd231ps %ymm4,%ymm5,%ymm13\n"
    "vpshufd $0xb1,%ymm8,%ymm4\n"
    "{vex3} vaddps %ymm4,%ymm13,%ymm8\n"
    "vbroadcastsd 32(%rdi),%ymm4\n"
    "vmovdqu %ymm8,(%rdx)\n"
    "{disp32} vbroadcastss 96(%rdi),%ymm8\n"
    "vfmadd231ps %ymm4,%ymm1,%ymm11\n"
    "vfmadd231ps %ymm5,%ymm4,%ymm14\n"
    "vbroadcastsd 200(%rdi),%ymm13\n"
    "vpermilps $0xb1,%ymm11,%ymm4\n"
    "vaddps %ymm14,%ymm4,%ymm11\n"
    "{vex3} {disp32} vmovdqu %ymm11,32(%rdx)\n"
    "vbroadcastsd 64(%rdi),%ymm11\n"
    "vfmadd231ps %ymm11,%ymm5,%ymm12\n"
    "vfmadd231ps %ymm11,%ymm1,%ymm15\n"
    "vshufps $0xb1,%ymm15,%ymm15,%ymm11\n"
    "vaddps %ymm12,%ymm11,%ymm11\n"
    "{disp32} vbroadcastss 100(%rdi),%ymm15\n"
    "{vex3} vmovdqu %ymm11,64(%rdx)\n"
    "{disp32} vfmadd231ps 32(%rsi),%ymm15,%ymm10\n"
    "vbroadcastsd 136(%rdi),%ymm12\n"
    "{disp8} vfmadd231ps (%rsi),%ymm8,%ymm10\n"
    "vbroadcastsd 232(%rdi),%ymm15\n"
    "vbroadcastsd 168(%rdi),%ymm14\n"
    "vmulps %ymm7,%ymm14,%ymm11\n"
    "vbroadcastsd 144(%rdi),%ymm4\n"
    "{disp32} vmovups %ymm10,96(%rdx)\n"
    "vmulps %ymm12,%ymm6,%ymm10\n"
    "vmulps %ymm12,%ymm7,%ymm8\n"
    "vmulps %ymm6,%ymm14,%ymm12\n"
    "vmulps %ymm15,%ymm7,%ymm14\n"
    "vmulps %ymm6,%ymm15,%ymm15\n"
    "vmulps %ymm6,%ymm13,%ymm6\n"
    "vfmadd231ps %ymm4,%ymm3,%ymm10\n"
    "vfmadd231ps %ymm4,%ymm0,%ymm8\n"
    "vmulps %ymm7,%ymm13,%ymm4\n"
    "vbroadcastsd 224(%rdi),%ymm13\n"
    "vfmadd231ps %ymm1,%ymm13,%ymm15\n"
    "vfmadd231ps %ymm13,%ymm5,%ymm14\n"
    "vbroadcastsd 160(%rdi),%ymm13\n"
    "vfmadd231ps %ymm13,%ymm1,%ymm12\n"
    "vfmadd231ps %ymm13,%ymm5,%ymm11\n"
    "vbroadcastsd 216(%rdi),%ymm13\n"
    "vbroadcastsd 128(%rdi),%ymm7\n"
    "vfmadd231ps %ymm7,%ymm5,%ymm8\n"
    "vfmadd231ps %ymm13,%ymm2,%ymm4\n"
    "vfmadd231ps %ymm13,%ymm9,%ymm6\n"
    "vbroadcastsd 240(%rdi),%ymm13\n"
    "vfmadd231ps %ymm0,%ymm13,%ymm14\n"
    "vfmadd231ps %ymm7,%ymm1,%ymm10\n"
    "vbroadcastsd 176(%rdi),%ymm7\n"
    "vfmadd231ps %ymm13,%ymm3,%ymm15\n"
    "vfmadd231ps %ymm7,%ymm3,%ymm12\n"
    "vbroadcastsd 208(%rdi),%ymm13\n"
    "vfmadd231ps %ymm13,%ymm3,%ymm6\n"
    "vfmadd231ps %ymm13,%ymm0,%ymm4\n"
    "vbroadcastsd 152(%rdi),%ymm3\n"
    "vfmadd231ps %ymm3,%ymm9,%ymm10\n"
    "vbroadcastsd 184(%rdi),%ymm13\n"
    "vfmadd231ps %ymm0,%ymm7,%ymm11\n"
    "vfmadd231ps %ymm13,%ymm9,%ymm12\n"
    "vbroadcastsd 248(%rdi),%ymm7\n"
    "vfmadd231ps %ymm7,%ymm2,%ymm14\n"
    "vshufps $0xb1,%ymm12,%ymm12,%ymm12\n"
    "vfmadd231ps %ymm3,%ymm2,%ymm8\n"
    "vpshufd $0xb1,%ymm10,%ymm3\n"
    "vbroadcastsd 192(%rdi),%ymm0\n"
    "vfmadd231ps %ymm0,%ymm1,%ymm6\n"
    "vfmadd231ps %ymm2,%ymm13,%ymm11\n"
    "vfmadd231ps %ymm7,%ymm9,%ymm15\n"
    "vaddps %ymm8,%ymm3,%ymm7\n"
    "vpermilps $0xb1,%ymm6,%ymm10\n"
    "vfmadd231ps %ymm5,%ymm0,%ymm4\n"
    "{vex3} vmovdqu %ymm7,128(%rdx)\n"
    "vaddps %ymm12,%ymm11,%ymm9\n"
    "vpshufd $0xb1,%ymm15,%ymm3\n"
    "vaddps %ymm10,%ymm4,%ymm2\n"
    "{vex3} vmovdqu %ymm2,192(%rdx)\n"
    "vmovups %ymm9,160(%rdx)\n"
    "vaddps %ymm14,%ymm3,%ymm13\n"
    "{vex3} vmovups %ymm13,224(%rdx)\n"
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
