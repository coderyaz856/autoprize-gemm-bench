/* coroutinely (MIT): N=8 Wave-14 (h108_vv_sh2_bl4_s6) derived from huangrb2007 #38108 / RouteLark #35554 / SohaibAli9 #29812 (MIT); all upstream notices preserved below. */
/* Surge, huangrb2007 and Qwen4, MIT. Change the permutation mix
 * for the original Jet58 schedule. Preserve all adjacent exchanges
 * with 0xb1 and all byte offsets in the hot block. */
/* Surge, huangrb2007 with Qwen4. MIT. From our Jet58 #29269.
 * Physical row mapping [0,1,2,3,4,5,6,7], K mapping [0,1,2,3,4,5,6,7].
 * Preserve all displacement widths, use a paired FP64 general path. */
/* River B: isolate entry alignment at 58 mod 64. Instruction stream unchanged. */
/* River, huangrb2007. Check depth first, retaining mixed-domain packing and the original unrolled reduction. */
/* MIT | huangrb2007, based on @Alerdd #29089, https://autoprize.org/api/submission?id=29089
   Balance integer and FP lane selection in panel formation and the final reductions. Keep original strides. */
/*! MIT License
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
 *
 * SPDX-License-Identifier: MIT
 * Derived from autoprize #28506 (karnati praveen), #26850 (tcb_dna), #28436 and #27479 (Lexovian),
 * #26156 (SohaibAli9), and earlier MIT entries by Pistacho369, apullin, tugay, saatvik-viniak,
 * tcb_dna and faddat.
 */

#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
__attribute__((used,noinline)) static void gemm_general(const float *A,const float *B,float *C,int M,int N,int K)
{
    if (M<=0 || N<=0) return;
    int i=0;
#if defined(__AVX2__) && defined(__FMA__)
    /* B is widened just once per pair of output rows. */
    for (;i<M-1;i+=2) {
        int j=0;
        for (;j<=N-8;j+=8) {
            __m256d p=_mm256_setzero_pd(),q=p,r=p,s=p;
            for (int t=0;t<K;t++) {
                const float *row=B+(size_t)t*N+j;
                __m256d l=_mm256_cvtps_pd(_mm_loadu_ps(row));
                __m256d h=_mm256_cvtps_pd(_mm_loadu_ps(row+4));
                __m256d x=_mm256_set1_pd(A[(size_t)i*K+t]);
                __m256d y=_mm256_set1_pd(A[(size_t)(i+1)*K+t]);
                p=_mm256_fmadd_pd(x,l,p);
                q=_mm256_fmadd_pd(x,h,q);
                r=_mm256_fmadd_pd(y,l,r);
                s=_mm256_fmadd_pd(y,h,s);
            }
            float *dst=C+(size_t)i*N+j;
            _mm_storeu_ps(dst,_mm256_cvtpd_ps(p));
            _mm_storeu_ps(dst+4,_mm256_cvtpd_ps(q));
            _mm_storeu_ps(dst+N,_mm256_cvtpd_ps(r));
            _mm_storeu_ps(dst+N+4,_mm256_cvtpd_ps(s));
        }
        for (;j<N;j++) {
            double x=0,y=0;
            for (int t=0;t<K;t++) {
                double v=B[(size_t)t*N+j];
                x+=A[(size_t)i*K+t]*v;
                y+=A[(size_t)(i+1)*K+t]*v;
            }
            C[(size_t)i*N+j]=(float)x;
            C[(size_t)(i+1)*N+j]=(float)y;
        }
    }
#endif
    for (;i<M;i++) for (int j=0;j<N;j++) {
        double dot=0;
        for (int t=0;t<K;t++) dot+=(double)A[(size_t)i*K+t]*B[(size_t)t*N+j];
        C[(size_t)i*N+j]=(float)dot;
    }
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__ELF__)

__asm__(
    ".text\n"
    ".p2align 6\n"
    ".space 58,0x90\n"
    ".globl challenge_gemm\n"
    ".type challenge_gemm, @function\n"
    "challenge_gemm:\n"
    "cmpl $8, %r9d\n"
    "jne gemm_general\n"
    "cmpl $8, %ecx\n"
    "jne gemm_general\n"
    "cmpl $8, %r8d\n"
    "jne gemm_general\n"
    "vmovups 32(%rsi), %ymm0\n"
    "vmovups 0(%rsi), %ymm1\n"
    "vmovups 96(%rsi), %ymm2\n"
    "vpblendw $51, %ymm0, %ymm1, %ymm3\n"
    "vmovups 64(%rsi), %ymm4\n"
    "vpblendw $204, %ymm0, %ymm1, %ymm0\n"
    "vpshufd $177, %ymm3, %ymm1\n"
    "vblendps $85, %ymm2, %ymm4, %ymm3\n"
    "vmovshdup 128(%rsi), %ymm5\n"
    "vblendps $170, %ymm2, %ymm4, %ymm2\n"
    "vpshufd $177, %ymm3, %ymm3\n"
    "vmovups 128(%rsi), %ymm4\n"
    "vmovups 160(%rsi), %ymm6\n"
    "vblendps $85, %ymm4, %ymm6, %ymm4\n"
    "vmovsldup 160(%rsi), %ymm6\n"
    "vpblendd $170, %ymm6, %ymm5, %ymm5\n"
    "vbroadcastsd 0(%rdi), %ymm6\n"
    "vmulps %ymm6, %ymm0, %ymm15\n"
    "vbroadcastsd 200(%rdi), %ymm7\n"
    "vmulps %ymm6, %ymm1, %ymm14\n"
    "vbroadcastsd 32(%rdi), %ymm6\n"
    "vmulps %ymm7, %ymm2, %ymm13\n"
    "vmulps %ymm7, %ymm3, %ymm12\n"
    "vbroadcastsd 16(%rdi), %ymm7\n"
    "vmulps %ymm6, %ymm0, %ymm11\n"
    "vfmadd231ps %ymm7, %ymm5, %ymm14\n"
    "vmulps %ymm6, %ymm1, %ymm10\n"
    "vbroadcastsd 168(%rdi), %ymm6\n"
    "vbroadcastsd 192(%rdi), %ymm8\n"
    "vmulps %ymm6, %ymm3, %ymm9\n"
    "vfmadd231ps %ymm7, %ymm4, %ymm15\n"
    "vfmadd231ps %ymm8, %ymm0, %ymm13\n"
    "vfmadd231ps %ymm8, %ymm1, %ymm12\n"
    "vmulps %ymm6, %ymm2, %ymm8\n"
    "vbroadcastsd 8(%rdi), %ymm6\n"
    "vfmadd231ps %ymm6, %ymm3, %ymm14\n"
    "vbroadcastsd 40(%rdi), %ymm7\n"
    "vfmadd231ps %ymm7, %ymm3, %ymm10\n"
    "vfmadd231ps %ymm6, %ymm2, %ymm15\n"
    "vbroadcastsd 160(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm2, %ymm11\n"
    "vbroadcastsd 48(%rdi), %ymm7\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm9\n"
    "vfmadd231ps %ymm6, %ymm0, %ymm8\n"
    "vbroadcastsd 208(%rdi), %ymm6\n"
    "vfmadd231ps %ymm6, %ymm4, %ymm13\n"
    "vfmadd231ps %ymm6, %ymm5, %ymm12\n"
    "vfmadd231ps %ymm7, %ymm5, %ymm10\n"
    "vbroadcastsd 176(%rdi), %ymm6\n"
    "vfmadd231ps %ymm6, %ymm4, %ymm8\n"
    "vfmadd231ps %ymm6, %ymm5, %ymm9\n"
    "{disp32} vmovups 192(%rsi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm4, %ymm11\n"
    "vblendps $170, 224(%rsi), %ymm6, %ymm6\n"
    "vshufps $177, %ymm12, %ymm12, %ymm7\n"
    "vaddps %ymm7, %ymm13, %ymm13\n"
    "vmovsldup 224(%rsi), %ymm7\n"
    "vmovshdup 192(%rsi), %ymm12\n"
    "vpblendd $170, %ymm7, %ymm12, %ymm7\n"
    "vbroadcastsd 24(%rdi), %ymm12\n"
    "vfmadd231ps %ymm12, %ymm7, %ymm14\n"
    "vfmadd231ps %ymm12, %ymm6, %ymm15\n"
    "vpermilps $177, %ymm14, %ymm12\n"
    "vaddps %ymm12, %ymm15, %ymm12\n"
    "vbroadcastss 220(%rdi), %ymm14\n"
    "{disp32} vbroadcastsd 56(%rdi), %ymm15\n"
    "vmovups %ymm12, 0(%rdx)\n"
    "vfmadd231ps %ymm15, %ymm7, %ymm10\n"
    "vfmadd231ps %ymm15, %ymm6, %ymm11\n"
    "vbroadcastsd 64(%rdi), %ymm12\n"
    "vshufps $177, %ymm10, %ymm10, %ymm10\n"
    "vaddps %ymm10, %ymm11, %ymm10\n"
    "vmovups %ymm10, 32(%rdx)\n"
    "vbroadcastsd 184(%rdi), %ymm10\n"
    "vfmadd231ps %ymm10, %ymm6, %ymm8\n"
    "vfmadd231ps %ymm10, %ymm7, %ymm9\n"
    "vpshufd $177, %ymm9, %ymm9\n"
    "vaddps %ymm8, %ymm9, %ymm8\n"
    "vbroadcastss 216(%rdi), %ymm9\n"
    "vmovups %ymm8, 160(%rdx)\n"
    "{disp32} vfmadd231ps 224(%rsi), %ymm14, %ymm13\n"
    "vbroadcastsd 128(%rdi), %ymm8\n"
    "vfmadd231ps 192(%rsi), %ymm9, %ymm13\n"
    "vbroadcastsd 96(%rdi), %ymm9\n"
    "vbroadcastsd 224(%rdi), %ymm10\n"
    "vmulps %ymm0, %ymm8, %ymm15\n"
    "vbroadcastsd 72(%rdi), %ymm11\n"
    "vmulps %ymm0, %ymm12, %ymm14\n"
    "vmulps %ymm1, %ymm8, %ymm8\n"
    "vmovups %ymm13, 192(%rdx)\n"
    "vmulps %ymm1, %ymm12, %ymm13\n"
    "vmulps %ymm1, %ymm10, %ymm12\n"
    "vmulps %ymm0, %ymm10, %ymm10\n"
    "vmulps %ymm0, %ymm9, %ymm0\n"
    "vmulps %ymm1, %ymm9, %ymm9\n"
    "vbroadcastsd 248(%rdi), %ymm1\n"
    "vfmadd231ps %ymm11, %ymm2, %ymm14\n"
    "vfmadd231ps %ymm1, %ymm7, %ymm12\n"
    "vfmadd231ps %ymm11, %ymm3, %ymm13\n"
    "vfmadd231ps %ymm1, %ymm6, %ymm10\n"
    "vbroadcastsd 152(%rdi), %ymm1\n"
    "vfmadd231ps %ymm1, %ymm7, %ymm8\n"
    "vfmadd231ps %ymm1, %ymm6, %ymm15\n"
    "vbroadcastsd 88(%rdi), %ymm1\n"
    "vbroadcastsd 112(%rdi), %ymm11\n"
    "vfmadd231ps %ymm1, %ymm6, %ymm14\n"
    "vfmadd231ps %ymm11, %ymm4, %ymm0\n"
    "vfmadd231ps %ymm11, %ymm5, %ymm9\n"
    "vbroadcastsd 232(%rdi), %ymm11\n"
    "vfmadd231ps %ymm11, %ymm2, %ymm10\n"
    "vfmadd231ps %ymm1, %ymm7, %ymm13\n"
    "vbroadcastsd 136(%rdi), %ymm1\n"
    "vfmadd231ps %ymm11, %ymm3, %ymm12\n"
    "vfmadd231ps %ymm1, %ymm3, %ymm8\n"
    "vbroadcastsd 104(%rdi), %ymm11\n"
    "vfmadd231ps %ymm11, %ymm3, %ymm9\n"
    "vfmadd231ps %ymm11, %ymm2, %ymm0\n"
    "vbroadcastsd 80(%rdi), %ymm3\n"
    "vfmadd231ps %ymm3, %ymm5, %ymm13\n"
    "vbroadcastsd 144(%rdi), %ymm11\n"
    "vfmadd231ps %ymm11, %ymm4, %ymm15\n"
    "vfmadd231ps %ymm11, %ymm5, %ymm8\n"
    "vbroadcastsd 240(%rdi), %ymm11\n"
    "vfmadd231ps %ymm3, %ymm4, %ymm14\n"
    "vfmadd231ps %ymm11, %ymm5, %ymm12\n"
    "vfmadd231ps %ymm11, %ymm4, %ymm10\n"
    "vpshufd $177, %ymm8, %ymm3\n"
    "vbroadcastsd 120(%rdi), %ymm4\n"
    "vfmadd231ps %ymm4, %ymm7, %ymm9\n"
    "vfmadd231ps %ymm1, %ymm2, %ymm15\n"
    "vpshufd $177, %ymm13, %ymm1\n"
    "vaddps %ymm1, %ymm14, %ymm1\n"
    "vpermilps $177, %ymm9, %ymm2\n"
    "vmovups %ymm1, 64(%rdx)\n"
    "vfmadd231ps %ymm4, %ymm6, %ymm0\n"
    "vaddps %ymm3, %ymm15, %ymm1\n"
    "vpshufd $177, %ymm12, %ymm3\n"
    "vaddps %ymm2, %ymm0, %ymm0\n"
    "vaddps %ymm3, %ymm10, %ymm2\n"
    "vmovups %ymm2, 224(%rdx)\n"
    "vmovups %ymm1, 128(%rdx)\n"
    "vmovups %ymm0, 96(%rdx)\n"
    "ret\n"
    ".size challenge_gemm, .-challenge_gemm\n"
);
#else
void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){gemm_general(a,b,c,m,n,k);}
#endif
