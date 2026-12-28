/* SPDX-License-Identifier: MIT
 * tcb_dna. Derived from or crediting these autoprize entries: apullin #13562 #14386; doofzijing #26738 #27380; isultanov
 * #29169; kamenlevi #29520; Lexovian #27092; saatvik-viniak #16797 #24976 #26208 #27654; SohaibAli9 #22567 #24440 #24930
 * #26112 #26133 #27292; tcb_dna #23933 #26395 #28125; tugay #23870.
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
 * Copyright (c) 2026 the authors of the upstream entries credited below (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak,
 * apullin, CubeJerry, antoine-olivier) and SohaibAli9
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
#include <stdint.h>
#include <string.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

static __attribute__((noinline, hot, section(".text.unlikely"))) void sums_in_double(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K < 0) K = 0;
    for (size_t i = 0; i < (size_t)M; ++i)
        for (size_t at = 0; at < (size_t)N; at += 64) {
            const size_t w = (size_t)N - at < 64 ? (size_t)N - at : 64;
            double sums[64] = {0};
            for (size_t k = 0; k < (size_t)K; ++k) {
                const double a = A[i * (size_t)K + k];
                const float *b = B + k * (size_t)N + at;
                if (w == 64) for (int j = 0; j < 64; ++j) sums[j] += a * b[j];
                else for (size_t j = 0; j < w; ++j) sums[j] += a * b[j];
            }
            for (size_t j = 0; j < w; ++j) C[i * (size_t)N + at + j] = (float)sums[j];
        }
}
static __attribute__((noinline, cold)) void cj_n512_v6_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    sums_in_double(A, B, C, M, N, K);
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#define H 128
#define PAD_STRIDE 32
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
_Static_assert(RT * sizeof(float) == 68352, "U3 displacement");
#define CIDX(i,j) (((i)/128)*DN + ((i)%128)*PAD_STRIDE + CP((j)/32))
#define PBUF 69136
_Static_assert(2*DN <= PBUF, "C panel guard");
#define BUF __attribute__((aligned(64)))
#define QGAP 960
typedef __m256 V;

enum { Q_P=2, QA0=6, QA1=5, QA2=10, QA3=8, QA4=3, QA5=11, QA6=7, QB0=1, QB1=0, QB2=9, QB3=4, QB4=12, QB5=13 };
static union {
    struct {
        float xi[H + 8] BUF;
        float ne_buf[32] BUF;
        float ny[H / 32][32] BUF;
        float gap_As2[1024] BUF;
        float A_str2[H * H + 64] BUF;
        float gap_q[8192] BUF;
        float q[14][PBUF];
        float x1[7][H + 16] BUF;
        float x2[H+8] BUF, x4[H+8] BUF, x3[H+8] BUF, x7[H+8] BUF;
        float gap_b22[QGAP] BUF;
        float b22[PBUF] BUF;
    } s;
    char _hp[6291456];
} POOL4M __attribute__((aligned(2097152)));
#define POOL   (POOL4M.s)
#define xi     (POOL4M.s.xi)
#define ne_buf (POOL4M.s.ne_buf)
#define ny     (POOL4M.s.ny)
#define A_str2 (POOL4M.s.A_str2)

_Static_assert(PBUF % 16 == 0, "A panel alignment");
#define PK_ACC(R,O) "vaddps " #O "(%[out]), %%ymm" #R ", %%ymm" #R "\n\t"
#define T5_ROWS(A,Y0,Y1) \
    "vbroadcastss " #A "(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 32+" #A "(%[ap]), %%ymm13\n\t" \
    "vmovaps " Y0 ", %%ymm14\n\t" "vmovaps " Y1 ", %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm3\n\t"
#define T5_STD(A,O) \
    T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])") \
    "vmovaps " #O "(%[ys]), %%ymm8\n\t" "vmovaps 32+" #O "(%[ys]), %%ymm9\n\t" \
    "vsubps %%ymm8, %%ymm14, %%ymm10\n\t" "vsubps %%ymm9, %%ymm15, %%ymm11\n\t" \
    "vmovaps %%ymm10, " #O "(%[ys])\n\t" "vmovaps %%ymm11, 32+" #O "(%[ys])\n\t"
static __attribute__((noinline,hot,aligned(64))) void first_panel_dual(
        float *out, float *panel, float *py, float *bias, const float *a) {
    _Pragma("GCC unroll 1")
    for (int h=0; h<32; h+=16) {
        const float *ap=a, *xp=panel+32+4*h, *xs=panel+h;
        float *yp=py+32+4*h, *ys=py+h;
        uint64_t gc=8;
        __asm__ __volatile__(
            "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm0, %%xmm0, %%xmm0\n\t"
            "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"
            "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" "vxorps %%xmm4, %%xmm4, %%xmm4\n\t"
            "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" "vxorps %%xmm6, %%xmm6, %%xmm6\n\t"
            ".p2align 5\n\t1:\n\t"
            T5_ROWS(64,"0(%[xp])","64(%[xp])")
            "vmovaps 0(%[yp]), %%ymm8\n\t" "vmovaps 64(%[yp]), %%ymm9\n\t"
            "vsubps %%ymm8, %%ymm14, %%ymm10\n\t" "vsubps %%ymm9, %%ymm15, %%ymm11\n\t"
            "vmovaps %%ymm10, 0(%[yp])\n\t" "vmovaps %%ymm11, 64(%[yp])\n\t"
            "vmovaps %%ymm14, %%ymm8\n\t" "vmovaps %%ymm15, %%ymm9\n\t"
            T5_ROWS(68,"32(%[xp])","96(%[xp])")
            "vmovaps 32(%[yp]), %%ymm12\n\t" "vmovaps 96(%[yp]), %%ymm13\n\t"
            "vfmsub231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmsub231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vsubps %%ymm12, %%ymm14, %%ymm12\n\t" "vsubps %%ymm13, %%ymm15, %%ymm13\n\t"
            "vfmsub231ps %%ymm10, %%ymm12, %%ymm6\n\t"
            "vfmsub231ps %%ymm11, %%ymm13, %%ymm7\n\t"
            "vmovaps %%ymm12, 32(%[yp])\n\t" "vmovaps %%ymm13, 96(%[yp])\n\t"
            T5_STD(0,0) T5_STD(4,256)
            "addq $512, %[xp]\n\t" "addq $512, %[yp]\n\t"
            "addq $512, %[xs]\n\t" "addq $512, %[ys]\n\t"
            "addq $8, %[ap]\n\t" "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t"
            PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160)
            "vmovaps %%ymm4, 0(%[xs])\n\t" "vmovaps %%ymm5, 32(%[xs])\n\t"
            "vmovaps %%ymm6, 0(%[bias])\n\t" "vmovaps %%ymm7, 32(%[bias])\n\t"
            "vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t"
            "vmovaps %%ymm2, 128(%[out])\n\t" "vmovaps %%ymm3, 160(%[out])\n\t"
            : [xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
            : [out]"r"(out+h),[bias]"r"(bias+h)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
    }
}
#undef T5_ROWS
#undef T5_STD
#define PK_SEC(O,X,D,R) PK_RAW1(O,X,D,R) PK_ST(O,X,D,R)
#define PK_RAW1(O,X,D,R) "vmovups " #O "(%[" #X "],%[step]), %%ymm" #R "\n\t"
#define PK_RAW(O,X,D,R) \
    "vmovups " #O "(%[" #X "]), %%ymm" #R "\n\t"
#define PK_ST(O,X,D,R) \
    "vmovaps %%ymm" #R ", " #D "(%[d])\n\t"
#define PK_COPY(O,X,D,R) PK_RAW(O,X,D,R) PK_ST(O,X,D,R)
#define PK_NOTHING(D,R)

#define Z0
#define PK_PANEL(O,X,D,R) "vmovaps " #D "(%[d]), %%ymm" #R "\n\t"
#define PK_RAW_STEP \
    "leaq (%[xp],%[step],2), %[xp]\n\t" \
    "leaq (%[xs],%[step],2), %[xs]\n\t"
#define PK_FIRST(NAME,LD,ODD,POST,YSTEP,YETA,AC) \
static __attribute__((noinline, hot, aligned(64))) void NAME(float *out, const float *src, int ld, const float *ap, \
        float *dst, float *bias, float *ydst, float *ybias) { \
    const float *xp=src, *xs=src+64*ld; \
    float *d=dst+32, *y=ydst?ydst+32:NULL; \
    unsigned long gc=8; \
    __asm__ __volatile__( \
    "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" \
    "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" \
    "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" \
    "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" \
    "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" \
    "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" \
    "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" \
    "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" \
    "vxorps %%xmm8, %%xmm8, %%xmm8\n\t" \
    "vxorps %%xmm9, %%xmm9, %%xmm9\n\t" \
    "vxorps %%xmm10, %%xmm10, %%xmm10\n\t" \
    "vxorps %%xmm11, %%xmm11, %%xmm11\n\t" \
    ".p2align 5\n\t" \
    "1:\n\t" \
    "vbroadcastss 64(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 96(%[ap]), %%ymm13\n\t" \
    LD(0,xp,0,14) \
    LD(32,xp,64,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(0,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(64,15) \
    LD(64,xp,256,14) \
    LD(96,xp,320,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(256,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(320,15) \
    "vbroadcastss 0(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 32(%[ap]), %%ymm13\n\t" \
    LD(0,xs,-128,14) \
    LD(32,xs,-96,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(-128,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(-96,15) \
    LD(64,xs,-64,14) \
    LD(96,xs,-32,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(-64,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(-32,15) \
    "vbroadcastss 68(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 100(%[ap]), %%ymm13\n\t" \
    ODD(0,xp,32,14) \
    ODD(32,xp,96,15) \
    "vfmsub231ps 0(%[d]), %%ymm14, %%ymm8\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(32,14) \
    "vfmsub231ps 64(%[d]), %%ymm15, %%ymm9\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(96,15) \
    ODD(64,xp,288,14) \
    ODD(96,xp,352,15) \
    "vfmsub231ps 256(%[d]), %%ymm14, %%ymm10\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(288,14) \
    "vfmsub231ps 320(%[d]), %%ymm15, %%ymm11\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(352,15) \
    "vbroadcastss 4(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 36(%[ap]), %%ymm13\n\t" \
    ODD(0,xs,128,14) \
    ODD(32,xs,160,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(128,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(160,15) \
    ODD(64,xs,192,14) \
    ODD(96,xs,224,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(192,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(224,15) \
    "addq $512, %[d]\n\t" \
    YSTEP \
    "addq $8, %[ap]\n\t" \
    "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t" \
    "vmovaps %%ymm8, 0(%[bias])\n\t" \
    "vmovaps %%ymm9, 32(%[bias])\n\t" \
    "vmovaps %%ymm10, 64(%[bias])\n\t" \
    "vmovaps %%ymm11, 96(%[bias])\n\t" \
    AC(0,0) "vmovaps %%ymm0, 0(%[out])\n\t" \
    AC(1,32) "vmovaps %%ymm1, 32(%[out])\n\t" \
    AC(2,64) "vmovaps %%ymm2, 64(%[out])\n\t" \
    AC(3,96) "vmovaps %%ymm3, 96(%[out])\n\t" \
    AC(4,128) "vmovaps %%ymm4, 128(%[out])\n\t" \
    AC(5,160) "vmovaps %%ymm5, 160(%[out])\n\t" \
    AC(6,192) "vmovaps %%ymm6, 192(%[out])\n\t" \
    AC(7,224) "vmovaps %%ymm7, 224(%[out])\n\t" \
    YETA \
        : [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) \
        : [out]"r"(out),[bias]"r"(bias),[ybias]"r"(ybias),[step]"r"((ptrdiff_t)ld*4) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}
PK_FIRST(first_panel,PK_PANEL,PK_PANEL,PK_NOTHING,"","",PK_NOTHING)
#undef PK_FIRST
#define L(d,o) "vmovaps " #o "(%rdi),%ymm" #d "\n"
#define N(d,o) "vmovaps " #o "(%rsi),%ymm" #d "\n"
#define G(d,o) "vmovaps " #o "(%r10),%ymm" #d "\n"
#define K(d,o) "vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define X(d,o) "vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define A(d,a,b) "vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define U(d,a,b) "vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define F(d,a,b) "vfmadd231ps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Fn(d,a,b) "vfnmadd231ps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define P(d,o) "vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Q(d,o) "vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define S(d,o) "vmovaps %ymm" #d "," #o "(%rdx)\n"
#define T(d,o) "vmovaps %ymm" #d "," #o "(%r10)\n"
#define R(r,o) "leaq " #o "(%" #r "),%" #r "\n"
#define A3(d,a,b) "{vex3} vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Kd(d,o) "{disp32} vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define L3(d,o) "{vex3} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Lb(d,o) "{vex3} {disp32} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Ld(d,o) "{disp32} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define N3(d,o) "{vex3} vmovaps " #o "(%rsi),%ymm" #d "\n"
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
#define Qd(d,o) "{disp32} vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define M(d,a,b) "vmulps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Gm(V,W,Y) \
L3(4,V-192)L(5,V-160)A3(6,3,5)A3(7,2,4)S(8,-256)M(8,7,6)A3(5,1,5)L(6,V-128)Ld(7,V-96)A3(4,0,4)S(12,-128)M(12,4,5)A(4,2,6)A(5,3,7)S(9,-224)M(9,4,5)K(4,W+0)K(5,W+32)A(6,0,6) \
A(7,1,7)S(13,-96)M(13,6,7)L(6,V-256)L(7,V-224)S(14,-64)M(14,5,6)S(10,-192)M(10,4,6)S(15,-32)M(15,5,7)S(11,-160)M(11,4,7)L(6,V-320)L(7,V-288)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,V+64)A3(5,0,4) \
A3(4,2,4)Lb(6,V+96)A(7,1,6)A3(6,3,6)F(10,4,6)L(4,V+128)A3(0,0,4)L3(6,V+160)A3(3,3,6)A3(1,1,6)Kd(6,W+4)A3(2,2,4)Ld(4,V-32)F(14,5,7)F(11,2,3)F(15,0,1) \
K(0,Y+100)L(1,V-64)K(3,W+36)L(5,V+32)L(7,V+0)F(8,6,1)F(12,3,1)F(9,6,4)F(13,3,4)F(10,6,7)K(1,Y+96)K(2,Y+68)F(15,3,5)F(11,6,5)F(14,3,7)Kd(3,Y+64)
#define O(d) "vxorps %xmm" #d ",%xmm" #d ",%xmm" #d "\n"
#define Gs(V,W,Y) \
L3(4,V-192)L(5,V-160)A3(6,3,5)A3(7,2,4)F(8,7,6)A3(5,1,5)L(6,V-128)Ld(7,V-96)A3(4,0,4)F(12,4,5)A(4,2,6)A(5,3,7)F(9,4,5)K(4,W+0)K(5,W+32)A(6,0,6) \
A(7,1,7)F(13,6,7)L(6,V-256)L(7,V-224)F(14,5,6)F(10,4,6)F(15,5,7)F(11,4,7)L(6,V-320)L(7,V-288)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,V+64)A3(5,0,4) \
A3(4,2,4)Lb(6,V+96)A(7,1,6)A3(6,3,6)F(10,4,6)L(4,V+128)A3(0,0,4)L3(6,V+160)A3(3,3,6)A3(1,1,6)Kd(6,W+4)A3(2,2,4)Ld(4,V-32)F(14,5,7)F(11,2,3)F(15,0,1) \
K(0,Y+100)L(1,V-64)K(3,W+36)L(5,V+32)L(7,V+0)F(8,6,1)F(12,3,1)F(9,6,4)F(13,3,4)F(10,6,7)K(1,Y+96)K(2,Y+68)F(15,3,5)F(11,6,5)F(14,3,7)Kd(3,Y+64)
#define Gsn(V,W,Y) \
L3(4,V-192)L(5,V-160)U3(6,3,5)U3(7,2,4)Fn(8,7,6)U3(5,1,5)L(6,V-128)Ld(7,V-96)U3(4,0,4)Fn(12,4,5)U(4,2,6)U(5,3,7)Fn(9,4,5)K(4,W+0)K(5,W+32)U(6,0,6) \
U(7,1,7)Fn(13,6,7)L(6,V-256)L(7,V-224)F(14,5,6)F(10,4,6)F(15,5,7)F(11,4,7)L(6,V-320)L(7,V-288)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,V+64)U3(5,0,4) \
U3(4,2,4)Lb(6,V+96)U(7,1,6)U3(6,3,6)Fn(10,4,6)L(4,V+128)U3(0,0,4)L3(6,V+160)U3(3,3,6)U3(1,1,6)Kd(6,W+4)U3(2,2,4)Ld(4,V-32)Fn(14,5,7)Fn(11,2,3)Fn(15,0,1) \
K(0,Y+100)L(1,V-64)K(3,W+36)L(5,V+32)L(7,V+0)F(8,6,1)F(12,3,1)F(9,6,4)F(13,3,4)F(10,6,7)K(1,Y+96)K(2,Y+68)F(15,3,5)F(11,6,5)F(14,3,7)Kd(3,Y+64)
#define Ga(V,W,Y) \
L3(4,V-192)L3(5,V-160)A3(6,1,4)A(7,3,5)A3(5,2,5)A(4,0,4)F(12,6,5)F(8,4,7)Ld(4,V-128)Lb(5,V-96)A3(6,3,5)A3(7,0,4)F(9,7,6)K(6,W+0)K(7,W+32)A3(5,2,5) \
A(4,1,4)F(13,4,5)L(4,V-256)L3(5,V-224)F(10,6,4)F(14,7,4)F(11,6,5)F(15,7,5)L3(4,V-320)L(5,V-288)F(8,6,4)F(12,7,4)F(13,7,5)F(9,6,5)Lb(4,V+96)Lb(5,V+64) \
A(6,2,4)A(4,3,4)A(7,0,5)A(5,1,5)F(14,5,6)L3(5,V+160)L(6,V+128)F(10,7,4)A3(0,0,6)A(3,3,5)A3(2,2,5)K(4,W+36)Lb(5,V-64)A(1,1,6)F(11,0,3)F(15,1,2) \
Lb(1,V-32)K(3,W+4)K(0,Y+68)L(6,V+0)F(9,3,1)F(8,3,5)F(12,4,5)F(13,4,1)K(1,Y+100)K(2,Y+96)L(5,V+32)F(10,3,6)F(14,4,6)F(11,3,5)F(15,4,5)Kd(3,Y+64)
#define Gan(V,W,Y) \
L3(4,V-192)L3(5,V-160)U3(6,1,4)U(7,3,5)U3(5,2,5)U(4,0,4)Fn(12,6,5)Fn(8,4,7)Ld(4,V-128)Lb(5,V-96)U3(6,3,5)U3(7,0,4)Fn(9,7,6)K(6,W+0)K(7,W+32)U3(5,2,5) \
U(4,1,4)Fn(13,4,5)L(4,V-256)L3(5,V-224)F(10,6,4)F(14,7,4)F(11,6,5)F(15,7,5)L3(4,V-320)L(5,V-288)F(8,6,4)F(12,7,4)F(13,7,5)F(9,6,5)Lb(4,V+96)Lb(5,V+64) \
U(6,2,4)U(4,3,4)U(7,0,5)U(5,1,5)Fn(14,5,6)L3(5,V+160)L(6,V+128)Fn(10,7,4)U3(0,0,6)U(3,3,5)U3(2,2,5)K(4,W+36)Lb(5,V-64)U(1,1,6)Fn(11,0,3)Fn(15,1,2) \
Lb(1,V-32)K(3,W+4)K(0,Y+68)L(6,V+0)F(9,3,1)F(8,3,5)F(12,4,5)F(13,4,1)K(1,Y+100)K(2,Y+96)L(5,V+32)F(10,3,6)F(14,4,6)F(11,3,5)F(15,4,5)Kd(3,Y+64)
#define Gz(V,W,Y) \
L3(4,V-192)L(5,V-160)A(6,3,5)A(5,1,5)A(7,0,4)A3(4,2,4)F(12,7,5)F(8,4,6)Lb(4,V-128)Lb(5,V-96)A(6,2,4)A(7,3,5)F(9,6,7)A(4,0,4)K(6,W+0)K(7,W+32)A(5,1,5) \
F(13,4,5)L(4,V-256)F(14,7,4)F(10,6,4)L(4,V-224)F(15,7,4)F(11,6,4)L3(4,V-320)L3(5,V-288)F(8,6,4)F(12,7,4)F(13,7,5)F(9,6,5)L(4,V+64)L3(5,V+96)A3(6,1,5) \
A(5,3,5)A(7,0,4)A(4,2,4)F(10,4,5)L3(4,V+160)L3(5,V+128)F(14,7,6)A(3,3,4)A3(1,1,4)Lb(4,V-64)A3(6,0,5)A(2,2,5)K(0,Y+100)F(11,2,3)F(15,6,1)L(3,V+0) \
L(1,V-32)K(5,W+36)Kd(6,W+4)F(12,5,4)F(13,5,1)F(9,6,1)F(8,6,4)K(1,Y+96)L(4,V+32)K(2,Y+68)F(14,5,3)F(10,6,3)F(11,6,4)F(15,5,4)K(3,Y+64)
#define Gzn(V,W,Y) \
L3(4,V-192)L(5,V-160)U(6,3,5)U(5,1,5)U(7,0,4)U3(4,2,4)Fn(12,7,5)Fn(8,4,6)Lb(4,V-128)Lb(5,V-96)U(6,2,4)U(7,3,5)Fn(9,6,7)U(4,0,4)K(6,W+0)K(7,W+32)U(5,1,5) \
Fn(13,4,5)L(4,V-256)F(14,7,4)F(10,6,4)L(4,V-224)F(15,7,4)F(11,6,4)L3(4,V-320)L3(5,V-288)F(8,6,4)F(12,7,4)F(13,7,5)F(9,6,5)L(4,V+64)L3(5,V+96)U3(6,1,5) \
U(5,3,5)U(7,0,4)U(4,2,4)Fn(10,4,5)L3(4,V+160)L3(5,V+128)Fn(14,7,6)U(3,3,4)U3(1,1,4)Lb(4,V-64)U3(6,0,5)U(2,2,5)K(0,Y+100)Fn(11,2,3)Fn(15,6,1)L(3,V+0) \
L(1,V-32)K(5,W+36)Kd(6,W+4)F(12,5,4)F(13,5,1)F(9,6,1)F(8,6,4)K(1,Y+96)L(4,V+32)K(2,Y+68)F(14,5,3)F(10,6,3)F(11,6,4)F(15,5,4)K(3,Y+64)
#define PART(d,z) "vaddps " #z "(%r11),%ymm" #d ",%ymm" #d "\n"
#define PART5(d,z) "vaddps -276544+" #z "(%r11),%ymm" #d ",%ymm" #d "\n"
#define TO_C(d,o) "vmovntps %ymm" #d "," #o "(%rbx)\n"
#define LAST0(e,d,a,r,z,o) e "vmovaps %ymm" #d "," #a #r "\n"
#define LAST1(e,d,a,r,z,o) PART(d,z) "vmovaps %ymm" #d "," #a #r "\n"
#define LAST2(e,d,a,r,z,o) "vmovaps %ymm" #d "," #a #r "\n" PART(d,z) TO_C(d,o)
#define LAST3(e,d,a,r,z,o) PART(d,z) PART5(d,z) TO_C(d,o)
#define LAST4(e,d,a,r,z,o) PART(d,z) TO_C(d,o)
#define TWO_IN "mov 8(%rsp),%r11\npush %rbx\nmov 24(%rsp),%rbx\n"
#define TWO_ON "add $256,%r11\nadd $4096,%rbx\n"
#define LOOP_ADD(NM,PRE,FL,FS,INC,POP) ".p2align 7\n" NM ":\n" PRE \
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill " FL ",1,0xcc\n1:\nmovl $8,%eax\n"K(0,68)K(1,100)K(2,96)Kd(3,64)"2:\n" \
Ga(0,0,8)Gan(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Gan(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 11,1,0x90\n3:\n" \
L3(4,1344)L3(5,1376)U3(6,0,4)U(7,2,5)U(4,1,4)U(5,3,5)Fn(12,4,7)"prefetcht0 320(%rdx)\n"L(4,1408)L3(7,1440)"prefetcht0 256(%rdx)\n"Fn(8,6,5)U3(5,2,7) \
U(6,1,4)Fn(13,6,5)U3(5,0,4)L(6,1312)U(4,3,7)L(7,1280)Fn(9,5,4)P3(12,128)Kd(4,24)Kd(5,56)F(10,4,7)F(11,4,6)F(14,5,7)L3(7,1248)F(15,5,6)L(6,1216)F(12,5,6) \
F(13,5,7)L(5,1632)F(8,4,6)U(6,3,5)U3(5,2,5)F(9,4,7)"prefetcht0 448(%rdx)\n"L3(4,1600)U(7,0,4)Fn(10,7,6)U3(6,1,4)L(7,1664)L3(4,1696)U3(3,3,4)U(1,1,7) \
U(2,2,4)Pb(8,0)Fn(15,1,2)U3(4,0,7)L(1,1472)Kd(2,60)L(0,1504)F(12,2,1)Kd(7,28)F(8,7,1)P(13,160)P(14,192)L3(1,1568)Fn(14,6,5)L(5,1536)F(11,7,1)Nd(6,64) \
P3(9,32)P3(10,64)FS("{disp32} ",8,0,(%rdx),0,0)F(9,7,0)F(13,2,0)FS("{vex3} {disp32} ",9,32,(%rdx),32,32)FS("",12,128,(%rdx),128,2048)N(0,0)F(15,2,1)Fn(11,4,3)Nb(1,32)Xd(3,12)Xd(4,8)FS("",13,160,(%rdx),160,2080)"prefetcht0 384(%rdx)\n"U(9,1,4) \
U(8,0,4)F(14,2,5)F(10,7,5)U3(13,1,3)FS("{disp32} ",10,64,(%rdx),64,64)U3(10,6,4)P(15,224)FS("",14,192,(%rdx),192,2112)U3(14,6,3)N3(2,96)U(12,0,3)P3(11,96)FS("",15,224,(%rdx),224,2144)FS("{disp32} ",11,96,(%rdx),96,96)U(11,2,4)U(15,2,3) \
"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n"INC "decl %r9d\njne 1b\n" POP "ret\n"
#define LOOP_U3(NM,PRE,FL,FS,INC,POP) ".p2align 7\n" NM ":\n" PRE \
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1) \
"lea 136704(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill " FL ",1,0xcc\n1:\nmovl $8,%eax\n"K(0,100)K(1,96)K(2,68)K(3,64)"2:\n" \
Gzn(0,0,8)Gz(512,8,16)Gzn(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 2,1,0x90\n3:\n" \
L3(4,1344)"prefetchw 68608(%rdx)\n"A(5,0,4)L3(6,1376)A3(7,3,6)A3(6,1,6)A(4,2,4)F(12,5,6)F(8,4,7)L3(5,1440)L(6,1408)A(4,1,5)A(7,3,5)A(5,2,6)F(9,5,7) \
L(5,1216)L3(7,1280)A(6,0,6)F(13,6,4)K(4,56)F(14,4,7)K(6,24)F(12,4,5)F(10,6,7)F(8,6,5)L3(7,1248)L3(5,1312)F(15,4,5)F(11,6,5)F(13,4,7)F(9,6,7)L3(5,1632) \
A3(4,3,5)L3(6,1600)A(7,1,5)A3(5,2,6)F(10,5,4)A(4,0,6)L3(5,1696)A3(6,3,5)A(3,1,5)Kd(1,28)"prefetcht0 68608(%r10)\n"K(5,60)"prefetcht0 68672(%r10)\n" \
F(14,4,7)L3(4,1664)A(7,2,4)F(11,7,6)L3(2,1472)L3(6,1536)F(12,5,2)F(10,1,6)F(8,1,2)A3(7,0,4)L(2,1568)F(15,7,3)L3(0,1504)Pd(8,0)F(15,5,2)P(12,128) \
G(4,68384)G(3,68352)F(13,5,0)F(14,5,6)F(9,1,0)A(7,3,8)G(5,68512)Q(8,0)A(6,3,8)G(0,68480)"prefetcht0 68736(%r10)\n"Td(8,0)A(3,0,12)Pb(9,32)FS("",6,68352,(%r10),0,0) \
Q(12,128)A(6,4,9)"prefetcht0 68800(%r10)\n"Q(9,32)T(12,128)"prefetchw 64(%rdx)\n"P(10,64)F(11,1,2)S3(3,68480)A(1,4,9)FS("",1,68384,(%r10),32,32)P(13,160)S(7,68352) \
A(2,5,13)P(11,96)"prefetchw 68672(%rdx)\n"Q(13,160)A(3,0,12)G(4,68416)A(1,4,10)FS("",3,68480,(%r10),128,2048)T(9,32)S(1,68416)G(7,68448)A(0,5,13)A(3,7,11)Q(10,64) \
G(1,68544)"prefetcht0 576(%r10)\n"S(2,68512)Nb(5,32)Q(11,96)A(2,7,11)T(13,160)P(15,224)FS("",2,68448,(%r10),96,96)S(3,68448)FS("",0,68512,(%r10),160,2080)A(7,4,10)P3(14,192)Xd(2,12) \
G(3,68576)A(0,3,15)FS("",7,68416,(%r10),64,64)Q(15,224)S3(0,68576)Nb(4,0)A(7,1,14)X(0,8)S3(6,68384)Q(14,192)"prefetcht0 320(%r10)\n"N3(6,64)U(8,4,0)S3(7,68544)T(10,64) \
T(15,224)Nd(7,96)A(3,3,15)U3(10,6,0)T(14,192)Td(11,96)A(1,1,14)U(13,5,2)U3(14,6,2)FS("",3,68576,(%r10),224,2144)U(11,7,0)U(12,4,2)U3(15,7,2)U(9,5,0)FS("",1,68544,(%r10),192,2112) \
"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""add $256,%r10\n"INC "decl %r9d\njne 1b\n" POP "ret\n"
__asm__(".text\n"
".p2align 7\np128_store:\n"
"add $320,%rdi\n"O(8)O(12)O(9)O(13)O(10)O(14)O(11)O(15)".byte 0xe9\n.long 1f-.-4\n.fill 111,1,0xcc\n1:\nmovl $8,%eax\n"K(0,100)K(1,96)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)"4:\n"Gsn(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gsn(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 6,1,0x90\n3:\n"
L(4,1344)L(5,1376)U(6,1,5)U3(7,2,4)U(5,3,5)U(4,0,4)Fn(8,7,5)Fn(12,4,6)L(5,1408)L3(7,1440)U(4,2,5)U3(6,1,7)U(5,0,5)Fn(13,5,6)K(5,56)Kd(6,24)
"prefetcht0 320(%rdx)\n"U3(7,3,7)Fn(9,4,7)L(4,1280)F(10,6,4)L(7,1312)F(11,6,7)F(15,5,7)L(7,1216)F(12,5,7)F(14,5,4)L3(4,1248)F(13,5,4)F(9,6,4)L3(5,1632)
L(4,1600)F(8,6,7)U3(6,2,4)U(7,1,5)"prefetcht0 384(%rdx)\n"U(5,3,5)Fn(10,6,5)L3(5,1696)L(6,1568)U(4,0,4)U3(3,3,5)Fn(14,4,7)U3(4,1,5)Kd(7,60)K(1,28)
L3(5,1664)U(2,2,5)Fn(11,2,3)F(11,1,6)F(15,7,6)L3(2,1472)L3(3,1536)L3(6,1504)U(0,0,5)F(8,1,2)F(14,7,3)F(9,1,6)F(12,7,2)
F(10,1,3)F(13,7,6)Fn(15,0,4)
"add $-14336,%rdi\nadd $128,%rcx\nadd $256,%rdx\nmovl $8,%eax\n"K(0,100)K(1,96)K(2,68)Kd(3,64)Gm(0,0,8)"decl %r9d\njne 4b\nret\n"
LOOP_ADD("p128_add","","79",LAST0,"","") LOOP_U3("p128_u3","","74",LAST0,"","")
LOOP_ADD("p128_add1",TWO_IN,"68",LAST1,TWO_ON,"pop %rbx\n") LOOP_U3("p128_u31",TWO_IN,"63",LAST1,TWO_ON,"pop %rbx\n")
LOOP_ADD("p128_add2",TWO_IN,"68",LAST2,TWO_ON,"pop %rbx\n") LOOP_U3("p128_u32",TWO_IN,"63",LAST2,TWO_ON,"pop %rbx\n")
LOOP_ADD("p128_add3",TWO_IN,"68",LAST3,TWO_ON,"pop %rbx\n") LOOP_U3("p128_u33",TWO_IN,"63",LAST3,TWO_ON,"pop %rbx\n")
LOOP_ADD("p128_add4",TWO_IN,"68",LAST4,TWO_ON,"pop %rbx\n") LOOP_U3("p128_u34",TWO_IN,"63",LAST4,TWO_ON,"pop %rbx\n")
);
#undef Qd
#undef L
#undef N
#undef G
#undef K
#undef X
#undef A
#undef U
#undef F
#undef P
#undef Q
#undef S
#undef T
#undef R
#undef Gs
#undef Gsn
#undef Gan
#undef Gzn
#undef Fn
#undef O
#undef Gm
#undef M
#undef Ga
#undef Gz
#undef A3
#undef Kd
#undef L3
#undef Lb
#undef Ld
#undef N3
#undef Nb
#undef Nd
#undef P3
#undef Pb
#undef Pd
#undef S3
#undef Sb
#undef Sd
#undef Td
#undef U3
#undef Xd
void p128_storea(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_store");
void p128_adda(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_add");
void p128_u3a(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_u3");
typedef void Merge(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*part,float*to);
Merge p128_add1, p128_add2, p128_add3, p128_add4, p128_u31, p128_u32, p128_u33, p128_u34;
#define p128_store(B,N,C,NX,LD,A,X,I) p128_storea(B,N,C,A,X,I)
#define p128_add(B,N,C,NX,LD,A,X,I) p128_adda(B,N,C,A,X,I)
#define p128_u3(B,N,C,D,NX,LD) p128_u3a(B,N,C,A_str2,xi,64)

#define SAQ (H * H + 176)
_Static_assert(SAQ % 16 == 0, "A quadrant alignment");
_Static_assert(3*SAQ + H*H + 32 <= PBUF, "packed panel guard");
_Static_assert(sizeof POOL <= sizeof POOL4M._hp, "hugepage storage");
static inline void sa_finish(float *dst, V a, V b) {
    V t = _mm256_add_ps(a,b);
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t,1));
    _mm_storel_pi((__m64 *)dst, _mm_sub_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}
static inline void sa_twins(float *dst, float *other, V p, V q) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p,1));
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q,1));
    __m128 sums = _mm_sub_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
    _mm_storel_pi((__m64 *)dst,sums);
    _mm_storeh_pi((__m64 *)other,sums);
}
static inline void sa_twins_other(float *dst, float *other, V p, V q) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p,1));
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q,1));
    __m128 sums = _mm_sub_ps(_mm_shuffle_ps(a,b,0x8d),_mm_shuffle_ps(a,b,0xd8));
    _mm_storel_pi((__m64 *)dst,sums);
    _mm_storeh_pi((__m64 *)other,sums);
}
static inline V sa_dot(V a, V b, V c) {
    return _mm256_fmadd_ps(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void sa_s23(
        float *restrict a, float *restrict b, const float *restrict c) {
    for (int r = 0; r < H; r += 2) {
        V p[2]={0}, t[2]={0}, d[2]={0};
        _Pragma("GCC unroll 1")
        for (int j = r*H; j < (r+2)*H; j += 64) {
#define SA_S23_BLK(OFF,B) { int i=j+(OFF); \
    V x=_mm256_load_ps(c+i+16),y=_mm256_load_ps(c+i+24); \
    V u=_mm256_load_ps(b+i+16)-_mm256_load_ps(a+i+16),v=_mm256_load_ps(b+i+24)-_mm256_load_ps(a+i+24); \
    V m=x-u,n=y-v; \
    _mm256_store_ps(b+i+16,u); _mm256_store_ps(b+i+24,v); \
    _mm256_store_ps(a+i+16,m); _mm256_store_ps(a+i+24,n); \
    t[B]=sa_dot(x,y,t[B]); d[B]=sa_dot(u,v,d[B]); p[B]=sa_dot(m,n,p[B]); \
    _Pragma("GCC unroll 2") \
    for (int h=i; h<i+16; h+=8) { \
        V w=_mm256_load_ps(b+h)-_mm256_load_ps(a+h); \
        _mm256_store_ps(b+h,w); _mm256_store_ps(a+h,_mm256_load_ps(c+h)-w); } }
            SA_S23_BLK(0,0)
            SA_S23_BLK(32,1)
#undef SA_S23_BLK
        }
        sa_finish(POOL.x7+r,p[0]+p[1],_mm256_setzero_ps());
        sa_twins_other(xi+r,POOL.x4+r,d[0]+d[1],t[0]+t[1]);
    }
}
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void sa_tail(const float *restrict a12, float *restrict s2) {
    for (int r=0; r<H; r+=2) {
        V p[2]={0}, q[2]={0};
        _Pragma("GCC unroll 1")
        for(int j=r*H;j<(r+2)*H;j+=64) {
#define SA_TAIL_BLK(OFF,B) { int i=j+(OFF); \
    V u=_mm256_load_ps(a12+i+16),v=_mm256_load_ps(a12+i+24); \
    V f=u-_mm256_load_ps(s2+i+16),g=v-_mm256_load_ps(s2+i+24); \
    _mm256_store_ps(s2+i+16,f); _mm256_store_ps(s2+i+24,g); \
    p[B]=sa_dot(u,v,p[B]); q[B]=sa_dot(f,g,q[B]); \
    for(int h=i; h<i+16; h+=8) \
        _mm256_store_ps(s2+h,_mm256_load_ps(a12+h)-_mm256_load_ps(s2+h)); }
                SA_TAIL_BLK(0,0)
    SA_TAIL_BLK(32,1)
#undef SA_TAIL_BLK
        }
        sa_twins(POOL.x2+r,xi+r,(p[0]+p[1]),(q[0]+q[1]));
    }
}

#define TOP4(P,Q,R,T) do { const V sq_=_mm256_fmadd_ps(T,T,_mm256_fmadd_ps(R,R,_mm256_fmadd_ps(Q,Q,_mm256_mul_ps(P,P)))); top=_mm256_max_epu32(top,_mm256_castps_si256(sq_)); all=_mm256_add_ps(all,sq_); } while (0)
struct seen { uint32_t top; float all; };
static inline __attribute__((always_inline)) uint32_t top_lane(__m256i m) {
    __m128i h=_mm_max_epu32(_mm256_castsi256_si128(m),_mm256_extracti128_si256(m,1));
    h=_mm_max_epu32(h,_mm_shuffle_epi32(h,0x4e)); h=_mm_max_epu32(h,_mm_shuffle_epi32(h,0xb1));
    return (uint32_t)_mm_cvtsi128_si32(h);
}
static inline int sa_base(int i,int h) {
    return ((i>>7)*2+(h>>7))*SAQ+(i&126)*H+(i&1)*8+((h&64)?0:16);
}
static inline __attribute__((always_inline)) void put_sa(float (*S)[PBUF],int o,V a,V b,V c,V d) {
    V u=c+d, v=u-a;
    _mm256_store_ps(S[QA0]+o,u);
    _mm256_store_ps(S[QA1]+o,v);
    _mm256_store_ps(S[QA2]+o,a-c);
    _mm256_store_ps(S[QA3]+o,b-v);
    _mm256_store_ps(S[QA4]+o,d);
    _mm256_store_ps(S[QA5]+o,a);
    _mm256_store_ps(S[QA6]+o,b);
}

#define ONE_SIGN(w,k) ((w)>>(k)&1u)<<31
#define FOUR_SIGNS(w,k) ONE_SIGN(w,k), ONE_SIGN(w,k+1), ONE_SIGN(w,k+2), ONE_SIGN(w,k+3)
#define SIGNS_32(w) FOUR_SIGNS(w,0), FOUR_SIGNS(w,4), FOUR_SIGNS(w,8), FOUR_SIGNS(w,12), FOUR_SIGNS(w,16), FOUR_SIGNS(w,20), FOUR_SIGNS(w,24), FOUR_SIGNS(w,28)
static const uint32_t turn[384] __attribute__((aligned(64))) = {SIGNS_32(0x3bb81592u), SIGNS_32(0x9e64402bu), SIGNS_32(0x33aa7bd5u), SIGNS_32(0xa817ab32u), SIGNS_32(0xb2cbac9au), SIGNS_32(0xaa58c525u), SIGNS_32(0x75c646afu), SIGNS_32(0x57065f08u), SIGNS_32(0x9fe100e7u), SIGNS_32(0x16dbd04bu), SIGNS_32(0x2d6b4906u), SIGNS_32(0xc7a543e2u)};
#define TURN_8(k) _mm256_load_ps((const float *)turn+(k))
#define TURN_1(k) _mm256_broadcast_ss((const float *)turn+(k))
static inline __attribute__((always_inline)) float added(V x) {
    __m128 h=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    h=_mm_add_ps(h,_mm_movehl_ps(h,h)); return _mm_cvtss_f32(_mm_add_ss(h,_mm_movehdup_ps(h)));
}
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O3"))) struct seen packed_sums_a(const float *restrict X, int ld, float (*restrict S)[PBUF]) {
    enum { s=512, q=256*s };
    const V z=_mm256_setzero_ps();
    __m256i top=_mm256_setzero_si256(); V all=_mm256_setzero_ps();
    float *restrict o0=S[QA0], *restrict o1=S[QA1], *restrict o2=S[QA2], *restrict o3=S[QA3], *restrict o4=S[QA4], *restrict o5=S[QA5], *restrict o6=S[QA6];
    (void)ld;
    _Pragma("GCC unroll 2") for (int low=0; low<2; ++low) for (int i=low*H; i<(low+1)*H; i+=2) for (int n=0; n<4; ++n) {
        const int h=n*64^64, base=sa_base(i,h), two=low && n<2;
        const float *x=X+(size_t)i*s+h, *f=X+(size_t)(i+2+(n>>1))*s+(n&1)*256;
        if (!h) {
            V e[7]={z,z,z,z,z,z,z};
            for (int c=0; c<64; c+=8) {
                const int k=base+4*c;
                const float *w=x+c;
                const V t0_=TURN_8(c), t1_=TURN_8(c+128), t2_=TURN_8(c+256);
#define ONE(P) (two ? _mm256_add_ps(_mm256_xor_ps(t0_,_mm256_loadu_ps(P)),_mm256_xor_ps(t1_,_mm256_loadu_ps((P)+128))) : _mm256_xor_ps(t0_,_mm256_loadu_ps(P)))
#define FAR(P) (two ? _mm256_add_ps(_mm256_xor_ps(t2_,_mm256_loadu_ps(P)),_mm256_loadu_ps((P)+128)) : _mm256_xor_ps(t2_,_mm256_loadu_ps(P)))
                if (i<254) _Pragma("GCC unroll 2") for (int u=0; u<32; u+=16) { _mm_prefetch((const char *)(f+4*c+u),_MM_HINT_T1); _mm_prefetch((const char *)(f+4*c+u+q),_MM_HINT_T1); }
#define TWO(K,O,P,R) do { _mm256_store_ps(O+k,P); _mm256_store_ps(O+k+8,R); e[K]=sa_dot(P,R,e[K]); __asm__ volatile("" : "+x"(e[K]) : : "memory"); } while (0)
                V c0=ONE(w+q), c1=ONE(w+q+s), d0=FAR(w+q+256), d1=FAR(w+q+s+256);
                V u0=c0+d0, u1=c1+d1;
                TWO(4,o4,d0,d1); TWO(0,o0,u0,u1);
                V a0=ONE(w), a1=ONE(w+s), t0=a0-c0, t1=a1-c1;
                TWO(2,o2,t0,t1);
                V v0=u0-a0, v1=u1-a1;
                TWO(5,o5,a0,a1); TWO(1,o1,v0,v1);
                V b0=FAR(w+256), b1=FAR(w+s+256);
                TWO(6,o6,b0,b1);
                V g0=b0-v0, g1=b1-v1;
                TWO(3,o3,g0,g1);
#undef TWO
#undef ONE
#undef FAR
            }
            float (*r1)[H+16]=low ? (float (*)[H+16])A_str2 : POOL.x1; const int l=i&(H-1);
            sa_twins(r1[0]+l,r1[1]+l,e[0],e[1]); sa_twins(r1[2]+l,r1[3]+l,e[2],e[3]); sa_twins(r1[4]+l,r1[5]+l,e[4],e[5]); sa_finish(r1[6]+l,e[6],z);
            for (int c=0; c<64; c+=8) for (int r=0; r<2; ++r) {
                const float *w=x+r*s+c;
                V a=_mm256_loadu_ps(w), b=_mm256_loadu_ps(w+256), g=_mm256_loadu_ps(w+q), d=_mm256_loadu_ps(w+q+256);
                TOP4(a,b,g,d);
            }
            continue;
        }
        for (int c=0; c<64; c+=8) {
            if (i<254) _Pragma("GCC unroll 2") for (int u=0; u<32; u+=16) { _mm_prefetch((const char *)(f+4*c+u),_MM_HINT_T1); _mm_prefetch((const char *)(f+4*c+u+q),_MM_HINT_T1); }
            _Pragma("GCC unroll 2")
            for (int r=0; r<2; ++r) {
                const float *w=x+r*s+c;
                const int k=base+4*c+8*r;
                V a=_mm256_loadu_ps(w), b=_mm256_loadu_ps(w+256), g=_mm256_loadu_ps(w+q), d=_mm256_loadu_ps(w+q+256);
                TOP4(a,b,g,d);
                const V t0=TURN_8(h+c); a=_mm256_xor_ps(t0,a); g=_mm256_xor_ps(t0,g);
                if (n<2) { const V t2=TURN_8(h+c+256); b=_mm256_xor_ps(t2,b); d=_mm256_xor_ps(t2,d); }
                if (two) { const V t1=TURN_8(h+c+128); a+=_mm256_xor_ps(t1,_mm256_loadu_ps(w+128)); b+=_mm256_loadu_ps(w+256+128); g+=_mm256_xor_ps(t1,_mm256_loadu_ps(w+q+128)); d+=_mm256_loadu_ps(w+q+256+128); }
                V u=g+d, v=u-a;
                _mm256_store_ps(o0+k,u); _mm256_store_ps(o1+k,v); _mm256_store_ps(o2+k,a-g); _mm256_store_ps(o3+k,b-v);
                _mm256_store_ps(o4+k,d); _mm256_store_ps(o5+k,a); _mm256_store_ps(o6+k,b);
            }
        }
    }
    return (struct seen){top_lane(top),added(all)};
}
#define PANEL 4240
_Static_assert(PANEL >= 4128 && PANEL % 16 == 0, "panel correction and alignment");
_Static_assert(16 * PANEL <= PBUF, "packed operand exceeds TB");
#define DOT7_LOAD(O,I) \
    "vmovaps " #O "(%[x],%[" #I "]), %%ymm10\n\t" \
    "vmovaps 32+" #O "(%[x],%[" #I "]), %%ymm11\n\t"
#define DOT7_DIFF(O,I,L) \
    "vsubps " #O "(%[" #L "],%[" #I "]), %%ymm10, %%ymm10\n\t" \
    "vsubps 32+" #O "(%[" #L "],%[" #I "]), %%ymm11, %%ymm11\n\t" \
    "vmovaps %%ymm10, " #O "(%[" #L "],%[" #I "])\n\t" \
    "vmovaps %%ymm11, 32+" #O "(%[" #L "],%[" #I "])\n\t"
#define DOT7_PLAIN(O,D) \
    DOT7_LOAD(O,i) \
    "vbroadcastss " #D "(%[a]), %%ymm12\n\t" \
    "vbroadcastss 32+" #D "(%[a]), %%ymm13\n\t" \
    DOT7_DIFF(O,i,y) DOT7_DIFF(O,i,p) \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm7\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
#define DOT7_PAIR(O,H,F,E,R,S) \
    DOT7_LOAD(O,j) \
    "vfmsub231ps %%ymm10, %%ymm11, %%ymm" #H "\n\t" \
    DOT7_DIFF(O,j,y) \
    "vfmsub231ps %%ymm10, %%ymm11, %%ymm" #F "\n\t" \
    DOT7_DIFF(O,j,p) \
    "vfmsub231ps %%ymm10, %%ymm11, %%ymm" #E "\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm" #R "\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm" #S "\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm" #R "\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm" #S "\n\t"
#define DOT7_GROUP(O,D) \
    DOT7_PLAIN(O,D) \
    "vbroadcastss 64+" #D "(%[a]), %%ymm12\n\t" \
    "vbroadcastss 96+" #D "(%[a]), %%ymm13\n\t" \
    "vbroadcastss 68+" #D "(%[a]), %%ymm14\n\t" \
    "vbroadcastss 100+" #D "(%[a]), %%ymm15\n\t" \
    DOT7_PAIR(128+O,0,2,4,6,8) \
    DOT7_PAIR(192+O,1,3,5,7,9) \
    DOT7_PLAIN(256+O,4+D)
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void packed_t23(
        float *x, float *y, float *p, float *bias, const float *left, float *out) {
    for (long half=0; half<2; ++half) {
        long i=256, j=192*half+256;
        const float *a=left;
        __asm__ volatile(
            "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
            "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
            "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
            "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
            "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
            "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
            "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
            "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
            "vxorps %%ymm8, %%ymm8, %%ymm8\n\t"
            "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
            ".p2align 5\n\t1:\n\t"
            DOT7_GROUP(-256,0)
            "addq $8, %[a]\n\t"
            "addq $512, %[j]\n\t"
            "addq $512, %[i]\n\t"
            DOT7_GROUP(-256,0)
            "addq $8, %[a]\n\t"
            "addq $512, %[j]\n\t"
            "addq $512, %[i]\n\t"
            DOT7_GROUP(-256,0)
            "addq $8, %[a]\n\t"
            "addq $512, %[j]\n\t"
            "addq $512, %[i]\n\t"
            DOT7_GROUP(-256,0)
            "addq $8, %[a]\n\t"
            "addq $512, %[j]\n\t"
            "addq $512, %[i]\n\t"
            "testl $1536, %k[i]\n\tjnz 1b\n\t"
            "addq $96, %[a]\n\t"
            "cmpq $16640, %[i]\n\tjnz 1b\n\t"
            "vmovaps %%ymm0, 16384(%[x])\n\t"
            "vmovaps %%ymm1, 16416(%[x])\n\t"
            "vmovaps %%ymm2, (%[f])\n\t"
            "vmovaps %%ymm3, 32(%[f])\n\t"
            "vmovaps %%ymm4, (%[e])\n\t"
            "vmovaps %%ymm5, 32(%[e])\n\t"
            "vmovaps %%ymm6, (%[c])\n\t"
            "vmovaps %%ymm7, 32(%[c])\n\t"
            "vmovaps %%ymm8, 128(%[c])\n\t"
            "vmovaps %%ymm9, 160(%[c])\n\t"
            : [i]"+&r"(i), [j]"+&r"(j), [a]"+&r"(a)
            : [x]"r"(x+16*half), [y]"r"(y+16*half), [p]"r"(p+16*half),
              [f]"r"(bias+16*half), [e]"r"(ne_buf+16*half), [c]"r"(out+16*half)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
    }
}
#undef DOT7_GROUP
#undef DOT7_PAIR
#undef DOT7_PLAIN
#undef DOT7_DIFF
#undef DOT7_LOAD

static inline __attribute__((always_inline)) void plus(float *d, const float *a, int n) { for (int i=0; i<n; i+=8) _mm256_store_ps(d+i,_mm256_load_ps(d+i)+_mm256_load_ps(a+i)); }
static inline __attribute__((always_inline)) void minus(float *d, const float *a, int n) { for (int i=0; i<n; i+=8) _mm256_store_ps(d+i,_mm256_load_ps(d+i)-_mm256_load_ps(a+i)); }
static inline __attribute__((always_inline)) void from(float *d, const float *a, int n) { for (int i=0; i<n; i+=8) _mm256_store_ps(d+i,_mm256_load_ps(a+i)-_mm256_load_ps(d+i)); }
#define BOTH_ROWS(F,c,n) do { F(c,n,32); F((c)+32,n,32); } while (0)
static float bias5[4][32] BUF;
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2"))) void packed256(
    float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi) {
    float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;
    float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;
    float *c12=C+RT, *c21=C+DN, *c22=c21+RT, *x1=(float *)p1xi;
    float *x3=A_str2+(p1xi-POOL.x1[0]);
    x1[0]=x1[1]=x3[0]=x3[1]=0;
    for (int k=3; k>=0; --k) {
        float *p=B+k*PANEL;
        first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL); BOTH_ROWS(minus,C+CP(k),p+4096);
        p128_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63);
    }
    for (int k=3; k>=0; --k) {
        float *t=b12+k*PANEL;
        first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL); BOTH_ROWS(minus,c22+CP(k),ny[k]); memcpy(bias5[k],ny[k],128);
        p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,x3+2,63);
    }
    sa_s23(a11,a21,a22); POOL.x7[0]=POOL.x7[1]=0;
    for (int k=0; k<4; ++k) {
        packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a11,c21+CP(k)); BOTH_ROWS(minus,c21+CP(k),ne_buf);
        from(ny[k],B+k*PANEL+4096,32); plus(ny[k],bias5[k],32); plus(ny[k],ne_buf,32); minus(b22+k*PANEL+4096,ne_buf,32);
        p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a11+2*H,POOL.x7+2,63);
    }
    plus(xi,x1,H); plus(xi,x3,H); plus(xi,POOL.x7,H);
    for (int k=3; k>=0; --k)
        p128_u3a(b12+k*PANEL,ny[k],C+CP(k),a21,xi,64);
    sa_tail(a12,a21); minus(xi,POOL.x7,H); plus(POOL.x2,x1,H); minus(POOL.x4,x3,H);
    for (int k=0; k<4; ++k) {
        float *p=b22+k*PANEL;
        p128_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,a21,xi,64);
    }
    for (int k=0; k<4; ++k) {
        float *p=b21+k*PANEL;
        first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); BOTH_ROWS(plus,C+CP(k),B+k*PANEL+4096);
        plus(p+4096,B+k*PANEL+4096,32); minus(ny[k],bias5[k],32);
        p128_add(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:b12+3*PANEL,32,a12+2*H,POOL.x2+2,63);
    }
    for (int k=3; k>=0; --k)
        p128_add(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64);
}
static inline __attribute__((always_inline)) void two_rows(float *c, const float *part, float *to, const int kind) {
    for (int r=0; r<2; ++r) for (int x=0; x<32; x+=8) {
        const int k=r*32+x;
        V v=_mm256_load_ps(c+k)+_mm256_load_ps(part+k);
        if (kind==3) v+=_mm256_load_ps(part+k-PBUF);
        if (kind==1) _mm256_store_ps(c+k,v); else _mm256_stream_ps(to+r*512+x,v);
    }
}
static inline __attribute__((always_inline)) void merge256(
    float *A, float *B, float *C, const float *p1xi,
    const int kind, const float *part, float *to, Merge *add, Merge *u3) {
    float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;
    float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;
    float *c12=C+RT, *c21=C+DN, *c22=c21+RT, *x1=(float *)p1xi;
    float *x3=A_str2+(p1xi-POOL.x1[0]);
    x1[0]=x1[1]=x3[0]=x3[1]=0;
    for (int k=3; k>=0; --k) {
        float *p=B+k*PANEL;
        first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL); BOTH_ROWS(minus,C+CP(k),p+4096);
        p128_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63);
    }
    for (int k=3; k>=0; --k) {
        float *t=b12+k*PANEL;
        first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL); BOTH_ROWS(minus,c22+CP(k),ny[k]); memcpy(bias5[k],ny[k],128);
        p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,x3+2,63);
    }
    sa_s23(a11,a21,a22); POOL.x7[0]=POOL.x7[1]=0;
    for (int k=0; k<4; ++k) {
        packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a11,c21+CP(k)); BOTH_ROWS(minus,c21+CP(k),ne_buf);
        from(ny[k],B+k*PANEL+4096,32); plus(ny[k],bias5[k],32); plus(ny[k],ne_buf,32); minus(b22+k*PANEL+4096,ne_buf,32);
        p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a11+2*H,POOL.x7+2,63);
    }
    plus(xi,x1,H); plus(xi,x3,H); plus(xi,POOL.x7,H);
    for (int k=3; k>=0; --k)
        u3(b12+k*PANEL,ny[k],C+CP(k),a21,xi,64,part+DN+RT+CP(k),to+128*512+128+32*k);
    sa_tail(a12,a21); minus(xi,POOL.x7,H); plus(POOL.x2,x1,H); minus(POOL.x4,x3,H);
    for (int k=0; k<4; ++k) {
        float *p=b22+k*PANEL;
        add(p,p+4096,c12+CP(k),a21,xi,64,part+RT+CP(k),to+128+32*k);
    }
    for (int k=0; k<4; ++k) {
        float *p=b21+k*PANEL;
        first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); BOTH_ROWS(plus,C+CP(k),B+k*PANEL+4096);
        plus(p+4096,B+k*PANEL+4096,32); minus(ny[k],bias5[k],32);
        two_rows(C+CP(k),part+CP(k),to+32*k,kind);
        add(p,p+4096,C+CP(k)+2*PAD_STRIDE,a12+2*H,POOL.x2+2,63,part+CP(k)+2*PAD_STRIDE,to+32*k+1024);
    }
    for (int k=3; k>=0; --k)
        add(b12+k*PANEL,ny[k],c21+CP(k),a22,POOL.x4,64,part+DN+CP(k),to+128*512+32*k);
}
#define MERGE(K) static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2"))) void merge256_##K( \
    float *A, float *B, float *C, const float *p1xi, const float *part, float *to) { merge256(A,B,C,p1xi,K,part,to,p128_add##K,p128_u3##K); }
MERGE(1) MERGE(2) MERGE(3) MERGE(4)
#undef MERGE

static __attribute__((noinline,noclone,hot,aligned(64),optimize("O3"))) struct seen pack_right(const float *restrict X, float (*restrict S)[PBUF]) {
    enum { s=512, q=256*s, W=1 };
    __m256i top=_mm256_setzero_si256(); V all=_mm256_setzero_ps();
    float *restrict o0=S[QB0], *restrict o1=S[QB1], *restrict o2=S[QB2], *restrict o3=S[QB3], *restrict o4=S[QB4], *restrict o5=S[QB5], *restrict o6=POOL.b22;
#define SIX(o,a,b,c,d) do { const int k_=(o); V t1=b-a, t2=d-t1; _mm256_store_ps(o0+k_,t1); _mm256_store_ps(o1+k_,t2); _mm256_store_ps(o2+k_,d-b); \
    _mm256_store_ps(o3+k_,c-t2); _mm256_store_ps(o4+k_,a); _mm256_store_ps(o5+k_,c); _mm256_store_ps(o6+k_,d); } while (0)
    for (int m=0; m<2; ++m) for (int i0=0; i0<64; i0+=2*W) {
        const int nx=i0+2*W, pf=nx<64 || !m;
        const float *N=X+(size_t)(nx<64 ? m*H+nx : H)*s;
        int n=0;
        for (int c=0; c<4; ++c) for (int i=i0; i<nx; i+=2, ++n) {
            const float *x=X+(size_t)(m*H+i)*s+c*32, *y=x+64*s, *f=N+(size_t)(n<2*W ? n : 64-2*W+n)*s;
            for (int g=0; g<2; ++g) _Pragma("GCC unroll 8") for (int e=0; e<8; ++e) {
                const float *p=e<4 ? y+g*s+8*e : x+g*16+(e&1)*s+(e&2)*4;
                const int l=g*64+8*e, o=m*8*PANEL+i*64+c*PANEL+l;
                if (pf) _Pragma("GCC unroll 2") for (int u=0; u<32; u+=16) { _mm_prefetch((const char *)(f+l*4+u),_MM_HINT_T1); _mm_prefetch((const char *)(f+l*4+u+q),_MM_HINT_T1); }
                V a=_mm256_loadu_ps(p), b=_mm256_loadu_ps(p+256), d=_mm256_loadu_ps(p+q), t=_mm256_loadu_ps(p+q+256);
                TOP4(a,b,d,t);
                const int row=m*H+i+(e<4 ? 64+g : e&1);
                const V z0=TURN_1(row); a=_mm256_xor_ps(z0,a); b=_mm256_xor_ps(z0,b);
                if (!m) { const V z2=TURN_1(row+256); d=_mm256_xor_ps(z2,d); t=_mm256_xor_ps(z2,t); }
                SIX(o,a,b,d,t);
                p+=H;
                V a2=_mm256_loadu_ps(p), b2=_mm256_loadu_ps(p+256), d2=_mm256_loadu_ps(p+q), e2=_mm256_loadu_ps(p+q+256);
                TOP4(a2,b2,d2,e2);
                a2=_mm256_xor_ps(z0,a2); b2=_mm256_xor_ps(z0,b2);
                if (!m) { const V z2=TURN_1(row+256); d2=_mm256_xor_ps(z2,d2)-d; e2=_mm256_xor_ps(z2,e2)-t; a2-=a; b2-=b; }
                SIX(o+4*PANEL,a2,b2,d2,e2);
            }
        }
    }
#undef SIX
    return (struct seen){top_lane(top),added(all)};
}
static float whole_c[512*512] __attribute__((aligned(64)));
_Static_assert(QA5==QA2+1, "P5 lies one place before U2");
_Static_assert((offsetof(__typeof__(POOL4M.s),b22)-offsetof(__typeof__(POOL4M.s),q)-13*sizeof POOL.q[0])%4096==0, "place of B22");
static float even_a[512*512] __attribute__((aligned(64))), even_b[512*512] __attribute__((aligned(64)));
static __attribute__((noinline, cold)) void times_power(float *restrict d, const float *restrict x, int k) {
    const __m256 f=_mm256_castsi256_ps(_mm256_set1_epi32((127+k)<<23));
    for(size_t i=0;i<(size_t)512*512;i+=8) _mm256_store_ps(d+i,_mm256_mul_ps(f,_mm256_loadu_ps(x+i)));
}
static inline __attribute__((always_inline)) int plain_only(uint32_t a, uint32_t b) {
    return a-(1u<<23)>=0x7f000000u || b-(1u<<23)>=0x7f000000u || (a>>23)+(b>>23)-164u>180u;
}
static inline __attribute__((always_inline)) float value(uint32_t x) { return _mm_cvtss_f32(_mm_castsi128_ps(_mm_cvtsi32_si128((int)x))); }
static inline __attribute__((always_inline)) int near(struct seen a, struct seen b) {
    const uint32_t low=39u<<23, high=215u<<23;
    const double both=(double)a.all+b.all, most=.6*2*(512*512/4);
    return a.top-low<high-low && b.top-low<high-low && a.top-b.top+(3u<<21)<=(3u<<22) && both*both<=most*most*((double)value(a.top)*value(b.top));
}
static __attribute__((noinline, cold)) uint32_t largest(const float *x) {
    __m256i m=_mm256_setzero_si256();
    for(size_t i=0;i<(size_t)512*512;i+=8) m=_mm256_max_epu32(m,_mm256_and_si256(_mm256_set1_epi32(0x7fffffff),_mm256_loadu_si256((const __m256i *)(x+i))));
    return top_lane(m);
}
static __attribute__((noinline, cold)) double mean_square(const float *x, uint32_t top) {
    const __m256d f=_mm256_set1_pd(1.0/value(top)); __m256d s=_mm256_setzero_pd();
    for(size_t i=0;i<(size_t)512*512;i+=4) { const __m256d v=_mm256_mul_pd(f,_mm256_cvtps_pd(_mm_loadu_ps(x+i))); s=_mm256_fmadd_pd(v,v,s); }
    const __m128d h=_mm_add_pd(_mm256_castpd256_pd128(s),_mm256_extractf128_pd(s,1));
    return _mm_cvtsd_f64(_mm_add_sd(h,_mm_unpackhi_pd(h,h)))*(1.0/(512*512));
}
static __attribute__((noinline, cold)) int powers(const float *A, const float *B) {
    const uint32_t a=largest(A), b=largest(B);
    if (plain_only(a,b)) return 1000;
    int m=((int)(a-b)+(1<<22))>>23; m=m>252?252:m<-252?-252:m;
    double r=(double)value(a)/value(b)*_mm256_cvtsd_f64(_mm256_castsi256_pd(_mm256_set1_epi64x((long long)(1023-m)<<52)));
    return mean_square(A,a)*r+mean_square(B,b)/r>2*.6 ? 1000 : m;
}
__attribute__((hot, aligned(64))) static int outer512(const float *A, const float *B, float *C) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    madvise(&POOL4M, sizeof POOL4M, MADV_HUGEPAGE);
#endif
    const struct seen a=packed_sums_a(A, 512, POOL.q), b=pack_right(B, POOL.q);
    int twice=0, m=0;
    if (__builtin_expect(!near(a,b), 0) && (m=powers(A,B))==1000) return 1;
    if (__builtin_expect(m, 0)) {
        const int p=(m+1)>>1, q=m-p;
        twice=p-q;
        times_power(even_a,A,-p); times_power(even_b,B,q);
        A=even_a; B=even_b;
        packed_sums_a(A, 512, POOL.q); pack_right(B, POOL.q);
    }
    float (*q)[PBUF]=POOL.q, *to=((uintptr_t)C&63) ? whole_c : C;
    packed256(q[QA5],q[QB4],q[Q_P],q[QB1]+3*PANEL,32,POOL.x1[5]);
    merge256_1(q[QA1],q[QB1],q[QA5],POOL.x1[1],q[Q_P],to);
    merge256_1(q[QA2],q[QB2],q[QB4],POOL.x1[2],q[QA5],to);
    merge256_2(q[QA0],q[QB0],q[QA2],POOL.x1[0],q[QB4],to+256*512+256);
    merge256_3(q[QA3],POOL.b22,q[QB2],POOL.x1[3],q[QA5],to+256);
    merge256_4(q[QA4],q[QB3],q[QA3],POOL.x1[4],q[QB4],to+256*512);
    merge256_4(q[QA6],q[QB5],q[QA4],POOL.x1[6],q[Q_P],to);
    _mm_sfence();
    if (to!=C) memcpy(C,whole_c,sizeof whole_c);
    if (__builtin_expect(twice, 0))
        for (size_t i=0; i<(size_t)512*512; i+=8) { V x=_mm256_loadu_ps(C+i); _mm256_storeu_ps(C+i,x+x); }
    return 0;
}

#endif

__attribute__((hot, aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 512) | (N ^ 512) | (K ^ 512)) == 0, 1)) {
        if (__builtin_expect(outer512(A, B, C), 0)) cj_n512_v6_fallback(A, B, C, M, N, K);
        return;
    }
#endif
    cj_n512_v6_fallback(A, B, C, M, N, K);
}

