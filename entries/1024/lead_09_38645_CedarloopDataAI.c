/* CedarloopDataAI, December 2026 (MIT). Derived from autoprize entry #34635 by saatvik-viniak; its main path, credits and licence are kept.
 * Change: products that leave the main path (operands of very different magnitude, other shapes) are accumulated in binary64. */
/* Derived from autoprize entry #29739 by saatvik-viniak; changes by saatvik-viniak: the scale check now reads every element of A and B inside the operand-sum passes, before any product runs; one-time huge-page hint for A, B and C. */
/* Derived from autoprize entry #27773 by saatvik-viniak (after #25181 SohaibAli9, #23933 tcb_dna, #23870 tugay); changes by saatvik-viniak: two-pass 4-row cmb_u3 + separated dot block in opa_raw; sums_a_raw keeps the first-consumed A sums temporal; sums_b_raw keeps the first-consumed B sums temporal; first A sum group temporal. Scale check before the paired products (as in #29318 by kamenlevi). */
/* Derived from autoprize entry #25181 by SohaibAli9 (N=1024); changes by saatvik-viniak: scratch slot order permuted, found by fresh-process timings on Zen 3. */
/* Derived from autoprize entry #25181 by SohaibAli9 (N=1024 on tugay #23870 / zmtrx #17645); changes by saatvik-viniak: the three 128-level product kernels rewritten as file-local functions with our own instruction order, combine written row by row with prefetch. */
/* Zen 3 SGEMM, N = 1024.
 * Changes by SohaibAli9 (MIT):
 * - Packed Winograd recursion: the 1024 and 512 level operand sums are written straight into the leaf's packed format, the
 *   512 level runs packed to packed and partly in place, and products stay packed until the last combine at each level.
 * - Outer product order P7, P5, P1, P6, P4, P3, P2, which needs 39 operand slots of 256 x 256.
 * - Slot order chosen so that few A, C and correction lines share an L1 set and way-predictor tag with the live B panel.
 * - Leaf loops without next-panel hints and with one 64-bit broadcast for both row corrections.
 * The 256 level engine (packed256_x1, packed_t23_x1, first panels) follows tugay #23870 on zmtrx #17645, and the leaf loops follow
 * tcb_dna #23933. sa_s312_x1 follows saatvik-viniak #16797. */
/* SPDX-License-Identifier: MIT
 * Derived from autoprize entries, all MIT-licensed:
 * tugay #23870/#12269/#5739/#5630; zmtrx #17645; Lexovian #16885/#14933/#6455;
 * tcb_dna #23933/#13254/#12357/#11847/#11220/#9129/#9058/#8983/#8691/#8540/#8467/#8401/#8290/#8230/#7829/#7360/#6991/#5892/
 *   #5821/#5762/#5635/#3515;
 * saatvik-viniak #16797/#11590/#11505/#9018/#7572/#7550/#5700/#3673;
 * apullin #14386/#13562/#11974/#9439/#8826/#8804/#7676/#7652/#5908/#5893/#5825/#5771/#5709/#5647/#5577;
 * CubeJerry #9088/#8507/#2311; zi7fa-agent #9081; antoine-olivier #6314; SohaibAli9 #22567. */
/* MIT License

Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
Copyright (c) 2026 the authors of the upstream entries credited above (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak,
apullin, CubeJerry, zi7fa-agent, antoine-olivier) and SohaibAli9

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

static __attribute__((noinline, section(".text.unlikely"))) void gemm_fallback_x1(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    /* rows of C accumulated in binary64, rounded once at the end */
    if (M <= 0 || N <= 0) return;
    const size_t cl_n = (size_t)N, cl_k = K > 0 ? (size_t)K : 0;
    for (size_t i = 0; i < (size_t)M; ++i)
        for (size_t j0 = 0; j0 < cl_n; j0 += 512) {
            double s[512]; const size_t w = cl_n - j0 < 512 ? cl_n - j0 : 512;
            for (size_t j = 0; j < w; ++j) s[j] = 0.0;
            for (size_t k = 0; k < cl_k; ++k) {
                const double x = A[i * cl_k + k]; const float *q = B + k * cl_n + j0;
                for (size_t j = 0; j < w; ++j) s[j] += x * q[j];
            }
            for (size_t j = 0; j < w; ++j) C[i * cl_n + j0 + j] = (float)s[j];
        }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#define H 128
#define PAD_STRIDE 32
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
_Static_assert(RT * sizeof(float) == 68352, "U3");
#define PBUF 68368
_Static_assert(PBUF % 16 == 0 && 2*DN <= PBUF, "PBUF");
#define SAQ (H * H + 176)
_Static_assert(SAQ % 16 == 0 && 3*SAQ + H*H + 32 <= PBUF, "SAQ");
#define PANEL 4240
_Static_assert(PANEL >= 4128 && PANEL % 16 == 0 && 16 * PANEL <= PBUF, "PANEL");
#define BUF __attribute__((aligned(64)))
#define AI static inline __attribute__((always_inline))
#define NH static __attribute__((noinline, hot, aligned(64)))
#define VL _mm256_load_ps
#define VLU _mm256_loadu_ps
#define VS _mm256_store_ps
#define VSU _mm256_storeu_ps
#define VST _mm256_stream_ps
#define VA _mm256_add_ps
#define VD _mm256_sub_ps
#define VM _mm256_mul_ps
#define PF0(p) _mm_prefetch((const char *)(p), _MM_HINT_T0)
#define PF1(p) _mm_prefetch((const char *)(p), _MM_HINT_T1)
typedef __m256 V;

/* ---- recursive packed layout: every S/T operand lives in leaf format from the moment it is formed ---- */
#define NB 39
static union {
    struct {
        float xi_[H + 8] BUF;
        float ne_[32] BUF;
        float ny_[H / 32][32] BUF;
        float as_[H * H + 64] BUF;
        float x1[7][H + 16] BUF;
        float x2[H+8] BUF, x4[H+8] BUF, x3[H+8] BUF, x7[H+8] BUF;
        float b[NB][PBUF] BUF;
    } s;
    char _hp[12582912];
} AR __attribute__((aligned(2097152)));
_Static_assert(sizeof AR.s <= sizeof AR._hp, "arena");
#define POOL   (AR.s)
#define xi     (AR.s.xi_)
#define ne_buf (AR.s.ne_)
#define ny     (AR.s.ny_)
#define A_str2 (AR.s.as_)

#define CLOB16 "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
#define ZXY(r) "vxorps %%xmm" #r ",%%xmm" #r ",%%xmm" #r "\n\t"
#define ZYY(r) "vxorps %%ymm" #r ",%%ymm" #r ",%%ymm" #r "\n\t"
#define LDY(m,r) "vmovaps " m ",%%ymm" #r "\n\t"
#define STY(r,m) "vmovaps %%ymm" #r "," m "\n\t"
#define BC(m,r) "vbroadcastss " m ",%%ymm" #r "\n\t"
#define FMA(a,b,c) "vfmadd231ps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define FNMA(a,b,c) "vfnmadd231ps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define ADDY(a,b,c) "vaddps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define SUBY(a,b,c) "vsubps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define FMA4(r0,r1,r2,r3) FMA(14,12,r0) FMA(14,13,r1) FMA(15,12,r2) FMA(15,13,r3)
#define SHUF_OP(r0,r1,t0,t1,op,d) "vshufps $0x88,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t0 "\n\tvshufps $0xdd,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t1 "\n\t" op " %%ymm" #t1 ",%%ymm" #t0 ",%%ymm" #d "\n\t"
#define HRED(r0,r1,t0,t1,t2,t3,p0,p1) "vextractf128 $1,%%ymm" #r0 ",%%xmm" #t0 "\n\tvaddps %%xmm" #t0 ",%%xmm" #r0 ",%%xmm" #t0 "\n\tvextractf128 $1,%%ymm" #r1 ",%%xmm" #t1 "\n\tvaddps %%xmm" #t1 ",%%xmm" #r1 ",%%xmm" #t1 "\n\tvshufps $0x88,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t2 "\n\tvshufps $0xdd,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t3 "\n\tvaddps %%xmm" #t3 ",%%xmm" #t2 ",%%xmm" #t2 "\n\tvmovlps %%xmm" #t2 ",(%[" #p0 "])\n\tvmovhps %%xmm" #t2 ",(%[" #p1 "])\n\t"

#define PK_ACC(R,O) "vaddps " #O "(%[out]),%%ymm" #R ",%%ymm" #R "\n\t"
#define T5_ROWS(A,Y0,Y1) BC(#A "(%[ap])",12) BC("32+" #A "(%[ap])",13) LDY(Y0,14) LDY(Y1,15) FMA(14,12,0) FMA(15,12,1) FMA(14,13,2) FMA(15,13,3)
#define T5_STD(A,O) T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])") LDY(#O "(%[ys])",8) LDY("32+" #O "(%[ys])",9) SUBY(8,14,10) SUBY(9,15,11) STY(10,#O "(%[ys])") STY(11,"32+" #O "(%[ys])")
NH void first_panel_dual_x1(float *out, float *panel, float *py, float *bias, const float *a) {
    _Pragma("GCC unroll 1")
    for (int h = 0; h < 32; h += 16) {
        const float *ap = a, *xp = panel + 32 + 4 * h, *xs = panel + h;
        float *yp = py + 32 + 4 * h, *ys = py + h;
        uint64_t gc = 8;
        __asm__ __volatile__(
            ZXY(1) ZXY(0) ZXY(2) ZXY(3) ZXY(5) ZXY(4) ZXY(7) ZXY(6)
            ".p2align 6\n\t.nops 32\n\t1:\n\t"
            T5_ROWS(64,"0(%[xp])","64(%[xp])")
            LDY("0(%[yp])",8) LDY("64(%[yp])",9) SUBY(8,14,10) SUBY(9,15,11)
            STY(10,"0(%[yp])") STY(11,"64(%[yp])")
            "vmovaps %%ymm14,%%ymm8\n\tvmovaps %%ymm15,%%ymm9\n\t"
            T5_ROWS(68,"32(%[xp])","96(%[xp])")
            LDY("32(%[yp])",12) LDY("96(%[yp])",13)
            FNMA(8,14,4) FNMA(9,15,5) SUBY(12,14,12) SUBY(13,15,13)
            FNMA(10,12,6) FNMA(11,13,7) STY(12,"32(%[yp])") STY(13,"96(%[yp])")
            T5_STD(0,0) T5_STD(4,256)
            "addq $512,%[xp]\n\taddq $512,%[yp]\n\taddq $512,%[xs]\n\taddq $512,%[ys]\n\t"
            "addq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 1b\n\taddq $96,%[ap]\n\tdecl %k[gc]\n\tjnz 1b\n\t"
            PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160)
            STY(4,"0(%[xs])") STY(5,"32(%[xs])") STY(6,"0(%[bias])") STY(7,"32(%[bias])")
            STY(0,"0(%[out])") STY(1,"32(%[out])") STY(2,"128(%[out])") STY(3,"160(%[out])")
            : [xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
            : [out]"r"(out+h),[bias]"r"(bias+h)
            : CLOB16);
    }
}
#undef T5_ROWS
#undef T5_STD

#define FP_BLK(A0,A1,D0,D1,D2,D3) BC(#A0 "(%[ap])",12) BC(#A1 "(%[ap])",13) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) FMA4(0,4,1,5) LDY(#D2 "(%[d])",14) LDY(#D3 "(%[d])",15) FMA4(2,6,3,7)
#define FP_P2(D0,D1,N0,N1,R0,R1,R2,R3,B0,B1) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) "vfnmadd231ps " #N0 "(%[d]),%%ymm14,%%ymm" #B0 "\n\t" FMA(14,12,R0) FMA(14,13,R1) "vfnmadd231ps " #N1 "(%[d]),%%ymm15,%%ymm" #B1 "\n\t" FMA(15,12,R2) FMA(15,13,R3)
NH void first_panel_x1(float *out, const float *ap, float *dst, float *bias) {
    float *d = dst + 32;
    unsigned long gc = 8;
    __asm__ __volatile__(
        ZXY(0) ZXY(1) ZXY(2) ZXY(3) ZXY(4) ZXY(5) ZXY(6) ZXY(7) ZXY(8) ZXY(9) ZXY(10) ZXY(11)
        ".p2align 6\n\t.nops 32\n\t1:\n\t"
        FP_BLK(64,96,0,64,256,320)
        FP_BLK(0,32,-128,-96,-64,-32)
        BC("68(%[ap])",12) BC("100(%[ap])",13)
        FP_P2(32,96,0,64,0,4,1,5,8,9)
        FP_P2(288,352,256,320,2,6,3,7,10,11)
        FP_BLK(4,36,128,160,192,224)
        "addq $512,%[d]\n\taddq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 1b\n\taddq $96,%[ap]\n\tdecl %k[gc]\n\tjnz 1b\n\t"
        STY(8,"0(%[bias])") STY(9,"32(%[bias])") STY(10,"64(%[bias])") STY(11,"96(%[bias])")
        STY(0,"0(%[out])") STY(1,"32(%[out])") STY(2,"64(%[out])") STY(3,"96(%[out])")
        STY(4,"128(%[out])") STY(5,"160(%[out])") STY(6,"192(%[out])") STY(7,"224(%[out])")
        : [ap]"+&r"(ap),[d]"+&r"(d),[gc]"+&r"(gc)
        : [out]"r"(out),[bias]"r"(bias)
        : CLOB16);
}
#undef FP_BLK
#undef FP_P2



#define NEXT_XI BC("8(%[x])",14) BC("12(%[x])",15)


/* tcb_dna: the same tile, also fetching every other line of q into L2; the adjacent-line prefetcher may bring the rest */
#define PFQ "prefetcht1 0(%[q])\n\tprefetcht1 128(%[q])\n\tprefetcht1 256(%[q])\n\tprefetcht1 384(%[q])\n\taddq $512,%[q]\n\t"


#define E5_ST1(R, O) STY(R, #O "(%[c])")
#define E5_STD(R, O) STY(R, #O "(%[d])")
#define E5_ADDC(R, O) "vaddps " #O "(%[c]),%%ymm" #R ",%%ymm" #R "\n\t"
#define E5_ADDD(R, O) "vaddps " #O "(%[d]),%%ymm" #R ",%%ymm" #R "\n\t"
#define EPI5_ALL(E) E(0,0) E(1,32) E(4,128) E(5,160) E(2,64) E(3,96) E(6,192) E(7,224)
#define EPI5_ADD1 EPI5_ALL(E5_ADDC) EPI5_ALL(E5_ST1)
#define U3_PAIR(R,O,S,P,HOIST) \
    LDY(#O "+68352(%[d])",12) LDY(#P "+68352(%[d])",13) ADDY(12,R,14) ADDY(13,S,15) E5_ADDD(R,O) E5_ADDD(S,P) \
    STY(14,#O "+68352(%[c])") STY(15,#P "+68352(%[c])") HOIST E5_STD(R,O) E5_STD(S,P) \
    ADDY(12,R,R) ADDY(13,S,S) STY(R,#O "+68352(%[d])") STY(S,#P "+68352(%[d])")
#define EPI_U3 EPI5_ALL(E5_ADDC) U3_PAIR(0,0,1,32,"") U3_PAIR(4,128,5,160,"") U3_PAIR(2,64,3,96,"") \
    U3_PAIR(6,192,7,224,BC("0(%[x])",14) BC("4(%[x])",15))
/* tcb_dna: the four 2x32 tiles with a searched instruction order; arithmetic and its order per value are unchanged */
#define COMMA_ ,
#define W3 "%{vex3%} "
#define W4 "%{disp32%} "
/* tcb_dna: tile loops with fixed registers: b rax, a rdx, x rdi, c rsi, ne rcx, next panel r8 (step r11), second output or second fetch rbx,
 * tiles r9, turns r10; accumulators 8..15. The last of the 32 groups is merged with the change to the next tile. */
#define L(B,o,r) "vmovaps " #B "+" #o "(%%rax),%%ymm" #r "\n\t"
#define B(O,o,r) "vbroadcastss " #O "+" #o "(%%rdx),%%ymm" #r "\n\t"
#define M(a,b,c) "vfmadd231ps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define A(a,b,c) "vaddps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define D(a,b,c) "vsubps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define P(o,p,r) "vaddps " #o "(" #p "),%%ymm" #r ",%%ymm" #r "\n\t"
#define S(o,p,r) "vmovaps %%ymm" #r "," #o "(" #p ")\n\t"
#define R(o,p,r) "vmovaps " #o "(" #p "),%%ymm" #r "\n\t"
#define Q(o,r) "vbroadcastss " #o "(%%rdi),%%ymm" #r "\n\t"
#define F(h,...) F1(h,__VA_ARGS__)
#define F1(h,...) "prefetch" #h " " #__VA_ARGS__ "\n\t"
#define IN8(x,a,b,c,d) D(x,2,a) D(x,3,b) D(x,4,c) D(x,5,d)
#define IN_ Q(0,0) Q(4,1) R(0,%%rcx,2) R(32,%%rcx,3) R(64,%%rcx,4) R(96,%%rcx,5) F(H,(%%r8,%%r11)) F(H,(%%r8)) "leaq (%%r8,%%r11,2),%%r8\n\t" IN8(0,8,9,10,11) IN8(1,12,13,14,15)
#define INC_ F(t0,(%%rsi)) F(t0,64(%%rsi)) F(t0,128(%%rsi)) F(t0,192(%%rsi))
#define T4_(PAD,G,G0,Z) "movl $8,%%r10d\n\tjmp 1f\n\t.p2align 8\n\t.nops 128+" #PAD "\n\t1:\n\t" G0(-512,0) "2:\n\t" G(-512,0,0,8) G(0,8,512,16) G(512,16,1024,24) \
    "decl %%r10d\n\tjz 3f\n\t" G(1024,24,1536,128) "addq $128,%%rdx\n\taddq $2048,%%rax\n\tjmp 2b\n\t.p2align 4,0x90\n\t3:\n\t" Z(1024,24) "addq $-14336,%%rax\n\taddq $128,%%rdx\n\t" EN_(8)
#define EN_(n) "addq $8,%%rdi\n\taddq $256,%%rsi\n\t" QS_ "leaq (%%r8,%%r11,2),%%r8\n\tmovl $" #n ",%%r10d\n\tdecl %%r9d\n\tjnz 1b\n\t"
#define TF_(NAME,INI,LOOP,QA,QV) static __attribute__((noinline, hot, aligned(256))) void NAME(const float *b, const float *ne, float *c, QA const float *next, int ldb, const float *a, const float *x, unsigned long ic) { \
    register const float *pf __asm__("r8") = next ? next : b; register unsigned long st __asm__("r11") = next ? (unsigned long)ldb * 4 : 0, n __asm__("r9") = ic, gc __asm__("r10"); const float *q = QV; b += 160; \
    __asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc) : "c"(ne), "r"(st) : CLOB16); }
#define G0(X,Y,U,V) L(X,0,4) L(X,32,5) A(5,1,6) A(4,0,7) A(4,3,4) A(5,2,5) M(6,7,12) L(X,64,6) L(X,96,7) M(5,4,8) A(7,2,4) A(6,3,5) M(4,5,9) A(7,1,4) B(Y,0,5) B(Y,32,7) A(6,0,6) M(4,6,13) \
L(X,-64,4) M(4,5,10) M(4,7,14) L(X,-32,4) M(4,5,11) M(4,7,15) L(X,-128,4) M(4,5,8) M(4,7,12) L(X,-96,4) M(4,5,9) M(4,7,13) L(X,256,4) A(4,0,5) A(4,3,4) L(X,288,6) \
A(6,1,7) A(6,2,6) M(7,5,14) L(X,320,5) L(X,352,7) A(7,2,2) A(7,1,1) M(6,4,10) B(Y,4,4) A(5,0,6) A(5,3,3) B(V,100,0) M(2,3,11) M(1,6,15) L(X,128,1) B(Y,36,3) L(X,192,2) \
L(X,224,5) L(X,160,6) M(1,3,12) M(1,4,8) M(6,4,9) M(6,3,13) B(V,96,1) M(2,4,10) M(2,3,14) B(V,64,2) M(5,4,11) M(5,3,15) B(V,68,3) 
#define H0(X,Y) B(Y,100,0) B(Y,96,1) B(Y,64,2) B(Y,68,3) 
#define Z0(X,Y) L(X,0,4) W3 L(X,32,5) W3 A(5,2,6) A(5,1,7) F(t0,256(%%rsi)) A(4,0,5) M(7,5,12) L(X,96,5) W3 L(X,64,7) A(4,3,4) M(6,4,8) W3 A(5,2,4) A(7,3,6) W3 A(5,1,5) M(4,6,9) B(Y,0,4) \
W3 A(7,0,6) M(5,6,13) B(Y,32,7) W3 L(X,-64,5) L(X,-32,6) M(5,4,10) M(5,7,14) L(X,-128,5) M(6,7,15) M(5,7,12) M(6,4,11) L(X,-96,6) M(6,4,9) M(5,4,8) L(X,256,4) A(4,0,5) \
M(6,7,13) W3 A(4,3,6) L(X,288,7) W3 A(7,2,4) M(4,6,10) W3 A(7,1,4) L(X,320,6) L(X,352,7) M(4,5,14) W3 A(6,3,4) A(7,2,5) W4 B(Y,36,3) F(t0,320(%%rsi)) W3 A(6,0,2) \
W3 A(7,1,0) L(X,192,6) M(5,4,11) L(X,128,1) W4 B(Y,4,7) M(1,3,12) L(X,160,4) M(6,7,10) W3 L(X,224,5) M(4,3,13) S(64,%%rsi,10) M(6,3,14) M(5,3,15) M(1,7,8) Q(12,6) \
W4 Q(8,3) M(5,7,11) M(4,7,9) R(64,%%rcx,1) W3 R(0,%%rcx,5) W3 S(160,%%rsi,13) S(192,%%rsi,14) S(32,%%rsi,9) S(128,%%rsi,12) S(0,%%rsi,8) F(t0,384(%%rsi)) W3 R(96,%%rcx,4) \
D(6,1,14) D(6,5,12) W3 S(96,%%rsi,11) M(0,2,15) D(3,4,11) W3 D(3,1,10) W3 S(224,%%rsi,15) W3 D(6,4,15) D(3,5,8) F(t0,448(%%rsi)) \
W3 R(32,%%rcx,7) D(3,7,9) W3 D(6,7,13) 
#undef H
#define H t0
#define QS_ ""
TF_(p128_store,IN_ INC_,T4_(1,G0,H0,Z0),,0)
#undef H
#undef QS_
#define G1(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,2,6) A(5,3,7) M(7,6,8) A(4,1,4) A(5,0,5) L(X,64,6) L(X,96,7) M(5,4,12) A(7,3,4) A(6,2,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,0,7) A(6,1,6) M(7,6,13) \
L(X,-64,6) M(6,4,10) M(6,5,14) L(X,-32,6) M(6,4,11) M(6,5,15) L(X,-128,6) L(X,-96,7) M(6,5,12) M(6,4,8) M(7,4,9) M(7,5,13) L(X,256,4) L(X,288,5) A(4,2,6) A(5,0,7) \
A(5,3,5) A(4,1,4) M(7,4,14) L(X,320,4) L(X,352,7) M(5,6,10) W3 A(7,0,0) A(4,1,1) B(Y,36,5) L(X,128,6) A(4,2,2) A(7,3,3) M(0,1,15) M(3,2,11) L(X,160,1) B(Y,4,3) B(V,96,0) \
L(X,224,4) L(X,192,2) M(6,5,12) M(6,3,8) M(1,3,9) M(1,5,13) B(V,100,1) M(2,3,10) M(2,5,14) B(V,68,2) M(4,5,15) M(4,3,11) B(V,64,3) 
#define H1(X,Y) B(Y,96,0) B(Y,100,1) B(Y,68,2) B(Y,64,3) 
#define Z1(X,Y) W3 L(X,0,4) A(4,1,5) L(X,32,6) W3 A(4,2,7) A(6,3,4) M(4,7,8) L(X,96,4) A(6,0,7) L(X,64,6) M(7,5,12) W3 A(4,3,5) A(6,2,7) M(5,7,9) A(6,1,5) B(Y,32,7) B(Y,0,6) A(4,0,4) \
M(4,5,13) L(X,-32,4) L(X,-64,5) M(5,7,14) M(5,6,10) L(X,-128,5) M(4,6,11) M(4,7,15) L(X,-96,4) M(4,7,13) M(4,6,9) M(5,6,8) M(5,7,12) L(X,288,4) L(X,256,6) A(6,1,5) \
A(4,3,7) A(6,2,6) A(4,0,4) M(7,6,10) L(X,352,6) M(4,5,14) W3 L(X,320,7) A(7,2,4) A(6,3,5) W3 A(6,0,2) L(X,128,3) B(Y,36,0) A(7,1,6) W3 L(X,160,1) M(3,0,12) B(Y,4,7) \
M(3,7,8) M(1,7,9) M(2,6,15) L(X,192,3) M(5,4,11) M(3,7,10) M(1,0,13) L(X,224,2) S(128,%%rsi,12) M(2,7,11) M(2,0,15) S(96,%%rsi,11) F(t1,384(%%rbx)) M(3,0,14) \
S(192,%%rsi,14) S(0,%%rsi,8) F(t1,128(%%rbx)) W3 S(32,%%rsi,9) W4 Q(12,6) W4 Q(8,4) F(t1,0(%%rbx)) W3 R(64,%%rcx,5) F(t0,448(%%rsi)) F(t0,384(%%rsi)) W3 S(64,%%rsi,10) \
W3 S(160,%%rsi,13) S(224,%%rsi,15) R(32,%%rcx,1) W3 R(0,%%rcx,7) F(t1,256(%%rbx)) F(t0,320(%%rsi)) D(6,7,12) D(4,7,8) F(t0,256(%%rsi)) R(96,%%rcx,2) F(H,(%%r8,%%r11)) \
D(4,2,11) D(4,1,9) W3 D(6,5,14) D(6,1,13) F(H,(%%r8)) D(6,2,15) D(4,5,10) 
#undef H
#define H t0
#define QS_ "addq $512,%%rbx\n\t"
TF_(p128_store_q,IN_ INC_,T4_(17,G1,H1,Z1),const float *qq COMMA_,qq)
#undef H
#undef QS_
#define G2(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,2,6) A(5,3,7) M(7,6,8) A(4,1,4) A(5,0,5) L(X,64,6) L(X,96,7) M(5,4,12) A(7,3,4) A(6,2,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,0,7) A(6,1,6) M(7,6,13) \
L(X,-64,6) M(6,4,10) M(6,5,14) L(X,-32,6) M(6,4,11) M(6,5,15) L(X,-128,6) L(X,-96,7) M(6,5,12) M(6,4,8) M(7,4,9) M(7,5,13) L(X,256,4) L(X,288,5) A(5,0,6) A(5,3,5) \
A(4,1,7) A(4,2,4) M(6,7,14) L(X,320,6) L(X,352,7) M(5,4,10) A(7,0,0) A(6,1,1) B(Y,36,4) L(X,128,5) A(6,2,2) A(7,3,3) M(0,1,15) M(3,2,11) L(X,160,1) B(Y,4,3) B(V,96,0) \
L(X,224,6) L(X,192,7) M(5,4,12) M(5,3,8) M(1,4,13) M(1,3,9) B(V,100,1) B(V,68,2) M(7,4,14) M(7,3,10) M(6,4,15) M(6,3,11) B(V,64,3) 
#define H2(X,Y) B(Y,96,0) B(Y,100,1) B(Y,68,2) B(Y,64,3) 
#define Z2(X,Y) L(X,0,4) A(4,2,5) L(X,32,6) A(6,3,7) M(7,5,8) L(X,96,5) L(X,64,7) A(4,1,4) A(6,0,6) M(6,4,12) A(7,2,4) A(5,3,6) A(7,1,7) M(6,4,9) B(Y,0,4) B(Y,32,6) A(5,0,5) M(5,7,13) \
L(X,-32,5) L(X,-64,7) M(5,6,15) M(5,4,11) M(7,6,14) L(X,-128,5) M(7,4,10) L(X,-96,7) M(5,6,12) M(7,4,9) M(7,6,13) L(X,256,6) L(X,288,7) M(5,4,8) A(7,0,4) A(6,1,5) \
M(4,5,14) A(7,3,4) L(X,320,5) L(X,352,7) A(6,2,6) A(5,1,1) A(7,3,3) M(4,6,10) A(5,2,4) A(7,0,6) B(Y,4,2) L(X,224,5) L(X,128,0) L(X,160,7) M(0,2,8) M(3,4,11) M(5,2,11) \
M(7,2,9) B(Y,36,3) M(7,3,13) L(X,192,4) M(6,1,15) P(160,%%rsi,13) M(4,2,10) M(4,3,14) F(H,(%%r8)) M(0,3,12) P(64,%%rsi,10) P(0,%%rsi,8) S(160,%%rsi,13) P(96,%%rsi,11) \
P(224,%%rsi,15) P(32,%%rsi,9) P(128,%%rsi,12) P(192,%%rsi,14) S(192,%%rsi,14) S(32,%%rsi,9) S(128,%%rsi,12) F(t0,384(%%rsi)) Q(8,7) R(32,%%rcx,1) Q(12,6) R(0,%%rcx,2) \
S(0,%%rsi,8) M(5,3,15) F(t0,320(%%rsi)) S(96,%%rsi,11) S(64,%%rsi,10) S(224,%%rsi,15) F(t0,256(%%rsi)) D(7,1,9) D(7,2,8) D(6,2,12) D(6,1,13) R(96,%%rcx,4) R(64,%%rcx,0) \
D(7,0,10) D(7,4,11) F(t0,448(%%rsi)) D(6,4,15) D(6,0,14) F(H,(%%r8,%%r11)) 
#undef H
#define H t1
#define QS_ ""
TF_(p128_add,IN_ INC_,T4_(1,G2,H2,Z2),,0)
#undef H
#undef QS_
#define G3(X,Y,U,V) L(X,0,4) L(X,32,5) A(5,1,6) A(4,3,7) M(6,7,8) A(5,0,5) L(X,64,6) L(X,96,7) A(4,2,4) M(5,4,12) A(7,1,4) A(6,3,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,0,7) A(6,2,6) M(7,6,13) \
L(X,-64,6) M(6,4,10) M(6,5,14) L(X,-32,6) M(6,5,15) M(6,4,11) L(X,-128,6) L(X,-96,7) M(6,5,12) M(6,4,8) M(7,5,13) M(7,4,9) L(X,288,4) L(X,256,5) A(5,3,6) A(4,1,7) \
A(4,0,4) A(5,2,5) M(7,6,10) L(X,352,6) L(X,320,7) A(6,1,1) A(6,0,6) M(4,5,14) B(V,96,0) B(Y,4,4) A(7,3,3) A(7,2,2) M(1,3,11) M(6,2,15) L(X,160,2) L(X,128,3) B(Y,36,5) \
B(V,64,1) L(X,192,6) M(3,4,8) M(3,5,12) M(2,4,9) M(2,5,13) B(V,100,2) M(6,5,14) M(6,4,10) L(X,224,3) M(3,4,11) M(3,5,15) B(V,68,3) 
#define H3(X,Y) B(Y,96,0) B(Y,64,1) B(Y,100,2) B(Y,68,3) 
#define Z3(X,Y) L(X,0,4) L(X,32,5) A(5,1,6) A(4,3,7) M(6,7,8) A(5,0,6) L(X,64,7) L(X,96,5) A(4,2,4) M(6,4,12) A(5,1,4) A(7,3,6) M(4,6,9) A(7,2,4) A(5,0,6) B(Y,0,7) M(6,4,13) L(X,-64,5) \
M(5,7,10) L(X,-32,4) B(Y,32,6) M(5,6,14) M(4,6,15) M(4,7,11) L(X,-96,5) L(X,-128,4) M(5,6,13) M(4,7,8) M(5,7,9) L(X,256,5) M(4,6,12) W3 A(5,2,7) L(X,288,4) A(4,0,6) \
A(5,3,5) A(4,1,4) M(6,7,14) L(X,352,6) L(X,320,7) A(6,0,0) A(7,2,2) M(4,5,10) B(Y,4,4) B(Y,36,5) A(6,1,1) A(7,3,6) L(X,160,3) M(3,4,9) M(1,6,11) L(X,128,7) M(7,5,12) \
M(7,4,8) M(0,2,15) L(X,192,1) L(X,224,6) M(6,4,11) M(1,5,14) M(1,4,10) R(68352,%%rbx,7) M(6,5,15) P(32,%%rsi,9) P(0,%%rsi,8) A(7,8,0) S(68352,%%rsi,0) M(3,5,13) \
P(0,%%rbx,8) A(7,8,2) S(68352,%%rbx,2) R(68384,%%rbx,1) A(1,9,4) R(68480,%%rbx,6) P(32,%%rbx,9) S(68384,%%rsi,4) S(32,%%rbx,9) W3 A(1,9,0) S(68384,%%rbx,0) W4 Q(8,3) \
P(128,%%rsi,12) A(6,12,5) P(128,%%rbx,12) S(68480,%%rsi,5) A(6,12,7) S(68480,%%rbx,7) P(160,%%rsi,13) R(68512,%%rbx,2) A(2,13,4) S(128,%%rbx,12) P(160,%%rbx,13) A(2,13,1) \
W3 S(160,%%rbx,13) S(68512,%%rbx,1) P(64,%%rsi,10) R(68416,%%rbx,0) S(68512,%%rsi,4) A(0,10,5) R(68448,%%rbx,6) S(68416,%%rsi,5) P(64,%%rbx,10) A(0,10,7) P(96,%%rsi,11) \
S(68416,%%rbx,7) W3 R(68544,%%rbx,2) A(6,11,1) P(96,%%rbx,11) A(6,11,4) S(68448,%%rsi,1) S(96,%%rbx,11) S(68448,%%rbx,4) P(192,%%rsi,14) S(64,%%rbx,10) P(224,%%rsi,15) \
A(2,14,5) W3 S(68544,%%rsi,5) R(68576,%%rbx,0) Q(12,7) S(0,%%rbx,8) P(192,%%rbx,14) S(192,%%rbx,14) A(2,14,6) S(68544,%%rbx,6) A(0,15,1) R(0,%%rcx,4) S(68576,%%rsi,1) \
W3 R(32,%%rcx,5) D(3,5,9) D(7,5,13) P(224,%%rbx,15) R(64,%%rcx,2) S(224,%%rbx,15) A(0,15,6) S(68576,%%rbx,6) D(7,2,14) R(96,%%rcx,1) F(H,(%%r8,%%r11)) D(3,4,8) D(7,1,15) \
F(H,(%%r8)) W3 D(7,4,12) W3 D(3,2,10) D(3,1,11) 
#undef H
#define H t1
#define QS_ "addq $256,%%rbx\n\t"
TF_(p128_u3_,IN_,T4_(0,G3,H3,Z3),float *d COMMA_,d)
#undef H
#undef QS_
#undef W3
#undef W4
#undef L
#undef B
#undef M
#undef A
#undef D
#undef P
#undef S
#undef R
#undef Q
#undef F
#undef F1
#undef IN8
#undef IN_
#undef INC_
#undef T4_
#undef EN_
#undef TF_
#undef COMMA_
#undef G0
#undef G1
#undef G2
#undef G3
#undef H0
#undef H1
#undef H2
#undef H3
#undef Z0
#undef Z1
#undef Z2
#undef Z3
#define p128_u3(b,ne,c,d,nx,l) p128_u3_(b,ne,c,d,nx,l,A_str2,xi,64)
#define H 128
#undef INIT8_512
#undef GR_WP

static inline void sa_finish_x1(float *dst, V a, V b) {
    V t = VA(a, b);
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
    _mm_storel_pi((__m64 *)dst, _mm_add_ps(_mm_shuffle_ps(l, l, 0x88), _mm_shuffle_ps(l, l, 0xdd)));
}
static inline void sa_twins_x1(float *dst, float *other, V p, V q) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
    __m128 sums = _mm_add_ps(_mm_shuffle_ps(a, b, 0x88), _mm_shuffle_ps(a, b, 0xdd));
    _mm_storel_pi((__m64 *)dst, sums);
    _mm_storeh_pi((__m64 *)other, sums);
}
static inline V sa_dot(V a, V b, V c) {
    return _mm256_fmadd_ps(_mm256_shuffle_ps(a, b, 0x88), _mm256_shuffle_ps(a, b, 0xdd), c);
}

#define SAS_BLK(O) \
    LDY(#O "+64(%[c])",4) LDY(#O "+96(%[c])",5) LDY(#O "+64(%[b])",6) LDY(#O "+96(%[b])",7) \
    SHUF_OP(4,5,14,15,"vfmadd231ps",3) ADDY(4,6,8) ADDY(5,7,9) \
    LDY(#O "+64(%[a])",10) LDY(#O "+96(%[a])",11) SUBY(6,10,6) SUBY(7,11,7) \
    STY(6,#O "+64(%[b])") STY(7,#O "+96(%[b])") STY(8,#O "+64(%[a])") STY(9,#O "+96(%[a])") \
    SHUF_OP(6,7,14,15,"vfmadd231ps",0) SUBY(10,8,10) SUBY(11,9,11) \
    STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") \
    SHUF_OP(8,9,14,15,"vfmadd231ps",1) SHUF_OP(10,11,14,15,"vfmadd231ps",2) \
    LDY(#O "+0(%[b])",4) LDY(#O "+0(%[a])",5) LDY(#O "+32(%[b])",7) LDY(#O "+32(%[a])",8) \
    "vaddps " #O "+0(%[c]),%%ymm4,%%ymm6\n\tvaddps " #O "+32(%[c]),%%ymm7,%%ymm9\n\t" \
    SUBY(4,5,4) SUBY(7,8,7) STY(4,#O "+0(%[b])") STY(7,#O "+32(%[b])") STY(6,#O "+0(%[a])") STY(9,#O "+32(%[a])") \
    SUBY(5,6,6) SUBY(8,9,9) STY(6,#O "+0(%[as])") STY(9,#O "+32(%[as])")

NH void sa_s312_x1(float *restrict a, float *restrict b, const float *restrict c) {
    float *as = A_str2, *x7 = POOL.x7, *x3 = POOL.x3, *xp = xi, *x4 = POOL.x4;
    unsigned long rc = 64, kc = 0;
    __asm__ __volatile__(
        ".p2align 5\n\t1:\n\t" ZXY(0) ZXY(1) ZXY(2) ZXY(3)
        "movl $4,%k[kc]\n\t.p2align 6\n\t.nops 32\n\t2:\n\t"
        SAS_BLK(0) SAS_BLK(128)
        "addq $256,%[a]\n\taddq $256,%[b]\n\taddq $256,%[c]\n\taddq $256,%[as]\n\tdecl %k[kc]\n\tjnz 2b\n\t"
        HRED(0,1,4,5,6,7,x7,x3) HRED(2,3,4,5,6,7,xp,x4)
        "addq $8,%[x7]\n\taddq $8,%[x3]\n\taddq $8,%[xp]\n\taddq $8,%[x4]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
        : [a]"+&r"(a),[b]"+&r"(b),[c]"+&r"(c),[as]"+&r"(as),[x7]"+&r"(x7),[x3]"+&r"(x3),[xp]"+&r"(xp),[x4]"+&r"(x4),[rc]"+&r"(rc),[kc]"+&r"(kc)
        : : CLOB16);
}
#undef SAS_BLK

#define SAT_BLK(O, P, Q, M) \
    LDY(#O "+64(%[a])",8) LDY(#O "+96(%[a])",9) \
    "vsubps " #O "+64(%[as]),%%ymm8,%%ymm10\n\tvsubps " #O "+96(%[as]),%%ymm9,%%ymm11\n\t" \
    STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") \
    SHUF_OP(8,9,12,13,M,P) SHUF_OP(10,11,14,15,M,Q) \
    LDY(#O "+0(%[a])",8) LDY(#O "+32(%[a])",9) \
    "vsubps " #O "+0(%[as]),%%ymm8,%%ymm8\n\tvsubps " #O "+32(%[as]),%%ymm9,%%ymm9\n\t" \
    STY(8,#O "+0(%[as])") STY(9,#O "+32(%[as])")

NH void sa_tail_x1(const float *restrict a12) {
    float *as = A_str2, *x2 = POOL.x2, *xp = xi;
    unsigned long rc = 64;
    __asm__ __volatile__(
        ".p2align 6\n\t.nops 32\n\t1:\n\t"
        SAT_BLK(0,0,4,"vmulps") SAT_BLK(128,1,5,"vmulps") SAT_BLK(256,2,6,"vmulps") SAT_BLK(384,3,7,"vmulps")
        SAT_BLK(512,0,4,"vfmadd231ps") SAT_BLK(640,1,5,"vfmadd231ps") SAT_BLK(768,2,6,"vfmadd231ps") SAT_BLK(896,3,7,"vfmadd231ps")
        ADDY(1,0,0) ADDY(3,2,2) ADDY(2,0,0) ADDY(5,4,4) ADDY(7,6,6) ADDY(6,4,4)
        HRED(0,4,8,9,10,11,x2,xp)
        "addq $1024,%[a]\n\taddq $1024,%[as]\n\taddq $8,%[x2]\n\taddq $8,%[xp]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
        : [a]"+&r"(a12),[as]"+&r"(as),[x2]"+&r"(x2),[xp]"+&r"(xp),[rc]"+&r"(rc)
        : : CLOB16);
}
#undef SAT_BLK

#define DOT7_LOAD(O,I) LDY(#O "(%[x],%[" #I "])",10) LDY("32+" #O "(%[x],%[" #I "])",11)
#define DOT7_DIFF(O,I,L) "vsubps " #O "(%[" #L "],%[" #I "]),%%ymm10,%%ymm10\n\tvsubps 32+" #O "(%[" #L "],%[" #I "]),%%ymm11,%%ymm11\n\t" STY(10,#O "(%[" #L "],%[" #I "])") STY(11,"32+" #O "(%[" #L "],%[" #I "])")
#define DOT7_PLAIN(O,D) DOT7_LOAD(O,i) BC(#D "(%[a])",12) BC("32+" #D "(%[a])",13) DOT7_DIFF(O,i,y) DOT7_DIFF(O,i,p) FMA(10,12,6) FMA(11,12,7) FMA(10,13,8) FMA(11,13,9)
#define DOT7_PAIR(O,H,F,E,R,S) DOT7_LOAD(O,j) FNMA(10,11,H) DOT7_DIFF(O,j,y) FNMA(10,11,F) DOT7_DIFF(O,j,p) FNMA(10,11,E) FMA(10,12,R) FMA(10,13,S) FMA(11,14,R) FMA(11,15,S)
#define DOT7_GROUP(O,D) DOT7_PLAIN(O,D) BC("64+" #D "(%[a])",12) BC("96+" #D "(%[a])",13) BC("68+" #D "(%[a])",14) BC("100+" #D "(%[a])",15) DOT7_PAIR(128+O,0,2,4,6,8) DOT7_PAIR(192+O,1,3,5,7,9) DOT7_PLAIN(256+O,4+D)
#define DOT7_STEP(D) DOT7_GROUP(-256,D) "addq $512,%[j]\n\taddq $512,%[i]\n\t"
static __attribute__((noinline, hot, aligned(256), optimize("O2"))) void packed_t23_x1(
        float *x, float *y, float *p, float *bias, const float *left, float *out) {
    for (long half = 0; half < 2; ++half) {
        long i = 256, j = 192 * half + 256;
        const float *a = left;
        __asm__ volatile(
            ZYY(0) ZYY(1) ZYY(2) ZYY(3) ZYY(4) ZYY(5) ZYY(6) ZYY(7) ZYY(8) ZYY(9)
            ".p2align 6\n\t.nops 32\n\t1:\n\t"
            DOT7_STEP(0) DOT7_STEP(8) DOT7_STEP(16) DOT7_STEP(24)
            "addq $128,%[a]\n\tcmpq $16640,%[i]\n\tjnz 1b\n\t"
            STY(0,"16384(%[x])") STY(1,"16416(%[x])") STY(2,"(%[f])") STY(3,"32(%[f])")
            STY(4,"(%[e])") STY(5,"32(%[e])") STY(6,"(%[c])") STY(7,"32(%[c])")
            STY(8,"128(%[c])") STY(9,"160(%[c])")
            : [i]"+&r"(i),[j]"+&r"(j),[a]"+&r"(a)
            : [x]"r"(x+16*half),[y]"r"(y+16*half),[p]"r"(p+16*half),[f]"r"(bias+16*half),[e]"r"(ne_buf+16*half),[c]"r"(out+16*half)
            : CLOB16);
    }
}
#undef DOT7_STEP
#undef DOT7_GROUP
#undef DOT7_PAIR
#undef DOT7_PLAIN
#undef DOT7_DIFF
#undef DOT7_LOAD

static __attribute__((noinline, noclone, hot, aligned(256), optimize("O2"))) void packed256_x1(
    float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi) {
    float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;
    float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;
    float *c12=C+RT, *c21=C+DN, *c22=c21+RT;
    for (int k=3; k>=0; --k) {
        float *p=B+k*PANEL;
        first_panel_x1(C+CP(k),a11,p,p+4096);
        p128_store_q(p,p+4096,C+CP(k)+2*PAD_STRIDE,a21+(3-k)*63*128,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63);
    }
    sa_s312_x1(a11,a21,a22);
    for (int k=3; k>=0; --k) {
        float *t=b12+k*PANEL;
        first_panel_x1(c22+CP(k),a11,t,ny[k]);
        p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a11+2*H,POOL.x3+2,63);
    }
    for (int k=0; k<4; ++k) {
        packed_t23_x1(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k));
        p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:A_str2,32,a21+2*H,POOL.x7+2,63);
    }
    for (int k=3; k>=0; --k)
        p128_u3(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:b22,32);
    sa_tail_x1(a12);
    for (int k=0; k<4; ++k) {
        float *p=b22+k*PANEL;
        p128_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,A_str2,xi,64);
    }
    for (int k=0; k<4; ++k) {
        float *p=b21+k*PANEL;
        first_panel_dual_x1(C+CP(k),p,b12+k*PANEL,ny[k],a12);
        p128_add(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:a22,32,a12+2*H,POOL.x2+2,63);
    }
    for (int k=3; k>=0; --k)
        p128_add(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64);
}

static int hp_init;
static float *FL[NB];
static int FN;
AI float *get(void) { return FL[--FN]; }
AI void put(float *p) { FL[FN++] = p; }
static float *OA[7], *OB[7], *OP[7];

/* index of a row pair / column inside one 256 x 256 operand block */
AI int ia(int i, int j) { return ((i >> 7) * 2 + ((j >> 7) & 1)) * SAQ + (i & 126) * H + ((j & 64) ? 0 : 16) + 4 * (j & 63); }
AI int blk(int i, int j) { return (i >> 8) * 2 + (j >> 8); }
AI void sum4_a(V a, V b, V c, V d, V *r) {
    r[0] = VA(c, d); r[1] = VD(r[0], a); r[2] = VD(a, c); r[3] = VM(VD(b, r[1]), _mm256_set1_ps(0.5f));
}
AI void sum4_b(V a, V b, V c, V d, V *r) {
    r[0] = VD(b, a); r[1] = VD(d, r[0]); r[2] = VD(d, b); r[3] = VM(VD(c, r[1]), _mm256_set1_ps(0.5f));
}
/* the four 512 x 512 quadrants of a row-major 1024 x 1024 source */
enum { LDR = 1024, HR = 512, QR = HR * LDR };
#define PF4(p) do { const float *p_ = (p); PF1(p_); PF1(p_ + HR); PF1(p_ + QR); PF1(p_ + QR + HR); } while (0)
#define S4(f, p, r) f(VLU(p), VLU((p) + HR), VLU((p) + QR), VLU((p) + QR + HR), r)
/* as S4, and remember the largest magnitude of the four loaded vectors: x + x drops the sign, unsigned order
 * of the rest is the order of magnitudes, infinities and NaNs compare above every finite value */
AI __m256i mag2(V v) { const __m256i x = _mm256_castps_si256(v); return _mm256_add_epi32(x, x); }
#define S4M(f, p, r, top) do { const V a_ = VLU(p), b_ = VLU((p) + HR), c_ = VLU((p) + QR), d_ = VLU((p) + QR + HR); \
    top = _mm256_max_epu32(top, _mm256_max_epu32(_mm256_max_epu32(mag2(a_), mag2(b_)), _mm256_max_epu32(mag2(c_), mag2(d_)))); \
    f(a_, b_, c_, d_, r); } while (0)
AI uint32_t top_of(__m256i v) {
    __m128i t = _mm_max_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    t = _mm_max_epu32(t, _mm_shuffle_epi32(t, 0x4E));
    t = _mm_max_epu32(t, _mm_shuffle_epi32(t, 0xB1));
    return (uint32_t)_mm_cvtsi128_si32(t);
}
#define W4(o, r) do { VS(d0 + (o), (r)[0]); VS(d1 + (o), (r)[1]); VS(d2 + (o), (r)[2]); VS(d3 + (o), (r)[3]); } while (0)
#define FN2 static __attribute__((noinline, noclone, hot, aligned(64), optimize("O3")))
/* 1024 level A sums, S[0..15] = the 256 blocks of S1, S2, S3, S4; every slot is written in address order */
#define WN(o, r) do { VS(d0 + (o), (r)[0]); VST(d1 + (o), (r)[1]); VS(d2 + (o), (r)[2]); VST(d3 + (o), (r)[3]); } while (0)
FN2 uint32_t sums_a_raw(const float *restrict X, float *const *S) {
    __m256i top = _mm256_setzero_si256();
    for (int i = 0; i < HR; i += 2) for (int j = 0; j < HR; j += H) {
        const float *x = X + (size_t)i * LDR + j;
        const int b = blk(i, j), o0 = ia(i & 255, (j & 255) + 64);
        float *d0 = S[b] + o0, *d1 = S[4 + b] + o0, *d2 = S[8 + b] + o0, *d3 = S[12 + b] + o0;
        for (int c = 0; c < 64; c += 8) {
            V r[4];
            if (!(c & 8)) { const float *f = x + c + 2 * LDR; PF4(f); PF4(f + LDR); PF4(f + 64); PF4(f + 64 + LDR); }
            S4M(sum4_a, x + c + 64, r, top); WN(4 * c, r); S4M(sum4_a, x + c + 64 + LDR, r, top); WN(4 * c + 8, r);
            S4M(sum4_a, x + c, r, top); WN(4 * c + 16, r); S4M(sum4_a, x + c + LDR, r, top); WN(4 * c + 24, r);
        }
    }
    _mm_sfence();
    return top_of(top);
}
/* 1024 level B sums: read the source one row at a time in address order and scatter into the packed blocks */
FN2 uint32_t sums_b_raw(const float *restrict X, float *const *S) {
    __m256i top = _mm256_setzero_si256();
#define PUT4(o, r) do { VST(d0 + (o), (r)[0]); VST(d1 + (o), (r)[1]); VS(d2 + (o), (r)[2]); VST(d3 + (o), (r)[3]); } while (0)
    for (int i = 0; i < HR; i += 2) {
        const int ri = i & 255;
        const float *x = X + (size_t)i * LDR;
        for (int bj = 0; bj < HR; bj += H) {
            const int b = blk(i, bj), up = ri < H && (bj & H);
            const int o0 = (ri >> 7) * 8 * PANEL + ((ri & 63) >> 1) * 128 + ((bj >> 7) & 1) * 4 * PANEL + ((i & 64) ? 0 : 32);
            float *d0 = S[b] + o0, *d1 = S[4 + b] + o0, *d2 = S[8 + b] + o0, *d3 = S[12 + b] + o0;
            for (int c = 0; c < H; c += 16) {
                const float *p = x + bj + c, *f = p + 4 * LDR;
                PF4(f); PF4(f + LDR);
                V l[2][4], r[2][4];
                _Pragma("GCC unroll 2") for (int g = 0; g < 2; ++g) {
                    const float *w = p + g * LDR;
                    S4M(sum4_b, w, l[g], top); S4M(sum4_b, w + 8, r[g], top);
                    if (up) { V e[4]; S4(sum4_b, w - H, e); for (int z = 0; z < 4; ++z) l[g][z] = VD(l[g][z], e[z]); S4(sum4_b, w - H + 8, e); for (int z = 0; z < 4; ++z) r[g][z] = VD(r[g][z], e[z]); }
                }
                const int k = (c >> 5) * PANEL + ((i & 64) ? c & 31 : (c & 16) * 4);
                if (i & 64) { PUT4(k, l[0]); PUT4(k + 8, r[0]); PUT4(k + 64, l[1]); PUT4(k + 72, r[1]); }
                else { PUT4(k, l[0]); PUT4(k + 8, l[1]); PUT4(k + 16, r[0]); PUT4(k + 24, r[1]); }
            }
        }
    }
    _mm_sfence();
#undef PUT4
    return top_of(top);
}
#undef S4
#undef S4M
#undef W4
#undef PF4

/* visit a packed A block, B block or product line by line in address order */
#define EACH_B(o) for (int m_ = 0; m_ < 16; ++m_) for (int o = m_ * PANEL, e_ = o + H * 32; o < e_; o += 16)
#define EACH_P(o) for (int m_ = 0; m_ < 16; ++m_) for (int o = CP(m_), e_ = o + H * 32; o < e_; o += 16)
/* A operands of one packed 512 product, partly in place: OA = {c+d, c+d-a, a-c, (b-v)/2, d, a, b} */
FN2 void opa_in(float *const *q) {
    const V half = _mm256_set1_ps(0.5f), z = _mm256_setzero_ps();
    float *restrict a = q[0], *restrict b = q[1], *restrict c = q[2], *restrict d = q[3];
    float *restrict o1 = get(), *restrict o2 = get(), *restrict o3 = get();
    for (int m = 0; m < 4; ++m) for (int r = 0; r < H; r += 2) {
        V e0 = z, e1 = z, e2 = z, e3 = z, e4 = z, e5 = z, e6 = z;
        for (int o = m * SAQ + r * H, f = o + 2 * H; o < f; o += 32) {
            V p[7];
            _Pragma("GCC unroll 4")
            for (int k = o; k < o + 32; k += 8) {
                V va = VL(a + k), vb = VL(b + k), vc = VL(c + k), vd = VL(d + k);
                V u = VA(vc, vd), v = VD(u, va), s = VD(va, vc), t = VM(VD(vb, v), half);
                VS(c+k, u); VS(o1+k, v); VS(o2+k, s); VS(o3+k, t);
                if (m == 0) {
                    if (k == o + 16) { p[0] = u; p[1] = v; p[2] = s; p[3] = t; p[4] = vd; p[5] = va; p[6] = vb; }
                    if (k == o + 24) {
                        e0 = sa_dot(p[0], u, e0); e1 = sa_dot(p[1], v, e1); e2 = sa_dot(p[2], s, e2); e3 = sa_dot(p[3], t, e3);
                        e4 = sa_dot(p[4], vd, e4); e5 = sa_dot(p[5], va, e5); e6 = sa_dot(p[6], vb, e6);
                    }
                }
            }
        }
        if (m == 0) {
            sa_twins_x1(POOL.x1[0] + r, POOL.x1[1] + r, e0, e1); sa_twins_x1(POOL.x1[2] + r, POOL.x1[3] + r, e2, e3);
            sa_twins_x1(POOL.x1[4] + r, POOL.x1[5] + r, e4, e5); sa_finish_x1(POOL.x1[6] + r, e6, z);
        }
    }
    OA[0] = c; OA[1] = o1; OA[2] = o2; OA[3] = o3; OA[4] = d; OA[5] = a; OA[6] = b;
}
/* B operands: OB = {b-a, d-t1, d-b, (c-t2)/2, a, c, d} */
FN2 void opb_in(float *const *q) {
    const V half = _mm256_set1_ps(0.5f);
    float *restrict a = q[0], *restrict b = q[1], *restrict c = q[2], *restrict d = q[3];
    float *restrict o1 = get(), *restrict o2 = get(), *restrict o3 = get();
    EACH_B(o) _Pragma("GCC unroll 2") for (int k = o; k < o + 16; k += 8) {
        V va = VL(a + k), vb = VL(b + k), vc = VL(c + k), vd = VL(d + k);
        V t1 = VD(vb, va), t2 = VD(vd, t1);
        VS(b+k, t1); VS(o1+k, t2); VS(o2+k, VD(vd, vb)); VS(o3+k, VM(VD(vc, t2), half));
    }
    OB[0] = b; OB[1] = o1; OB[2] = o2; OB[3] = o3; OB[4] = a; OB[5] = c; OB[6] = d;
}
/* row-major 512 x 512 at stride 1024 -> the seven packed operands */
FN2 void opa_raw(const float *restrict X) {
    const ptrdiff_t s = 1024, q = 256 * s;
    const V half = _mm256_set1_ps(0.5f), z = _mm256_setzero_ps();
    _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) OA[k] = get();
    float *restrict o0 = OA[0], *restrict o1 = OA[1], *restrict o2 = OA[2], *restrict o3 = OA[3], *restrict o4 = OA[4], *restrict o5 = OA[5], *restrict o6 = OA[6];
    for (int i = 0; i < 256; i += 2) for (int h = 0; h < 256; h += 64) {
        const float *x = X + (size_t)i * s + h;
        const int base = ia(i, h);
        if (i < H && !h) {
            V e0 = z, e1 = z, e2 = z, e3 = z, e4 = z, e5 = z, e6 = z;
            for (int j = 0; j < 64; j += 16) {
                const float *px = x + 2 * s + j;
                PF0(px); PF0(px + 256); PF0(px + q); PF0(px + q + 256); px += s;
                PF0(px); PF0(px + 256); PF0(px + q); PF0(px + q + 256);
                for (int c = j; c < j + 16; c += 8) {
                    const int o = base + 4 * c;
                    const float *w0 = x + c, *w1 = w0 + s;
                    V va0 = VLU(w0), vb0 = VLU(w0 + 256), vc0 = VLU(w0 + q), vd0 = VLU(w0 + q + 256);
                    V u0 = VA(vc0, vd0), v0 = VD(u0, va0), t0 = VD(va0, vc0), g0 = VM(VD(vb0, v0), half);
                    VS(o0+o, u0); VS(o1+o, v0); VS(o2+o, t0); VS(o3+o, g0); VS(o4+o, vd0); VS(o5+o, va0); VS(o6+o, vb0);
                    V va1 = VLU(w1), vb1 = VLU(w1 + 256), vc1 = VLU(w1 + q), vd1 = VLU(w1 + q + 256);
                    V u1 = VA(vc1, vd1), v1 = VD(u1, va1), t1 = VD(va1, vc1), g1 = VM(VD(vb1, v1), half);
                    VS(o0+o+8, u1); VS(o1+o+8, v1); VS(o2+o+8, t1); VS(o3+o+8, g1); VS(o4+o+8, vd1); VS(o5+o+8, va1); VS(o6+o+8, vb1);
                    e0 = sa_dot(u0, u1, e0); e1 = sa_dot(v0, v1, e1); e2 = sa_dot(t0, t1, e2); e3 = sa_dot(g0, g1, e3);
                    e4 = sa_dot(vd0, vd1, e4); e5 = sa_dot(va0, va1, e5); e6 = sa_dot(vb0, vb1, e6);
                }
            }
            sa_twins_x1(POOL.x1[0] + i, POOL.x1[1] + i, e0, e1); sa_twins_x1(POOL.x1[2] + i, POOL.x1[3] + i, e2, e3);
            sa_twins_x1(POOL.x1[4] + i, POOL.x1[5] + i, e4, e5); sa_finish_x1(POOL.x1[6] + i, e6, z);
        } else {
            for (int j = 0; j < 64; j += 16) {
                const float *px = x + 2 * s + j;
                PF0(px); PF0(px + 256); PF0(px + q); PF0(px + q + 256); px += s;
                PF0(px); PF0(px + 256); PF0(px + q); PF0(px + q + 256);
                _Pragma("GCC unroll 2")
                for (int c = j; c < j + 16; c += 8) {
                    const int o = base + 4 * c;
                    _Pragma("GCC unroll 2")
                    for (int r = 0; r < 2; ++r) {
                        const float *w = x + r * s + c; const int k = o + 8 * r;
                        V va = VLU(w), vb = VLU(w + 256), vc = VLU(w + q), vd = VLU(w + q + 256);
                        V u = VA(vc, vd), v = VD(u, va), t = VD(va, vc), g = VM(VD(vb, v), half);
                        VS(o0+k, u); VS(o1+k, v); VS(o2+k, t); VS(o3+k, g); VS(o4+k, vd); VS(o5+k, va); VS(o6+k, vb);
                    }
                }
            }
        }
    }
}
FN2 void opb_raw(const float *restrict X) {
    const ptrdiff_t s = 1024, q = 256 * s;
    const V half = _mm256_set1_ps(0.5f);
    _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) OB[k] = get();
    float *restrict o0 = OB[0], *restrict o1 = OB[1], *restrict o2 = OB[2], *restrict o3 = OB[3], *restrict o4 = OB[4], *restrict o5 = OB[5], *restrict o6 = OB[6];
#define ST7(o, a, b, c, d) do { const int k_ = (o); V t1 = VD(b, a), t2 = VD(d, t1); VS(o0+k_, t1); VS(o1+k_, t2); VS(o2+k_, VD(d, b)); \
    VS(o3+k_, VM(VD(c, t2), half)); VS(o4+k_, a); VS(o5+k_, c); VS(o6+k_, d); } while (0)
    for (int i = 0; i < 256; i += 2) {
        const float *x = X + (size_t)i * s;
        const int up = i < H, off = (i >> 7) * 8 * PANEL + ((i & 63) >> 1) * 128;
        for (int j = 0; j < H; j += 8) {
            const int h = j & 31, k = off + (j >> 5) * PANEL;
            const int e0 = (i & 64) ? k + h : k + 32 + (h & 16) * 4 + (h & 8) * 2, e1 = (i & 64) ? e0 + 64 : e0 + 8;
            if (!(j & 8)) _Pragma("GCC unroll 2") for (int g = 0; g < 2; ++g) {
                const float *p = x + j + (2 + g) * s;
                PF0(p); PF0(p + 256); PF0(p + q); PF0(p + q + 256); PF0(p + H); PF0(p + H + 256); PF0(p + H + q); PF0(p + H + q + 256);
            }
            _Pragma("GCC unroll 2")
            for (int r = 0; r < 2; ++r) {
                const float *w = x + r * s + j; const int e = r ? e1 : e0;
                V a = VLU(w), b = VLU(w + 256), c = VLU(w + q), d = VLU(w + q + 256);
                ST7(e, a, b, c, d);
                V a2 = VLU(w + H), b2 = VLU(w + H + 256), c2 = VLU(w + H + q), d2 = VLU(w + H + q + 256);
                if (up) { a2 = VD(a2, a); b2 = VD(b2, b); c2 = VD(c2, c); d2 = VD(d2, d); }
                ST7(e + 4 * PANEL, a2, b2, c2, d2);
            }
        }
    }
#undef ST7
}

static __attribute__((noinline, noclone, hot, aligned(64))) void leaves(void) {
    static const signed char ka[7] = {0, 1, 2, 5, 3, 4, 6}, kb[7] = {0, 1, 2, 4, 6, 3, 5};
    for (int n = 0; n < 7; ++n) {
        float *a = OA[ka[n]], *b = OB[kb[n]], *p = get();
        packed256_x1(a, b, p, n < 6 ? OB[kb[n + 1]] + 3 * PANEL : NULL, 32, POOL.x1[ka[n]]);
        OP[ka[n]] = p;
        put(b); put(a);
    }
}
/* products by role: P5 = OP[0], P6 = OP[1], P7 = OP[2], P3 = OP[3], P4 = OP[4], P1 = OP[5], P2 = OP[6] */
#define PV(n) VL(P##n + k)
#define QVALS V p1 = PV(1), u2 = VA(p1, PV(6)), p5 = PV(5), u3 = VA(u2, PV(7)), p3 = PV(3), p4 = PV(4); \
    p3 = VA(p3, p3); p4 = VA(p4, p4); V q11 = VA(p1, PV(2)), q12 = VA(VA(u2, p5), p3), q21 = VA(u3, p4), q22 = VA(u3, p5);
#define PDECL float *restrict P5 = OP[0], *restrict P6 = OP[1], *restrict P7 = OP[2], *restrict P3 = OP[3], *restrict P4 = OP[4], *restrict P1 = OP[5], *restrict P2 = OP[6];
/* finish a 512 product in place; R receives its four packed quadrants */
FN2 void cmb_keep(float **R) {
    PDECL
    EACH_P(o) _Pragma("GCC unroll 2") for (int k = o; k < o + 16; k += 8) { QVALS VS(P2+k, q11); VS(P3+k, q12); VS(P4+k, q21); VS(P7+k, q22); }
    R[0] = P2; R[1] = P3; R[2] = P4; R[3] = P7; put(P1); put(P5); put(P6);
}
AI void outc(float *c, V v, const int mode) {
    if (mode == 0) VSU(c, v);
    else if (mode == 1) VST(c, VA(v, VLU(c + 1024)));
    else if (mode == 2) VST(c, v);
    else VSU(c, VA(v, VLU(c + 1024)));
}
#define CLOOP for (int s = 0; s < 16; ++s) { float *c11 = C + (size_t)((s >> 3) * H) * LDR + (s & 7) * 32, *c12 = c11 + 256, *c21 = c11 + 256 * LDR, *c22 = c21 + 256; \
    for (int r = 0, t = CP(s); r < H; ++r, t += 32, c11 += LDR, c12 += LDR, c21 += LDR, c22 += LDR) _Pragma("GCC unroll 4") for (int x = 0; x < 32; x += 8)
/* C = B + (two ? 2 : 1) * product */
AI void cmb_acc(float *const *B, float *restrict C, const int two) {
    PDECL const float *restrict b0 = B[0], *restrict b1 = B[1], *restrict b2 = B[2], *restrict b3 = B[3];
    CLOOP {
        const int k = t + x; QVALS
        if (two) { q11 = VA(q11, q11); q12 = VA(q12, q12); q21 = VA(q21, q21); q22 = VA(q22, q22); }
        VSU(c11 + x, VA(VL(b0 + k), q11)); VSU(c12 + x, VA(VL(b1 + k), q12));
        VSU(c21 + x, VA(VL(b2 + k), q21)); VSU(c22 + x, VA(VL(b3 + k), q22));
    } }
    _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) put(OP[k]);
    _Pragma("GCC unroll 4") for (int k = 0; k < 4; ++k) put(B[k]);
}
/* after P6: U2 = P1 + P6, U3 = U2 + P7; writes C22 = U3 + P5, leaves U2 + P5 in R5 and U3 in R7 */
/* streaming outputs: walk C by rows, buffering three quadrants so each destination row is written in one run */
AI void cmb_nt(float *const *R1, float *const *R5, float *const *R7, float *restrict C, ptrdiff_t sc, const int kind, const int mode) {
    PDECL
    float w12[256] BUF, w21[256] BUF, w22[256] BUF;
    for (int r = 0; r < 256; ++r) {
        float *c0 = C + (size_t)r * sc, *c2 = c0 + 256 * sc;
        const int rb = (r >> 7) * DN + (r & 127) * 32, rn = ((r + 1) >> 7) * DN + ((r + 1) & 127) * 32;
        for (int s = 0; s < 8; ++s) {
            if (r + 1 < 256) {
                const int n = rn + CP(s);
                _Pragma("GCC unroll 2") for (int u = 0; u < 32; u += 16) { /* saatvik-viniak: both lines */
                    const int v = n + u;
                    PF0(P1 + v); PF0(P2 + v); PF0(P3 + v); PF0(P4 + v); PF0(P5 + v); PF0(P6 + v); PF0(P7 + v);
                    if (kind == 3) _Pragma("GCC unroll 4") for (int z = 0; z < 4; ++z) { PF0(R1[z] + v); PF0(R5[z] + v); PF0(R7[z] + v); }
                    else _Pragma("GCC unroll 4") for (int z = 0; z < 4; ++z) PF0(R1[z] + v);
                }
            }
            _Pragma("GCC unroll 4")
            for (int x = 0; x < 32; x += 8) {
                const int k = rb + CP(s) + x, j = s * 32 + x; QVALS
                if (kind == 3) {
#define U3(z, q, w) do { V o1 = VL(R1[z] + k), o5 = VL(R5[z] + k), u = VA(o1, q), v = VA(u, VL(R7[z] + k)); \
        VS(R5[z] + k, VA(u, o5)); VS(R7[z] + k, v); w = VA(v, o5); } while (0)
                    U3(0, q11, q11); U3(1, q12, q12); U3(2, q21, q21); U3(3, q22, q22);
#undef U3
                } else {
                    if (kind == 2) { q11 = VA(q11, q11); q12 = VA(q12, q12); q21 = VA(q21, q21); q22 = VA(q22, q22); }
                    q11 = VA(VL(R1[0] + k), q11); q12 = VA(VL(R1[1] + k), q12); q21 = VA(VL(R1[2] + k), q21); q22 = VA(VL(R1[3] + k), q22);
                }
                outc(c0 + j, q11, mode); VS(w12 + j, q12); VS(w21 + j, q21); VS(w22 + j, q22);
            }
        }
        for (int j = 0; j < 256; j += 8) outc(c0 + 256 + j, VL(w12 + j), mode);
        for (int j = 0; j < 256; j += 8) outc(c2 + j, VL(w21 + j), mode);
        for (int j = 0; j < 256; j += 8) outc(c2 + 256 + j, VL(w22 + j), mode);
    }
    _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) put(OP[k]);
    if (kind != 3) _Pragma("GCC unroll 4") for (int k = 0; k < 4; ++k) put(R1[k]);
}
FN2 void cmb_u3_2p(float *const *R1, float *const *R5, float *const *R7, float *restrict C) {
    PDECL
    float w11[4][256] BUF, w12[4][256] BUF, w21[4][256] BUF, w22[4][256] BUF;
    for (int r0 = 0; r0 < 256; r0 += 4) {
        for (int br = 0; br < 4; ++br) {
            const int r = r0 + br;
            const int rb = (r >> 7) * DN + (r & 127) * 32, rn = ((r + 1) >> 7) * DN + ((r + 1) & 127) * 32;
            for (int s = 0; s < 8; ++s) {
                if (r + 1 < 256) {
                    const int v = rn + CP(s);
                    PF0(P1 + v); PF0(P2 + v); PF0(P3 + v); PF0(P4 + v); PF0(P5 + v); PF0(P6 + v); PF0(P7 + v);
                    PF0(P1 + v + 16); PF0(P2 + v + 16); PF0(P3 + v + 16); PF0(P4 + v + 16); PF0(P5 + v + 16); PF0(P6 + v + 16); PF0(P7 + v + 16);
                }
                _Pragma("GCC unroll 4")
                for (int x = 0; x < 32; x += 8) {
                    const int k = rb + CP(s) + x, j = s * 32 + x; QVALS
                    VS(w11[br] + j, q11); VS(w12[br] + j, q12); VS(w21[br] + j, q21); VS(w22[br] + j, q22);
                }
            }
        }
#define U3Q(z, W, COFF) do { float *restrict r1 = R1[z], *restrict r5 = R5[z], *restrict r7 = R7[z]; \
    for (int br = 0; br < 4; ++br) { \
        const int r = r0 + br; float *restrict d_ = C + (size_t)r * LDR + (COFF); \
        const int rb = (r >> 7) * DN + (r & 127) * 32, rn = ((r + 1) >> 7) * DN + ((r + 1) & 127) * 32; \
        for (int s = 0; s < 8; ++s) { if (r + 1 < 256) { int v = rn + CP(s); PF0(r1+v); PF0(r1+v+16); PF0(r5+v); PF0(r5+v+16); PF0(r7+v); PF0(r7+v+16); } \
        _Pragma("GCC unroll 4") for (int x = 0; x < 32; x += 8) { int k = rb + CP(s) + x, j = s * 32 + x; \
            V o1 = VL(r1+k), o5 = VL(r5+k), u = VA(o1, VL((W)[br]+j)), v = VA(u, VL(r7+k)); \
            VS(r5+k, VA(u, o5)); VS(r7+k, v); VST(d_+j, VA(v, o5)); } } } } while (0)
        U3Q(0, w11, 0);
        U3Q(1, w12, 256);
        U3Q(2, w21, 256 * LDR);
        U3Q(3, w22, 256 * LDR + 256);
#undef U3Q
    }
    _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) put(OP[k]);
}
FN2 void cmb_u3(float *const *R1, float *const *R5, float *const *R7, float *C) { cmb_u3_2p(R1, R5, R7, C); }
FN2 void cmb_a1(float *const *b, float *C) { cmb_nt(b, b, b, C, LDR, 1, 2); }
FN2 void cmb_a2(float *const *b, float *C) { cmb_nt(b, b, b, C, LDR, 2, 2); }
/* The paired products (a+b)(c+d) need A and B of like size: p, q are the largest |x| of ALL of A and of B
 * (bits shifted left once). If they differ by more than about 1.7x, or are zero, not finite or extreme, give up
 * before the first product; C is still untouched and the plain loops run instead. */
AI int like_size(uint32_t p, uint32_t q) { return p - (87u << 24) < (80u << 24) && p - q + 0xC00000u <= 0x1800000u; }
static __attribute__((noinline, cold)) void huge_abc(const void *A, const void *B, const void *C);
static __attribute__((noinline, noclone)) int outer1024(const float *A, const float *B, float *C) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (!hp_init) {
        hp_init = 1;
        madvise(&AR, sizeof AR, MADV_HUGEPAGE); madvise(&AR, sizeof AR, 23); madvise(&AR, sizeof AR, 25);
        huge_abc(A, B, C);
    }
#else
    (void)hp_init;
#endif
    float *S[16], *T[16], *R1[4], *R5[4], *R7[4];
    float *c12 = C + 512, *c21 = C + QR, *c22 = c21 + 512;
    static const signed char so[NB] = {34, 8, 31, 4, 18, 23, 37, 28, 15, 13, 26, 27, 20, 24, 32, 0, 33, 29, 30, 9, 12, 35, 11, 25, 17, 21, 16, 14, 1, 38, 2, 10, 36, 6, 19, 3, 7, 5, 22};
    FN = 0; for (int k = NB - 1; k >= 0; --k) FL[FN++] = AR.s.b[so[k]];
    for (int k = 0; k < 16; ++k) S[k] = get();
    const uint32_t big_a = sums_a_raw(A, S);
    for (int k = 0; k < 16; ++k) T[k] = get();
    const uint32_t big_b = sums_b_raw(B, T);
    if (__builtin_expect(!like_size(big_a, big_b), 0)) return 0;
    opa_in(S + 8); opb_in(T + 8); leaves(); cmb_keep(R7);
    opa_in(S); opb_in(T); leaves(); cmb_keep(R5);
    opa_raw(A); opb_raw(B); leaves(); cmb_keep(R1);
    opa_in(S + 4); opb_in(T + 4); leaves(); cmb_u3(R1, R5, R7, c22);
    opa_raw(A + QR + 512); opb_in(T + 12); leaves(); cmb_a2(R7, c21);
    opa_in(S + 12); opb_raw(B + QR + 512); leaves(); cmb_a2(R5, c12);
    opa_raw(A + 512); opb_raw(B + QR); leaves(); cmb_a1(R1, C);
    return 1;
}
#endif

__attribute__((hot, aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 1024) | (N ^ 1024) | (K ^ 1024)) == 0, 1) && __builtin_expect(!((uintptr_t)C & 31u), 1)) {
        if (__builtin_expect(outer1024(A, B, C), 1)) return;
    }
#endif
    gemm_fallback_x1(A, B, C, M, N, K);
}

#if defined(__linux__) && defined(MADV_HUGEPAGE)
/* One time per process: ask for huge pages on the caller's A, B and C (memory hints only, contents unchanged). */
static void huge_span(uintptr_t lo, uintptr_t hi) {
    lo = (lo + 0x1fffffUL) & ~0x1fffffUL; hi &= ~0x1fffffUL;
    if (hi > lo) { madvise((void *)lo, hi - lo, MADV_HUGEPAGE); madvise((void *)lo, hi - lo, 25 /* MADV_COLLAPSE */); }
}
static __attribute__((noinline, cold)) void huge_abc(const void *A, const void *B, const void *C) {
    const uintptr_t a = (uintptr_t)A, b = (uintptr_t)B, c = (uintptr_t)C, sz = 4194304UL;
    uintptr_t lo = a < b ? a : b, hi = a > b ? a : b;
    lo = lo < c ? lo : c; hi = (hi > c ? hi : c) + sz;
    /* one span when the three buffers lie next to each other, so that 2 MB blocks across their edges count too */
    if (hi - lo <= 3 * sz + 65536) huge_span(lo, hi);
    else { huge_span(a, a + sz); huge_span(b, b + sz); huge_span(c, c + sz); }
}
#endif
__asm__(".pushsection .text.unlikely,\"ax\",@progbits\n.skip 1792\n.popsection");
