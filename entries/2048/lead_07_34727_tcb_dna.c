/* SPDX-License-Identifier: MIT
 * tcb_dna. Derived from or crediting these autoprize entries: antoine-olivier #6314; apullin #5577 #5647 #5709 #5771
 * #5825 #5893 #5908 #7652 #7676 #8804 #8826 #9439 #13562; CubeJerry #2311 #9088; isultanov #25025; Lexovian #6455 #14933
 * #16885 #29403; saatvik-viniak #3673 #5700 #7550 #7572 #9018 #11505 #16797 #24976 #26208; SohaibAli9 #24440 #26112
 * #26133; tcb_dna #3515 #5635 #5762 #5821 #5892 #6991 #7360 #7829 #8230 #8290 #9058 #9129 #11847 #28125; tugay #5630
 * #5739 #23870; zmtrx #17645.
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

static __attribute__((noinline, cold)) void gemm_fallback(
 const float * restrict A, const float * restrict B, float * restrict C,
 int M, int N, int K) {
 if (M <= 0 || N <= 0) return;
 if (K <= 0) {
  for (size_t i = 0; i < (size_t)M * (size_t)N; ++i) C[i] = 0.0f;
  return;
 }
 for (int i = 0; i < M; ++i) {
  float *c_row = C + (size_t)i * (size_t)N;
  for (int j = 0; j < N; ++j) c_row[j] = 0.0f;
  for (int k = 0; k < K; ++k) {
   float a = A[(size_t)i * (size_t)K + (size_t)k];
   const float *b_row = B + (size_t)k * (size_t)N;
   for (int j = 0; j < N; ++j) c_row[j] += a * b_row[j];
  }
 }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#define H 128
#define LD2 1040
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
#define NHC static __attribute__((noinline, noclone, hot, aligned(64)))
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

#define NB 43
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
#define HRED(r0,r1,t0,t1,t2,t3,p0,p1) "vextractf128 $1,%%ymm" #r0 ",%%xmm" #t0 "\n\tvaddps %%xmm" #t0 ",%%xmm" #r0 ",%%xmm" #t0 "\n\tvextractf128 $1,%%ymm" #r1 ",%%xmm" #t1 "\n\tvaddps %%xmm" #t1 ",%%xmm" #r1 ",%%xmm" #t1 "\n\tvshufps $0x88,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t2 "\n\tvshufps $0xdd,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t3 "\n\tvsubps %%xmm" #t3 ",%%xmm" #t2 ",%%xmm" #t2 "\n\tvmovlps %%xmm" #t2 ",(%[" #p0 "])\n\tvmovhps %%xmm" #t2 ",(%[" #p1 "])\n\t"

#define PK_ACC(R,O) "vaddps " #O "(%[out]),%%ymm" #R ",%%ymm" #R "\n\t"
#define T5_ROWS(A,Y0,Y1) BC(#A "(%[ap])",12) BC("32+" #A "(%[ap])",13) LDY(Y0,14) LDY(Y1,15) FMA(14,12,0) FMA(15,12,1) FMA(14,13,2) FMA(15,13,3)
#define T5_STD(A,O) T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])") LDY(#O "(%[ys])",8) LDY("32+" #O "(%[ys])",9) SUBY(8,14,10) SUBY(9,15,11) STY(10,#O "(%[ys])") STY(11,"32+" #O "(%[ys])")
#define T5_STEP(N) T5_ROWS(64,"0(%[xp])","64(%[xp])") \
 LDY("0(%[yp])",8) LDY("64(%[yp])",9) SUBY(8,14,10) SUBY(9,15,11) \
 STY(10,"0(%[yp])") STY(11,"64(%[yp])") \
 "vmovaps %%ymm14,%%ymm8\n\tvmovaps %%ymm15,%%ymm9\n\t" \
 T5_ROWS(68,"32(%[xp])","96(%[xp])") \
 LDY("32(%[yp])",12) LDY("96(%[yp])",13) \
 N(8,14,4) N(9,15,5) SUBY(12,14,12) SUBY(13,15,13) \
 N(10,12,6) N(11,13,7) STY(12,"32(%[yp])") STY(13,"96(%[yp])") \
 T5_STD(0,0) T5_STD(4,256) \
 "addq $512,%[xp]\n\taddq $512,%[yp]\n\taddq $512,%[xs]\n\taddq $512,%[ys]\n\t"
NH void first_panel_dual(float *out, float *panel, float *py, float *bias, const float *a) {
 _Pragma("GCC unroll 1")
 for (int h = 0; h < 32; h += 16) {
  const float *ap = a, *xp = panel + 32 + 4 * h, *xs = panel + h;
  float *yp = py + 32 + 4 * h, *ys = py + h;
  uint64_t gc = 8;
  __asm__ __volatile__(
   ZXY(1) ZXY(0) ZXY(2) ZXY(3) ZXY(5) ZXY(4) ZXY(7) ZXY(6)
   ".p2align 6\n\t.nops 32\n\t1:\n\t"
   T5_STEP(FNMA) "addq $8,%[ap]\n\t" T5_STEP(FMA)
   "addq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 1b\n\taddq $96,%[ap]\n\tdecl %k[gc]\n\tjnz 1b\n\t"
   PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160)
   STY(4,"0(%[xs])") STY(5,"32(%[xs])") STY(6,"0(%[bias])") STY(7,"32(%[bias])")
   STY(0,"0(%[out])") STY(1,"32(%[out])") STY(2,"128(%[out])") STY(3,"160(%[out])")
   : [xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
   : [out]"r"(out+h),[bias]"r"(bias+h)
   : CLOB16);
 }
}
#undef T5_STEP
#undef T5_ROWS
#undef T5_STD

#define FP_BLK(A0,A1,D0,D1,D2,D3) BC(#A0 "(%[ap])",12) BC(#A1 "(%[ap])",13) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) FMA4(0,4,1,5) LDY(#D2 "(%[d])",14) LDY(#D3 "(%[d])",15) FMA4(2,6,3,7)
#define FP_P2(D0,D1,N0,N1,R0,R1,R2,R3,B0,B1,N) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) N #N0 "(%[d]),%%ymm14,%%ymm" #B0 "\n\t" FMA(14,12,R0) FMA(14,13,R1) N #N1 "(%[d]),%%ymm15,%%ymm" #B1 "\n\t" FMA(15,12,R2) FMA(15,13,R3)
#define FP_STEP(N) FP_BLK(64,96,0,64,256,320) \
 FP_BLK(0,32,-128,-96,-64,-32) \
 BC("68(%[ap])",12) BC("100(%[ap])",13) \
 FP_P2(32,96,0,64,0,4,1,5,8,9,N) \
 FP_P2(288,352,256,320,2,6,3,7,10,11,N) \
 FP_BLK(4,36,128,160,192,224)
NH void first_panel(float *out, const float *ap, float *dst, float *bias) {
 float *d = dst + 32;
 unsigned long gc = 8;
 __asm__ __volatile__(
  ZXY(0) ZXY(1) ZXY(2) ZXY(3) ZXY(4) ZXY(5) ZXY(6) ZXY(7) ZXY(8) ZXY(9) ZXY(10) ZXY(11)
  ".p2align 6\n\t.nops 32\n\t1:\n\t"
  FP_STEP("vfnmadd231ps ") "addq $512,%[d]\n\taddq $8,%[ap]\n\t" FP_STEP("vfmadd231ps ")
  "addq $512,%[d]\n\taddq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 1b\n\taddq $96,%[ap]\n\tdecl %k[gc]\n\tjnz 1b\n\t"
  STY(8,"0(%[bias])") STY(9,"32(%[bias])") STY(10,"64(%[bias])") STY(11,"96(%[bias])")
  STY(0,"0(%[out])") STY(1,"32(%[out])") STY(2,"64(%[out])") STY(3,"96(%[out])")
  STY(4,"128(%[out])") STY(5,"160(%[out])") STY(6,"192(%[out])") STY(7,"224(%[out])")
  : [ap]"+&r"(ap),[d]"+&r"(d),[gc]"+&r"(gc)
  : [out]"r"(out),[bias]"r"(bias)
  : CLOB16);
}
#undef FP_STEP
#undef FP_BLK
#undef FP_P2

#define NEXT_XI BC("8(%[x])",14) BC("12(%[x])",15)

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
#define COMMA_ ,
#define W3 "%{vex3%} "
#define W4 "%{disp32%} "
#define L(B,o,r) "vmovaps " #B "+" #o "(%%rax),%%ymm" #r "\n\t"
#define B(O,o,r) "vbroadcastss " #O "+" #o "(%%rdx),%%ymm" #r "\n\t"
#define BL(O,o,r) BL1(O) B(O,o,r)
#define BL1(O) BL_##O
#define BL_0 ""
#define BL_8 W4
#define BL_16 W4
#define BL_24 W4
#define BL_128 W4
#define M(a,b,c) "vfmadd231ps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define A(a,b,c) "vaddps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define D(a,b,c) "vsubps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define A0 A
#define A1 D
#define M0 M
#define M1(a,b,c) "vfnmadd231ps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define P(o,p,r) "vaddps " #o "(" #p "),%%ymm" #r ",%%ymm" #r "\n\t"
#define S(o,p,r) "vmovaps %%ymm" #r "," #o "(" #p ")\n\t"
#define R(o,p,r) "vmovaps " #o "(" #p "),%%ymm" #r "\n\t"
#define Q(o,r) "vbroadcastss " #o "(%%rdi),%%ymm" #r "\n\t"
#define F(h,...) F1(h,__VA_ARGS__)
#define F1(h,...) "prefetch" #h " " #__VA_ARGS__ "\n\t"
#define IN8(x,a,b,c,d) D(x,2,a) D(x,3,b) D(x,4,c) D(x,5,d)
#define IN_ Q(0,0) Q(4,1) R(0,%%rcx,2) R(32,%%rcx,3) R(64,%%rcx,4) R(96,%%rcx,5) F(H,(%%r8,%%r11)) F(H,(%%r8)) "leaq (%%r8,%%r11,2),%%r8\n\t" IN8(0,8,9,10,11) IN8(1,12,13,14,15)
#define INC_ F(t0,(%%rsi)) F(t0,64(%%rsi)) F(t0,128(%%rsi)) F(t0,192(%%rsi))
#define T4_(PAD,G,G0,Z) "movl $8,%%r10d\n\tjmp 1f\n\t.p2align 8\n\t.nops 128+" #PAD "\n\t1:\n\t" G0(-512,0) "2:\n\t" G(-512,0,0,8,0) G(0,8,512,16,1) G(512,16,1024,24,0) \
 "decl %%r10d\n\tjz 3f\n\t" G(1024,24,1536,128,1) "addq $128,%%rdx\n\taddq $2048,%%rax\n\tjmp 2b\n\t.p2align 4,0x90\n\t3:\n\t" Z(1024,24) "addq $-14336,%%rax\n\taddq $128,%%rdx\n\t" EN_(8)
#define EN_(n) "addq $8,%%rdi\n\taddq $256,%%rsi\n\t" QS_ "leaq (%%r8,%%r11,2),%%r8\n\tmovl $" #n ",%%r10d\n\tdecl %%r9d\n\tjnz 1b\n\t"
#define TF_(NAME,INI,LOOP,QA,QV) static __attribute__((noinline, hot, aligned(256))) void NAME(const float *b, const float *ne, float *c, QA const float *next, int ldb, const float *a, const float *x, unsigned long ic) { \
 register const float *pf __asm__("r8") = next ? next : b; register unsigned long st __asm__("r11") = next ? (unsigned long)ldb * 4 : 0, n __asm__("r9") = ic, gc __asm__("r10"); const float *q = QV; b += 160; \
 __asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc) : "c"(ne), "r"(st) : CLOB16); }
#define G0(X,Y,U,V,g) L(X,0,4) L(X,32,5) A##g(4,0,6) A##g(5,3,7) M##g(7,6,8) A##g(4,2,4) A##g(5,1,5) L(X,64,6) L(X,96,7) M##g(5,4,12) A##g(7,3,4) A##g(6,0,5) M##g(4,5,9) B(Y,0,4) B(Y,32,5) A##g(7,1,7) A##g(6,2,6) M##g(7,6,13) \
L(X,-64,6) M(6,5,14) M(6,4,10) L(X,-32,6) M(6,4,11) M(6,5,15) L(X,-96,6) L(X,-128,7) M(7,5,12) M(7,4,8) M(6,4,9) M(6,5,13) L(X,288,4) L(X,256,5) A##g(4,1,6) A##g(5,0,7) \
A##g(5,2,5) A##g(4,3,4) M##g(4,7,10) L(X,352,4) L(X,320,7) A##g(7,0,0) W3 A##g(7,2,2) M##g(6,5,14) A##g(4,1,1) B(Y,36,5) L(X,192,6) A##g(4,3,3) M##g(3,0,11) M##g(1,2,15) B(V,68,0) L(X,160,2) \
L(X,128,3) B(Y,4,4) B(V,96,1) M(3,5,12) M(2,5,13) M(2,4,9) M(3,4,8) M(6,4,10) M(6,5,14) B(V,100,2) L(X,224,3) M(3,4,11) M(3,5,15) B(V,64,3) 
#define H0(X,Y) B(Y,68,0) B(Y,96,1) B(Y,100,2) B(Y,64,3) 
#define Z0(X,Y) W3 L(X,0,4) F(t0,256(%%rsi)) L(X,32,5) W3 A1(5,1,6) A1(4,2,7) M1(6,7,12) W3 A1(5,3,6) L(X,96,7) W3 A1(4,0,5) W3 L(X,64,4) M1(6,5,8) A1(4,0,5) W3 A1(7,3,6) W3 A1(7,1,7) M1(6,5,9) \
B(Y,0,5) W3 A1(4,2,6) M1(7,6,13) B(Y,32,4) L(X,-64,6) M(6,5,10) M(6,4,14) L(X,-32,7) W3 L(X,-128,6) M(7,5,11) M(7,4,15) M(6,4,12) W3 L(X,-96,7) M(6,5,8) W3 L(X,256,6) \
M(7,5,9) W3 A1(6,2,5) M(7,4,13) W3 A1(6,0,4) L(X,288,7) W3 A1(7,3,6) M1(6,4,10) W3 A1(7,1,4) L(X,352,6) L(X,320,7) M1(4,5,14) B(Y,36,4) F(t0,320(%%rsi)) A1(7,2,5) W3 A1(7,0,2) \
A1(6,3,0) W3 L(X,160,7) W3 A1(6,1,3) M1(0,2,11) L(X,128,1) W4 B(Y,4,6) M(1,4,12) W3 L(X,224,0) L(X,192,2) M(2,6,10) M(7,4,13) M(2,4,14) W3 S(64,%%rsi,10) M(0,4,15) \
W4 Q(12,2) W4 Q(8,4) M(1,6,8) M(0,6,11) M(7,6,9) W3 R(64,%%rcx,1) W3 S(32,%%rsi,9) W3 R(96,%%rcx,0) W3 S(160,%%rsi,13) W3 S(192,%%rsi,14) S(0,%%rsi,8) S(128,%%rsi,12) \
S(96,%%rsi,11) W3 D(2,1,14) F(t0,448(%%rsi)) R(0,%%rcx,6) D(2,6,12) D(4,6,8) W3 D(4,1,10) M1(3,5,15) S(224,%%rsi,15) R(32,%%rcx,7) F(t0,384(%%rsi)) \
D(4,7,9) W3 D(2,0,15) D(2,7,13) W3 D(4,0,11) 
#undef H
#define H t0
#define QS_ ""
TF_(p128_store,IN_ INC_,T4_(33,G0,H0,Z0),,0)
#undef H
#undef QS_
#define G1(X,Y,U,V,g) L(X,0,4) L(X,32,5) A##g(4,2,6) A##g(5,3,7) M##g(7,6,8) W3 A##g(4,0,4) A##g(5,1,5) M##g(5,4,12) L(X,64,4) L(X,96,5) W3 A##g(5,3,6) A##g(4,2,7) M##g(6,7,9) A##g(5,1,5) B(Y,0,6) B(Y,32,7) A##g(4,0,4) \
M##g(5,4,13) L(X,-64,4) L(X,-32,5) M(4,6,10) M(4,7,14) M(5,6,11) M(5,7,15) L(X,-128,4) M(4,6,8) M(4,7,12) L(X,-96,4) M(4,6,9) M(4,7,13) L(X,256,4) L(X,288,5) A##g(5,1,6) \
A##g(4,2,7) A##g(4,0,4) A##g(5,3,5) M##g(5,7,10) M##g(6,4,14) L(X,320,4) L(X,352,5) A##g(4,0,0) A##g(5,3,3) B(Y,36,6) L(X,128,7) A##g(5,1,1) A##g(4,2,2) M##g(1,0,15) M##g(3,2,11) L(X,160,1) B(Y,4,3) \
B(V,100,0) L(X,224,4) M(7,3,8) M(7,6,12) M(1,6,13) M(1,3,9) L(X,192,5) M(5,3,10) B(V,96,1) B(V,68,2) M(5,6,14) M(4,3,11) M(4,6,15) B(V,64,3) 
#define H1(X,Y) B(Y,100,0) B(Y,96,1) B(Y,68,2) B(Y,64,3) 
#define Z1(X,Y) L(X,0,4) L(X,32,5) W3 A1(4,0,6) A1(5,3,7) W3 A1(4,2,4) A1(5,1,5) M1(5,6,12) W3 L(X,96,5) W3 L(X,64,6) M1(7,4,8) A1(5,3,4) A1(6,2,7) M1(4,7,9) B(Y,32,4) A1(5,1,7) B(Y,0,5) \
W3 A1(6,0,6) M1(7,6,13) L(X,-32,6) W3 L(X,-64,7) M(6,5,11) M(6,4,15) M(7,5,10) M(7,4,14) L(X,-128,6) W3 L(X,-96,7) M(6,4,12) M(6,5,8) M(7,4,13) L(X,256,6) M(7,5,9) \
W3 L(X,288,4) W3 A1(4,3,5) A1(6,0,7) W3 A1(6,2,6) M1(5,6,10) W3 A1(4,1,5) B(Y,4,6) W3 L(X,352,4) A1(4,1,1) A1(4,3,3) M1(5,7,14) L(X,320,4) W3 L(X,128,5) M(5,6,8) W3 A1(4,0,7) \
B(Y,36,0) M(5,0,12) W3 L(X,160,5) M(5,6,9) W3 A1(4,2,2) M(5,0,13) M1(1,7,15) W3 L(X,224,4) W3 L(X,192,5) S(32,%%rsi,9) S(128,%%rsi,12) M1(3,2,11) M(5,0,14) M(4,6,11) \
F(t0,320(%%rsi)) F(t1,384(%%rbx)) W3 S(192,%%rsi,14) F(t1,128(%%rbx)) S(96,%%rsi,11) Q(8,1) F(t0,448(%%rsi)) Q(12,7) W3 S(0,%%rsi,8) M(4,0,15) R(0,%%rcx,2) \
W3 S(224,%%rsi,15) R(96,%%rcx,3) D(7,2,12) F(t0,384(%%rsi)) M(5,6,10) R(32,%%rcx,0) S(160,%%rsi,13) S(64,%%rsi,10) F(t1,256(%%rbx)) W3 D(1,2,8) F(t0,256(%%rsi)) \
R(64,%%rcx,4) W3 D(7,3,15) F(t1,0(%%rbx)) W3 D(1,3,11) D(1,4,10) D(7,0,13) F(H,(%%r8)) W3 D(7,4,14) D(1,0,9) F(H,(%%r8,%%r11)) 
#undef H
#define H t0
#define QS_ "addq $512,%%rbx\n\t"
TF_(p128_store_q,IN_ INC_,T4_(33,G1,H1,Z1),const float *qq COMMA_,qq)
#undef H
#undef QS_
#define G2(X,Y,U,V,g) L(X,0,4) L(X,32,5) A##g(4,2,6) A##g(5,3,7) M##g(7,6,8) A##g(4,0,4) A##g(5,1,5) L(X,64,6) L(X,96,7) M##g(5,4,12) A##g(7,3,4) A##g(6,2,5) M##g(4,5,9) B(Y,0,4) B(Y,32,5) A##g(7,1,7) A##g(6,0,6) M##g(7,6,13) \
L(X,-64,6) M(6,5,14) M(6,4,10) L(X,-32,6) M(6,5,15) M(6,4,11) L(X,-128,6) L(X,-96,7) M(6,4,8) M(6,5,12) M(7,5,13) M(7,4,9) L(X,256,4) L(X,288,5) A##g(5,3,6) A##g(4,2,7) \
A##g(4,0,4) A##g(5,1,5) M##g(6,7,10) L(X,320,6) L(X,352,7) M##g(5,4,14) A##g(7,1,1) A##g(7,3,3) B(Y,36,4) L(X,128,5) A##g(6,2,2) A##g(6,0,0) M##g(3,2,11) M##g(1,0,15) L(X,160,1) B(Y,4,3) B(V,100,0) \
L(X,224,6) L(X,192,2) M(5,3,8) M(5,4,12) M(1,4,13) M(1,3,9) M(2,3,10) M(2,4,14) B(V,96,1) B(V,68,2) M(6,4,15) M(6,3,11) B(V,64,3) 
#define H2(X,Y) B(Y,100,0) B(Y,96,1) B(Y,68,2) B(Y,64,3) 
#define Z2(X,Y) L(X,0,4) L(X,32,5) A1(4,2,6) A1(5,3,7) M1(7,6,8) A1(5,1,6) A1(4,0,7) L(X,64,5) M1(6,7,12) W3 L(X,96,4) W3 A1(5,0,6) A1(5,2,7) W3 A1(4,3,5) M1(5,7,9) W4 B(Y,32,5) W4 B(Y,0,7) \
A1(4,1,4) M1(4,6,13) L(X,-64,4) L(X,-32,6) M(4,5,14) M(6,5,15) M(6,7,11) W3 L(X,-128,6) M(6,7,8) M(4,7,10) L(X,-96,4) M(6,5,12) M(4,5,13) L(X,256,6) W3 L(X,288,5) M(4,7,9) \
W3 A1(6,0,4) W3 A1(5,1,7) A1(5,3,5) M1(7,4,14) W3 L(X,352,4) W3 L(X,320,7) A1(6,2,6) A1(7,2,2) W3 A1(7,0,0) M1(5,6,10) W4 B(Y,4,7) W3 A1(4,3,5) W3 L(X,160,6) A1(4,1,3) L(X,224,1) \
L(X,128,4) M(4,7,8) M1(5,2,11) M(6,7,9) M(1,7,11) B(Y,36,2) M(6,2,13) L(X,192,5) M1(3,0,15) M(5,2,14) M(5,7,10) F(H,(%%r8)) P(96,%%rsi,11) M(4,2,12) W3 P(160,%%rsi,13) \
P(128,%%rsi,12) S(160,%%rsi,13) W3 P(224,%%rsi,15) W3 P(32,%%rsi,9) W3 P(64,%%rsi,10) P(192,%%rsi,14) W3 S(128,%%rsi,12) S(32,%%rsi,9) W3 P(0,%%rsi,8) F(t0,320(%%rsi)) \
W3 S(192,%%rsi,14) R(32,%%rcx,6) Q(12,0) Q(8,3) W3 R(0,%%rcx,5) S(0,%%rsi,8) F(t0,256(%%rsi)) S(96,%%rsi,11) M(1,2,15) S(64,%%rsi,10) F(t0,384(%%rsi)) S(224,%%rsi,15) \
D(0,6,13) D(3,5,8) W3 R(96,%%rcx,7) W3 D(3,6,9) W3 D(0,5,12) R(64,%%rcx,4) D(0,4,14) D(3,4,10) D(0,7,15) D(3,7,11) F(t0,448(%%rsi)) F(H,(%%r8,%%r11)) 
#undef H
#define H t1
#define QS_ ""
TF_(p128_add,IN_ INC_,T4_(0,G2,H2,Z2),,0)
#undef H
#undef QS_
#define G3(X,Y,U,V,g) W3 L(X,0,4) W3 L(X,32,5) W3 A##g(4,1,6) A##g(5,0,7) W3 A##g(5,3,5) A##g(4,2,4) M##g(5,6,8) L(X,64,5) L(X,96,6) M##g(7,4,12) W3 A##g(6,3,4) W3 A##g(5,1,7) M##g(4,7,9) A##g(6,0,4) BL(Y,0,6) B(Y,32,7) \
A##g(5,2,5) M##g(4,5,13) L(X,-64,4) W3 L(X,-32,5) M(4,6,10) M(4,7,14) M(5,7,15) M(5,6,11) W3 L(X,-96,4) L(X,-128,5) M(5,7,12) M(5,6,8) M(4,7,13) M(4,6,9) W3 L(X,256,4) \
W3 A##g(4,1,5) A##g(4,2,4) W3 L(X,288,6) W3 A##g(6,3,7) A##g(6,0,6) M##g(7,5,10) L(X,352,5) W3 L(X,320,7) W3 A##g(5,3,3) A##g(5,0,5) M##g(6,4,14) B(V,96,0) W3 L(X,128,4) A##g(7,1,1) A##g(7,2,2) \
M##g(3,1,11) M##g(5,2,15) W3 L(X,160,2) B(Y,4,3) B(V,68,1) L(X,192,5) B(Y,36,6) M(4,6,12) M(4,3,8) M(2,6,13) M(2,3,9) M(5,3,10) B(V,100,2) L(X,224,4) M(5,6,14) M(4,6,15) \
M(4,3,11) B(V,64,3) 
#define H3(X,Y) B(Y,96,0) B(Y,68,1) B(Y,100,2) B(Y,64,3) 
#define Z3(X,Y) L(X,0,4) W3 L(X,32,5) W3 A1(5,0,6) W3 A1(5,3,7) W3 A1(4,2,5) W3 A1(4,1,4) M1(6,5,12) M1(7,4,8) L(X,96,5) A1(5,0,6) W3 L(X,64,4) A1(5,3,7) A1(4,1,5) A1(4,2,4) M1(7,5,9) B(Y,0,5) \
W4 B(Y,32,7) M1(6,4,13) L(X,-64,4) W3 L(X,-32,6) M(6,7,15) M(6,5,11) L(X,-128,6) M(4,5,10) M(4,7,14) W3 L(X,-96,4) M(6,5,8) M(4,5,9) M(4,7,13) L(X,256,5) M(6,7,12) \
L(X,288,4) W3 A1(5,1,6) W3 A1(5,2,7) A1(4,0,5) M1(5,7,14) L(X,320,5) L(X,352,7) A1(4,3,4) A1(5,2,2) M1(4,6,10) A1(7,3,4) W3 A1(5,1,6) B(Y,36,3) A1(7,0,1) W3 L(X,128,5) M1(1,2,15) \
M1(4,6,11) W3 R(68352,%%rbx,0) M(5,3,12) B(Y,4,7) W3 L(X,160,1) M(5,7,8) W3 L(X,224,2) P(0,%%rsi,8) M(1,7,9) M(2,3,15) L(X,192,4) M(1,3,13) W3 A(0,8,6) M(4,3,14) \
W3 P(0,%%rbx,8) S(68352,%%rsi,6) P(32,%%rsi,9) W3 R(68384,%%rbx,5) W3 A(0,8,1) R(68480,%%rbx,3) P(128,%%rsi,12) S(0,%%rbx,8) A(5,9,6) W3 P(32,%%rbx,9) W3 S(32,%%rbx,9) \
W3 A(5,9,0) W3 S(68384,%%rbx,0) W3 S(68352,%%rbx,1) A(3,12,5) M(2,7,11) M(4,7,10) P(128,%%rbx,12) W3 S(128,%%rbx,12) W3 A(3,12,0) P(160,%%rsi,13) S(68480,%%rbx,0) \
S(68480,%%rsi,5) W3 R(68512,%%rbx,1) A(1,13,2) W3 S(68384,%%rsi,6) R(68416,%%rbx,4) P(160,%%rbx,13) W3 A(1,13,7) W3 S(160,%%rbx,13) P(64,%%rsi,10) W3 S(68512,%%rbx,7) \
A(4,10,3) P(64,%%rbx,10) W3 P(224,%%rsi,15) W3 P(192,%%rsi,14) A(4,10,0) S(68512,%%rsi,2) R(68544,%%rbx,5) W3 P(96,%%rsi,11) A(5,14,6) S(68544,%%rsi,6) \
W3 S(68416,%%rbx,0) W3 R(68448,%%rbx,1) A(1,11,7) W3 S(68416,%%rsi,3) S(64,%%rbx,10) P(192,%%rbx,14) R(0,%%rcx,4) W3 P(96,%%rbx,11) W3 S(68448,%%rsi,7) R(68576,%%rbx,2) \
W4 Q(8,6) W4 Q(12,0) D(6,4,8) A(2,15,3) W3 A(5,14,7) S(192,%%rbx,14) P(224,%%rbx,15) S(96,%%rbx,11) A(1,11,5) W3 S(68544,%%rbx,7) W3 S(68576,%%rsi,3) W3 R(32,%%rcx,1) \
R(96,%%rcx,7) S(68448,%%rbx,5) F(H,(%%r8,%%r11)) W3 A(2,15,3) D(6,1,9) R(64,%%rcx,5) W3 S(68576,%%rbx,3) D(0,5,14) W3 D(6,7,11) D(0,1,13) W3 S(224,%%rbx,15) D(0,7,15) \
D(0,4,12) W3 D(6,5,10) F(H,(%%r8)) 
#undef H
#define H t1
#define QS_ "addq $256,%%rbx\n\t"
TF_(p128_u3_,IN_,T4_(36,G3,H3,Z3),float *d COMMA_,d)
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
#undef A0
#undef A1
#undef M0
#undef M1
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
#undef BL
#undef BL1
#undef BL_0
#undef BL_8
#undef BL_16
#undef BL_24
#undef BL_128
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

static inline void sa_finish(float *dst, V a, V b) {
 V t = VA(a, b);
 __m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
 _mm_storel_pi((__m64 *)dst, _mm_sub_ps(_mm_shuffle_ps(l, l, 0x88), _mm_shuffle_ps(l, l, 0xdd)));
}
static inline void sa_twins(float *dst, float *other, V p, V q) {
 __m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
 __m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
 __m128 sums = _mm_sub_ps(_mm_shuffle_ps(a, b, 0x88), _mm_shuffle_ps(a, b, 0xdd));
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

NH void sa_s312(float *restrict a, float *restrict b, const float *restrict c) {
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

NH void sa_tail(const float *restrict a12) {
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
#define DOT7_PAIR(O,H,F,E,R,S,N) DOT7_LOAD(O,j) N(10,11,H) DOT7_DIFF(O,j,y) N(10,11,F) DOT7_DIFF(O,j,p) N(10,11,E) FMA(10,12,R) FMA(10,13,S) FMA(11,14,R) FMA(11,15,S)
#define DOT7_GROUP(O,D,N) DOT7_PLAIN(O,D) BC("64+" #D "(%[a])",12) BC("96+" #D "(%[a])",13) BC("68+" #D "(%[a])",14) BC("100+" #D "(%[a])",15) DOT7_PAIR(128+O,0,2,4,6,8,N) DOT7_PAIR(192+O,1,3,5,7,9,N) DOT7_PLAIN(256+O,4+D)
#define DOT7_STEP(D,N) DOT7_GROUP(-256,D,N) "addq $512,%[j]\n\taddq $512,%[i]\n\t"
static __attribute__((noinline, hot, aligned(256), optimize("O2"))) void packed_t23(
  float *x, float *y, float *p, float *bias, const float *left, float *out) {
 for (long half = 0; half < 2; ++half) {
  long i = 256, j = 192 * half + 256;
  const float *a = left;
  __asm__ volatile(
   ZYY(0) ZYY(1) ZYY(2) ZYY(3) ZYY(4) ZYY(5) ZYY(6) ZYY(7) ZYY(8) ZYY(9)
   ".p2align 6\n\t.nops 32\n\t1:\n\t"
   DOT7_STEP(0,FNMA) DOT7_STEP(8,FMA) DOT7_STEP(16,FNMA) DOT7_STEP(24,FMA)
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

static __attribute__((noinline, noclone, hot, aligned(256), optimize("O2"))) void packed256(
 float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi) {
 float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;
 float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;
 float *c12=C+RT, *c21=C+DN, *c22=c21+RT;
 for (int k=3; k>=0; --k) {
  float *p=B+k*PANEL;
  first_panel(C+CP(k),a11,p,p+4096);
  p128_store_q(p,p+4096,C+CP(k)+2*PAD_STRIDE,a21+(3-k)*63*128,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63);
 }
 sa_s312(a11,a21,a22);
 for (int k=3; k>=0; --k) {
  float *t=b12+k*PANEL;
  first_panel(c22+CP(k),a11,t,ny[k]);
  p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a11+2*H,POOL.x3+2,63);
 }
 for (int k=0; k<4; ++k) {
  packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k));
  p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:A_str2,32,a21+2*H,POOL.x7+2,63);
 }
 for (int k=3; k>=0; --k)
  p128_u3(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:b22,32);
 sa_tail(a12);
 for (int k=0; k<4; ++k) {
  float *p=b22+k*PANEL;
  p128_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21+3*PANEL,32,A_str2,xi,64);
 }
 for (int k=3; k>=0; --k) {
  float *p=b21+k*PANEL;
  first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12);
  p128_add(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:a22,32,a12+2*H,POOL.x2+2,63);
 }
 for (int k=0; k<4; ++k)
  p128_add(b12+k*PANEL,ny[k],c21+CP(k),k<3?b12+(k+1)*PANEL:next_b,k<3?32:next_lb,a22,POOL.x4,64);
}

static union { float f[8][16][PBUF]; char _hp[35651584]; } TOP2 __attribute__((aligned(2097152)));
static const unsigned char PO[8][43] = {{14,9,37,5,30,2,10,21,19,23,40,20,29,39,34,17,0,26,32,33,1,15,12,28,22,25,24,6,31,13,36,18,16,8,27,4,41,3,11,38,35,7,42},
 {11,13,18,2,31,23,21,41,24,36,22,16,26,35,42,33,40,28,37,27,20,15,12,1,34,4,9,10,19,30,25,7,32,8,3,38,14,17,0,5,6,39,29},
 {29,37,27,7,15,9,34,13,28,16,42,5,14,35,1,4,12,25,32,30,33,11,38,6,2,21,18,23,24,41,8,40,17,26,20,22,0,3,36,19,39,31,10},
 {3,34,28,1,14,10,38,6,8,20,9,11,23,27,7,0,32,2,13,30,41,17,4,22,21,37,42,36,12,19,31,29,16,33,26,15,39,18,25,5,35,40,24},
 {36,23,5,3,8,26,12,18,34,13,16,14,37,35,10,19,25,39,21,0,30,29,28,38,32,42,4,31,7,11,1,20,40,6,27,2,9,15,17,22,33,41,24},
 {22,0,32,29,19,15,11,26,16,21,3,12,1,25,23,9,24,34,42,41,5,13,27,4,30,36,18,6,35,20,39,17,40,7,37,14,28,2,38,10,8,33,31},
 {14,0,24,22,7,26,11,3,37,1,28,6,29,9,2,17,39,31,38,32,8,35,34,23,19,4,27,13,40,12,10,20,36,42,41,15,5,18,25,16,30,33,21},
 {22,19,13,23,20,12,42,31,15,21,17,4,10,8,16,1,9,2,34,35,11,5,40,24,14,32,38,6,37,39,25,36,30,3,33,7,41,27,26,28,29,18,0}},
 PS[8][43] = {{23,11,37,40,2,24,4,25,17,16,21,10,5,20,31,1,36,26,15,30,0,12,39,33,14,41,13,34,22,18,27,8,6,28,32,9,35,38,29,19,42,7,3},
 {25,31,32,23,3,35,39,2,40,37,21,26,14,30,20,5,42,16,38,33,18,0,7,24,36,9,29,10,28,12,8,41,17,13,19,11,1,6,4,22,27,15,34},
 {9,13,37,20,2,1,11,14,32,0,6,4,5,23,3,33,38,34,31,10,27,21,35,12,40,17,26,25,22,18,29,8,19,30,16,28,39,41,7,42,24,15,36},
 {28,27,41,20,8,35,23,25,33,24,6,17,32,0,29,15,30,19,3,2,11,5,38,7,22,4,37,14,42,10,34,21,13,36,1,26,31,9,12,39,40,16,18},
 {5,11,26,15,38,27,7,31,14,16,21,22,9,28,41,24,6,4,13,10,0,20,3,8,30,1,18,42,34,12,25,39,35,17,33,36,2,32,19,37,29,23,40},
 {9,37,7,8,11,3,1,14,18,13,27,17,22,32,0,16,5,40,31,23,26,4,41,12,34,28,10,2,38,42,36,24,39,35,29,6,30,20,21,15,25,33,19},
 {38,7,40,16,37,18,0,29,36,10,1,21,23,27,11,15,20,13,26,12,19,4,14,35,25,28,9,34,39,31,41,8,6,2,33,3,17,32,42,5,30,24,22},
 {22,31,29,12,3,30,1,17,21,6,4,28,26,2,10,11,24,35,18,16,9,15,25,27,41,8,37,0,7,34,23,5,13,20,40,32,36,42,39,33,19,38,14}};
static float *FL[NB];
static int FN;
AI float *get(void) { return FL[--FN]; }
AI void put(float *p) { if ((size_t)(p - AR.s.b[0]) < (size_t)NB * PBUF) FL[FN++] = p; }
static float *OA[7], *OB[7], *OP[7];

AI int ia(int i, int j) { return ((i >> 7) * 2 + ((j >> 7) & 1)) * SAQ + (i & 126) * H + ((j & 64) ? 0 : 16) + 4 * (j & 63); }
AI int blk(int i, int j, int nb) { return nb == 2 ? (i >> 8) * 2 + (j >> 8) : ((i >> 9) * 2 + (j >> 9)) * 4 + ((i >> 8) & 1) * 2 + ((j >> 8) & 1); }
AI void wr(float *p, V v, const int nt) { if (nt) VST(p, v); else VS(p, v); }
typedef __m256i VI;
AI VI top(VI m, V v) { return _mm256_max_epu32(m, _mm256_and_si256(_mm256_set1_epi32(0x7fffffff), _mm256_castps_si256(v))); }
AI uint32_t top8(VI m) { uint32_t t[8], r = 0; _mm256_storeu_si256((VI *)t, m); for (int i = 0; i < 8; ++i) if (t[i] > r) r = t[i]; return r; }
static int apart(uint32_t a, uint32_t b) {
 const int e = (int)(a >> 23) - (int)(b >> 23);
 const float fa = 1.0f + (float)(a & 0x7fffff) * 0x1p-23f, fb = 1.0f + (float)(b & 0x7fffff) * 0x1p-23f;
 return fa > fb * 1.41421356f ? e + 1 : fb > fa * 1.41421356f ? e - 1 : e;
}
static inline int same_scale(uint32_t a, uint32_t b) {
 return a - 0x00800000u < 0x7f000000u && b - 0x00800000u < 0x7f000000u && apart(a, b) == 0;
}
AI void sum4(V a, V b, V c, V d, V *r, const int bs, const int lvl1, const int sg) {
 const V half = _mm256_set1_ps(0.5f);
 if (!bs) { r[0] = sg ? VD(c, d) : VA(c, d); r[1] = sg ? VD(a, r[0]) : VD(r[0], a); r[2] = sg ? VD(c, a) : VD(a, c); r[3] = VM(VD(b, r[1]), half); }
 else { r[0] = VD(b, a); r[1] = sg ? VA(d, r[0]) : VD(d, r[0]); r[2] = sg ? VA(d, b) : VD(d, b); r[3] = lvl1 ? VM(VD(r[1], c), half) : VM(VD(c, r[1]), half); }
}
#define PFS 2
#undef PFS
#define PFS 1
#define PFX(p) do { const float *p_ = (p); if (!nt) { PF0(p_); PF0(p_ + h); PF0(p_ + qd); PF0(p_ + qd + h); } } while (0)
#define S4(p, r) do { V a_ = VLU(p), b_ = VLU((p) + h), c_ = VLU((p) + qd), d_ = VLU((p) + qd + h); \
 sum4(a_, b_, c_, d_, r, bs, nt, sg); } while (0)
#define W4(o, r) do { wr(d0 + (o), (r)[0], nt); wr(d1 + (o), (r)[1], nt); wr(d2 + (o), (r)[2], nt); wr(d3 + (o), (r)[3], nt); } while (0)
AI void sums_raw(const float *restrict X, ptrdiff_t s, const int h, float *const *S, const int bs, const int nt) {
 const int nb = h / 256, nn = nb * nb, D = PFS;
 const ptrdiff_t qd = (ptrdiff_t)h * s;
 if (!bs) for (int i = 0; i < h; i += 2) { for (int j = 0; j < h; j += H) {
  const float *x = X + (size_t)i * s + j;
  const int b = blk(i, j, nb), o0 = ia(i & 255, (j & 255) + 64);
  float *d0 = S[b] + o0, *d1 = S[nn + b] + o0, *d2 = S[2*nn + b] + o0, *d3 = S[3*nn + b] + o0;
#define ONE(c_, g_) { enum { sg = g_ }; const int c = (c_); V r[4]; \
   S4(x + c + 64, r); W4(4 * c, r); S4(x + c + 64 + s, r); W4(4 * c + 8, r); \
   S4(x + c, r); W4(4 * c + 16, r); S4(x + c + s, r); W4(4 * c + 24, r); }
#define PRE(c_) { const int c = (c_); { PFX(x + c + D * s); PFX(x + c + (D + 1) * s); PFX(x + c + 64 + D * s); PFX(x + c + 64 + (D + 1) * s); } }
  if (nt) for (int w = 0; w < 64; w += 16) { PRE(w + 0) ONE(w + 0, 0) ONE(w + 8, 1) }
  else for (int w = 0; w < 64; w += 32) { PRE(w + 0) ONE(w + 0, 0) ONE(w + 8, 0) PRE(w + 16) ONE(w + 16, 1) ONE(w + 24, 1) }
#undef ONE
#undef PRE
 } }
 if (nt) _mm_sfence();
}
#define FN2 static __attribute__((noinline, noclone, hot, aligned(64), optimize("O3")))
FN2 void sums_a_nt(const float *restrict X, float *const *S) { sums_raw(X, 2048, 1024, S, 0, 1); }
FN2 void sums_a_raw(const float *restrict X, float *const *S) { sums_raw(X, 2048, 512, S, 0, 0); }
AI void row_b(const float *restrict X, float *const *S, const int i, const int sg) {
 enum { h = 512, s = 2048, bs = 1, nt = 0 }; const ptrdiff_t qd = (ptrdiff_t)h * s;
 {
  const int ri = i & 255, st = (i & 64) ? 8 : 16;
  const float *x = X + (size_t)i * s;
  for (int bj = 0; bj < h; bj += H) {
   const int b = blk(i, bj, 2), up = ri < H && (bj & H);
   const int o0 = (ri >> 7) * 8 * PANEL + ((ri & 63) >> 1) * 128 + ((bj >> 7) & 1) * 4 * PANEL + ((i & 64) ? (i & 1) * 64 : 32 + (i & 1) * 8);
   float *d0 = S[b] + o0, *d1 = S[4 + b] + o0, *d2 = S[8 + b] + o0, *d3 = S[12 + b] + o0;
   for (int c = 0; c < H; c += 16) {
    const float *p = x + bj + c, *f = p + 3 * s;
    PF1(f); PF1(f + h); PF1(f + qd); PF1(f + qd + h);
    V l[4], r[4];
    S4(p, l); S4(p + 8, r);
    if (up) { V e[4]; S4(p - H, e); for (int z = 0; z < 4; ++z) l[z] = VD(l[z], e[z]); S4(p - H + 8, e); for (int z = 0; z < 4; ++z) r[z] = VD(r[z], e[z]); }
    const int k = (c >> 5) * PANEL + ((i & 64) ? c & 31 : (c & 16) * 4);
    W4(k, l); W4(k + st, r);
   }
  }
 }
}
FN2 void sums_b_raw(const float *restrict X, float *const *S) { for (int i = 0; i < 512; ++i) if (i & 16) row_b(X, S, i, 1); else row_b(X, S, i, 0); }
#undef S4
#undef W4
#undef PFX
#undef PFS
#define PFS 2
AI V KEEP(V v) { __asm__("" : "+x"(v)); return v; }
AI void bpair(const float *restrict x, float *const *d, const int m, const int rt, const int lo, const int sg, V (*sv)[16][5]) {
 const V half = _mm256_set1_ps(0.5f);
 const ptrdiff_t s = 2048, h = 1024, qd = h * s;
 _Pragma("GCC unroll 1") for (int c = 0; c < H; c += 16) {
  const int k = (c >> 5) * PANEL + (lo ? c & 31 : 32 + (c & 16) * 4);
  _Pragma("GCC unroll 2") for (int g = 0; g < 2; ++g) _Pragma("GCC unroll 2") for (int t = 0; t < 2; ++t) {
   const int o = k + (lo ? g * 64 + 8 * t : g * 8 + 16 * t);
   const float *p = x + c + g * s + 8 * t;
   V r[4], *z = sv[g][(c >> 3) + t], v0 = VLU(p), v1 = VLU(p + h), v2 = VLU(p + qd), v3 = VLU(p + qd + h);
   r[0] = KEEP(VD(v1, v0)); r[2] = sg ? KEEP(VA(v3, v1)) : KEEP(VD(v3, v1));
   r[1] = sg ? (rt ? KEEP(VD(r[2], v0)) : KEEP(VA(v3, r[0]))) : rt ? KEEP(VD(KEEP(VA(v3, v0)), v1)) : KEEP(VD(v3, r[0]));
   r[3] = VM(KEEP(VD(r[1], v2)), half);
   if (m == 1) { z[0] = r[0]; z[1] = r[1]; z[2] = v1; z[3] = KEEP(r[3]); z[4] = v3; }
   if (m == 2) { r[0] = VD(r[0], z[0]); r[1] = VD(r[1], z[1]); r[2] = KEEP(VD(r[2], z[4])); r[2] = sg ? VD(r[2], z[2]) : VA(r[2], z[2]); r[3] = VD(KEEP(r[3]), z[3]); }
   _Pragma("GCC unroll 4") for (int q = 0; q < 4; ++q) VST(d[q] + o, r[q]);
  }
 }
}
FN2 void sums_b_nt(const float *restrict X, float *const *S) {
 V sv[2][16][5];
 for (int i = 0; i < 1024; i += 2) for (int j = 0; j < 1024; j += H) {
  const int ri = i & 255, rt = (j >> 7) & 1, b = blk(i, j, 4), m = ri < H ? 1 + rt : 0;
  const int o = (ri >> 7) * 8 * PANEL + rt * 4 * PANEL + ((ri & 63) >> 1) * 128;
  const float *x = X + (size_t)i * 2048 + j;
  float *d[4] = {S[b] + o, S[16 + b] + o, S[32 + b] + o, S[48 + b] + o};
#define BP(lo, sg) do { if (m == 1) bpair(x, d, 1, 0, lo, sg, sv); else if (m == 2) bpair(x, d, 2, 1, lo, sg, sv); else if (rt) bpair(x, d, 0, 1, lo, sg, sv); else bpair(x, d, 0, 0, lo, sg, sv); } while (0)
  if (i & 8) { if (i & 64) BP(1, 1); else BP(0, 1); } else { if (i & 64) BP(1, 0); else BP(0, 0); }
#undef BP
 }
 _mm_sfence();
}

#define EACH_A(o) for (int m_ = 0; m_ < 4; ++m_) for (int o = m_ * SAQ, e_ = o + H * H; o < e_; o += 16)
#define EACH_B(o) for (int m_ = 0; m_ < 16; ++m_) for (int o = m_ * PANEL, e_ = o + H * 32; o < e_; o += 16)
#define EACH_P(o) for (int m_ = 0; m_ < 16; ++m_) for (int o = CP(m_), e_ = o + H * 32; o < e_; o += 16)
FN2 void sums_a_pk(float *restrict a, float *restrict b, float *restrict c, float *restrict d, float *restrict s2, float *restrict s3, float *restrict s4) {
#define RUN(g_) for (int e = k + 64; k < e; k += 8) { V r[4], va = VL(a+k), vb = VL(b+k), vc = VL(c+k), vd = VL(d+k); \
  sum4(va, vb, vc, vd, r, 0, 0, g_); VS(c+k, r[0]); VS(s2+k, r[1]); VS(s3+k, r[2]); VS(s4+k, r[3]); }
 for (int m = 0; m < 4; ++m) for (int k = m * SAQ, f = k + H * H; k < f; ) { RUN(0) RUN(1) }
#undef RUN
}
FN2 void sums_b_pk(float *restrict a, float *restrict b, float *restrict c, float *restrict d, float *restrict t2, float *restrict t3, float *restrict t4) {
#define RUN(g_) for (int e = k + 1024; k < e; k += 8) { V r[4], va = VL(a+k), vb = VL(b+k), vc = VL(c+k), vd = VL(d+k); \
  sum4(va, vb, vc, vd, r, 1, 0, g_); VS(b+k, r[0]); VS(t2+k, r[1]); VS(t3+k, r[2]); VS(t4+k, r[3]); }
 for (int m = 0; m < 16; ++m) for (int k = m * PANEL, f = k + H * 32; k < f; ) { RUN(0) RUN(1) }
#undef RUN
}
#define G_(u) (mode == 0 ? VL(u + k) : (mode == 1 || (mode == 3 && !sm) || (mode == 4 && sm)) ? VA(VL(u + k), VL(u##_ + k)) : VD(VL(u + k), VL(u##_ + k)))
AI void op_a(const int inpl, const int mode, float *const *q, float *const *y) {
 const V z = _mm256_setzero_ps();
 float *restrict a = q[0], *restrict b = q[1], *restrict c = q[2], *restrict d = q[3];
 const float *restrict a_ = y[0], *restrict b_ = y[1], *restrict c_ = y[2], *restrict d_ = y[3];
 float *restrict o1 = get(), *restrict o2 = get(), *restrict o3 = get();
 float *restrict o0 = inpl ? c : get(), *restrict o4 = inpl ? d : get(), *restrict o5 = inpl ? a : get(), *restrict o6 = inpl ? b : get();
 for (int m = 0; m < 4; ++m) for (int r = 0; r < H; r += 2) {
  V e0 = z, e1 = z, e2 = z, e3 = z, e4 = z, e5 = z, e6 = z;
#define STEP(o_, g3, g2) { enum { sg = g3, sm = g2 }; const int o = (o_); \
   V p[7]; __builtin_prefetch(o1+o+128,1); __builtin_prefetch(o2+o+128,1); __builtin_prefetch(o3+o+128,1); if (!inpl) { __builtin_prefetch(o0+o+128,1); __builtin_prefetch(o4+o+128,1); __builtin_prefetch(o5+o+128,1); __builtin_prefetch(o6+o+128,1); } __builtin_prefetch(o1+o+16+128,1); __builtin_prefetch(o2+o+16+128,1); __builtin_prefetch(o3+o+16+128,1); if (!inpl) { __builtin_prefetch(o0+o+16+128,1); __builtin_prefetch(o4+o+16+128,1); __builtin_prefetch(o5+o+16+128,1); __builtin_prefetch(o6+o+16+128,1); } \
   _Pragma("GCC unroll 4") \
   for (int k = o; k < o + 32; k += 8) { \
    V va = G_(a), vb = G_(b), vc = G_(c), vd = G_(d); \
    V u = VA(vc, vd), v = VA(va, vd), s = VD(vc, va), t = VA(va, vb); vb = VD(vb, vd); \
    VS(o0+k, u); VS(o1+k, v); VS(o2+k, s); VS(o3+k, t); VS(o6+k, vb); \
    if (!inpl) { VS(o4+k, vd); VS(o5+k, va); } \
    if (m == 0) { \
     if (k == o + 16) { p[0] = u; p[1] = v; p[2] = s; p[3] = t; p[4] = vd; p[5] = va; p[6] = vb; } \
     if (k == o + 24) { \
      e0 = sa_dot(p[0], u, e0); e1 = sa_dot(p[1], v, e1); e2 = sa_dot(p[2], s, e2); e3 = sa_dot(p[3], t, e3); \
      e4 = sa_dot(p[4], vd, e4); e5 = sa_dot(p[5], va, e5); e6 = sa_dot(p[6], vb, e6); \
     } \
    } \
   } \
  }
  if (mode < 3) for (int w = m * SAQ + r * H, f = w + 2 * H; w < f; w += 32) { STEP(w + 0, 0, 0) }
  else for (int w = m * SAQ + r * H, f = w + 2 * H; w < f; w += 128) { STEP(w + 0, 0, 0) STEP(w + 32, 0, 0) STEP(w + 64, 0, 1) STEP(w + 96, 0, 1) }
#undef STEP
  if (m == 0) {
   sa_twins(POOL.x1[0] + r, POOL.x1[1] + r, e0, e1); sa_twins(POOL.x1[2] + r, POOL.x1[3] + r, e2, e3);
   sa_twins(POOL.x1[4] + r, POOL.x1[5] + r, e4, e5); sa_finish(POOL.x1[6] + r, e6, z);
  }
 }
 OA[0] = o0; OA[1] = o1; OA[2] = o2; OA[3] = o3; OA[4] = o4; OA[5] = o5; OA[6] = o6;
}
AI void op_b(const int inpl, const int mode, float *const *q, float *const *y) {
 float *restrict a = q[0], *restrict b = q[1], *restrict c = q[2], *restrict d = q[3];
 const float *restrict a_ = y[0], *restrict b_ = y[1], *restrict c_ = y[2], *restrict d_ = y[3];
 float *restrict o1 = get(), *restrict o2 = get(), *restrict o3 = get();
 float *restrict o0 = inpl ? b : get(), *restrict o4 = inpl ? a : get(), *restrict o5 = inpl ? c : get(), *restrict o6 = inpl ? d : get();
#define STEP(o_, n_, g3, g2) for (int o = (o_), e = o + (n_); o < e; o += 16) { enum { sg = g3, sm = g2 }; __builtin_prefetch(o1+o+128,1); __builtin_prefetch(o2+o+128,1); __builtin_prefetch(o3+o+128,1); if (!inpl) { __builtin_prefetch(o0+o+128,1); __builtin_prefetch(o4+o+128,1); __builtin_prefetch(o5+o+128,1); __builtin_prefetch(o6+o+128,1); } _Pragma("GCC unroll 2") for (int k = o; k < o + 16; k += 8) { \
  V va = G_(a), vb = G_(b), vc = G_(c), vd = G_(d); \
  VS(o0+k, VD(vb, vd)); VS(o1+k, VA(va, vd)); VS(o2+k, VA(va, vb)); VS(o3+k, VA(vc, vd)); VS(o5+k, VD(vc, va)); \
  if (!inpl) { VS(o4+k, va); VS(o6+k, vd); } \
 } }
 for (int m = 0; m < 16; ++m) if (mode < 3) for (int w = m * PANEL, f = w + H * 32; w < f; w += 512) { STEP(w + 0, 512, 0, 0) }
  else for (int w = m * PANEL, f = w + H * 32; w < f; w += 2048) { STEP(w + 0, 1024, 0, 0) STEP(w + 1024, 1024, 0, 1) }
#undef STEP
 OB[0] = o0; OB[1] = o1; OB[2] = o2; OB[3] = o3; OB[4] = o4; OB[5] = o5; OB[6] = o6;
}
#undef G_
FN2 void opa_in(float *const *q) { op_a(1, 0, q, q); }
FN2 void opb_in(float *const *q) { op_b(1, 0, q, q); }
FN2 void opa_cp(float *const *q) { op_a(0, 0, q, q); }
FN2 void opb_cp(float *const *q) { op_b(0, 0, q, q); }
FN2 void opa_as(float *const *q, float *const *y) { op_a(0, 3, q, y); }
FN2 void opb_add(float *const *q, float *const *y) { op_b(0, 1, q, y); }
FN2 void opa_sub(float *const *q, float *const *y) { op_a(0, 2, q, y); }
FN2 void opb_as(float *const *q, float *const *y) { op_b(0, 3, q, y); }
FN2 void opb_sa(float *const *q, float *const *y) { op_b(0, 4, q, y); }

FN2 void opa_raw(const float *restrict X) {
 const ptrdiff_t s = 2048, q = 256 * s;
 const V z = _mm256_setzero_ps();
 _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) OA[k] = get();
 float *restrict o0 = OA[0], *restrict o1 = OA[1], *restrict o2 = OA[2], *restrict o3 = OA[3], *restrict o4 = OA[4], *restrict o5 = OA[5], *restrict o6 = OA[6];
 for (int i = 0; i < 256; i += 2) for (int h = 0; h < 256; h += 64) {
  const float *x = X + (size_t)i * s + h;
  const int dot = i < H && !h, base = ia(i, h);
  V e0 = z, e1 = z, e2 = z, e3 = z, e4 = z, e5 = z, e6 = z;
  for (int j = 0; j < 64; j += 16) {
   const float *px = x + PFS * s + j;
   PF0(px); PF0(px + 256); PF0(px + q); PF0(px + q + 256); px += s;
   PF0(px); PF0(px + 256); PF0(px + q); PF0(px + q + 256);
   _Pragma("GCC unroll 2")
   for (int c = j; c < j + 16; c += 8) {
    V p[7]; const int o = base + 4 * c;
    _Pragma("GCC unroll 2")
    for (int r = 0; r < 2; ++r) {
     const float *w = x + r * s + c; const int k = o + 8 * r;
     V va = VLU(w), vb = VLU(w + 256), vc = VLU(w + q), vd = VLU(w + q + 256);
     V u = VA(vc, vd), v = VA(va, vd), t = VD(vc, va), g = VA(va, vb); vb = VD(vb, vd);
     VS(o0+k, u); VS(o1+k, v); VS(o2+k, t); VS(o3+k, g); VS(o4+k, vd); VS(o5+k, va); VS(o6+k, vb);
     if (dot) {
      if (!r) { p[0] = u; p[1] = v; p[2] = t; p[3] = g; p[4] = vd; p[5] = va; p[6] = vb; }
      else {
       e0 = sa_dot(p[0], u, e0); e1 = sa_dot(p[1], v, e1); e2 = sa_dot(p[2], t, e2); e3 = sa_dot(p[3], g, e3);
       e4 = sa_dot(p[4], vd, e4); e5 = sa_dot(p[5], va, e5); e6 = sa_dot(p[6], vb, e6);
      }
     }
    }
   }
  }
  if (dot) {
   sa_twins(POOL.x1[0] + i, POOL.x1[1] + i, e0, e1); sa_twins(POOL.x1[2] + i, POOL.x1[3] + i, e2, e3);
   sa_twins(POOL.x1[4] + i, POOL.x1[5] + i, e4, e5); sa_finish(POOL.x1[6] + i, e6, z);
  }
 }
}
FN2 void opb_raw(const float *restrict X) {
 const ptrdiff_t s = 2048, q = 256 * s;
 _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) OB[k] = get();
 float *restrict o0 = OB[0], *restrict o1 = OB[1], *restrict o2 = OB[2], *restrict o3 = OB[3], *restrict o4 = OB[4], *restrict o5 = OB[5], *restrict o6 = OB[6];
#define ST7(o, a, b, c, d) do { const int k_ = (o); VS(o0+k_, VD(b, d)); VS(o1+k_, VA(a, d)); VS(o2+k_, VA(a, b)); \
 VS(o3+k_, VA(c, d)); VS(o4+k_, a); VS(o5+k_, VD(c, a)); VS(o6+k_, d); } while (0)
 for (int i = 0; i < 256; i += 2) {
  const float *x = X + (size_t)i * s;
  const int up = i < H, off = (i >> 7) * 8 * PANEL + ((i & 63) >> 1) * 128;
  for (int j = 0; j < H; j += 8) {
   const int h = j & 31, k = off + (j >> 5) * PANEL;
   const int e0 = (i & 64) ? k + h : k + 32 + (h & 16) * 4 + (h & 8) * 2, e1 = (i & 64) ? e0 + 64 : e0 + 8;
   if (!(j & 8)) _Pragma("GCC unroll 2") for (int g = 0; g < 2; ++g) {
    const float *p = x + j + (PFS + g) * s;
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
 static const signed char ka[7] = {4, 3, 6, 0, 1, 5, 2}, kb[7] = {5, 6, 3, 4, 1, 0, 2};
 for (int n = 0; n < 7; ++n) {
  float *a = OA[ka[n]], *b = OB[kb[n]], *p = get();
  packed256(a, b, p, n < 6 ? OB[kb[n + 1]] + 3 * PANEL : NULL, 32, POOL.x1[ka[n]]);
  OP[ka[n]] = p; put(b); put(a);
 }
}
#define PV(n) VL(P##n + k)
#define QVALS V p1 = PV(1), p2 = PV(2), p3 = PV(3), p4 = PV(4), p5 = PV(5); \
 V q11 = VA(VA(p1, p4), VD(PV(7), p5)), q12 = VA(p3, p5), q21 = VA(p2, p4), q22 = VA(VD(p1, p2), VA(p3, PV(6)));
#define PDECL float *restrict P1 = OP[1], *restrict P2 = OP[0], *restrict P3 = OP[5], *restrict P4 = OP[4], *restrict P5 = OP[3], *restrict P6 = OP[2], *restrict P7 = OP[6];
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
AI void cmb_2r(float *const *R1, float *const *R5, float *const *R7, float *restrict C, ptrdiff_t sc, const int kind, const int mode) {
 PDECL
 float W[4][2][256] BUF;
 for (int r0 = 0; r0 < 256; r0 += 2) {
#define ROWS for (int g = 0; g < 2; ++g) { const int r = r0 + g, rb = (r >> 7) * DN + (r & 127) * 32, rn = r < 255 ? ((r + 1) >> 7) * DN + ((r + 1) & 127) * 32 : rb;
#define BOTH(p) PF0((p) + v); PF0((p) + v + 16)
  ROWS
   if (mode == 1 && r + 2 < 256) for (int l = 0; l < 512; l += 16) { const float *f = C + (r + 2) * sc + 1024 + l; PF1(f); PF1(f + 256 * sc); }
   for (int s = 0; s < 8; ++s) { const int v = rn + CP(s);
    BOTH(P1); BOTH(P2); BOTH(P3); BOTH(P4); BOTH(P5); BOTH(P6); BOTH(P7);
    _Pragma("GCC unroll 4") for (int x = 0; x < 32; x += 8) { const int k = rb + CP(s) + x, j = s * 32 + x; QVALS
     if (kind == 2) { q11 = VA(q11, q11); q12 = VA(q12, q12); q21 = VA(q21, q21); q22 = VA(q22, q22); }
     VS(W[0][g] + j, q11); VS(W[1][g] + j, q12); VS(W[2][g] + j, q21); VS(W[3][g] + j, q22); } } }
  _Pragma("GCC unroll 4") for (int z = 0; z < 4; ++z) { float *restrict r1 = R1[z], *restrict r5 = R5[z], *restrict r7 = R7[z];
   ROWS float *restrict c = C + (r + (z >> 1) * 256) * sc + (z & 1) * 256;
    for (int s = 0; s < 8; ++s) { const int v = rn + CP(s); BOTH(r1); if (kind == 3) { BOTH(r5); BOTH(r7); }
     _Pragma("GCC unroll 4") for (int x = 0; x < 32; x += 8) { const int k = rb + CP(s) + x, j = s * 32 + x; V q = VA(VL(r1 + k), VL(W[z][g] + j));
      if (kind == 3) { V o5 = VL(r5 + k), w = VA(q, VL(r7 + k)); VS(r5 + k, VA(q, o5)); VS(r7 + k, w); q = VA(w, o5); }
      outc(c + j, q, mode); } } } }
#undef ROWS
#undef BOTH
 }
 _Pragma("GCC unroll 7") for (int k = 0; k < 7; ++k) put(OP[k]);
 if (kind != 3) _Pragma("GCC unroll 4") for (int k = 0; k < 4; ++k) put(R1[k]);
}
#define CMBN(m) \
FN2 void cmb_u3_##m(float *const *a, float *const *b, float *const *c, float *C, ptrdiff_t sc) { cmb_2r(a, b, c, C, sc, 3, m); } \
FN2 void cmb_a1_##m(float *const *b, float *C, ptrdiff_t sc) { cmb_2r(b, b, b, C, sc, 1, m); } \
FN2 void cmb_a2_##m(float *const *b, float *C, ptrdiff_t sc) { cmb_2r(b, b, b, C, sc, 2, m); }
CMBN(0) CMBN(1) CMBN(2) CMBN(3)
#define BYMODE(f, ...) do { if (mode == 0) f##_0(__VA_ARGS__); else if (mode == 1) f##_1(__VA_ARGS__); else if (mode == 2) f##_2(__VA_ARGS__); else f##_3(__VA_ARGS__); } while (0)

static __attribute__((noinline, noclone)) void child(const float *Ar, float (*Ap)[PBUF], const float *Br, float (*Bp)[PBUF], float *C, ptrdiff_t ldc, int mode) {
 float *S[16], *T[16], *a[16], *b[16], *R1[4], *R5[4], *R7[4];
 if (((uintptr_t)C & 31u) != 0) { if (mode == 2) mode = 0; else if (mode == 1) mode = 3; }
 float *c12 = C + 512, *c21 = C + 512 * ldc, *c22 = c21 + 512;
 if (Ar) { for (int k = 0; k < 16; ++k) S[k] = get(); sums_a_raw(Ar, S); }
 else for (int k = 0; k < 16; ++k) a[k] = Ap[k];
 if (!Ar) for (int z = 0; z < 4; ++z) { S[z] = a[8+z]; for (int k = 1; k < 4; ++k) S[4*k+z] = get(); sums_a_pk(a[z], a[4+z], a[8+z], a[12+z], S[4+z], S[8+z], S[12+z]); }
 if (Br) { for (int k = 0; k < 16; ++k) T[k] = get(); sums_b_raw(Br, T); }
 else for (int k = 0; k < 16; ++k) b[k] = Bp[k];
 if (!Br) for (int z = 0; z < 4; ++z) { T[z] = b[4+z]; for (int k = 1; k < 4; ++k) T[4*k+z] = get(); sums_b_pk(b[z], b[4+z], b[8+z], b[12+z], T[4+z], T[8+z], T[12+z]); }
 const ptrdiff_t dn = 512 * 2048;
 opa_in(S + 8); opb_in(T + 8); leaves(); cmb_keep(R7);
 opa_in(S); opb_in(T); leaves(); cmb_keep(R5);
 if (Ar) opa_raw(Ar); else opa_in(a); if (Br) opb_raw(Br); else opb_in(b); leaves(); cmb_keep(R1);
 opa_in(S + 4); opb_in(T + 4); leaves(); BYMODE(cmb_u3, R1, R5, R7, c22, ldc);
 opa_in(S + 12); if (Br) opb_raw(Br + dn + 512); else opb_in(b + 12); leaves(); BYMODE(cmb_a2, R5, c12, ldc);
 if (Ar) opa_raw(Ar + dn + 512); else opa_in(a + 12); opb_in(T + 12); leaves(); BYMODE(cmb_a2, R7, c21, ldc);
 if (Ar) opa_raw(Ar + 512); else opa_in(a + 4); if (Br) opb_raw(Br + dn); else opb_in(b + 8); leaves(); BYMODE(cmb_a1, R1, C, ldc);
 if (mode == 2 || mode == 1) _mm_sfence();
}
static __attribute__((noinline, noclone, aligned(64), optimize("O3"))) void strassen_finish(float * restrict C, float *(*R)[4]) {
 const ptrdiff_t ldc = 2048;
 const size_t RD = (size_t)1024 * ldc;
 for (int i = 0; i < 512; i++) {
  float *c11 = C + (size_t)i * ldc, *c12 = c11 + 512;
  float *c21 = c11 + (size_t)512 * ldc, *c22 = c21 + 512;
  size_t xb = (size_t)i * LD2;
  const int qi = (i >> 8) * 2, pr = ((i >> 7) & 1) * 8;
  const size_t row = (size_t)(i & 127) * 32;
  const int pfc = (i < 511);
  if (pfc) { const float *f = c11 + ldc, *g = c21 + ldc; PF0(f); PF0(f + RD - 1024); PF0(f + RD); PF0(g); PF0(g + RD - 1024); PF0(g + RD); }
#define FB(ptr, val, xo) do { V p6_ = (val); float *q_ = (ptr) + jk; \
 V p5_ = VLU(q_ + RD - 1024), u2_ = VA(p6_, VLU(q_)), u3_ = VA(u2_, VLU(q_ + RD)); \
 V xa_ = VL(TOP2.f[0][0] + (xo) + jk); xa_ = VA(xa_, xa_); \
 V xb_ = VL(TOP2.f[2][0] + (xo) + jk); xb_ = VA(xb_, xb_); \
 VSU(q_ + RD - 1024, VD(u3_, xa_)); VSU(q_ + RD, VA(u3_, p5_)); VSU(q_, VA(VA(u2_, p5_), xb_)); } while (0)
#define M_(n) VL(m##n + at)
#define FQUAD(C_PTR, XOFF, DECL, PF_M, VAL_EXPR) \
  for (int h = 0; h < 2; ++h) { DECL; \
  for (int j = 0; j < 256; j += 16) { \
   const size_t at0 = CP(pr + (j >> 5)) + row + (j & 31); \
   if (pfc || h == 0 || j < 128) { \
    size_t far = (XOFF) + h * 256 + j + 128; \
    PF_M; PF0(TOP2.f[0][0] + far); PF0(TOP2.f[2][0] + far); \
   } \
   for (int k = 0; k < 16; k += 8) { const int jk = h * 256 + j + k; const size_t at = at0 + k; FB(C_PTR, VAL_EXPR, XOFF); } \
  } }
#define RP(n) const float *const m##n = R[n][qi + h]
  FQUAD(c11, xb,
   RP(0); RP(5); RP(6); RP(4),
   (PF0(m0 + at0 + 64), PF0(m5 + at0 + 64), PF0(m6 + at0 + 64), PF0(m4 + at0 + 64)),
   ((M_(0) + M_(5)) - M_(6)) + M_(4))
  FQUAD(c12, xb + 512, RP(2); RP(6), (PF0(m2 + at0 + 64)), M_(2) + M_(6))
  FQUAD(c21, xb + (size_t)512*LD2, RP(1); RP(5), (PF0(m1 + at0 + 64)), M_(1) + M_(5))
  FQUAD(c22, xb + (size_t)512*LD2 + 512, RP(0); RP(1); RP(2); RP(3), (PF0(m3 + at0 + 64)),
   (M_(0) - M_(1)) + (M_(2) + M_(3)))
#undef FQUAD
#undef FB
#undef RP
#undef M_
 }
}

static __attribute__((noinline)) void special(float (*Ap)[PBUF], float (*Bp)[PBUF], float *C) {
 float *a[16], *b[16], *R[7][4];
 for (int k = 0; k < 16; ++k) { a[k] = Ap[k]; b[k] = Bp[k]; }
 float **a12 = a + 4, **a21 = a + 8, **a22 = a + 12, **b12 = b + 4, **b21 = b + 8, **b22 = b + 12;
 const unsigned char *po = PS[((uintptr_t)&AR >> 21) & 7]; FN = 0; for (int k = NB - 1; k >= 0; --k) FL[FN++] = AR.s.b[po[k]];
 opa_as(a12, a21); opb_as(b21, b12); leaves(); cmb_keep(R[0]);
 opa_as(a22, a21); opb_cp(b21); leaves(); cmb_keep(R[1]);
 opa_cp(a12); opb_sa(b22, b12); leaves(); cmb_keep(R[2]);
 opa_sub(a22, a12); opb_add(b21, b22); leaves(); cmb_keep(R[3]);
 opa_sub(a, a21); opb_add(b, b12); leaves(); cmb_keep(R[4]);
 opa_in(a21); opb_sa(b, b21); leaves(); cmb_keep(R[5]);
 opa_as(a, a12); opb_in(b12); leaves(); cmb_keep(R[6]);
 strassen_finish(C, R);
}
static __attribute__((noinline, noclone)) void outer2048(const float *A, const float *B, float *C) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
 {
#define MHP(x) madvise(&(x), sizeof(x), MADV_HUGEPAGE)
  MHP(AR); MHP(TOP2);
#undef MHP
 }
#endif
 float *S[64], *T[64], *Xa = TOP2.f[0][0], *Xb = TOP2.f[2][0];
 for (int k = 0; k < 64; ++k) { S[k] = TOP2.f[k >> 4][k & 15]; T[k] = TOP2.f[4 + (k >> 4)][k & 15]; }
 const float *a12 = A + 1024, *a22 = A + (size_t)1024 * 2048 + 1024, *b21 = B + (size_t)1024 * 2048, *b22 = b21 + 1024;
 float *c12 = C + 1024, *c21 = C + (size_t)1024 * 2048, *c22 = c21 + 1024;
 const unsigned char *po = PO[((uintptr_t)&AR >> 21) & 7]; FN = 0; for (int k = NB - 1; k >= 0; --k) FL[FN++] = AR.s.b[po[k]];
 sums_a_nt(A, S); sums_b_nt(B, T);
 child(A, NULL, B, NULL, c12, 2048, 2);
 child(a12, NULL, b21, NULL, C, 2048, 1);
 child(NULL, TOP2.f[2], NULL, TOP2.f[6], c22, 2048, 2);
 child(NULL, TOP2.f[0], NULL, TOP2.f[4], c21, 2048, 2);
 child(NULL, TOP2.f[3], b22, NULL, Xb, LD2, 2);
 child(a22, NULL, NULL, TOP2.f[7], Xa, LD2, 2);
 special(TOP2.f[1], TOP2.f[5], c12);
}
#define ENT ((size_t)2048 * 2048)
static float SCALED[2][ENT] __attribute__((aligned(64)));
static __attribute__((noinline, cold)) void scaled_copy(const float *restrict from, float *restrict to, int p) {
 const __m256 f = _mm256_castsi256_ps(_mm256_set1_epi32((p + 127) << 23));
 for (size_t i = 0; i < ENT; i += 8) _mm256_storeu_ps(to + i, _mm256_mul_ps(f, _mm256_loadu_ps(from + i)));
}
static __attribute__((noinline, cold)) uint32_t largest(const float *X) {
 VI m = _mm256_setzero_si256();
 for (size_t i = 0; i < ENT; i += 8) m = top(m, VLU(X + i));
 return top8(m);
}
AI uint32_t spread(const float *X) {
 uint32_t r = 0;
 for (size_t k = 0; k < 512; ++k) { uint32_t v; memcpy(&v, X + (k * 8209 & (ENT - 1)), 4); v = (v & 0x7fffffff) - 1; r = v > r ? v : r; }
 return r + 1;
}
static __attribute__((noinline, cold)) void other_scales(const float *A, const float *B, float *C) {
 const uint32_t a = largest(A), b = largest(B);
 if (same_scale(a, b)) { outer2048(A, B, C); return; }
 if ((!a || !b) && a < 0x7f800000u && b < 0x7f800000u) { for (size_t i = 0; i < ENT; ++i) C[i] = 0.0f; return; }
 const int d = apart(a, b);
 if (a >= 0x7f800000u || b >= 0x7f800000u || a < 0x00800000u || b < 0x00800000u || d > 240 || d < -240) { gemm_fallback(A, B, C, 2048, 2048, 2048); return; }
 const int p = (-d) >> 1, q = -d - p;
 scaled_copy(A, SCALED[0], p); scaled_copy(B, SCALED[1], -q);
 outer2048(SCALED[0], SCALED[1], C);
 if (q != p) for (size_t i = 0; i < ENT; ++i) C[i] += C[i];
}
#endif

__attribute__((hot, aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
     int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
 if (__builtin_expect(((M ^ 2048) | (N ^ 2048) | (K ^ 2048)) == 0, 1)) {
  if (__builtin_expect(same_scale(spread(A), spread(B)), 1)) outer2048(A, B, C);
  else other_scales(A, B, C);
  return;
 }
#endif
 gemm_fallback(A, B, C, M, N, K);
}
