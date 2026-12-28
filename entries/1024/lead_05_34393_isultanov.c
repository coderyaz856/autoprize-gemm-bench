/* isultanov (v52): tcb_dna #34358 (#2 168.037 @ jit=0.60, MIT) + once-only AR MADV_HUGEPAGE/23/25 + cold per-pointer 2MB MADV_COLLAPSE on (A,B,C)! */
/* SPDX-License-Identifier: MIT
 * tcb_dna. Derived from or crediting these autoprize entries: antoine-olivier #6314; apullin #5577 #5647 #5709 #5771
 * #5825 #5893 #5908 #7652 #7676 #8804 #8826 #9439 #11974 #13562 #14386; CubeJerry #2311 #8507 #9088; isultanov #25025
 * #29169; kamenlevi #29318 #31375; Lexovian #6455 #14933 #16885 #28809 #29403; saatvik-viniak #3673 #5700 #7550 #7572
 * #9018 #11505 #11590 #16797 #24976 #26208 #27773 #28741 #29535; SohaibAli9 #22567 #24440 #25181 #26112 #26133; tcb_dna
 * #3515 #5635 #5762 #5821 #5892 #6991 #7360 #7829 #8230 #8290 #8401 #8467 #8540 #8691 #8983 #9058 #9129 #11220 #11847
 * #12357 #13254 #23933 #28125; tugay #5630 #5739 #12269 #23870; zi7fa-agent #9081; zmtrx #17645.
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
 * Copyright (c) 2026 the authors of the upstream entries credited above (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak,
 * apullin, CubeJerry, zi7fa-agent, antoine-olivier, isultanov), SohaibAli9 and kamenlevi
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
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <string.h>
#define ATT __attribute__
#define CF const float
#define UN unsigned
#define BUF __attribute__((aligned(64)))

static __attribute__((noinline)) void gemm_fallback(const float * restrict A,const float * restrict B,float * restrict C,int M,int N,int K){
if(M<=0||N<=0)return;
for(size_t i=0;i<(size_t)M*(size_t)N;++i)C[i]=0.0f;
if(K<=0)return;
#if defined(__x86_64__)&&defined(__AVX2__)&&defined(__FMA__)
for(int k0=0;k0<K;k0+=64){int k1=k0+64<K?k0+64:K;
for(int j0=0;j0<N;j0+=128){int j1=j0+128<N?j0+128:N;int i=0;
for(;i+4<=M;i+=4){float *c0=C+(size_t)i*N,*c1=c0+N,*c2=c1+N,*c3=c2+N;int j=j0;
for(;j+16<=j1;j+=16){__m256 r00=_mm256_loadu_ps(c0+j),r01=_mm256_loadu_ps(c0+j+8),r10=_mm256_loadu_ps(c1+j),r11=_mm256_loadu_ps(c1+j+8),r20=_mm256_loadu_ps(c2+j),r21=_mm256_loadu_ps(c2+j+8),r30=_mm256_loadu_ps(c3+j),r31=_mm256_loadu_ps(c3+j+8);
for(int k=k0;k<k1;++k){const float *bk=B+(size_t)k*N+j;__m256 b0=_mm256_loadu_ps(bk),b1=_mm256_loadu_ps(bk+8);
__m256 a0=_mm256_broadcast_ss(A+(size_t)i*K+k),a1=_mm256_broadcast_ss(A+(size_t)(i+1)*K+k),a2=_mm256_broadcast_ss(A+(size_t)(i+2)*K+k),a3=_mm256_broadcast_ss(A+(size_t)(i+3)*K+k);
r00=_mm256_fmadd_ps(a0,b0,r00);r01=_mm256_fmadd_ps(a0,b1,r01);r10=_mm256_fmadd_ps(a1,b0,r10);r11=_mm256_fmadd_ps(a1,b1,r11);
r20=_mm256_fmadd_ps(a2,b0,r20);r21=_mm256_fmadd_ps(a2,b1,r21);r30=_mm256_fmadd_ps(a3,b0,r30);r31=_mm256_fmadd_ps(a3,b1,r31);}
_mm256_storeu_ps(c0+j,r00);_mm256_storeu_ps(c0+j+8,r01);_mm256_storeu_ps(c1+j,r10);_mm256_storeu_ps(c1+j+8,r11);
_mm256_storeu_ps(c2+j,r20);_mm256_storeu_ps(c2+j+8,r21);_mm256_storeu_ps(c3+j,r30);_mm256_storeu_ps(c3+j+8,r31);}
for(;j<j1;++j){for(int k=k0;k<k1;++k){float b=B[(size_t)k*N+j];c0[j]+=A[(size_t)i*K+k]*b;c1[j]+=A[(size_t)(i+1)*K+k]*b;c2[j]+=A[(size_t)(i+2)*K+k]*b;c3[j]+=A[(size_t)(i+3)*K+k]*b;}}}
for(;i<M;++i){float *ci=C+(size_t)i*N;for(int k=k0;k<k1;++k){float a=A[(size_t)i*K+k];const float *bk=B+(size_t)k*N;for(int j=j0;j<j1;++j)ci[j]+=a*bk[j];}}}}
#else
for(int i=0;i<M;++i){float *ci=C+(size_t)i*N;for(int k=0;k<K;++k){float a=A[(size_t)i*K+k];const float *bk=B+(size_t)k*N;for(int j=0;j<N;++j)ci[j]+=a*bk[j];}}
#endif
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
#define LDN 1024
#define NI __attribute__((noinline))
#define PANEL 4240
_Static_assert(PANEL >= 4128 && PANEL % 16 == 0 && 16 * PANEL <= PBUF, "PANEL");
#define AI static inline __attribute__((always_inline))
#define NH static __attribute__((noinline, hot, aligned(64)))
#define VL _mm256_load_ps
#define VLU _mm256_loadu_ps
#define VS _mm256_store_ps
#define VST _mm256_stream_ps
#define VA _mm256_add_ps
#define VD _mm256_sub_ps
#define PF0(p) _mm_prefetch((const char *)(p), _MM_HINT_T0)
#define PF1(p) _mm_prefetch((const char *)(p), _MM_HINT_T1)
typedef __m256 V;

#define NW 6
#define NB (NW + 33)
static union {
struct {
float xi_[H + 8] BUF;
float ne_[32] BUF;
float ny_[H / 32][32] BUF;
float as_[H * H + 64] BUF;
float x1[7][H + 16] BUF;
float x2[H+8] BUF, x4[H+8] BUF, x3[H+8] BUF, x7[H+8] BUF;
float u1[8][PBUF] BUF;
float b[NB][PBUF] BUF;
float pad_[16384];
} s;
char _hp[23068672];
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
NH void first_panel_dual(float *out, float *panel, float *py, float *bias, const float *a) {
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
#define FP_BLK(A0,A1,D0,D1,D2,D3) BC(#A0 "(%[ap])",12) BC(#A1 "(%[ap])",13) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) FMA4(0,4,1,5) LDY(#D2 "(%[d])",14) LDY(#D3 "(%[d])",15) FMA4(2,6,3,7)
#define FP_P2(D0,D1,N0,N1,R0,R1,R2,R3,B0,B1) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) "vfnmadd231ps " #N0 "(%[d]),%%ymm14,%%ymm" #B0 "\n\t" FMA(14,12,R0) FMA(14,13,R1) "vfnmadd231ps " #N1 "(%[d]),%%ymm15,%%ymm" #B1 "\n\t" FMA(15,12,R2) FMA(15,13,R3)
NH void first_panel(float *out, const float *ap, float *dst, float *bias) {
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
#define P(o,p,r) "vaddps " #o "(" #p "),%%ymm" #r ",%%ymm" #r "\n\t"
#define S(o,p,r) "vmovaps %%ymm" #r "," #o "(" #p ")\n\t"
#define R(o,p,r) "vmovaps " #o "(" #p "),%%ymm" #r "\n\t"
#define Q(o,r) "vbroadcastss " #o "(%%rdi),%%ymm" #r "\n\t"
#define F(h,...) F1(h,__VA_ARGS__)
#define F1(h,...) "prefetch" #h " " #__VA_ARGS__ "\n\t"
#define IN8(x,a,b,c,d) D(x,2,a) D(x,3,b) D(x,4,c) D(x,5,d)
#define IN_ Q(0,0) Q(4,1) R(0,%%rcx,2) R(32,%%rcx,3) R(64,%%rcx,4) R(96,%%rcx,5) F(H,(%%r8,%%r11)) F(H,(%%r8)) "leaq (%%r8,%%r11,2),%%r8\n\t" IN8(0,8,9,10,11) IN8(1,12,13,14,15)
#define INC_ F(t0,(%%rsi)) F(t0,64(%%rsi)) F(t0,128(%%rsi)) F(t0,192(%%rsi))
#define T4_(PAD,G,G0,Z) "movl $8,%%r10d\n\tjmp 1f\n\t.p2align 8\n\t.nops 128+" #PAD "\n\t1:\n\t" G0(-512,0) "2:\n\t" G(-512,0,0,8) G(0,8,512,16) G(512,16,1024,24)  "decl %%r10d\n\tjz 3f\n\t" G(1024,24,1536,128) "addq $128,%%rdx\n\taddq $2048,%%rax\n\tjmp 2b\n\t.p2align 4,0x90\n\t3:\n\t" Z(1024,24) "addq $-14336,%%rax\n\taddq $128,%%rdx\n\t" EN_(8)
#define EN_(n) "addq $8,%%rdi\n\taddq $256,%%rsi\n\t" QS_ "leaq (%%r8,%%r11,2),%%r8\n\tmovl $" #n ",%%r10d\n\tdecl %%r9d\n\tjnz 1b\n\t"
#define TF_(NAME,INI,LOOP,QA,QV) static __attribute__((noinline, hot, aligned(256))) void NAME(const float *b, const float *ne, float *c, QA const float *next, int ldb, const float *a, const float *x, unsigned long ic) {  register const float *pf __asm__("r8") = next ? next : b; register unsigned long st __asm__("r11") = next ? (unsigned long)ldb * 4 : 0, n __asm__("r9") = ic, gc __asm__("r10"); const float *q = QV; b += 160;  __asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc) : "c"(ne), "r"(st) : CLOB16); }
#define G0(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,1,6) A(5,3,7) M(7,6,8) A(4,0,4) L(X,64,6) W3 L(X,96,7) A(5,2,5) M(5,4,12) A(7,3,4) A(6,1,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,2,7) A(6,0,6) M(7,6,13) L(X,-64,6) L(X,-32,7) M(6,5,14) M(6,4,10) M(7,5,15) M(7,4,11) L(X,-128,6) M(6,4,8) M(6,5,12) L(X,-96,6) M(6,5,13) M(6,4,9) L(X,288,4) L(X,256,5) A(5,0,6) A(4,3,7) A(4,2,4) A(5,1,5) M(4,6,14) L(X,352,4) L(X,320,6) M(7,5,10) A(4,2,2) A(6,0,0) B(Y,36,5) L(X,128,7) A(6,1,1) A(4,3,3) M(2,0,15) M(3,1,11) L(X,160,2) B(Y,4,3) B(V,100,0) B(V,68,1) L(X,192,4) M(7,3,8) M(7,5,12) M(2,3,9) M(2,5,13) M(4,3,10) M(4,5,14) B(V,96,2) L(X,224,4) M(4,5,15) M(4,3,11) B(V,64,3)
#define H0(X,Y) B(Y,100,0) B(Y,68,1) B(Y,96,2) B(Y,64,3)
#define Z0(X,Y) L(X,0,4) L(X,32,5) W3 A(4,0,6) A(4,1,7) A(5,2,4) M(4,6,12) L(X,96,4) L(X,64,6) A(5,3,5) M(5,7,8) W3 A(4,3,5) W3 A(6,1,7) A(6,0,6) M(5,7,9) A(4,2,5) B(Y,32,7) M(5,6,13)  L(X,-64,4) L(X,-32,5) W4 B(Y,0,6) M(4,6,10) M(4,7,14) L(X,-128,4) M(5,6,11) M(4,7,12) M(5,7,15) W3 L(X,-96,5) M(5,6,9) M(4,6,8) M(5,7,13) L(X,256,4) A(4,1,6)  W3 L(X,288,5) A(4,0,7) A(5,3,4) M(4,6,10) L(X,320,4) L(X,352,6) A(5,2,5) M(5,7,14) A(4,0,5) W3 A(6,3,7) A(6,2,0) F(t0,320(%%rsi)) A(4,1,3) L(X,128,2) B(Y,36,6) M(7,3,11)  B(Y,4,1) L(X,160,4) M(2,6,12) L(X,192,3) F(t0,448(%%rsi)) Q(8,7) M(4,6,13) M(3,1,10) M(3,6,14) S(64,%%rsi,10) L(X,224,3) M(2,1,8) M(3,6,15) M(3,1,11) Q(12,2)  R(32,%%rcx,6) M(4,1,9) S(0,%%rsi,8) S(96,%%rsi,11) S(32,%%rsi,9) R(64,%%rcx,3) F(t0,384(%%rsi)) W3 R(96,%%rcx,1) W3 S(160,%%rsi,13) D(2,6,13) M(0,5,15) W3 S(192,%%rsi,14)  S(128,%%rsi,12) R(0,%%rcx,4) D(7,3,10) D(2,3,14) F(t0,256(%%rsi)) S(224,%%rsi,15) D(2,4,12) D(2,1,15) W3 D(7,1,11) D(7,4,8) W3 D(7,6,9)
#undef H
#define H t0
#define QS_ ""
TF_(p128_store,IN_ INC_,T4_(16,G0,H0,Z0),,0)
#undef H
#undef QS_
#define G1(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,2,6) A(5,3,7) M(7,6,8) W3 A(4,0,4) A(5,1,5) M(5,4,12) L(X,64,4) L(X,96,5) W3 A(5,3,6) A(4,2,7) M(6,7,9) A(5,1,5) B(Y,0,6) B(Y,32,7) A(4,0,4) M(5,4,13) L(X,-64,4) L(X,-32,5) M(4,6,10) M(4,7,14) M(5,6,11) M(5,7,15) L(X,-128,4) M(4,6,8) M(4,7,12) L(X,-96,4) M(4,6,9) M(4,7,13) L(X,256,4) L(X,288,5) A(5,1,6) A(4,2,7) A(4,0,4) A(5,3,5) M(6,4,14) M(5,7,10) L(X,320,4) L(X,352,5) A(4,0,0) A(5,3,3) B(Y,36,6) L(X,128,7) A(5,1,1) A(4,2,2) M(1,0,15) M(3,2,11) L(X,160,1) B(Y,4,3) B(V,100,0) L(X,224,4) M(7,3,8) M(7,6,12) M(1,6,13) M(1,3,9) L(X,192,5) M(5,3,10) B(V,96,1) B(V,68,2) M(5,6,14) M(4,3,11) M(4,6,15) B(V,64,3)
#define H1(X,Y) B(Y,100,0) B(Y,96,1) B(Y,68,2) B(Y,64,3)
#define Z1(X,Y) L(X,0,4) L(X,32,5) W3 A(4,0,6) A(5,3,7) W3 A(4,2,4) A(5,1,5) M(5,6,12) W3 L(X,96,5) W3 L(X,64,6) M(7,4,8) A(5,3,4) A(6,2,7) M(4,7,9) B(Y,32,4) A(5,1,7) B(Y,0,5)  W3 A(6,0,6) M(7,6,13) L(X,-32,6) W3 L(X,-64,7) M(6,5,11) M(6,4,15) M(7,5,10) M(7,4,14) L(X,-128,6) W3 L(X,-96,7) M(6,4,12) M(6,5,8) M(7,4,13) L(X,256,6) M(7,5,9)  W3 L(X,288,4) W3 A(4,3,5) A(6,0,7) W3 A(6,2,6) M(5,6,10) W3 A(4,1,5) B(Y,4,6) W3 L(X,352,4) A(4,1,1) A(4,3,3) M(5,7,14) L(X,320,4) W3 L(X,128,5) M(5,6,8) W3 A(4,0,7)  B(Y,36,0) M(5,0,12) W3 L(X,160,5) M(5,6,9) W3 A(4,2,2) M(5,0,13) M(1,7,15) W3 L(X,224,4) W3 L(X,192,5) S(32,%%rsi,9) S(128,%%rsi,12) M(3,2,11) M(5,0,14) M(4,6,11)  F(t0,320(%%rsi)) F(t1,384(%%rbx)) W3 S(192,%%rsi,14) F(t1,128(%%rbx)) S(96,%%rsi,11) Q(8,1) F(t0,448(%%rsi)) Q(12,7) W3 S(0,%%rsi,8) M(4,0,15) R(0,%%rcx,2)  W3 S(224,%%rsi,15) R(96,%%rcx,3) D(7,2,12) F(t0,384(%%rsi)) M(5,6,10) R(32,%%rcx,0) S(160,%%rsi,13) S(64,%%rsi,10) F(t1,256(%%rbx)) W3 D(1,2,8) F(t0,256(%%rsi))  R(64,%%rcx,4) W3 D(7,3,15) F(t1,0(%%rbx)) W3 D(1,3,11) D(1,4,10) D(7,0,13) F(H,(%%r8)) W3 D(7,4,14) D(1,0,9) F(H,(%%r8,%%r11))
#undef H
#define H t0
#define QS_ "addq $512,%%rbx\n\t"
TF_(p128_store_q,IN_ INC_,T4_(33,G1,H1,Z1),const float *qq COMMA_,qq)
#undef H
#undef QS_
#define G2(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,1,6) A(5,3,7) M(7,6,8) A(4,2,4) A(5,0,5) L(X,64,6) L(X,96,7) M(5,4,12) A(7,3,4) A(6,1,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,0,7) A(6,2,6) M(7,6,13) L(X,-64,6) L(X,-32,7) M(6,5,14) M(6,4,10) M(7,5,15) M(7,4,11) L(X,-128,6) L(X,-96,7) M(6,5,12) M(6,4,8) M(7,4,9) M(7,5,13) L(X,256,4) A(4,2,5) A(4,1,4) L(X,288,6) W3 A(6,3,7) A(6,0,6) M(6,5,14) M(7,4,10) L(X,352,4) L(X,320,5) W3 A(4,0,0) A(5,2,2) B(Y,36,6) L(X,128,7) A(5,1,1) A(4,3,3) M(3,1,11) M(0,2,15) L(X,160,2) B(Y,4,3) B(V,96,0) B(V,68,1) L(X,192,4) M(7,3,8) M(7,6,12) M(2,3,9) M(2,6,13) M(4,3,10) M(4,6,14) B(V,100,2) L(X,224,4) M(4,3,11) M(4,6,15) B(V,64,3)
#define H2(X,Y) B(Y,96,0) B(Y,68,1) B(Y,100,2) B(Y,64,3)
#define Z2(X,Y) L(X,0,4) L(X,32,5) A(4,1,6) A(5,3,7) M(7,6,8) W3 L(X,64,6) W3 L(X,96,7) W3 A(4,2,4) W3 A(5,0,5) M(5,4,12) A(7,3,4) A(6,1,5) A(6,2,6) M(4,5,9) B(Y,0,4) B(Y,32,5)  W3 A(7,0,7) M(7,6,13) L(X,-64,6) W3 L(X,-32,7) M(7,5,15) M(7,4,11) M(6,5,14) L(X,-128,7) M(6,4,10) W3 L(X,-96,6) M(7,5,12) M(6,4,9) M(6,5,13) L(X,256,5) W3 L(X,288,6)  M(7,4,8) A(6,0,4) A(5,2,7) A(6,3,6) M(4,7,14) L(X,320,4) W3 A(5,1,7) L(X,352,5) W3 A(4,2,2) A(5,3,3) M(6,7,10) W3 A(4,1,6) W3 A(5,0,7) W4 B(Y,4,1) W3 L(X,224,4)  L(X,160,0) W3 L(X,128,5) M(5,1,8) M(3,6,11) M(4,1,11) M(0,1,9) W4 B(Y,36,3) M(0,3,13) W3 L(X,192,6) M(7,2,15) P(32,%%rsi,9) M(6,1,10) F(H,(%%r8)) M(5,3,12) M(6,3,14)  P(64,%%rsi,10) P(0,%%rsi,8) S(64,%%rsi,10) W3 P(192,%%rsi,14) P(224,%%rsi,15) P(160,%%rsi,13) P(128,%%rsi,12) P(96,%%rsi,11) S(128,%%rsi,12) W3 S(32,%%rsi,9)  S(192,%%rsi,14) F(t0,384(%%rsi)) Q(8,0) R(32,%%rcx,2) Q(12,7) R(0,%%rcx,1) S(0,%%rsi,8) F(t0,320(%%rsi)) S(96,%%rsi,11) M(4,3,15) S(160,%%rsi,13) S(224,%%rsi,15)  F(t0,256(%%rsi)) W3 D(0,1,8) D(7,2,13) R(96,%%rcx,5) D(7,1,12) W3 D(0,2,9) W3 D(7,5,15) R(64,%%rcx,6) D(0,6,10) D(0,5,11) F(t0,448(%%rsi)) D(7,6,14) F(H,(%%r8,%%r11))
#undef H
#define H t1
#define QS_ ""
TF_(p128_addU0,IN_ INC_,T4_(13,G2,H2,Z2),,0)

#define TG_(NAME,INI,LOOP,QA,QV) static __attribute__((noinline, hot, aligned(256))) void NAME(const float *b, const float *ne, float *c, QA const float *next, int ldb, const float *a, const float *x, unsigned long ic, const float *z, const float *rr, float *o) {  register const float *pf __asm__("r8") = next ? next : b; register unsigned long st __asm__("r11") = next ? (unsigned long)ldb * 4 : 0, n __asm__("r9") = ic, gc __asm__("r10"); const float *q = QV; b += 160;  register const float *z_ __asm__("r12") = z, *r_ __asm__("r15") = rr; register float *o_ __asm__("r13") = o;  __asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc), "+r"(z_), "+r"(r_), "+r"(o_) : "c"(ne), "r"(st) : CLOB16); }
#define Z5(X,Y) L(X,0,4) L(X,32,5) A(4,1,6) A(5,3,7) M(7,6,8) W3 L(X,64,6) W3 L(X,96,7) W3 A(4,2,4) W3 A(5,0,5) M(5,4,12) A(7,3,4) A(6,1,5) A(6,2,6) M(4,5,9) B(Y,0,4) B(Y,32,5)  W3 A(7,0,7) M(7,6,13) L(X,-64,6) W3 L(X,-32,7) M(7,5,15) M(7,4,11) M(6,5,14) L(X,-128,7) M(6,4,10) W3 L(X,-96,6) M(7,5,12) M(6,4,9) M(6,5,13) L(X,256,5) W3 L(X,288,6)  M(7,4,8) A(6,0,4) A(5,2,7) A(6,3,6) M(4,7,14) L(X,320,4) W3 A(5,1,7) L(X,352,5) W3 A(4,2,2) A(5,3,3) M(6,7,10) W3 A(4,1,6) W3 A(5,0,7) W4 B(Y,4,1) W3 L(X,224,4)  L(X,160,0) W3 L(X,128,5) M(5,1,8) M(3,6,11) M(4,1,11) M(0,1,9) W4 B(Y,36,3) M(0,3,13) W3 L(X,192,6) M(7,2,15) P(32,%%rsi,9) M(6,1,10) F(H,(%%r8)) M(5,3,12) M(6,3,14)  P(64,%%rsi,10) P(0,%%rsi,8) FS(64,64,%%rsi,10) W3 P(192,%%rsi,14) P(224,%%rsi,15) P(160,%%rsi,13) P(128,%%rsi,12) P(96,%%rsi,11) FS(128,128,%%rsi,12) W3 FS(32,32,%%rsi,9)  FS(192,192,%%rsi,14) F(t0,384(%%rsi)) Q(8,0) R(32,%%rcx,2) Q(12,7) R(0,%%rcx,1) FS(0,0,%%rsi,8) F(t0,320(%%rsi)) FS(96,96,%%rsi,11) M(4,3,15) FS(160,160,%%rsi,13) FS(224,224,%%rsi,15)  F(t0,256(%%rsi)) W3 D(0,1,8) D(7,2,13) R(96,%%rcx,5) D(7,1,12) W3 D(0,2,9) W3 D(7,5,15) R(64,%%rcx,6) D(0,6,10) D(0,5,11) F(t0,448(%%rsi)) D(7,6,14) F(H,(%%r8,%%r11))
#undef FS
#undef QS_
#define FS(o,w,b,r) P(o,%%r12,r) S(w,b,r)
#define QS_ "addq $256,%%r12\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\tnop\n\t"
TG_(p128_addU,IN_ INC_,T4_(13,G2,H2,Z5),,0)
#undef FS
#undef QS_
#define FS(o,w,b,r) S(w,b,r) P(o,%%r12,r) S(o,%%r13,r)
#define QS_ "addq $256,%%r12\n\taddq $256,%%r13\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\t"
TG_(p128_add5a,IN_ INC_,T4_(13,G2,H2,Z5),,0)
#undef FS
#undef QS_
#define FS(o,w,b,r) P(o,%%r12,r) P(o,%%r13,r) S(w,b,r)
#define QS_ "addq $256,%%r12\n\taddq $256,%%r13\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\t"
TG_(p128_add3a,IN_ INC_,T4_(13,G2,H2,Z5),,0)
#undef FS
#undef QS_
#define FS(o,w,b,r) P(o,%%r12,r) P(o,%%r15,r) S(w,b,r)
#define QS_ "addq $256,%%r12\n\taddq $256,%%r15\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\t"
TG_(p128_add2b,IN_ INC_,T4_(13,G2,H2,Z5),,0)
#undef FS
#undef QS_
#define FS(o,w,b,r) S(w,b,r) P(o,%%r12,r) P(o,%%r15,r) S(o,%%r13,r)
#define QS_ "addq $256,%%r12\n\taddq $256,%%r15\n\taddq $256,%%r13\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\tnop\n\t"
TG_(p128_add5b,IN_ INC_,T4_(13,G2,H2,Z5),,0)
#undef FS
#undef QS_
#define FS(o,w,b,r) P(o,%%r12,r) P(o,%%r13,r) P(o,%%r15,r) S(w,b,r)
#define QS_ "addq $256,%%r12\n\taddq $256,%%r15\n\taddq $256,%%r13\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\tnop\n\t"
TG_(p128_add3b,IN_ INC_,T4_(13,G2,H2,Z5),,0)
#undef H
#undef QS_
#define G3(X,Y,U,V) W3 L(X,0,4) W3 L(X,32,5) A(4,1,6) W3 A(5,3,7) A(5,0,5) A(4,2,4) M(7,6,8) W3 L(X,64,6) L(X,96,7) M(5,4,12) A(7,3,4) W3 A(6,1,5) M(4,5,9) A(7,0,4) BL(Y,0,5) B(Y,32,7) W3 A(6,2,6) M(4,6,13) L(X,-64,4) L(X,-32,6) M(4,7,14) M(4,5,10) M(6,7,15) M(6,5,11) L(X,-128,4) M(4,7,12) M(4,5,8) L(X,-96,4) M(4,7,13) M(4,5,9) W3 L(X,256,4) W3 A(4,1,5) A(4,2,4) W3 L(X,288,6) A(6,0,7) W3 A(6,3,6) M(6,5,10) W3 L(X,320,5) L(X,352,6) W3 A(6,3,3) A(6,0,6) M(7,4,14) B(V,96,0) W3 L(X,128,4) A(5,2,2) A(5,1,1) M(6,2,15) M(3,1,11) L(X,160,2) B(Y,4,3) B(V,68,1) L(X,192,5) B(Y,36,6) M(4,3,8) M(4,6,12) M(2,3,9) M(2,6,13) M(5,3,10) B(V,100,2) L(X,224,4) M(5,6,14) M(4,6,15) M(4,3,11) B(V,64,3)
#define H3(X,Y) B(Y,96,0) B(Y,68,1) B(Y,100,2) B(Y,64,3)
#define Z3(X,Y) L(X,0,4) W3 A(4,2,5) W3 A(4,1,6) W3 L(X,32,7) W3 A(7,0,4) W3 A(7,3,7) M(4,5,12) M(7,6,8) W3 L(X,96,4) W3 L(X,64,5) A(4,0,6) A(4,3,7) A(5,1,4) A(5,2,5) M(7,4,9) B(Y,0,4)  W4 B(Y,32,7) M(6,5,13) L(X,-64,5) W3 L(X,-32,6) M(6,7,15) M(6,4,11) L(X,-128,6) M(5,7,14) M(5,4,10) W3 L(X,-96,5) M(6,4,8) M(5,4,9) M(5,7,13) L(X,256,4) M(6,7,12)  L(X,288,5) W3 A(4,1,6) W3 A(4,2,7) A(5,0,4) M(4,7,14) L(X,320,4) L(X,352,7) W3 A(5,3,5) A(4,2,2) A(7,3,3) W3 A(4,1,1) A(7,0,4) B(Y,36,0) W3 L(X,128,7) M(5,6,10) M(4,2,15)  W3 R(68352,%%rbx,5) M(7,0,12) M(3,1,11) B(Y,4,6) W3 L(X,160,2) M(7,6,8) M(2,0,13) W3 L(X,224,4) P(0,%%rsi,8) M(2,6,9) M(4,0,15) L(X,192,1) W3 A(5,8,3) M(1,0,14)  S(68352,%%rsi,3) P(32,%%rsi,9) W3 R(68384,%%rbx,7) W3 P(0,%%rbx,8) W3 A(5,8,2) W3 S(68352,%%rbx,2) R(68480,%%rbx,0) P(128,%%rsi,12) S(0,%%rbx,8) A(7,9,3) W3 P(32,%%rbx,9)  M(1,6,10) W3 S(32,%%rbx,9) W3 A(7,9,5) W3 S(68384,%%rbx,5) A(0,12,2) M(4,6,11) P(128,%%rbx,12) W3 S(128,%%rbx,12) W3 S(68384,%%rsi,3) W3 A(0,12,1) P(160,%%rsi,13)  S(68480,%%rbx,1) W3 R(68512,%%rbx,7) A(7,13,5) S(68480,%%rsi,2) R(68416,%%rbx,4) P(160,%%rbx,13) W3 A(7,13,6) S(68512,%%rbx,6) W3 S(160,%%rbx,13) P(64,%%rsi,10) A(4,10,3)  P(64,%%rbx,10) W3 P(224,%%rsi,15) P(192,%%rsi,14) S(68512,%%rsi,5) A(4,10,0) R(68544,%%rbx,1) W3 P(96,%%rsi,11) A(1,14,2) S(68544,%%rsi,2) S(68416,%%rbx,0)  W3 R(68448,%%rbx,7) A(7,11,6) W3 S(68416,%%rsi,3) W3 S(68448,%%rsi,6) R(68576,%%rbx,5) W4 Q(8,4) W4 Q(12,2) S(64,%%rbx,10) R(0,%%rcx,0) W3 P(96,%%rbx,11) P(192,%%rbx,14)  W3 A(1,14,3) A(5,15,6) S(192,%%rbx,14) W3 S(96,%%rbx,11) A(7,11,1) D(4,0,8) R(96,%%rcx,7) S(68544,%%rbx,3) W3 S(68576,%%rsi,6) W3 R(32,%%rcx,3) S(68448,%%rbx,1)  P(224,%%rbx,15) F(H,(%%r8,%%r11)) W3 A(5,15,6) R(64,%%rcx,1) S(68576,%%rbx,6) D(2,1,14) D(4,3,9) D(4,7,11) W3 S(224,%%rbx,15) D(2,3,13) D(2,7,15) D(2,0,12) W3 D(4,1,10)  F(H,(%%r8))
#undef H
#define H t1
#define QS_ "addq $256,%%rbx\n\t"
TF_(p128_u3U0,IN_,T4_(20,G3,H3,Z3),float *d COMMA_,d)
#define Z6(X,Y) L(X,0,4) W3 A(4,2,5) W3 A(4,1,6) W3 L(X,32,7) W3 A(7,0,4) W3 A(7,3,7) M(4,5,12) M(7,6,8) W3 L(X,96,4) W3 L(X,64,5) A(4,0,6) A(4,3,7) A(5,1,4) A(5,2,5) M(7,4,9) B(Y,0,4)  W4 B(Y,32,7) M(6,5,13) L(X,-64,5) W3 L(X,-32,6) M(6,7,15) M(6,4,11) L(X,-128,6) M(5,7,14) M(5,4,10) W3 L(X,-96,5) M(6,4,8) M(5,4,9) M(5,7,13) L(X,256,4) M(6,7,12)  L(X,288,5) W3 A(4,1,6) W3 A(4,2,7) A(5,0,4) M(4,7,14) L(X,320,4) L(X,352,7) W3 A(5,3,5) A(4,2,2) A(7,3,3) W3 A(4,1,1) A(7,0,4) B(Y,36,0) W3 L(X,128,7) M(5,6,10) M(4,2,15)  W3 R(68352,%%rbx,5) M(7,0,12) M(3,1,11) B(Y,4,6) W3 L(X,160,2) M(7,6,8) M(2,0,13) W3 L(X,224,4) P(0,%%rsi,8) M(2,6,9) M(4,0,15) L(X,192,1) W3 A(5,8,3) M(1,0,14)  S(68352,%%rsi,3) P(32,%%rsi,9) W3 R(68384,%%rbx,7) W3 P(0,%%rbx,8) W3 A(5,8,2) W3 FS(0,68352,%%rbx,2) R(68480,%%rbx,0) P(128,%%rsi,12) S(0,%%rbx,8) A(7,9,3) W3 P(32,%%rbx,9)  M(1,6,10) W3 S(32,%%rbx,9) W3 A(7,9,5) W3 FS(32,68384,%%rbx,5) A(0,12,2) M(4,6,11) P(128,%%rbx,12) W3 S(128,%%rbx,12) W3 S(68384,%%rsi,3) W3 A(0,12,1) P(160,%%rsi,13)  FS(128,68480,%%rbx,1) W3 R(68512,%%rbx,7) A(7,13,5) S(68480,%%rsi,2) R(68416,%%rbx,4) P(160,%%rbx,13) W3 A(7,13,6) FS(160,68512,%%rbx,6) W3 S(160,%%rbx,13) P(64,%%rsi,10) A(4,10,3)  P(64,%%rbx,10) W3 P(224,%%rsi,15) P(192,%%rsi,14) S(68512,%%rsi,5) A(4,10,0) R(68544,%%rbx,1) W3 P(96,%%rsi,11) A(1,14,2) S(68544,%%rsi,2) FS(64,68416,%%rbx,0)  W3 R(68448,%%rbx,7) A(7,11,6) W3 S(68416,%%rsi,3) W3 S(68448,%%rsi,6) R(68576,%%rbx,5) W4 Q(8,4) W4 Q(12,2) S(64,%%rbx,10) R(0,%%rcx,0) W3 P(96,%%rbx,11) P(192,%%rbx,14)  W3 A(1,14,3) A(5,15,6) S(192,%%rbx,14) W3 S(96,%%rbx,11) A(7,11,1) D(4,0,8) R(96,%%rcx,7) FS(192,68544,%%rbx,3) W3 S(68576,%%rsi,6) W3 R(32,%%rcx,3) FS(96,68448,%%rbx,1)  P(224,%%rbx,15) F(H,(%%r8,%%r11)) W3 A(5,15,6) R(64,%%rcx,1) FS(224,68576,%%rbx,6) D(2,1,14) D(4,3,9) D(4,7,11) W3 S(224,%%rbx,15) D(2,3,13) D(2,7,15) D(2,0,12) W3 D(4,1,10)  F(H,(%%r8))
#undef FS
#undef QS_
#define FS(o,w,b,r) P(o,%%r12,r) S(w,b,r)
#define QS_ "addq $256,%%rbx\n\taddq $256,%%r12\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\tnop\n\t"
TG_(p128_u3U,IN_,T4_(20,G3,H3,Z6),float *d COMMA_,d)
#undef FS
#undef QS_
#define FS(o,w,b,r) S(w,b,r) P(o,%%r12,r) S(o,%%r13,r)
#define QS_ "addq $256,%%rbx\n\taddq $256,%%r12\n\taddq $256,%%r13\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\t"
TG_(p128_u35a,IN_,T4_(20,G3,H3,Z6),float *d COMMA_,d)
#undef FS
#undef QS_
#define FS(o,w,b,r) P(o,%%r12,r) P(o,%%r13,r) S(w,b,r)
#define QS_ "addq $256,%%rbx\n\taddq $256,%%r12\n\taddq $256,%%r13\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\t"
TG_(p128_u33a,IN_,T4_(20,G3,H3,Z6),float *d COMMA_,d)
#undef FS
#undef QS_
#define FS(o,w,b,r) P(o,%%r12,r) P(o,%%r15,r) S(w,b,r)
#define QS_ "addq $256,%%rbx\n\taddq $256,%%r12\n\taddq $256,%%r15\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\t"
TG_(p128_u32b,IN_,T4_(20,G3,H3,Z6),float *d COMMA_,d)
#undef FS
#undef QS_
#define FS(o,w,b,r) S(w,b,r) P(o,%%r12,r) P(o,%%r15,r) S(o,%%r13,r)
#define QS_ "addq $256,%%rbx\n\taddq $256,%%r12\n\taddq $256,%%r15\n\taddq $256,%%r13\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\tnop\n\t"
TG_(p128_u35b,IN_,T4_(20,G3,H3,Z6),float *d COMMA_,d)
#undef FS
#undef QS_
#define FS(o,w,b,r) P(o,%%r12,r) P(o,%%r13,r) P(o,%%r15,r) S(w,b,r)
#define QS_ "addq $256,%%rbx\n\taddq $256,%%r12\n\taddq $256,%%r15\n\taddq $256,%%r13\n\tprefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\tnop\n\t"
TG_(p128_u33b,IN_,T4_(20,G3,H3,Z6),float *d COMMA_,d)
#undef H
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
#define H 128
static inline void sa_finish(float *dst, V a, V b) {
V t = VA(a, b);
__m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
_mm_storel_pi((__m64 *)dst, _mm_add_ps(_mm_shuffle_ps(l, l, 0x88), _mm_shuffle_ps(l, l, 0xdd)));
}
static inline void sa_twins(float *dst, float *other, V p, V q) {
__m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
__m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
__m128 sums = _mm_add_ps(_mm_shuffle_ps(a, b, 0x88), _mm_shuffle_ps(a, b, 0xdd));
_mm_storel_pi((__m64 *)dst, sums);
_mm_storeh_pi((__m64 *)other, sums);
}
static inline V sa_dot(V a, V b, V c) {
return _mm256_fmadd_ps(_mm256_shuffle_ps(a, b, 0x88), _mm256_shuffle_ps(a, b, 0xdd), c);
}
#define SAS_BLK(O)  LDY(#O "+64(%[c])",4) LDY(#O "+96(%[c])",5) LDY(#O "+64(%[b])",6) LDY(#O "+96(%[b])",7)  SHUF_OP(4,5,14,15,"vfmadd231ps",3) ADDY(4,6,8) ADDY(5,7,9)  LDY(#O "+64(%[a])",10) LDY(#O "+96(%[a])",11) SUBY(6,10,6) SUBY(7,11,7)  STY(6,#O "+64(%[b])") STY(7,#O "+96(%[b])") STY(8,#O "+64(%[a])") STY(9,#O "+96(%[a])")  SHUF_OP(6,7,14,15,"vfmadd231ps",0) SUBY(10,8,10) SUBY(11,9,11)  STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])")  SHUF_OP(8,9,14,15,"vfmadd231ps",1) SHUF_OP(10,11,14,15,"vfmadd231ps",2)  LDY(#O "+0(%[b])",4) LDY(#O "+0(%[a])",5) LDY(#O "+32(%[b])",7) LDY(#O "+32(%[a])",8)  "vaddps " #O "+0(%[c]),%%ymm4,%%ymm6\n\tvaddps " #O "+32(%[c]),%%ymm7,%%ymm9\n\t"  SUBY(4,5,4) SUBY(7,8,7) STY(4,#O "+0(%[b])") STY(7,#O "+32(%[b])") STY(6,#O "+0(%[a])") STY(9,#O "+32(%[a])")  SUBY(5,6,6) SUBY(8,9,9) STY(6,#O "+0(%[as])") STY(9,#O "+32(%[as])")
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
#define SAT_BLK(O, P, Q, M)  LDY(#O "+64(%[a])",8) LDY(#O "+96(%[a])",9)  "vsubps " #O "+64(%[as]),%%ymm8,%%ymm10\n\tvsubps " #O "+96(%[as]),%%ymm9,%%ymm11\n\t"  STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])")  SHUF_OP(8,9,12,13,M,P) SHUF_OP(10,11,14,15,M,Q)  LDY(#O "+0(%[a])",8) LDY(#O "+32(%[a])",9)  "vsubps " #O "+0(%[as]),%%ymm8,%%ymm8\n\tvsubps " #O "+32(%[as]),%%ymm9,%%ymm9\n\t"  STY(8,#O "+0(%[as])") STY(9,#O "+32(%[as])")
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
#define DOT7_LOAD(O,I) LDY(#O "(%[x],%[" #I "])",10) LDY("32+" #O "(%[x],%[" #I "])",11)
#define DOT7_DIFF(O,I,L) "vsubps " #O "(%[" #L "],%[" #I "]),%%ymm10,%%ymm10\n\tvsubps 32+" #O "(%[" #L "],%[" #I "]),%%ymm11,%%ymm11\n\t" STY(10,#O "(%[" #L "],%[" #I "])") STY(11,"32+" #O "(%[" #L "],%[" #I "])")
#define DOT7_PLAIN(O,D) DOT7_LOAD(O,i) BC(#D "(%[a])",12) BC("32+" #D "(%[a])",13) DOT7_DIFF(O,i,y) DOT7_DIFF(O,i,p) FMA(10,12,6) FMA(11,12,7) FMA(10,13,8) FMA(11,13,9)
#define DOT7_PAIR(O,H,F,E,R,S) DOT7_LOAD(O,j) FNMA(10,11,H) DOT7_DIFF(O,j,y) FNMA(10,11,F) DOT7_DIFF(O,j,p) FNMA(10,11,E) FMA(10,12,R) FMA(10,13,S) FMA(11,14,R) FMA(11,15,S)
#define DOT7_GROUP(O,D) DOT7_PLAIN(O,D) BC("64+" #D "(%[a])",12) BC("96+" #D "(%[a])",13) BC("68+" #D "(%[a])",14) BC("100+" #D "(%[a])",15) DOT7_PAIR(128+O,0,2,4,6,8) DOT7_PAIR(192+O,1,3,5,7,9) DOT7_PLAIN(256+O,4+D)
#define DOT7_STEP(D) DOT7_GROUP(-256,D) "addq $512,%[j]\n\taddq $512,%[i]\n\t"
static __attribute__((noinline, hot, aligned(256), optimize("O2"))) void packed_t23(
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
#define LDC 1024

AI void two_rows(float *c, const float *z, const float *r, float *o, const char l, const char f) {
for (int k = 0; k < 64; k += 8) { V v = VL(c + k); if (l == '5') VS(c + k, v);
v = VA(v, VL(z + k)); if (l == '3') v = VA(v, VL(o + k)); if (f == 'b') v = VA(v, VL(r + k)); VS((l == '5' ? o : c) + k, v); }
}
#define X0(a)
#define X1(a) ,Z+(a),R+(a),O+(a)

typedef __m256i VI;
AI VI top(VI m, V v) { return _mm256_max_epu32(m, _mm256_and_si256(_mm256_set1_epi32(0x7fffffff), _mm256_castps_si256(v))); }
AI uint32_t top8(VI m) { uint32_t t[8], r = 0; _mm256_storeu_si256((VI *)t, m); for (int i = 0; i < 8; ++i) if (t[i] > r) r = t[i]; return r; }
static int apart(uint32_t a, uint32_t b) {
    const int e = (int)(a >> 23) - (int)(b >> 23);
    const float fa = 1.0f + (float)(a & 0x7fffff) * 0x1p-23f, fb = 1.0f + (float)(b & 0x7fffff) * 0x1p-23f;
    return fa > fb * 1.41421356f ? e + 1 : fb > fa * 1.41421356f ? e - 1 : e;
}
static inline int same_scale(uint32_t a, uint32_t b) {
    return a - 0x00800000u < 0x5b000000u && b - 0x00800000u < 0x5b000000u && apart(a, b) == 0;
}
static VI KX[2];
AI void KM(int w, const float *x, int n) { VI m = KX[w]; for (int k = 0; k < n; k += 8) m = top(m, VL(x + k)); KX[w] = m; }
#define LEAF(K,X) static __attribute__((noinline, noclone, hot, aligned(256), optimize("O2"))) void packed256_##K(  float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi, const float *Z, const float *R, float *O) {  float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;  float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;  float *c12=C+RT, *c21=C+DN, *c22=c21+RT;  for (int k=3; k>=0; --k) {  float *p=B+k*PANEL;  first_panel(C+CP(k),a11,p,p+4096); KM(1,p+4096,32);  p128_store_q(p,p+4096,C+CP(k)+2*PAD_STRIDE,a21+(3-k)*63*128,k?p-PANEL:b12,32,a11+2*H,p1xi+2,63);  }  sa_s312(a11,a21,a22); KM(0,p1xi,H); KM(0,xi,H); KM(0,POOL.x3,H); KM(0,POOL.x7,H); KM(0,POOL.x4,H);  for (int k=0; k<4; ++k) {  float *t=b12+k*PANEL;  first_panel(c22+CP(k),a11,t,ny[k]); KM(1,ny[k],32);  p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k<3?t+PANEL:b22+3*PANEL,32,a11+2*H,POOL.x3+2,63);  }  for (int k=3; k>=0; --k) {  packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k)); KM(1,b22+k*PANEL+4096,32); KM(1,ny[k],32); KM(1,ne_buf,32);  p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k?b22+(k-1)*PANEL:A_str2,32,a21+2*H,POOL.x7+2,63);  }  for (int k=0; k<4; ++k)  p128_u3##K(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k<3?b12+(k+1)*PANEL:b22+3*PANEL,32,A_str2,xi,64 X(DN+RT+CP(k)));  sa_tail(a12); KM(0,xi,H); KM(0,POOL.x2,H);  for (int k=3; k>=0; --k) {  float *p=b22+k*PANEL;  p128_add##K(p,p+4096,c12+CP(k),k?p-PANEL:b21+3*PANEL,32,A_str2,xi,64 X(RT+CP(k)));  }  for (int k=3; k>=0; --k) {  float *p=b21+k*PANEL;  first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); KM(1,ny[k],32); KM(1,p+4096,32);  if (#K[1] != '0') two_rows(C+CP(k),Z+CP(k),R+CP(k),O+CP(k),#K[0],#K[1]); p128_add##K(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:a22,32,a12+2*H,POOL.x2+2,63 X(CP(k)+64));  }  for (int k=0; k<4; ++k)  p128_add##K(b12+k*PANEL,ny[k],c21+CP(k),k<3?b12+(k+1)*PANEL:next_b,k<3?32:next_lb,a22,POOL.x4,64 X(DN+CP(k)));  }
LEAF(U0,X0)
LEAF(U,X1)
LEAF(5a,X1)
LEAF(3a,X1)
LEAF(2b,X1)
LEAF(5b,X1)
LEAF(3b,X1)
static float *FL[NB];
static int FN;
AI float *get(void) { return FL[--FN]; }
AI void put(float *p) { if ((size_t)(p - AR.s.b[0]) < (size_t)NW * PBUF) FL[FN++] = p; }
static float *OA[7], *OB[7], *OP[7];

AI int ia(int i, int j) { return ((i >> 7) * 2 + ((j >> 7) & 1)) * SAQ + (i & 126) * H + ((j & 64) ? 0 : 16) + 4 * (j & 63); }
AI int blk(int i, int j, int nb) { return nb == 2 ? (i >> 8) * 2 + (j >> 8) : ((i >> 9) * 2 + (j >> 9)) * 4 + ((i >> 8) & 1) * 2 + ((j >> 8) & 1); }
AI void wr(float *p, V v, const int nt) { if (nt) VST(p, v); else VS(p, v); }
#define PFS 2
#undef PFS
#define PFS 1
#define S4(p, r) sum4(VLU(p), VLU((p) + h), VLU((p) + qd), VLU((p) + qd + h), r, bs, nt)
#define W4(o, r) do { wr(d0 + (o), (r)[0], nt); wr(d1 + (o), (r)[1], nt); wr(d2 + (o), (r)[2], nt); wr(d3 + (o), (r)[3], nt); } while (0)
#define FN2 static __attribute__((noinline, noclone, hot, aligned(64), optimize("O3")))

#define PF4x(p) do { const float *p_ = (p); PF1(p_); PF1(p_ + 512); PF1(p_ + 512 * 1024); PF1(p_ + 512 * 1024 + 512); } while (0)
#define S4x(p, r) do { V a_ = VLU(p), b_ = VLU((p) + 512), c_ = VLU((p) + 512*1024), d_ = VLU((p) + 512*1024 + 512); (r)[0] = a_; (r)[1] = c_; (r)[2] = VD(d_, VD(b_, a_)); (r)[3] = d_; } while (0)
AI VI seen(VI m, V v) { return _mm256_max_epu32(m, _mm256_add_epi32(_mm256_and_si256(_mm256_set1_epi32(0x7fffffff), _mm256_castps_si256(v)), _mm256_set1_epi32(-1))); }
#define LOOK(p, i) do { const float *p_ = (p) + ((i) & 120) + (((i) >> 1) & 1) * 1024; mx = seen(mx, VLU(p_)); my = seen(my, VLU(p_ + 512)); mx = seen(mx, VLU(p_ + 512*1024)); my = seen(my, VLU(p_ + 512*1024 + 512)); } while (0)
#define PUTL(o, x, y) do { float *const O_[4] = {d0, d1, d2, d3}; _Pragma("GCC unroll 4") for (int z_ = 0; z_ < 4; ++z_) { float *p_ = O_[z_] + (o); V x_ = (x)[z_], y_ = (y)[z_];  if (in == 1) { x_ = VD(x_, VL(p_ - PBUF)); y_ = VD(y_, VL(p_ - PBUF + 8)); } VS(p_, in == 3 ? VA(x_, x_) : x_); VS(p_ + 8, in == 3 ? VA(y_, y_) : y_);  if (in == 3) { p_ -= 2 * PBUF; x_ = VD(x_, VL(p_)); y_ = VD(y_, VL(p_ + 8)); VS(p_, x_); VS(p_ + 8, y_); } } } while (0)
#undef S4
#undef PFS
#define PFS 2
#define PV(n) VL(P##n + k)

static float XQ[4][3][H + 8] BUF;
FN2 uint32_t pack_a(const float *restrict X, float *const *S) {
enum { s = 1024, q = 512 * 1024, h = 512 }; const V zz = _mm256_setzero_ps(); VI mx = _mm256_setzero_si256(), my = mx;
for (int i = 0; i < h; i += 2) { for (int j = 0; j < h; j += H) {
const int in = (i >> 8) * 2 + (j >> 8), dot = in != 2 && !(i & 128) && !(j & 128), kd = in == 3 ? 2 : in; V f_[4] = {zz, zz, zz, zz};
const float *x = X + (size_t)i * s + j; LOOK(x, i);
const int b = blk(i, j, 2), o0 = ia(i & 255, (j & 255) + 64);
float *restrict d0 = S[b] + o0, *restrict d1 = S[4 + b] + o0, *restrict d2 = S[8 + b] + o0, *restrict d3 = S[12 + b] + o0;
for (int c = 0; c < 64; c += 16) {
const float *p_ = x + c + 2 * s; _Pragma("GCC unroll 2") for (int z = 0; z < 2; ++z, p_ += s) { PF1(p_); PF1(p_ + h); PF1(p_ + q); PF1(p_ + q + h); PF1(p_ + 64); PF1(p_ + 64 + h); PF1(p_ + 64 + q); PF1(p_ + 64 + q + h); }
_Pragma("GCC unroll 4") for (int e = 0; e < 8; e += 2) { V y[4][2]; float *const O_[4] = {d0, d1, d2, d3};
_Pragma("GCC unroll 2") for (int g = 0; g < 2; ++g) { const float *w = x + c + (e >> 2) * 8 + g * s + (e & 2 ? 0 : 64);
V a_ = VLU(w), b_ = VLU(w + h), c_ = VLU(w + q), d_ = VLU(w + q + h), v_ = VD(VA(c_, d_), a_);
y[0][g] = a_; y[1][g] = b_; y[2][g] = v_; y[3][g] = VA(d_, d_); }
const int k = 4 * c + e * 8; _Pragma("GCC unroll 4") for (int z = 0; z < 4; ++z) { VS(O_[z] + k, y[z][0]); VS(O_[z] + k + 8, y[z][1]); }
if (in == 3) _Pragma("GCC unroll 4") for (int z = 0; z < 4; ++z) { float *v = O_[z] - PBUF + k; const float *a = O_[z] - 3 * PBUF + k; y[z][0] = VD(VA(VL(v), y[z][0]), VL(a)); y[z][1] = VD(VA(VL(v + 8), y[z][1]), VL(a + 8)); VS(v, y[z][0]); VS(v + 8, y[z][1]); }
if (dot && e & 2) _Pragma("GCC unroll 4") for (int z = 0; z < 4; ++z) f_[z] = sa_dot(y[z][0], y[z][1], f_[z]);
}
}
if (dot) for (int z = 0; z < 4; ++z) sa_finish(XQ[z][kd] + (i & 127), f_[z], zz);
}
}
return top8(_mm256_max_epu32(mx, my));
}
FN2 uint32_t pack_b(const float *restrict X, float *const *S) {
VI mx = _mm256_setzero_si256(), my = mx;
for (int i = 0; i < 512; i += 2) {
const int ri = i & 255;
const float *x = X + (size_t)i * 1024;
for (int bj = 0; bj < 512; bj += H) { LOOK(x + bj, i);
const int b = blk(i, bj, 2), up = ri < H && (bj & H), in = b;
const int o0 = (ri >> 7) * 8 * PANEL + ((ri & 63) >> 1) * 128 + ((bj >> 7) & 1) * 4 * PANEL + ((i & 64) ? 0 : 32);
float *d0 = S[b] + o0, *d1 = S[4 + b] + o0, *d2 = S[8 + b] + o0, *d3 = S[12 + b] + o0;
for (int c = 0; c < H; c += 16) {
const float *p = x + bj + c, *f = p + 4 * 1024;
PF4x(f); PF4x(f + 1024);
V l[2][4], r[2][4];
_Pragma("GCC unroll 2") for (int g = 0; g < 2; ++g) {
const float *w = p + g * 1024;
S4x(w, l[g]); S4x(w + 8, r[g]);
if (up) { V e[4]; S4x(w - H, e); for (int z = 0; z < 4; ++z) l[g][z] = VD(l[g][z], e[z]); S4x(w - H + 8, e); for (int z = 0; z < 4; ++z) r[g][z] = VD(r[g][z], e[z]); }
}
const int k = (c >> 5) * PANEL + ((i & 64) ? c & 31 : (c & 16) * 4);
if (i & 64) { PUTL(k, l[0], r[0]); PUTL(k + 64, l[1], r[1]); }
else { PUTL(k, l[0], l[1]); PUTL(k + 16, r[0], r[1]); }
}
}
}
return top8(_mm256_max_epu32(mx, my));
}

#define HF _mm256_set1_ps(0.5f)
#define HD(d, v) _mm256_fmsub_ps(HF, d, v)
#define HS(x, y) _mm256_mul_ps(HF, VD(x, y))
#define TA(x, y) _mm256_fmadd_ps(_mm256_set1_ps(2.0f), x, y)
FN2 void mid_a(float *restrict a, float *restrict b, float *restrict v, const float *restrict d) { const V z = _mm256_setzero_ps();
for (int r = 0; r < H; r += 2) { V e0 = z, e2 = z, e3 = z, e4 = z;
for (int o = r * H; o < r * H + 2 * H; o += 32) { V p[4];
_Pragma("GCC unroll 4") for (int k = o; k < o + 32; k += 8) {
#define INV(u) V u##4 = VL(u + 3*SAQ + k), u##3 = VD(VL(u + k), u##4), u##1 = VA(VL(u + 2*SAQ + k), u##3);
INV(v) INV(a) INV(b)
V s = VA(v1, a1), t = HS(b1, v1), w = VL(d + k), y = VD(w, v1);
VS(a + k, s); VS(b + k, t); VS(v + k, y);
if (k == o + 16) { p[0] = s; p[1] = y; p[2] = t; p[3] = w; }
if (k == o + 24) { e0 = sa_dot(p[0], s, e0); e2 = sa_dot(p[1], y, e2); e3 = sa_dot(p[2], t, e3); e4 = sa_dot(p[3], w, e4); }
#define FWD(j) VS(a + (j-1)*SAQ + k, VA(v##j, a##j)); VS(b + (j-1)*SAQ + k, HS(b##j, v##j)); VS(v + (j-1)*SAQ + k, VD(VL(d + (j-1)*SAQ + k), v##j));
FWD(3) FWD(4)
#undef INV
} }
sa_twins(POOL.x1[0] + r, POOL.x1[2] + r, e0, e2); sa_twins(POOL.x1[3] + r, POOL.x1[4] + r, e3, e4);
}
for (int k = 0; k < H * H; k += 8) { V v2 = VL(v + SAQ + k), a2 = VL(a + SAQ + k), b2 = VL(b + SAQ + k); FWD(2) }
#undef FWD
}

FN2 void mid_b(float *restrict p, float *restrict c, float *restrict t, const float *restrict d) {
for (int m = 0; m < 4 * PANEL; m += PANEL) for (int o = m; o < m + H * 32; o += 16) _Pragma("GCC unroll 2") for (int k = o; k < o + 16; k += 8) {
#define INV(u) V u##3 = VL(u + 8*PANEL + k), u##4 = VL(u + 12*PANEL + k), u##0 = VD(u##3, VL(u + 4*PANEL + k)), u##2 = VD(u##4, u##0), u##1 = VD(u##0, VL(u + k));
#define FWD(j) VS(p + (j-1)*4*PANEL + k, VD(t##j, p##j)); VS(c + (j-1)*4*PANEL + k, VD(c##j, t##j)); VS(t + (j-1)*4*PANEL + k, HD(VL(d + (j-1)*4*PANEL + k), t##j));
INV(t) INV(p) INV(c) FWD(1) FWD(2) FWD(3) FWD(4)
}
}

#define FOR4(i) _Pragma("GCC unroll 4") for (int i = 0; i < 4; ++i)
#define SBQ (4 * PANEL)
AI void inv_a(const float *u, V *x) { V f = VL(u + 3*SAQ), t = VD(VL(u), f); x[2] = f; x[1] = t; x[0] = VA(VL(u + 2*SAQ), t); }
AI void inv_b(const float *u, V *x) { V c = VL(u + 2*SBQ), d = VL(u + 3*SBQ), t = VD(c, VL(u + SBQ)); x[2] = d; x[1] = VD(d, t); x[0] = VD(t, VL(u)); }
#define DA_(z, f) VL(d + (z)*PBUF + (f) + k)
#define DB_(z, f) DA_(z, f)
FN2 void top_a(float *restrict a, float *restrict b, float *restrict v, float *restrict d) {
static const int O3[3] = {0, 2 * SAQ, 3 * SAQ};
for (int k = 0; k < H * H; k += 8) {
#define ONE_(u, x0, x1, x2, x3) V x3 = VL(u + 3*PBUF + SAQ + k), x2 = VD(x3, VL(u + 2*PBUF + SAQ + k)), x0 = VD(VL(u + SAQ + k), x2), x1 = TA(VL(u + PBUF + SAQ + k), x2);
#define PUT_(u, i, val) VS(u + i*PBUF + SAQ + k, val)
{ ONE_(v, v0, v1, v2, v3) { ONE_(a, a0, a1, a2, a3) PUT_(a, 0, VA(v0, a0)); PUT_(a, 1, VA(v1, a1)); PUT_(a, 2, VA(v2, a2)); PUT_(a, 3, VA(v3, a3)); }
{ ONE_(b, a0, a1, a2, a3) PUT_(b, 0, VD(a0, v0)); PUT_(b, 1, VD(a1, v1)); PUT_(b, 2, VD(a2, v2)); PUT_(b, 3, VD(a3, v3)); }
#define DV_(i, x) PUT_(v, i, HD(DA_(i, SAQ), x));
DV_(0, v0) DV_(1, v1) DV_(2, v2) DV_(3, v3) }
}
const V zz = _mm256_setzero_ps();
for (int r = 0; r < H; r += 2) { V e[3][3]; for (int z = 0; z < 9; ++z) e[z / 3][z % 3] = zz;
for (int o = r * H; o < r * H + 2 * H; o += 16) {
FOR4(z) _Pragma("GCC unroll 3") for (int y = 0; y < 3; ++y) { const int f = z * PBUF + O3[y] + o + 32; _mm_prefetch((const char *)(a + f), _MM_HINT_T0); _mm_prefetch((const char *)(b + f), _MM_HINT_T0); _mm_prefetch((const char *)(v + f), _MM_HINT_T0); _mm_prefetch((const char *)(d + f), _MM_HINT_T0); }
_Pragma("GCC unroll 2") for (int k = o; k < o + 16; k += 8) { V w[4][3];
#define ALL_(u, x) V x[4][3]; inv_a(u + 3*PBUF + k, x[3]); inv_a(u + 2*PBUF + k, x[2]); _Pragma("GCC unroll 3") for (int i = 0; i < 3; ++i) x[2][i] = VD(x[3][i], x[2][i]); inv_a(u + k, x[0]); _Pragma("GCC unroll 3") for (int i = 0; i < 3; ++i) x[0][i] = VD(x[0][i], x[2][i]); inv_a(u + PBUF + k, x[1]); _Pragma("GCC unroll 3") for (int i = 0; i < 3; ++i) x[1][i] = TA(x[1][i], x[2][i]);
{ ALL_(v, x) FOR4(z) _Pragma("GCC unroll 3") for (int i = 0; i < 3; ++i) { w[z][i] = x[z][i]; VS(v + z*PBUF + O3[i] + k, HD(DA_(z, O3[i]), x[z][i])); } }
{ ALL_(a, x) FOR4(z) _Pragma("GCC unroll 3") for (int i = 0; i < 3; ++i) VS(a + z*PBUF + O3[i] + k, VA(w[z][i], x[z][i])); }
{ ALL_(b, x) FOR4(z) _Pragma("GCC unroll 3") for (int i = 0; i < 3; ++i) VS(b + z*PBUF + O3[i] + k, VD(x[z][i], w[z][i])); }
#undef ALL_
}
if (o & 16) _Pragma("GCC unroll 3") for (int z = 0; z < 3; ++z) { const float *a_ = a + z * PBUF + o, *b_ = b + z * PBUF + o, *v_ = v + z * PBUF + o; e[0][z] = sa_dot(VL(a_), VL(a_ + 8), e[0][z]); e[1][z] = sa_dot(VL(b_), VL(b_ + 8), e[1][z]); e[2][z] = sa_dot(VL(v_), VL(v_ + 8), e[2][z]); }
}
for (int z = 0; z < 3; ++z) for (int t = 0; t < 3; ++t) sa_finish(XQ[z][t] + r, e[z][t], zz);
}
}
FN2 void top_b(float *restrict p, float *restrict c, float *restrict t, float *restrict d) {
for (int m = 0; m < SBQ; m += PANEL) for (int o = m; o < m + H * 32; o += 16) {
FOR4(z) FOR4(y) { const int f = z * PBUF + y * SBQ + o + 32; _mm_prefetch((const char *)(p + f), _MM_HINT_T0); _mm_prefetch((const char *)(c + f), _MM_HINT_T0); _mm_prefetch((const char *)(t + f), _MM_HINT_T0); _mm_prefetch((const char *)(d + f), _MM_HINT_T0); }
_Pragma("GCC unroll 2") for (int k = o; k < o + 16; k += 8) { V w[4][4];
#define INV4(u, x) { const float *u_ = (u); V c_ = VL(u_ + 2*SBQ), d_ = VL(u_ + 3*SBQ), t_ = VD(c_, VL(u_ + SBQ)); x[2] = c_; x[3] = d_; x[1] = VD(d_, t_); x[0] = VD(t_, VL(u_)); }
#define ALL_(u, x) V x[4][4]; INV4(u + 3*PBUF + k, x[3]) INV4(u + PBUF + k, x[1]) FOR4(i) x[1][i] = HD(x[3][i], x[1][i]); INV4(u + k, x[0]) FOR4(i) x[0][i] = VD(x[1][i], x[0][i]); INV4(u + 2*PBUF + k, x[2]) FOR4(i) x[2][i] = VA(x[2][i], x[1][i]);
{ ALL_(t, x) FOR4(z) FOR4(i) { w[z][i] = x[z][i]; VS(t + z*PBUF + i*SBQ + k, VD(DB_(z, i*SBQ), x[z][i])); } }
{ ALL_(p, x) FOR4(z) FOR4(i) VS(p + z*PBUF + i*SBQ + k, VD(w[z][i], x[z][i])); }
{ ALL_(c, x) FOR4(z) FOR4(i) VS(c + z*PBUF + i*SBQ + k, HS(x[z][i], w[z][i])); }
} }
}

AI void out_(const float *restrict q, const float *restrict r, float *restrict C, const int two) {
float w[2][256] BUF;
for (int i = 0; i < 256; i += 2) { const int rb = (i >> 7) * DN + (i & 127) * 32;
for (int s = 0; s < 8; ++s) { const int k = rb + CP(s); PF0(q + k + 64); PF0(q + k + 80); PF0(q + k + 96); PF0(q + k + 112); if (two) { PF0(r + k + 64); PF0(r + k + 80); PF0(r + k + 96); PF0(r + k + 112); }
_Pragma("GCC unroll 4") for (int x = 0; x < 32; x += 8) { V a = VL(q + k + x), b = VL(q + k + 32 + x); if (two) { a = VA(a, VL(r + k + x)); b = VA(b, VL(r + k + 32 + x)); } VS(w[0] + s * 32 + x, a); VS(w[1] + s * 32 + x, b); } }
for (int g = 0; g < 2; ++g) for (int x = 0; x < 256; x += 8) VST(C + (size_t)(i + g) * LDC + x, VL(w[g] + x));
}
}
FN2 void out1(const float *q, float *C) { out_(q, q, C, 0); }
FN2 void out2(const float *q, const float *r, float *C) { out_(q, r, C, 1); }

#define LV(K,ia,ib,w,z,nb,q,o) packed256_##K(OA[ia], OB[ib], w, nb, 32, POOL.x1[ia], z, R + (q) * PBUF, o);
#define DONE(ia,ib) put(OB[ib]); put(OA[ia]);
#define OUT(b,q) if (O) { float *c = O + ((q) >> 1) * 256 * LDC + ((q) & 1) * 256; if (RO) out2(b, RO + (q) * PBUF, c); else out1(b, c); }
#define TW(q) (D ? D + (q) * PBUF : get())
#define RUN(F,K2) static __attribute__((noinline, noclone, hot, aligned(64))) void leaves_##F(float (*xq)[H + 8], float *const *qa, float *const *qb, const float *R, float *D, const float *RO, float *O) { float *t, *p1, *p5, *u2, *u3; OA[5] = OA[0] = qa[0]; OA[6] = OA[3] = qa[1]; OA[1] = OA[2] = qa[2]; OA[4] = qa[3]; OB[4] = OB[2] = qb[0]; OB[5] = OB[3] = qb[2]; OB[1] = OB[0] = qb[1]; OB[6] = qb[3]; for (int k = 0; k < H; k += 8) { VS(POOL.x1[5] + k, VL(xq[0] + k)); VS(POOL.x1[6] + k, VL(xq[1] + k)); VS(POOL.x1[1] + k, VL(xq[2] + k)); }    p1 = get(); LV(U0,5,4,p1,0,OB[5] + 3 * PANEL,0,0) DONE(5,4)  t = TW(0); LV(K2,6,5,t,p1,OB[1] + 3 * PANEL,0,0) OUT(t,0) put(t); DONE(6,5)  u2 = get(); LV(U,1,1,u2,p1,OB[2] + 3 * PANEL,0,0) put(p1); DONE(1,1)  mid_a(qa[0], qa[1], qa[2], qa[3]); mid_b(qb[0], qb[2], qb[1], qb[3]); u3 = get(); LV(U,2,2,u3,u2,OB[3] + 3 * PANEL,0,0) DONE(2,2)  t = TW(2); LV(K2,4,3,t,u3,OB[0] + 3 * PANEL,2,0) OUT(t,2) put(t); DONE(4,3)  p5 = get(); t = TW(3); LV(5##F,0,0,p5,u3,OB[6] + 3 * PANEL,3,t) OUT(t,3) put(u3); put(t); DONE(0,0)  t = TW(1); LV(3##F,3,6,t,u2,NULL,1,p5) OUT(t,1) put(u2); put(p5); put(t); DONE(3,6)  }
RUN(a,U) RUN(b,2b)
static float CT[1024 * 1024] __attribute__((aligned(2097152)));
AI int calm(uint32_t a, uint32_t b) {
const uint32_t m = a > b ? a : b, x = top8(KX[0]), y = top8(KX[1]); float f; uint32_t l; __builtin_memcpy(&f, &m, 4);
f = f * f * 4096.0f; __builtin_memcpy(&l, &f, 4); return x <= l && y <= l;
}
static __attribute__((noinline, noclone)) int child(const float *A, const float *B, float *C0, uint32_t *w, int go) {
enum { q = 512 * 1024 }; float *S[16], *T[16], *C = (uintptr_t)C0 & 63u ? CT : C0, *X = AR.s.u1[0], *U2 = AR.s.u1[4], *U3 = X, *P5;
for (int k = 0; k < 16; ++k) { S[k] = AR.s.b[NW] + k * PBUF + (k >> 2) * 384; T[k] = AR.s.b[NW] + 16 * PBUF + 4096 + k * PBUF + (k >> 2) * 384; }
float **a11 = S, **a12 = S + 4, **s2 = S + 8, **a22 = S + 12, **b11 = T, **b21 = T + 4, **t2 = T + 8, **b22 = T + 12; P5 = a22[0];
w[1] = pack_b(B, T); w[0] = pack_a(A, S); if (__builtin_expect(!go && !same_scale(w[0], w[1]), 0)) return 0;
KX[0] = KX[1] = _mm256_setzero_si256();
leaves_a(XQ[0], a11, b11, X, X, 0, 0);
leaves_b(XQ[1], a12, b21, X, 0, 0, C);
leaves_b(XQ[2], s2, t2, X, U2, 0, 0);
top_a(a11[0], a12[0], s2[0], a22[0]); top_b(b11[0], b21[0], t2[0], b22[0]);
leaves_b(XQ[2], s2, b11, U2, U3, 0, 0);
leaves_b(XQ[3], a22, b21, U3, 0, 0, C + q);
leaves_a(XQ[0], a11, t2, X, P5, U3, C + q + 512);
leaves_b(XQ[1], a12, b22, U2, 0, P5, C + 512);
_mm_sfence(); if (C != C0) __builtin_memcpy(C0, CT, sizeof CT);
return go || calm(w[0], w[1]) ? 1 : 2;
}
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static __attribute__((noinline, cold)) void in_hp4(const void *p) {
    const uintptr_t m = 0x1fffffu, a = ((uintptr_t)p + m) & ~m, b = ((uintptr_t)p + (4u << 20)) & ~m;
    if (b > a) { madvise((void *)a, b - a, 14); madvise((void *)a, b - a, 25); }
}
static __attribute__((noinline, cold)) void own_hp1024(const float *A, const float *B, float *C) {
    static int ar_done;
    if (!ar_done) { ar_done = 1; madvise(&AR, sizeof AR, MADV_HUGEPAGE); madvise(&AR, sizeof AR, 23); madvise(&AR, sizeof AR, 25); }
    in_hp4(A); in_hp4(B); in_hp4(C);
}
#endif
static __attribute__((noinline, noclone)) int outer1024(const float *A, const float *B, float *C, uint32_t *w, int go) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static const float *la, *lb, *lc;
if (__builtin_expect(A != la || B != lb || C != lc, 0)) { la = A; lb = B; lc = C; own_hp1024(A, B, C); }
#endif
FN = 0; for (int k = NW - 1; k >= 0; --k) FL[FN++] = AR.s.b[k];
return child(A, B, C, w, go);
}

#define ENT ((size_t)1024 * 1024)
static float SCALED[2][ENT] __attribute__((aligned(64)));
static __attribute__((noinline, cold)) void scaled_copy(const float *restrict from, float *restrict to, int p) {
    const __m256 f = _mm256_castsi256_ps(_mm256_set1_epi32((p + 127) << 23));
    for (size_t i = 0; i < ENT; i += 8) _mm256_storeu_ps(to + i, _mm256_mul_ps(f, _mm256_loadu_ps(from + i)));
}
static __attribute__((noinline, cold)) uint32_t largest(const float *x) { VI m = _mm256_setzero_si256(); for (size_t i = 0; i < ENT; i += 8) m = top(m, VLU(x + i)); return top8(m); }
static __attribute__((noinline, cold)) void other_scales(const float *A, const float *B, float *C, uint32_t a, uint32_t b) {
    if ((!a || !b) && a < 0x7f800000u && b < 0x7f800000u) { for (size_t i = 0; i < ENT; ++i) C[i] = 0.0f; return; }
    const int d = apart(a, b);
    if (a >= 0x7f800000u || b >= 0x7f800000u || a < 0x00800000u || b < 0x00800000u || d > 240 || d < -240) { gemm_fallback(A, B, C, 1024, 1024, 1024); return; }
    const int p = (-d) >> 1, q = -d - p, k = (int)(a >> 23) - 127 + p > 50 ? 40 : 0;
    scaled_copy(A, SCALED[0], p - k); scaled_copy(B, SCALED[1], -q - k);
    uint32_t w[2]; outer1024(SCALED[0], SCALED[1], C, w, 1);
    if (q != p || k) { const float f = (q != p ? 2.0f : 1.0f) * (k ? 0x1p80f : 1.0f); for (size_t i = 0; i < ENT; ++i) C[i] *= f; }
}
#endif

__attribute__((hot, aligned(4096)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 1024) | (N ^ 1024) | (K ^ 1024)) == 0, 1)) {
        uint32_t w[2];
        const int way = outer1024(A, B, C, w, 0);
        if (__builtin_expect(way != 1, 0)) { w[0] = largest(A); w[1] = largest(B); if (!same_scale(w[0], w[1])) other_scales(A, B, C, w[0], w[1]); else if (!way) outer1024(A, B, C, w, 1); }
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
