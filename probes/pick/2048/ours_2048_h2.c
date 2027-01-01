/* kamenlevi: N=2048 on #28125 by tcb_dna (MIT); credits and license of the upstream entries follow. Same level 1 and last child. The six ordinary 1024 products are new:
 * (1) both levels inside them run in the order P1 P2 P6 P7 P4 P5 P3, which moves the fewest partial results; the tiles that finish a quarter of a 256 product add the partial results that wait for it,
 * and each finished quarter goes to C by rows while it is in L2; (2) no operand buffers in the 512 products: P1 and P2 use the quarters as they lie there, then ONE pass in place turns the four quarters
 * into S3 S4 S1 a22 (T3 T1 T4 b22) and one spare block into S2 (T2). P1 and P2 have overwritten their operands by then, but linearly: the pass undoes that in registers;
 * (3) A and B come from memory once: the top passes stream all sums of two levels and packed copies of the quarters used raw. No two streams share a place in the page.
 * The streamed B sum pass that reads whole row pairs follows #28809 by Lexovian (after #28741 saatvik-viniak and #25181 SohaibAli9, MIT). */
/* tcb_dna: modified version of autoprize entry #24440 by SohaibAli9 (sa-milan-n2048-v7-recpack-s53503), MIT-licensed. */
/* Changes by saatvik-viniak (#24976, MIT, read in #25025 by isultanov, which builds on it), taken over by tcb_dna: the seven 512 products of the last 1024 product stay packed for the last combine; the row combine fetches both lines of each 32; the first product is streamed into its quarter of C */
/* Changes by tcb_dna on #24440 by SohaibAli9: level 1 B sums read whole row pairs in column order; the first store pass of a 256 product prefetches the next sum pass; the loops over the 2x32 tiles in assembly, each kind with its own instruction order, found by a search that times them inside the whole call; the last group of a tile merged with the change to the next tile (rolling tiles, as in SohaibAli9 #26133 and #26112 and saatvik-viniak #26208); the two combining passes that read C touch the first line of the next row in each page one row early; the combine that reads back the first product fetches whole rows two ahead; another order of the seven products of each 512 product; pool buffers handed out in an order with fewer L1 tag clashes, one order per position of the pool in memory */
/* Changes by SohaibAli9: recursive packed layout for N=2048 on top of tugay #23870. The level 1 and level 2 Winograd operand
 * sums are written straight into the leaf's packed format, deeper sums run packed to packed and partly in place, products
 * stay packed until the last combine, and the row-major outputs are streamed row by row. Leaf kernels, packed256 and
 * strassen_finish are tugay's / upstream's; arithmetic is unchanged up to rounding order. */
/* MIT License
Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
Copyright (c) 2026 the authors of the upstream entries credited below (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak,
apullin, CubeJerry, antoine-olivier) and SohaibAli9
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
/* tugay: aligned(256) + cmb512_po next-row P1..P7 T0 + p128_store PF5_T0 + asymmetric PFHD T0/T1 on #17645 (zmtrx, MIT). */
/* SPDX-License-Identifier: MIT
 * Derived from autoprize entries #16885/#14933/#6455 (Lexovian), #16797/#11505/#9018/#7572/#7550/#5700/#3673 (saatvik-viniak),
 * #13562/#9439/#8804/#8826/#7676/#7652/#5908/#5893/#5825/#5771/#5709/#5647/#5577 (apullin),
 * #11847/#9129/#9058/#8290/#8230/#7829/#7360/#6991/#5892/#5821/#5762/#5635/#3515 (tcb_dna),
 * #9088/#2311 (CubeJerry), #6314 (antoine-olivier), and #5739/#5630 (tugay), MIT-licensed. */
#define U2_ _Pragma("GCC unroll 2")
#define U4_ _Pragma("GCC unroll 4")
#define HOT static ATT((NIL, NCL, hot, aligned(64)))
#define Z4_ for (int z = 0; z < 4; ++z)
#define SF_ _mm_sfence
#define RS restrict
#define NIL noinline
#define CF const float
#define PD ptrdiff_t
#define UN unsigned
#define ATT __attribute__
#define NCL noclone
#define SAS _Static_assert
/* kl: fixed place of the code inside its page */
__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 3584,0xcc\n.text\n.p2align 12\n.skip 768,0xcc\n");
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <string.h>
/* classic blocked product: packed, 6 x 16 registers, no Strassen, no pairs; runs of 32 steps in float, their sums in double, so that equal terms do not round the same way 1000 times. Any M, N, K; last resort and fallback */
static ATT((noinline)) void kl_plain(CF *A,CF *B,float *C,int M,int N,int K){
enum {Q=2048,W=256};static float p[Q*W] ATT((aligned(64))),a[6*Q] ATT((aligned(64))),s[96] ATT((aligned(64)));double t[96];
if (M>0&&N>0) memset(C,0,(size_t)M*N*4);
for (int c=0;c<N;c+=W) for (int k=0;k<K;k+=Q){const int n=K-k<Q?K-k:Q,w=N-c<W?N-c:W;
for (int q=0;q<n;++q){CF *b=B+(size_t)(k+q)*N+c;for (int j=0;j<w;j+=16){float *o=p+j*Q+q*16;if (j+16<=w) memcpy(o,b+j,64);else for (int x=0;x<16;++x) o[x]=j+x<w?b[j+x]:0;}}
for (int i=0;i<M;i+=6){const int m=M-i<6?M-i:6;for (int r=0;r<6;++r) for (int q=0;q<n;++q) a[q*6+r]=r<m?A[(size_t)(i+r)*K+k+q]:0;
for (int j=0;j<w;j+=16){CF *b=p+j*Q,*e=a;memset(t,0,sizeof t);
for (int q=0;q<n;){const int z=q+32<n?q+32:n;
#define R6_ R_(0) R_(1) R_(2) R_(3) R_(4) R_(5)
#define R_(r) __m256 u##r=_mm256_setzero_ps(),v##r=u##r;
R6_
#undef R_
#define R_(r){const __m256 z=_mm256_broadcast_ss(e+r);u##r=_mm256_fmadd_ps(z,x,u##r);v##r=_mm256_fmadd_ps(z,y,v##r);}
for (;q<z;++q,b+=16,e+=6){const __m256 x=_mm256_load_ps(b),y=_mm256_load_ps(b+8);R6_}
#undef R_
#define R_(r) _mm256_store_ps(s+16*r, u##r);_mm256_store_ps(s+16*r+8, v##r);
R6_
for (int x=0;x<96;++x) t[x] += s[x];}
for (int r=0;r<m;++r){float *d=C+(size_t)(i+r)*N+c+j;for (int x=0;x<16&&j+x<w;++x) d[x]+=t[r*16+x];}}}}
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define H 128
#define LD2 1040
#define PAD_STRIDE 32
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
SAS(RT * sizeof(float) == 68352, "U3");
#define PBUF 68368
SAS(PBUF % 16 == 0 && 2*DN <= PBUF, "PBUF");
#define SAQ (H * H + 176)
SAS(SAQ % 16 == 0 && 3*SAQ + H*H + 32 <= PBUF, "SAQ");
#define LDN 2048
#define NI ATT((NIL))
#define PANEL 4240
SAS(PANEL >= 4128 && PANEL % 16 == 0 && 16 * PANEL <= PBUF, "PANEL");
#define BUF ATT((aligned(64)))
#define AI static inline ATT((always_inline))
#define NH static ATT((NIL, hot, aligned(64)))
#define VL _mm256_load_ps
#define VLU _mm256_loadu_ps
#define VS _mm256_store_ps
#define VSU _mm256_storeu_ps
#define VST _mm256_stream_ps
#define VA _mm256_add_ps
#define HALF _mm256_set1_ps(0.5f)
#define VD _mm256_sub_ps
#define VM _mm256_mul_ps
#define PF0(p) _mm_prefetch((const char *)(p), _MM_HINT_T0)
#define PF1(p) _mm_prefetch((const char *)(p), _MM_HINT_T1)
typedef __m256 V;
/* ---- recursive packed layout: every S/T operand lives in leaf format from the moment it is formed ---- */
#define NW 11
#define NB (NW + 32)
static union {
struct {
float xi_[H + 8] BUF;
float ne_[32] BUF;
float ny_[H / 32][32] BUF;
float as_[H * H + 64] BUF;
float x1[7][H + 16] BUF;
float x2[H+8] BUF, x4[H+8] BUF, x3[H+8] BUF, x7[H+8] BUF;
float u1[8][PBUF] BUF; /* partial results one level up */
float b[NB][PBUF] BUF;
float pad_[4096];
} s;
char _hp[20971520];
} AR ATT((aligned(2097152)));
SAS(sizeof AR.s <= sizeof AR._hp, "arena");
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
NH void first_panel_dual(float *out, float *panel, float *py, float *bias, CF *a) {
_Pragma("GCC unroll 1")
for (int h = 0; h < 32; h += 16) {
CF *ap = a, *xp = panel + 32 + 4 * h, *xs = panel + h;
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
NH void first_panel(float *out, CF *ap, float *dst, float *bias) {
float *d = dst + 32;
UN long gc = 8;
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
/* tcb_dna: the same tile, also fetching every other line of q into L2; the adjacent-line prefetcher may bring the rest */
/* tcb_dna: the four 2x32 tiles with a searched instruction order; arithmetic and its order per value are unchanged */
#define COMMA_ ,
#define W3 "%{vex3%} "
#define W4 "%{disp32%} "
/* tcb_dna: tile loops with fixed registers: b rax, a rdx, x rdi, c rsi, ne rcx, next panel r8 (step r11), second output or second fetch rbx,
 * tiles r9, turns r10; accumulators 8..15. The last of the 32 groups is merged with the change to the next tile. */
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
#define T4_(PAD,G,G0,Z,F_,Q) "movl $8,%%r10d\n\tjmp 1f\n\t.p2align 8\n\t.nops 128+" #PAD "\n\t1:\n\t" G0(-512,0) "2:\n\t" G(-512,0,0,8) G(0,8,512,16) G(512,16,1024,24)  "decl %%r10d\n\tjz 3f\n\t" G(1024,24,1536,128) "addq $128,%%rdx\n\taddq $2048,%%rax\n\tjmp 2b\n\t.p2align 4,0x90\n\t3:\n\t" Z(F_,1024,24) "addq $-14336,%%rax\n\taddq $128,%%rdx\n\t" EN_(8,Q)
#define EN_(n,Q) "addq $8,%%rdi\n\taddq $256,%%rsi\n\t" Q "leaq (%%r8,%%r11,2),%%r8\n\tmovl $" #n ",%%r10d\n\tdecl %%r9d\n\tjnz 1b\n\t"
#define TF_(NAME,INI,LOOP,QA,QV) static ATT((NIL, hot, aligned(256))) void NAME(CF *b, CF *ne, float *c, QA CF *next, int ldb, CF *a, CF *x, UN long ic) {  register CF *pf __asm__("r8") = next ? next : b; register UN long st __asm__("r11") = next ? (UN long)ldb * 4 : 0, n __asm__("r9") = ic, gc __asm__("r10"); CF *q = QV; b += 160;  __asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc) : "c"(ne), "r"(st) : CLOB16); }
#define PFZ "prefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\t"
#define F0_(o,w,b,r) S(w,b,r)
#define F1_(o,w,b,r) P(o,%%r12,r) S(w,b,r)
#define F2_(o,w,b,r) DD(r) P(o,%%r12,r) S(w,b,r)
#define F3_(o,w,b,r) S(w,b,r) P(o,%%r12,r) S(o,%%r13,r)
#define F4_(o,w,b,r) DD(r) P(o,%%r12,r) P(o,%%r13,r) S(w,b,r)
#define F5_(o,w,b,r) P(o,%%r12,r) P(o,%%r15,r) S(w,b,r)
#define F6_(o,w,b,r) DD(r) P(o,%%r12,r) P(o,%%r15,r) S(w,b,r)
#define F7_(o,w,b,r) S(w,b,r) P(o,%%r12,r) P(o,%%r15,r) S(o,%%r13,r)
#define F8_(o,w,b,r) DD(r) P(o,%%r12,r) P(o,%%r13,r) P(o,%%r15,r) S(w,b,r)
#define Q0_ "addq $512,%%rbx\n\t"
#define Q1_ "addq $256,%%r12\n\t" PFZ "nop\n\t"
#define Q2_ "addq $256,%%r12\n\taddq $256,%%r13\n\t" PFZ
#define Q3_ "addq $256,%%r12\n\taddq $256,%%r15\n\t" PFZ
#define Q4_ "addq $256,%%r12\n\taddq $256,%%r15\n\taddq $256,%%r13\n\t" PFZ "nop\n\t"
#define Q5_ "addq $256,%%rbx\n\t"
#define Q6_ "addq $256,%%rbx\n\taddq $256,%%r12\n\t" PFZ "nop\n\t"
#define Q7_ "addq $256,%%rbx\n\taddq $256,%%r12\n\taddq $256,%%r13\n\t" PFZ
#define Q8_ "addq $256,%%rbx\n\taddq $256,%%r12\n\taddq $256,%%r15\n\t" PFZ
#define Q9_ "addq $256,%%rbx\n\taddq $256,%%r12\n\taddq $256,%%r15\n\taddq $256,%%r13\n\t" PFZ "nop\n\t"
#define G0(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,1,6) A(5,3,7) M(7,6,8) A(4,0,4) L(X,64,6) W3 L(X,96,7) A(5,2,5) M(5,4,12) A(7,3,4) A(6,1,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,2,7) A(6,0,6) M(7,6,13)  L(X,-64,6) L(X,-32,7) M(6,4,10) M(6,5,14) M(7,5,15) M(7,4,11) L(X,-128,6) M(6,5,12) M(6,4,8) L(X,-96,6) M(6,5,13) M(6,4,9) L(X,288,4) L(X,256,5) A(5,0,6) A(4,3,7)  A(4,2,4) A(5,1,5) M(4,6,14) L(X,352,4) L(X,320,6) M(7,5,10) A(4,2,2) A(6,0,0) B(Y,36,5) L(X,128,7) A(6,1,1) A(4,3,3) M(2,0,15) M(3,1,11) L(X,160,2) B(Y,4,3) B(V,100,0)  B(V,68,1) L(X,192,4) M(7,3,8) M(7,5,12) M(2,3,9) M(2,5,13) M(4,3,10) M(4,5,14) B(V,96,2) L(X,224,4) M(4,5,15) M(4,3,11) B(V,64,3)
#define H0(X,Y) B(Y,100,0) B(Y,68,1) B(Y,96,2) B(Y,64,3)
#define Z0(F_,X,Y) L(X,0,4) L(X,32,5) W3 A(4,0,6) A(4,1,7) A(5,2,4) M(4,6,12) L(X,96,4) L(X,64,6) A(5,3,5) M(5,7,8) W3 A(4,3,5) W3 A(6,1,7) A(6,0,6) M(5,7,9) A(4,2,5) B(Y,32,7) M(5,6,13)  L(X,-64,4) L(X,-32,5) W4 B(Y,0,6) M(4,6,10) M(4,7,14) L(X,-128,4) M(5,6,11) M(4,7,12) M(5,7,15) W3 L(X,-96,5) M(5,6,9) M(4,6,8) M(5,7,13) L(X,256,4) A(4,1,6)  W3 L(X,288,5) A(4,0,7) A(5,3,4) M(4,6,10) L(X,320,4) L(X,352,6) A(5,2,5) M(5,7,14) A(4,0,5) W3 A(6,3,7) A(6,2,0) F(t0,320(%%rsi)) A(4,1,3) L(X,128,2) B(Y,36,6) M(7,3,11)  B(Y,4,1) L(X,160,4) M(2,6,12) L(X,192,3) F(t0,448(%%rsi)) Q(8,7) M(4,6,13) M(3,1,10) M(3,6,14) S(64,%%rsi,10) L(X,224,3) M(2,1,8) M(3,6,15) M(3,1,11) Q(12,2)  R(32,%%rcx,6) M(4,1,9) S(0,%%rsi,8) S(96,%%rsi,11) S(32,%%rsi,9) R(64,%%rcx,3) F(t0,384(%%rsi)) W3 R(96,%%rcx,1) W3 S(160,%%rsi,13) D(2,6,13) M(0,5,15) W3 S(192,%%rsi,14)  S(128,%%rsi,12) R(0,%%rcx,4) D(7,3,10) D(2,3,14) F(t0,256(%%rsi)) S(224,%%rsi,15) D(2,4,12) D(2,1,15) W3 D(7,1,11) D(7,4,8) W3 D(7,6,9)
#undef H
#define H t0
TF_(p128_store,IN_ INC_,T4_(16,G0,H0,Z0,,""),,0)
#undef H
#define G1(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,2,6) A(5,3,7) M(7,6,8) W3 A(4,0,4) A(5,1,5) M(5,4,12) L(X,64,4) L(X,96,5) W3 A(5,3,6) A(4,2,7) M(6,7,9) A(5,1,5) B(Y,0,6) B(Y,32,7) A(4,0,4)  M(5,4,13) L(X,-64,4) L(X,-32,5) M(4,6,10) M(4,7,14) M(5,6,11) M(5,7,15) L(X,-128,4) M(4,6,8) M(4,7,12) L(X,-96,4) M(4,6,9) M(4,7,13) L(X,256,4) L(X,288,5) A(5,1,6)  A(4,2,7) A(4,0,4) A(5,3,5) M(5,7,10) M(6,4,14) L(X,320,4) L(X,352,5) A(4,0,0) A(5,3,3) B(Y,36,6) L(X,128,7) A(5,1,1) A(4,2,2) M(1,0,15) M(3,2,11) L(X,160,1) B(Y,4,3)  B(V,100,0) L(X,224,4) M(7,3,8) M(7,6,12) M(1,6,13) M(1,3,9) L(X,192,5) M(5,3,10) B(V,96,1) B(V,68,2) M(5,6,14) M(4,3,11) M(4,6,15) B(V,64,3)
#define H1(X,Y) B(Y,100,0) B(Y,96,1) B(Y,68,2) B(Y,64,3)
#define Z1(F_,X,Y) L(X,0,4) L(X,32,5) W3 A(4,0,6) A(5,3,7) W3 A(4,2,4) A(5,1,5) M(5,6,12) W3 L(X,96,5) W3 L(X,64,6) M(7,4,8) A(5,3,4) A(6,2,7) M(4,7,9) B(Y,32,4) A(5,1,7) B(Y,0,5)  W3 A(6,0,6) M(7,6,13) L(X,-32,6) W3 L(X,-64,7) M(6,5,11) M(6,4,15) M(7,5,10) M(7,4,14) L(X,-128,6) W3 L(X,-96,7) M(6,4,12) M(6,5,8) M(7,4,13) L(X,256,6) M(7,5,9)  W3 L(X,288,4) W3 A(4,3,5) A(6,0,7) W3 A(6,2,6) M(5,6,10) W3 A(4,1,5) B(Y,4,6) W3 L(X,352,4) A(4,1,1) A(4,3,3) M(5,7,14) L(X,320,4) W3 L(X,128,5) M(5,6,8) W3 A(4,0,7)  B(Y,36,0) M(5,0,12) W3 L(X,160,5) M(5,6,9) W3 A(4,2,2) M(5,0,13) M(1,7,15) W3 L(X,224,4) W3 L(X,192,5) S(32,%%rsi,9) S(128,%%rsi,12) M(3,2,11) M(5,0,14) M(4,6,11)  F(t0,320(%%rsi)) F(t1,384(%%rbx)) W3 S(192,%%rsi,14) F(t1,128(%%rbx)) S(96,%%rsi,11) Q(8,1) F(t0,448(%%rsi)) Q(12,7) W3 S(0,%%rsi,8) M(4,0,15) R(0,%%rcx,2)  W3 S(224,%%rsi,15) R(96,%%rcx,3) D(7,2,12) F(t0,384(%%rsi)) M(5,6,10) R(32,%%rcx,0) S(160,%%rsi,13) S(64,%%rsi,10) F(t1,256(%%rbx)) W3 D(1,2,8) F(t0,256(%%rsi))  R(64,%%rcx,4) W3 D(7,3,15) F(t1,0(%%rbx)) W3 D(1,3,11) D(1,4,10) D(7,0,13) F(H,(%%r8)) W3 D(7,4,14) D(1,0,9) F(H,(%%r8,%%r11))
#undef H
#define H t0
TF_(p128_store_q,IN_ INC_,T4_(33,G1,H1,Z1,,Q0_),CF *qq COMMA_,qq)
#undef H
#define G2(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,1,6) A(5,3,7) M(7,6,8) A(4,2,4) A(5,0,5) L(X,64,6) L(X,96,7) M(5,4,12) A(7,3,4) A(6,1,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,0,7) A(6,2,6) M(7,6,13)  L(X,-64,6) L(X,-32,7) M(6,5,14) M(6,4,10) M(7,5,15) M(7,4,11) L(X,-128,6) L(X,-96,7) M(6,5,12) M(6,4,8) M(7,4,9) M(7,5,13) L(X,256,4) A(4,2,5) A(4,1,4) L(X,288,6)  W3 A(6,3,7) A(6,0,6) M(6,5,14) M(7,4,10) L(X,352,4) L(X,320,5) W3 A(4,0,0) A(5,2,2) B(Y,36,6) L(X,128,7) A(5,1,1) A(4,3,3) M(3,1,11) M(0,2,15) L(X,160,2) B(Y,4,3)  B(V,96,0) B(V,68,1) L(X,192,4) M(7,3,8) M(7,6,12) M(2,3,9) M(2,6,13) M(4,6,14) M(4,3,10) B(V,100,2) L(X,224,4) M(4,3,11) M(4,6,15) B(V,64,3)
#define H2(X,Y) B(Y,96,0) B(Y,68,1) B(Y,100,2) B(Y,64,3)
#undef H
#define H t1
#define Z5(F_,X,Y) L(X,0,4) L(X,32,5) A(4,1,6) A(5,3,7) M(7,6,8) W3 L(X,64,6) W3 L(X,96,7) W3 A(4,2,4) W3 A(5,0,5) M(5,4,12) A(7,3,4) A(6,1,5) A(6,2,6) M(4,5,9) B(Y,0,4) B(Y,32,5)  W3 A(7,0,7) M(7,6,13) L(X,-64,6) W3 L(X,-32,7) M(7,5,15) M(7,4,11) M(6,5,14) L(X,-128,7) M(6,4,10) W3 L(X,-96,6) M(7,5,12) M(6,4,9) M(6,5,13) L(X,256,5) W3 L(X,288,6)  M(7,4,8) A(6,0,4) A(5,2,7) A(6,3,6) M(4,7,14) L(X,320,4) W3 A(5,1,7) L(X,352,5) W3 A(4,2,2) A(5,3,3) M(6,7,10) W3 A(4,1,6) W3 A(5,0,7) W4 B(Y,4,1) W3 L(X,224,4)  L(X,160,0) W3 L(X,128,5) M(5,1,8) M(3,6,11) M(4,1,11) M(0,1,9) W4 B(Y,36,3) M(0,3,13) W3 L(X,192,6) M(7,2,15) P(32,%%rsi,9) M(6,1,10) F(H,(%%r8)) M(5,3,12) M(6,3,14)  P(64,%%rsi,10) P(0,%%rsi,8) F_(64,64,%%rsi,10) W3 P(192,%%rsi,14) P(224,%%rsi,15) P(160,%%rsi,13) P(128,%%rsi,12) P(96,%%rsi,11) F_(128,128,%%rsi,12) W3 F_(32,32,%%rsi,9)  F_(192,192,%%rsi,14) F(t0,384(%%rsi)) Q(8,0) R(32,%%rcx,2) Q(12,7) R(0,%%rcx,1) F_(0,0,%%rsi,8) F(t0,320(%%rsi)) F_(96,96,%%rsi,11) M(4,3,15) F_(160,160,%%rsi,13) F_(224,224,%%rsi,15)  F(t0,256(%%rsi)) W3 D(0,1,8) D(7,2,13) R(96,%%rcx,5) D(7,1,12) W3 D(0,2,9) W3 D(7,5,15) R(64,%%rcx,6) D(0,6,10) D(0,5,11) F(t0,448(%%rsi)) D(7,6,14) F(H,(%%r8,%%r11))
TF_(p128_addU0,IN_ INC_,T4_(13,G2,H2,Z5,F0_,""),,0)
/* kamenlevi: finishing tiles. r12: partial result of the same 512 product, r15: one level up, both laid out as the product. U: + partial; 4: 2 x + U3; 5: kept, + U3, to r13;
 * 3: 2 x + U2 + P5; b: + the partial result one level up. Adding partial results in the tiles comes from our 512 kernel. */
#define PX(d,o,p,r) "vaddps " d "+" #o "(" #p "),%%ymm" #r ",%%ymm" #r "\n\t"
#define DD(r) "vaddps %%ymm" #r ",%%ymm" #r ",%%ymm" #r "\n\t"
#define TG_(NAME,INI,LOOP,QA,QV) static ATT((NIL, hot, aligned(256))) void NAME(CF *b, CF *ne, float *c, QA CF *next, int ldb, CF *a, CF *x, UN long ic, CF *z, CF *rr, float *o) {  register CF *pf __asm__("r8") = next ? next : b; register UN long st __asm__("r11") = next ? (UN long)ldb * 4 : 0, n __asm__("r9") = ic, gc __asm__("r10"); CF *q = QV; b += 160;  register CF *z_ __asm__("r12") = z, *r_ __asm__("r15") = rr; register float *o_ __asm__("r13") = o;  __asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc), "+r"(z_), "+r"(r_), "+r"(o_) : "c"(ne), "r"(st) : CLOB16); }
TG_(p128_addU,IN_ INC_,T4_(13,G2,H2,Z5,F1_,Q1_),,0)
TG_(p128_add4a,IN_ INC_,T4_(13,G2,H2,Z5,F2_,Q1_),,0)
TG_(p128_add5a,IN_ INC_,T4_(13,G2,H2,Z5,F3_,Q2_),,0)
TG_(p128_add3a,IN_ INC_,T4_(13,G2,H2,Z5,F4_,Q2_),,0)
TG_(p128_add2b,IN_ INC_,T4_(13,G2,H2,Z5,F5_,Q3_),,0)
TG_(p128_add4b,IN_ INC_,T4_(13,G2,H2,Z5,F6_,Q3_),,0)
TG_(p128_add5b,IN_ INC_,T4_(13,G2,H2,Z5,F7_,Q4_),,0)
TG_(p128_add3b,IN_ INC_,T4_(13,G2,H2,Z5,F8_,Q4_),,0)
#undef H
#define G3(X,Y,U,V) W3 L(X,0,4) W3 L(X,32,5) A(4,1,6) W3 A(5,3,7) A(5,0,5) A(4,2,4) M(7,6,8) W3 L(X,64,6) L(X,96,7) M(5,4,12) A(7,3,4) W3 A(6,1,5) M(4,5,9) A(7,0,4) BL(Y,0,5) B(Y,32,7)  W3 A(6,2,6) M(4,6,13) L(X,-64,4) L(X,-32,6) M(4,5,10) M(4,7,14) M(6,7,15) M(6,5,11) L(X,-128,4) M(4,7,12) M(4,5,8) L(X,-96,4) M(4,5,9) M(4,7,13) W3 L(X,256,4) W3 A(4,1,5)  A(4,2,4) W3 L(X,288,6) A(6,0,7) W3 A(6,3,6) M(6,5,10) W3 L(X,320,5) L(X,352,6) W3 A(6,3,3) A(6,0,6) M(7,4,14) B(V,96,0) W3 L(X,128,4) A(5,2,2) A(5,1,1) M(6,2,15)  M(3,1,11) L(X,160,2) B(Y,4,3) B(V,68,1) L(X,192,5) B(Y,36,6) M(4,3,8) M(4,6,12) M(2,3,9) M(2,6,13) M(5,3,10) B(V,100,2) L(X,224,4) M(5,6,14) M(4,6,15) M(4,3,11) B(V,64,3)
#define H3(X,Y) B(Y,96,0) B(Y,68,1) B(Y,100,2) B(Y,64,3)
#undef H
#define H t1
#define Z6(F_,X,Y) L(X,0,4) W3 A(4,2,5) W3 A(4,1,6) W3 L(X,32,7) W3 A(7,0,4) W3 A(7,3,7) M(4,5,12) M(7,6,8) W3 L(X,96,4) W3 L(X,64,5) A(4,0,6) A(4,3,7) A(5,1,4) A(5,2,5) M(7,4,9) B(Y,0,4)  W4 B(Y,32,7) M(6,5,13) L(X,-64,5) W3 L(X,-32,6) M(6,7,15) M(6,4,11) L(X,-128,6) M(5,7,14) M(5,4,10) W3 L(X,-96,5) M(6,4,8) M(5,4,9) M(5,7,13) L(X,256,4) M(6,7,12)  L(X,288,5) W3 A(4,1,6) W3 A(4,2,7) A(5,0,4) M(4,7,14) L(X,320,4) L(X,352,7) W3 A(5,3,5) A(4,2,2) A(7,3,3) W3 A(4,1,1) A(7,0,4) B(Y,36,0) W3 L(X,128,7) M(5,6,10) M(4,2,15)  W3 R(68352,%%rbx,5) M(7,0,12) M(3,1,11) B(Y,4,6) W3 L(X,160,2) M(7,6,8) M(2,0,13) W3 L(X,224,4) P(0,%%rsi,8) M(2,6,9) M(4,0,15) L(X,192,1) W3 A(5,8,3) M(1,0,14)  S(68352,%%rsi,3) P(32,%%rsi,9) W3 R(68384,%%rbx,7) W3 P(0,%%rbx,8) W3 A(5,8,2) W3 F_(0,68352,%%rbx,2) R(68480,%%rbx,0) P(128,%%rsi,12) S(0,%%rbx,8) A(7,9,3) W3 P(32,%%rbx,9)  M(1,6,10) W3 S(32,%%rbx,9) W3 A(7,9,5) W3 F_(32,68384,%%rbx,5) A(0,12,2) M(4,6,11) P(128,%%rbx,12) W3 S(128,%%rbx,12) W3 S(68384,%%rsi,3) W3 A(0,12,1) P(160,%%rsi,13)  F_(128,68480,%%rbx,1) W3 R(68512,%%rbx,7) A(7,13,5) S(68480,%%rsi,2) R(68416,%%rbx,4) P(160,%%rbx,13) W3 A(7,13,6) F_(160,68512,%%rbx,6) W3 S(160,%%rbx,13) P(64,%%rsi,10) A(4,10,3)  P(64,%%rbx,10) W3 P(224,%%rsi,15) P(192,%%rsi,14) S(68512,%%rsi,5) A(4,10,0) R(68544,%%rbx,1) W3 P(96,%%rsi,11) A(1,14,2) S(68544,%%rsi,2) F_(64,68416,%%rbx,0)  W3 R(68448,%%rbx,7) A(7,11,6) W3 S(68416,%%rsi,3) W3 S(68448,%%rsi,6) R(68576,%%rbx,5) W4 Q(8,4) W4 Q(12,2) S(64,%%rbx,10) R(0,%%rcx,0) W3 P(96,%%rbx,11) P(192,%%rbx,14)  W3 A(1,14,3) A(5,15,6) S(192,%%rbx,14) W3 S(96,%%rbx,11) A(7,11,1) D(4,0,8) R(96,%%rcx,7) F_(192,68544,%%rbx,3) W3 S(68576,%%rsi,6) W3 R(32,%%rcx,3) F_(96,68448,%%rbx,1)  P(224,%%rbx,15) F(H,(%%r8,%%r11)) W3 A(5,15,6) R(64,%%rcx,1) F_(224,68576,%%rbx,6) D(2,1,14) D(4,3,9) D(4,7,11) W3 S(224,%%rbx,15) D(2,3,13) D(2,7,15) D(2,0,12) W3 D(4,1,10)  F(H,(%%r8))
TF_(p128_u3U0,IN_,T4_(20,G3,H3,Z6,F0_,Q5_),float *d COMMA_,d)
TG_(p128_u3U,IN_,T4_(20,G3,H3,Z6,F1_,Q6_),float *d COMMA_,d)
TG_(p128_u34a,IN_,T4_(20,G3,H3,Z6,F2_,Q6_),float *d COMMA_,d)
TG_(p128_u35a,IN_,T4_(20,G3,H3,Z6,F3_,Q7_),float *d COMMA_,d)
TG_(p128_u33a,IN_,T4_(20,G3,H3,Z6,F4_,Q7_),float *d COMMA_,d)
TG_(p128_u32b,IN_,T4_(20,G3,H3,Z6,F5_,Q8_),float *d COMMA_,d)
TG_(p128_u34b,IN_,T4_(20,G3,H3,Z6,F6_,Q8_),float *d COMMA_,d)
TG_(p128_u35b,IN_,T4_(20,G3,H3,Z6,F7_,Q9_),float *d COMMA_,d)
TG_(p128_u33b,IN_,T4_(20,G3,H3,Z6,F8_,Q9_),float *d COMMA_,d)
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
NH void sa_s312(float *RS a, float *RS b, CF *RS c) {
float *as = A_str2, *x7 = POOL.x7, *x3 = POOL.x3, *xp = xi, *x4 = POOL.x4;
UN long rc = 64, kc = 0;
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
NH void sa_tail(CF *RS a12) {
float *as = A_str2, *x2 = POOL.x2, *xp = xi;
UN long rc = 64;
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
static ATT((NIL, hot, aligned(256), optimize("O2"))) void packed_t23(
float *x, float *y, float *p, float *bias, CF *left, float *out) {
for (long half = 0; half < 2; ++half) {
long i = 256, j = 192 * half + 256;
CF *a = left;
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
/* the first two rows of a quarter are finished by first_panel_dual, not by a tile loop; l, f: the kind */
AI void two_rows(float *c, CF *z, CF *r, float *o, const char l, const char f) {
for (int k = 0; k < 64; k += 8) { V v = VL(c + k); if (l == '5') VS(c + k, v); if (l == '3' || l == '4') v = VA(v, v);
v = VA(v, VL(z + k)); if (l == '3') v = VA(v, VL(o + k)); if (f == 'b') v = VA(v, VL(r + k)); VS((l == '5' ? o : c) + k, v); }
}
#define X0(a)
#define X1(a) ,Z+(a),R+(a),O+(a)
/* fetches a quarter of A for mid_a */
static CF *RAH;
/* kamenlevi: guard for every finite input; the error decides. The rounding error of paired products and Strassen sums follows (R + S) / (a b): R, S the largest correction sums (rows of A, columns of B, all leaves),
 * a, b the largest |entries|: about 1030 for uniform numbers in [-1, 1]; up to 1500 C stands. Before the first product: a and b over a factor 2 apart, a row of A or column of B under 1/3 of the whole, or a sample that
 * promises large sums: kl_even. For this the packing passes note 32 entries of every row and column, and the squares of sums that hold every entry: one entry far above the rest stands out there. Only if that looks odd are
 * all entries read again, and these exact maxima decide */
#define ABS_(v) _mm256_and_si256(_mm256_castps_si256(v),_mm256_set1_epi32(0x7fffffff))
#define MAX_ _mm256_max_epi32
static __m256i KX[2];static V g_s[2][2];static UN g_r[LDN] BUF,g_c[LDN] BUF;static float g_m;static int g_x;/* g_x: g_r, g_c are exact */
AI void KM(int w,CF *x,int n){__m256i m=KX[w];for (int k=0;k<n;k+=8) m=MAX_(m,ABS_(VL(x+k)));KX[w]=m;}
AI void g_put(int w,V q){g_s[w][0]=_mm256_max_ps(g_s[w][0],q);g_s[w][1]=VA(g_s[w][1],q);}
static UN g_top(__m256i v){UN t[8],m=0;_mm256_storeu_si256((__m256i *)t,v);for (int i=0;i<8;++i) m=t[i]>m?t[i]:m;return m;} /* bits: infinities and NaN count as largest */
AI float g_f(UN u){float f;memcpy(&f,&u,4);return f;}
static int g_flat(const V *s){const UN m=g_top(ABS_(s[0])),t=g_top(ABS_(s[1]));return t<255u<<23&&g_f(m)*800<=g_f(t);}
static NI void g_scan(CF *A,CF *B){g_x=1;memset(g_c,0,sizeof g_c);for (int i=0;i<LDN;++i){UN m=0,t[LDN];memcpy(t,A+(size_t)i*LDN,sizeof t);for (int j=0;j<LDN;++j){UN u=t[j]&0x7fffffff;m=u>m?u:m;} g_r[i]=m;
memcpy(t,B+(size_t)i*LDN,sizeof t);for (int j=0;j<LDN;++j){UN u=t[j]&0x7fffffff;g_c[j]=u>g_c[j]?u:g_c[j];}}}
static int g_look(CF *X,const UN *g,float *o){UN h=0,l=-1;float s=0,q=0;for (int i=0;i<LDN;++i){h=g[i]>h?g[i]:h;l=g[i]<l?g[i]:l;}
for (int i=0;i<256;++i){float x=X[(size_t)i*(LDN/256)*LDN+i*37 % LDN];s+=x/256;q+=x*x/256;}
o[0]=g_f(h);o[1]=s*s;o[2]=q-s*s;return h-l<=(g_x?3u<<22:5u<<22)&&h<180u<<23&&l>87u<<23;}
static int g_even(CF *A,CF *B){float a[3],b[3];const int k=g_look(A,g_r,a)&g_look(B,g_c,b);g_m=a[0]*b[0];return k&&a[0]<=1.3f*b[0]&&b[0]<=1.3f*a[0]&&8192*a[1]+1545*(a[2]+b[2])<=1300*g_m;}
static NI int g_before(CF *A,CF *B){g_x=0;if (g_flat(g_s[0])&&g_flat(g_s[1])&&g_even(A,B)) return 1;g_scan(A,B);return g_even(A,B);}
static NI int g_after(CF *A,CF *B){const UN a=g_top(KX[0]),b=g_top(KX[1]);if (a>=250u<<23||b>=250u<<23){if (!g_x) g_scan(A,B);return 0;} const float s=g_f(a)+g_f(b);if (s<=1500*g_m) return 1;if (g_x) return 0;g_scan(A,B);g_even(A,B);return s<=1500*g_m;}
#define LEAF(K,X) static ATT((NIL, NCL, hot, aligned(256), optimize("O2"))) void packed256_##K(  float *A, float *B, float *C, CF *next_b, int next_lb, CF *p1xi, CF *Z, CF *R, float *O) {  float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;  float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;  float *c12=C+RT, *c21=C+DN, *c22=c21+RT;  for (int k=3; k>=0; --k) {  float *p=B+k*PANEL;  first_panel(C+CP(k),a11,p,p+4096); KM(1,p+4096,32);  p128_store_q(p,p+4096,C+CP(k)+2*PAD_STRIDE,a21+(3-k)*63*128,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63);  }  sa_s312(a11,a21,a22); KM(0,p1xi,H); KM(0,xi,H); KM(0,POOL.x3,H); KM(0,POOL.x7,H); KM(0,POOL.x4,H);  for (int k=3; k>=0; --k) {  float *t=b12+k*PANEL;  first_panel(c22+CP(k),a11,t,ny[k]); KM(1,ny[k],32);  p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a11+2*H,POOL.x3+2,63);  }  for (int k=0; k<4; ++k) {  packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k)); KM(1,b22+k*PANEL+4096,32); KM(1,ny[k],32); KM(1,ne_buf,32);  p128_store_q(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,RAH+k*8064,k<3?b22+(k+1)*PANEL:A_str2,32,a21+2*H,POOL.x7+2,63);  }  for (int k=3; k>=0; --k)  p128_u3##K(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:b22,32,A_str2,xi,64 X(DN+RT+CP(k)));  sa_tail(a12); KM(0,xi,H); KM(0,POOL.x2,H);  for (int k=0; k<4; ++k) {  float *p=b22+k*PANEL;  p128_add##K(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,A_str2,xi,64 X(RT+CP(k)));  }  for (int k=0; k<4; ++k) {  float *p=b21+k*PANEL;  first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); KM(1,ny[k],32); KM(1,p+4096,32);  if (#K[1] != '0') two_rows(C+CP(k),Z+CP(k),R+CP(k),O+CP(k),#K[0],#K[1]); p128_add##K(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:a22,32,a12+2*H,POOL.x2+2,63 X(CP(k)+64));  }  for (int k=3; k>=0; --k)  p128_add##K(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64 X(DN+CP(k)));  }
LEAF(U0,X0)
LEAF(U,X1)
LEAF(4a,X1)
LEAF(5a,X1)
LEAF(3a,X1)
LEAF(2b,X1)
LEAF(4b,X1)
LEAF(5b,X1)
LEAF(3b,X1)
static union { float f[8][16][PBUF]; char _hp[35651584]; } TOP2 ATT((aligned(2097152)));
/* tcb_dna: Zen finds an L1 way by a hash of address bits 12..19 and 20..27. Lines of one set with the same hash evict each other.
 * PO/PS: which buffer sits where in the free list, optimised offline for the 343 products, one row per address of AR modulo 16 MB. */
static const char PS[8][44] = {"G;UX2H4IA@E:5DO1TJ?N0<WQ>Y=RFBK86LP9SVMCZ73","IOPG3SW2XUEJ>ND5Z@VQB07HT9M:L<8YA=C;164FK?R","9=UD21;>P0645G3QVRO:KES<XAJIFBM8CN@LWY7ZH?T","LKYD8SGIQH6AP0M?NC32;5V7F4U>Z:RE=T1JO9<WX@B","5;J?VK7O>@EF9LYH64=:0D38N1BZR<IWSAQT2PCUMGX","9U78;31>B=KAFP0@5XOGJ4Y<RL:2VZTHWSM6NDE?IQC","V7X@UB0MT:1EGK;?D=J<C4>SIL9RWOY862Q3APZ5NHF","FOM<3N1AE64LJ2:;HSB@9?IKY8U07RG5=DXPTZWQCV>"}; /* place + 48 */
static float *FL[NB + 64];
static int FN;
AI float *get(void){return FL[--FN];}
static int FL_=NB;/* buffers below this one go back to the list */
AI void put(float *p){if ((size_t)(p-AR.s.b[0])<(size_t)FL_*PBUF) FL[FN++]=p;}
static float *OA[7],*OB[7],*OP[7];
AI int ia(int i,int j){return ((i>>7)*2+((j>>7)&1))*SAQ+(i&126)*H+((j&64)?0:16)+4*(j&63);}
AI int blk(int i,int j,int nb){return nb == 2?(i>>8)*2+(j>>8):((i>>9)*2+(j>>9))*4+((i>>8)&1)*2+((j>>8)&1);}
AI void wr(float *p,V v,const int nt){if (nt) VST(p,v);else VS(p,v);}
AI void sum4(V a,V b,V c,V d,V *r,const int bs,const int lvl1){
const V half=HALF;
if (!bs){r[0]=VA(c,d);r[1]=VD(r[0],a);r[2]=VD(a,c);r[3]=VM(VD(b,r[1]),half);}
else {r[0]=VD(b,a);r[1]=VD(d,r[0]);r[2]=VD(d,b);r[3]=lvl1?VM(VD(r[1],c),half):VM(VD(c,r[1]),half);}
}
#define PFS 2
#undef PFS
#define PFS 1
#define W4(o,r) do {wr(d0+(o),(r)[0],nt);wr(d1+(o),(r)[1],nt);wr(d2+(o),(r)[2],nt);wr(d3+(o),(r)[3],nt);} while (0)
#define FN2 static ATT((NIL,NCL,hot,aligned(64),optimize("O3")))
/* level 2 B sums: read the source one row at a time in address order and scatter into the packed blocks */
#define PF4x(p) do {CF *p_=(p);PF1(p_);PF1(p_+512);PF1(p_+512*2048);PF1(p_+512*2048+512);} while (0)
#define S4x(p,r) do {V a_=VLU(p),b_=VLU((p)+512),c_=VLU((p)+512*2048),d_=VLU((p)+512*2048+512);(r)[0]=VD(b_,a_);(r)[1]=VD(d_,(r)[0]);(r)[2]=VD(d_,b_);(r)[3]=VM(VD(c_,(r)[1]),HALF);(r)[4]=a_;(r)[5]=c_;(r)[6]=d_;} while (0)
#define PUTL(o,x,y) do {float *const O_[7]={d0,d1,d2,d3,g1,g2,g3};_Pragma("GCC unroll 7") for (int z_=0;z_<7;++z_){VST(O_[z_]+(o),(x)[z_]);VST(O_[z_]+(o)+8,(y)[z_]);}} while (0)
#undef PFS
#define PFS 2
/* tcb_dna: level 1 B sums, two whole rows at a time in column order; sv keeps the left 128 columns for the difference.
 * KEEP fixes the order of the additions to the one #24440's build uses, so that the sums match it bit for bit. */
AI V KEEP(V v){__asm__("":"+x"(v));return v;}
AI void bpair(CF *RS x,float *const *d,const int m,const int rt,const int lo,V (*sv)[16][5]){
const V half=HALF;
const PD s=2048,h=1024,qd=h*s;
V q_=_mm256_setzero_ps();
_Pragma("GCC unroll 1") for (int c=0;c<H;c+=16){
const int k=(c>>5)*PANEL+(lo?c&31:32+(c&16)*4);
U2_ for (int u=0;u<2;++u){V y[2][4];
U2_ for (int e=0;e<2;++e){const int g=lo?u:e,t=lo?e:u;
CF *p=x+c+g*s+8*t;
V r[4],*z=sv[g][(c>>3)+t],v0=VLU(p),v1=VLU(p+h),v2=VLU(p+qd),v3=VLU(p+qd+h);
r[0]=KEEP(VD(v1,v0));r[2]=KEEP(VD(v3,v1));
r[1]=rt?KEEP(VD(KEEP(VA(v3,v0)),v1)):KEEP(VD(v3,r[0]));
r[3]=VM(KEEP(VD(r[1],v2)),half);q_=_mm256_fmadd_ps(r[3],r[3],q_);
if (m == 1){z[0]=r[0];z[1]=r[1];z[2]=v1;z[3]=KEEP(r[3]);z[4]=v3;}
if (m == 2){r[0]=VD(r[0],z[0]);r[1]=VD(r[1],z[1]);r[2]=VA(KEEP(VD(r[2],z[4])),z[2]);r[3]=VD(KEEP(r[3]),z[3]);}
U4_ for (int q=0;q<4;++q) y[e][q]=r[q];}
U4_ for (int q=0;q<4;++q){VST(d[q]+k+u*(lo?64:16),y[0][q]);VST(d[q]+k+u*(lo?64:16)+8,y[1][q]);}
}
}
g_put(1,q_);
}
#define EACH_A(o) for (int m_=0;m_<4;++m_) for (int o=m_*SAQ,e_=o+H*H;o<e_;o+=16)
#define EACH_B(o) for (int m_=0;m_<16;++m_) for (int o=m_*PANEL,e_=o+H*32;o<e_;o+=16)
#define EACH_P(o) for (int m_=0;m_<16;++m_) for (int o=CP(m_),e_=o+H*32;o<e_;o+=16)
/* packed -> packed sums; first sum replaces the quadrant that is not used raw */
FN2 void sums_a_pk(CF *RS a,CF *RS b,CF *RS c,CF *RS d,float *RS s1,float *RS s2,float *RS s3,float *RS s4){
EACH_A(o){V r[2][4];U2_ for (int g=0;g<2;++g) sum4(VL(a+o+8*g),VL(b+o+8*g),VL(c+o+8*g),VL(d+o+8*g),r[g],0,0);
VST(s1+o,r[0][0]);VST(s1+o+8,r[1][0]);VST(s2+o,r[0][1]);VST(s2+o+8,r[1][1]);VST(s3+o,r[0][2]);VST(s3+o+8,r[1][2]);VST(s4+o,r[0][3]);VST(s4+o+8,r[1][3]);}
}
FN2 void sums_b_pk(CF *RS a,CF *RS b,CF *RS c,CF *RS d,float *RS t1,float *RS t2,float *RS t3,float *RS t4){
EACH_B(o){V r[2][4];U2_ for (int g=0;g<2;++g) sum4(VL(a+o+8*g),VL(b+o+8*g),VL(c+o+8*g),VL(d+o+8*g),r[g],1,0);
VST(t1+o,r[0][0]);VST(t1+o+8,r[1][0]);VST(t2+o,r[0][1]);VST(t2+o+8,r[1][1]);VST(t3+o,r[0][2]);VST(t3+o+8,r[1][2]);VST(t4+o,r[0][3]);VST(t4+o+8,r[1][3]);}
}
/* products by role: P5 = OP[0], P6 = OP[1], P7 = OP[2], P3 = OP[3], P4 = OP[4], P1 = OP[5], P2 = OP[6] */
#define PV(n) VL(P##n+k)
#define QVALS V p1=PV(1),u2=VA(p1,PV(6)),p5=PV(5),u3=VA(u2,PV(7)),p3=PV(3),p4=PV(4); p3=VA(p3,p3);p4=VA(p4,p4);V q11=VA(p1,PV(2)),q12=VA(VA(u2,p5),p3),q21=VA(u3,p4),q22=VA(u3,p5);
#define PDECL float *RS P5=OP[0],*RS P6=OP[1],*RS P7=OP[2],*RS P3=OP[3],*RS P4=OP[4],*RS P1=OP[5],*RS P2=OP[6];
/* kamenlevi: fu: finish the last 512 product in the same loop; new sums go into the lines of its P1, P5, P6 */
#define KEEP4(kp) for (int k=(kp),e_=k+32;k<e_;k+=8){QVALS VS(P2+k,q11);VS(P3+k,q12);VS(P4+k,q21);VS(P7+k,q22);}
#define FUDECL float *P1=o3,*P5=o2,*P6=o1,*RS P2=OP[6],*RS P3=OP[3],*RS P4=OP[4],*RS P7=OP[2];
/* A operands of one 512 product: OA = {c+d, c+d-a, a-c, (b-v)/2, d, a, b} */
#define PW(p) __builtin_prefetch(p,1);
#define PN3(d) PW(o1+o+d) PW(o2+o+d) PW(o3+o+d)
#define PN4(d) PW(o0+o+d) PW(o4+o+d) PW(o5+o+d) PW(o6+o+d)
AI void op_a(const int inpl,const int mode,float *const *q,float *const *y,const int fu,float **R){
const V half=HALF,z=_mm256_setzero_ps();
float *RS a=q[0],*RS b=q[1],*RS c=q[2],*RS d=q[3];
CF *RS a_=y[0],*RS b_=y[1],*RS c_=y[2],*RS d_=y[3];
float *RS o1=fu?OP[1]:get(),*RS o2=fu?OP[0]:get(),*RS o3=fu?OP[5]:get();FUDECL
float *RS o0=inpl?c:get(),*RS o4=inpl?d:get(),*RS o5=inpl?a:get(),*RS o6=inpl?b:get();
for (int m=0;m<4;++m) for (int r=0;r<H;r+=2){
V e0=z,e1=z,e2=z,e3=z,e4=z,e5=z,e6=z;
for (int o=m*SAQ+r*H,f=o+2*H;o<f;o+=32){
V p[7];if (!fu){PN3(128)} if (!inpl){PN4(128)} if (!fu){PN3(16+128)} if (!inpl){PN4(16+128)}
if (fu) U4_ KEEP4(CP(m*4+(r>>5))+(r&31)*H+(o-m*SAQ-r*H))
U4_
for (int k=o;k<o+32;k+=8){
#define G_(u) (mode == 0?VL(u+k):mode == 1?VA(VL(u+k),VL(u##_+k)):VD(VL(u+k),VL(u##_+k)))
V va=G_(a),vb=G_(b),vc=G_(c),vd=G_(d);
V u=VA(vc,vd),v=VD(u,va),s=VD(va,vc),t=VM(VD(vb,v),half);
VS(o0+k,u);VS(o1+k,v);VS(o2+k,s);VS(o3+k,t);
if (!inpl){VS(o4+k,vd);VS(o5+k,va);VS(o6+k,vb);}
if (m == 0){
if (k == o+16){p[0]=u;p[1]=v;p[2]=s;p[3]=t;p[4]=vd;p[5]=va;p[6]=vb;}
if (k == o+24){
e0=sa_dot(p[0],u,e0);e1=sa_dot(p[1],v,e1);e2=sa_dot(p[2],s,e2);e3=sa_dot(p[3],t,e3);
e4=sa_dot(p[4],vd,e4);e5=sa_dot(p[5],va,e5);e6=sa_dot(p[6],vb,e6);
}
}
}
}
if (m == 0){
sa_twins(POOL.x1[0]+r,POOL.x1[1]+r,e0,e1);sa_twins(POOL.x1[2]+r,POOL.x1[3]+r,e2,e3);
sa_twins(POOL.x1[4]+r,POOL.x1[5]+r,e4,e5);sa_finish(POOL.x1[6]+r,e6,z);
}
}
if (fu){R[0]=P2;R[1]=P3;R[2]=P4;R[3]=P7;}
OA[0]=o0;OA[1]=o1;OA[2]=o2;OA[3]=o3;OA[4]=o4;OA[5]=o5;OA[6]=o6;
}
/* B operands: OB = {b-a, d-t1, d-b, (c-t2)/2, a, c, d} */
AI void op_b(const int inpl,const int mode,float *const *q,float *const *y,const int fu,float **R){
const V half=HALF;
float *RS a=q[0],*RS b=q[1],*RS c=q[2],*RS d=q[3];
CF *RS a_=y[0],*RS b_=y[1],*RS c_=y[2],*RS d_=y[3];
float *RS o1=fu?OP[1]:get(),*RS o2=fu?OP[0]:get(),*RS o3=fu?OP[5]:get();FUDECL
float *RS o0=inpl?b:get(),*RS o4=inpl?a:get(),*RS o5=inpl?c:get(),*RS o6=inpl?d:get();
EACH_B(o){if (fu){if (!(o-m_*PANEL&31)) U4_ KEEP4(CP(m_)+o-m_*PANEL)} else {PN3(128)} if (!inpl){PN4(128)} U2_ for (int k=o;k<o+16;k+=8){
V va=G_(a),vb=G_(b),vc=G_(c),vd=G_(d);
V t1=VD(vb,va),t2=VD(vd,t1);
VS(o0+k,t1);VS(o1+k,t2);VS(o2+k,VD(vd,vb));VS(o3+k,VM(VD(vc,t2),half));
if (!inpl){VS(o4+k,va);VS(o5+k,vc);VS(o6+k,vd);}
}}
if (fu){R[0]=P2;R[1]=P3;R[2]=P4;R[3]=P7;}
OB[0]=o0;OB[1]=o1;OB[2]=o2;OB[3]=o3;OB[4]=o4;OB[5]=o5;OB[6]=o6;
}
FN2 void opb_in(float *const *q){op_b(1,0,q,q,0,0);}
FN2 void opb_cp(float *const *q){op_b(0,0,q,q,0,0);}
FN2 void opa_add(float *const *q,float *const *y){op_a(0,1,q,y,0,0);}
FN2 void opb_add(float *const *q,float *const *y){op_b(0,1,q,y,0,0);}
FN2 void opb_sub(float *const *q,float *const *y){op_b(0,2,q,y,0,0);}
FN2 void keep_a_in(float **R,float *const *q){op_a(1,0,q,q,1,R);}
FN2 void keep_a_cp(float **R,float *const *q){op_a(0,0,q,q,1,R);}
FN2 void keep_a_add(float **R,float *const *q,float *const *y){op_a(0,1,q,y,1,R);}
FN2 void keep_a_sub(float **R,float *const *q,float *const *y){op_a(0,2,q,y,1,R);}
HOT void leaves(void){
static const signed char ka[7]={4,3,6,0,1,5,2},kb[7]={3,6,5,0,1,4,2};
RAH=OA[4];
for (int n=0;n<7;++n){
float *a=OA[ka[n]],*b=OB[kb[n]],*p=get();
packed256_U0(a,b,p,n<6?OB[kb[n+1]]+3*PANEL:NULL,32,POOL.x1[ka[n]],0,0,0);
OP[ka[n]]=p;put(b);put(a);
}
}
/* finish a 512 product in place; R receives its four packed quadrants */
FN2 void cmb_keep(float **R){
PDECL
EACH_P(o) U2_ for (int k=o;k<o+16;k+=8){QVALS VS(P2+k,q11);VS(P3+k,q12);VS(P4+k,q21);VS(P7+k,q22);}
R[0]=P2;R[1]=P3;R[2]=P4;R[3]=P7;put(P1);put(P5);put(P6);
}
AI void outc(float *c,V v,const int mode){
if (mode == 0) VSU(c,v);
else if (mode == 1) VST(c,VA(v,VLU(c+1024)));
else if (mode == 2) VST(c,v);
else VSU(c,VA(v,VLU(c+1024)));
}
FN2 void xdot(CF *RS a,float *RS x){const V z=_mm256_setzero_ps();
for (int r=0;r<H;r+=4){V e=z,f=z;U4_ for (int o=r*H;o<r*H+2*H;o+=32){e=sa_dot(VL(a+o+16),VL(a+o+24),e);f=sa_dot(VL(a+o+2*H+16),VL(a+o+2*H+24),f);}
sa_finish(x+r,e,z);sa_finish(x+r+2,f,z);}
}
#define FOR4(i) U4_ for (int i=0;i<4;++i)
#define FOR3(i) _Pragma("GCC unroll 3") for (int i=0;i<3;++i)
#define SBQ (4*PANEL)
/* undo what a leaf did to its operand: A: parts 0 2 3 (part 1 is untouched), B: all four */
AI void inv_a(CF *u,V *x){V f=VL(u+3*SAQ),t=VD(VL(u),f);x[2]=f;x[1]=t;x[0]=VA(VL(u+2*SAQ),t);}
AI void inv_b(CF *u,V *x){V c=VL(u+2*SBQ),d=VL(u+3*SBQ),t=VD(c,VL(u+SBQ));x[2]=c;x[3]=d;x[1]=VD(d,t);x[0]=VD(t,VL(u));}
static const int O3[3]={0,2*SAQ,3*SAQ};
/* new operands: c = S1, e = S2, a = S3, b = S4;  b = T1, e = T2, a = T3, c = T4 */
#define PUTA(a,b,c,e,va,vb,vc,vd){V A_=va,C_=vc,u_=VA(C_,vd),w_=VD(u_,A_);VS(c,u_);VS(e,w_);VS(a,VD(A_,C_));VS(b,VM(VD(vb,w_),half));}
#define PUTB(a,b,c,e,va,vb,vc,vd){V B_=vb,D_=vd,u_=VD(B_,va),w_=VD(D_,u_);VS(b,u_);VS(e,w_);VS(a,VD(D_,B_));VS(c,VM(VD(vc,w_),half));}
/* the pass after P1 P2 of a 512 product, with the row corrections */
FN2 void mid_a(float *RS a,float *RS b,float *RS c,CF *RS d,float *RS e){const V z=_mm256_setzero_ps(),half=HALF;
for (int r=0;r<H;r+=2){V s[5]={z,z,z,z,z};
for (int o=r*H;o<r*H+2*H;o+=32){
FOR3(i){const int f=O3[i]+o+128;PF0(c+f);PF0(c+f+16);PF0(d+f);PF0(d+f+16);}
U4_ for (int k=o;k<o+32;k+=8){V x[3],y[3];inv_a(a+k,x);inv_a(b+k,y);FOR3(i){const int f=O3[i]+k;PUTA(a+f,b+f,c+f,e+f,x[i],y[i],VL(c+f),VL(d+f))}}
#define DOT_(i,u) s[i]=sa_dot(VL(u+o+16),VL(u+o+24),s[i]);
DOT_(0,c) DOT_(1,e) DOT_(2,a) DOT_(3,b) DOT_(4,d)}
sa_twins(POOL.x1[0]+r,POOL.x1[1]+r,s[0],s[1]);sa_twins(POOL.x1[2]+r,POOL.x1[3]+r,s[2],s[3]);sa_finish(POOL.x1[4]+r,s[4],z);}
for (int f=SAQ;f<SAQ+H*H;f+=8) PUTA(a+f,b+f,c+f,e+f,VL(a+f),VL(b+f),VL(c+f),VL(d+f))
}
FN2 void mid_b(float *RS a,float *RS b,float *RS c,CF *RS d,float *RS e){const V half=HALF;
for (int m=0;m<SBQ;m+=PANEL) for (int o=m;o<m+H*32;o+=16){FOR4(i){const int f=i*SBQ+o+128;PF0(b+f);PF0(d+f);}
U2_ for (int k=o;k<o+16;k+=8){V x[4],y[4];inv_b(a+k,x);inv_b(c+k,y);FOR4(i){const int f=i*SBQ+k;PUTB(a+f,b+f,c+f,e+f,x[i],VL(b+f),y[i],VL(d+f))}}}
}
/* a finished 256 x 256 quarter q (dbl: its double) + r (+ t) leaves for C by rows, two at a time (each strip is read 2 x 2 lines in a row), while it is still in L2 */
AI void out_(CF *RS q,CF *RS r,CF *RS t,float *RS C,const PD sc,const int dbl,const int two,const int mode){
float w[2][256] BUF;
for (int i=0;i<256;i+=2){const int rb=(i>>7)*DN+(i&127)*32;
if ((mode == 1||mode == 3)&&i<252) for (int g=0;g<2;++g){CF *c=C+(size_t)(i+2+g)*sc+1024;for (int l=0;l<256;l+=16) PF1(c+l);}
for (int s=0;s<8;++s){const int k=rb+CP(s);U4_ for (int u=64;u<128;u+=16){PF0(q+k+u);PF0(r+k+u);if (two) PF0(t+k+u);}
_Pragma("GCC unroll 8") for (int x=0;x<64;x+=8){V a=VL(q+k+x);if (dbl) a=VA(a,a);a=VA(a,VL(r+k+x));if (two) a=VA(a,VL(t+k+x));VS(w[x>>5]+s*32+(x&31),a);}}
for (int g=0;g<2;++g) for (int x=0;x<256;x+=8) outc(C+(size_t)(i+g)*sc+x,VL(w[g]+x),mode);
}
}
#define OUTK(m)  FN2 void out1_##m(CF *q,CF *r,CF *t,float *C,PD sc){out_(q,r,t,C,sc,0,0,m);}  FN2 void out2_##m(CF *q,CF *r,CF *t,float *C,PD sc){out_(q,r,t,C,sc,1,0,m);}  FN2 void out3_##m(CF *q,CF *r,CF *t,float *C,PD sc){out_(q,r,t,C,sc,1,1,m);}
OUTK(0) OUTK(1) OUTK(2) OUTK(3)
#define BYMODE(f,...) do {if (mode == 0) f##_0(__VA_ARGS__);else if (mode == 1) f##_1(__VA_ARGS__);else if (mode == 2) f##_2(__VA_ARGS__);else f##_3(__VA_ARGS__);} while (0)
/* one 512 product. D: target, four buffers in a row, or 0: the quarters go to C at O, + RO (+ RP); dbl: twice the product. R: partial result one level up, added by the tiles */
#define LV(K,ia,ib,w,z,nb,q,o) packed256_##K(OA[ia],OB[ib],w,nb,32,POOL.x1[ia],z,R+(q)*PBUF,o);
#define OUT(b,q) if (O){float *c=O+((q)>>1)*256*sc+((q)&1)*256;CF *r_=RO+(q)*PBUF,*t_=RP+(q)*PBUF;if (RP) BYMODE(out3,b,r_,t_,c,sc);else if (dbl) BYMODE(out2,b,r_,t_,c,sc);else BYMODE(out1,b,r_,t_,c,sc);}
#define TW(q) (D?D+(q)*PBUF:get())
#define RUN(F,K2) HOT void leaves_##F(float *a,float *b,CF *R,float *D,CF *RO,CF *RP,int dbl,float *O,PD sc,int mode){float *t,*p1,*p5,*u2,*u3,*ea,*eb;OA[5]=OA[2]=a;OA[6]=OA[3]=a+PBUF;OA[0]=a+2*PBUF;OA[4]=a+3*PBUF;OB[4]=OB[2]=b;OB[0]=b+PBUF;OB[5]=OB[3]=b+2*PBUF;OB[6]=b+3*PBUF;RAH=a+2*PBUF;xdot(OA[5],POOL.x1[5]); p1=get();LV(U0,5,4,p1,0,OB[5]+3*PANEL,0,0)  OB[1]=eb=get();OA[1]=ea=get();xdot(OA[6],POOL.x1[6]);t=TW(0);LV(K2,6,5,t,p1,eb+3*PANEL,0,0) OUT(t,0) put(t); mid_a(a,a+PBUF,a+2*PBUF,a+3*PBUF,ea);mid_b(b,b+PBUF,b+2*PBUF,b+3*PBUF,eb);u2=get();LV(U,1,1,u2,p1,OB[2]+3*PANEL,0,0) put(p1);put(eb);put(ea); u3=get();LV(U,2,2,u3,u2,OB[3]+3*PANEL,0,0)  t=TW(2);LV(4##F,4,3,t,u3,OB[0]+3*PANEL,2,0) OUT(t,2) put(t); p5=get();t=TW(3);LV(5##F,0,0,p5,u3,OB[6]+3*PANEL,3,t) OUT(t,3) put(u3);put(t); t=TW(1);LV(3##F,3,6,t,u2,NULL,1,p5) OUT(t,1) put(u2);put(p5);put(t);}
RUN(a,U) RUN(b,2b)
FN2 void strassen_finish(float*RS C,float *(*R)[4]){
const PD ldc=2048;
const size_t RD=(size_t)1024*ldc;
for (int i=0;i<512;i++){
float *c11=C+(size_t)i*ldc,*c12=c11+512;
float *c21=c11+(size_t)512*ldc,*c22=c21+512;
size_t xb=(size_t)i*LD2;
const int qi=(i>>8)*2,pr=((i>>7)&1)*8;
const size_t row=(size_t)(i&127)*32;
const int pfc=(i<511);
if (pfc){CF *f=c11+ldc,*g=c21+ldc;PF0(f);PF0(f+RD-1024);PF0(f+RD);PF0(g);PF0(g+RD-1024);PF0(g+RD);} /* tcb_dna: next row's pages */
#define FB(ptr,val,xo) do {V p6_=(val);float *q_=(ptr)+jk; V p5_=VLU(q_+RD-1024),u2_=VA(p6_,VLU(q_)),u3_=VA(u2_,VLU(q_+RD)); V xa_=VL(TOP2.f[0][0]+(xo)+jk);xa_=VA(xa_,xa_); V xb_=VL(TOP2.f[2][0]+(xo)+jk);xb_=VA(xb_,xb_); VSU(q_+RD-1024,VD(u3_,xa_));VSU(q_+RD,VA(u3_,p5_));VSU(q_,VA(VA(u2_,p5_),xb_));} while (0)
#define M_(n) VL(m##n+at)
#define FQUAD(C_PTR,XOFF,DECL,PF_M,VAL_EXPR)  for (int h=0;h<2;++h){DECL; for (int j=0;j<256;j+=16){ const size_t at0=CP(pr+(j>>5))+row+(j&31); if (pfc||h == 0||j<128){ size_t far=(XOFF)+h*256+j+128; PF_M;PF0(TOP2.f[0][0]+far);PF0(TOP2.f[2][0]+far);}  for (int k=0;k<16;k+=8){const int jk=h*256+j+k;const size_t at=at0+k;FB(C_PTR,VAL_EXPR,XOFF);} }}
#define RP(n) CF *const m##n=R[n][qi+h]
FQUAD(c11,xb,
RP(0);RP(5);RP(6);RP(4),
(PF0(m0+at0+64),PF0(m5+at0+64),PF0(m6+at0+64),PF0(m4+at0+64)),
((M_(0)+M_(5))-M_(6))+M_(4))
FQUAD(c12,xb+512,RP(2);RP(6),(PF0(m2+at0+64)),M_(2)+M_(6))
FQUAD(c21,xb+(size_t)512*LD2,RP(1);RP(5),(PF0(m1+at0+64)),M_(1)+M_(5))
FQUAD(c22,xb+(size_t)512*LD2+512,RP(0);RP(1);RP(2);RP(3),(PF0(m3+at0+64)),
(M_(0)-M_(1))+(M_(2)+M_(3)))
}
}
AI void a1_rows(CF *RS X,float *const *S,int i){/* one row pair of the level 1 A sums (rows i and i + 1024) */
enum {s=2048,h=1024};const PD q=(PD)1024*2048;const V half=HALF;
for (int j=0;j<h;j+=H){
V q_=_mm256_setzero_ps();
CF *x=X+(size_t)i*s+j;const int b=blk(i,j,4),o0=ia(i&255,(j&255)+64);
float *RS d0=S[b]+o0,*RS d1=S[16+b]+o0,*RS d2=S[32+b]+o0,*RS d3=S[48+b]+o0;
for (int c=0;c<64;c+=16) U4_ for (int e=0;e<8;e+=2){V y[4][2];float *const O_[4]={d0,d1,d2,d3};
U2_ for (int g=0;g<2;++g){CF *w=x+c+(e>>2)*8+g*s+(e&2?0:64);
V a_=VLU(w),b_=VLU(w+h),c_=VLU(w+q),d_=VLU(w+q+h),u_=VA(c_,d_),v_=VD(u_,a_);
y[0][g]=u_;y[1][g]=v_;y[2][g]=VD(a_,c_);y[3][g]=VM(VD(b_,v_),half);q_=_mm256_fmadd_ps(y[3][g],y[3][g],q_);} /* b + a - c - d */
U4_ Z4_ {VST(O_[z]+4*c+e*8,y[z][0]);VST(O_[z]+4*c+e*8+8,y[z][1]);}
}
g_put(0,q_);
}
Z4_ {CF*w=X+(size_t)((z>>1)*h+i+(z&1))*s;UN t[8],m=0;_mm256_storeu_si256((__m256i*)t,MAX_(MAX_(ABS_(VLU(w)),ABS_(VLU(w+520))),MAX_(ABS_(VLU(w+1040)),ABS_(VLU(w+2040)))));for(int k=0;k<8;++k)m=t[k]>m?t[k]:m;g_r[(z>>1)*h+i+(z&1)]=m;}
}
AI void b1_rows(CF *RS X,float *const *S,int i){
if(!(i&62))for(int j=0;j<2048;j+=8){CF*w=X+(size_t)i*2048+j;__m256i*g=(__m256i*)(g_c+j);*g=MAX_(*g,MAX_(ABS_(VLU(w)),ABS_(VLU(w+1037*2048))));}
V sv[2][16][5];
for (int j=0;j<1024;j+=H){
const int ri=i&255,rt=(j>>7)&1,b=blk(i,j,4),m=ri<H?1+rt:0;
const int o=(ri>>7)*8*PANEL+rt*4*PANEL+((ri&63)>>1)*128;
CF *x=X+(size_t)i*2048+j;
float *d[4]={S[b]+o,S[16+b]+o,S[32+b]+o,S[48+b]+o};
#define BP(lo) do {if (m == 1) bpair(x,d,1,0,lo,sv);else if (m == 2) bpair(x,d,2,1,lo,sv);else if (rt) bpair(x,d,0,1,lo,sv);else bpair(x,d,0,0,lo,sv);} while (0)
if (i&64) BP(1);else BP(0);
}
}
AI void b2_rows(CF *RS X,float *const *S,float *const *G,int i){
{
const int ri=i&255;
CF *x=X+(size_t)i*2048;
for (int bj=0;bj<512;bj+=H){
const int b=blk(i,bj,2),up=ri<H&&(bj&H);
const int o0=(ri>>7)*8*PANEL+((ri&63)>>1)*128+((bj>>7)&1)*4*PANEL+((i&64)?0:32);
float *d0=S[b]+o0,*d1=S[4+b]+o0,*d2=S[8+b]+o0,*d3=S[12+b]+o0,*g1=G[b]+o0,*g2=G[4+b]+o0,*g3=G[8+b]+o0;
for (int c=0;c<H;c+=16){
CF *p=x+bj+c,*f=p+4*2048;
PF4x(f);PF4x(f+2048);
V l[2][7],r[2][7];
U2_ for (int g=0;g<2;++g){
CF *w=p+g*2048;
S4x(w,l[g]);S4x(w+8,r[g]);
if (up){V e[7];S4x(w-H,e);for (int z=0;z<7;++z) l[g][z]=VD(l[g][z],e[z]);S4x(w-H+8,e);for (int z=0;z<7;++z) r[g][z]=VD(r[g][z],e[z]);}
}
const int k=(c>>5)*PANEL+((i&64)?c&31:(c&16)*4);
if (i&64){PUTL(k,l[0],r[0]);PUTL(k+64,l[1],r[1]);}
else {PUTL(k,l[0],l[1]);PUTL(k+16,r[0],r[1]);}
}
}
}
}
AI void a7_rows(CF *RS X,float *const *S,float *const *G,int i){
enum {s=2048,q=512*2048,h=512};const V half=HALF;
for (int j=0;j<h;j+=H){
CF *x=X+(size_t)i*s+j;
const int b=blk(i,j,2),o0=ia(i&255,(j&255)+64);
float *RS d0=S[b]+o0,*RS d1=S[4+b]+o0,*RS d2=S[8+b]+o0,*RS d3=S[12+b]+o0,*RS g1=G[b]+o0,*RS g2=G[4+b]+o0,*RS g3=G[8+b]+o0;
for (int c=0;c<64;c+=16){
CF *p_=x+c+2*s;U2_ for (int z=0;z<2;++z,p_+=s){PF1(p_);PF1(p_+h);PF1(p_+q);PF1(p_+q+h);PF1(p_+64);PF1(p_+64+h);PF1(p_+64+q);PF1(p_+64+q+h);}
U4_ for (int e=0;e<8;e+=2){V y[7][2];float *const O_[7]={g1,g2,g3,d0,d1,d2,d3};
U2_ for (int g=0;g<2;++g){CF *w=x+c+(e>>2)*8+g*s+(e&2?0:64);
V a_=VLU(w),b_=VLU(w+h),c_=VLU(w+q),d_=VLU(w+q+h),u_=VA(c_,d_),v_=VD(u_,a_);
y[0][g]=a_;y[1][g]=b_;y[2][g]=d_;y[3][g]=u_;y[4][g]=v_;y[5][g]=VD(a_,c_);y[6][g]=VM(VD(b_,v_),half);}
_Pragma("GCC unroll 7") for (int z=0;z<7;++z){VST(O_[z]+4*c+e*8,y[z][0]);VST(O_[z]+4*c+e*8+8,y[z][1]);}
}
}
}
}
/* level 2 sums of A11 A12 A22, B11 B21 B22, streamed by the top passes, and copies of the quarters of A */
static union {float f[2][3][28*PBUF+8192];char _hp[48234496];} TOP3 ATT((aligned(2097152)));
SAS(sizeof TOP3.f<=sizeof TOP3._hp,"TOP3");
AI void t3(float **S,int side,int z){for (int k=0;k<16;++k) S[k]=TOP3.f[side][z]+k*PBUF+(k>>2)*384;}
AI void t3g(float **G,int side,int z){static const short pl[3]={256,512,640};for (int k=0;k<12;++k) G[k]=TOP3.f[side][z]+16*PBUF+4096+768+k*PBUF+pl[k>>2];} /* seven streams, seven places in the page */
FN2 void sums_a_top7(CF *RS X,float *const *S){
float *Q[3][16],*G[3][12];for (int z=0;z<3;++z){t3(Q[z],0,z);t3g(G[z],0,z);}
for (int i=0;i<512;i+=2){a1_rows(X,S,i);a1_rows(X,S,i+512);a7_rows(X,Q[0],G[0],i);a7_rows(X+1024,Q[1],G[1],i);a7_rows(X+(size_t)1024*2048+1024,Q[2],G[2],i);}
SF_();
}
FN2 void sums_b_top(CF *RS X,float *const *S){
float *Q[3][16],*G[3][12];for (int z=0;z<3;++z){t3(Q[z],1,z);t3g(G[z],1,z);}
for (int i=0;i<512;i+=2){b1_rows(X,S,i);b1_rows(X,S,i+512);b2_rows(X,Q[0],G[0],i);b2_rows(X+(size_t)1024*2048,Q[1],G[1],i);b2_rows(X+(size_t)1024*2048+1024,Q[2],G[2],i);}
SF_();
__asm__ __volatile__("jmp 1f\n.skip 1768,0xcc\n1:");/* keeps the tile loops at their places in the page */
}
static int za_,zb_;
/* one ordinary 1024 child. Ap/Bp: packed operand, or 0: what the top pass left */
static ATT((NIL,NCL)) void child(float *Ap,float *Bp,float *C,PD ldc,int mode){
if (((uintptr_t)C&31u) != 0){if (mode == 2) mode=0;else if (mode == 1) mode=3;}
FL_=NW;FN=0;for (int k=NW-1;k>=0;--k) FL[FN++]=AR.s.b[k];
float *S[16],*T[16],*G[12],*a[3],*b[3];/* a11 a12 a22, b11 b21 b22 */
for (int k=0;k<16;++k){S[k]=AR.s.b[NW]+k*PBUF+(k>>2)*384;T[k]=S[k]+16*PBUF+2048+128;} /* streamed; the four streams of a sum pass must not share a place in the page */
if (Ap){Z4_ {float *p=Ap+z*PBUF;sums_a_pk(p,p+4*PBUF,p+8*PBUF,p+12*PBUF,S[z],S[4+z],S[8+z],S[12+z]);} a[0]=Ap;a[1]=Ap+4*PBUF;a[2]=Ap+12*PBUF;} else {t3(S,0,za_);t3g(G,0,za_++);for (int k=0;k<3;++k) a[k]=G[4*k];}
if (Bp){Z4_ {float *p=Bp+z*PBUF;sums_b_pk(p,p+4*PBUF,p+8*PBUF,p+12*PBUF,T[z],T[4+z],T[8+z],T[12+z]);} b[0]=Bp;b[1]=Bp+8*PBUF;b[2]=Bp+12*PBUF;} else {t3(T,1,zb_);t3g(G,1,zb_++);for (int k=0;k<3;++k) b[k]=G[4*k];}
SF_();
float *X=AR.s.u1[0],*U2=AR.s.u1[4],*U3=X,*P5=a[2];/* P5 goes where a22 was, dead after the fifth product */
leaves_a(a[0],b[0],0,X,0,0,0,0,0,0);
leaves_a(a[1],b[1],0,0,X,0,0,C,ldc,mode);                              /* C11 = P1 + P2 */
leaves_b(S[4],T[4],X,U2,0,0,0,0,0,0);                                  /* U2 = P1 + P6 */
leaves_b(S[8],T[8],U2,U3,0,0,0,0,0,0);                                 /* U3 = U2 + P7 */
leaves_a(a[2],T[12],0,0,U3,0,1,C+512*ldc,ldc,mode);                /* C21 = U3 + 2 P4 */
leaves_a(S[0],T[0],0,P5,U3,0,0,C+512*ldc+512,ldc,mode);          /* P5 kept, C22 = U3 + P5 */
leaves_a(S[12],b[2],0,0,U2,P5,1,C+512,ldc,mode);                     /* C12 = U2 + P5 + 2 P3 */
if (mode == 2||mode == 1) SF_();
}
/* saatvik-viniak: the seven level-2 products of the last 1024 product stay as four packed 256 x 256 quadrants
 * (cmb_keep writes them in place, into lines the leaves have just written) and this pass reads that layout.
 * Before, a row-major store put each of them into a buffer that had left the caches. Same values, same sums. */
static ATT((NIL)) void special(float (*Ap)[PBUF],float (*Bp)[PBUF],float *C){
float *a[16],*b[16],*R[7][4];
for (int k=0;k<16;++k){a[k]=Ap[k];b[k]=Bp[k];}
float **a12=a+4,**a21=a+8,**a22=a+12,**b12=b+4,**b21=b+8,**b22=b+12;
const char *po=PS[((uintptr_t)&AR>>21)&7];FL_=NB;FN=0;for (int k=42;k>=0;--k) FL[FN++]=AR.s.b[po[k]-48];
opa_add(a12,a21);opb_add(b21,b12);leaves();keep_a_add(R[0],a22,a21);opb_cp(b21);leaves();keep_a_cp(R[1],a12);opb_sub(b22,b12);leaves();keep_a_sub(R[2],a22,a12);opb_add(b21,b22);leaves();keep_a_sub(R[3],a,a21);opb_add(b,b12);leaves();keep_a_in(R[4],a21);opb_sub(b,b21);leaves();keep_a_add(R[5],a12,a);opb_in(b12);leaves();cmb_keep(R[6]);
strassen_finish(C,R);
}
#if defined(__linux__)&&defined(MADV_HUGEPAGE)
/* saatvik-viniak (#34635, #38717, MIT): once per process, ask for huge pages on each 2 MB block that touches the caller's buffers (hints only, contents unchanged; the kernel refuses blocks that are not wholly mapped). */
static void huge_blk(uintptr_t lo,uintptr_t hi){for (lo&=~0x1fffffUL,hi=(hi+0x1fffffUL)&~0x1fffffUL;lo<hi;lo+=0x200000UL){madvise((void *)lo,0x200000UL,MADV_HUGEPAGE);madvise((void *)lo,0x200000UL,25/* MADV_COLLAPSE */);}}
static ATT((noinline,cold)) void huge_abc(const void *A,const void *B,const void *C){
const uintptr_t a=(uintptr_t)A,b=(uintptr_t)B,c=(uintptr_t)C,sz=16777216UL;uintptr_t lo=a<b?a:b,hi=a>b?a:b;lo=lo<c?lo:c;hi=(hi>c?hi:c)+sz;
if (hi-lo<=3*sz+65536) huge_blk(lo,hi);else{huge_blk(a,a+sz);huge_blk(b,b+sz);huge_blk(c,c+sz);}}
#endif
static ATT((NIL,NCL)) int kl_outer(CF *A,CF *B,float *C,int even){/* 0: C is not right, take the slow path; even: comes from kl_even */
#if defined(__linux__)&&defined(MADV_HUGEPAGE)
madvise(&AR,sizeof AR,MADV_HUGEPAGE);madvise(&TOP2,sizeof TOP2,MADV_HUGEPAGE);madvise(&TOP3,sizeof TOP3,MADV_HUGEPAGE);/* large pages for our own buffers: the same request in every call */
{static int once;if(!once){once=1;huge_abc(A,B,C);madvise(&AR,sizeof AR,23);madvise(&AR,sizeof AR,25);madvise(&TOP2,sizeof TOP2,23);madvise(&TOP2,sizeof TOP2,25);madvise(&TOP3,sizeof TOP3,23);madvise(&TOP3,sizeof TOP3,25);}}
#endif
float *S[64],*T[64],*Xa=TOP2.f[0][0],*Xb=TOP2.f[2][0];
for (int k=0;k<64;++k){S[k]=TOP2.f[k>>4][k&15];T[k]=TOP2.f[4+(k>>4)][k&15];}
float *c12=C+1024,*c21=C+(size_t)1024*2048,*c22=c21+1024;
za_=zb_=0;memset(g_c,0,sizeof g_c);g_s[0][0]=g_s[0][1]=g_s[1][0]=g_s[1][1]=_mm256_setzero_ps();sums_a_top7(A,S);sums_b_top(B,T);if(!even&&!g_before(A,B))return 0;
KX[0]=KX[1]=_mm256_setzero_si256();
child(0,0,c12,2048,2);
child(0,0,C,2048,1);
child(S[0],T[0],c21,2048,2);
child(S[32],T[32],c22,2048,2);
child(0,T[48],Xa,LD2,2);
child(S[48],0,Xb,LD2,2);
special(TOP2.f[1],TOP2.f[5],c12);return g_after(A,B);
}
/* rows of A and columns of B divided by their largest elements, less their means: a_ik = f_i (x_ik + u_i), b_kj = g_j (y_kj + v_j), so c_ij = f_i g_j (sum of x y + u_i sum of y + v_j (sum of x + K u_i)). Balancing: Higham;
 * first used here by isultanov (#29169, MIT). Not finite, near the ends of the range, or large sums again: classic product */
static ATT((noinline)) void kl_even(CF *A,CF *B,float *C){enum {N=LDN};
static float X[N*N] BUF,Y[N*N] BUF,f[N],g[N],r[N],h[N],v[N],y[N],u[N],x[N];float q=0;int k=1;
#define INV_(m,f,r) memcpy(&f,&m,4);k&=m<250u<<23&&(!m||m>27u<<23);r=m?1/f:0;
for (int i=0;i<N;++i){INV_(g_r[i],f[i],r[i]) INV_(g_c[i],g[i],h[i]) v[i]=y[i]=0;}
if (k){for (int i=0;i<N;++i){CF *a=A+(size_t)i*N,*b=B+(size_t)i*N,e=r[i];float *o=X+(size_t)i*N,s=0,z=0,w=0;
for (int j=0;j<N;++j) v[j]+=b[j]*h[j];
for (int j=0;j<N;++j) s+=a[j]*e;
s /= N;for (int j=0;j<N;++j){const float t=a[j]*e-s;o[j]=t;z+=t;w+=t*t;}
u[i]=s;x[i]=z+N*s;q+=w/N;}
for (int j=0;j<N;++j) v[j] /= N;
for (int i=0;i<N;++i){CF *b=B+(size_t)i*N;float *o=Y+(size_t)i*N,w=0;for (int j=0;j<N;++j){const float t=b[j]*h[j]-v[j];o[j]=t;y[j]+=t;w+=t*t;} q+=w/N;}
g_m=g_x=1;if (1545*q<=1300*N&&kl_outer(X,Y,C,1)){for (int i=0;i<N;++i){float *c=C+(size_t)i*N;const float s=u[i],z=x[i];const double e=f[i];for (int j=0;j<N;++j) c[j]=(c[j]+s*y[j]+z*v[j])*(e*g[j]);} return;}}
kl_plain(A,B,C,N,N,N);
}
#endif
ATT((hot,aligned(64))) void challenge_gemm(CF*A,CF*B,float*C,int M,int N,int K){
#if defined(__x86_64__)&&defined(__AVX2__)&&defined(__FMA__)
if(__builtin_expect(((M^2048)|(N^2048)|(K^2048))==0,1)){if(__builtin_expect(!kl_outer(A,B,C,0),0))kl_even(A,B,C);return;}
#endif
kl_plain(A,B,C,M,N,K);
}
