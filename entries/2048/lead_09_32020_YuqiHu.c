/* MIT. YuqiHu with Codex. Adapted #29906 by kamenlevi.
 * Full input bound at the first sum pass, per-depth range checks and
 * a binary64 fallback. Vary the lifetimes of second-level packs.
 * Prior architecture and attribution notes follow. */
#include <string.h>
#include <errno.h>
/* kamenlevi: N=2048 on #28125 by tcb_dna (MIT); credits and license of the upstream entries follow. Same level 1 and last child; the six ordinary 1024 products are new:
 * both levels inside them run in the order P1 P2 P6 P7 P4 P5 P3, which moves the fewest partial results; no combining pass inside the 512 products: the tiles that finish a
 * quarter of a 256 product add the partial results that wait for it, and each finished quarter goes to C by rows while it is in L2; products are written where the last
 * operand was read; A and B come from memory once for all sums; streamed passes write whole lines, one stream after the other. The streamed B sum pass that reads whole
 * row pairs follows #28809 by Lexovian (after #28741 saatvik-viniak and #25181 SohaibAli9, MIT). */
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
#define RS restrict
#define NIL noinline
#define PD ptrdiff_t
#define UN unsigned
#define ATT __attribute__
#define NCL noclone
#define SAS _Static_assert
__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 3584,0x90\n.text\n.p2align 12\n.skip 768,0x90\n");
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define H 128
#define LD2 1040
#define PAD_STRIDE 32
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
SAS(RT*sizeof(float)== 68352,"U3");
#define PBUF 68368
SAS(PBUF % 16 == 0 && 2*DN <= PBUF,"PBUF");
#define SAQ (H * H + 176)
SAS(SAQ % 16 == 0 && 3*SAQ+H*H+32 <= PBUF,"SAQ");
#define PANEL 4240
SAS(PANEL >= 4128 && PANEL % 16 == 0 && 16*PANEL <= PBUF,"PANEL");
#define BUF ATT((aligned(64)))
#define AI static inline ATT((always_inline))
#define NH static ATT((NIL, hot, aligned(64)))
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
#define NW 23
#define NB (NW + 32)
static union{
struct{
float xi_[H+8]BUF;
float ne_[32]BUF;
float ny_[H/32][32]BUF;
float as_[H*H+64]BUF;
float x1[7][H+16]BUF;
float x2[H+8]BUF,x4[H+8]BUF,x3[H+8]BUF,x7[H+8]BUF;
float u1[16][PBUF]BUF;
float b[NB][PBUF]BUF;
float pad_[4096];
}s;
char _hp[20971520];
}AR ATT((aligned(2097152)));
SAS(sizeof AR.s <= sizeof AR._hp,"arena");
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
NH void first_panel_dual(float *out,float *panel,float *py,float *bias,const float *a){
_Pragma("GCC unroll 1")
for(int h=0;h<32;h += 16){
const float *ap=a,*xp=panel+32+4*h,*xs=panel+h;
float *yp=py+32+4*h,*ys=py+h;
uint64_t gc=8;
__asm__ __volatile__(
ZXY(1)ZXY(0)ZXY(2)ZXY(3)ZXY(5)ZXY(4)ZXY(7)ZXY(6)
".p2align 6\n\t.nops 32\n\t1:\n\t"
T5_ROWS(64,"0(%[xp])","64(%[xp])")
LDY("0(%[yp])",8)LDY("64(%[yp])",9)SUBY(8,14,10)SUBY(9,15,11)
STY(10,"0(%[yp])")STY(11,"64(%[yp])")
"vmovaps %%ymm14,%%ymm8\n\tvmovaps %%ymm15,%%ymm9\n\t"
T5_ROWS(68,"32(%[xp])","96(%[xp])")
LDY("32(%[yp])",12)LDY("96(%[yp])",13)
FNMA(8,14,4)FNMA(9,15,5)SUBY(12,14,12)SUBY(13,15,13)
FNMA(10,12,6)FNMA(11,13,7)STY(12,"32(%[yp])")STY(13,"96(%[yp])")
T5_STD(0,0)T5_STD(4,256)
"addq $512,%[xp]\n\taddq $512,%[yp]\n\taddq $512,%[xs]\n\taddq $512,%[ys]\n\t"
"addq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 1b\n\taddq $96,%[ap]\n\tdecl %k[gc]\n\tjnz 1b\n\t"
PK_ACC(0,0)PK_ACC(1,32)PK_ACC(2,128)PK_ACC(3,160)
STY(4,"0(%[xs])")STY(5,"32(%[xs])")STY(6,"0(%[bias])")STY(7,"32(%[bias])")
STY(0,"0(%[out])")STY(1,"32(%[out])")STY(2,"128(%[out])")STY(3,"160(%[out])")
:[xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
:[out]"r"(out+h),[bias]"r"(bias+h)
: CLOB16);
}
}
#define FP_BLK(A0,A1,D0,D1,D2,D3) BC(#A0 "(%[ap])",12) BC(#A1 "(%[ap])",13) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) FMA4(0,4,1,5) LDY(#D2 "(%[d])",14) LDY(#D3 "(%[d])",15) FMA4(2,6,3,7)
#define FP_P2(D0,D1,N0,N1,R0,R1,R2,R3,B0,B1) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) "vfnmadd231ps " #N0 "(%[d]),%%ymm14,%%ymm" #B0 "\n\t" FMA(14,12,R0) FMA(14,13,R1) "vfnmadd231ps " #N1 "(%[d]),%%ymm15,%%ymm" #B1 "\n\t" FMA(15,12,R2) FMA(15,13,R3)
NH void first_panel(float *out,const float *ap,float *dst,float *bias){
float *d=dst+32;
UN long gc=8;
__asm__ __volatile__(
ZXY(0)ZXY(1)ZXY(2)ZXY(3)ZXY(4)ZXY(5)ZXY(6)ZXY(7)ZXY(8)ZXY(9)ZXY(10)ZXY(11)
".p2align 6\n\t.nops 32\n\t1:\n\t"
FP_BLK(64,96,0,64,256,320)
FP_BLK(0,32,-128,-96,-64,-32)
BC("68(%[ap])",12)BC("100(%[ap])",13)
FP_P2(32,96,0,64,0,4,1,5,8,9)
FP_P2(288,352,256,320,2,6,3,7,10,11)
FP_BLK(4,36,128,160,192,224)
"addq $512,%[d]\n\taddq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 1b\n\taddq $96,%[ap]\n\tdecl %k[gc]\n\tjnz 1b\n\t"
STY(8,"0(%[bias])")STY(9,"32(%[bias])")STY(10,"64(%[bias])")STY(11,"96(%[bias])")
STY(0,"0(%[out])")STY(1,"32(%[out])")STY(2,"64(%[out])")STY(3,"96(%[out])")
STY(4,"128(%[out])")STY(5,"160(%[out])")STY(6,"192(%[out])")STY(7,"224(%[out])")
:[ap]"+&r"(ap),[d]"+&r"(d),[gc]"+&r"(gc)
:[out]"r"(out),[bias]"r"(bias)
: CLOB16);
}
/* tcb_dna: the same tile,also fetching every other line of q into L2;the adjacent-line prefetcher may bring the rest */
#define PFQ "prefetcht1 0(%[q])\n\tprefetcht1 128(%[q])\n\tprefetcht1 256(%[q])\n\tprefetcht1 384(%[q])\n\taddq $512,%[q]\n\t"
/* tcb_dna: the four 2x32 tiles with a searched instruction order;arithmetic and its order per value are unchanged */
#define COMMA_ ,
#define W3 "%{vex3%} "
#define W4 "%{disp32%} "
/* tcb_dna: tile loops with fixed registers: b rax,a rdx,x rdi,c rsi,ne rcx,next panel r8(step r11),second output or second fetch rbx,
*tiles r9,turns r10;accumulators 8..15. The last of the 32 groups is merged with the change to the next tile. */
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
#define TF_(NAME,INI,LOOP,QA,QV) static ATT((NIL, hot, aligned(256))) void NAME(const float *b, const float *ne, float *c, QA const float *next, int ldb, const float *a, const float *x, UN long ic) {  register const float *pf __asm__("r8") = next ? next : b; register UN long st __asm__("r11") = next ? (UN long)ldb * 4 : 0, n __asm__("r9") = ic, gc __asm__("r10"); const float *q = QV; b += 160;  __asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc) : "c"(ne), "r"(st) : CLOB16); }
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
TF_(p128_store_q,IN_ INC_,T4_(33,G1,H1,Z1,,Q0_),const float *qq COMMA_,qq)
#undef H
#define G2(X,Y,U,V) L(X,0,4) L(X,32,5) A(4,1,6) A(5,3,7) M(7,6,8) A(4,2,4) A(5,0,5) L(X,64,6) L(X,96,7) M(5,4,12) A(7,3,4) A(6,1,5) M(4,5,9) B(Y,0,4) B(Y,32,5) A(7,0,7) A(6,2,6) M(7,6,13)  L(X,-64,6) L(X,-32,7) M(6,5,14) M(6,4,10) M(7,5,15) M(7,4,11) L(X,-128,6) L(X,-96,7) M(6,5,12) M(6,4,8) M(7,4,9) M(7,5,13) L(X,256,4) A(4,2,5) A(4,1,4) L(X,288,6)  W3 A(6,3,7) A(6,0,6) M(6,5,14) M(7,4,10) L(X,352,4) L(X,320,5) W3 A(4,0,0) A(5,2,2) B(Y,36,6) L(X,128,7) A(5,1,1) A(4,3,3) M(3,1,11) M(0,2,15) L(X,160,2) B(Y,4,3)  B(V,96,0) B(V,68,1) L(X,192,4) M(7,3,8) M(7,6,12) M(2,3,9) M(2,6,13) M(4,6,14) M(4,3,10) B(V,100,2) L(X,224,4) M(4,3,11) M(4,6,15) B(V,64,3)
#define H2(X,Y) B(Y,96,0) B(Y,68,1) B(Y,100,2) B(Y,64,3)
#undef H
#define H t1
#define Z5(F_,X,Y) L(X,0,4) L(X,32,5) A(4,1,6) A(5,3,7) M(7,6,8) W3 L(X,64,6) W3 L(X,96,7) W3 A(4,2,4) W3 A(5,0,5) M(5,4,12) A(7,3,4) A(6,1,5) A(6,2,6) M(4,5,9) B(Y,0,4) B(Y,32,5)  W3 A(7,0,7) M(7,6,13) L(X,-64,6) W3 L(X,-32,7) M(7,5,15) M(7,4,11) M(6,5,14) L(X,-128,7) M(6,4,10) W3 L(X,-96,6) M(7,5,12) M(6,4,9) M(6,5,13) L(X,256,5) W3 L(X,288,6)  M(7,4,8) A(6,0,4) A(5,2,7) A(6,3,6) M(4,7,14) L(X,320,4) W3 A(5,1,7) L(X,352,5) W3 A(4,2,2) A(5,3,3) M(6,7,10) W3 A(4,1,6) W3 A(5,0,7) W4 B(Y,4,1) W3 L(X,224,4)  L(X,160,0) W3 L(X,128,5) M(5,1,8) M(3,6,11) M(4,1,11) M(0,1,9) W4 B(Y,36,3) M(0,3,13) W3 L(X,192,6) M(7,2,15) P(32,%%rsi,9) M(6,1,10) F(H,(%%r8)) M(5,3,12) M(6,3,14)  P(64,%%rsi,10) P(0,%%rsi,8) F_(64,64,%%rsi,10) W3 P(192,%%rsi,14) P(224,%%rsi,15) P(160,%%rsi,13) P(128,%%rsi,12) P(96,%%rsi,11) F_(128,128,%%rsi,12) W3 F_(32,32,%%rsi,9)  F_(192,192,%%rsi,14) F(t0,384(%%rsi)) Q(8,0) R(32,%%rcx,2) Q(12,7) R(0,%%rcx,1) F_(0,0,%%rsi,8) F(t0,320(%%rsi)) F_(96,96,%%rsi,11) M(4,3,15) F_(160,160,%%rsi,13) F_(224,224,%%rsi,15)  F(t0,256(%%rsi)) W3 D(0,1,8) D(7,2,13) R(96,%%rcx,5) D(7,1,12) W3 D(0,2,9) W3 D(7,5,15) R(64,%%rcx,6) D(0,6,10) D(0,5,11) F(t0,448(%%rsi)) D(7,6,14) F(H,(%%r8,%%r11))
TF_(p128_addU0,IN_ INC_,T4_(13,G2,H2,Z5,F0_,""),,0)
/* kamenlevi: finishing tiles. r12: partial result of the same 512 product,r15: one level up,both laid out as the product. U:+partial;4: 2 x+U3;5: kept,+ U3,to r13;
*3: 2 x+U2+P5;b:+the partial result one level up. Adding partial results in the tiles comes from our 512 kernel. */
#define PX(d,o,p,r) "vaddps " d "+" #o "(" #p "),%%ymm" #r ",%%ymm" #r "\n\t"
#define DD(r) "vaddps %%ymm" #r ",%%ymm" #r ",%%ymm" #r "\n\t"
#define TG_(NAME,INI,LOOP,QA,QV) static ATT((NIL, hot, aligned(256))) void NAME(const float *b, const float *ne, float *c, QA const float *next, int ldb, const float *a, const float *x, UN long ic, const float *z, const float *rr, float *o) {  register const float *pf __asm__("r8") = next ? next : b; register UN long st __asm__("r11") = next ? (UN long)ldb * 4 : 0, n __asm__("r9") = ic, gc __asm__("r10"); const float *q = QV; b += 160;  register const float *z_ __asm__("r12") = z, *r_ __asm__("r15") = rr; register float *o_ __asm__("r13") = o;  __asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc), "+r"(z_), "+r"(r_), "+r"(o_) : "c"(ne), "r"(st) : CLOB16); }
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
static inline void sa_finish(float *dst,V a,V b){
V t=VA(a,b);
__m128 l=_mm_add_ps(_mm256_castps256_ps128(t),_mm256_extractf128_ps(t,1));
_mm_storel_pi((__m64 *)dst,_mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}
static inline void sa_twins(float *dst,float *other,V p,V q){
__m128 a=_mm_add_ps(_mm256_castps256_ps128(p),_mm256_extractf128_ps(p,1));
__m128 b=_mm_add_ps(_mm256_castps256_ps128(q),_mm256_extractf128_ps(q,1));
__m128 sums=_mm_add_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
_mm_storel_pi((__m64 *)dst,sums);
_mm_storeh_pi((__m64 *)other,sums);
}
static inline V sa_dot(V a,V b,V c){
return _mm256_fmadd_ps(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
#define SAS_BLK(O)  LDY(#O "+64(%[c])",4) LDY(#O "+96(%[c])",5) LDY(#O "+64(%[b])",6) LDY(#O "+96(%[b])",7)  SHUF_OP(4,5,14,15,"vfmadd231ps",3) ADDY(4,6,8) ADDY(5,7,9)  LDY(#O "+64(%[a])",10) LDY(#O "+96(%[a])",11) SUBY(6,10,6) SUBY(7,11,7)  STY(6,#O "+64(%[b])") STY(7,#O "+96(%[b])") STY(8,#O "+64(%[a])") STY(9,#O "+96(%[a])")  SHUF_OP(6,7,14,15,"vfmadd231ps",0) SUBY(10,8,10) SUBY(11,9,11)  STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])")  SHUF_OP(8,9,14,15,"vfmadd231ps",1) SHUF_OP(10,11,14,15,"vfmadd231ps",2)  LDY(#O "+0(%[b])",4) LDY(#O "+0(%[a])",5) LDY(#O "+32(%[b])",7) LDY(#O "+32(%[a])",8)  "vaddps " #O "+0(%[c]),%%ymm4,%%ymm6\n\tvaddps " #O "+32(%[c]),%%ymm7,%%ymm9\n\t"  SUBY(4,5,4) SUBY(7,8,7) STY(4,#O "+0(%[b])") STY(7,#O "+32(%[b])") STY(6,#O "+0(%[a])") STY(9,#O "+32(%[a])")  SUBY(5,6,6) SUBY(8,9,9) STY(6,#O "+0(%[as])") STY(9,#O "+32(%[as])")
NH void sa_s312(float *RS a,float *RS b,const float *RS c){
float *as=A_str2,*x7=POOL.x7,*x3=POOL.x3,*xp=xi,*x4=POOL.x4;
UN long rc=64,kc=0;
__asm__ __volatile__(
".p2align 5\n\t1:\n\t" ZXY(0)ZXY(1)ZXY(2)ZXY(3)
"movl $4,%k[kc]\n\t.p2align 6\n\t.nops 32\n\t2:\n\t"
SAS_BLK(0)SAS_BLK(128)
"addq $256,%[a]\n\taddq $256,%[b]\n\taddq $256,%[c]\n\taddq $256,%[as]\n\tdecl %k[kc]\n\tjnz 2b\n\t"
HRED(0,1,4,5,6,7,x7,x3)HRED(2,3,4,5,6,7,xp,x4)
"addq $8,%[x7]\n\taddq $8,%[x3]\n\taddq $8,%[xp]\n\taddq $8,%[x4]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
:[a]"+&r"(a),[b]"+&r"(b),[c]"+&r"(c),[as]"+&r"(as),[x7]"+&r"(x7),[x3]"+&r"(x3),[xp]"+&r"(xp),[x4]"+&r"(x4),[rc]"+&r"(rc),[kc]"+&r"(kc)
::CLOB16);
}
#define SAT_BLK(O, P, Q, M)  LDY(#O "+64(%[a])",8) LDY(#O "+96(%[a])",9)  "vsubps " #O "+64(%[as]),%%ymm8,%%ymm10\n\tvsubps " #O "+96(%[as]),%%ymm9,%%ymm11\n\t"  STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])")  SHUF_OP(8,9,12,13,M,P) SHUF_OP(10,11,14,15,M,Q)  LDY(#O "+0(%[a])",8) LDY(#O "+32(%[a])",9)  "vsubps " #O "+0(%[as]),%%ymm8,%%ymm8\n\tvsubps " #O "+32(%[as]),%%ymm9,%%ymm9\n\t"  STY(8,#O "+0(%[as])") STY(9,#O "+32(%[as])")
NH void sa_tail(const float *RS a12){
float *as=A_str2,*x2=POOL.x2,*xp=xi;
UN long rc=64;
__asm__ __volatile__(
".p2align 6\n\t.nops 32\n\t1:\n\t"
SAT_BLK(0,0,4,"vmulps")SAT_BLK(128,1,5,"vmulps")SAT_BLK(256,2,6,"vmulps")SAT_BLK(384,3,7,"vmulps")
SAT_BLK(512,0,4,"vfmadd231ps")SAT_BLK(640,1,5,"vfmadd231ps")SAT_BLK(768,2,6,"vfmadd231ps")SAT_BLK(896,3,7,"vfmadd231ps")
ADDY(1,0,0)ADDY(3,2,2)ADDY(2,0,0)ADDY(5,4,4)ADDY(7,6,6)ADDY(6,4,4)
HRED(0,4,8,9,10,11,x2,xp)
"addq $1024,%[a]\n\taddq $1024,%[as]\n\taddq $8,%[x2]\n\taddq $8,%[xp]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
:[a]"+&r"(a12),[as]"+&r"(as),[x2]"+&r"(x2),[xp]"+&r"(xp),[rc]"+&r"(rc)
::CLOB16);
}
#define DOT7_LOAD(O,I) LDY(#O "(%[x],%[" #I "])",10) LDY("32+" #O "(%[x],%[" #I "])",11)
#define DOT7_DIFF(O,I,L) "vsubps " #O "(%[" #L "],%[" #I "]),%%ymm10,%%ymm10\n\tvsubps 32+" #O "(%[" #L "],%[" #I "]),%%ymm11,%%ymm11\n\t" STY(10,#O "(%[" #L "],%[" #I "])") STY(11,"32+" #O "(%[" #L "],%[" #I "])")
#define DOT7_PLAIN(O,D) DOT7_LOAD(O,i) BC(#D "(%[a])",12) BC("32+" #D "(%[a])",13) DOT7_DIFF(O,i,y) DOT7_DIFF(O,i,p) FMA(10,12,6) FMA(11,12,7) FMA(10,13,8) FMA(11,13,9)
#define DOT7_PAIR(O,H,F,E,R,S) DOT7_LOAD(O,j) FNMA(10,11,H) DOT7_DIFF(O,j,y) FNMA(10,11,F) DOT7_DIFF(O,j,p) FNMA(10,11,E) FMA(10,12,R) FMA(10,13,S) FMA(11,14,R) FMA(11,15,S)
#define DOT7_GROUP(O,D) DOT7_PLAIN(O,D) BC("64+" #D "(%[a])",12) BC("96+" #D "(%[a])",13) BC("68+" #D "(%[a])",14) BC("100+" #D "(%[a])",15) DOT7_PAIR(128+O,0,2,4,6,8) DOT7_PAIR(192+O,1,3,5,7,9) DOT7_PLAIN(256+O,4+D)
#define DOT7_STEP(D) DOT7_GROUP(-256,D) "addq $512,%[j]\n\taddq $512,%[i]\n\t"
static ATT((NIL,hot,aligned(256),optimize("O2")))void packed_t23(
float *x,float *y,float *p,float *bias,const float *left,float *out){
for(long half=0;half<2;++half){
long i=256,j=192*half+256;
const float *a=left;
__asm__ volatile(
ZYY(0)ZYY(1)ZYY(2)ZYY(3)ZYY(4)ZYY(5)ZYY(6)ZYY(7)ZYY(8)ZYY(9)
".p2align 6\n\t.nops 32\n\t1:\n\t"
DOT7_STEP(0)DOT7_STEP(8)DOT7_STEP(16)DOT7_STEP(24)
"addq $128,%[a]\n\tcmpq $16640,%[i]\n\tjnz 1b\n\t"
STY(0,"16384(%[x])")STY(1,"16416(%[x])")STY(2,"(%[f])")STY(3,"32(%[f])")
STY(4,"(%[e])")STY(5,"32(%[e])")STY(6,"(%[c])")STY(7,"32(%[c])")
STY(8,"128(%[c])")STY(9,"160(%[c])")
:[i]"+&r"(i),[j]"+&r"(j),[a]"+&r"(a)
:[x]"r"(x+16*half),[y]"r"(y+16*half),[p]"r"(p+16*half),[f]"r"(bias+16*half),[e]"r"(ne_buf+16*half),[c]"r"(out+16*half)
: CLOB16);
}
}
AI void two_rows(float *c,const float *z,const float *r,float *o,const char l,const char f){
for(int k=0;k<64;k += 8){V v=VL(c+k);if(l == '5')VS(c+k,v);if(l == '3' || l == '4')v=VA(v,v);
v=VA(v,VL(z+k));if(l == '3')v=VA(v,VL(o+k));if(f == 'b')v=VA(v,VL(r+k));VS((l == '5'?o:c)+ k,v);}
}
#define X0(a)
#define X1(a) ,Z+(a),R+(a),O+(a)
#define LEAF(K,X) static ATT((NIL, NCL, hot, aligned(256), optimize("O2"))) void packed256_##K(  float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi, const float *Z, const float *R, float *O) {  float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;  float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;  float *c12=C+RT, *c21=C+DN, *c22=c21+RT;  for (int k=3; k>=0; --k) {  float *p=B+k*PANEL;  first_panel(C+CP(k),a11,p,p+4096);  p128_store_q(p,p+4096,C+CP(k)+2*PAD_STRIDE,a21+(3-k)*63*128,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63);  }  sa_s312(a11,a21,a22);  for (int k=3; k>=0; --k) {  float *t=b12+k*PANEL;  first_panel(c22+CP(k),a11,t,ny[k]);  p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a11+2*H,POOL.x3+2,63);  }  for (int k=0; k<4; ++k) {  packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k));  p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:A_str2,32,a21+2*H,POOL.x7+2,63);  }  for (int k=3; k>=0; --k)  p128_u3##K(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:b22,32,A_str2,xi,64 X(DN+RT+CP(k)));  sa_tail(a12);  for (int k=0; k<4; ++k) {  float *p=b22+k*PANEL;  p128_add##K(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,A_str2,xi,64 X(RT+CP(k)));  }  for (int k=0; k<4; ++k) {  float *p=b21+k*PANEL;  first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12);  if (#K[1] != '0') two_rows(C+CP(k),Z+CP(k),R+CP(k),O+CP(k),#K[0],#K[1]); p128_add##K(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:a22,32,a12+2*H,POOL.x2+2,63 X(CP(k)+64));  }  for (int k=3; k>=0; --k)  p128_add##K(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64 X(DN+CP(k)));  }
LEAF(U0,X0)
LEAF(U,X1)
LEAF(4a,X1)
LEAF(5a,X1)
LEAF(3a,X1)
LEAF(2b,X1)
LEAF(4b,X1)
LEAF(5b,X1)
LEAF(3b,X1)
static union{float f[8][16][PBUF];char _hp[35651584];}TOP2 ATT((aligned(2097152)));
/* tcb_dna: Zen finds an L1 way by a hash of address bits 12..19 and 20..27. Lines of one set with the same hash evict each other.
*PO/PS: which buffer sits where in the free list,optimised offline for the 343 products,one row per address of AR modulo 16 MB. */
static const UN char PS[8][43]={{23,11,37,40,2,24,4,25,17,16,21,10,5,20,31,1,36,26,15,30,0,12,39,33,14,41,13,34,22,18,27,8,6,28,32,9,35,38,29,19,42,7,3},
{25,31,32,23,3,35,39,2,40,37,21,26,14,30,20,5,42,16,38,33,18,0,7,24,36,9,29,10,28,12,8,41,17,13,19,11,1,6,4,22,27,15,34},
{9,13,37,20,2,1,11,14,32,0,6,4,5,23,3,33,38,34,31,10,27,21,35,12,40,17,26,25,22,18,29,8,19,30,16,28,39,41,7,42,24,15,36},
{28,27,41,20,8,35,23,25,33,24,6,17,32,0,29,15,30,19,3,2,11,5,38,7,22,4,37,14,42,10,34,21,13,36,1,26,31,9,12,39,40,16,18},
{5,11,26,15,38,27,7,31,14,16,21,22,9,28,41,24,6,4,13,10,0,20,3,8,30,1,18,42,34,12,25,39,35,17,33,36,2,32,19,37,29,23,40},
{9,37,7,8,11,3,1,14,18,13,27,17,22,32,0,16,5,40,31,23,26,4,41,12,34,28,10,2,38,42,36,24,39,35,29,6,30,20,21,15,25,33,19},
{38,7,40,16,37,18,0,29,36,10,1,21,23,27,11,15,20,13,26,12,19,4,14,35,25,28,9,34,39,31,41,8,6,2,33,3,17,32,42,5,30,24,22},
{22,31,29,12,3,30,1,17,21,6,4,28,26,2,10,11,24,35,18,16,9,15,25,27,41,8,37,0,7,34,23,5,13,20,40,32,36,42,39,33,19,38,14}};
static float *FL[NB+64];
static int FN;
AI float *get(void){return FL[--FN];}
static int FL_=NB;
AI void put(float *p){if((uintptr_t)p-(uintptr_t)AR.s.b[0]<(size_t)FL_*PBUF*sizeof(float))FL[FN++]= p;}
static float *OA[7],*OB[7],*OP[7];
AI int ia(int i,int j){return((i >> 7)* 2 +((j >> 7)& 1))* SAQ +(i & 126)* H +((j & 64)? 0:16)+ 4 *(j & 63);}
AI int blk(int i,int j,int nb){return nb == 2 ?(i >> 8)* 2 +(j >> 8):((i >> 9)* 2 +(j >> 9))* 4 +((i >> 8)& 1)* 2 +((j >> 8)& 1);}
AI void wr(float *p,V v,const int nt){if(nt)VST(p,v);else VS(p,v);}
AI void sum4(V a,V b,V c,V d,V *r,const int bs,const int lvl1){
const V half=_mm256_set1_ps(0.5f);
if(!bs){r[0]= VA(c,d);r[1]= VD(r[0],a);r[2]= VD(a,c);r[3]= VM(VD(b,r[1]),half);}
else{r[0]= VD(b,a);r[1]= VD(d,r[0]);r[2]= VD(d,b);r[3]= lvl1?VM(VD(r[1],c),half): VM(VD(c,r[1]),half);}
}
#define PFS 2
#undef PFS
#define PFS 1
#define PFX(p) do { const float *p_ = (p); if (!nt) { PF0(p_); PF0(p_ + h); PF0(p_ + qd); PF0(p_ + qd + h); } } while (0)
#define W4(o, r) do { wr(d0 + (o), (r)[0], nt); wr(d1 + (o), (r)[1], nt); wr(d2 + (o), (r)[2], nt); wr(d3 + (o), (r)[3], nt); } while (0)
#define FN2 static ATT((NIL, NCL, hot, aligned(64), optimize("O3")))
#define PF4x(p) do { const float *p_ = (p); PF1(p_); PF1(p_ + 512); PF1(p_ + 512 * 2048); PF1(p_ + 512 * 2048 + 512); } while (0)
#define S4x(p, r) do { V a_ = VLU(p), b_ = VLU((p) + 512), c_ = VLU((p) + 512*2048), d_ = VLU((p) + 512*2048 + 512); (r)[0] = VD(b_, a_); (r)[1] = VD(d_, (r)[0]); (r)[2] = VD(d_, b_); (r)[3] = VM(VD(c_, (r)[1]), _mm256_set1_ps(0.5f)); } while (0)
#define PUTL(o, x, y) do { float *const O_[4] = {d0, d1, d2, d3}; _Pragma("GCC unroll 4") for (int z_ = 0; z_ < 4; ++z_) { VST(O_[z_] + (o), (x)[z_]); VST(O_[z_] + (o) + 8, (y)[z_]); } } while (0)
#undef PFS
#define PFS 2
/* tcb_dna: level 1 B sums,two whole rows at a time in column order;sv keeps the left 128 columns for the difference.
*KEEP fixes the order of the additions to the one #24440's build uses,so that the sums match it bit for bit. */
AI V KEEP(V v){__asm__("":"+x"(v));return v;}
#define YABS(v) _mm256_and_si256(_mm256_castps_si256(v),_mm256_set1_epi32(0x7fffffff))
#define YA(p) YABS(_mm256_loadu_ps(p))
#define YM _mm256_max_epi32
static inline unsigned yh_top(__m256i x){
  __m128i d=_mm_max_epi32(_mm256_extracti128_si256(x,1),_mm256_castsi256_si128(x));
  d=_mm_max_epi32(d,_mm_shuffle_epi32(d,0x4e));
  return(unsigned)_mm_cvtsi128_si32(_mm_max_epi32(d,_mm_shuffle_epi32(d,0xb1)));
}
static inline __attribute__((always_inline))
void yh_axes(const float *p,__m256i *hi,__m256i *lo){
    __m256i z[4],u[4];
    #pragma GCC unroll 4
    for(int k=0;k<4;k++){
        __m256i a=YA(p+4096*k),b=YA(p+4096*k+2048);
        u[k]=YM(a,b);
        z[k]=YM(_mm256_unpacklo_epi32(a,b),_mm256_unpackhi_epi32(a,b));
}
    __m256i w=YM(YM(u[0],u[1]),YM(u[2],u[3]));
    __m256i a=YM(_mm256_unpacklo_epi64(z[0],z[1]),_mm256_unpackhi_epi64(z[0],z[1]));
    __m256i b=YM(_mm256_unpacklo_epi64(z[2],z[3]),_mm256_unpackhi_epi64(z[2],z[3]));
    __m256i r=YM(_mm256_permute2x128_si256(a,b,0x20),_mm256_permute2x128_si256(a,b,0x31));
    *hi=YM(*hi,w);
    *lo=_mm256_min_epi32(*lo,_mm256_min_epi32(w,r));
}
#define PVAB(z) _mm256_and_si256(_mm256_castps_si256(z),_mm256_set1_epi32(2147483647))
#define PVMX _mm256_max_epi32
#define PVO _mm256_or_si256
#define PVV _mm256_castps_si256
static unsigned yh_limit[2];static float yh_eps;
static int yh_bad;
static __attribute__((noinline))unsigned yh_all(const float*x,int n){
 __m256i p[8];
 #pragma GCC unroll 8
 for(int k=0;k<8;k++)p[k]=_mm256_setzero_si256();
 for(int j=0;j<n;j+=64){
    #pragma GCC unroll 8
    for(int k=0;k<8;k++)p[k]=PVMX(p[k],PVAB(_mm256_loadu_ps(x+j+8*k)));
}
 #pragma GCC unroll 4
 for(int k=0;k<4;k++)p[k]=PVMX(p[k],p[k+4]);
 return yh_top(PVMX(PVMX(p[0],p[1]),PVMX(p[2],p[3])));
}
AI int yh_ov(__m256i z,const float*x,int side){
 unsigned b=yh_top(_mm256_and_si256(z,_mm256_set1_epi32(2147483647)));
 return b>yh_limit[side]&& yh_all(x,4194304)>yh_limit[side];
}
AI int yh_dc(const float*x){
 __m256 y=_mm256_setzero_ps();
 for(int r=0;r<32;r++)for(int t=0;t<4;t++){
  int i=(r*63+31)*2048+t*512+((7*r+3*t)&63)*8;
  y=_mm256_max_ps(y,_mm256_and_ps(_mm256_loadu_ps(x+i),_mm256_castsi256_ps(_mm256_set1_epi32(2147483647))));
 }
 return _mm256_movemask_ps(_mm256_cmp_ps(y,_mm256_set1_ps(yh_eps*1.5f),_CMP_GT_OQ))
   && !_mm256_movemask_ps(_mm256_cmp_ps(y,_mm256_set1_ps(yh_eps*128.0f),_CMP_GT_OQ));
}
static __attribute__((noinline))int yh_depth(const float *A,const float *B){
    const __m256i mask=_mm256_set1_epi32(0x7fffffff);
    __m256i ha=_mm256_setzero_si256(),hb=ha,la=mask,lb=mask;
    #pragma GCC unroll 2
    for(int i=0;i<256;i++){
        int ja=((i*5+1)&255)*8,jb=((i*11+7)&255)*8;
        yh_axes(A+i*16384+ja,&ha,&la);
        yh_axes(B+i*16384+jb,&hb,&lb);
}
    unsigned a=yh_top(ha),b=yh_top(hb);
    unsigned c=0x7fffffff-yh_top(_mm256_sub_epi32(mask,la));
    unsigned d=0x7fffffff-yh_top(_mm256_sub_epi32(mask,lb));
    yh_bad=0;yh_limit[0]=a+(2u<<23);yh_limit[1]=b+(2u<<23);float x,y;memcpy(&x,&a,4);memcpy(&y,&b,4);yh_eps=x*y;
return(a>>23)-77u<106u&&(b>>23)-77u<106u&&a-b+(3u<<23)<=(6u<<23)
        && a-c<=(4u<<23)&&b-d<=(4u<<23);
}
#undef YABS
#undef YA
#undef YM
AI void bpair(const float *RS x,float *const *d,const int m,const int rt,const int lo,V(*sv)[16][5],__m256i*peak){
const V half=_mm256_set1_ps(0.5f);
const PD s=2048,h=1024,qd=h*s;
_Pragma("GCC unroll 1")for(int c=0;c<H;c += 16){
const int k =(c >> 5)* PANEL +(lo?c & 31:32 +(c & 16)* 4);
_Pragma("GCC unroll 2")for(int u=0;u<2;++u){V y[2][4];
_Pragma("GCC unroll 2")for(int e=0;e<2;++e){const int g=lo?u:e,t=lo?e:u;
const float *p=x+c+g*s+8*t;
V r[4],*z=sv[g][(c >> 3)+ t],v0=VLU(p),v1=VLU(p+h),v2=VLU(p+qd),v3=VLU(p+qd+h);*peak=PVO(*peak,PVO(PVO(PVV(v0),PVV(v1)),PVO(PVV(v2),PVV(v3))));
r[0]= KEEP(VD(v1,v0));r[2]= KEEP(VD(v3,v1));
r[1]= rt?KEEP(VD(KEEP(VA(v3,v0)),v1)): KEEP(VD(v3,r[0]));
r[3]= VM(KEEP(VD(r[1],v2)),half);
if(m == 1){z[0]= r[0];z[1]= r[1];z[2]= v1;z[3]= KEEP(r[3]);z[4]= v3;}
if(m == 2){r[0]= VD(r[0],z[0]);r[1]= VD(r[1],z[1]);r[2]= VA(KEEP(VD(r[2],z[4])),z[2]);r[3]= VD(KEEP(r[3]),z[3]);}
_Pragma("GCC unroll 4")for(int q=0;q<4;++q)y[e][q]= r[q];}
_Pragma("GCC unroll 4")for(int q=0;q<4;++q){VST(d[q]+ k+u *(lo?64:16),y[0][q]);VST(d[q]+ k+u *(lo?64:16)+ 8,y[1][q]);}
}
}
}
#define EACH_A(o) for (int m_ = 0; m_ < 4; ++m_) for (int o = m_ * SAQ, e_ = o + H * H; o < e_; o += 16)
#define EACH_B(o) for (int m_ = 0; m_ < 16; ++m_) for (int o = m_ * PANEL, e_ = o + H * 32; o < e_; o += 16)
#define EACH_P(o) for (int m_ = 0; m_ < 16; ++m_) for (int o = CP(m_), e_ = o + H * 32; o < e_; o += 16)
FN2 void sums_a_pk(const float *RS a,const float *RS b,const float *RS c,const float *RS d,float *RS s1,float *RS s2,float *RS s3,float *RS s4){
EACH_A(o){V r[2][4];_Pragma("GCC unroll 2")for(int g=0;g<2;++g)sum4(VL(a+o+8*g),VL(b+o+8*g),VL(c+o+8*g),VL(d+o+8*g),r[g],0,0);
VST(s1+o,r[0][0]);VST(s1+o+8,r[1][0]);VST(s2+o,r[0][1]);VST(s2+o+8,r[1][1]);VST(s3+o,r[0][2]);VST(s3+o+8,r[1][2]);VST(s4+o,r[0][3]);VST(s4+o+8,r[1][3]);}
}
FN2 void sums_b_pk(const float *RS a,const float *RS b,const float *RS c,const float *RS d,float *RS t1,float *RS t2,float *RS t3,float *RS t4){
EACH_B(o){V r[2][4];_Pragma("GCC unroll 2")for(int g=0;g<2;++g)sum4(VL(a+o+8*g),VL(b+o+8*g),VL(c+o+8*g),VL(d+o+8*g),r[g],1,0);
VST(t1+o,r[0][0]);VST(t1+o+8,r[1][0]);VST(t2+o,r[0][1]);VST(t2+o+8,r[1][1]);VST(t3+o,r[0][2]);VST(t3+o+8,r[1][2]);VST(t4+o,r[0][3]);VST(t4+o+8,r[1][3]);}
}
#define PV(n) VL(P##n + k)
#define QVALS V p1 = PV(1), u2 = VA(p1, PV(6)), p5 = PV(5), u3 = VA(u2, PV(7)), p3 = PV(3), p4 = PV(4);  p3 = VA(p3, p3); p4 = VA(p4, p4); V q11 = VA(p1, PV(2)), q12 = VA(VA(u2, p5), p3), q21 = VA(u3, p4), q22 = VA(u3, p5);
#define PDECL float *RS P5 = OP[0], *RS P6 = OP[1], *RS P7 = OP[2], *RS P3 = OP[3], *RS P4 = OP[4], *RS P1 = OP[5], *RS P2 = OP[6];
/* kamenlevi: fu: finish the last 512 product in the same loop;new sums go into the lines of its P1,P5,P6 */
#define KEEP4(kp) for (int k = (kp), e_ = k + 32; k < e_; k += 8) { QVALS VS(P2+k, q11); VS(P3+k, q12); VS(P4+k, q21); VS(P7+k, q22); }
#define FUDECL float *P1 = o3, *P5 = o2, *P6 = o1, *RS P2 = OP[6], *RS P3 = OP[3], *RS P4 = OP[4], *RS P7 = OP[2];
#define PW(p) __builtin_prefetch(p,1);
#define PN3(d) PW(o1+o+d) PW(o2+o+d) PW(o3+o+d)
#define PN4(d) PW(o0+o+d) PW(o4+o+d) PW(o5+o+d) PW(o6+o+d)
AI void op_a(const int inpl,const int mode,float *const *q,float *const *y,const int fu,float **R){
const V half=_mm256_set1_ps(0.5f),z=_mm256_setzero_ps();
float *RS a=q[0],*RS b=q[1],*RS c=q[2],*RS d=q[3];
const float *RS a_=y[0],*RS b_=y[1],*RS c_=y[2],*RS d_=y[3];
float *RS o1=fu?OP[1]: get(),*RS o2=fu?OP[0]: get(),*RS o3=fu?OP[5]: get();FUDECL
float *RS o0=inpl?c:get(),*RS o4=inpl?d:get(),*RS o5=inpl?a:get(),*RS o6=inpl?b:get();
for(int m=0;m<4;++m)for(int r=0;r<H;r += 2){
V e0=z,e1=z,e2=z,e3=z,e4=z,e5=z,e6=z;
for(int o=m*SAQ+r*H,f=o+2*H;o<f;o += 32){
V p[7];if(!fu){PN3(128)}if(!inpl){PN4(128)}if(!fu){PN3(16+128)}if(!inpl){PN4(16+128)}
if(fu)_Pragma("GCC unroll 4")KEEP4(CP(m*4 +(r >> 5))+(r & 31)* H +(o-m*SAQ-r*H))
_Pragma("GCC unroll 4")
for(int k=o;k<o+32;k += 8){
#define G_(u) (mode == 0 ? VL(u + k) : mode == 1 ? VA(VL(u + k), VL(u##_ + k)) : VD(VL(u + k), VL(u##_ + k)))
V va=G_(a),vb=G_(b),vc=G_(c),vd=G_(d);
V u=VA(vc,vd),v=VD(u,va),s=VD(va,vc),t=VM(VD(vb,v),half);
VS(o0+k,u);VS(o1+k,v);VS(o2+k,s);VS(o3+k,t);
if(!inpl){VS(o4+k,vd);VS(o5+k,va);VS(o6+k,vb);}
if(m == 0){
if(k == o+16){p[0]= u;p[1]= v;p[2]= s;p[3]= t;p[4]= vd;p[5]= va;p[6]= vb;}
if(k == o+24){
e0=sa_dot(p[0],u,e0);e1=sa_dot(p[1],v,e1);e2=sa_dot(p[2],s,e2);e3=sa_dot(p[3],t,e3);
e4=sa_dot(p[4],vd,e4);e5=sa_dot(p[5],va,e5);e6=sa_dot(p[6],vb,e6);
}
}
}
}
if(m == 0){
sa_twins(POOL.x1[0]+ r,POOL.x1[1]+ r,e0,e1);sa_twins(POOL.x1[2]+ r,POOL.x1[3]+ r,e2,e3);
sa_twins(POOL.x1[4]+ r,POOL.x1[5]+ r,e4,e5);sa_finish(POOL.x1[6]+ r,e6,z);
}
}
if(fu){R[0]= P2;R[1]= P3;R[2]= P4;R[3]= P7;}
OA[0]= o0;OA[1]= o1;OA[2]= o2;OA[3]= o3;OA[4]= o4;OA[5]= o5;OA[6]= o6;
}
AI void op_b(const int inpl,const int mode,float *const *q,float *const *y,const int fu,float **R){
const V half=_mm256_set1_ps(0.5f);
float *RS a=q[0],*RS b=q[1],*RS c=q[2],*RS d=q[3];
const float *RS a_=y[0],*RS b_=y[1],*RS c_=y[2],*RS d_=y[3];
float *RS o1=fu?OP[1]: get(),*RS o2=fu?OP[0]: get(),*RS o3=fu?OP[5]: get();FUDECL
float *RS o0=inpl?b:get(),*RS o4=inpl?a:get(),*RS o5=inpl?c:get(),*RS o6=inpl?d:get();
EACH_B(o){if(fu){if(!(o-m_*PANEL & 31))_Pragma("GCC unroll 4")KEEP4(CP(m_)+ o-m_*PANEL)}else{PN3(128)}if(!inpl){PN4(128)}_Pragma("GCC unroll 2")for(int k=o;k<o+16;k += 8){
V va=G_(a),vb=G_(b),vc=G_(c),vd=G_(d);
V t1=VD(vb,va),t2=VD(vd,t1);
VS(o0+k,t1);VS(o1+k,t2);VS(o2+k,VD(vd,vb));VS(o3+k,VM(VD(vc,t2),half));
if(!inpl){VS(o4+k,va);VS(o5+k,vc);VS(o6+k,vd);}
}}
if(fu){R[0]= P2;R[1]= P3;R[2]= P4;R[3]= P7;}
OB[0]= o0;OB[1]= o1;OB[2]= o2;OB[3]= o3;OB[4]= o4;OB[5]= o5;OB[6]= o6;
}
FN2 void opa_in(float *const *q){op_a(1,0,q,q,0,0);}
FN2 void opb_in(float *const *q){op_b(1,0,q,q,0,0);}
FN2 void opb_cp(float *const *q){op_b(0,0,q,q,0,0);}
FN2 void opa_add(float *const *q,float *const *y){op_a(0,1,q,y,0,0);}
FN2 void opb_add(float *const *q,float *const *y){op_b(0,1,q,y,0,0);}
FN2 void opb_sub(float *const *q,float *const *y){op_b(0,2,q,y,0,0);}
FN2 void keep_a_in(float **R,float *const *q){op_a(1,0,q,q,1,R);}
FN2 void keep_a_cp(float **R,float *const *q){op_a(0,0,q,q,1,R);}
FN2 void keep_a_add(float **R,float *const *q,float *const *y){op_a(0,1,q,y,1,R);}
FN2 void keep_a_sub(float **R,float *const *q,float *const *y){op_a(0,2,q,y,1,R);}
#define SWB 2
FN2 void opb_raw(const float *RS X){
enum{s=2048,q=256*s};const V half=_mm256_set1_ps(0.5f);
_Pragma("GCC unroll 7")for(int k=0;k<7;++k)OB[k]= get();
float *RS o0=OB[0],*RS o1=OB[1],*RS o2=OB[2],*RS o3=OB[3],*RS o4=OB[4],*RS o5=OB[5],*RS o6=OB[6];
#define ST7(o, a, b, c, d) do { const int k_ = (o); V t1 = VD(b, a), t2 = VD(d, t1); VS(o0+k_, t1); VS(o1+k_, t2); VS(o2+k_, VD(d, b));  VS(o3+k_, VM(VD(c, t2), half)); VS(o4+k_, a); VS(o5+k_, c); VS(o6+k_, d); } while (0)
for(int m=0;m<2;++m)for(int i0=0;i0<64;i0 += 2*SWB){
const int nx=i0+2*SWB,pf=nx<64 || !m;const float *N=X +(size_t)(nx<64?m*H+nx:H)* s;int n=0;
for(int c=0;c<4;++c)for(int i=i0;i<nx;i += 2,++n){
const float *x=X +(size_t)(m*H+i)* s+c*32,*y=x+64*s,*f=N +(size_t)(n<2*SWB?n:64-2*SWB+n)* s;
for(int g=0;g<2;++g)_Pragma("GCC unroll 8")for(int e=0;e<8;++e){
const float *p=e<4?y+g*s+8*e:x+g*16 +(e & 1)* s +(e & 2)* 4;const int l=g*64+8*e,o=m*8*PANEL+i*64+c*PANEL+l;
if(pf)_Pragma("GCC unroll 2")for(int u=0;u<32;u += 16){PF1(f+l*4+u);PF1(f+l*4+u+q);}
V a=VLU(p),b=VLU(p+256),d=VLU(p+q),t=VLU(p+q+256);
ST7(o,a,b,d,t);p += H;
V a2=VLU(p),b2=VLU(p+256),d2=VLU(p+q),e2=VLU(p+q+256);
if(!m){a2=VD(a2,a);b2=VD(b2,b);d2=VD(d2,d);e2=VD(e2,t);}
ST7(o+4*PANEL,a2,b2,d2,e2);
}
}
}
}
static ATT((NIL,NCL,hot,aligned(64)))void leaves(void){
static const signed char ka[7]={4,3,6,0,1,5,2},kb[7]={3,6,5,0,1,4,2};
for(int n=0;n<7;++n){
float *a=OA[ka[n]],*b=OB[kb[n]],*p=get();
packed256_U0(a,b,p,n<6?OB[kb[n+1]]+ 3*PANEL:NULL,32,POOL.x1[ka[n]],0,0,0);
OP[ka[n]]= p;put(b);put(a);
}
}
FN2 void cmb_keep(float **R){
PDECL
EACH_P(o)_Pragma("GCC unroll 2")for(int k=o;k<o+16;k += 8){QVALS VS(P2+k,q11);VS(P3+k,q12);VS(P4+k,q21);VS(P7+k,q22);}
R[0]= P2;R[1]= P3;R[2]= P4;R[3]= P7;put(P1);put(P5);put(P6);
}
AI void outc(float *c,V v,const int mode){
if(mode == 0)VSU(c,v);
else if(mode == 1)VST(c,VA(v,VLU(c+1024)));
else if(mode == 2)VST(c,v);
else VSU(c,VA(v,VLU(c+1024)));
}
AI void out_(const float *RS q,const float *RS r,const float *RS t,float *RS C,const PD sc,const int dbl,const int two,const int mode){
float w[2][256]BUF;
for(int i=0;i<256;i += 2){const int rb =(i >> 7)* DN +(i & 127)* 32;
if((mode == 1 || mode == 3)&& i<252)for(int g=0;g<2;++g){const float *c=C +(size_t)(i+2+g)* sc+1024;for(int l=0;l<256;l += 16)PF1(c+l);}
for(int s=0;s<8;++s){const int k=rb+CP(s);_Pragma("GCC unroll 4")for(int u=64;u<128;u += 16){PF0(q+k+u);PF0(r+k+u);if(two)PF0(t+k+u);}
_Pragma("GCC unroll 8")for(int x=0;x<64;x += 8){V a=VL(q+k+x);if(dbl)a=VA(a,a);a=VA(a,VL(r+k+x));if(two)a=VA(a,VL(t+k+x));VS(w[x >> 5]+ s*32 +(x & 31),a);}}
for(int g=0;g<2;++g)for(int x=0;x<256;x += 8)outc(C +(size_t)(i+g)* sc+x,VL(w[g]+ x),mode);
}
}
#define OUTK(m)  FN2 void out1_##m(const float *q, const float *r, const float *t, float *C, PD sc) { out_(q, r, t, C, sc, 0, 0, m); }  FN2 void out2_##m(const float *q, const float *r, const float *t, float *C, PD sc) { out_(q, r, t, C, sc, 1, 0, m); }  FN2 void out3_##m(const float *q, const float *r, const float *t, float *C, PD sc) { out_(q, r, t, C, sc, 1, 1, m); }
OUTK(0)OUTK(1)OUTK(2)OUTK(3)
#define BYMODE(f, ...) do { if (mode == 0) f##_0(__VA_ARGS__); else if (mode == 1) f##_1(__VA_ARGS__); else if (mode == 2) f##_2(__VA_ARGS__); else f##_3(__VA_ARGS__); } while (0)
#define LV(K,ia,ib,w,z,nb,q,o) packed256_##K(OA[ia], OB[ib], w, nb, 32, POOL.x1[ia], z, (R ? R + (q) * PBUF : NULL), o);
#define DONE(ia,ib) put(OB[ib]); put(OA[ia]);  
#define OUT(b,q) if (O) { float *c = O + ((q) >> 1) * 256 * sc + ((q) & 1) * 256; const float *r_ = RO + (q) * PBUF, *t_ = RP + (q) * PBUF; if (RP) BYMODE(out3, b, r_, t_, c, sc); else if (dbl) BYMODE(out2, b, r_, t_, c, sc); else BYMODE(out1, b, r_, t_, c, sc); }
#define TW(q) (D ? D + (q) * PBUF : get())
#define RUN(F,K2) static ATT((NIL, NCL, hot, aligned(64))) void leaves_##F(const float *R, float *D, const float *RO, const float *RP, int dbl, float *O, PD sc, int mode) { float *t, *p1, *p5, *u2, *u3;  p1 = get(); LV(U0,5,4,p1,0,OB[5] + 3 * PANEL,0,0) DONE(5,4)  t = TW(0); LV(K2,6,5,t,p1,OB[1] + 3 * PANEL,0,0) OUT(t,0) put(t); DONE(6,5)  u2 = get(); LV(U,1,1,u2,p1,OB[2] + 3 * PANEL,0,0) put(p1); DONE(1,1)  u3 = get(); LV(U,2,2,u3,u2,OB[3] + 3 * PANEL,0,0) DONE(2,2)  t = TW(2); LV(4##F,4,3,t,u3,OB[0] + 3 * PANEL,2,0) OUT(t,2) put(t); DONE(4,3)  p5 = get(); t = TW(3); LV(5##F,0,0,p5,u3,OB[6] + 3 * PANEL,3,t) OUT(t,3) put(u3); put(t); DONE(0,0)  t = TW(1); LV(3##F,3,6,t,u2,NULL,1,p5) OUT(t,1) put(u2); put(p5); put(t); DONE(3,6)  }
RUN(a,U)RUN(b,2b)
FN2 void strassen_finish(float*RS C,float *(*R)[4]){
const PD ldc=2048;
const size_t RD =(size_t)1024*ldc;
for(int i=0;i<512;i++){
float *c11=C +(size_t)i*ldc,*c12=c11+512;
float *c21=c11 +(size_t)512*ldc,*c22=c21+512;
size_t xb =(size_t)i*LD2;
const int qi =(i >> 8)* 2,pr =((i >> 7)& 1)* 8;
const size_t row =(size_t)(i & 127)* 32;
const int pfc =(i<511);
if(pfc){const float *f=c11+ldc,*g=c21+ldc;PF0(f);PF0(f+RD-1024);PF0(f+RD);PF0(g);PF0(g+RD-1024);PF0(g+RD);}/* tcb_dna: next row's pages */
#define FB(ptr, val, xo) do { V p6_ = (val); float *q_ = (ptr) + jk;  V p5_ = VLU(q_ + RD - 1024), u2_ = VA(p6_, VLU(q_)), u3_ = VA(u2_, VLU(q_ + RD));  V xa_ = VL(TOP2.f[0][0] + (xo) + jk); xa_ = VA(xa_, xa_);  V xb_ = VL(TOP2.f[2][0] + (xo) + jk); xb_ = VA(xb_, xb_);  VSU(q_ + RD - 1024, VD(u3_, xa_)); VSU(q_ + RD, VA(u3_, p5_)); VSU(q_, VA(VA(u2_, p5_), xb_)); } while (0)
#define M_(n) VL(m##n + at)
#define FQUAD(C_PTR, XOFF, DECL, PF_M, VAL_EXPR)  for (int h = 0; h < 2; ++h) { DECL;  for (int j = 0; j < 256; j += 16) {  const size_t at0 = CP(pr + (j >> 5)) + row + (j & 31);  if (pfc || h == 0 || j < 128) {  size_t far = (XOFF) + h * 256 + j + 128;  PF_M; PF0(TOP2.f[0][0] + far); PF0(TOP2.f[2][0] + far);  }  for (int k = 0; k < 16; k += 8) { const int jk = h * 256 + j + k; const size_t at = at0 + k; FB(C_PTR, VAL_EXPR, XOFF); }  } }
#define RP(n) const float *const m##n = R[n][qi + h]
FQUAD(c11,xb,
RP(0);RP(5);RP(6);RP(4),
(PF0(m0+at0+64),PF0(m5+at0+64),PF0(m6+at0+64),PF0(m4+at0+64)),
((M_(0)+ M_(5))- M_(6))+ M_(4))
FQUAD(c12,xb+512,RP(2);RP(6),(PF0(m2+at0+64)),M_(2)+ M_(6))
FQUAD(c21,xb +(size_t)512*LD2,RP(1);RP(5),(PF0(m1+at0+64)),M_(1)+ M_(5))
FQUAD(c22,xb +(size_t)512*LD2+512,RP(0);RP(1);RP(2);RP(3),(PF0(m3+at0+64)),
(M_(0)- M_(1))+(M_(2)+ M_(3)))
}
}
AI void a1_rows(const float *RS X,float *const *S,int i,__m256i*peak){
enum{s=2048,h=1024};const PD q =(PD)1024*2048;const V half=_mm256_set1_ps(0.5f);
for(int j=0;j<h;j += H){
const float *x=X +(size_t)i*s+j;const int b=blk(i,j,4),o0=ia(i & 255,(j & 255)+ 64);
float *RS d0=S[b]+ o0,*RS d1=S[16+b]+ o0,*RS d2=S[32+b]+ o0,*RS d3=S[48+b]+ o0;
for(int c=0;c<64;c += 16)_Pragma("GCC unroll 4")for(int e=0;e<8;e += 2){V y[4][2];float *const O_[4]={d0,d1,d2,d3};
_Pragma("GCC unroll 2")for(int g=0;g<2;++g){const float *w=x+c +(e >> 2)* 8+g*s +(e & 2?0:64);
V a_=VLU(w),b_=VLU(w+h),c_=VLU(w+q),d_=VLU(w+q+h),u_=VA(c_,d_),v_=VD(u_,a_);*peak=PVO(*peak,PVO(PVO(PVV(a_),PVV(b_)),PVO(PVV(c_),PVV(d_))));
y[0][g]= u_;y[1][g]= v_;y[2][g]= VD(a_,c_);y[3][g]= VM(VD(b_,v_),half);}
_Pragma("GCC unroll 4")for(int z=0;z<4;++z){VST(O_[z]+ 4*c+e*8,y[z][0]);VST(O_[z]+ 4*c+e*8+8,y[z][1]);}
}
}
}
AI void b1_rows(const float *RS X,float *const *S,int i,__m256i*peak){
V sv[2][16][5];
for(int j=0;j<1024;j += H){
const int ri=i & 255,rt =(j >> 7)& 1,b=blk(i,j,4),m=ri<H?1+rt:0;
const int o =(ri >> 7)* 8*PANEL+rt*4*PANEL +((ri & 63)>> 1)* 128;
const float *x=X +(size_t)i*2048+j;
float *d[4]={S[b]+ o,S[16+b]+ o,S[32+b]+ o,S[48+b]+ o};
#define BP(lo) do { if (m == 1) bpair(x, d, 1, 0, lo, sv,peak); else if (m == 2) bpair(x, d, 2, 1, lo, sv,peak); else if (rt) bpair(x, d, 0, 1, lo, sv,peak); else bpair(x, d, 0, 0, lo, sv,peak); } while (0)
if(i & 64)BP(1);else BP(0);
}
}
AI void b2_rows(const float *RS X,float *const *S,int i){
{
const int ri=i & 255;
const float *x=X +(size_t)i*2048;
for(int bj=0;bj<512;bj += H){
const int b=blk(i,bj,2),up=ri<H &&(bj & H);
const int o0 =(ri >> 7)* 8*PANEL +((ri & 63)>> 1)* 128 +((bj >> 7)& 1)* 4*PANEL +((i & 64)? 0:32);
float *d0=S[b]+ o0,*d1=S[4+b]+ o0,*d2=S[8+b]+ o0,*d3=S[12+b]+ o0;
for(int c=0;c<H;c += 16){
const float *p=x+bj+c,*f=p +(i+5<512?4*2048:0);
PF4x(f);PF4x(f+2048);
V l[2][4],r[2][4];
_Pragma("GCC unroll 2")for(int g=0;g<2;++g){
const float *w=p+g*2048;
S4x(w,l[g]);S4x(w+8,r[g]);
if(up){V e[4];S4x(w-H,e);for(int z=0;z<4;++z)l[g][z]= VD(l[g][z],e[z]);S4x(w-H+8,e);for(int z=0;z<4;++z)r[g][z]= VD(r[g][z],e[z]);}
}
const int k =(c >> 5)* PANEL +((i & 64)? c & 31 :(c & 16)* 4);
if(i & 64){PUTL(k,l[0],r[0]);PUTL(k+64,l[1],r[1]);}
else{PUTL(k,l[0],l[1]);PUTL(k+16,r[0],r[1]);}
}
}
}
}
AI void a7_rows(const float *RS X,float *const *S,float *const *G,int i){
enum{s=2048,q=512*2048,h=512};const V half=_mm256_set1_ps(0.5f);
for(int j=0;j<h;j += H){
const float *x=X +(size_t)i*s+j;
const int b=blk(i,j,2),o0=ia(i & 255,(j & 255)+ 64);
float *RS d0=S[b]+ o0,*RS d1=S[4+b]+ o0,*RS d2=S[8+b]+ o0,*RS d3=S[12+b]+ o0,*RS g1=G[b]+ o0,*RS g2=G[4+b]+ o0,*RS g3=G[8+b]+ o0;
for(int c=0;c<64;c += 16){
if(i+3<512){const float *p_=x+c+2*s;_Pragma("GCC unroll 2")for(int z=0;z<2;++z,p_ += s){PF1(p_);PF1(p_+h);PF1(p_+q);PF1(p_+q+h);PF1(p_+64);PF1(p_+64+h);PF1(p_+64+q);PF1(p_+64+q+h);}}
_Pragma("GCC unroll 4")for(int e=0;e<8;e += 2){V y[7][2];float *const O_[7]={g1,g2,g3,d0,d1,d2,d3};
_Pragma("GCC unroll 2")for(int g=0;g<2;++g){const float *w=x+c +(e >> 2)* 8+g*s +(e & 2?0:64);
V a_=VLU(w),b_=VLU(w+h),c_=VLU(w+q),d_=VLU(w+q+h),u_=VA(c_,d_),v_=VD(u_,a_);
y[0][g]= a_;y[1][g]= b_;y[2][g]= d_;y[3][g]= u_;y[4][g]= v_;y[5][g]= VD(a_,c_);y[6][g]= VM(VD(b_,v_),half);}
_Pragma("GCC unroll 7")for(int z=0;z<7;++z){VST(O_[z]+ 4*c+e*8,y[z][0]);VST(O_[z]+ 4*c+e*8+8,y[z][1]);}
}
}
}
}
#define TB_SIZE (((4*(3*(28*PBUF+8192)+1*(16*PBUF+4096))+2097151)/2097152)*2097152)
static union{struct{float a[3][28*PBUF+8192],b[1][16*PBUF+4096];};char _hp[TB_SIZE];}TOP3 ATT((aligned(2097152)));
SAS(sizeof(TOP3)==TB_SIZE,"pool");
AI void t3(float **S,int side,int z){for(int k=0;k<16;++k)S[k]=(side?TOP3.b[z]: TOP3.a[z])+ k*PBUF +(k >> 2)* 384;}
AI void t3g(float **G,int side,int z){static const short pl[3]={256,512,640};for(int k=0;k<12;++k)G[k]= TOP3.a[z]+ 16*PBUF+4096+768+k*PBUF+pl[k >> 2];}
FN2 void sums_a_top7(const float *RS X,float *const *S){
float *Q[3][16],*G[3][12];for(int z=0;z<3;++z){t3(Q[z],0,z);t3g(G[z],0,z);}
__m256i peak=_mm256_setzero_si256();for(int i=0;i<512;i += 2){a1_rows(X,S,i,&peak);a1_rows(X,S,i+512,&peak);a7_rows(X,Q[0],G[0],i);a7_rows(X+1024,Q[1],G[1],i);a7_rows(X +(size_t)1024*2048+1024,Q[2],G[2],i);}
_mm_sfence();yh_bad|=yh_ov(peak,X,0);
}
FN2 void sums_b_top(const float *RS X,float *const *S){
__m256i peak=_mm256_setzero_si256();for(int i=0;i<512;i += 2){b1_rows(X,S,i,&peak);b1_rows(X,S,i+512,&peak);}
_mm_sfence();yh_bad|=yh_ov(peak,X,1);
}
static int za_,zb_;
static ATT((NIL,NCL))void child(const float *Ar,float(*Ap)[PBUF],const float *Br,float(*Bp)[PBUF],float *C,PD ldc,int mode){
float *S[16],*T[16],*a[16],*b[16];const PD q=512*2048;
if(((uintptr_t)C & 31u)!= 0){if(mode == 2)mode=0;else if(mode == 1)mode=3;}
FL_=NW;FN=0;for(int k=NW-1;k >= 0;--k)FL[FN++]= AR.s.b[k];
for(int k=0;k<16;++k){S[k]= AR.s.b[NW]+ k*PBUF +(k >> 2)* 384;T[k]= S[k]+ 16*PBUF+2048;if(!Ar)a[k]= Ap[k];if(!Br)b[k]= Bp[k];}
if(Ar){t3(S,0,za_);{float *G[12];t3g(G,0,za_);for(int k=0;k<4;++k){a[k]= G[k];a[4+k]= G[4+k];a[12+k]= G[8+k];}opa_in(a);Ar=NULL;}++za_;}else{for(int z=0;z<4;++z)sums_a_pk(a[z],a[4+z],a[8+z],a[12+z],S[z],S[4+z],S[8+z],S[12+z]);opa_in(a);}
if(Br){t3(T,1,0);for(int yi=0;yi<512;yi+=2)b2_rows(Br,T,yi);_mm_mfence();opb_raw(Br);}else{for(int z=0;z<4;++z)sums_b_pk(b[z],b[4+z],b[8+z],b[12+z],T[z],T[4+z],T[8+z],T[12+z]);opb_in(b);}
float *X=AR.s.u1[0],*U2=AR.s.u1[4],*U3=AR.s.u1[8],*P5=AR.s.u1[12];
leaves_a(0,X,0,0,0,0,0,0);
opa_in(a+4);if(Br)opb_raw(Br+q);else opb_in(b+8);
leaves_a(0,0,X,0,0,C,ldc,mode);
opa_in(S+4);opb_in(T+4);leaves_b(X,U2,0,0,0,0,0,0);
opa_in(S+8);opb_in(T+8);leaves_b(U2,U3,0,0,0,0,0,0);
opa_in(a+12);opb_in(T+12);leaves_a(0,0,U3,0,1,C+512*ldc,ldc,mode);
opa_in(S);opb_in(T);leaves_a(0,P5,U3,0,0,C+512*ldc+512,ldc,mode);
opa_in(S+12);if(Br)opb_raw(Br+q+512);else opb_in(b+12);
leaves_a(0,0,U2,P5,1,C+512,ldc,mode);
if(mode == 2 || mode == 1)_mm_sfence();
}
/* saatvik-viniak: the seven level-2 products of the last 1024 product stay as four packed 256 x 256 quadrants
 *(cmb_keep writes them in place,into lines the leaves have just written)and this pass reads that layout.
*Before,a row-major store put each of them into a buffer that had left the caches. Same values,same sums. */
static ATT((NIL))void special(float(*Ap)[PBUF],float(*Bp)[PBUF],float *C){
float *a[16],*b[16],*R[7][4];
for(int k=0;k<16;++k){a[k]= Ap[k];b[k]= Bp[k];}
float **a12=a+4,**a21=a+8,**a22=a+12,**b12=b+4,**b21=b+8,**b22=b+12;
const UN char *po=PS[((uintptr_t)&AR >> 21)& 7];FL_=NB;FN=0;for(int k=42;k >= 0;--k)FL[FN++]= AR.s.b[po[k]];
opa_add(a12,a21);opb_add(b21,b12);leaves();keep_a_add(R[0],a22,a21);opb_cp(b21);leaves();keep_a_cp(R[1],a12);opb_sub(b22,b12);leaves();keep_a_sub(R[2],a22,a12);opb_add(b21,b22);leaves();keep_a_sub(R[3],a,a21);opb_add(b,b12);leaves();keep_a_in(R[4],a21);opb_sub(b,b21);leaves();keep_a_add(R[5],a12,a);opb_in(b12);leaves();cmb_keep(R[6]);
strassen_finish(C,R);
}
static ATT((NIL,NCL))void outer2048(const float *A,const float *B,float *C){
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static int hp;
if(!hp){int saved=errno;hp=1;
#define YHP(k) do{SAS(sizeof(k)%2097152==0,"alignment");(void)madvise(&(k),sizeof(k),MADV_HUGEPAGE);}while(0)
YHP(AR);YHP(TOP2);YHP(TOP3);errno=saved;}
#endif
float *S[64],*T[64],*Xa=TOP2.f[0][0],*Xb=TOP2.f[2][0];
for(int k=0;k<64;++k){S[k]= TOP2.f[k >> 4][k & 15];T[k]= TOP2.f[4 +(k >> 4)][k & 15];}
const float *a12=A+1024,*a22=A +(size_t)1024*2048+1024,*b21=B +(size_t)1024*2048,*b22=b21+1024;
float *c12=C+1024,*c21=C +(size_t)1024*2048,*c22=c21+1024;
za_=zb_=0;sums_a_top7(A,S);sums_b_top(B,T);if(yh_bad)return;
child(A,NULL,B,NULL,c12,2048,2);
child(a12,NULL,b21,NULL,C,2048,1);
child(NULL,TOP2.f[0],NULL,TOP2.f[4],c21,2048,2);
child(NULL,TOP2.f[2],NULL,TOP2.f[6],c22,2048,2);
child(a22,NULL,NULL,TOP2.f[7],Xa,LD2,2);
child(NULL,TOP2.f[3],b22,NULL,Xb,LD2,2);
special(TOP2.f[1],TOP2.f[5],c12);
}
#endif
static __attribute__((always_inline))inline float yh_sum(__m256 x){
 __m128 l=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
 l=_mm_add_ps(l,_mm_movehl_ps(l,l));l=_mm_add_ss(l,_mm_movehdup_ps(l));return _mm_cvtss_f32(l);
}
static __attribute__((noinline,hot))int yh_aligned_rows(const float *p){
 /* Strong correlations can give large absolute addition errors.
    Also bail out for empty or near-empty samples. These screens are
    sufficient to request wider arithmetic, not a forward-error proof. */
 static const unsigned row[10]={0,1031,481,1512,962,1993,255,258,1473,1718};
 for(int r=0;r<5;r++){
    __m256 aa=_mm256_setzero_ps(),bb=aa,ab=aa;
    const float *a=p+row[2*r]*2048,*b=p+row[2*r+1]*2048;
    #pragma GCC unroll 4
    for(int j=0;j<32;j++){
      int k=j*64+8*((j+3*r)&7);
      __m256 u=_mm256_loadu_ps(a+k),v=_mm256_loadu_ps(b+k);
      aa=_mm256_fmadd_ps(u,u,aa);
      bb=_mm256_fmadd_ps(v,v,bb);
      ab=_mm256_fmadd_ps(u,v,ab);
    }
    double x=yh_sum(aa),y=yh_sum(bb),z=yh_sum(ab);
    if(z*z>=0.125*x*y)return 1;
 }
 return 0;
}
static __attribute__((noinline,optimize("no-fast-math")))void wide_gemm(
 const float *aa,const float *bb,float *cc,int m,int n,int k){
 if(m<=0||n<=0)return;
 if(k<=0){memset(cc,0,(size_t)m*n*sizeof(float));return;}
 size_t h=m,w=n,d=k;
 for(size_t i=0;i<h;i+=3){
  size_t j=0;
  if(i+3<=h)for(;j+12<=w;j+=12){
   __m256d z[3][3]={0};
   for(size_t t=0;t<d;t++){
    __m256d v[3];
    for(int b=0;b<3;b++)v[b]=_mm256_cvtps_pd(_mm_loadu_ps(bb+t*w+j+4*b));
    for(int a=0;a<3;a++){
     __m256d u=_mm256_set1_pd((double)aa[(i+a)*d+t]);
     for(int b=0;b<3;b++)z[a][b]=_mm256_fmadd_pd(u,v[b],z[a][b]);
}
}
   for(int a=0;a<3;a++)for(int b=0;b<3;b++)
    _mm_storeu_ps(cc+(i+a)*w+j+4*b,_mm256_cvtpd_ps(z[a][b]));
}
  for(size_t a=i;a<i+3&&a<h;a++)for(size_t b=j;b<w;b++){
   double r=0;
   for(size_t t=0;t<d;t++)r+=(double)aa[a*d+t]*(double)bb[t*w+b];
   cc[a*w+b]=_mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(),_mm_set_sd(r)));
}
}
}
__attribute__((hot,aligned(64)))void challenge_gemm(const float*aa,const float*bb,float*cc,int m,int n,int k){
  unsigned env=_mm_getcsr();
  _mm_setcsr(0x1f80u);
  __asm__ volatile("":::"memory");
  if(m==2048&&n==2048&&k==2048&&!(yh_aligned_rows(aa)||yh_aligned_rows(bb))&&yh_depth(aa,bb)&&!(_mm_getcsr()&31u)){
    outer2048(aa,bb,cc);
    if(__builtin_expect(yh_bad||!yh_dc(cc)||!!(_mm_getcsr()&31u),0)){_mm_mfence();wide_gemm(aa,bb,cc,m,n,k);}
}else wide_gemm(aa,bb,cc,m,n,k);
  __asm__ volatile("":::"memory");
  _mm_setcsr(env);
}
