/* SohaibAli9 (MIT, 2026), Wave 62, on our Wave 48 file. New: both packing passes take 4 rows of the upper 256, then the same 4 of the lower
 * (strips tried first on Violet Turner #35386, MIT), input prefetch follows; finished quarters stream to C in halves. Same arithmetic. */
/* SohaibAli9 (MIT, 2026), Wave 48. Built on coroutinely #40207 (MIT), itself on our #37799. All credits and licenses below are kept. New here:
 * (1) The first product of each 256 leaf is stored without its row and column corrections; later passes over the same rows and columns
 *     add them. Method: kamenlevi #30362, #34571 (MIT), here through our N=2048 file. Two tile kinds (Z6, ZA) add the waiting partial first.
 * (2) That store tile has the searched order of our N=1024 pin file; its groups follow Lexovian #35547, isultanov #34583,
 *     Violet_Turner #35570, Alerdd #34389 and saatvik-viniak #29926 (MIT).
 * (3) Destination lines are fetched with prefetchw, the next B panel into L2, and the outer passes fetch one line ahead.
 * From #40207: whole 2 MB advice for A, B, C on the first call, and the prefetch in first_panel_dual. */
/* SohaibAli9 (MIT, 2026), Wave 27: plain FMA for the last K pair of the add tiles; order, registers and encodings of the last group (Z macros) searched on Milan. */
/* SohaibAli9 (MIT, 2026), Wave 17. Built on Violet Turner #35386 (MIT), itself on our #34438: searched order of the last group, 16 MB arena.
 * Groups and register colors are those of #35386 (live ranges from #34581). Input guard: kamenlevi #31375. Whole-call timing follows tcb_dna. */
/* Violet Turner, MIT. Based on SohaibAli9 #34438. Reassign repeated groups using the #34581 live ranges and older FMA inputs first.  */
/* SohaibAli9 MIT. From sa-n1024-w6-hp (4d74ac96683e). pad L151 32 -> 24. */
/* SohaibAli9 (MIT, 2026), Wave 6. Preserve errno around one-time private arena setup.
 * Credit Praveen #31744, Alerdd #33802, Fieldnote Research #30364 and saatvik-viniak #30721, #29739 (MIT). */
#include <errno.h>
/* SohaibAli9 (MIT, 2026). From kamenlevi #31375, all of whose arithmetic, tiles and guards are kept. New: where the buffers sit. Every pool buffer, both groups of partial results and all eight operand
 * groups get a place and a shift by whole pages from a table (SH), one row per 2 MB position of the arena mod 16 MB. The table comes from an offline search over the logged addresses of all 1372 tile runs: it minimises
 * the lines of A and C that share both the L1 set and the way hash (bits 12..19 with 20..27, after tcb_dna #28125) with the B panel held in L1. Predicted clashes per tile fall from 0.22..0.43 in #31375 to 0.05..0.10.
 * Two more changes: a C that starts on a half cache line is streamed directly (the two half lines at the ends of a row of a quarter are stored normally) instead of going through CT; and inputs that a guard rejects go straight to a
 * tiled classic product in FP64 (kl_plain, from our Wave 1 file; it replaces kl_even, which rescaled the inputs first, and the FP32 blocks of the old kl_plain: both rounded results that are exact). */
/* kamenlevi: N=1024 in the recursive packed layout of the N=2048 entry #28125 by tcb_dna (MIT). New here: (1) A and B are read once and packed once, in a sparse basis: outer quarters a11 a12 S2 a22 and
 * b11 b21 T2 b22, each again as a b v d with v = c+d-a (t = d-b+a). The products P1 P2 P6 use these as they are; then ONE pass in place turns the three used blocks into S1 S4 S3 (T3 T4 T1) for P7 P4 P5 P3.
 * The products have overwritten their operands by then, but linearly: the pass undoes that in registers. So an operand pass moves 4 blocks instead of 7, needs no further buffers, and nothing but C is streamed to memory;
 * (2) order P1 P2 P6 P7 P4 P5 P3 on both levels; (3) no combining pass inside the 512 products: the tiles that finish a quarter of a 256 product add the partial results that wait for it, and each finished quarter
 * is copied to C by rows while it is still in L2; (4) every product is written where the last one was read; no factor 1/2 in the sums. Made from our earlier file, whose streamed B sum pass came from #28809 by Lexovian (after #28741 by
 * saatvik-viniak and #25181 by SohaibAli9, MIT). Upstream credits and license follow. */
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
#define ATT __attribute__
#define CF const float
#define UN unsigned
#define ST_ static ATT((noinline,hot,aligned(256)))
#define UR2 _Pragma("GCC unroll 2")
#define UR3 _Pragma("GCC unroll 3")
#define UR4 _Pragma("GCC unroll 4")
#define BUF ATT((aligned(64)))
/* classic blocked product: packed, 6 x 16 registers, no Strassen, no pairs; runs of 32 steps in float, their sums in double, so that equal terms do not round the same way 1000 times. Any M, N, K; last resort and fallback */
static ATT((noinline)) void kl_plain(CF *A,CF *B,float *C,int M,int N,int K) {
if(M<=0||N<=0)return;
for(int i=0;i<M;i+=4)for(int j=0;j<N;j+=64){
double acc[4][64]={0};
int m=M-i<4?M-i:4,n=N-j<64?N-j:64;
for(int k=0;k<K;k++){
CF *b=B+(size_t)k*N+j;
for(int u=0;u<m;u++){
double a=A[(size_t)(i+u)*K+k];
for(int v=0;v<n;v++)acc[u][v]+=a*b[v];
}
}
for(int u=0;u<m;u++)for(int v=0;v<n;v++)C[(size_t)(i+u)*N+j+v]=(float)acc[u][v];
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
_Static_assert(PBUF % 16==0&&2*DN<=PBUF, "PBUF");
#define SAQ (H * H + 176)
_Static_assert(SAQ % 16==0&&3*SAQ + H*H + 32<=PBUF, "SAQ");
#define LDN 1024
#define NI ATT((noinline))
#define PANEL 4240
_Static_assert(PANEL>=4128&&PANEL % 16==0&&16 * PANEL<=PBUF, "PANEL");
#define AI static inline ATT((always_inline))
#define NH static ATT((noinline,hot,aligned(64)))
#define VL _mm256_load_ps
#define VLU _mm256_loadu_ps
#define VS _mm256_store_ps
#define VST _mm256_stream_ps
#define VA _mm256_add_ps
#define VD _mm256_sub_ps
#define PF0(p) _mm_prefetch((const char *)(p),_MM_HINT_T0)
#define PF1(p) _mm_prefetch((const char *)(p),_MM_HINT_T1)
typedef __m256 V;
#define FM _mm256_fmadd_ps
/* ---- recursive packed layout: every S/T operand lives in leaf format from the moment it is formed ---- */
#define NW 6
#define NB (NW + 33)
#define SHF 32768
static union {
struct {
float xi_[H + 8] BUF;
float ne_[32] BUF;
float ny_[H / 32][32] BUF;
float as_[H * H + 64] BUF;
float x1[7][H + 16] BUF;
float x2[H+8] BUF,x4[H+8] BUF,x3[H+8] BUF,x7[H+8] BUF;
float b[(NB + 8) * PBUF + 16 * SHF + 16384] BUF;
}s;
char _hp[16777216];
}AR ATT((aligned(2097152)));
_Static_assert(sizeof AR.s<=sizeof AR._hp, "arena");
#define POOL (AR.s)
#define xi (AR.s.xi_)
#define ne_buf (AR.s.ne_)
#define ny (AR.s.ny_)
#define A_str2 (AR.s.as_)
static const uint32_t ML_[8] ATT((aligned(32)))={~0u,~0u,~0u,~0u,~0u,0u,~0u,0u};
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
NH void first_panel_dual(float *out,float *panel,float *py,float *bias,CF *a) {
_Pragma("GCC unroll 1")
for (int h=0;h<32;h+=16) {
CF *ap=a,*xp=panel + 32 + 4 * h,*xs=panel + h;
float *yp=py + 32 + 4 * h,*ys=py + h;
#define FPD_B(F1,F2) T5_ROWS(64,"0(%[xp])","64(%[xp])") LDY("0(%[yp])",8) LDY("64(%[yp])",9) SUBY(8,14,10) SUBY(9,15,11) STY(10,"0(%[yp])") STY(11,"64(%[yp])") "vmovaps %%ymm14,%%ymm8\n\tvmovaps %%ymm15,%%ymm9\n\t" T5_ROWS(68,"32(%[xp])","96(%[xp])") LDY("32(%[yp])",12) LDY("96(%[yp])",13) F1 SUBY(12,14,12) SUBY(13,15,13) F2 STY(12,"32(%[yp])") STY(13,"96(%[yp])") T5_STD(0,0) T5_STD(4,256)
uint64_t gc=31;
__asm__ __volatile__(
ZXY(1) ZXY(0) ZXY(2) ZXY(3) ZXY(5) ZXY(4) ZXY(7) ZXY(6)
"jmp 1f\n\t.p2align 6\n\t.nops 24\n\t1:\n\t"
"prefetcht0 1536(%[xp])\n\tprefetcht0 1600(%[xp])\n\tprefetcht0 1536(%[yp])\n\tprefetcht0 1600(%[yp])\n\t"
FPD_B(FNMA(8,14,4) FNMA(9,15,5),FNMA(10,12,6) FNMA(11,13,7))
"addq $512,%[xp]\n\taddq $512,%[yp]\n\taddq $512,%[xs]\n\taddq $512,%[ys]\n\taddq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 2f\n\taddq $96,%[ap]\n\t2:\n\tdecl %k[gc]\n\tjnz 1b\n\t"
FPD_B(,)
"addq $512,%[xs]\n\t"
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
NH void first_panel(float *out,CF *ap,float *dst,float *bias) {
float *d=dst + 32;
unsigned long gc=8;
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
/* tcb_dna: the four 2x32 tiles with a searched instruction order; arithmetic and its order per value are unchanged */
#define l(o,r) "vmovaps " #o "(%rdi),%ymm" #r "\n"
#define b(o,r) "vbroadcastss " #o "(%rcx),%ymm" #r "\n"
#define t(o,r) "vmovaps %ymm" #r "," #o "(%rdx)\n"
#define m(a,b,c) "vfmadd231ps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define a(a,b,c) "vaddps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x(a,b,c) "vmulps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define z(d) "vxorps %xmm" #d ",%xmm" #d ",%xmm" #d "\n"
#define v "{vex3} "
#define d "{disp32} "
#define g(X,Y,V) l(X-192,4)l(X-160,5)a(3,5,6)v a(4,2,7)m(7,6,8)a(5,0,5)a(4,1,4)v d l(X-128,6)l(X-96,7)m(4,5,12)v a(2,6,4)a(7,3,5)m(4,5,9)d b(Y,5)b(Y+32,4)v a(6,1,6)v a(0,7,7)m(7,6,13)v l(X-256,6)m(6,5,10)m(4,6,14)l(X-224,7)m(7,5,11)m(4,7,15)l(X-320,6)l(X-288,7)m(6,4,12)m(6,5,8)m(7,5,9)m(7,4,13)v l(X+64,7)l(X+96,6)v a(7,1,5)v a(2,7,4)a(6,3,7)a(6,0,6)m(5,6,14)l(X+128,5)a(5,1,1)v l(X+160,6)v a(6,0,0)a(6,3,3)d b(Y+4,6)v a(5,2,2)d l(X-32,5)m(4,7,10)m(0,1,15)m(2,3,11)l(X+32,3)v l(X-64,1)b(Y+36,4)b(V+104,0)m(6,1,8)m(1,4,12)m(6,5,9)m(5,4,13)l(X,7)m(6,7,10)b(V+108,1)b(V+76,2)m(7,4,14)m(3,4,15)m(3,6,11)d b(V+72,3)
__asm__(".text\n"
".p2align 7\np128_snbq_:\nadd $320,%rdi\nmov 8(%rsp),%r10\nmov 16(%rsp),%r11\n"z(8)z(12)z(9)z(13)z(10)z(14)z(11)z(15)".byte 0xe9\n.long 1f-.-4\n.fill 36,1,0xcc\n1:\nmovl $8,%eax\n"b(96,0)b(100,1)b(68,2)d b(64,3)"2:\n"g(0,0,0)"4:\n"g(512,8,8)g(1024,16,16)"decl %eax\nje 3f\n"g(1536,24,120)"add $128,%rcx\nadd $2048,%rdi\njmp 2b\n.fill 5,1,0x90\n3:\n"l(1344,4) l(1376,5) v a(5,3,6) a(2,4,7) m(7,6,8) a(5,0,5) a(4,1,4) "prefetcht1 256(%r11)\n" v l(1440,7) v d l(1408,6) m(5,4,12) v a(6,2,4) a(7,3,5) m(5,4,9) a(7,0,7) d b(24,4) b(56,5) "prefetcht1 0(%r11)\n" v a(6,1,6) m(7,6,13) v l(1280,6) m(6,4,10) m(6,5,14) l(1312,6) m(6,4,11) m(6,5,15) v l(1216,6) v l(1248,7) m(6,4,8) m(6,5,12) l(1632,6) m(7,5,13) m(7,4,9) v l(1600,4) a(4,1,7) a(4,2,4) a(6,3,5) v a(0,6,6) m(6,7,14) l(1664,6) "prefetcht1 128(%r11)\n" v a(6,1,1) v l(1696,7) a(0,7,0) v a(7,3,3) d b(28,7) v a(2,6,2) d l(1504,6) m(5,4,10) m(0,1,15) m(2,3,11) b(60,4) l(1472,1) v l(1568,3) b(224,0) m(1,7,8) m(1,4,12) l(1536,2) b(196,5) t(0,8) m(6,4,13) m(6,7,9) m(2,7,10) b(228,1) m(3,4,15) m(3,7,11) d b(192,7) m(2,4,14) l(-14528,4) l(-14496,6) "add $-14336,%rdi\n" v a(4,5,3) v a(6,7,2) a(0,6,6) x(2,3,8) a(4,1,4) "add $128,%rcx\n" v d l(-128,2) l(-96,3) t(128,12) "add $256,%rdx\n" x(6,4,12) "movl $8,%eax\n" a(5,2,4) v t(-224,9) "prefetcht1 384(%r11)\n" a(3,7,6) x(6,4,9) d b(0,4) b(32,6) t(-192,10) v a(2,1,2) a(3,0,3) t(-96,13) x(3,2,13) l(-256,2) v t(-64,14) x(2,4,10) x(2,6,14) v l(-288,3) t(-32,15) l(-224,2) v t(-160,11) x(2,4,11) x(2,6,15) v l(-320,2) m(2,4,8) m(2,6,12) "prefetcht0 0(%r10)\n" m(3,6,13) m(4,3,9) v l(64,4) l(96,6) a(6,7,3) a(4,1,2) v a(4,5,4) a(6,0,6) m(6,2,14) l(128,6) l(160,2) a(6,5,5) a(6,1,1) v a(2,0,0) v a(2,7,7) d b(4,6) d l(-32,2) m(4,3,10) m(7,5,11) m(0,1,15) l(32,3) l(-64,1) "prefetcht0 128(%r10)\n" b(36,4) m(1,6,8) m(4,1,12) l(0,7) m(6,2,9) m(4,2,13) b(104,0) m(3,6,11) m(3,4,15) m(7,6,10) m(7,4,14) b(108,1) b(76,2) d b(72,3)"add $512,%r11\nadd $256,%r10\ndecl %r9d\njne 4b\nret\n"
);
#undef l
#undef g
#undef b
#undef t
#undef m
#undef a
#undef x
#undef z
#undef v
#undef d
void p128_snb_(const float*,const float*,float*,const float*,const float*,unsigned long,const float*);
void p128_snbq_(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,const float*);
#define p128_snb(b,ne,c,nx,l,a,x,i) p128_snb_(b,ne,c,a,x,i,nx)
#define p128_snbq(b,ne,c,qq,nx,l,a,x,i) p128_snbq_(b,ne,c,a,x,i,nx,qq)
#define COMMA_ ,
#define w "%{vex3%} "
#define W4 "%{disp32%} "
/* tcb_dna: tile loops with fixed registers: b rax, a rdx, x rdi, c rsi, ne rcx, next panel r8 (step r11), second output or second fetch rbx,
 * tiles r9, turns r10; accumulators 8..15. The last of the 32 groups is merged with the change to the next tile. */
#define L(B,o,r) "vmovaps " #B "+" #o "(%%rax),%%ymm" #r "\n\t"
#define B(O,o,r) "vbroadcastss " #O "+" #o "(%%rdx),%%ymm" #r "\n\t"
#define BL(O,o,r) BL1(O) B(O,o,r)
#define BL1(O) BL_##O
#define l(o,r) L(1024,o,r)
#define y(o,r) B(24,o,r)
#define n(o,r) R(o,%%rcx,r)
#define f(o) F(t0,o(%%rsi))
#define G_ F(H,(%%r8,%%r11))
#define H_ F(H,(%%r8))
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
#define INC_ "prefetchw (%%rsi)\n\t" "prefetchw 64(%%rsi)\n\t" "prefetchw 128(%%rsi)\n\t" "prefetchw 192(%%rsi)\n\t"
#define T4_(PAD,G,G0,Z) "movl $8,%%r10d\n\tjmp 1f\n\t.p2align 8\n\t.nops 128+" #PAD "\n\t1:\n\t" G0(-512,0) "2:\n\t" G(-512,0,0,8) G(0,8,512,16) G(512,16,1024,24) "decl %%r10d\n\tjz 3f\n\t" G(1024,24,1536,128) "addq $128,%%rdx\n\taddq $2048,%%rax\n\tjmp 2b\n\t.p2align 4,0x90\n\t3:\n\t" Z(1024,24) "addq $-14336,%%rax\n\taddq $128,%%rdx\n\t" EN_(8)
#define EN_(n) "addq $8,%%rdi\n\taddq $256,%%rsi\n\t" QS_ "leaq (%%r8,%%r11,2),%%r8\n\tmovl $" #n ",%%r10d\n\tdecl %%r9d\n\tjnz 1b\n\t"
#define TF_(NAME,INI,LOOP,QA,QV) ST_ void NAME(CF *b,CF *ne,float *c,QA CF *next,int ldb,CF *a,CF *x,unsigned long ic) {register CF *pf __asm__("r8")=next?next:b;register unsigned long st __asm__("r11")=next?(unsigned long)ldb * 4:0,n __asm__("r9")=ic,gc __asm__("r10");CF *q=QV;b+=160;__asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc) : "c"(ne), "r"(st):CLOB16); }
#define G0(X,Y,U,V) L(X,0,6)L(X,32,4)A(6,1,5)A(4,3,7)M(5,7,8)A(6,0,6)L(X,64,5)w L(X,96,7)A(4,2,4)M(6,4,12)A(7,3,6)A(5,1,4)M(6,4,9)B(Y,0,4)B(Y,32,6)A(7,2,7)A(5,0,5)M(7,5,13)L(X,-64,5)L(X,-32,7)M(4,5,10)M(6,5,14)M(6,7,15)M(4,7,11)L(X,-128,7)M(6,7,12)M(4,7,8)L(X,-96,5)M(6,5,13)M(4,5,9)L(X,288,6)L(X,256,7)A(7,0,5)A(6,3,4)A(6,2,6)A(7,1,7)M(5,6,14)L(X,352,5)L(X,320,6)M(4,7,10)A(5,2,7)A(6,0,0)B(Y,36,4)L(X,128,2)A(6,1,1)A(5,3,6)M(7,0,15)M(1,6,11)L(X,160,5)B(Y,4,6)B(V,100,0)B(V,68,1)L(X,192,7)M(2,6,8)M(4,2,12)M(5,6,9)M(4,5,13)M(6,7,10)M(4,7,14)B(V,96,2)L(X,224,7)M(4,7,15)M(6,7,11)B(V,64,3)
#define H0(X,Y) B(Y,100,0)B(Y,68,1)B(Y,96,2)B(Y,64,3)
#define Z0(X,Y) l(0,5)l(32,6)A(1,5,7)A(2,6,4)w A(6,3,6)A(0,5,5)M(5,4,12)l(64,5)l(96,4)M(6,7,8)A(5,1,6)w A(2,4,7)A(0,5,5)A(3,4,4)M(5,7,13)f(448)l(-64,7)M(6,4,9)y(32,5)y(0,4)f(384)M(7,5,14)l(-128,6)M(6,5,12)M(6,4,8)l(-96,6)f(256)M(4,7,10)l(-32,7)M(7,4,11)M(5,7,15)l(288,7)M(6,5,13)M(6,4,9)w A(3,7,4)l(256,6)A(1,6,5)M(4,5,10)A(6,0,6)w l(320,4)f(320)A(4,1,1)l(352,5)w A(2,7,7)w A(3,5,3)w A(0,4,0)W4 y(36,4)M(6,7,14)A(2,5,2)M(1,3,11)l(192,6)w l(160,5)M(4,5,13)y(4,7)M(4,6,14)Q(8,1)l(128,3)S(160,%%rsi,13)M(4,3,12)S(192,%%rsi,14)M(6,7,10)w l(224,6)M(7,3,8)M(4,6,15)M(7,5,9)S(128,%%rsi,12)S(0,%%rsi,8)n(32,3)Q(12,5)S(32,%%rsi,9)M(7,6,11)n(64,4)S(96,%%rsi,11)n(96,6)M(0,2,15)D(1,3,9)n(0,7)D(5,7,12)D(5,3,13)S(64,%%rsi,10)w D(1,4,10)w D(1,6,11)w D(1,7,8)w S(224,%%rsi,15)D(5,6,15)D(5,4,14)
#undef H
#define H t1
#define QS_
TF_(p128_store,IN_ INC_,T4_(16,G0,H0,Z0),,0)
#undef H
#undef QS_
#undef H
#undef QS_
#define AD(n) "addq $256,%%r" #n "\n\t"
#define QP "prefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\t"
#define N(o,r) P(o,%%rsi,r)
#define T(o,r) S(o,%%rsi,r)
#define I(o,r) P(o,%%rbx,r)
#define J(o,r) S(o,%%rbx,r)
#define E(o,r) R(68352+o,%%rbx,r)
#define NN_ N(0,8)N(32,9)N(64,10)N(96,11)N(128,12)N(160,13)N(192,14)N(224,15)
#define O(o,r) S(68352+o,%%rsi,r)
#define Su(o,r) S(68352+o,%%rbx,r)
#define Pz(o,r) P(o,%%r12,r)
#define So(o,r) S(o,%%r13,r)
#define G2(X,Y,U,V) L(X,0,5)L(X,32,7)A(5,1,4)A(7,3,6)M(4,6,8)A(5,2,5)A(7,0,4)L(X,64,6)L(X,96,7)M(5,4,12)A(7,3,5)A(6,1,4)M(5,4,9)B(Y,0,4)B(Y,32,5)A(7,0,7)A(6,2,6)M(7,6,13)L(X,-64,6)L(X,-32,7)M(5,6,14)M(4,6,10)M(5,7,15)M(4,7,11)L(X,-128,6)L(X,-96,7)M(5,6,12)M(4,6,8)M(4,7,9)M(5,7,13)L(X,256,5)A(5,2,4)A(5,1,7)L(X,288,6)w A(6,3,5)A(6,0,6)M(4,6,14)M(7,5,10)L(X,352,5)L(X,320,6)w A(5,0,7)A(6,2,0)B(Y,36,4)L(X,128,2)A(6,1,1)A(5,3,6)M(1,6,11)M(7,0,15)L(X,160,5)B(Y,4,6)B(V,96,0)B(V,68,1)L(X,192,7)M(2,6,8)M(4,2,12)M(5,6,9)M(4,5,13)M(4,7,14)M(6,7,10)B(V,100,2)L(X,224,7)M(6,7,11)M(4,7,15)B(V,64,3)
#define H2(X,Y) B(Y,96,0)B(Y,68,1)B(Y,100,2)B(Y,64,3)
#undef H
#define H t1
#define QS_
#define Z2(X,Y) l(0,6)f(320)w l(64,4)w l(320,5)w l(256,7)M(0,4,13)f(256)M(3,6,8)M(5,0,15)N(160,13)M(4,3,9)M(3,5,11)l(32,5)w l(96,4)M(0,7,14)w N(0,8)M(6,0,12)M(7,3,10)l(352,0)M(2,5,12)N(192,14)M(5,1,8)w N(128,12)M(4,1,9)f(384)M(2,4,13)w N(32,9)l(288,4)M(1,4,10)M(0,2,15)y(0,3)w l(-128,7)y(36,6)y(32,5)M(3,7,8)G_ M(1,0,11)y(4,1)f(448)w N(64,10)w l(-96,0)H_ M(5,7,12)w l(-32,7)M(7,3,11)M(0,5,13)M(3,0,9)l(-64,0)M(5,7,15)M(3,0,10)w l(224,7)M(5,0,14)w l(160,0)w l(128,5)M(5,6,12)N(96,11)M(6,0,13)N(224,15)M(1,5,8)w l(192,5)M(1,5,10)Q(8,3)M(6,7,15)M(6,5,14)w n(0,6)M(1,7,11)M(0,1,9)w n(96,5)T(32,9)n(64,7)w n(32,0)T(128,12)T(64,10)Q(12,1)D(3,0,9)w T(96,11)T(224,15)D(3,5,11)w D(1,6,12)w T(160,13)T(0,8)M(4,2,14)w D(1,5,15)w D(3,6,8)w T(192,14)D(3,7,10)D(1,0,13)w D(1,7,14)
TF_(p128_addU0,IN_ INC_,T4_(13,G2,H2,Z2),,0)
/* kamenlevi: finishing tiles. No combining pass is left inside the 512 products: the tile that finishes a quarter of a 256 product adds the partial results that wait for it.
 * r12: partial result of the same 512 product, r15: one level up, both in the layout of the product. U: + partial (P6 + P1 = U2, P7 + U2 = U3; P2 + P1 and P4 + U3 are finished quarters);
 * 5: kept, + U3, to r13; 3: + U2 + P5; a: nothing, b: + the partial result one level up. Adding partial results in the tiles comes from our 512 kernel of the same day. */
#define TG_(NAME,INI,LOOP,QA,QV) ST_ void NAME(CF *b,CF *ne,float *c,QA CF *next,int ldb,CF *a,CF *x,unsigned long ic,CF *z,CF *rr,float *o) {register CF *pf __asm__("r8")=next?next:b;register unsigned long st __asm__("r11")=next?(unsigned long)ldb * 4:0,n __asm__("r9")=ic,gc __asm__("r10");CF *q=QV;b+=160;register CF *z_ __asm__("r12")=z,*r_ __asm__("r15")=rr;register float *o_ __asm__("r13")=o;__asm__ __volatile__(INI LOOP : "+a"(b), "+d"(a), "+D"(x), "+S"(c), "+b"(q), "+r"(pf), "+r"(n), "=&r"(gc), "+r"(z_), "+r"(r_), "+r"(o_) : "c"(ne), "r"(st):CLOB16); }
#undef QS_
#define QS_ AD(12) QP "nop\n\t"
#define Z5(X,Y) w l(64,6)l(0,7)f(384)M(6,0,13)M(0,7,12)l(320,4)w l(-64,5)M(7,3,8)w N(160,13)l(256,7)Pz(0,8)f(256)M(3,4,11)M(7,3,10)M(3,6,9)l(32,3)N(128,12)M(3,2,12)N(32,9)w l(96,6)M(2,6,13)M(0,4,15)y(0,4)M(1,6,9)M(7,0,14)l(288,6)M(2,6,14)M(1,3,8)Pz(128,12)Pz(160,13)M(6,1,10)N(0,8)l(352,6)f(448)M(1,6,11)N(64,10)H_ l(-96,3)w N(192,14)Pz(32,9)Pz(64,10)W4 y(32,7)W4 y(36,0)M(3,4,9)w l(-128,1)f(320)M(2,6,15)Pz(192,14)Pz(224,15)y(4,6)M(3,7,13)M(1,7,12)M(5,7,14)M(4,1,8)M(4,5,10)l(128,5)Pz(96,11)w N(96,11)l(-32,3)G_ M(5,0,12)l(160,1)w N(224,15)M(4,3,11)M(1,6,9)Q(12,2)T(32,9)w n(0,4)M(1,0,13)w l(192,1)M(6,5,8)w T(160,13)M(6,1,10)M(7,3,15)Q(8,5)l(224,7)T(0,8)n(64,3)T(64,10)M(6,7,11)M(0,1,14)w n(32,6)w n(96,1)D(5,6,9)w T(128,12)T(96,11)w T(192,14)D(5,4,8)w D(5,1,11)D(2,3,14)w D(5,3,10)w D(2,6,13)D(2,4,12)M(7,0,15)w T(224,15)D(2,1,15)
TG_(p128_addU,IN_ INC_,T4_(13,G2,H2,Z5),,0)
#undef QS_
#define QS_ AD(12)AD(13) QP
#define Z8(X,Y) w l(256,5)l(64,6)f(320)w l(0,7)M(7,3,8)M(3,6,9)l(320,4)M(0,6,13)f(256)l(32,6)M(7,0,12)l(96,7)w N(128,12)M(5,3,10)M(3,4,11)M(7,1,9)M(4,0,15)M(6,2,12)M(2,7,13)w l(352,3)N(0,8)l(288,4)N(32,9)w N(160,13)y(32,7)M(4,1,10)M(4,2,14)f(384)W4 y(0,4)f(448)N(64,10)w N(192,14)M(0,5,14)y(36,5)M(1,3,11)l(-96,0)M(2,3,15)M(6,1,8)y(4,3)G_ H_ l(-128,6)w l(-64,2)M(0,4,9)M(0,7,13)l(160,1)l(-32,0)M(6,7,12)M(4,6,8)M(7,2,14)M(2,4,10)w N(96,11)l(128,2)M(1,3,9)M(3,2,8)w N(224,15)Q(8,6)M(1,5,13)M(7,0,15)M(5,2,12)w l(224,7)l(192,1)M(5,1,14)M(3,1,10)w T(0,8)M(5,7,15)w n(32,1)M(4,0,11)W4 Q(12,5)Pz(0,8)Pb(0,8)n(0,4)So(0,8)T(128,12)Pz(128,12)T(32,9)Pz(32,9)Pb(128,12)Pb(32,9)M(3,7,11)T(160,13)Pz(160,13)w D(6,4,8)So(32,9)Pb(160,13)n(96,3)n(64,0)So(128,12)So(160,13)w T(64,10)Pz(64,10)T(224,15)T(192,14)Pb(64,10)Pb(192,14)w D(5,1,13)w T(96,11)Pz(96,11)D(6,1,9)So(64,10)Pb(96,11)D(5,4,12)Pz(192,14)So(96,11)So(192,14)w D(5,0,14)Pb(224,15)Pz(224,15)D(6,3,11)So(224,15)D(6,0,10)D(5,3,15)
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r)
TG_(p128_add5a,IN_ INC_,T4_(13,G2,H2,Z8),,0)
#undef QS_
#define QS_ AD(12)AD(13) QP
#define Z7(X,Y) Ra(0,4)Pz(0,4)l(64,5)M(0,5,13)l(0,6)f(384)M(6,0,12)Pb(0,4)l(256,7)M(5,3,9)N(160,13)Ra(128,5)M(3,7,10)M(6,3,8)l(320,6)A(4,8,8)M(7,0,14)Ra(32,7)Pz(128,5)M(6,3,11)M(0,6,15)Ra(160,0)Pb(160,0)Pz(160,0)N(96,11)N(128,12)N(0,8)l(96,3)l(288,6)Pz(32,7)M(3,2,13)Pb(128,5)l(32,4)M(1,3,9)Ra(64,3)w A(5,12,12)M(4,2,12)Ra(192,5)w A(0,13,13)Pb(192,5)l(352,0)Pb(32,7)Pb(64,3)Pz(192,5)M(6,2,14)f(448)M(0,2,15)M(4,1,8)N(64,10)Pz(64,3)w A(7,9,9)M(1,0,11)y(32,4)N(224,15)Ra(224,7)w N(192,14)Pz(224,7)w l(-128,0)Ra(96,2)Pb(224,7)A(14,5,14)M(1,6,10)y(0,1)w l(-96,5)f(256)M(1,5,9)M(5,4,13)Pz(96,2)y(36,5)y(4,6)N(32,9)Pb(96,2)H_ M(1,0,8)A(2,11,11)f(320)w A(3,10,10)l(-64,2)M(0,4,12)M(4,2,14)w l(160,3)A(15,7,15)l(192,0)M(3,5,13)M(1,2,10)G_ l(-32,7)l(128,2)M(2,6,8)M(7,1,11)Q(8,1)T(0,8)M(6,3,9)T(160,13)M(5,2,12)w n(0,2)l(224,3)M(7,4,15)w T(128,12)Q(12,7)n(32,4)M(0,5,14)w D(1,2,8)M(6,0,10)T(32,9)M(6,3,11)n(64,6)D(1,4,9)w T(192,14)M(5,3,15)D(7,4,13)w T(64,10)w n(96,3)T(96,11)D(7,6,14)D(7,2,12)D(1,3,11)w D(1,6,10)w T(224,15)D(7,3,15)
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r13,r)
#define Ra(o,r) R(o,%%r13,r)
#define Pb(o,r)
TG_(p128_add3a,IN_ INC_,T4_(13,G2,H2,Z7),,0)
#undef QS_
#define QS_ AD(12)AD(15) QP
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r)
TG_(p128_add2b,IN_ INC_,T4_(13,G2,H2,Z7),,0)
#undef QS_
#define QS_ AD(12)AD(15)AD(13) QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r) P(o,%%r15,r)
TG_(p128_add5b,IN_ INC_,T4_(13,G2,H2,Z8),,0)
#undef QS_
#define QS_ AD(12)AD(15)AD(13) QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r) P(o,%%r13,r)
TG_(p128_add3b,IN_ INC_,T4_(13,G2,H2,Z7),,0)
#undef H
#undef QS_
#define G3(X,Y,U,V) w L(X,0,6)w L(X,32,4)A(6,1,5)w A(4,3,7)A(4,0,4)A(6,2,6)M(5,7,8)w L(X,64,7)L(X,96,5)M(4,6,12)A(5,3,4)w A(7,1,6)M(4,6,9)A(5,0,5)BL(Y,0,4)B(Y,32,6)w A(7,2,7)M(5,7,13)L(X,-64,5)L(X,-32,7)M(4,5,10)M(6,5,14)M(6,7,15)M(4,7,11)L(X,-128,7)M(6,7,12)M(4,7,8)L(X,-96,5)M(4,5,9)M(6,5,13)w L(X,256,7)w A(7,1,5)A(7,2,4)w L(X,288,6)A(6,0,7)w A(6,3,6)M(5,6,10)w L(X,320,5)L(X,352,6)w A(6,3,3)A(6,0,6)M(4,7,14)B(V,96,0)w L(X,128,4)A(5,2,7)A(5,1,2)M(6,7,15)M(3,2,11)L(X,160,3)B(Y,4,5)B(V,68,1)L(X,192,6)B(Y,36,7)M(4,5,8)M(4,7,12)M(3,5,9)M(3,7,13)M(5,6,10)B(V,100,2)L(X,224,3)M(6,7,14)M(7,3,15)M(5,3,11)B(V,64,3)
#define H3(X,Y) B(Y,96,0)B(Y,68,1)B(Y,100,2)B(Y,64,3)
#undef H
#define H t1
#define QS_ "addq $256,%%rbx\n\t"
#define Z3(X,Y) l(64,4)l(32,6)l(0,7)M(0,4,13)M(7,3,8)l(96,5)M(3,4,9)N(0,8)l(320,4)M(0,7,12)M(2,6,12)N(128,12)l(256,7)M(6,1,8)M(4,0,15)M(0,7,14)M(5,1,9)y(0,6)l(288,0)M(2,5,13)l(352,5)N(32,9)M(3,7,10)M(4,3,11)M(5,2,15)l(-128,4)M(0,1,10)M(2,0,14)M(1,5,11)M(4,6,8)w l(-64,7)y(4,5)y(36,2)N(64,10)w l(-96,0)y(32,3)N(192,14)l(224,1)G_ M(4,3,12)M(3,7,14)M(0,3,13)l(128,4)N(96,11)N(160,13)M(7,6,10)l(-32,7)N(224,15)M(4,5,8)M(7,3,15)M(2,4,12)E(0,3)M(7,6,11)E(128,4)w l(192,7)M(6,0,9)l(160,0)E(32,6)M(5,0,9)M(1,2,15)M(1,5,11)M(0,2,13)M(5,7,10)A(6,9,5)M(2,7,14)w E(160,2)A(4,12,7)A(2,13,0)O(32,5)A(3,8,1)O(0,1)I(32,9)E(96,5)w I(0,8)E(192,1)O(128,7)w O(160,0)w A(3,8,7)E(64,3)H_ I(128,12)A(1,14,0)J(32,9)A(9,6,6)Su(32,6)A(4,12,4)I(192,14)Su(0,7)J(128,12)w E(224,6)I(160,13)w Su(128,4)O(192,0)A(6,15,4)w A(5,11,7)I(96,11)A(3,10,0)I(224,15)A(2,13,2)A(1,14,1)O(64,0)n(0,0)I(64,10)Su(160,2)Q(8,2)Su(192,1)A(3,10,3)n(32,1)w O(224,4)J(192,14)D(2,1,9)J(160,13)Su(64,3)W4 Q(12,3)n(64,4)D(3,0,12)J(0,8)A(5,11,5)w D(2,0,8)D(3,4,14)A(6,15,6)n(96,0)J(224,15)D(3,1,13)J(96,11)D(2,0,11)J(64,10)Su(224,6)O(96,7)D(3,0,15)Su(96,5)D(2,4,10)
TF_(p128_u3U0,IN_,T4_(20,G3,H3,Z3),float *d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12) QP "nop\n\t"
#define Z6(X,Y) l(96,7)l(64,6)M(7,2,13)l(32,5)w l(0,4)M(3,6,9)M(1,5,8)M(4,3,8)M(4,0,12)l(352,4)M(2,5,12)M(0,6,13)M(1,7,9)l(256,7)l(320,6)M(0,6,15)M(4,2,15)w l(288,5)M(4,1,11)M(7,0,14)M(1,5,10)y(32,1)W4 y(0,0)M(3,6,11)M(7,3,10)y(36,7)M(2,5,14)w l(-128,3)G_ y(4,5)l(-96,4)H_ l(-64,6)M(3,0,8)M(4,1,13)l(128,2)M(0,4,9)M(1,6,14)l(-32,4)M(1,3,12)w l(160,3)M(3,5,9)M(3,7,13)M(6,0,10)M(4,0,11)E(32,3)M(2,5,8)l(192,0)M(7,2,12)w l(224,6)M(1,4,15)A(3,9,1)M(7,0,14)E(160,2)M(5,6,11)M(7,6,15)O(32,1)E(0,7)M(5,0,10)w E(128,0)A(0,12,6)A(2,13,1)O(160,1)A(7,8,1)I(0,8)w I(128,12)I(160,13)O(128,6)O(0,1)J(160,13)w I(32,9)A(8,7,1)J(128,12)A(0,12,0)A(2,13,2)A(9,3,7)Pz(0,1)J(32,9)Pz(128,0)E(96,4)Pz(32,7)Su(0,1)E(192,1)A(1,14,3)Su(128,0)Pz(160,2)w Su(32,7)E(64,0)w Su(160,2)I(192,14)E(224,7)A(10,0,2)A(4,11,5)w A(7,15,6)I(96,11)w O(224,6)O(192,3)I(64,10)w I(224,15)A(0,10,3)w O(96,5)A(7,15,6)O(64,2)Q(8,7)Q(12,2)A(1,14,1)Pz(224,6)Pz(64,3)Pz(96,4)w J(0,8)w A(4,11,4)Pz(192,1)n(96,5)n(32,0)w Su(96,4)n(0,4)D(2,4,12)N(384,12)Su(192,1)J(96,11)J(192,14)w Su(64,3)w J(64,10)w D(7,0,9)N(288,9)n(64,1)w D(2,0,13)N(416,13)D(7,5,11)N(352,11)D(7,1,10)N(320,10)w D(7,4,8)N(256,8)D(2,1,14)N(448,14)Su(224,6)J(224,15)D(2,5,15)N(480,15)
TG_(p128_u3U,IN_ NN_,T4_(20,G3,H3,Z6),float *d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(13) QP
#define ZA(X,Y) l(64,6)w l(0,4)l(32,7)M(6,0,13)M(4,3,8)M(7,1,8)l(96,5)M(0,4,12)M(2,7,12)M(6,3,9)l(288,4)M(1,5,9)M(5,2,13)l(320,5)M(3,5,11)l(256,7)w l(352,6)M(0,5,15)M(1,6,11)y(0,5)M(1,4,10)y(36,1)M(0,7,14)M(2,6,15)y(32,6)M(7,3,10)M(4,2,14)H_ l(160,2)y(4,4)G_ l(-96,7)l(-128,3)M(7,6,13)w E(32,0)M(5,3,8)M(5,7,9)M(6,3,12)l(128,7)l(-64,3)M(6,3,14)M(5,3,10)l(-32,3)M(3,5,11)l(224,5)M(3,6,15)w l(192,3)E(0,6)M(3,4,10)M(4,7,8)M(5,1,15)M(2,1,13)M(1,3,14)M(7,1,12)M(4,2,9)E(128,7)A(12,7,2)A(9,0,3)w E(160,1)M(5,4,11)A(13,1,5)A(6,8,4)I(0,8)O(160,5)J(0,8)Q(8,5)A(6,8,6)w O(0,4)E(192,4)w Su(0,6)I(32,9)I(160,13)w I(128,12)w J(32,9)J(160,13)A(1,13,1)A(7,12,7)Su(160,1)Pb(0,6)Su(128,7)A(9,0,0)Pz(160,1)Pb(128,7)Pz(128,7)Su(32,0)So(128,7)Pb(32,0)Pz(32,0)w O(128,2)So(32,0)Pb(160,1)J(128,12)E(64,0)A(10,0,2)E(224,7)Pz(0,6)O(32,3)So(160,1)E(96,3)A(3,11,1)w I(64,10)O(96,1)O(64,2)A(14,4,2)A(7,15,1)I(224,15)w J(224,15)A(0,10,0)I(192,14)w J(192,14)A(4,14,4)I(96,11)O(192,2)Su(64,0)w n(64,2)A(3,11,3)A(7,15,7)So(0,6)w J(96,11)Pz(64,0)Su(192,4)Su(224,7)w Su(96,3)n(32,6)Pz(192,4)Pb(192,4)Pb(64,0)So(192,4)Q(12,4)Pz(224,7)So(64,0)n(96,0)D(4,6,13)N(416,13)w O(224,1)Pb(224,7)Pb(96,3)J(64,10)n(0,1)w D(5,6,9)N(288,9)So(224,7)D(5,0,11)N(352,11)D(5,2,10)N(320,10)Pz(96,3)D(4,0,15)N(480,15)So(96,3)D(4,1,12)N(384,12)w D(4,2,14)N(448,14)w D(5,1,8)N(256,8)
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r)
TG_(p128_u35a,IN_ NN_,T4_(20,G3,H3,ZA),float *d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(13) QP
#define Z9(X,Y) l(0,7)l(32,6)l(96,4)l(64,5)M(7,0,12)M(7,3,8)M(1,4,9)M(2,6,12)w l(320,7)M(0,5,13)w N(0,8)M(3,5,9)M(0,7,15)M(2,4,13)w l(256,4)M(4,0,14)N(128,12)l(288,5)y(0,0)w N(160,13)M(5,1,10)N(32,9)M(6,1,8)l(352,6)M(6,1,11)y(32,1)M(3,4,10)M(5,2,14)M(2,6,15)y(36,4)M(3,7,11)H_ N(64,10)G_ l(-64,3)l(-128,5)w N(192,14)l(-96,6)N(96,11)M(5,0,8)M(3,0,10)M(1,3,14)N(224,15)l(128,3)M(1,6,13)l(-32,7)y(4,2)M(7,1,15)M(1,5,12)l(160,5)M(6,0,9)E(32,6)l(192,1)M(2,5,9)M(4,3,12)M(0,7,11)l(224,7)M(3,2,8)M(1,2,10)M(5,4,13)E(128,5)w E(0,0)M(7,2,11)A(0,8,2)M(4,1,14)A(12,5,3)w O(0,2)I(0,8)A(9,6,2)O(128,3)E(160,1)O(32,2)w I(128,12)w A(1,13,3)I(160,13)O(160,3)J(0,8)I(32,9)w J(128,12)M(4,7,15)w A(0,8,7)A(1,13,1)A(6,9,6)J(32,9)Pb(0,7)Pb(32,6)Pb(160,1)Pz(0,7)J(160,13)Pa(0,7)Pb(128,5)Su(0,7)Pz(128,5)A(12,5,5)Pa(128,5)Pz(160,1)Pz(32,6)Pa(160,1)Su(128,5)w Su(160,1)Pa(32,6)E(224,3)E(96,2)E(64,5)w E(192,4)w A(5,10,7)w O(64,7)Su(32,6)A(2,11,1)A(4,14,0)O(96,1)A(15,3,1)I(192,14)I(64,10)Q(8,7)A(5,10,5)O(224,1)Pa(64,5)w I(96,11)J(64,10)A(14,4,4)Pz(192,4)I(224,15)w J(96,11)Pb(64,5)Pz(96,2)A(3,15,3)Pa(224,3)Pb(224,3)A(11,2,2)Pa(192,4)Pz(64,5)Pb(192,4)w J(224,15)O(192,0)n(96,0)w Su(192,4)J(192,14)Pa(96,2)Pb(96,2)Pz(224,3)Su(96,2)n(64,1)Q(12,6)Su(224,3)w D(6,1,14)Su(64,5)D(6,0,15)w D(7,1,10)n(32,3)w n(0,2)D(6,3,13)D(7,0,11)D(7,2,8)D(7,3,9)D(6,2,12)
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r13,r)
#define Ra(o,r) R(o,%%r13,r)
#define Pb(o,r)
TG_(p128_u33a,IN_,T4_(20,G3,H3,Z9),float *d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(15) QP
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r)
TG_(p128_u32b,IN_,T4_(20,G3,H3,Z9),float *d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(15)AD(13) QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r) P(o,%%r15,r)
TG_(p128_u35b,IN_ NN_,T4_(20,G3,H3,ZA),float *d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(15)AD(13) QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r) P(o,%%r13,r)
TG_(p128_u33b,IN_,T4_(20,G3,H3,Z9),float *d COMMA_,d)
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
#undef w
static inline void sa_finish(float *dst,V a,V b) {
V t=VA(a,b);
__m128 l=_mm_add_ps(_mm256_castps256_ps128(t),_mm256_extractf128_ps(t,1));
_mm_storel_pi((__m64 *)dst,_mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}
static inline void sa_twins(float *dst,float *other,V p,V q) {
__m128 a=_mm_add_ps(_mm256_castps256_ps128(p),_mm256_extractf128_ps(p,1));
__m128 b=_mm_add_ps(_mm256_castps256_ps128(q),_mm256_extractf128_ps(q,1));
__m128 sums=_mm_add_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
_mm_storel_pi((__m64 *)dst,sums);
_mm_storeh_pi((__m64 *)other,sums);
}
static inline V sa_dot(V a,V b,V c) {
return FM(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
#define SHUF_M(r0,r1,t0,t1,op,d) "vshufps $0x88,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t0 "\n\tvshufps $0xdd,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t1 "\n\tvandps (%[msk]),%%ymm" #t0 ",%%ymm" #t0 "\n\tvandps (%[msk]),%%ymm" #t1 ",%%ymm" #t1 "\n\t" op " %%ymm" #t1 ",%%ymm" #t0 ",%%ymm" #d "\n\t"
#define SAS_B(O,SM) LDY(#O "+64(%[c])",4) LDY(#O "+96(%[c])",5) LDY(#O "+64(%[b])",6) LDY(#O "+96(%[b])",7) SM(4,5,14,15,"vfmadd231ps",3) ADDY(4,6,8) ADDY(5,7,9) LDY(#O "+64(%[a])",10) LDY(#O "+96(%[a])",11) SUBY(6,10,6) SUBY(7,11,7) STY(6,#O "+64(%[b])") STY(7,#O "+96(%[b])") STY(8,#O "+64(%[a])") STY(9,#O "+96(%[a])") SHUF_OP(6,7,14,15,"vfmadd231ps",0) SUBY(10,8,10) SUBY(11,9,11) STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") SHUF_OP(8,9,14,15,"vfmadd231ps",1) SM(10,11,14,15,"vfmadd231ps",2) LDY(#O "+0(%[b])",4) LDY(#O "+0(%[a])",5) LDY(#O "+32(%[b])",7) LDY(#O "+32(%[a])",8) "vaddps " #O "+0(%[c]),%%ymm4,%%ymm6\n\tvaddps " #O "+32(%[c]),%%ymm7,%%ymm9\n\t" SUBY(4,5,4) SUBY(7,8,7) STY(4,#O "+0(%[b])") STY(7,#O "+32(%[b])") STY(6,#O "+0(%[a])") STY(9,#O "+32(%[a])") SUBY(5,6,6) SUBY(8,9,9) STY(6,#O "+0(%[as])") STY(9,#O "+32(%[as])")
NH void sa_s312(float *restrict a,float *restrict b,CF *restrict c) {
float *as=A_str2,*x7=POOL.x7,*x3=POOL.x3,*xp=xi,*x4=POOL.x4;
unsigned long rc=64,kc=0;
__asm__ __volatile__(
".p2align 5\n\t1:\n\t" ZXY(0) ZXY(1) ZXY(2) ZXY(3)
"movl $3,%k[kc]\n\t.p2align 6\n\t.nops 32\n\t2:\n\t"
SAS_B(0,SHUF_OP) SAS_B(128,SHUF_OP)
"addq $256,%[a]\n\taddq $256,%[b]\n\taddq $256,%[c]\n\taddq $256,%[as]\n\tdecl %k[kc]\n\tjnz 2b\n\t"
SAS_B(0,SHUF_OP) SAS_B(128,SHUF_M)
"addq $256,%[a]\n\taddq $256,%[b]\n\taddq $256,%[c]\n\taddq $256,%[as]\n\t"
HRED(0,1,4,5,6,7,x7,x3) HRED(2,3,4,5,6,7,xp,x4)
"addq $8,%[x7]\n\taddq $8,%[x3]\n\taddq $8,%[xp]\n\taddq $8,%[x4]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
: [a]"+&r"(a),[b]"+&r"(b),[c]"+&r"(c),[as]"+&r"(as),[x7]"+&r"(x7),[x3]"+&r"(x3),[xp]"+&r"(xp),[x4]"+&r"(x4),[rc]"+&r"(rc),[kc]"+&r"(kc)
: [msk]"r"(ML_):CLOB16);
}
#define SAT_B(O,P,Q,M,SM) LDY(#O "+64(%[a])",8) LDY(#O "+96(%[a])",9) "vsubps " #O "+64(%[as]),%%ymm8,%%ymm10\n\tvsubps " #O "+96(%[as]),%%ymm9,%%ymm11\n\t" STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") SM(8,9,12,13,M,P) SM(10,11,14,15,M,Q) LDY(#O "+0(%[a])",8) LDY(#O "+32(%[a])",9) "vsubps " #O "+0(%[as]),%%ymm8,%%ymm8\n\tvsubps " #O "+32(%[as]),%%ymm9,%%ymm9\n\t" STY(8,#O "+0(%[as])") STY(9,#O "+32(%[as])")
NH void sa_tail(CF *restrict a12) {
float *as=A_str2,*x2=POOL.x2,*xp=xi;
unsigned long rc=64;
__asm__ __volatile__(
".p2align 6\n\t.nops 32\n\t1:\n\t"
SAT_B(0,0,4,"vmulps",SHUF_OP) SAT_B(128,1,5,"vmulps",SHUF_OP) SAT_B(256,2,6,"vmulps",SHUF_OP) SAT_B(384,3,7,"vmulps",SHUF_OP)
SAT_B(512,0,4,"vfmadd231ps",SHUF_OP) SAT_B(640,1,5,"vfmadd231ps",SHUF_OP) SAT_B(768,2,6,"vfmadd231ps",SHUF_OP) SAT_B(896,3,7,"vfmadd231ps",SHUF_M)
ADDY(1,0,0) ADDY(3,2,2) ADDY(2,0,0) ADDY(5,4,4) ADDY(7,6,6) ADDY(6,4,4)
HRED(0,4,8,9,10,11,x2,xp)
"addq $1024,%[a]\n\taddq $1024,%[as]\n\taddq $8,%[x2]\n\taddq $8,%[xp]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
: [a]"+&r"(a12),[as]"+&r"(as),[x2]"+&r"(x2),[xp]"+&r"(xp),[rc]"+&r"(rc)
: [msk]"r"(ML_):CLOB16);
}
#define DOT7_LOAD(O,I) LDY(#O "(%[x],%[" #I "])",10) LDY("32+" #O "(%[x],%[" #I "])",11)
#define DOT7_DIFF(O,I,L) "vsubps " #O "(%[" #L "],%[" #I "]),%%ymm10,%%ymm10\n\tvsubps 32+" #O "(%[" #L "],%[" #I "]),%%ymm11,%%ymm11\n\t" STY(10,#O "(%[" #L "],%[" #I "])") STY(11,"32+" #O "(%[" #L "],%[" #I "])")
#define DOT7_PLAIN(O,D) DOT7_LOAD(O,i) BC(#D "(%[a])",12) BC("32+" #D "(%[a])",13) DOT7_DIFF(O,i,y) DOT7_DIFF(O,i,p) FMA(10,12,6) FMA(11,12,7) FMA(10,13,8) FMA(11,13,9)
#define DOT7_PAIR(O,H,F,E,R,S) DOT7_LOAD(O,j) FNMA(10,11,H) DOT7_DIFF(O,j,y) FNMA(10,11,F) DOT7_DIFF(O,j,p) FNMA(10,11,E) FMA(10,12,R) FMA(10,13,S) FMA(11,14,R) FMA(11,15,S)
#define DOT7_GROUP(O,D) DOT7_PLAIN(O,D) BC("64+" #D "(%[a])",12) BC("96+" #D "(%[a])",13) BC("68+" #D "(%[a])",14) BC("100+" #D "(%[a])",15) DOT7_PAIR(128+O,0,2,4,6,8) DOT7_PAIR(192+O,1,3,5,7,9) DOT7_PLAIN(256+O,4+D)
#define DOT7_STEP(D) DOT7_GROUP(-256,D) "addq $512,%[j]\n\taddq $512,%[i]\n\t"
static ATT((noinline,hot,aligned(256),optimize("O2"))) void packed_t23(
float *x,float *y,float *p,float *bias,CF *left,float *out) {
for (long half=0;half<2;++half) {
long i=256,j=192 * half + 256;
CF *a=left;
__asm__ volatile(
ZYY(0) ZYY(1) ZYY(2) ZYY(3) ZYY(4) ZYY(5) ZYY(6) ZYY(7) ZYY(8) ZYY(9)
".p2align 6\n\t.nops 32\n\t1:\n\t"
DOT7_STEP(0) DOT7_STEP(8) DOT7_STEP(16) DOT7_STEP(24)
"addq $128,%[a]\n\tcmpq $14592,%[i]\n\tjnz 1b\n\t"
DOT7_STEP(0) DOT7_STEP(8) DOT7_STEP(16)
DOT7_PLAIN(-256,24) BC("64+24(%[a])",12) BC("96+24(%[a])",13) BC("68+24(%[a])",14) BC("100+24(%[a])",15)
DOT7_LOAD(-128,j) DOT7_DIFF(-128,j,y) DOT7_DIFF(-128,j,p) FNMA(10,11,4) FMA(10,12,6) FMA(10,13,8) FMA(11,14,6) FMA(11,15,8)
DOT7_LOAD(-64,j) DOT7_DIFF(-64,j,y) DOT7_DIFF(-64,j,p) FNMA(10,11,5) FMA(10,12,7) FMA(10,13,9) FMA(11,14,7) FMA(11,15,9)
DOT7_PLAIN(0,28)
STY(0,"16384(%[x])") STY(1,"16416(%[x])") STY(2,"(%[f])") STY(3,"32(%[f])")
STY(4,"(%[e])") STY(5,"32(%[e])") STY(6,"(%[c])") STY(7,"32(%[c])")
STY(8,"128(%[c])") STY(9,"160(%[c])")
: [i]"+&r"(i),[j]"+&r"(j),[a]"+&r"(a)
: [x]"r"(x+16*half),[y]"r"(y+16*half),[p]"r"(p+16*half),[f]"r"(bias+16*half),[e]"r"(ne_buf+16*half),[c]"r"(out+16*half)
: CLOB16);
}
}
#define LDC 1024
/* the first two rows of a quarter are finished by first_panel_dual, not by a tile loop; l, f: the kind */
AI void two_rows(float *c,CF *z,CF *r,float *o,const char l,const char f) {
for (int k=0;k<64;k+=8) {V v=VL(c + k);if (l == '5') VS(c + k,v);
v=VA(v,VL(z + k));if (l == '3') v=VA(v,VL(o + k));if (f == 'b') v=VA(v,VL(r + k));VS((l == '5' ? o:c) + k,v); }
}
#define X0(a)
#define X1(a) ,Z+(a),R+(a),O+(a)
/* kamenlevi: guard for every finite input; the error decides. The rounding error of paired products and Strassen sums follows (R + S) / (a b): R, S the largest correction sums (rows of A, columns of B, all leaves),
 * a, b the largest |entries|: about 790 for uniform numbers in [-1, 1]; up to 1400 C stands. Before the first product: a and b over a factor 2 apart, a row of A or column of B under 1/4 of the whole, or a sample that
 * promises large sums: kl_plain. For this the packing passes note 32 entries of every row and column, and the squares of sums that hold every entry: one entry far above the rest stands out there. Only if that looks odd are
 * all entries read again, and these exact maxima decide */
#define ABS_(v) _mm256_and_si256(_mm256_castps_si256(v),_mm256_set1_epi32(0x7fffffff))
#define MAX_ _mm256_max_epi32
static __m256i KX[2];static V g_s[2][2];static UN g_r[LDN] BUF,g_c[LDN] BUF;static float g_m;static int g_x; /* g_x: g_r, g_c are exact */
AI void KM(int w,CF *x,int n) {__m256i m=KX[w];for (int k=0;k<n;k+=8) m=MAX_(m,ABS_(VL(x + k)));KX[w]=m; }
AI void g_put(int w,V q) {g_s[w][0]=_mm256_max_ps(g_s[w][0],q);g_s[w][1]=VA(g_s[w][1],q); }
static UN g_top(__m256i v) {UN t[8],m=0;_mm256_storeu_si256((__m256i *)t,v);for (int i=0;i<8;++i) m=t[i]>m?t[i]:m;return m; } /* bits: infinities and NaN count as largest */
AI float g_f(UN u) {float f;memcpy(&f,&u,4);return f; }
static int g_flat(const V *s) {const UN m=g_top(ABS_(s[0])),t=g_top(ABS_(s[1]));return t<255u << 23&&g_f(m) * 50<=g_f(t); }
static NI void g_scan(CF *A,CF *B) {g_x=1;memset(g_c,0,sizeof g_c);for (int i=0;i<LDN;++i) {UN m=0,t[LDN];memcpy(t,A + (size_t)i * LDN,sizeof t);for (int j=0;j<LDN;++j) {UN u=t[j] & 0x7fffffff;m=u>m?u:m; }g_r[i]=m;
memcpy(t,B + (size_t)i * LDN,sizeof t);for (int j=0;j<LDN;++j) {UN u=t[j] & 0x7fffffff;g_c[j]=u>g_c[j]?u:g_c[j]; } } }
static int g_look(CF *X,const UN *g,float *o) {UN h=0,l=-1;float s=0,q=0;for (int i=0;i<LDN;++i) {h=g[i]>h?g[i]:h;l=g[i]<l?g[i]:l; }
for (int i=0;i<256;++i) {float x=X[(size_t)i * (LDN / 256) * LDN + i * 37 % LDN];s+=x / 256;q+=x * x / 256; }
o[0]=g_f(h);o[1]=s * s;o[2]=q - s * s;return h - l<=(g_x?2u << 23:5u << 22)&&h<180u << 23&&l>87u << 23; }
static int g_even(CF *A,CF *B) {float a[3],b[3];const int k=g_look(A,g_r,a) & g_look(B,g_c,b);g_m=a[0] * b[0];return k&&a[0]<=2 * b[0]&&b[0]<=2 * a[0]&&2048 * a[1] + 1182 * (a[2] + b[2])<=1400 * g_m; }
static NI int g_before(CF *A,CF *B) {g_x=0;if (g_flat(g_s[0])&&g_flat(g_s[1])&&g_even(A,B)) return 1;g_scan(A,B);return g_even(A,B); }
static NI int g_after(CF *A,CF *B) {const UN a=g_top(KX[0]),b=g_top(KX[1]);if (a>=250u << 23||b>=250u << 23) {if (!g_x) g_scan(A,B);return 0; }CF s=g_f(a) + g_f(b);if (s<=1400 * g_m) return 1;if (g_x) return 0;g_scan(A,B);g_even(A,B);return s<=1400 * g_m; }
#define VP(O,d,a,n) for (int i=0;i<n;i+=8) VS((d)+i,O(VL((d)+i),VL((a)+i)));
#define V2(O,c,n) {VP(O,c,n,32)VP(O,c+32,n,32)}
#define FN2 static ATT((noinline,noclone,hot,aligned(64),optimize("O3")))
AI void out_(CF *restrict q,CF *restrict r,float *restrict C,const int two) {
for (int i=0;i<128;i+=2) {const int rb=i * 32;
_Pragma("GCC unroll 1") for (int g=0;g<2;++g) {float *c=C + (size_t)(i + g) * LDC;const int e=(uintptr_t)c & 32;
_Pragma("GCC unroll 1") for (int s=0;s<8;++s) {const int k=rb + CP(s) + g * 32;PF0(q + k + 64);PF0(q + k + 80);if (two) {PF0(r + k + 64);PF0(r + k + 80);}
UR4 for (int x=0;x<32;x+=8) {V a=VL(q + k + x);if (two) a=VA(a,VL(r + k + x));if (__builtin_expect(e&&((s==0&&x==0)||(s==7&&x==24)),0)) VS(c + s * 32 + x,a);else VST(c + s * 32 + x,a); } } }
}
}
FN2 void out1(CF *q,float *C) {out_(q,q,C,0); }
FN2 void out2(CF *q,CF *r,float *C) {out_(q,r,C,1); }
static CF *RQ;static float *CQ;AI void ho(CF *q,const int h) {if (CQ) {float *c=CQ + h * 128 * LDC;if (RQ) out2(q + h * DN,RQ + h * DN,c);else out1(q + h * DN,c); } }
#define LEAF(K,X) static ATT((noinline,noclone,hot,aligned(256),optimize("O2"))) void packed256_##K( float *A,float *B,float *C,CF *next_b,int next_lb,CF *p1xi,CF *Z,CF *R,float *O) {float *a11=A,*a12=A+SAQ,*a21=A+2*SAQ,*a22=A+3*SAQ;float *b12=B+4*PANEL,*b21=B+8*PANEL,*b22=B+12*PANEL;float *c12=C+RT,*c21=C+DN,*c22=c21+RT,*x1=(float *)p1xi;KM(0,p1xi,H);x1[0]=x1[1]=0;for (int k=3;k>=0;--k) {float *p=B+k*PANEL;first_panel(C+CP(k),a11,p,p+4096);KM(1,p+4096,32);V2(VD,C+CP(k),p+4096)p128_snbq(p,p+4096,C+CP(k)+2*PAD_STRIDE,a21+(3-k)*441*16,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63); }sa_s312(a11,a21,a22);KM(0,xi,H);KM(0,POOL.x3,H);KM(0,POOL.x7,H);KM(0,POOL.x4,H);for (int k=3;k>=0;--k) {float *t=b12+k*PANEL;first_panel(c22+CP(k),a11,t,ny[k]);KM(1,ny[k],32);p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a11+2*H,POOL.x3+2,63); }for (int k=0;k<4;++k) {packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k));KM(1,b22+k*PANEL+4096,32);KM(1,ny[k],32);KM(1,ne_buf,32);VP(VA,ny[k],B+k*PANEL+4096,32)p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:A_str2,32,a21+2*H,POOL.x7+2,63); }VP(VA,xi,x1,H)for (int k=3;k>=0;--k) p128_u3##K(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:b22,32,A_str2,xi,64 X(DN+RT+CP(k)));sa_tail(a12);KM(0,xi,H);KM(0,POOL.x2,H);VP(VA,POOL.x2,x1,H)for (int k=0;k<4;++k) {float *p=b22+k*PANEL;p128_add##K(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,A_str2,xi,64 X(RT+CP(k))); }for (int k=0;k<4;++k) {float *p=b21+k*PANEL;first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12);KM(1,ny[k],32);KM(1,p+4096,32);V2(VA,C+CP(k),B+k*PANEL+4096)VP(VA,p+4096,B+k*PANEL+4096,32)if (#K[1] != '0') two_rows(C+CP(k),Z+CP(k),R+CP(k),O+CP(k),#K[0],#K[1]);p128_add##K(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:a22,32,a12+2*H,POOL.x2+2,63 X(CP(k)+64)); }ho(#K[0] == '5'?O:C,0);for (int k=3;k>=0;--k) p128_add##K(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64 X(DN+CP(k)));ho(#K[0] == '5'?O:C,1); }
LEAF(U0,X0)
LEAF(U,X1)
LEAF(5a,X1)
LEAF(3a,X1)
LEAF(2b,X1)
LEAF(5b,X1)
LEAF(3b,X1)
static const UN short SH[8][16]={{131,32,111,31,175,90,192,401,480,315,247,477,380,321,260,439},{80,131,99,45,162,9,384,449,320,313,253,378,497,200,261,430},{94,143,49,191,19,123,284,224,426,383,315,401,320,472,199,494},{91,10,106,138,166,43,311,450,255,203,484,440,256,391,380,328},{30,47,157,99,179,88,365,485,271,316,215,244,404,442,464,320},{31,84,136,96,188,44,427,233,392,370,217,322,288,497,465,259},{26,100,166,86,58,141,318,211,400,371,344,480,233,263,471,444},{144,4,96,74,189,47,388,448,370,425,253,308,262,201,494,320}};
static const UN short *SR;
static float *at(int i) {const int p=SR[i] >> 5,g=p - 6;return AR.s.b + (g<0?p * PBUF:(6 + 4 * g) * PBUF + (g>5?4096 + (g - 6) * 384:g>1?(g - 2) * 384:0)) + p * (long)SHF + 1024 * (SR[i] & 31); } /* buffer i in place p of the arena, moved by whole pages */
static float *FL[NB];
static int FN;
AI float *get(void) {return FL[--FN]; }
AI void put(float *p) {if ((size_t)(p - AR.s.b)<(size_t)NW * (PBUF + SHF)) FL[FN++]=p; }
static float *OA[7],*OB[7];
/* index of a row pair / column inside one 256 x 256 operand block */
AI int ia(int i,int j) {return ((i >> 7) * 2 + ((j >> 7) & 1)) * SAQ + (i & 126) * H + ((j & 64)?0:16) + 4 * (j & 63); }
AI int blk(int i,int j,int nb) {return nb==2?(i >> 8) * 2 + (j >> 8):((i >> 9) * 2 + (j >> 9)) * 4 + ((i >> 8) & 1) * 2 + ((j >> 8) & 1); }
AI void wr(float *p,V v,const int nt) {if (nt) VST(p,v);else VS(p,v); }
#define PFS 2
#undef PFS
#define PFS 1
#define S4(p,r) sum4(VLU(p),VLU((p) + h),VLU((p) + qd),VLU((p) + qd + h),r,bs,nt)
#define W4(o,r) do {wr(d0 + (o),(r)[0],nt);wr(d1 + (o),(r)[1],nt);wr(d2 + (o),(r)[2],nt);wr(d3 + (o),(r)[3],nt); }while (0)
#define FN2 static ATT((noinline,noclone,hot,aligned(64),optimize("O3")))
/* kamenlevi: level 2 B sums in sweeps. Writing wants long runs per panel, reading wants whole rows: so two records of each of the 16 panels are written
 * in one run, while the rows of the next sweep come into L2 in row order. */
#define PF4x(p) do {CF *p_=(p);PF1(p_);PF1(p_ + 512);PF1(p_ + 512 * 1024);PF1(p_ + 512 * 1024 + 512); }while (0)
#define S4x(p,r) do {V a_=VLU(p),b_=VLU((p) + 512),c_=VLU((p) + 512*1024),d_=VLU((p) + 512*1024 + 512);(r)[0]=a_;(r)[1]=c_;(r)[2]=VD(d_,VD(b_,a_));(r)[3]=d_; }while (0)
#define PUTL(o,x,y) do {V u_,w_;float *const O_[4]={d0,d1,d2,d3};UR4 for (int z_=0;z_<4;++z_) {float *p_=O_[z_] + (o);V x_=(x)[z_],y_=(y)[z_];if (in==1) {x_=VD(x_,VL(p_ - PBUF));y_=VD(y_,VL(p_ - PBUF + 8)); }VS(p_,x_);VS(p_ + 8,y_);if (in==3) {p_-=2 * PBUF;x_=VD(x_,VL(p_));y_=VD(y_,VL(p_ + 8));VS(p_,x_);VS(p_ + 8,y_); }if (z_==1) {u_=x_;w_=y_; }if (z_==2&&in>1) {u_=FM(u_,_mm256_set1_ps(1.3f),x_);w_=FM(w_,_mm256_set1_ps(1.3f),y_);q_=FM(u_,u_,q_);q_=FM(w_,w_,q_); } } }while (0) /* in the place of b: b - a, then t = d - (b - a) */
#undef S4
#undef PFS
#define PFS 2
#define PV(n) VL(P##n + k)
/* row corrections of the operands a, b, v of the packed quarters: 0 a11, 1 a12, 2 S2, 3 a22, later 0 S1, 1 S4, 2 S3 */
static float XQ[4][3][H + 8] BUF;
AI int st_(int u) {return ((u) & 3) + (((u) & 4) ? 256:0) + (((u) >> 1) & 252); }
FN2 void pack_a(CF *restrict X,float *const *S) {
enum {s=1024,q=512 * 1024,h=512 };const V zz=_mm256_setzero_ps();
g_s[0][0]=g_s[0][1]=g_s[1][0]=g_s[1][1]=_mm256_setzero_ps();
for (int u=0;u<h;u+=2) {const int i=st_(u);for (int j=0;j<h;j+=H) {V q_=_mm256_setzero_ps();
const int in=(i >> 8) * 2 + (j >> 8),dot=in != 2 && !(i & 128) && !(j & 128),kd=in==3?2:in;V f_[4]={zz,zz,zz,zz};
CF *x=X + (size_t)i * s + j;
const int b=blk(i,j,2),o0=ia(i & 255,(j & 255) + 64);
float *restrict d0=S[b] + o0,*restrict d1=S[4 + b] + o0,*restrict d2=S[8 + b] + o0,*restrict d3=S[12 + b] + o0;
for (int c=0;c<64;c+=16) {
CF *p_=X + st_(u + 2) * s + j + c;UR2 for (int z=0;z<2;++z,p_+=s) {PF1(p_);PF1(p_ + h);PF1(p_ + q);PF1(p_ + q + h);PF1(p_ + 64);PF1(p_ + 64 + h);PF1(p_ + 64 + q);PF1(p_ + 64 + q + h); }
UR4 for (int e=0;e<8;e+=2) {V y[4][2];float *const O_[4]={d0,d1,d2,d3}; /* a whole line of one stream before the next: few open write buffers */
UR2 for (int g=0;g<2;++g) {CF *w=x + c + (e >> 2) * 8 + g * s + (e & 2?0:64);
V a_=VLU(w),b_=VLU(w + h),c_=VLU(w + q),d_=VLU(w + q + h),v_=VD(VA(c_,d_),a_);
y[0][g]=a_;y[1][g]=b_;y[2][g]=v_;y[3][g]=d_; }
const int k=4 * c + e * 8;UR4 for (int z=0;z<4;++z) {VS(O_[z] + k,y[z][0]);VS(O_[z] + k + 8,y[z][1]); }
if (in==3) UR4 for (int z=0;z<4;++z) {float *v=O_[z] - PBUF + k;CF *a=O_[z] - 3 * PBUF + k;y[z][0]=VD(VA(VL(v),y[z][0]),VL(a));y[z][1]=VD(VA(VL(v + 8),y[z][1]),VL(a + 8));VS(v,y[z][0]);VS(v + 8,y[z][1]); } /* v = c + d - a */
if (in & 1) UR2 for (int g=0;g<2;++g) {const V w=FM(y[1][g],_mm256_set1_ps(1.3f),y[2][g]);q_=FM(w,w,q_); } /* y: b or c + d - a, on both levels */
if (dot&&e & 2) UR4 for (int z=0;z<4;++z) f_[z]=sa_dot(y[z][0],y[z][1],f_[z]);
}
}
if (dot) for (int z=0;z<4;++z) sa_finish(XQ[z][kd] + (i & 127),f_[z],zz);
if (in & 1) g_put(0,q_);
}
for (int z=0;z<4;++z) {CF *w=X + (size_t)((z >> 1) * h + i + (z & 1)) * s;UN t[8],m=0;_mm256_storeu_si256((__m256i *)t,MAX_(MAX_(ABS_(VLU(w)),ABS_(VLU(w + 264))),MAX_(ABS_(VLU(w + 528)),ABS_(VLU(w + 1016)))));for (int k=0;k<8;++k) m=t[k]>m?t[k]:m;g_r[(z >> 1) * h + i + (z & 1)]=m; }
}
__asm__ __volatile__("jmp 1f\n.skip 3560,0xcc\n1:"); /* keeps the tile loops at their places in the page */
}
FN2 void pack_b(CF *restrict X,float *const *S) {
memset(g_c,0,sizeof g_c);V q_=_mm256_setzero_ps();
for (int u=0;u<512;u+=2) {const int i=st_(u);
const int ri=i & 255;
CF *x=X + (size_t)i * 1024;
if (!(i & 30)) for (int j=0;j<1024;j+=8) *(__m256i *)(g_c + j)=MAX_(*(__m256i *)(g_c + j),MAX_(ABS_(VLU(x + j)),ABS_(VLU(x + 525 * 1024 + j))));
for (int bj=0;bj<512;bj+=H) {
const int b=blk(i,bj,2),up=ri<H&&(bj & H),in=b;
const int o0=(ri >> 7) * 8 * PANEL + ((ri & 63) >> 1) * 128 + ((bj >> 7) & 1) * 4 * PANEL + ((i & 64)?0:32);
float *d0=S[b] + o0,*d1=S[4 + b] + o0,*d2=S[8 + b] + o0,*d3=S[12 + b] + o0;
for (int c=0;c<H;c+=16) {
CF *p=x + bj + c,*f=X + st_(u + 4) * 1024 + bj + c;
PF4x(f);PF4x(f + 1024);
V l[2][4],r[2][4];
UR2 for (int g=0;g<2;++g) {
CF *w=p + g * 1024;
S4x(w,l[g]);S4x(w + 8,r[g]);
if (up) {V e[4];S4x(w - H,e);for (int z=0;z<4;++z) l[g][z]=VD(l[g][z],e[z]);S4x(w - H + 8,e);for (int z=0;z<4;++z) r[g][z]=VD(r[g][z],e[z]); }
}
const int k=(c >> 5) * PANEL + ((i & 64)?c & 31:(c & 16) * 4);
if (i & 64) {PUTL(k,l[0],r[0]);PUTL(k + 64,l[1],r[1]); }
else {PUTL(k,l[0],l[1]);PUTL(k + 16,r[0],r[1]); }
}
if (in>1) {g_put(1,q_);q_=_mm256_setzero_ps(); }
}
}
__asm__ __volatile__("jmp 1f\n.skip 2536,0xcc\n1:"); /* keeps the tile loops at their places in the page */
}
/* the pass between P6 and P7, A */
FN2 void mid_a(float *restrict a,float *restrict b,float *restrict v,CF *restrict d) {const V z=_mm256_setzero_ps();
for (int r=0;r<H;r+=2) {V e0=z,e2=z,e3=z,e4=z;
for (int o=r * H;o<r * H + 2 * H;o+=32) {V p[4];
UR4 for (int k=o;k<o + 32;k+=8) {
#define INV(u) V u##4=VL(u + 3*SAQ + k),u##3=VD(VL(u + k),u##4),u##1=VA(VL(u + 2*SAQ + k),u##3);
INV(v) INV(a) INV(b)
V s=VA(v1,a1),t=VD(b1,v1),w=VL(d + k),y=VD(w,v1);
VS(a + k,s);VS(b + k,t);VS(v + k,y);
if (k==o + 16) {p[0]=s;p[1]=y;p[2]=t;p[3]=w; }
if (k==o + 24) {e0=sa_dot(p[0],s,e0);e2=sa_dot(p[1],y,e2);e3=sa_dot(p[2],t,e3);e4=sa_dot(p[3],w,e4); }
#define FWD(j) VS(a + (j-1)*SAQ + k,VA(v##j,a##j));VS(b + (j-1)*SAQ + k,VD(b##j,v##j));VS(v + (j-1)*SAQ + k,VD(VL(d + (j-1)*SAQ + k),v##j));
FWD(3) FWD(4)
#undef INV
} }
sa_twins(POOL.x1[0] + r,POOL.x1[2] + r,e0,e2);sa_twins(POOL.x1[3] + r,POOL.x1[4] + r,e3,e4);
}
for (int k=0;k<H * H;k+=8) {V v2=VL(v + SAQ + k),a2=VL(a + SAQ + k),b2=VL(b + SAQ + k);FWD(2) }
#undef FWD
}
/* the same, B */
FN2 void mid_b(float *restrict p,float *restrict c,float *restrict t,CF *restrict d) {
for (int m=0;m<4 * PANEL;m+=PANEL) for (int o=m;o<m + H * 32;o+=16) UR2 for (int k=o;k<o + 16;k+=8) {
#define INV(u) V u##3=VL(u + 8*PANEL + k),u##4=VL(u + 12*PANEL + k),u##0=VD(u##3,VL(u + 4*PANEL + k)),u##2=VD(u##4,u##0),u##1=VD(u##0,VL(u + k));
#define FWD(j) VS(p + (j-1)*4*PANEL + k,VD(t##j,p##j));VS(c + (j-1)*4*PANEL + k,VD(c##j,t##j));VS(t + (j-1)*4*PANEL + k,VD(VL(d + (j-1)*4*PANEL + k),t##j));
INV(t) INV(p) INV(c) FWD(1) FWD(2) FWD(3) FWD(4)
}
}
/* the pass between the outer P6 and P7. Every used quarter: undo the leaves (three parts of a block together, the fourth is untouched), then the inner pass, then form the outer sums */
#define FOR4(i) UR4 for (int i=0;i<4;++i)
#define SBQ (4 * PANEL)
AI void inv_a(CF *u,V *x) {V f=VL(u + 3*SAQ),t=VD(VL(u),f);x[2]=f;x[1]=t;x[0]=VA(VL(u + 2*SAQ),t); }
AI void inv_b(CF *u,V *x) {V c=VL(u + 2*SBQ),d=VL(u + 3*SBQ),t=VD(c,VL(u + SBQ));x[2]=d;x[1]=VD(d,t);x[0]=VD(t,VL(u)); }
#define DA_(z,f) VL(d + (z)*PBUF + (f) + k)
#define DB_(z,f) DA_(z,f)
FN2 void top_a(float *restrict a,float *restrict b,float *restrict v,float *restrict d) {
static const int O3[3]={0,2 * SAQ,3 * SAQ};
for (int k=0;k<H * H;k+=8) {
#define ONE_(u,x0,x1,x2,x3) V x3=VL(u + 3*PBUF + SAQ + k),x2=VD(x3,VL(u + 2*PBUF + SAQ + k)),x0=VD(VL(u + SAQ + k),x2),x1=VA(VL(u + PBUF + SAQ + k),x2);
#define PUT_(u,i,val) VS(u + i*PBUF + SAQ + k,val)
{ONE_(v,v0,v1,v2,v3) {ONE_(a,a0,a1,a2,a3) PUT_(a,0,VA(v0,a0));PUT_(a,1,VA(v1,a1));PUT_(a,2,VA(v2,a2));PUT_(a,3,VA(v3,a3)); }
{ONE_(b,a0,a1,a2,a3) PUT_(b,0,VD(a0,v0));PUT_(b,1,VD(a1,v1));PUT_(b,2,VD(a2,v2));PUT_(b,3,VD(a3,v3)); }
#define DV_(i,x) PUT_(v,i,VD(DA_(i,SAQ),x));
DV_(0,v0) DV_(1,v1) DV_(2,v2) DV_(3,v3) }
}
const V zz=_mm256_setzero_ps();
for (int r=0;r<H;r+=2) {V e[3][3];for (int z=0;z<9;++z) e[z / 3][z % 3]=zz;
for (int o=r * H;o<r * H + 2 * H;o+=16) {
FOR4(z) UR3 for (int y=0;y<3;++y) {const int f=z * PBUF + O3[y] + o + 16;PF0(a + f);PF0(b + f);PF0(v + f);PF0(d + f); }
_Pragma("GCC unroll 1") for (int k=o;k<o + 16;k+=8) {V w[4][3];
#define ALL_(u,x) V x[4][3];inv_a(u + 3*PBUF + k,x[3]);inv_a(u + 2*PBUF + k,x[2]);UR3 for (int i=0;i<3;++i) x[2][i]=VD(x[3][i],x[2][i]);inv_a(u + k,x[0]);UR3 for (int i=0;i<3;++i) x[0][i]=VD(x[0][i],x[2][i]);inv_a(u + PBUF + k,x[1]);UR3 for (int i=0;i<3;++i) x[1][i]=VA(x[1][i],x[2][i]);
{ALL_(v,x) FOR4(z) UR3 for (int i=0;i<3;++i) {w[z][i]=x[z][i];VS(v + z*PBUF + O3[i] + k,VD(DA_(z,O3[i]),x[z][i])); } }
{ALL_(a,x) FOR4(z) UR3 for (int i=0;i<3;++i) VS(a + z*PBUF + O3[i] + k,VA(w[z][i],x[z][i])); }
{ALL_(b,x) FOR4(z) UR3 for (int i=0;i<3;++i) VS(b + z*PBUF + O3[i] + k,VD(x[z][i],w[z][i])); }
#undef ALL_
}
if (o & 16) UR3 for (int z=0;z<3;++z) {CF *a_=a + z * PBUF + o,*b_=b + z * PBUF + o,*v_=v + z * PBUF + o;e[0][z]=sa_dot(VL(a_),VL(a_ + 8),e[0][z]);e[1][z]=sa_dot(VL(b_),VL(b_ + 8),e[1][z]);e[2][z]=sa_dot(VL(v_),VL(v_ + 8),e[2][z]); }
}
for (int z=0;z<3;++z) for (int t=0;t<3;++t) sa_finish(XQ[z][t] + r,e[z][t],zz);
}
}
FN2 void top_b(float *restrict p,float *restrict c,float *restrict t,float *restrict d) {
for (int m=0;m<SBQ;m+=PANEL) for (int o=m;o<m + H * 32;o+=16) {
FOR4(z) FOR4(y) {const int f=z * PBUF + y * SBQ + o + 16;PF0(p + f);PF0(c + f);PF0(t + f);PF0(d + f); }
_Pragma("GCC unroll 1") for (int k=o;k<o + 16;k+=8) {V w[4][4]; /* blocks 0 p, 1 t, 2 c, 3 d; parts 0 b11, 1 T1, 2 b21, 3 b22 */
#define INV4(u,x) {CF *u_=(u);V c_=VL(u_ + 2*SBQ),d_=VL(u_ + 3*SBQ),t_=VD(c_,VL(u_ + SBQ));x[2]=c_;x[3]=d_;x[1]=VD(d_,t_);x[0]=VD(t_,VL(u_)); }
#define ALL_(u,x) V x[4][4];INV4(u + 3*PBUF + k,x[3]) INV4(u + PBUF + k,x[1]) FOR4(i) x[1][i]=VD(x[3][i],x[1][i]);INV4(u + k,x[0]) FOR4(i) x[0][i]=VD(x[1][i],x[0][i]);INV4(u + 2*PBUF + k,x[2]) FOR4(i) x[2][i]=VA(x[2][i],x[1][i]);
{ALL_(t,x) FOR4(z) FOR4(i) {w[z][i]=x[z][i];VS(t + z*PBUF + i*SBQ + k,VD(DB_(z,i*SBQ),x[z][i])); } }
{ALL_(p,x) FOR4(z) FOR4(i) VS(p + z*PBUF + i*SBQ + k,VD(w[z][i],x[z][i])); }
{ALL_(c,x) FOR4(z) FOR4(i) VS(c + z*PBUF + i*SBQ + k,VD(x[z][i],w[z][i])); }
} }
}
/* a finished 256 x 256 quarter (r: + a partial result) leaves for C by rows, two at a time (each strip is read 2 x 2 lines in a row), while it is still in L2 */
/* one 512 product in the order P1 P2 P6 P7 P4 P5 P3. D: target, four buffers in a row, or 0: then the quarters go to C at O.
 * R: partial result one level up that the tiles add (kinds b); RO: one that the copy to C adds */
#define LV(K,ia,ib,w,z,nb,q,o) packed256_##K(OA[ia],OB[ib],w,nb,32,POOL.x1[ia],z,R + (q) * PBUF,o);
#define DONE(ia,ib) put(OB[ib]);put(OA[ia]); /* the next product goes where this A operand was read */
#define SO(q) CQ=O?O + ((q) >> 1) * 256 * LDC + ((q) & 1) * 256:0;RQ=RO?RO + (q) * PBUF:0;
#define OUT(b,q) CQ=0;
#define TW(q) (D?D + (q) * PBUF:get())
#define RUN(F,K2) static ATT((noinline,noclone,hot,aligned(64))) void leaves_##F(float (*xq)[H + 8],float *const *qa,float *const *qb,CF *R,float *D,CF *RO,float *O) {float *t,*p1,*p5,*u2,*u3;OA[5]=OA[0]=qa[0];OA[6]=OA[3]=qa[1];OA[1]=OA[2]=qa[2];OA[4]=qa[3];OB[4]=OB[2]=qb[0];OB[5]=OB[3]=qb[2];OB[1]=OB[0]=qb[1];OB[6]=qb[3];for (int k=0;k<H;k+=8) {VS(POOL.x1[5] + k,VL(xq[0] + k));VS(POOL.x1[6] + k,VL(xq[1] + k));VS(POOL.x1[1] + k,VL(xq[2] + k)); }p1=get();LV(U0,5,4,p1,0,OB[5] + 3 * PANEL,0,0) DONE(5,4) t=TW(0);SO(0)LV(K2,6,5,t,p1,OB[1] + 3 * PANEL,0,0) OUT(t,0) put(t);DONE(6,5) u2=get();LV(U,1,1,u2,p1,OB[2] + 3 * PANEL,0,0) put(p1);DONE(1,1) mid_a(qa[0],qa[1],qa[2],qa[3]);mid_b(qb[0],qb[2],qb[1],qb[3]);u3=get();LV(U,2,2,u3,u2,OB[3] + 3 * PANEL,0,0) DONE(2,2) t=TW(2);SO(2)LV(K2,4,3,t,u3,OB[0] + 3 * PANEL,2,0) OUT(t,2) put(t);DONE(4,3) p5=get();t=TW(3);SO(3)LV(5##F,0,0,p5,u3,OB[6] + 3 * PANEL,3,t) OUT(t,3) put(u3);put(t);DONE(0,0) t=TW(1);SO(1)LV(3##F,3,6,t,u2,NULL,1,p5) OUT(t,1) put(u2);put(p5);put(t);DONE(3,6) }
RUN(a,U) RUN(b,2b)
static float CT[1024 * 1024] ATT((aligned(2097152))); /* for a C that is not on a 32 byte boundary */
static ATT((noinline,noclone)) int child(CF *A,CF *B,float *C0,int even) { /* 0: C is not right, take the slow path; even: 1 skips the guard (not used) */
enum {q=512 * 1024 };float *S[16],*T[16],*C=(uintptr_t)C0 & 31u?CT:C0,*X=at(6),*U2=at(7),*U3=X,*P5;
for (int k=0;k<16;++k) {S[k]=at(8 + (k >> 2)) + (k & 3) * PBUF;T[k]=at(12 + (k >> 2)) + (k & 3) * PBUF; }
float **a11=S,**a12=S + 4,**s2=S + 8,**a22=S + 12,**b11=T,**b21=T + 4,**t2=T + 8,**b22=T + 12;P5=a22[0];
pack_a(A,S);pack_b(B,T);if (!even && !g_before(A,B)) return 0;
KX[0]=KX[1]=_mm256_setzero_si256();
leaves_a(XQ[0],a11,b11,X,X,0,0); /* P1 */
leaves_b(XQ[1],a12,b21,X,0,0,C); /* P2: C11 = P1 + P2 */
leaves_b(XQ[2],s2,t2,X,U2,0,0); /* P6: U2 = P1 + P6 */
top_a(a11[0],a12[0],s2[0],a22[0]);top_b(b11[0],b21[0],t2[0],b22[0]); /* a11: S1, a12: S4, s2: S3; b11: T3, b21: T4, t2: T1 */
leaves_b(XQ[2],s2,b11,U2,U3,0,0); /* P7: U3 = U2 + P7 */
leaves_b(XQ[3],a22,b21,U3,0,0,C + q); /* P4: C21 = U3 + P4 */
leaves_a(XQ[0],a11,t2,X,P5,U3,C + q + 512); /* P5 kept, C22 = U3 + P5 */
leaves_b(XQ[1],a12,b22,U2,0,P5,C + 512); /* P3: C12 = U2 + P5 + P3 */
_mm_sfence();if (C != C0) __builtin_memcpy(C0,CT,sizeof CT);
return g_after(A,B);
}
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static ATT((noinline,cold,section(".text.unlikely"))) void hspan(uintptr_t lo,uintptr_t hi){
lo=(lo+0x1fffffUL)&~0x1fffffUL;hi&=~0x1fffffUL;
for(;lo<hi;lo+=0x200000UL){madvise((void*)lo,0x200000UL,MADV_HUGEPAGE);madvise((void*)lo,0x200000UL,25);}
}
static ATT((noinline,cold,section(".text.unlikely"))) void habc(const void *A,const void *B,const void *C){
uintptr_t p[3]={(uintptr_t)A,(uintptr_t)B,(uintptr_t)C},t,lo,hi;for(int i=0;i<2;i++)for(int j=2;j>i;j--)if(p[j]<p[j-1])t=p[j],p[j]=p[j-1],p[j-1]=t;
lo=*p;hi=lo+(4<<20);for(int i=1;i<3;i++){if(p[i]>hi+4095){hspan(lo,hi);lo=p[i];}hi=p[i]+(4<<20);}hspan(lo,hi);
}
#endif
static ATT((noinline,noclone)) int kl_outer(CF *A,CF *B,float *C,int even) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static int hp_done;
if (__builtin_expect(!hp_done,0)) {
int saved=errno;
hp_done=1;
madvise(&AR,sizeof AR,MADV_HUGEPAGE);
madvise(&AR,sizeof AR,23);
madvise(&AR,sizeof AR,25);
habc(A,B,C);
errno=saved;
}
#endif
SR = SH[(uintptr_t)&AR >> 21 & 7];FN = 0;for (int k = NW - 1;k >= 0;--k) FL[FN++] = at(k);
return child(A,B,C,even);
}
#endif
ATT((hot,aligned(64))) void challenge_gemm(CF *A,CF *B,float *C,int M,int N,int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
if (__builtin_expect(((M ^ 1024) | (N ^ 1024) | (K ^ 1024)) == 0,1)) {if (__builtin_expect(!kl_outer(A,B,C,0),0)) kl_plain(A,B,C,M,N,K);return; }
#endif
kl_plain(A,B,C,M,N,K);
}
