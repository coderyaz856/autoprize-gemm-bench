/* AutoPrize N = 1024 by coderyaz856 (MIT). Built on entry #40974 by CedarloopDataAI, itself on coroutinely #40207 and SohaibAli9 #37799: their arithmetic, layout, tile orders, prefetches and passes are kept, and the guard's limits too. New here:
 * no tile applies the row and column corrections of the paired products any more. A record per buffer (COR) follows the sums of the products and is added once, when a finished quarter is copied to C.
 * Storing products without corrections comes from kamenlevi's 256 leaf (#34571); here it covers all 343 products of the call. The guard's largest sums are noted in the same pass.
 * The one-time huge page hint for the caller's A, B and C comes with #40207 (idea: saatvik-viniak #34635, #38717).
 * Earlier work this rests on, all MIT: CedarloopDataAI #40974, coroutinely #40207, SohaibAli9 #37799 (tile orders, last pair in plain FMA), Violet_Turner #35386 (#34581), SohaibAli9 #34438 (buffer places, C on half lines, FP64 fallback; #26133, #26112, #25181, #24440), kamenlevi #31375 (sparse basis,
 * no combining pass inside the 512 products, sweeps, guard), tcb_dna #28125 (recursive packed layout at 2048, rolling tiles timed inside whole calls), Lexovian #28809 (streamed B sums), saatvik-viniak #28741,
 * #26208, #24976, #30721, #29739, isultanov #25025, tugay #23870, zmtrx #17645, Praveen #31744, Alerdd #33802, Fieldnote Research #30364. */
/* Every other earlier entry credited in the direct source (all MIT): #2311 #3515 #3673 #5577 #5630 #5635 #5647 #5700 #5709 #5739 #5762 #5771 #5821 #5825 #5892 #5893 #5908 #6314 #6455 #6991 #7360 #7550 #7572 #7652 #7676 #7829 #8230 #8290 #8804 #8826 #9018 #9058 #9088 #9129 #9439 #11505 #11847 #13562 #14933 #16797 #16885 */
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
/* autoprize-gemm-bench: from entry #35386 by Violet_Turner (MIT, credits below); change: no tile applies row or column corrections any more, see COR below. */
#include <errno.h>
__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 3584,0xcc\n.text\n.p2align 12\n.skip 768,0xcc\n");
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) ||defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <string.h>
#define Qa_ _Pragma("GCC unroll 4")
#define Qb_ _Pragma("GCC unroll 2")
#define Qc_ _Pragma("GCC unroll 3")
#define Qd_ _mm256_setzero_ps()
#define Qe_ const float*restrict
#define Qf_ const float*
#define Qg_ float*restrict
#define Qh_ _mm256_castps256_ps128
#define Qj_ _mm256_fmadd_ps
#define Qv_ _mm256_set1_ps
#define Xc_ _mm_prefetch
#define Xe_ __asm__ __volatile__
#define Xf_ unsigned long
#define Xg_ (const char*)
#define Xh_ _MM_HINT_T0
#define Xj_ aligned(64)
#define Xk_ noinline
#define Xl_ static inline
#define ATT __attribute__
#define CF const float
#define UN unsigned
#define BUF ATT((Xj_))
static ATT((Xk_,cold,section(".text.unlikely"),optimize("Os")))void kl_plain(CF*A,CF*B,float*C,int M,int N,int K){
if(M<=0||N<=0)return;
const size_t cl_n=(size_t)N,cl_k=K>0?(size_t)K:0;
for(size_t i=0;i<(size_t)M;++i)
for(size_t j0=0;j0<cl_n;j0 +=512){
double s[512];const size_t w=cl_n - j0<512?cl_n - j0:512;
for(size_t j=0;j<w;++j)s[j]=0.0;
for(size_t k=0;k<cl_k;++k){
const double x=A[i*cl_k + k];Qf_ q=B + k*cl_n + j0;
for(size_t j=0;j<w;++j)s[j]+=x*q[j];
}
for(size_t j=0;j<w;++j)C[i*cl_n + j0 + j]=(float)s[j];
}
}
#if defined(__x86_64__) && defined(__AVX2__)&& defined(__FMA__)
#define H 128
#define PAD_STRIDE 32
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
_Static_assert(RT*sizeof(float)==68352,"U3");
#define PBUF 68368
_Static_assert(PBUF%16==0 && 2*DN<=PBUF,"PBUF");
#define SAQ (H*H + 176)
_Static_assert(SAQ%16==0 && 3*SAQ + H*H + 32<=PBUF,"SAQ");
#define LDN 1024
#define NI ATT((Xk_))
#define PANEL 4240
_Static_assert(PANEL>=4128 && PANEL%16==0 && 16*PANEL<=PBUF,"PANEL");
#define AI Xl_ ATT((always_inline))
#define NH static ATT((Xk_,hot,Xj_))
#define VL _mm256_load_ps
#define VLU _mm256_loadu_ps
#define VS _mm256_store_ps
#define VST _mm256_stream_ps
#define VA _mm256_add_ps
#define VD _mm256_sub_ps
#define PF0(p) Xc_(Xg_(p),Xh_)
#define PF1(p) Xc_(Xg_(p),_MM_HINT_T1)
typedef __m256 V;
#define NW 6
#define NB (NW + 33)
#define SHF 32768
static union{
struct{
float xi_[H + 8]BUF;
float ne_[32]BUF;
float ny_[H/32][32]BUF;
float as_[H*H + 64]BUF;
float x1[7][H + 16]BUF;
float x2[H+8]BUF,x4[H+8]BUF,x3[H+8]BUF,x7[H+8]BUF;
float b[(NB + 8)*PBUF + 16*SHF + 16384]BUF;
}s;
char _hp[16777216];
}AR ATT((aligned(2097152)));
_Static_assert(sizeof AR.s<=sizeof AR._hp,"arena");
#define POOL (AR.s)
#define xi (AR.s.xi_)
#define ne_buf (AR.s.ne_)
#define ny (AR.s.ny_)
#define A_str2 (AR.s.as_)
static const uint32_t ML_[8]ATT((aligned(32)))={~0u,~0u,~0u,~0u,~0u,0u,~0u,0u};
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
#define FMA4(r0,r1,r2,r3) FMA(14,12,r0)FMA(14,13,r1)FMA(15,12,r2)FMA(15,13,r3)
#define SHUF_OP(r0,r1,t0,t1,op,d) "vshufps $0x88,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t0 "\n\tvshufps $0xdd,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t1 "\n\t" op " %%ymm" #t1 ",%%ymm" #t0 ",%%ymm" #d "\n\t"
#define HRED(r0,r1,t0,t1,t2,t3,p0,p1) "vextractf128 $1,%%ymm" #r0 ",%%xmm" #t0 "\n\tvaddps %%xmm" #t0 ",%%xmm" #r0 ",%%xmm" #t0 "\n\tvextractf128 $1,%%ymm" #r1 ",%%xmm" #t1 "\n\tvaddps %%xmm" #t1 ",%%xmm" #r1 ",%%xmm" #t1 "\n\tvshufps $0x88,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t2 "\n\tvshufps $0xdd,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t3 "\n\tvaddps %%xmm" #t3 ",%%xmm" #t2 ",%%xmm" #t2 "\n\tvmovlps %%xmm" #t2 ",(%[" #p0 "])\n\tvmovhps %%xmm" #t2 ",(%[" #p1 "])\n\t"
#define PK_ACC(R,O) "vaddps " #O "(%[out]),%%ymm" #R ",%%ymm" #R "\n\t"
#define T5_ROWS(A,Y0,Y1) BC(#A "(%[ap])",12)BC("32+" #A "(%[ap])",13)LDY(Y0,14)LDY(Y1,15)FMA(14,12,0)FMA(15,12,1)FMA(14,13,2)FMA(15,13,3)
#define T5_STD(A,O) T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])") LDY(#O "(%[ys])",8)LDY("32+" #O "(%[ys])",9) SUBY(8,14,10) SUBY(9,15,11) STY(10,#O "(%[ys])")STY(11,"32+" #O "(%[ys])")
NH void first_panel_dual(float*out,float*panel,float*py,float*bias,Qf_ a){
_Pragma("GCC unroll 1")
for(int h=0;h<32;h +=16){
Qf_ ap=a,*xp=panel + 32 + 4*h,*xs=panel + h;
float*yp=py + 32 + 4*h,*ys=py + h;
#define FPD_B(F1,F2) T5_ROWS(64,"0(%[xp])","64(%[xp])")LDY("0(%[yp])",8)LDY("64(%[yp])",9)SUBY(8,14,10)SUBY(9,15,11)STY(10,"0(%[yp])")STY(11,"64(%[yp])")"vmovaps %%ymm14,%%ymm8\n\tvmovaps %%ymm15,%%ymm9\n\t" T5_ROWS(68,"32(%[xp])","96(%[xp])")LDY("32(%[yp])",12)LDY("96(%[yp])",13)F1 SUBY(12,14,12)SUBY(13,15,13)F2 STY(12,"32(%[yp])")STY(13,"96(%[yp])")T5_STD(0,0)T5_STD(4,256)
uint64_t gc=31;
Xe_(
ZXY(1)ZXY(0)ZXY(2)ZXY(3)ZXY(5)ZXY(4)ZXY(7)ZXY(6)
"jmp 1f\n\t.p2align 6\n\t.nops 24\n\t1:\n\t"
"prefetcht0 1536(%[xp])\n\tprefetcht0 1600(%[xp])\n\tprefetcht0 1536(%[yp])\n\tprefetcht0 1600(%[yp])\n\t"
FPD_B(FNMA(8,14,4)FNMA(9,15,5),FNMA(10,12,6)FNMA(11,13,7))
"addq $512,%[xp]\n\taddq $512,%[yp]\n\taddq $512,%[xs]\n\taddq $512,%[ys]\n\taddq $8,%[ap]\n\ttestb $32,%b[ap]\n\tjz 2f\n\taddq $96,%[ap]\n\t2:\n\tdecl %k[gc]\n\tjnz 1b\n\t"
FPD_B(,)
"addq $512,%[xs]\n\t"
PK_ACC(0,0)PK_ACC(1,32)PK_ACC(2,128)PK_ACC(3,160)
STY(4,"0(%[xs])")STY(5,"32(%[xs])")STY(6,"0(%[bias])")STY(7,"32(%[bias])")
STY(0,"0(%[out])")STY(1,"32(%[out])")STY(2,"128(%[out])")STY(3,"160(%[out])")
:[xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
:[out]"r"(out+h),[bias]"r"(bias+h)
:CLOB16);
}
}
#define FP_BLK(A0,A1,D0,D1,D2,D3) BC(#A0 "(%[ap])",12) BC(#A1 "(%[ap])",13) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15) FMA4(0,4,1,5) LDY(#D2 "(%[d])",14) LDY(#D3 "(%[d])",15)FMA4(2,6,3,7)
#define FP_P2(D0,D1,N0,N1,R0,R1,R2,R3,B0,B1) LDY(#D0 "(%[d])",14) LDY(#D1 "(%[d])",15)"vfnmadd231ps " #N0 "(%[d]),%%ymm14,%%ymm" #B0 "\n\t" FMA(14,12,R0)FMA(14,13,R1)"vfnmadd231ps " #N1 "(%[d]),%%ymm15,%%ymm" #B1 "\n\t" FMA(15,12,R2)FMA(15,13,R3)
NH void first_panel(float*out,Qf_ ap,float*dst,float*bias){
float*d=dst + 32;
Xf_ gc=8;
Xe_(
ZXY(0)ZXY(1)ZXY(2)ZXY(3)ZXY(4)ZXY(5)ZXY(6)ZXY(7)ZXY(8)ZXY(9)ZXY(10)ZXY(11)
"jmp 1f\n\t.p2align 6\n\t.nops 32\n\t1:\n\t"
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
:CLOB16);
}
#define COMMA_ ,
#define W3 "%{vex3%} "
#define W4 "%{disp32%} "
#define L(B,o,r) "vmovaps " #B "+" #o "(%%rax),%%ymm" #r "\n\t"
#define B(O,o,r) "vbroadcastss " #O "+" #o "(%%rdx),%%ymm" #r "\n\t"
#define BL(O,o,r) BL1(O)B(O,o,r)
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
#define ZR(r) "vxorps %%xmm" #r ",%%xmm" #r ",%%xmm" #r "\n\t"
#define IN8(x,a,b,c,d) ZR(a)ZR(b)ZR(c)ZR(d)
#define IN_ F(H,(%%r8,%%r11))F(H,(%%r8))"leaq (%%r8,%%r11,2),%%r8\n\t" IN8(0,8,9,10,11)IN8(1,12,13,14,15)
#define INC_ F(t0,(%%rsi))F(t0,64(%%rsi))F(t0,128(%%rsi))F(t0,192(%%rsi))
#define T4_(PAD,G,G0,Z) "movl $8,%%r10d\n\tjmp 1f\n\t.p2align 8\n\t.nops 128+" #PAD "\n\t1:\n\t" G0(-512,0)"2:\n\t" G(-512,0,0,8)G(0,8,512,16)G(512,16,1024,24)"decl %%r10d\n\tjz 3f\n\t" G(1024,24,1536,128)"addq $128,%%rdx\n\taddq $2048,%%rax\n\tjmp 2b\n\t.p2align 4,0x90\n\t3:\n\t" Z(1024,24)"addq $-14336,%%rax\n\taddq $128,%%rdx\n\t" EN_(8)
#define EN_(n) "addq $8,%%rdi\n\taddq $256,%%rsi\n\t" QS_ "leaq (%%r8,%%r11,2),%%r8\n\tmovl $" #n ",%%r10d\n\tdecl %%r9d\n\tjnz 1b\n\t"
#define TF_(NAME,INI,LOOP,QA,QV) static ATT((Xk_,hot,aligned(256)))void NAME(Qf_ b,Qf_ ne,float*c,QA Qf_ next,int ldb,Qf_ a,Qf_ x,Xf_ ic){register Qf_ pf __asm__("r8")=next?next:b;register Xf_ st __asm__("r11")=next?(Xf_)ldb*4:0,n __asm__("r9")=ic,gc __asm__("r10");Qf_ q=QV;b +=160;Xe_(INI LOOP:"+a"(b),"+d"(a),"+D"(x),"+S"(c),"+b"(q),"+r"(pf),"+r"(n),"=&r"(gc):"c"(ne),"r"(st):CLOB16);}
#define G0(X,Y,U,V) L(X,0,6)L(X,32,4)A(6,1,5)A(4,3,7)M(5,7,8)A(6,0,6)L(X,64,5)W3 L(X,96,7)A(4,2,4)M(6,4,12)A(7,3,6)A(5,1,4)M(6,4,9)B(Y,0,4)B(Y,32,6)A(7,2,7)A(5,0,5)M(7,5,13)L(X,-64,5)L(X,-32,7)M(4,5,10)M(6,5,14)M(6,7,15)M(4,7,11)L(X,-128,7)M(6,7,12)M(4,7,8)L(X,-96,5)M(6,5,13)M(4,5,9)L(X,288,6)L(X,256,7)A(7,0,5)A(6,3,4)A(6,2,6)A(7,1,7)M(5,6,14)L(X,352,5)L(X,320,6)M(4,7,10)A(5,2,7)A(6,0,0)B(Y,36,4)L(X,128,2)A(6,1,1)A(5,3,6)M(7,0,15)M(1,6,11)L(X,160,5)B(Y,4,6)B(V,100,0)B(V,68,1)L(X,192,7)M(2,6,8)M(4,2,12)M(5,6,9)M(4,5,13)M(6,7,10)M(4,7,14)B(V,96,2)L(X,224,7)M(4,7,15)M(6,7,11)B(V,64,3)
#define H0(X,Y) B(Y,100,0)B(Y,68,1)B(Y,96,2)B(Y,64,3)
#define Z0(X,Y) L(X,0,5)L(X,32,6)A(1,5,7)A(2,6,4)W3 A(6,3,6)A(0,5,5)M(5,4,12)L(X,64,5)L(X,96,4)M(6,7,8)A(5,1,6)W3 A(2,4,7)A(0,5,5)A(3,4,4)M(5,7,13)F(t0,448(%%rsi))L(X,-64,7)M(6,4,9)B(Y,32,5)B(Y,0,4)F(t0,384(%%rsi))M(7,5,14)L(X,-128,6)M(6,5,12)M(6,4,8)L(X,-96,6)F(t0,256(%%rsi))M(4,7,10)L(X,-32,7)M(7,4,11)M(5,7,15)L(X,288,7)M(6,5,13)M(6,4,9)W3 A(3,7,4)L(X,256,6)A(1,6,5)M(4,5,10)A(6,0,6)W3 L(X,320,4)F(t0,320(%%rsi))A(4,1,1)L(X,352,5)W3 A(2,7,7)W3 A(3,5,3)W3 A(0,4,0)W4 B(Y,36,4)M(6,7,14)A(2,5,2)M(1,3,11)L(X,192,6)W3 L(X,160,5)M(4,5,13)B(Y,4,7)M(4,6,14)L(X,128,3)S(160,%%rsi,13)M(4,3,12)S(192,%%rsi,14)M(6,7,10)W3 L(X,224,6)M(7,3,8)M(4,6,15)M(7,5,9)S(128,%%rsi,12)S(0,%%rsi,8)S(32,%%rsi,9)M(7,6,11)S(96,%%rsi,11)M(0,2,15)ZR(9)ZR(12)ZR(13)S(64,%%rsi,10)ZR(10)ZR(11)ZR(8)W3 S(224,%%rsi,15)ZR(15)ZR(14)
#undef H
#define H t0
#define QS_
TF_(p128_store,IN_ INC_,T4_(16,G0,H0,Z0),,0)
#undef H
#undef QS_
#define G1(X,Y,U,V) L(X,0,6)L(X,32,4)A(6,2,5)A(4,3,7)M(5,7,8)W3 A(6,0,6)A(4,1,5)M(6,5,12)L(X,64,7)L(X,96,6)W3 A(6,3,4)A(7,2,5)M(4,5,9)A(6,1,6)B(Y,0,4)B(Y,32,5)A(7,0,7)M(6,7,13)L(X,-64,6)L(X,-32,7)M(4,6,10)M(5,6,14)M(4,7,11)M(5,7,15)L(X,-128,6)M(4,6,8)M(5,6,12)L(X,-96,7)M(4,7,9)M(5,7,13)L(X,256,6)L(X,288,5)A(5,1,4)A(6,2,7)A(6,0,6)A(5,3,5)M(7,5,10)M(4,6,14)L(X,320,6)L(X,352,5)A(6,0,7)A(5,3,0)B(Y,36,3)L(X,128,4)A(5,1,1)A(6,2,5)M(7,1,15)M(0,5,11)L(X,160,7)B(Y,4,5)B(V,100,0)L(X,224,6)M(4,5,8)M(3,4,12)M(3,7,13)M(7,5,9)L(X,192,7)M(5,7,10)B(V,96,1)B(V,68,2)M(3,7,14)M(5,6,11)M(3,6,15)B(V,64,3)
#define H1(X,Y) B(Y,100,0)B(Y,96,1)B(Y,68,2)B(Y,64,3)
#define Z1(X,Y) L(X,0,7)L(X,32,4)W3 A(3,4,6)A(4,1,4)A(0,7,5)W3 A(2,7,7)M(6,7,8)F(t1,0(%%rbx))L(X,64,6)M(5,4,12)A(6,2,4)W3 L(X,96,5)A(0,6,6)A(5,3,7)M(4,7,9)L(X,-32,7)W3 A(1,5,5)B(Y,0,4)F(t0,256(%%rsi))M(5,6,13)F(H,(%%r8,%%r11))W4 B(Y,32,6)L(X,-64,5)M(5,6,14)M(6,7,15)M(5,4,10)M(7,4,11)W3 L(X,-96,7)W3 L(X,-128,5)M(5,6,12)M(5,4,8)M(7,4,9)M(6,7,13)L(X,288,5)L(X,256,4)A(1,5,6)W3 A(0,4,7)F(H,(%%r8))A(5,3,5)A(2,4,4)M(4,5,10)B(Y,4,4)W3 L(X,352,5)M(6,7,14)W3 A(1,5,1)F(t0,320(%%rsi))A(5,3,3)L(X,224,5)W3 L(X,320,7)A(2,7,2)L(X,128,6)M(6,4,8)F(t0,384(%%rsi))W3 A(7,0,0)M(0,1,15)B(Y,36,0)M(2,3,11)M(0,6,12)F(t1,128(%%rbx))W3 L(X,160,1)S(0,%%rsi,8)M(0,1,13)S(128,%%rsi,12)M(1,4,9)L(X,192,1)M(5,0,15)W3 S(224,%%rsi,15)M(1,0,14)ZR(8)ZR(12)S(32,%%rsi,9)M(5,4,11)W3 S(192,%%rsi,14)F(t1,384(%%rbx))W3 S(160,%%rsi,13)W3 S(96,%%rsi,11)M(4,1,10)ZR(13)ZR(9)ZR(11)ZR(14)F(t1,256(%%rbx))S(64,%%rsi,10)ZR(10)ZR(15)F(t0,448(%%rsi))
#undef H
#define H t0
#define QS_ "addq $512,%%rbx\n\t"
TF_(p128_store_q,IN_ INC_,T4_(33,G1,H1,Z1),Qf_ qq COMMA_,qq)
#undef H
#undef QS_
#define AD(n) "addq $256,%%r" #n "\n\t"
#define QP "prefetcht0 0(%%r12)\n\tprefetcht0 64(%%r12)\n\tprefetcht0 128(%%r12)\n\tprefetcht0 192(%%r12)\n\t"
#define N(o,r) P(o,%%rsi,r)
#define T(o,r) S(o,%%rsi,r)
#define I(o,r) P(o,%%rbx,r)
#define J(o,r) S(o,%%rbx,r)
#define E(o,r) R(68352+o,%%rbx,r)
#define O(o,r) S(68352+o,%%rsi,r)
#define Su(o,r) S(68352+o,%%rbx,r)
#define Pz(o,r) P(o,%%r12,r)
#define So(o,r) S(o,%%r13,r)
#define G2(X,Y,U,V) L(X,0,5)L(X,32,7)A(5,1,4)A(7,3,6)M(4,6,8)A(5,2,5)A(7,0,4)L(X,64,6)L(X,96,7)M(5,4,12)A(7,3,5)A(6,1,4)M(5,4,9)B(Y,0,4)B(Y,32,5)A(7,0,7)A(6,2,6)M(7,6,13)L(X,-64,6)L(X,-32,7)M(5,6,14)M(4,6,10)M(5,7,15)M(4,7,11)L(X,-128,6)L(X,-96,7)M(5,6,12)M(4,6,8)M(4,7,9)M(5,7,13)L(X,256,5)A(5,2,4)A(5,1,7)L(X,288,6)W3 A(6,3,5)A(6,0,6)M(4,6,14)M(7,5,10)L(X,352,5)L(X,320,6)W3 A(5,0,7)A(6,2,0)B(Y,36,4)L(X,128,2)A(6,1,1)A(5,3,6)M(1,6,11)M(7,0,15)L(X,160,5)B(Y,4,6)B(V,96,0)B(V,68,1)L(X,192,7)M(2,6,8)M(4,2,12)M(5,6,9)M(4,5,13)M(4,7,14)M(6,7,10)B(V,100,2)L(X,224,7)M(6,7,11)M(4,7,15)B(V,64,3)
#define H2(X,Y) B(Y,96,0)B(Y,68,1)B(Y,100,2)B(Y,64,3)
#undef H
#define H t1
#define QS_
#define Z2(X,Y) L(X,0,6)F(t0,320(%%rsi))W3 L(X,64,4)W3 L(X,320,5)W3 L(X,256,7)M(0,4,13)F(t0,256(%%rsi))M(3,6,8)M(5,0,15)N(160,13)M(4,3,9)M(3,5,11)L(X,32,5)W3 L(X,96,4)M(0,7,14)W3 N(0,8)M(6,0,12)M(7,3,10)L(X,352,0)M(2,5,12)N(192,14)M(5,1,8)W3 N(128,12)M(4,1,9)F(t0,384(%%rsi))M(2,4,13)W3 N(32,9)L(X,288,4)M(1,4,10)M(0,2,15)B(Y,0,3)W3 L(X,-128,7)B(Y,36,6)B(Y,32,5)M(3,7,8)F(H,(%%r8,%%r11))M(1,0,11)B(Y,4,1)F(t0,448(%%rsi))W3 N(64,10)W3 L(X,-96,0)F(H,(%%r8))M(5,7,12)W3 L(X,-32,7)M(7,3,11)M(0,5,13)M(3,0,9)L(X,-64,0)M(5,7,15)M(3,0,10)W3 L(X,224,7)M(5,0,14)W3 L(X,160,0)W3 L(X,128,5)M(5,6,12)N(96,11)M(6,0,13)N(224,15)M(1,5,8)W3 L(X,192,5)M(1,5,10)M(6,7,15)M(6,5,14)M(1,7,11)M(0,1,9)T(32,9)T(128,12)T(64,10)ZR(9)W3 T(96,11)T(224,15)ZR(11)ZR(12)W3 T(160,13)T(0,8)M(4,2,14)ZR(15)ZR(8)W3 T(192,14)ZR(10)ZR(13)ZR(14)
TF_(p128_addU0,IN_ INC_,T4_(13,G2,H2,Z2),,0)
#define TG_(NAME,INI,LOOP,QA,QV) static ATT((Xk_,hot,aligned(256)))void NAME(Qf_ b,Qf_ ne,float*c,QA Qf_ next,int ldb,Qf_ a,Qf_ x,Xf_ ic,Qf_ z,Qf_ rr,float*o){register Qf_ pf __asm__("r8")=next?next:b;register Xf_ st __asm__("r11")=next?(Xf_)ldb*4:0,n __asm__("r9")=ic,gc __asm__("r10");Qf_ q=QV;b +=160;register Qf_ z_ __asm__("r12")=z,*r_ __asm__("r15")=rr;register float*o_ __asm__("r13")=o;Xe_(INI LOOP:"+a"(b),"+d"(a),"+D"(x),"+S"(c),"+b"(q),"+r"(pf),"+r"(n),"=&r"(gc),"+r"(z_),"+r"(r_),"+r"(o_):"c"(ne),"r"(st):CLOB16);}
#undef QS_
#define QS_ AD(12)QP "nop\n\t"
#define Z5(X,Y) W3 L(X,64,6)L(X,0,7)F(t0,384(%%rsi))M(6,0,13)M(0,7,12)L(X,320,4)W3 L(X,-64,5)M(7,3,8)W3 N(160,13)L(X,256,7)Pz(0,8)F(t0,256(%%rsi))M(3,4,11)M(7,3,10)M(3,6,9)L(X,32,3)N(128,12)M(3,2,12)N(32,9)W3 L(X,96,6)M(2,6,13)M(0,4,15)B(Y,0,4)M(1,6,9)M(7,0,14)L(X,288,6)M(2,6,14)M(1,3,8)Pz(128,12)Pz(160,13)M(6,1,10)N(0,8)L(X,352,6)F(t0,448(%%rsi))M(1,6,11)N(64,10)F(H,(%%r8))L(X,-96,3)W3 N(192,14)Pz(32,9)Pz(64,10)W4 B(Y,32,7)W4 B(Y,36,0)M(3,4,9)W3 L(X,-128,1)F(t0,320(%%rsi))M(2,6,15)Pz(192,14)Pz(224,15)B(Y,4,6)M(3,7,13)M(1,7,12)M(5,7,14)M(4,1,8)M(4,5,10)L(X,128,5)Pz(96,11)W3 N(96,11)L(X,-32,3)F(H,(%%r8,%%r11))M(5,0,12)L(X,160,1)W3 N(224,15)M(4,3,11)M(1,6,9)T(32,9)M(1,0,13)W3 L(X,192,1)M(6,5,8)W3 T(160,13)M(6,1,10)M(7,3,15)L(X,224,7)T(0,8)T(64,10)M(6,7,11)M(0,1,14)ZR(9)W3 T(128,12)T(96,11)W3 T(192,14)ZR(8)ZR(11)ZR(14)ZR(10)ZR(13)ZR(12)M(7,0,15)W3 T(224,15)ZR(15)
TG_(p128_addU,IN_ INC_,T4_(13,G2,H2,Z5),,0)
#undef QS_
#define QS_ AD(12)AD(13)QP
#define Z8(X,Y) W3 L(X,256,5)L(X,64,6)F(t0,320(%%rsi))W3 L(X,0,7)M(7,3,8)M(3,6,9)L(X,320,4)M(0,6,13)F(t0,256(%%rsi))L(X,32,6)M(7,0,12)L(X,96,7)W3 N(128,12)M(5,3,10)M(3,4,11)M(7,1,9)M(4,0,15)M(6,2,12)M(2,7,13)W3 L(X,352,3)N(0,8)L(X,288,4)N(32,9)W3 N(160,13)B(Y,32,7)M(4,1,10)M(4,2,14)F(t0,384(%%rsi))W4 B(Y,0,4)F(t0,448(%%rsi))N(64,10)W3 N(192,14)M(0,5,14)B(Y,36,5)M(1,3,11)L(X,-96,0)M(2,3,15)M(6,1,8)B(Y,4,3)F(H,(%%r8,%%r11))F(H,(%%r8))L(X,-128,6)W3 L(X,-64,2)M(0,4,9)M(0,7,13)L(X,160,1)L(X,-32,0)M(6,7,12)M(4,6,8)M(7,2,14)M(2,4,10)W3 N(96,11)L(X,128,2)M(1,3,9)M(3,2,8)W3 N(224,15)M(1,5,13)M(7,0,15)M(5,2,12)W3 L(X,224,7)L(X,192,1)M(5,1,14)M(3,1,10)W3 T(0,8)M(5,7,15)M(4,0,11)Pz(0,8)Pb(0,8)So(0,8)T(128,12)Pz(128,12)T(32,9)Pz(32,9)Pb(128,12)Pb(32,9)M(3,7,11)T(160,13)Pz(160,13)ZR(8)So(32,9)Pb(160,13)So(128,12)So(160,13)W3 T(64,10)Pz(64,10)T(224,15)T(192,14)Pb(64,10)Pb(192,14)ZR(13)W3 T(96,11)Pz(96,11)ZR(9)So(64,10)Pb(96,11)ZR(12)Pz(192,14)So(96,11)So(192,14)ZR(14)Pb(224,15)Pz(224,15)ZR(11)So(224,15)ZR(10)ZR(15)
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r)
TG_(p128_add5a,IN_ INC_,T4_(13,G2,H2,Z8),,0)
#undef QS_
#define QS_ AD(12)AD(13)QP
#define Z7(X,Y) Ra(0,4)Pz(0,4)L(X,64,5)M(0,5,13)L(X,0,6)F(t0,384(%%rsi))M(6,0,12)Pb(0,4)L(X,256,7)M(5,3,9)N(160,13)Ra(128,5)M(3,7,10)M(6,3,8)L(X,320,6)A(4,8,8)M(7,0,14)Ra(32,7)Pz(128,5)M(6,3,11)M(0,6,15)Ra(160,0)Pb(160,0)Pz(160,0)N(96,11)N(128,12)N(0,8)L(X,96,3)L(X,288,6)Pz(32,7)M(3,2,13)Pb(128,5)L(X,32,4)M(1,3,9)Ra(64,3)W3 A(5,12,12)M(4,2,12)Ra(192,5)W3 A(0,13,13)Pb(192,5)L(X,352,0)Pb(32,7)Pb(64,3)Pz(192,5)M(6,2,14)F(t0,448(%%rsi))M(0,2,15)M(4,1,8)N(64,10)Pz(64,3)W3 A(7,9,9)M(1,0,11)B(Y,32,4)N(224,15)Ra(224,7)W3 N(192,14)Pz(224,7)W3 L(X,-128,0)Ra(96,2)Pb(224,7)A(14,5,14)M(1,6,10)B(Y,0,1)W3 L(X,-96,5)F(t0,256(%%rsi))M(1,5,9)M(5,4,13)Pz(96,2)B(Y,36,5)B(Y,4,6)N(32,9)Pb(96,2)F(H,(%%r8))M(1,0,8)A(2,11,11)F(t0,320(%%rsi))W3 A(3,10,10)L(X,-64,2)M(0,4,12)M(4,2,14)W3 L(X,160,3)A(15,7,15)L(X,192,0)M(3,5,13)M(1,2,10)F(H,(%%r8,%%r11))L(X,-32,7)L(X,128,2)M(2,6,8)M(7,1,11)T(0,8)M(6,3,9)T(160,13)M(5,2,12)L(X,224,3)M(7,4,15)W3 T(128,12)M(0,5,14)ZR(8)M(6,0,10)T(32,9)M(6,3,11)ZR(9)W3 T(192,14)M(5,3,15)ZR(13)W3 T(64,10)T(96,11)ZR(14)ZR(12)ZR(11)ZR(10)W3 T(224,15)ZR(15)
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r13,r)
#define Ra(o,r) R(o,%%r13,r)
#define Pb(o,r)
TG_(p128_add3a,IN_ INC_,T4_(13,G2,H2,Z7),,0)
#undef QS_
#define QS_ AD(12)AD(15)QP
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r)
TG_(p128_add2b,IN_ INC_,T4_(13,G2,H2,Z7),,0)
#undef QS_
#define QS_ AD(12)AD(15)AD(13)QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r) P(o,%%r15,r)
TG_(p128_add5b,IN_ INC_,T4_(13,G2,H2,Z8),,0)
#undef QS_
#define QS_ AD(12)AD(15)AD(13)QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r) P(o,%%r13,r)
TG_(p128_add3b,IN_ INC_,T4_(13,G2,H2,Z7),,0)
#undef H
#undef QS_
#define G3(X,Y,U,V) W3 L(X,0,6)W3 L(X,32,4)A(6,1,5)W3 A(4,3,7)A(4,0,4)A(6,2,6)M(5,7,8)W3 L(X,64,7)L(X,96,5)M(4,6,12)A(5,3,4)W3 A(7,1,6)M(4,6,9)A(5,0,5)BL(Y,0,4)B(Y,32,6)W3 A(7,2,7)M(5,7,13)L(X,-64,5)L(X,-32,7)M(4,5,10)M(6,5,14)M(6,7,15)M(4,7,11)L(X,-128,7)M(6,7,12)M(4,7,8)L(X,-96,5)M(4,5,9)M(6,5,13)W3 L(X,256,7)W3 A(7,1,5)A(7,2,4)W3 L(X,288,6)A(6,0,7)W3 A(6,3,6)M(5,6,10)W3 L(X,320,5)L(X,352,6)W3 A(6,3,3)A(6,0,6)M(4,7,14)B(V,96,0)W3 L(X,128,4)A(5,2,7)A(5,1,2)M(6,7,15)M(3,2,11)L(X,160,3)B(Y,4,5)B(V,68,1)L(X,192,6)B(Y,36,7)M(4,5,8)M(4,7,12)M(3,5,9)M(3,7,13)M(5,6,10)B(V,100,2)L(X,224,3)M(6,7,14)M(7,3,15)M(5,3,11)B(V,64,3)
#define H3(X,Y) B(Y,96,0)B(Y,68,1)B(Y,100,2)B(Y,64,3)
#undef H
#define H t1
#define QS_ "addq $256,%%rbx\n\t"
#define Z3(X,Y) L(X,64,4)L(X,32,6)L(X,0,7)M(0,4,13)M(7,3,8)L(X,96,5)M(3,4,9)N(0,8)L(X,320,4)M(0,7,12)M(2,6,12)N(128,12)L(X,256,7)M(6,1,8)M(4,0,15)M(0,7,14)M(5,1,9)B(Y,0,6)L(X,288,0)M(2,5,13)L(X,352,5)N(32,9)M(3,7,10)M(4,3,11)M(5,2,15)L(X,-128,4)M(0,1,10)M(2,0,14)M(1,5,11)M(4,6,8)W3 L(X,-64,7)B(Y,4,5)B(Y,36,2)N(64,10)W3 L(X,-96,0)B(Y,32,3)N(192,14)L(X,224,1)F(H,(%%r8,%%r11))M(4,3,12)M(3,7,14)M(0,3,13)L(X,128,4)N(96,11)N(160,13)M(7,6,10)L(X,-32,7)N(224,15)M(4,5,8)M(7,3,15)M(2,4,12)E(0,3)M(7,6,11)E(128,4)W3 L(X,192,7)M(6,0,9)L(X,160,0)E(32,6)M(5,0,9)M(1,2,15)M(1,5,11)M(0,2,13)M(5,7,10)A(6,9,5)M(2,7,14)W3 E(160,2)A(4,12,7)A(2,13,0)O(32,5)A(3,8,1)O(0,1)I(32,9)E(96,5)W3 I(0,8)E(192,1)O(128,7)W3 O(160,0)W3 A(3,8,7)E(64,3)F(H,(%%r8))I(128,12)A(1,14,0)J(32,9)A(9,6,6)Su(32,6)A(4,12,4)I(192,14)Su(0,7)J(128,12)W3 E(224,6)I(160,13)W3 Su(128,4)O(192,0)A(6,15,4)W3 A(5,11,7)I(96,11)A(3,10,0)I(224,15)A(2,13,2)A(1,14,1)O(64,0)I(64,10)Su(160,2)Su(192,1)A(3,10,3)W3 O(224,4)J(192,14)ZR(9)J(160,13)Su(64,3)ZR(12)J(0,8)A(5,11,5)ZR(8)ZR(14)A(6,15,6)J(224,15)ZR(13)J(96,11)ZR(11)J(64,10)Su(224,6)O(96,7)ZR(15)Su(96,5)ZR(10)
TF_(p128_u3U0,IN_,T4_(20,G3,H3,Z3),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)QP "nop\n\t"
#define Z6(X,Y) L(X,96,7)L(X,64,6)M(7,2,13)L(X,32,5)W3 N(0,8)W3 L(X,0,4)M(3,6,9)M(1,5,8)M(4,3,8)M(4,0,12)L(X,352,4)M(2,5,12)N(128,12)M(0,6,13)M(1,7,9)L(X,256,7)L(X,320,6)W3 N(160,13)M(0,6,15)M(4,2,15)W3 L(X,288,5)M(4,1,11)M(7,0,14)W3 N(32,9)M(1,5,10)B(Y,32,1)W4 B(Y,0,0)M(3,6,11)M(7,3,10)B(Y,36,7)M(2,5,14)W3 L(X,-128,3)F(H,(%%r8,%%r11))B(Y,4,5)L(X,-96,4)F(H,(%%r8))L(X,-64,6)M(3,0,8)N(96,11)M(4,1,13)N(64,10)L(X,128,2)M(0,4,9)M(1,6,14)L(X,-32,4)M(1,3,12)N(224,15)W3 L(X,160,3)M(3,5,9)M(3,7,13)M(6,0,10)M(4,0,11)E(32,3)M(2,5,8)L(X,192,0)M(7,2,12)W3 L(X,224,6)M(1,4,15)A(3,9,1)M(7,0,14)E(160,2)M(5,6,11)M(7,6,15)O(32,1)E(0,7)M(5,0,10)W3 E(128,0)A(0,12,6)A(2,13,1)O(160,1)A(7,8,1)I(0,8)W3 I(128,12)I(160,13)O(128,6)O(0,1)W3 N(192,14)J(160,13)W3 I(32,9)A(8,7,1)J(128,12)A(0,12,0)A(2,13,2)A(9,3,7)Pz(0,1)J(32,9)Pz(128,0)E(96,4)Pz(32,7)Su(0,1)E(192,1)A(1,14,3)Su(128,0)Pz(160,2)W3 Su(32,7)E(64,0)W3 Su(160,2)I(192,14)E(224,7)A(10,0,2)A(4,11,5)W3 A(7,15,6)I(96,11)W3 O(224,6)O(192,3)I(64,10)W3 I(224,15)A(0,10,3)W3 O(96,5)A(7,15,6)O(64,2)A(1,14,1)Pz(224,6)Pz(64,3)Pz(96,4)W3 J(0,8)W3 A(4,11,4)Pz(192,1)W3 Su(96,4)ZR(12)Su(192,1)J(96,11)J(192,14)W3 Su(64,3)W3 J(64,10)ZR(9)ZR(13)ZR(11)ZR(10)ZR(8)ZR(14)Su(224,6)J(224,15)ZR(15)
TG_(p128_u3U,IN_,T4_(20,G3,H3,Z6),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(13)QP
#define ZA(X,Y) L(X,64,6)W3 L(X,0,4)L(X,32,7)M(6,0,13)M(4,3,8)M(7,1,8)L(X,96,5)M(0,4,12)M(2,7,12)M(6,3,9)L(X,288,4)M(1,5,9)N(0,8)M(5,2,13)L(X,320,5)M(3,5,11)W3 N(128,12)L(X,256,7)W3 L(X,352,6)M(0,5,15)M(1,6,11)B(Y,0,5)M(1,4,10)B(Y,36,1)M(0,7,14)M(2,6,15)B(Y,32,6)M(7,3,10)M(4,2,14)F(H,(%%r8))L(X,160,2)N(32,9)B(Y,4,4)F(H,(%%r8,%%r11))L(X,-96,7)L(X,-128,3)M(7,6,13)W3 N(192,14)W3 E(32,0)W3 N(224,15)M(5,3,8)N(64,10)M(5,7,9)M(6,3,12)L(X,128,7)N(96,11)L(X,-64,3)M(6,3,14)M(5,3,10)L(X,-32,3)M(3,5,11)L(X,224,5)M(3,6,15)N(160,13)W3 L(X,192,3)E(0,6)M(3,4,10)M(4,7,8)M(5,1,15)M(2,1,13)M(1,3,14)M(7,1,12)M(4,2,9)E(128,7)A(12,7,2)A(9,0,3)W3 E(160,1)M(5,4,11)A(13,1,5)A(6,8,4)I(0,8)O(160,5)J(0,8)A(6,8,6)W3 O(0,4)E(192,4)W3 Su(0,6)I(32,9)I(160,13)W3 I(128,12)W3 J(32,9)J(160,13)A(1,13,1)A(7,12,7)Su(160,1)Pb(0,6)Su(128,7)A(9,0,0)Pz(160,1)Pb(128,7)Pz(128,7)Su(32,0)So(128,7)Pb(32,0)Pz(32,0)W3 O(128,2)So(32,0)Pb(160,1)J(128,12)E(64,0)A(10,0,2)E(224,7)Pz(0,6)O(32,3)So(160,1)E(96,3)A(3,11,1)W3 I(64,10)O(96,1)O(64,2)A(14,4,2)A(7,15,1)I(224,15)W3 J(224,15)A(0,10,0)I(192,14)W3 J(192,14)A(4,14,4)I(96,11)O(192,2)Su(64,0)A(3,11,3)A(7,15,7)So(0,6)W3 J(96,11)Pz(64,0)Su(192,4)Su(224,7)W3 Su(96,3)Pz(192,4)Pb(192,4)Pb(64,0)So(192,4)Pz(224,7)So(64,0)ZR(13)W3 O(224,1)Pb(224,7)Pb(96,3)J(64,10)ZR(9)So(224,7)ZR(11)ZR(10)Pz(96,3)ZR(15)So(96,3)ZR(12)ZR(14)ZR(8)
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r)
TG_(p128_u35a,IN_,T4_(20,G3,H3,ZA),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(13)QP
#define Z9(X,Y) L(X,0,7)L(X,32,6)L(X,96,4)L(X,64,5)M(7,0,12)M(7,3,8)M(1,4,9)M(2,6,12)W3 L(X,320,7)M(0,5,13)W3 N(0,8)M(3,5,9)M(0,7,15)M(2,4,13)W3 L(X,256,4)M(4,0,14)N(128,12)L(X,288,5)B(Y,0,0)W3 N(160,13)M(5,1,10)N(32,9)M(6,1,8)L(X,352,6)M(6,1,11)B(Y,32,1)M(3,4,10)M(5,2,14)M(2,6,15)B(Y,36,4)M(3,7,11)F(H,(%%r8))N(64,10)F(H,(%%r8,%%r11))L(X,-64,3)L(X,-128,5)W3 N(192,14)L(X,-96,6)N(96,11)M(5,0,8)M(3,0,10)M(1,3,14)N(224,15)L(X,128,3)M(1,6,13)L(X,-32,7)B(Y,4,2)M(7,1,15)M(1,5,12)L(X,160,5)M(6,0,9)E(32,6)L(X,192,1)M(2,5,9)M(4,3,12)M(0,7,11)L(X,224,7)M(3,2,8)M(1,2,10)M(5,4,13)E(128,5)W3 E(0,0)M(7,2,11)A(0,8,2)M(4,1,14)A(12,5,3)W3 O(0,2)I(0,8)A(9,6,2)O(128,3)E(160,1)O(32,2)W3 I(128,12)W3 A(1,13,3)I(160,13)O(160,3)J(0,8)I(32,9)W3 J(128,12)M(4,7,15)W3 A(0,8,7)A(1,13,1)A(6,9,6)J(32,9)Pb(0,7)Pb(32,6)Pb(160,1)Pz(0,7)J(160,13)Pa(0,7)Pb(128,5)Su(0,7)Pz(128,5)A(12,5,5)Pa(128,5)Pz(160,1)Pz(32,6)Pa(160,1)Su(128,5)W3 Su(160,1)Pa(32,6)E(224,3)E(96,2)E(64,5)W3 E(192,4)W3 A(5,10,7)W3 O(64,7)Su(32,6)A(2,11,1)A(4,14,0)O(96,1)A(15,3,1)I(192,14)I(64,10)A(5,10,5)O(224,1)Pa(64,5)W3 I(96,11)J(64,10)A(14,4,4)Pz(192,4)I(224,15)W3 J(96,11)Pb(64,5)Pz(96,2)A(3,15,3)Pa(224,3)Pb(224,3)A(11,2,2)Pa(192,4)Pz(64,5)Pb(192,4)W3 J(224,15)O(192,0)W3 Su(192,4)J(192,14)Pa(96,2)Pb(96,2)Pz(224,3)Su(96,2)Su(224,3)ZR(14)Su(64,5)ZR(15)ZR(10)ZR(13)ZR(11)ZR(8)ZR(9)ZR(12)
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r13,r)
#define Ra(o,r) R(o,%%r13,r)
#define Pb(o,r)
TG_(p128_u33a,IN_,T4_(20,G3,H3,Z9),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(15)QP
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r)
TG_(p128_u32b,IN_,T4_(20,G3,H3,Z9),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(15)AD(13)QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pb(o,r) P(o,%%r15,r)
TG_(p128_u35b,IN_,T4_(20,G3,H3,ZA),float*d COMMA_,d)
#undef QS_
#define QS_ "addq $256,%%rbx\n\t"AD(12)AD(15)AD(13)QP "nop\n\t"
#undef Pa
#undef Ra
#undef Pb
#define Pa(o,r) P(o,%%r15,r)
#define Ra(o,r) R(o,%%r15,r)
#define Pb(o,r) P(o,%%r13,r)
TG_(p128_u33b,IN_,T4_(20,G3,H3,Z9),float*d COMMA_,d)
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
Xl_ void sa_finish(float*dst,V a,V b){
V t=VA(a,b);
__m128 l=_mm_add_ps(Qh_(t),_mm256_extractf128_ps(t,1));
_mm_storel_pi((__m64*)dst,_mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}
Xl_ void sa_twins(float*dst,float*other,V p,V q){
__m128 a=_mm_add_ps(Qh_(p),_mm256_extractf128_ps(p,1));
__m128 b=_mm_add_ps(Qh_(q),_mm256_extractf128_ps(q,1));
__m128 sums=_mm_add_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
_mm_storel_pi((__m64*)dst,sums);
_mm_storeh_pi((__m64*)other,sums);
}
Xl_ V sa_dot(V a,V b,V c){
return Qj_(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
#define SHUF_M(r0,r1,t0,t1,op,d) "vshufps $0x88,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t0 "\n\tvshufps $0xdd,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t1 "\n\tvandps (%[msk]),%%ymm" #t0 ",%%ymm" #t0 "\n\tvandps (%[msk]),%%ymm" #t1 ",%%ymm" #t1 "\n\t" op " %%ymm" #t1 ",%%ymm" #t0 ",%%ymm" #d "\n\t"
#define SAS_B(O,SM) LDY(#O "+64(%[c])",4) LDY(#O "+96(%[c])",5) LDY(#O "+64(%[b])",6) LDY(#O "+96(%[b])",7)SM(4,5,14,15,"vfmadd231ps",3) ADDY(4,6,8) ADDY(5,7,9) LDY(#O "+64(%[a])",10) LDY(#O "+96(%[a])",11) SUBY(6,10,6) SUBY(7,11,7) STY(6,#O "+64(%[b])") STY(7,#O "+96(%[b])") STY(8,#O "+64(%[a])") STY(9,#O "+96(%[a])")SHUF_OP(6,7,14,15,"vfmadd231ps",0) SUBY(10,8,10) SUBY(11,9,11) STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])")SHUF_OP(8,9,14,15,"vfmadd231ps",1)SM(10,11,14,15,"vfmadd231ps",2) LDY(#O "+0(%[b])",4) LDY(#O "+0(%[a])",5) LDY(#O "+32(%[b])",7) LDY(#O "+32(%[a])",8)"vaddps " #O "+0(%[c]),%%ymm4,%%ymm6\n\tvaddps " #O "+32(%[c]),%%ymm7,%%ymm9\n\t" SUBY(4,5,4) SUBY(7,8,7) STY(4,#O "+0(%[b])") STY(7,#O "+32(%[b])") STY(6,#O "+0(%[a])") STY(9,#O "+32(%[a])") SUBY(5,6,6) SUBY(8,9,9) STY(6,#O "+0(%[as])") STY(9,#O "+32(%[as])")
static float X6[H + 8]BUF;
NH void sa_s312(Qg_ a,Qg_ b,Qe_ c){
float*as=A_str2,*x7=POOL.x7,*x3=POOL.x3,*xp=X6,*x4=POOL.x4;
Xf_ rc=64,kc=0;
Xe_(
"jmp 1f\n\t.p2align 5\n\t1:\n\t" ZXY(0)ZXY(1)ZXY(2)ZXY(3)
"movl $3,%k[kc]\n\tjmp 2f\n\t.p2align 6\n\t.nops 32\n\t2:\n\t"
SAS_B(0,SHUF_OP)SAS_B(128,SHUF_OP)
"addq $256,%[a]\n\taddq $256,%[b]\n\taddq $256,%[c]\n\taddq $256,%[as]\n\tdecl %k[kc]\n\tjnz 2b\n\t"
SAS_B(0,SHUF_OP)SAS_B(128,SHUF_M)
"addq $256,%[a]\n\taddq $256,%[b]\n\taddq $256,%[c]\n\taddq $256,%[as]\n\t"
HRED(0,1,4,5,6,7,x7,x3)HRED(2,3,4,5,6,7,xp,x4)
"addq $8,%[x7]\n\taddq $8,%[x3]\n\taddq $8,%[xp]\n\taddq $8,%[x4]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
:[a]"+&r"(a),[b]"+&r"(b),[c]"+&r"(c),[as]"+&r"(as),[x7]"+&r"(x7),[x3]"+&r"(x3),[xp]"+&r"(xp),[x4]"+&r"(x4),[rc]"+&r"(rc),[kc]"+&r"(kc)
:[msk]"r"(ML_):CLOB16);
}
#define SAT_B(O,P,Q,M,SM) LDY(#O "+64(%[a])",8) LDY(#O "+96(%[a])",9)"vsubps " #O "+64(%[as]),%%ymm8,%%ymm10\n\tvsubps " #O "+96(%[as]),%%ymm9,%%ymm11\n\t" STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") SM(8,9,12,13,M,P) SM(10,11,14,15,M,Q) LDY(#O "+0(%[a])",8) LDY(#O "+32(%[a])",9)"vsubps " #O "+0(%[as]),%%ymm8,%%ymm8\n\tvsubps " #O "+32(%[as]),%%ymm9,%%ymm9\n\t" STY(8,#O "+0(%[as])") STY(9,#O "+32(%[as])")
NH void sa_tail(Qe_ a12){
float*as=A_str2,*x2=POOL.x2,*xp=xi;
Xf_ rc=64;
Xe_(
"jmp 1f\n\t.p2align 6\n\t.nops 32\n\t1:\n\t"
SAT_B(0,0,4,"vmulps",SHUF_OP)SAT_B(128,1,5,"vmulps",SHUF_OP)SAT_B(256,2,6,"vmulps",SHUF_OP)SAT_B(384,3,7,"vmulps",SHUF_OP)
SAT_B(512,0,4,"vfmadd231ps",SHUF_OP)SAT_B(640,1,5,"vfmadd231ps",SHUF_OP)SAT_B(768,2,6,"vfmadd231ps",SHUF_OP)SAT_B(896,3,7,"vfmadd231ps",SHUF_M)
ADDY(1,0,0)ADDY(3,2,2)ADDY(2,0,0)ADDY(5,4,4)ADDY(7,6,6)ADDY(6,4,4)
HRED(0,4,8,9,10,11,x2,xp)
"addq $1024,%[a]\n\taddq $1024,%[as]\n\taddq $8,%[x2]\n\taddq $8,%[xp]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
:[a]"+&r"(a12),[as]"+&r"(as),[x2]"+&r"(x2),[xp]"+&r"(xp),[rc]"+&r"(rc)
:[msk]"r"(ML_):CLOB16);
}
#define DOT7_LOAD(O,I) LDY(#O "(%[x],%[" #I "])",10)LDY("32+" #O "(%[x],%[" #I "])",11)
#define DOT7_DIFF(O,I,L) "vsubps " #O "(%[" #L "],%[" #I "]),%%ymm10,%%ymm10\n\tvsubps 32+" #O "(%[" #L "],%[" #I "]),%%ymm11,%%ymm11\n\t" STY(10,#O "(%[" #L "],%[" #I "])")STY(11,"32+" #O "(%[" #L "],%[" #I "])")
#define DOT7_PLAIN(O,D) DOT7_LOAD(O,i) BC(#D "(%[a])",12)BC("32+" #D "(%[a])",13)DOT7_DIFF(O,i,y)DOT7_DIFF(O,i,p)FMA(10,12,6)FMA(11,12,7)FMA(10,13,8)FMA(11,13,9)
#define DOT7_PAIR(O,H,F,E,R,S) DOT7_LOAD(O,j)FNMA(10,11,H)DOT7_DIFF(O,j,y)FNMA(10,11,F)DOT7_DIFF(O,j,p)FNMA(10,11,E)FMA(10,12,R)FMA(10,13,S)FMA(11,14,R)FMA(11,15,S)
#define DOT7_GROUP(O,D) DOT7_PLAIN(O,D)BC("64+" #D "(%[a])",12)BC("96+" #D "(%[a])",13)BC("68+" #D "(%[a])",14)BC("100+" #D "(%[a])",15)DOT7_PAIR(128+O,0,2,4,6,8)DOT7_PAIR(192+O,1,3,5,7,9)DOT7_PLAIN(256+O,4+D)
#define DOT7_STEP(D) DOT7_GROUP(-256,D)"addq $512,%[j]\n\taddq $512,%[i]\n\t"
static ATT((Xk_,hot,aligned(256),optimize("O2")))void packed_t23(
float*x,float*y,float*p,float*bias,Qf_ left,float*out,float*ne7){
for(long half=0;half<2;++half){
long i=256,j=192*half + 256;
Qf_ a=left;
__asm__ volatile(
ZYY(0)ZYY(1)ZYY(2)ZYY(3)ZYY(4)ZYY(5)ZYY(6)ZYY(7)ZYY(8)ZYY(9)
"jmp 1f\n\t.p2align 6\n\t.nops 32\n\t1:\n\t"
DOT7_STEP(0)DOT7_STEP(8)DOT7_STEP(16)DOT7_STEP(24)
"addq $128,%[a]\n\tcmpq $14592,%[i]\n\tjnz 1b\n\t"
DOT7_STEP(0)DOT7_STEP(8)DOT7_STEP(16)
DOT7_PLAIN(-256,24)BC("64+24(%[a])",12)BC("96+24(%[a])",13)BC("68+24(%[a])",14)BC("100+24(%[a])",15)
DOT7_LOAD(-128,j)DOT7_DIFF(-128,j,y)DOT7_DIFF(-128,j,p)FNMA(10,11,4)FMA(10,12,6)FMA(10,13,8)FMA(11,14,6)FMA(11,15,8)
DOT7_LOAD(-64,j)DOT7_DIFF(-64,j,y)DOT7_DIFF(-64,j,p)FNMA(10,11,5)FMA(10,12,7)FMA(10,13,9)FMA(11,14,7)FMA(11,15,9)
DOT7_PLAIN(0,28)
STY(0,"16384(%[x])")STY(1,"16416(%[x])")STY(2,"(%[f])")STY(3,"32(%[f])")
STY(4,"(%[e])")STY(5,"32(%[e])")STY(6,"(%[c])")STY(7,"32(%[c])")
STY(8,"128(%[c])")STY(9,"160(%[c])")
:[i]"+&r"(i),[j]"+&r"(j),[a]"+&r"(a)
:[x]"r"(x+16*half),[y]"r"(y+16*half),[p]"r"(p+16*half),[f]"r"(bias+16*half),[e]"r"(ne7+16*half),[c]"r"(out+16*half)
:CLOB16);
}
}
#define LDC 1024
AI void two_rows(float*c,Qf_ z,Qf_ r,float*o,const char l,const char f){
for(int k=0;k<64;k +=8){V v=VL(c + k);if(l=='5')VS(c + k,v);
v=VA(v,VL(z + k));if(l=='3')v=VA(v,VL(o + k));if(f=='b')v=VA(v,VL(r + k));VS((l=='5'?o:c)+ k,v);}
}
#define X0(a)
#define X1(a) ,Z+(a),R+(a),O+(a)
#define ABS_(v) _mm256_and_si256(_mm256_castps_si256(v),_mm256_set1_epi32(0x7fffffff))
#define MAX_ _mm256_max_epi32
static __m256i KX[2];static V g_s[2][2];static UN g_r[LDN]BUF,g_c[LDN]BUF;static float g_m;static int g_x;
AI void KM(int w,CF*x,int n){__m256i m=KX[w];for(int k=0;k<n;k +=8)m=MAX_(m,ABS_(VL(x + k)));KX[w]=m;}
AI void g_put(int w,V q){g_s[w][0]=_mm256_max_ps(g_s[w][0],q);g_s[w][1]=VA(g_s[w][1],q);}
static UN g_top(__m256i v){UN t[8],m=0;_mm256_storeu_si256((__m256i*)t,v);for(int i=0;i<8;++i)m=t[i]>m?t[i]:m;return m;}
AI float g_f(UN u){float f;memcpy(&f,&u,4);return f;}
static int g_flat(const V*s){const UN m=g_top(ABS_(s[0])),t=g_top(ABS_(s[1]));return t<255u<<23 && g_f(m)*50<=g_f(t);}
static NI void g_scan(CF*A,CF*B){g_x=1;memset(g_c,0,sizeof g_c);for(int i=0;i<LDN;++i){UN m=0,t[LDN];memcpy(t,A +(size_t)i*LDN,sizeof t);for(int j=0;j<LDN;++j){UN u=t[j]& 0x7fffffff;m=u>m?u:m;}g_r[i]=m;
memcpy(t,B +(size_t)i*LDN,sizeof t);for(int j=0;j<LDN;++j){UN u=t[j]& 0x7fffffff;g_c[j]=u>g_c[j]?u:g_c[j];}}}
static int g_look(CF*X,const UN*g,float*o){UN h=0,l=-1;float s=0,q=0;for(int i=0;i<LDN;++i){h=g[i]>h?g[i]:h;l=g[i]<l?g[i]:l;}
for(int i=0;i<256;++i){float x=X[(size_t)i*(LDN/256)*LDN + i*37%LDN];s +=x/256;q +=x*x/256;}
o[0]=g_f(h);o[1]=s*s;o[2]=q - s*s;return h - l<=(g_x?2u<<23:5u<<22)&& h<180u<<23 && l>87u<<23;}
static int g_even(CF*A,CF*B){float a[3],b[3];const int k=g_look(A,g_r,a)& g_look(B,g_c,b);g_m=a[0]*b[0];return k && a[0]<=2*b[0]&& b[0]<=2*a[0]&& 2048*a[1]+ 1182*(a[2]+ b[2])<=1400*g_m;}
static NI int g_before(CF*A,CF*B){g_x=0;if(g_flat(g_s[0])&& g_flat(g_s[1])&& g_even(A,B))return 1;g_scan(A,B);return g_even(A,B);}
/* Products are stored without their corrections here, so rounding also grows with the corrections that wait in the records. Random signs keep these small; entries that lean one way
 * make all of them large at once. KS adds up the sizes of all records that c_end writes, row part (0) and column part (1).
 * Their mean is about 108 max|A| max|B| for random inputs and at least 215 where the accuracy limit was missed. g_ok tests it and the largest sum s. */
static V KS[2];
static int g_ok(float s){for(int w=0;w<2;++w){float u[8],t=0;_mm256_storeu_ps(u,KS[w]);for(int i=0;i<8;++i)t +=u[i];if(!(t<=200.f*(49*16*8*4)*g_m))return 0;}return s<=1200*g_m;}
static int c_bad;
static NI int g_after(CF*A,CF*B){if(c_bad)return 0;const UN a=g_top(KX[0]),b=g_top(KX[1]);if(a>=250u<<23||b>=250u<<23){if(!g_x)g_scan(A,B);return 0;}const float s=g_f(a)+ g_f(b);if(g_ok(s))return 1;if(g_x)return 0;g_scan(A,B);g_even(A,B);return g_ok(s);}
typedef struct{float v[16][12][8];}COR;
enum{NC=18,NQ=sizeof AR/(4*PBUF) + 1};
/* CO[i] belongs to the buffer that starts at CK[i]. No two buffers start less than PBUF floats apart, so (start - workspace)/PBUF is different for each: ID holds i at that place.
 * co() compares the start again; a pointer that is no buffer sets c_bad, and g_after then drops the whole result for the FP64 path. */
static COR CO[NC + 1]BUF;static Qf_ CK[NC];static unsigned char ID[NQ];static float E4[4][32]BUF,E5[4][32]BUF,E6[4][32]BUF,E7[4][32]BUF;
AI COR*co(Qf_ p){const size_t q=(size_t)(p - AR.s.b)/PBUF;const int i=q<NQ?ID[q]:0;if(__builtin_expect(CK[i]!=p,0))c_bad=1;return CO + i;}
AI void c_id(int i,Qf_ p){CK[i]=p;ID[(size_t)(p - AR.s.b)/PBUF]=i;}
AI void c_end(Qf_ x1,Qf_ b,Qf_ w,Qf_ z,Qf_ r,Qf_ o,const char l,const char f){
COR*c=co(w),*d=l=='5'?co(o):0;const COR*cz=f=='0'?0:co(z),*cr=f=='b'?co(r):0,*c3=l=='3'?co(o):0;__m256i mx=KX[0],me=KX[1];V keep=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,-1,-1,-1,-1,-1,-1)),qs[2]={KS[0],KS[1]};
for(int i=0;i<16;++i){const int k=8*i,p=i>>2,j=k & 31;const V x5=VL(POOL.x3 + k),x7=VL(POOL.x7 + k),x6=VL(X6 + k),x3=VL(xi + k),x2=VL(POOL.x2 + k),x4=VL(POOL.x4 + k),y1=VL(x1 + k);
const V e1=VL(b + p*PANEL + 4096 + j),e2=VL(b +(8 + p)*PANEL + 4096 + j),e3=VL(b +(12 + p)*PANEL + 4096 + j),e4=VL(E4[p]+ j),e5=VL(E5[p]+ j),e6=VL(E6[p]+ j),e7=VL(E7[p]+ j);
mx=MAX_(MAX_(MAX_(MAX_(mx,ABS_(x5)),MAX_(ABS_(x7),ABS_(x6))),MAX_(ABS_(x3),ABS_(x2))),MAX_(ABS_(x4),ABS_(y1)));me=MAX_(MAX_(MAX_(MAX_(me,ABS_(e1)),MAX_(ABS_(e2),ABS_(e3))),MAX_(ABS_(e4),ABS_(e5))),MAX_(ABS_(e6),ABS_(e7)));
V a1=y1,a2=x2,a5=x5,a7=x7;if(!i){a1=_mm256_and_ps(a1,keep);a2=_mm256_and_ps(a2,keep);a5=_mm256_and_ps(a5,keep);a7=_mm256_and_ps(a7,keep);}
const V t=VA(a1,x6),u=VA(t,a7),h=VA(e1,e6),g=VA(h,e7);V q[12]={VA(a1,a2),VA(VA(t,a5),x3),VA(u,x4),VA(u,a5),VA(e1,e2),VA(VA(h,e5),e3),VA(g,e4),VA(g,e5),Qd_,VA(e6,e3),VA(e6,e4),e6};
float*cv=c->v[i][0];Qf_ zv=cz?cz->v[i][0]:0,*rv=cr?cr->v[i][0]:0,*ov=c3?c3->v[i][0]:0;float*dv=d?d->v[i][0]:0;
_Pragma("GCC unroll 12")for(int m=0;m<12;++m){V s=q[m];if(l=='5')VS(cv + 8*m,s);if(f!='0')s=VA(s,VL(zv + 8*m));if(f=='b')s=VA(s,VL(rv + 8*m));if(l=='3')s=VA(s,VL(ov + 8*m));VS((l=='5'?dv:cv)+ 8*m,s);if(m<8)qs[m>>2]=VA(qs[m>>2],_mm256_castsi256_ps(ABS_(s)));}}
KS[0]=qs[0];KS[1]=qs[1];KX[0]=mx;KX[1]=me;}
#define LEAF(K,X) static ATT((Xk_,noclone,hot,aligned(256),optimize("O2"))) void packed256_##K( float *A,float *B,float *C,const float *next_b,int next_lb,const float *p1xi,const float *Z,const float *R,float *O) {float *a11=A,*a12=A+SAQ,*a21=A+2*SAQ,*a22=A+3*SAQ;float *b12=B+4*PANEL,*b21=B+8*PANEL,*b22=B+12*PANEL;float *c12=C+RT,*c21=C+DN,*c22=c21+RT;for (int k=3;k>=0;--k) {float *p=B+k*PANEL;first_panel(C+CP(k),a11,p,p+4096);p128_store_q(p,p+4096,C+CP(k)+2*PAD_STRIDE,a21+(3-k)*63*128,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63); }sa_s312(a11,a21,a22);for (int k=3;k>=0;--k) {float *t=b12+k*PANEL;first_panel(c22+CP(k),a11,t,E5[k]);p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a11+2*H,POOL.x3+2,63); }for (int k=0;k<4;++k) {packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,E6[k],a21,c21+CP(k),E7[k]);p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:A_str2,32,a21+2*H,POOL.x7+2,63); }for (int k=3;k>=0;--k) p128_u3##K(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:b22,32,A_str2,xi,64 X(DN+RT+CP(k)));sa_tail(a12);for (int k=0;k<4;++k) {float *p=b22+k*PANEL;p128_add##K(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,A_str2,xi,64 X(RT+CP(k))); }for (int k=0;k<4;++k) {float *p=b21+k*PANEL;first_panel_dual(C+CP(k),p,b12+k*PANEL,E4[k],a12);if (#K[1] != '0') two_rows(C+CP(k),Z+CP(k),R+CP(k),O+CP(k),#K[0],#K[1]);p128_add##K(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:a22,32,a12+2*H,POOL.x2+2,63 X(CP(k)+64)); }for (int k=3;k>=0;--k) p128_add##K(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64 X(DN+CP(k))); c_end(p1xi,B,C,Z,R,O,#K[0],#K[1]); }
LEAF(U0,X0)
LEAF(U,X1)
LEAF(5a,X1)
LEAF(3a,X1)
LEAF(2b,X1)
LEAF(5b,X1)
LEAF(3b,X1)
static const UN short SH[8][16]={{131,32,111,31,175,90,192,401,480,315,247,477,380,321,260,439},{80,131,99,45,162,9,384,449,320,313,253,378,497,200,261,430},{94,143,49,191,19,123,284,224,426,383,315,401,320,472,199,494},{91,10,106,138,166,43,311,450,255,203,484,440,256,391,380,328},{30,47,157,99,179,88,365,485,271,316,215,244,404,442,464,320},{31,84,136,96,188,44,427,233,392,370,217,322,288,497,465,259},{26,100,166,86,58,141,318,211,400,371,344,480,233,263,471,444},{144,4,96,74,189,47,388,448,370,425,253,308,262,201,494,320}};
static const UN short*SR;
static float*at(int i){const int p=SR[i]>>5,g=p - 6;return AR.s.b +(g<0?p*PBUF:(6 + 4*g)*PBUF +(g>5?4096 +(g - 6)*384:g>1?(g - 2)*384:0))+ p*(long)SHF + 1024*(SR[i]& 31);}
static float*FL[NB];
static int FN;
AI float*get(void){return FL[--FN];}
AI void put(float*p){if((size_t)(p - AR.s.b)<(size_t)NW*(PBUF + SHF))FL[FN++]=p;}
static float*OA[7],*OB[7],*OP[7];
AI int ia(int i,int j){return((i>>7)*2 +((j>>7)& 1))*SAQ +(i & 126)*H +((j & 64)?0:16)+ 4*(j & 63);}
AI int blk(int i,int j,int nb){return nb==2?(i>>8)*2 +(j>>8):((i>>9)*2 +(j>>9))*4 +((i>>8)& 1)*2 +((j>>8)& 1);}
AI void wr(float*p,V v,const int nt){if(nt)VST(p,v);else VS(p,v);}
#define PFS 2
#undef PFS
#define PFS 1
#define W4(o,r) do{wr(d0 +(o),(r)[0],nt);wr(d1 +(o),(r)[1],nt);wr(d2 +(o),(r)[2],nt);wr(d3 +(o),(r)[3],nt);}while(0)
#define FN2 static ATT((Xk_,noclone,hot,Xj_,optimize("O3")))
#define PF4x(p) do{Qf_ p_=(p);PF1(p_);PF1(p_ + 512);PF1(p_ + 512*1024);PF1(p_ + 512*1024 + 512);}while(0)
#define S4x(p,r) do{V a_=VLU(p),b_=VLU((p)+ 512),c_=VLU((p)+ 512*1024),d_=VLU((p)+ 512*1024 + 512);(r)[0]=a_;(r)[1]=c_;(r)[2]=VD(d_,VD(b_,a_));(r)[3]=d_;}while(0)
#define PUTL(o,x,y) do{V u_,w_;float*const O_[4]={d0,d1,d2,d3};Qa_ for(int z_=0;z_<4;++z_){float*p_=O_[z_]+(o);V x_=(x)[z_],y_=(y)[z_];if(in==1){x_=VD(x_,VL(p_ - PBUF));y_=VD(y_,VL(p_ - PBUF + 8));}VS(p_,x_);VS(p_ + 8,y_);if(in==3){p_ -=2*PBUF;x_=VD(x_,VL(p_));y_=VD(y_,VL(p_ + 8));VS(p_,x_);VS(p_ + 8,y_);}if(z_==1){u_=x_;w_=y_;}if(z_==2 && in>1){u_=Qj_(u_,Qv_(1.3f),x_);w_=Qj_(w_,Qv_(1.3f),y_);q_=Qj_(u_,u_,q_);q_=Qj_(w_,w_,q_);}}}while(0)
#undef PFS
#define PFS 2
#define PV(n) VL(P##n + k)
static float XQ[4][3][H + 8]BUF;
FN2 void pack_a(Qe_ X,float*const*S){
enum{s=1024,q=512*1024,h=512};const V zz=Qd_;
g_s[0][0]=g_s[0][1]=g_s[1][0]=g_s[1][1]=Qd_;
for(int i=0;i<h;i +=2){for(int j=0;j<h;j +=H){V q_=Qd_;
const int in=(i>>8)*2 +(j>>8),dot=in!=2 &&!(i & 128)&&!(j & 128),kd=in==3?2:in;V f_[4]={zz,zz,zz,zz};
Qf_ x=X +(size_t)i*s + j;
const int b=blk(i,j,2),o0=ia(i & 255,(j & 255)+ 64);
Qg_ d0=S[b]+ o0,*restrict d1=S[4 + b]+ o0,*restrict d2=S[8 + b]+ o0,*restrict d3=S[12 + b]+ o0;
for(int c=0;c<64;c +=16){
Qf_ p_=x + c + 2*s;Qb_ for(int z=0;z<2;++z,p_ +=s){PF1(p_);PF1(p_ + h);PF1(p_ + q);PF1(p_ + q + h);PF1(p_ + 64);PF1(p_ + 64 + h);PF1(p_ + 64 + q);PF1(p_ + 64 + q + h);}
Qa_ for(int e=0;e<8;e +=2){V y[4][2];float*const O_[4]={d0,d1,d2,d3};
Qb_ for(int g=0;g<2;++g){Qf_ w=x + c +(e>>2)*8 + g*s +(e & 2?0:64);
V a_=VLU(w),b_=VLU(w + h),c_=VLU(w + q),d_=VLU(w + q + h),v_=VD(VA(c_,d_),a_);
y[0][g]=a_;y[1][g]=b_;y[2][g]=v_;y[3][g]=d_;}
const int k=4*c + e*8;Qa_ for(int z=0;z<4;++z){VS(O_[z]+ k,y[z][0]);VS(O_[z]+ k + 8,y[z][1]);}
if(in==3)Qa_ for(int z=0;z<4;++z){float*v=O_[z]- PBUF + k;Qf_ a=O_[z]- 3*PBUF + k;y[z][0]=VD(VA(VL(v),y[z][0]),VL(a));y[z][1]=VD(VA(VL(v + 8),y[z][1]),VL(a + 8));VS(v,y[z][0]);VS(v + 8,y[z][1]);}
if(in & 1)Qb_ for(int g=0;g<2;++g){const V w=Qj_(y[1][g],Qv_(1.3f),y[2][g]);q_=Qj_(w,w,q_);}
if(dot && e & 2)Qa_ for(int z=0;z<4;++z)f_[z]=sa_dot(y[z][0],y[z][1],f_[z]);
}
}
if(dot)for(int z=0;z<4;++z)sa_finish(XQ[z][kd]+(i & 127),f_[z],zz);
if(in & 1)g_put(0,q_);
}
for(int z=0;z<4;++z){Qf_ w=X +(size_t)((z>>1)*h + i +(z & 1))*s;UN t[8],m=0;_mm256_storeu_si256((__m256i*)t,MAX_(MAX_(ABS_(VLU(w)),ABS_(VLU(w + 264))),MAX_(ABS_(VLU(w + 528)),ABS_(VLU(w + 1016)))));for(int k=0;k<8;++k)m=t[k]>m?t[k]:m;g_r[(z>>1)*h + i +(z & 1)]=m;}
}
Xe_("jmp 1f\n.skip 3560,0xcc\n1:");
}
FN2 void pack_b(Qe_ X,float*const*S){
memset(g_c,0,sizeof g_c);V q_=Qd_;
for(int i=0;i<512;i +=2){
const int ri=i & 255;
Qf_ x=X +(size_t)i*1024;
if(!(i & 30))for(int j=0;j<1024;j +=8)*(__m256i*)(g_c + j)=MAX_(*(__m256i*)(g_c + j),MAX_(ABS_(VLU(x + j)),ABS_(VLU(x + 525*1024 + j))));
for(int bj=0;bj<512;bj +=H){
const int b=blk(i,bj,2),up=ri<H &&(bj & H),in=b;
const int o0=(ri>>7)*8*PANEL +((ri & 63)>>1)*128 +((bj>>7)& 1)*4*PANEL +((i & 64)?0:32);
float*d0=S[b]+ o0,*d1=S[4 + b]+ o0,*d2=S[8 + b]+ o0,*d3=S[12 + b]+ o0;
for(int c=0;c<H;c +=16){
Qf_ p=x + bj + c,*f=p + 4*1024;
PF4x(f);PF4x(f + 1024);
V l[2][4],r[2][4];
Qb_ for(int g=0;g<2;++g){
Qf_ w=p + g*1024;
S4x(w,l[g]);S4x(w + 8,r[g]);
if(up){V e[4];S4x(w - H,e);for(int z=0;z<4;++z)l[g][z]=VD(l[g][z],e[z]);S4x(w - H + 8,e);for(int z=0;z<4;++z)r[g][z]=VD(r[g][z],e[z]);}
}
const int k=(c>>5)*PANEL +((i & 64)?c & 31:(c & 16)*4);
if(i & 64){PUTL(k,l[0],r[0]);PUTL(k + 64,l[1],r[1]);}
else{PUTL(k,l[0],l[1]);PUTL(k + 16,r[0],r[1]);}
}
if(in>1){g_put(1,q_);q_=Qd_;}
}
}
Xe_("jmp 1f\n.skip 2280,0xcc\n1:");
}
FN2 void mid_a(Qg_ a,Qg_ b,Qg_ v,Qe_ d){const V z=Qd_;
for(int r=0;r<H;r +=2){V e0=z,e2=z,e3=z,e4=z;
for(int o=r*H;o<r*H + 2*H;o +=32){V p[4];
Qa_ for(int k=o;k<o + 32;k +=8){
#define INV(u) V u##4 = VL(u + 3*SAQ + k),u##3 = VD(VL(u + k),u##4),u##1 = VA(VL(u + 2*SAQ + k),u##3);
INV(v)INV(a)INV(b)
V s=VA(v1,a1),t=VD(b1,v1),w=VL(d + k),y=VD(w,v1);
VS(a + k,s);VS(b + k,t);VS(v + k,y);
if(k==o + 16){p[0]=s;p[1]=y;p[2]=t;p[3]=w;}
if(k==o + 24){e0=sa_dot(p[0],s,e0);e2=sa_dot(p[1],y,e2);e3=sa_dot(p[2],t,e3);e4=sa_dot(p[3],w,e4);}
#define FWD(j) VS(a + (j-1)*SAQ + k,VA(v##j,a##j));VS(b + (j-1)*SAQ + k,VD(b##j,v##j));VS(v + (j-1)*SAQ + k,VD(VL(d + (j-1)*SAQ + k),v##j));
FWD(3)FWD(4)
#undef INV
}}
sa_twins(POOL.x1[0]+ r,POOL.x1[2]+ r,e0,e2);sa_twins(POOL.x1[3]+ r,POOL.x1[4]+ r,e3,e4);
}
for(int k=0;k<H*H;k +=8){V v2=VL(v + SAQ + k),a2=VL(a + SAQ + k),b2=VL(b + SAQ + k);FWD(2)}
#undef FWD
}
FN2 void mid_b(Qg_ p,Qg_ c,Qg_ t,Qe_ d){
for(int m=0;m<4*PANEL;m +=PANEL)for(int o=m;o<m + H*32;o +=16)Qb_ for(int k=o;k<o + 16;k +=8){
#define INV(u) V u##3 = VL(u + 8*PANEL + k),u##4 = VL(u + 12*PANEL + k),u##0 = VD(u##3,VL(u + 4*PANEL + k)),u##2 = VD(u##4,u##0),u##1 = VD(u##0,VL(u + k));
#define FWD(j) VS(p + (j-1)*4*PANEL + k,VD(t##j,p##j));VS(c + (j-1)*4*PANEL + k,VD(c##j,t##j));VS(t + (j-1)*4*PANEL + k,VD(VL(d + (j-1)*4*PANEL + k),t##j));
INV(t)INV(p)INV(c)FWD(1)FWD(2)FWD(3)FWD(4)
}
}
#define FOR4(i) Qa_ for(int i=0;i<4;++i)
#define SBQ (4*PANEL)
AI void inv_a(Qf_ u,V*x){V f=VL(u + 3*SAQ),t=VD(VL(u),f);x[2]=f;x[1]=t;x[0]=VA(VL(u + 2*SAQ),t);}
AI void inv_b(Qf_ u,V*x){V c=VL(u + 2*SBQ),d=VL(u + 3*SBQ),t=VD(c,VL(u + SBQ));x[2]=d;x[1]=VD(d,t);x[0]=VD(t,VL(u));}
#define DA_(z,f) VL(d +(z)*PBUF +(f)+ k)
#define DB_(z,f) DA_(z,f)
FN2 void top_a(Qg_ a,Qg_ b,Qg_ v,Qg_ d){
static const int O3[3]={0,2*SAQ,3*SAQ};
for(int k=0;k<H*H;k +=8){
#define ONE_(u,x0,x1,x2,x3) V x3=VL(u + 3*PBUF + SAQ + k),x2=VD(x3,VL(u + 2*PBUF + SAQ + k)),x0=VD(VL(u + SAQ + k),x2),x1=VA(VL(u + PBUF + SAQ + k),x2);
#define PUT_(u,i,val) VS(u + i*PBUF + SAQ + k,val)
{ONE_(v,v0,v1,v2,v3){ONE_(a,a0,a1,a2,a3)PUT_(a,0,VA(v0,a0));PUT_(a,1,VA(v1,a1));PUT_(a,2,VA(v2,a2));PUT_(a,3,VA(v3,a3));}
{ONE_(b,a0,a1,a2,a3)PUT_(b,0,VD(a0,v0));PUT_(b,1,VD(a1,v1));PUT_(b,2,VD(a2,v2));PUT_(b,3,VD(a3,v3));}
#define DV_(i,x) PUT_(v,i,VD(DA_(i,SAQ),x));
DV_(0,v0)DV_(1,v1)DV_(2,v2)DV_(3,v3)}
}
const V zz=Qd_;
for(int r=0;r<H;r +=2){V e[3][3];for(int z=0;z<9;++z)e[z/3][z%3]=zz;
for(int o=r*H;o<r*H + 2*H;o +=16){
FOR4(z)Qc_ for(int y=0;y<3;++y){const int f=z*PBUF + O3[y]+ o + 32;Xc_(Xg_(a + f),Xh_);Xc_(Xg_(b + f),Xh_);Xc_(Xg_(v + f),Xh_);Xc_(Xg_(d + f),Xh_);}
Qb_ for(int k=o;k<o + 16;k +=8){V w[4][3];
#define ALL_(u,x) V x[4][3];inv_a(u + 3*PBUF + k,x[3]);inv_a(u + 2*PBUF + k,x[2]);Qc_ for(int i=0;i<3;++i)x[2][i]=VD(x[3][i],x[2][i]);inv_a(u + k,x[0]);Qc_ for(int i=0;i<3;++i)x[0][i]=VD(x[0][i],x[2][i]);inv_a(u + PBUF + k,x[1]);Qc_ for(int i=0;i<3;++i)x[1][i]=VA(x[1][i],x[2][i]);
{ALL_(v,x)FOR4(z)Qc_ for(int i=0;i<3;++i){w[z][i]=x[z][i];VS(v + z*PBUF + O3[i]+ k,VD(DA_(z,O3[i]),x[z][i]));}}
{ALL_(a,x)FOR4(z)Qc_ for(int i=0;i<3;++i)VS(a + z*PBUF + O3[i]+ k,VA(w[z][i],x[z][i]));}
{ALL_(b,x)FOR4(z)Qc_ for(int i=0;i<3;++i)VS(b + z*PBUF + O3[i]+ k,VD(x[z][i],w[z][i]));}
#undef ALL_
}
if(o & 16)Qc_ for(int z=0;z<3;++z){Qf_ a_=a + z*PBUF + o,*b_=b + z*PBUF + o,*v_=v + z*PBUF + o;e[0][z]=sa_dot(VL(a_),VL(a_ + 8),e[0][z]);e[1][z]=sa_dot(VL(b_),VL(b_ + 8),e[1][z]);e[2][z]=sa_dot(VL(v_),VL(v_ + 8),e[2][z]);}
}
for(int z=0;z<3;++z)for(int t=0;t<3;++t)sa_finish(XQ[z][t]+ r,e[z][t],zz);
}
}
FN2 void top_b(Qg_ p,Qg_ c,Qg_ t,Qg_ d){
for(int m=0;m<SBQ;m +=PANEL)for(int o=m;o<m + H*32;o +=16){
FOR4(z)FOR4(y){const int f=z*PBUF + y*SBQ + o + 32;Xc_(Xg_(p + f),Xh_);Xc_(Xg_(c + f),Xh_);Xc_(Xg_(t + f),Xh_);Xc_(Xg_(d + f),Xh_);}
Qb_ for(int k=o;k<o + 16;k +=8){V w[4][4];
#define INV4(u,x) {Qf_ u_=(u);V c_=VL(u_ + 2*SBQ),d_=VL(u_ + 3*SBQ),t_=VD(c_,VL(u_ + SBQ));x[2]=c_;x[3]=d_;x[1]=VD(d_,t_);x[0]=VD(t_,VL(u_));}
#define ALL_(u,x) V x[4][4];INV4(u + 3*PBUF + k,x[3])INV4(u + PBUF + k,x[1])FOR4(i)x[1][i]=VD(x[3][i],x[1][i]);INV4(u + k,x[0])FOR4(i)x[0][i]=VD(x[1][i],x[0][i]);INV4(u + 2*PBUF + k,x[2])FOR4(i)x[2][i]=VA(x[2][i],x[1][i]);
{ALL_(t,x)FOR4(z)FOR4(i){w[z][i]=x[z][i];VS(t + z*PBUF + i*SBQ + k,VD(DB_(z,i*SBQ),x[z][i]));}}
{ALL_(p,x)FOR4(z)FOR4(i)VS(p + z*PBUF + i*SBQ + k,VD(w[z][i],x[z][i]));}
{ALL_(c,x)FOR4(z)FOR4(i)VS(c + z*PBUF + i*SBQ + k,VD(x[z][i],w[z][i]));}
}}
}
AI void out_(Qe_ q,Qe_ r,Qg_ C,const int two){
float w[2][256]BUF;const COR*K=co(q);if(two){const COR*a=co(r);for(int k=0;k<16*96;k +=8)VS(CO[NC].v[0][0]+ k,VA(VL(K->v[0][0]+ k),VL(a->v[0][0]+ k)));K=CO + NC;}
for(int i=0;i<256;i +=2){const int rb=(i>>7)*DN +(i & 127)*32;
for(int s=0;s<8;++s){const int k=rb + CP(s),z=(i>>7)*2 +(s>>2);Qf_ e=K->v[(s & 3)*4][(i & 126?4:8)+ z],*xr=K->v[(i & 127)>>3][z]+(i & 7);const V x0=_mm256_broadcast_ss(xr),x1=_mm256_broadcast_ss(xr + 1);PF0(q + k + 64);PF0(q + k + 80);PF0(q + k + 96);PF0(q + k + 112);if(two){PF0(r + k + 64);PF0(r + k + 80);PF0(r + k + 96);PF0(r + k + 112);}
Qa_ for(int x=0;x<32;x +=8){V a=VL(q + k + x),b=VL(q + k + 32 + x);if(two){a=VA(a,VL(r + k + x));b=VA(b,VL(r + k + 32 + x));}const V h=VL(e + 12*x);a=VA(a,VD(h,x0));b=VA(b,VD(h,x1));VS(w[0]+ s*32 + x,a);VS(w[1]+ s*32 + x,b);}}
for(int g=0;g<2;++g){float*c=C +(size_t)(i + g)*LDC;const int e=(uintptr_t)c & 32?8:0;if(e){VS(c,VL(w[g]));VS(c + 248,VL(w[g]+ 248));}for(int x=e;x<256 - e;x +=8)VST(c + x,VL(w[g]+ x));}
}
}
FN2 void out1(Qf_ q,float*C){out_(q,q,C,0);}
FN2 void out2(Qf_ q,Qf_ r,float*C){out_(q,r,C,1);}
#define LV(K,ia,ib,w,z,nb,q,o) packed256_##K(OA[ia],OB[ib],w,nb,32,POOL.x1[ia],z,R + (q) * PBUF,o);
#define DONE(ia,ib) put(OB[ib]);put(OA[ia]);
#define OUT(b,q) if(O){float*c=O +((q)>>1)*256*LDC +((q)& 1)*256;if(RO)out2(b,RO +(q)*PBUF,c);else out1(b,c);}
#define TW(q) (D?D +(q)*PBUF:get())
#define RUN(F,K2) static ATT((Xk_,noclone,hot,Xj_)) void leaves_##F(float (*xq)[H + 8],float *const *qa,float *const *qb,const float *R,float *D,const float *RO,float *O) {float *t,*p1,*p5,*u2,*u3;OA[5] = OA[0] = qa[0];OA[6] = OA[3] = qa[1];OA[1] = OA[2] = qa[2];OA[4] = qa[3];OB[4] = OB[2] = qb[0];OB[5] = OB[3] = qb[2];OB[1] = OB[0] = qb[1];OB[6] = qb[3];for (int k = 0;k < H;k += 8) {VS(POOL.x1[5] + k,VL(xq[0] + k));VS(POOL.x1[6] + k,VL(xq[1] + k));VS(POOL.x1[1] + k,VL(xq[2] + k)); }p1 = get();LV(U0,5,4,p1,0,OB[5] + 3 * PANEL,0,0) DONE(5,4) t = TW(0);LV(K2,6,5,t,p1,OB[1] + 3 * PANEL,0,0) OUT(t,0) put(t);DONE(6,5) u2 = get();LV(U,1,1,u2,p1,OB[2] + 3 * PANEL,0,0) put(p1);DONE(1,1) mid_a(qa[0],qa[1],qa[2],qa[3]);mid_b(qb[0],qb[2],qb[1],qb[3]);u3 = get();LV(U,2,2,u3,u2,OB[3] + 3 * PANEL,0,0) DONE(2,2) t = TW(2);LV(K2,4,3,t,u3,OB[0] + 3 * PANEL,2,0) OUT(t,2) put(t);DONE(4,3) p5 = get();t = TW(3);LV(5##F,0,0,p5,u3,OB[6] + 3 * PANEL,3,t) OUT(t,3) put(u3);put(t);DONE(0,0) t = TW(1);LV(3##F,3,6,t,u2,NULL,1,p5) OUT(t,1) put(u2);put(p5);put(t);DONE(3,6) }
RUN(a,U)RUN(b,2b)
static float CT[1024*1024]ATT((aligned(2097152)));
static ATT((Xk_,noclone))int child(Qf_ A,Qf_ B,float*C0,int even){
enum{q=512*1024};float*S[16],*T[16],*C=(uintptr_t)C0 & 31u?CT:C0,*X=at(6),*U2=at(7),*U3=X,*P5;
c_bad=0;for(int k=0;k<NW;++k)c_id(k,at(k));for(int k=0;k<4;++k){c_id(NW + k,X + k*PBUF);c_id(NW + 4 + k,U2 + k*PBUF);c_id(NW + 8 + k,at(11)+ k*PBUF);}
for(int k=0;k<16;++k){S[k]=at(8 +(k>>2))+(k & 3)*PBUF;T[k]=at(12 +(k>>2))+(k & 3)*PBUF;}
float**a11=S,**a12=S + 4,**s2=S + 8,**a22=S + 12,**b11=T,**b21=T + 4,**t2=T + 8,**b22=T + 12;P5=a22[0];
pack_a(A,S);pack_b(B,T);if(!even &&!g_before(A,B))return 0;
KX[0]=KX[1]=_mm256_setzero_si256();KS[0]=KS[1]=Qd_;
leaves_a(XQ[0],a11,b11,X,X,0,0);
leaves_b(XQ[1],a12,b21,X,0,0,C);
leaves_b(XQ[2],s2,t2,X,U2,0,0);
top_a(a11[0],a12[0],s2[0],a22[0]);top_b(b11[0],b21[0],t2[0],b22[0]);
leaves_b(XQ[2],s2,b11,U2,U3,0,0);
leaves_b(XQ[3],a22,b21,U3,0,0,C + q);
leaves_a(XQ[0],a11,t2,X,P5,U3,C + q + 512);
leaves_b(XQ[1],a12,b22,U2,0,P5,C + 512);
_mm_sfence();if(C!=C0)__builtin_memcpy(C0,CT,sizeof CT);
return g_after(A,B);
}
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static ATT((Xk_,cold,section(".text.unlikely")))void hspan(uintptr_t lo,uintptr_t hi){
lo&=~0x1fffffUL;hi=(hi+0x1fffffUL)&~0x1fffffUL;
for(;lo<hi;lo+=0x200000UL){madvise((void*)lo,0x200000UL,MADV_HUGEPAGE);madvise((void*)lo,0x200000UL,25);}
}
static ATT((Xk_,cold,section(".text.unlikely")))void habc(const void*A,const void*B,const void*C){
uintptr_t a=(uintptr_t)A,b=(uintptr_t)B,c=(uintptr_t)C,sz=4194304UL;
uintptr_t lo=a<b?a:b,hi=a>b?a:b;lo=lo<c?lo:c;hi=(hi>c?hi:c)+sz;
if(hi-lo<=3*sz+65536)hspan(lo,hi);else{hspan(a,a+sz);hspan(b,b+sz);hspan(c,c+sz);}
}
#endif
static ATT((Xk_,noclone))int kl_outer(Qf_ A,Qf_ B,float*C,int even){
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static int hp_done;
if(__builtin_expect(!hp_done,0)){
int saved=errno;
hp_done=1;
madvise(&AR,sizeof AR,MADV_HUGEPAGE);
madvise(&AR,sizeof AR,23);
madvise(&AR,sizeof AR,25);
habc(A,B,C);
errno=saved;
}
#endif
SR=SH[(uintptr_t)&AR>>21 & 7];FN=0;for(int k=NW - 1;k>=0;--k)FL[FN++]=at(k);
return child(A,B,C,even);
}
#endif
ATT((hot,Xj_))void challenge_gemm(Qf_ A,Qf_ B,float*C,int M,int N,int K){
#if defined(__x86_64__) && defined(__AVX2__)&& defined(__FMA__)
if(__builtin_expect(((M^1024)|(N^1024)|(K^1024))==0,1)){if(__builtin_expect(!kl_outer(A,B,C,0),0))kl_plain(A,B,C,M,N,K);return;}
#endif
kl_plain(A,B,C,M,N,K);
}