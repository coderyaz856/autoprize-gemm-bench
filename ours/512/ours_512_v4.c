/* AutoPrize N = 512 by coderyaz856 (MIT). Built on entry #38717 by saatvik-viniak: arithmetic, layout, order of products and tiles are kept, results are bit-identical on ordinary inputs. New here:
 * a second check, KM and big_sums, sends inputs whose entries lean one way to the FP64 tile: the base entry misses the accuracy limit there, by up to 10 times (the idea of checking the largest sums is kamenlevi's, #31375);
 * where and when lines are fetched ahead, the gaps between work buffers, some loop unrolling and code places were searched again by timing whole products on Zen 3; 10 settings differ;
 * large memory pages are requested for the entry's own work area only;
 * an overflow guard (end of this file) computes a call again in FP64 if any value left FP32's range on the way, so inputs up to FP32's largest values give the right product.
 * Credits of the earlier entries follow, all MIT. */
/* Every other earlier entry credited in the direct source (all MIT): #13562 #14386 #16797 #22567 #23870 #23933 #24440 #24930 #24976 #26112 #26133 #26208 #26395 #27654 #28125 #29169 #29520 #30362 #30364 #30521 #30721 #31744 #33802 #34239 #34323 #34328 #34357 #34571 #34581 #34635 #35262 #35282 #35378 #35399 #37975 */
/* Copyright (c) 2026, #29520), Violet_Turner #34357 and #34581, saatvik-viniak #34635. */
/*! MIT License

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
__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 3392,0xcc\n.text\n.p2align 12\n.skip 3328,0xcc\n");
#include <errno.h>
#include <stddef.h>
#include <string.h>
#include <stdint.h>
#if defined(__x86_64__) ||defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#define Qb_ _Pragma("GCC unroll 2")
#define Qd_ _mm256_setzero_ps()
#define Qe_ const float*restrict
#define Qf_ const float*
#define Qg_ float*restrict
#define Qh_ _mm256_castps256_ps128
#define Qm_ _mm256_load_ps
#define Qn_ _mm256_loadu_ps
#define Qo_ _mm256_store_ps
#define Qr_ _mm256_add_ps
#define Qs_ _mm256_sub_ps
#define Xc_ _mm_prefetch
#define Xd_ __attribute__
#define Xe_ __asm__ __volatile__
#define Xf_ unsigned long
#define Xg_ (const char*)
#define Xi_ _MM_HINT_T1
#define Xj_ aligned(64)
#define Xk_ noinline
#define Xl_ static inline
#endif
static Xd_((Xk_,cold))void cj_n512_v6_fallback(
Qe_ A,Qe_ B,Qg_ C,
int M,int N,int K){
#if defined(__x86_64__) && defined(__AVX2__)&& defined(__FMA__)
if(M==512 && N==512 && K==512){
for(int ii=0;ii<M;ii+=4){
for(int j=0;j<N;j+=8){
__m256d h[4],l[4];
for(int r=0;r<4;r++)h[r]=l[r]=_mm256_setzero_pd();
for(int t=0;t<K;t++){
__m256d a0=_mm256_cvtps_pd(_mm_loadu_ps(B+t*512+j));
__m256d a1=_mm256_cvtps_pd(_mm_loadu_ps(B+t*512+j+4));
for(int r=0;r<4;r++){
__m256d w=_mm256_set1_pd(A[(ii+r)*512+t]);
l[r]=_mm256_fmadd_pd(w,a0,l[r]);
h[r]=_mm256_fmadd_pd(w,a1,h[r]);
}
}
for(int r=0;r<4;r++){
_mm_storeu_ps(C+(ii+r)*512+j,_mm256_cvtpd_ps(l[r]));
_mm_storeu_ps(C+(ii+r)*512+j+4,_mm256_cvtpd_ps(h[r]));
}
}
}
return;
}
#endif
if(M<=0||N<=0)return;
for(int i=0;i<M;i+=4)for(int j=0;j<N;j+=128){
double d[4][128]={{0}};
int h=M-i<4?M-i:4,w=N-j<128?N-j:128;
for(int k=0;k<K;k++)for(int x=0;x<h;x++){
double a=A[(size_t)(i+x)*K+k];
if(a)for(int y=0;y<w;y++)d[x][y]+=a*B[(size_t)k*N+j+y];
}
for(int x=0;x<h;x++)for(int y=0;y<w;y++)C[(size_t)(i+x)*N+j+y]=(float)d[x][y];
}
}
#if defined(__x86_64__) && defined(__AVX2__)&& defined(__FMA__)
#define H 128
#define PAD_STRIDE 32
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
_Static_assert(RT*sizeof(float)==68352,"U3 displacement");
#define PBUF 68368
_Static_assert(2*DN<=PBUF,"C panel guard");
#define BUF Xd_((Xj_))
typedef __m256 V;
enum{Q_P=2,QA0=6,QA1=5,QA2=10,QA3=8,QA4=3,QA5=11,QA6=7,QB0=1,QB1=0,QB2=9,QB3=4,QB4=12,QB5=13};
static union{
struct{
float q[14][PBUF]BUF;
float qpad[240]BUF;
float q14[PBUF]BUF;
float gap_a[208]BUF;
float x31[7][H+16]BUF;
float a_pad[H*H+64-7*(H+16)]BUF;
float xi[H+8]BUF;
float ne_buf[32]BUF;
float ny[H/32][32]BUF;
float x1[7][H+16]BUF;
float x2[H+8]BUF,x4[H+8]BUF,x3u[H+8]BUF,x7[H+8]BUF;
float saved[4][32]BUF;
}s;
char _hp[4194304];
}POOL4M Xd_((aligned(2097152)));
#define POOL (POOL4M.s)
#define xi (POOL4M.s.xi)
#define ne_buf (POOL4M.s.ne_buf)
#define ny (POOL4M.s.ny)
static float Bp[H*32+112]BUF;
_Static_assert(PBUF%16==0,"A panel alignment");
#define PK_ACC(R,O) "vaddps " #O "(%[out]), %%ymm" #R ", %%ymm" #R "\n\t"
#define T5_ROWS(A,Y0,Y1) "vbroadcastss " #A "(%[ap]), %%ymm12\n\t" "vbroadcastss 32+" #A "(%[ap]), %%ymm13\n\t" "vmovaps " Y0 ", %%ymm14\n\t" "vmovaps " Y1 ", %%ymm15\n\t" "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm2\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm3\n\t"
#define T5_STD(A,O) T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])")"vmovaps " #O "(%[ys]), %%ymm8\n\t" "vmovaps 32+" #O "(%[ys]), %%ymm9\n\t" "vsubps %%ymm8, %%ymm14, %%ymm10\n\t" "vsubps %%ymm9, %%ymm15, %%ymm11\n\t" "vmovaps %%ymm10, " #O "(%[ys])\n\t" "vmovaps %%ymm11, 32+" #O "(%[ys])\n\t"
static Xd_((Xk_,hot,Xj_))void first_panel_dual(
float*out,float*panel,float*py,float*bias,Qf_ a){
_Pragma("GCC unroll 1")
for(int h=0;h<32;h+=16){
Qf_ ap=a,*xp=panel+32+4*h,*xs=panel+h;
float*yp=py+32+4*h,*ys=py+h;
uint64_t gc=8;
Xe_(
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
"vfnmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
"vfnmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
"vsubps %%ymm12, %%ymm14, %%ymm12\n\t" "vsubps %%ymm13, %%ymm15, %%ymm13\n\t"
"vfnmadd231ps %%ymm10, %%ymm12, %%ymm6\n\t"
"vfnmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
"vmovaps %%ymm12, 32(%[yp])\n\t" "vmovaps %%ymm13, 96(%[yp])\n\t"
T5_STD(0,0)T5_STD(4,256)
"prefetcht0 1536(%[xp])\n\t""prefetcht0 1600(%[xp])\n\t""prefetcht0 1536(%[yp])\n\t""prefetcht0 1600(%[yp])\n\t""prefetcht0 1536(%[xs])\n\t""prefetcht0 2304(%[xs])\n\t""prefetcht0 1536(%[ys])\n\t""prefetcht0 1792(%[ys])\n\t"
"addq $512, %[xp]\n\t" "addq $512, %[yp]\n\t"
"addq $512, %[xs]\n\t" "addq $512, %[ys]\n\t"
"addq $8, %[ap]\n\t" "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t"
PK_ACC(0,0)PK_ACC(1,32)PK_ACC(2,128)PK_ACC(3,160)
"vmovaps %%ymm4, 0(%[xs])\n\t" "vmovaps %%ymm5, 32(%[xs])\n\t"
"vmovaps %%ymm6, 0(%[bias])\n\t" "vmovaps %%ymm7, 32(%[bias])\n\t"
"vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t"
"vmovaps %%ymm2, 128(%[out])\n\t" "vmovaps %%ymm3, 160(%[out])\n\t"
:[xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
:[out]"r"(out+h),[bias]"r"(bias+h)
:"ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
__asm__ volatile("jmp 1f\n\t.skip 880,0xcc\n1:");
}
#undef T5_ROWS
#undef T5_STD
#define PK_SEC(O,X,D,R) PK_RAW1(O,X,D,R)PK_ST(O,X,D,R)
#define PK_RAW1(O,X,D,R) "vmovups " #O "(%[" #X "],%[step]), %%ymm" #R "\n\t"
#define PK_RAW(O,X,D,R) "vmovups " #O "(%[" #X "]), %%ymm" #R "\n\t"
#define PK_ST(O,X,D,R) "vmovaps %%ymm" #R ", " #D "(%[d])\n\t"
#define PK_COPY(O,X,D,R) PK_RAW(O,X,D,R)PK_ST(O,X,D,R)
#define PK_NOTHING(D,R)
#define PK_PANEL(O,X,D,R) "vmovaps " #D "(%[d]), %%ymm" #R "\n\t"
#define PK_RAW_STEP "leaq (%[xp],%[step],2), %[xp]\n\t" "leaq (%[xs],%[step],2), %[xs]\n\t"
#define PK_FIRST(NAME,LD,ODD,POST,YSTEP,YETA,AC) static Xd_((Xk_,hot,Xj_,unused))void NAME(float*out,Qf_ src,int ld,Qf_ ap,float*dst,float*bias,float*ydst,float*ybias){Qf_ xp=src,*xs=src+64*ld;float*d=dst+32,*y=ydst?ydst+32:NULL;Xf_ gc=8;Xe_("vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" "vxorps %%xmm8, %%xmm8, %%xmm8\n\t" "vxorps %%xmm9, %%xmm9, %%xmm9\n\t" "vxorps %%xmm10, %%xmm10, %%xmm10\n\t" "vxorps %%xmm11, %%xmm11, %%xmm11\n\t" ".p2align 5\n\t" "1:\n\t" "vbroadcastss 64(%[ap]), %%ymm12\n\t" "vbroadcastss 96(%[ap]), %%ymm13\n\t" LD(0,xp,0,14)LD(32,xp,64,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" POST(0,14)"vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" POST(64,15)LD(64,xp,256,14)LD(96,xp,320,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" POST(256,14)"vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" POST(320,15)"vbroadcastss 0(%[ap]), %%ymm12\n\t" "vbroadcastss 32(%[ap]), %%ymm13\n\t" LD(0,xs,-128,14)LD(32,xs,-96,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" POST(-128,14)"vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" POST(-96,15)LD(64,xs,-64,14)LD(96,xs,-32,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" POST(-64,14)"vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" POST(-32,15)"vbroadcastss 68(%[ap]), %%ymm12\n\t" "vbroadcastss 100(%[ap]), %%ymm13\n\t" ODD(0,xp,32,14)ODD(32,xp,96,15)"vfnmadd231ps 0(%[d]), %%ymm14, %%ymm8\n\t" "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" POST(32,14)"vfnmadd231ps 64(%[d]), %%ymm15, %%ymm9\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" POST(96,15)ODD(64,xp,288,14)ODD(96,xp,352,15)"vfnmadd231ps 256(%[d]), %%ymm14, %%ymm10\n\t" "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" POST(288,14)"vfnmadd231ps 320(%[d]), %%ymm15, %%ymm11\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" POST(352,15)"vbroadcastss 4(%[ap]), %%ymm12\n\t" "vbroadcastss 36(%[ap]), %%ymm13\n\t" ODD(0,xs,128,14)ODD(32,xs,160,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" POST(128,14)"vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" POST(160,15)ODD(64,xs,192,14)ODD(96,xs,224,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" POST(192,14)"vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" POST(224,15)"addq $512, %[d]\n\t" YSTEP "addq $8, %[ap]\n\t" "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t" "vmovaps %%ymm8, 0(%[bias])\n\t" "vmovaps %%ymm9, 32(%[bias])\n\t" "vmovaps %%ymm10, 64(%[bias])\n\t" "vmovaps %%ymm11, 96(%[bias])\n\t" AC(0,0)"vmovaps %%ymm0, 0(%[out])\n\t" AC(1,32)"vmovaps %%ymm1, 32(%[out])\n\t" AC(2,64)"vmovaps %%ymm2, 64(%[out])\n\t" AC(3,96)"vmovaps %%ymm3, 96(%[out])\n\t" AC(4,128)"vmovaps %%ymm4, 128(%[out])\n\t" AC(5,160)"vmovaps %%ymm5, 160(%[out])\n\t" AC(6,192)"vmovaps %%ymm6, 192(%[out])\n\t" AC(7,224)"vmovaps %%ymm7, 224(%[out])\n\t" YETA:[xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc):[out]"r"(out),[bias]"r"(bias),[ybias]"r"(ybias),[step]"r"((ptrdiff_t)ld*4):"ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");}
PK_FIRST(first_copy,PK_COPY,PK_SEC,PK_NOTHING,PK_RAW_STEP,"",PK_NOTHING)
PK_FIRST(first_panel,PK_PANEL,PK_PANEL,PK_NOTHING,"","",PK_NOTHING)
#undef PK_FIRST
#define D16_FMA(B,C,D) "vfmadd231ps %%ymm" #B ", %%ymm12, %%ymm" #C "\n\t" "vfmadd231ps %%ymm" #B ", %%ymm13, %%ymm" #D "\n\t"
#define D16_PACK(O,B,T) "vmovaps %%ymm" #B ", " #O "(%[d])\n\t" "vsubps " #O "(%[y]), %%ymm" #B ", %%ymm" #T "\n\t" "vmovaps %%ymm" #T ", " #O "(%[y])\n\t"
#define D16_STD(O,B,T) "vmovaps %%ymm" #B ", " #O "(%[d],%[off])\n\t" "vsubps " #O "(%[y],%[off]), %%ymm" #B ", %%ymm" #T "\n\t" "vmovaps %%ymm" #T ", " #O "(%[y],%[off])\n\t"
#define D16_BCAST(O) "vbroadcastss " #O "(%[ap]), %%ymm12\n\t" "vbroadcastss 32+" #O "(%[ap]), %%ymm13\n\t"
#define D16_HALF(COL,S) do{Qf_ xp=src+(COL),*xs=xp+64*ld,*ap=a;float*d=Bp+32+4*(COL),*y=ydst+32+4*(COL);uint64_t gc=8;Xe_("vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" ".p2align 5\n\t1:\n\t" D16_BCAST(64)PK_RAW(0,xp,0,8)PK_RAW(32,xp,64,9)D16_FMA(8,0,2)D16_FMA(9,1,3)D16_PACK(0,8,10)D16_PACK(64,9,11)D16_BCAST(0)PK_RAW(0,xs,0,14)PK_RAW(32,xs,0,15)D16_FMA(14,0,2)D16_FMA(15,1,3)D16_STD(0,14,14)D16_STD(32,15,15)D16_BCAST(68)PK_RAW1(0,xp,0,14)PK_RAW1(32,xp,0,15)"vfnmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" "vfnmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t" D16_FMA(14,0,2)D16_FMA(15,1,3)D16_PACK(32,14,14)D16_PACK(96,15,15)"vfnmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t" "vfnmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" D16_BCAST(4)PK_RAW1(0,xs,0,14)PK_RAW1(32,xs,0,15)D16_FMA(14,0,2)D16_FMA(15,1,3)D16_STD(256,14,14)D16_STD(288,15,15)"addq $512, %[d]\n\t" "addq $512, %[y]\n\t" "leaq (%[xp],%[step],2), %[xp]\n\t" "leaq (%[xs],%[step],2), %[xs]\n\t" "addq $8, %[ap]\n\t" "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t" PK_ACC(0,0)PK_ACC(1,32)PK_ACC(2,128)PK_ACC(3,160)"vmovaps %%ymm4, 0(%[bias])\n\t" "vmovaps %%ymm5, 32(%[bias])\n\t" "vmovaps %%ymm6, 0(%[ybias])\n\t" "vmovaps %%ymm7, 32(%[ybias])\n\t" "vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t" "vmovaps %%ymm2, 128(%[out])\n\t" "vmovaps %%ymm3, 160(%[out])\n\t":[xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc):[off]"r"((ptrdiff_t)(S)),[out]"r"(out+(COL)),[bias]"r"(ne_buf+(COL)),[ybias]"r"(ybias+(COL)),[step]"r"((ptrdiff_t)ld*4):"ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");}while(0)
static Xd_((Xk_,hot,Xj_,unused))void first_dual(float*out,Qf_ src,int ld,
Qf_ a,float*ydst,float*ybias){
_Pragma("GCC unroll 1")
for(int col=0;col<32;col+=16)
D16_HALF(col,-128-12*col);
}
#define L(d,o) "vmovaps " #o "(%rdi),%ymm" #d "\n"
#define N(d,o) "vmovaps " #o "(%rsi),%ymm" #d "\n"
#define G(d,o) "vmovaps " #o "(%r10),%ymm" #d "\n"
#define K(d,o) "vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define X(d,o) "vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define A(d,a,b) "vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define U(d,a,b) "vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define F(d,a,b) "vfmadd231ps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define M(d,a,b) "vmulps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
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
#define Nb(d,o) "{vex3} {disp32} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Nd(d,o) "{disp32} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define P3(d,o) "{vex3} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Pb(d,o) "{vex3} {disp32} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Pd(d,o) "{disp32} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define S3(d,o) "{vex3} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Td(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%r10)\n"
#define U3(d,a,b) "{vex3} vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Xd(d,o) "{disp32} vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define O(d) "vxorps %xmm" #d ",%xmm" #d ",%xmm" #d "\n"
#define Gs(V,W,Y) L(4,V-192)L(5,V-160)A(6,5,3)A3(7,2,4)F(8,6,7)A(5,0,5)A(4,1,4)Lb(6,V-128)L(7,V-96)F(12,5,4)A3(4,6,2)A(5,3,7)F(9,5,4)Kd(5,W+0)K(4,W+32)A3(6,1,6)A3(7,7,0)F(13,6,7)L3(6,V-256)F(10,5,6)F(14,6,4)L(7,V-224)F(11,5,7)F(15,7,4)L(6,V-320)L(7,V-288)F(12,4,6)F(8,5,6)F(9,5,7)F(13,4,7)L3(7,V+64)L(6,V+96)A3(5,1,7)A3(4,7,2)A(7,3,6)A(6,0,6)F(14,6,5)L(5,V+128)A(1,1,5)L3(6,V+160)A3(0,0,6)A(3,3,6)Kd(6,W+4)A3(2,2,5)Ld(5,V-32)F(10,7,4)F(15,1,0)F(11,3,2)L(3,V+32)L3(1,V-64)K(4,W+36)K(0,Y+96)F(8,1,6)F(12,4,1)F(9,5,6)F(13,4,5)L(7,V+0)F(10,7,6)K(1,Y+100)K(2,Y+68)F(14,4,7)F(15,4,3)F(11,6,3)Kd(3,Y+64)
#define Ga(V,W,Y) L(4,V-192)L3(5,V-160)A3(6,1,4)A3(7,5,3)A(5,0,5)A3(4,2,4)F(12,4,5)Ld(4,V-128)L3(5,V-96)F(8,7,6)A3(6,3,5)A(7,4,1)F(9,6,7)K(6,W+0)K(7,W+32)A(5,0,5)A(4,2,4)F(13,4,5)L(5,V-256)F(14,5,7)F(10,6,5)L3(4,V-224)F(15,4,7)F(11,4,6)L3(5,V-320)L(4,V-288)F(8,5,6)F(12,5,7)F(13,4,7)F(9,4,6)Ld(7,V+96)A(4,0,7)A(5,7,3)Lb(6,V+64)A(7,1,6)A3(6,2,6)F(10,5,7)L(5,V+160)L(7,V+128)A3(3,3,5)A3(5,0,5)A(1,1,7)K(0,Y+96)F(14,6,4)A3(2,7,2)L3(4,V-64)F(15,5,2)F(11,1,3)Lb(2,V-32)K(3,W+4)K(5,W+36)K(1,Y+68)L(6,V+0)F(9,3,2)F(8,3,4)F(12,4,5)F(13,5,2)K(2,Y+100)F(10,3,6)F(14,5,6)L(4,V+32)F(15,4,5)F(11,4,3)K(3,Y+64)
#define Gz(V,W,Y) L3(4,V-192)L(5,V-160)A(6,1,4)A3(7,5,0)A3(5,3,5)A(4,2,4)F(12,6,7)Lb(6,V-128)Lb(7,V-96)F(8,5,4)A(4,2,6)A3(5,7,3)F(9,5,4)K(5,W+0)K(4,W+32)A(6,1,6)A(7,0,7)F(13,7,6)L(6,V-256)F(14,6,4)F(10,6,5)L(7,V-224)F(15,4,7)F(11,5,7)L(6,V-320)L(7,V-288)F(8,6,5)F(12,6,4)F(13,4,7)F(9,7,5)Ld(5,V+64)L(4,V+96)A3(6,1,5)A(7,3,4)A3(4,4,0)A(5,2,5)F(14,4,6)L(4,V+128)L3(6,V+160)F(10,5,7)A(2,4,2)A(3,6,3)Lb(5,V-64)A(1,1,4)A3(4,0,6)K(0,Y+96)F(11,3,2)F(15,1,4)L(2,V-32)Ld(3,V+0)K(1,Y+100)K(4,W+36)Kd(6,W+4)F(9,6,2)F(8,6,5)F(12,5,4)F(13,4,2)L(5,V+32)K(2,Y+68)F(15,4,5)F(14,4,3)F(10,6,3)F(11,5,6)K(3,Y+64)
#define ZA(d,z) "vaddps " #z "(%r11),%ymm" #d ",%ymm" #d "\n"
#define ZB(d,z) "vaddps " XZ2 "+" #z "(%r11),%ymm" #d ",%ymm" #d "\n"
#define NT(d,o) "vmovntps %ymm" #d "," #o "(%rbx)\n"
#define FS0(x,d,a,r,z,o) x "vmovaps %ymm" #d "," #a #r "\n"
#define FS1(x,d,a,r,z,o) ZA(d,z)"vmovaps %ymm" #d "," #a #r "\n"
#define FS2(x,d,a,r,z,o) "vmovaps %ymm" #d "," #a #r "\n" ZA(d,z)NT(d,o)
#define FS3(x,d,a,r,z,o) ZA(d,z)ZB(d,z)NT(d,o)
#define FS4(x,d,a,r,z,o) ZA(d,z)NT(d,o)
#define UP(d,o) "vmovups %ymm" #d "," #o "(%rbx)\n"
#define FS5(x,d,a,r,z,o) "vmovaps %ymm" #d "," #a #r "\n" ZA(d,z)UP(d,o)
#define FS6(x,d,a,r,z,o) ZA(d,z)ZB(d,z)UP(d,o)
#define FS7(x,d,a,r,z,o) ZA(d,z)UP(d,o)
#define INU INZ "prefetchw (%rbx)\nprefetchw 64(%rbx)\nprefetchw 127(%rbx)\n\nprefetchw 2112(%rbx)\nprefetchw 2175(%rbx)\n"
#define PRZ "mov 8(%rsp),%r11\npush %rbx\nmov 24(%rsp),%rbx\n"
#define INZ "add $256,%r11\nadd $4096,%rbx\n"
#define POZ "pop %rbx\n"
#define XZ2 "-273472"
#define P128ADD(NM,PRE,FL,FS,INC,POP) ".p2align 7\n" NM ":\n" PRE "add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill " FL ",1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,68)K(2,100)K(3,64)"2:\n" Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 10,1,0x90\n3:\n" L3(4,1344)L(5,1376)A(6,3,5)A(7,5,0)A3(5,4,2)A3(4,1,4)F(8,4,6)L(4,1408)L3(6,1440)F(12,5,7)A(5,2,4)A3(7,0,6)A(6,3,6)"prefetchw 384(%rdx)\n"A3(4,4,1)F(9,4,6)F(13,7,5)L(5,1312)Kd(4,24)L(7,1280)Pb(8,0)Kd(6,56)F(10,7,4)F(11,4,5)F(15,5,6)L(5,1248)F(14,6,7)L3(7,1216)F(12,7,6)F(8,4,7)L(7,1632)F(9,5,4)A(4,3,7)F(13,6,5)L3(5,1600)"prefetcht0 448(%rdx)\n"A(6,1,5)F(10,6,4)L(4,1664)A(6,2,4)A(2,2,5)"prefetcht0 256(%rdx)\n"A3(5,1,4)L(1,1696)A3(4,0,7)A3(7,3,1)F(14,2,4)P3(12,128)L3(3,1504)L(2,1472)A(4,0,1)Kd(0,28)K(1,60)F(8,2,0)P(13,160)P(14,192)F(12,1,2)L3(2,1568)F(15,4,6)L(4,1536)F(11,0,2)P(10,64)Pb(9,32)F(9,0,3)F(13,1,3)Nb(6,32)FS("{disp32} ",8,0,(%rdx),0,0)FS("",12,128,(%rdx),128,2048)N(3,0)F(10,0,4)FS("{vex3} {disp32} ",9,32,(%rdx),32,32)Nd(0,64)F(11,5,7)F(14,1,4)Xd(5,8)FS("{disp32} ",10,64,(%rdx),64,64)"prefetchw 320(%rdx)\n"U(9,6,5)F(15,1,2)U(8,3,5)X(7,12)U(12,3,7)FS("",13,160,(%rdx),160,2080)FS("",14,192,(%rdx),192,2112)U3(10,0,5)P3(11,96)U3(14,0,7)N(4,96)U3(13,6,7)P(15,224)FS("",15,224,(%rdx),224,2144)U(15,4,7)FS("{disp32} ",11,96,(%rdx),96,96)U(11,4,5)"add $-14336,%rdi\n""add $8,%r8\n""add $256,%rdx\n"INC "add $128,%rcx\n" "decl %r9d\njne 1b\n" POP "ret\n"
#define P128U3(NM,PRE,FL,FS,INC,POP) ".p2align 7\n" NM ":\n" PRE "add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)"lea 136704(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill " FL ",1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)K(3,64)"2:\n" Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 1,1,0x90\n3:\n" "prefetchw 68672(%rdx)\n"L3(4,1344)A3(5,1,4)A(4,2,4)L3(6,1376)A3(7,0,6)A3(6,3,6)F(12,7,5)F(8,4,6)L3(5,1440)L(7,1408)A(4,2,7)A(6,1,7)A3(7,0,5)A(5,3,5)F(9,4,5)L(4,1216)K(5,24)F(13,6,7)K(6,56)L(7,1280)F(10,5,7)F(14,7,6)F(12,4,6)F(8,4,5)L3(4,1248)F(13,4,6)L3(7,1312)"prefetcht0 68672(%r10)\n"F(11,5,7)F(15,6,7)F(9,5,4)L3(5,1632)A3(7,3,5)L(4,1600)A3(6,2,4)F(10,6,7)A3(6,4,1)L(7,1696)A3(4,3,7)A3(3,0,7)K(7,28)A(0,0,5)K(5,60)F(14,0,6)"prefetchw 68608(%r10)\n"L3(0,1664)A(6,2,0)L3(2,1536)F(14,5,2)F(11,4,6)L3(6,1472)A3(4,1,0)F(8,6,7)L3(1,1504)L(0,1568)Pd(8,0)F(12,6,5)F(9,7,1)F(15,3,4)F(15,0,5)F(13,5,1)G(4,68512)G(3,68352)P(12,128)G(6,68384)A(1,3,8)"prefetcht0 68800(%r10)\n" G(5,68480)F(10,2,7)Pb(9,32)Q(8,0)A(2,3,8)FS("",2,68352,(%r10),0,0)"prefetcht0 68736(%r10)\n"A(2,9,6)Q(9,32)A(3,5,12)Q(12,128)A(6,6,9)T(9,32)Td(8,0)P(13,160)FS("",6,68384,(%r10),32,32)"prefetchw 68608(%rdx)\n"P(10,64)S(1,68352)A(5,5,12)S3(3,68480)A(6,4,13)Q(13,160)F(11,0,7)"prefetchw 64(%rdx)\n"P(11,96)P3(15,224)G(3,68416)A(0,3,10)FS("",5,68480,(%r10),128,2048)S(0,68416)A3(1,13,4)G(7,68448)T(12,128)A3(4,11,7)Q(10,64)S(4,68448)G(5,68544)"prefetcht0 576(%r10)\n"A3(4,10,3)Nb(0,32)Q(11,96)A(3,7,11)T(13,160)FS("",3,68448,(%r10),96,96)S(6,68512)FS("",1,68512,(%r10),160,2080)P3(14,192)G(3,68576)A3(6,15,3)Xd(7,12)FS("",4,68416,(%r10),64,64)Q(15,224)A3(4,14,5)X(1,8)"prefetcht0 320(%r10)\n"S3(2,68384)T(15,224)S3(6,68576)Nb(2,0)Td(11,96)U(12,2,7)Q(14,192)U(8,2,1)A(6,5,14)Nd(5,96)U3(9,0,1)S3(4,68544)T(10,64)U(13,0,7)U(11,5,1)A(2,3,15)T(14,192)U3(15,5,7)Nd(4,64)U3(14,4,7)U(10,4,1)FS("",2,68576,(%r10),224,2144)"add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n"FS("",6,68544,(%r10),192,2112)"add $-14336,%rdi\n""add $256,%r10\n"INC "decl %r9d\njne 1b\n" POP "ret\n"
__asm__(".text\n"
".p2align 7\np128_d150d_store:\n"
"add $320,%rdi\n"O(8)O(12)O(9)O(13)O(10)O(14)O(11)O(15)".byte 0xe9\n.long 1f-.-4\n.fill 46,1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)"4:\n"Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 5,1,0x90\n3:\n"
L(4,1344)L(5,1376)A3(6,3,5)A(7,4,2)F(8,7,6)A(5,0,5)A(4,1,4)L3(7,1440)Lb(6,1408)F(12,4,5)A3(4,2,6)A(5,3,7)F(9,4,5)A(7,0,7)Kd(4,24)K(5,56)A(6,1,6)F(13,6,7)L3(6,1280)
F(10,4,6)F(14,5,6)L(6,1312)F(11,4,6)F(15,5,6)L3(6,1216)L3(7,1248)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,1600)L(5,1632)A(6,1,4)A(4,2,4)A(7,3,5)A3(5,5,0)F(14,6,5)L(5,1664)
A3(1,1,5)L3(6,1696)A(0,6,0)A3(3,3,6)Kd(6,28)A3(2,5,2)Ld(5,1504)F(10,4,7)F(15,1,0)F(11,3,2)K(4,60)L(1,1472)L3(3,1568)K(0,224)F(8,6,1)F(12,4,1)L(7,1536)K(2,196)F(13,4,5)
F(9,6,5)F(10,6,7)K(1,228)F(15,4,3)F(11,6,3)Kd(3,192)F(14,4,7)L(4,-14528)L(5,-14496)"add $-14336,%rdi\n"A3(7,2,4)A3(6,3,5)S(8,0)A(5,5,0)M(8,7,6)A(4,1,4)"add $128,%rcx\n"
Lb(6,-128)L(7,-96)S(12,128)"add $256,%rdx\n"M(12,4,5)"movl $8,%eax\n"A(4,6,2)S3(9,-224)A(5,3,7)M(9,4,5)Kd(4,0)K(5,32)A3(6,1,6)A(7,0,7)S(13,-96)M(13,6,7)L(6,-256)
S3(14,-64)S(10,-192)M(10,4,6)M(14,5,6)L3(7,-288)L(6,-224)S3(11,-160)M(11,4,6)S(15,-32)M(15,5,6)L3(6,-320)F(8,4,6)F(12,5,6)F(13,5,7)F(9,7,4)L(5,96)L3(4,64)A(7,3,5)A(6,1,4)
A3(4,2,4)A(5,0,5)F(14,6,5)L(5,128)L(6,160)A(2,2,5)A(1,1,5)A3(0,0,6)A3(3,3,6)Kd(6,4)Ld(5,-32)F(10,7,4)F(11,2,3)F(15,1,0)L3(3,32)L(1,-64)K(4,36)K(0,104)F(8,6,1)F(12,4,1)
L(7,0)F(9,5,6)F(13,5,4)F(11,6,3)F(15,4,3)F(14,4,7)F(10,6,7)K(1,108)K(2,76)Kd(3,72)
"decl %r9d\njne 4b\nret\n"
P128ADD("p128_d150d_add","","122",FS0,"","")P128U3("p128_d150d_u3","","12",FS0,"","")
P128ADD("p128_d150d_add1",PRZ,"111",FS1,INZ,POZ)P128U3("p128_d150d_u31",PRZ,"1",FS1,INZ,POZ)
P128ADD("p128_d150d_add2",PRZ,"111",FS2,INZ,POZ)P128U3("p128_d150d_u32",PRZ,"1",FS2,INZ,POZ)
P128ADD("p128_d150d_add3",PRZ,"111",FS3,INZ,POZ)P128U3("p128_d150d_u33",PRZ,"1",FS3,INZ,POZ)
P128ADD("p128_d150d_add4",PRZ,"111",FS4,INZ,POZ)P128U3("p128_d150d_u34",PRZ,"1",FS4,INZ,POZ)
P128ADD("p128_d150d_add5",PRZ,"111",FS5,INU,POZ)P128U3("p128_d150d_u35",PRZ,"1",FS5,INU,POZ)
P128ADD("p128_d150d_add6",PRZ,"111",FS6,INU,POZ)P128U3("p128_d150d_u36",PRZ,"1",FS6,INU,POZ)
P128ADD("p128_d150d_add7",PRZ,"111",FS7,INU,POZ)P128U3("p128_d150d_u37",PRZ,"1",FS7,INU,POZ)
);
#undef L
#undef N
#undef G
#undef K
#undef X
#undef A
#undef U
#undef F
#undef P
#undef M
#undef Q
#undef S
#undef T
#undef R
#undef Gs
#undef O
#undef Ga
#undef Gz
#undef A3
#undef Kd
#undef L3
#undef Lb
#undef Ld
#undef Nb
#undef Nd
#undef P3
#undef Pb
#undef Pd
#undef S3
#undef Td
#undef U3
#undef Xd
void p128_d150d_storea(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic)__asm__("p128_d150d_store");
void p128_d150d_adda(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic)__asm__("p128_d150d_add");
void p128_d150d_u3a(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic)__asm__("p128_d150d_u3");
void p128_d150d_add1(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic,Qf_ Z,float*O);
void p128_d150d_u31(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic,Qf_ Z,float*O);
void p128_d150d_add2(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic,Qf_ Z,float*O);
void p128_d150d_u32(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic,Qf_ Z,float*O);
void p128_d150d_add3(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic,Qf_ Z,float*O);
void p128_d150d_u33(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic,Qf_ Z,float*O);
void p128_d150d_add4(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic,Qf_ Z,float*O);
void p128_d150d_u34(Qf_ B,Qf_ ne,float*C,Qf_ a,Qf_ x,Xf_ ic,Qf_ Z,float*O);
#define TILE(F) void F(Qf_ ,Qf_ ,float*,Qf_ ,Qf_ ,Xf_,Qf_ ,float*);
TILE(p128_d150d_add5)TILE(p128_d150d_u35)TILE(p128_d150d_add6)TILE(p128_d150d_u36)TILE(p128_d150d_add7)TILE(p128_d150d_u37)
#define p128_d150d_store(B,N,C,NX,LD,A,X,I) p128_d150d_storea(B,N,C,A,X,I)
#define p128_d150d_add(B,N,C,NX,LD,A,X,I) p128_d150d_adda(B,N,C,A,X,I)
#define SAQ (H*H + 176)
_Static_assert(SAQ%16==0,"A quadrant alignment");
_Static_assert(3*SAQ + H*H + 32<=PBUF,"packed panel guard");
_Static_assert(sizeof POOL<=sizeof POOL4M._hp,"hugepage storage");
Xl_ void sa_finish(float*dst,V a,V b){
V t=Qr_(a,b);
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
return _mm256_fmadd_ps(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
static Xd_((Xk_,hot,Xj_,optimize("O2")))void sa_s23(
Qg_ a,Qg_ b,Qe_ c){
for(int r=0;r<H;r +=2){
V z=Qd_,p=z,d=z,t=z;
_Pragma("GCC unroll 1")
for(int i=r*H;i<(r+2)*H;i +=32){
V x0=Qm_(c+i),x1=Qm_(c+i+8),x2=Qm_(c+i+16),x3=Qm_(c+i+24);
V s0=Qs_(Qm_(b+i),Qm_(a+i)),s1=Qs_(Qm_(b+i+8),Qm_(a+i+8));
V s2=Qs_(Qm_(b+i+16),Qm_(a+i+16)),s3=Qs_(Qm_(b+i+24),Qm_(a+i+24));
t=sa_dot(x2,x3,t);d=sa_dot(s2,s3,d);
Qo_(a+i,s0);Qo_(a+i+8,s1);Qo_(a+i+16,s2);Qo_(a+i+24,s3);
x0=Qs_(x0,s0);x1=Qs_(x1,s1);x2=Qs_(x2,s2);x3=Qs_(x3,s3);
Qo_(b+i,x0);Qo_(b+i+8,x1);Qo_(b+i+16,x2);Qo_(b+i+24,x3);
p=sa_dot(x2,x3,p);
}
sa_twins(xi+r,POOL.x4+r,d,t);sa_finish(POOL.x7+r,p,z);
}
}
static Xd_((Xk_,hot,Xj_,optimize("O2")))void sa_tail(Qe_ a12,Qg_ as){
for(int r=0;r<H;r+=2){
V p[2]={0},q[2]={0};
_Pragma("GCC unroll 4")
for(int j=r*H;j<(r+2)*H;j+=64){
#define SA_TAIL_BLK(OFF,B) {int i=j+(OFF);V u=Qm_(a12+i+16),v=Qm_(a12+i+24);V f=u-Qm_(as+i+16),g=v-Qm_(as+i+24);Qo_(as+i+16,f);Qo_(as+i+24,g);p[B]=sa_dot(u,v,p[B]);q[B]=sa_dot(f,g,q[B]);for(int h=i;h<i+16;h+=8)Qo_(as+h,Qm_(a12+h)-Qm_(as+h));}
SA_TAIL_BLK(0,0)
SA_TAIL_BLK(32,1)
#undef SA_TAIL_BLK
}
sa_twins(POOL.x2+r,xi+r,(p[0]+p[1]),(q[0]+q[1]));
}
__asm__ volatile("jmp 1f\n\t.skip 3328,0xcc\n1:");
}
Xl_ int sa_base(int i,int h){
return((i>>7)*2+(h>>7))*SAQ+(i&126)*H+(i&1)*8+((h&64)?0:16);
}
Xl_ Xd_((always_inline))void put_sa(float(*S)[PBUF],int o,V a,V b,V c,V d){
V u=c+d,v=u-a;
Qo_(S[QA0]+o,u);
Qo_(S[QA1]+o,v);
Qo_(S[QA2]+o,a-c);
Qo_(S[QA3]+o,(b-v)*0.5f);
Qo_(S[QA4]+o,d);
Qo_(S[QA5]+o,a);
Qo_(S[QA6]+o,b);
}
static float or_top[8]BUF;
#define OR4(P,Q,R,T) top=_mm256_or_ps(top,_mm256_or_ps(_mm256_or_ps(P,Q),_mm256_or_ps(R,T)))
static unsigned or_lane(void){unsigned u[8],m=0;memcpy(u,or_top,32);for(int i=0;i<8;++i)m|=u[i];return m&0x7fffffffu;}
static unsigned some_top(Qf_ X){unsigned m=0;
for(int i=0;i<64;++i){unsigned u;memcpy(&u,X+(i>>3)*32808+(i&7),4);u&=0x7fffffffu;m=u>m?u:m;}return m;}
static Xd_((Xk_,cold))unsigned exact_top(Qf_ X){
__m256i v[4];
__m256i mask=_mm256_set1_epi32(0x7fffffff);
for(int j=0;j<4;j++)v[j]=_mm256_setzero_si256();
for(int i=0;i<512*512;i+=32){
for(int j=0;j<4;j++)
v[j]=_mm256_max_epu32(v[j],_mm256_and_si256(mask,_mm256_loadu_si256((const __m256i*)(X+i+8*j))));
}
v[0]=_mm256_max_epu32(_mm256_max_epu32(v[0],v[1]),_mm256_max_epu32(v[2],v[3]));
__m128i h=_mm_max_epu32(_mm256_castsi256_si128(v[0]),_mm256_extracti128_si256(v[0],1));
h=_mm_max_epu32(h,_mm_shuffle_epi32(h,78));
h=_mm_max_epu32(h,_mm_shuffle_epi32(h,177));
return(unsigned)_mm_cvtsi128_si32(h);
}
static float g_ab;
static int near_top(Qf_ A,Qf_ B,unsigned a,unsigned b){
const unsigned a0=some_top(A),b0=some_top(B);const int far=5<<21;{float x,y;memcpy(&x,&a0,4);memcpy(&y,&b0,4);g_ab=x*y;}
if(__builtin_expect((a|b)<0x7f800000u && a0>=1u<<23 && b0>=1u<<23 &&(int)(a-b0)<=far &&(int)(b-a0)<=far,1))return 1;
a=exact_top(A);b=exact_top(B);{float x,y;memcpy(&x,&a,4);memcpy(&y,&b,4);g_ab=x*y;}
return a>=1u<<23 && b>=1u<<23 && a<0x7f800000u && b<0x7f800000u &&(int)(a-b)<=1<<23 &&(int)(b-a)<=1<<23;
}
static Xd_((Xk_,noclone,hot,Xj_,optimize("O3")))void packed_sums_a(Qe_ X,int ld,float(*restrict S)[PBUF]){
enum{s=512,q=256*s};const V z=Qd_;V top=z;(void)ld;
Qg_ o0=S[QA0],*restrict o1=S[QA1],*restrict o2=S[QA2],*restrict o3=S[QA3],*restrict o4=S[QA4],*restrict o5=S[QA5],*restrict o6=S[QA6];
for(int i=0;i<256;i +=2)for(int n=0;n<4;++n){
const int h=n*64^64;Qf_ x=X +(size_t)i*s + h,*f=X +(size_t)(i + 2 +(n>>1))*s +(n & 1)*256;
const int dot=!h,lo=i>=H && h<H,base=sa_base(i,h);V e0=z,e1=z,e2=z,e3=z,e4=z,e5=z,e6=z;
for(int c=0;c<64;c +=8){
V p[7];const int o=base + 4*c;
if(i<254)Qb_ for(int u=0;u<32;u +=16){Xc_(Xg_(Xg_(f + 4*c + u))+(0),_MM_HINT_T0);Xc_(Xg_(f + 4*c + u + q),Xi_);}
Qb_ 
for(int r=0;r<2;++r){
Qf_ w=x + r*s + c;const int k=o + 8*r;
V va=Qn_(w),vb=Qn_(w + 256),vc=Qn_(w + q),vd=Qn_(w + q + 256);OR4(va,vb,vc,vd);
if(lo){va=Qr_(va,Qn_(w + H));vb=Qr_(vb,Qn_(w + 256 + H));vc=Qr_(vc,Qn_(w + q + H));vd=Qr_(vd,Qn_(w + q + 256 + H));}
V u=Qr_(vc,vd),v=Qs_(u,va),t=Qs_(va,vc),g=Qs_(vb,v);
Qo_(o0+k,u);Qo_(o1+k,v);Qo_(o2+k,t);Qo_(o3+k,g);Qo_(o4+k,vd);Qo_(o5+k,va);Qo_(o6+k,vb);
if(dot){
if(!r){p[0]=u;p[1]=v;p[2]=t;p[3]=g;p[4]=vd;p[5]=va;p[6]=vb;}
else{e0=sa_dot(p[0],u,e0);e1=sa_dot(p[1],v,e1);e2=sa_dot(p[2],t,e2);e3=sa_dot(p[3],g,e3);e4=sa_dot(p[4],vd,e4);e5=sa_dot(p[5],va,e5);e6=sa_dot(p[6],vb,e6);}
}
}
}
if(dot){float(*X1)[H+16]=i<H?POOL.x1:POOL.x31;const int m=i & 127;sa_twins(X1[0]+m,X1[1]+m,e0,e1);sa_twins(X1[2]+m,X1[3]+m,e2,e3);sa_twins(X1[4]+m,X1[5]+m,e4,e5);sa_finish(X1[6]+m,e6,z);}
}
Qo_(or_top,top);
__asm__ volatile("jmp 1f\n\t.skip 384,0xcc\n1:");
}
#define PANEL 4240
_Static_assert(PANEL>=4128 && PANEL%16==0,"panel correction and alignment");
_Static_assert(16*PANEL<=PBUF,"packed operand exceeds TB");
#define DOT7_LOAD(O,I) "prefetcht0 1024+" #O "(%[x],%[" #I "])\n\tprefetcht0 1024+" #O "(%[y],%[" #I "])\n\tprefetcht0 1024+" #O "(%[p],%[" #I "])\n\t" "vmovaps " #O "(%[x],%[" #I "]), %%ymm10\n\t" "vmovaps 32+" #O "(%[x],%[" #I "]), %%ymm11\n\t"
#define DOT7_DIFF(O,I,L) "vsubps " #O "(%[" #L "],%[" #I "]), %%ymm10, %%ymm10\n\t" "vsubps 32+" #O "(%[" #L "],%[" #I "]), %%ymm11, %%ymm11\n\t" "vmovaps %%ymm10, " #O "(%[" #L "],%[" #I "])\n\t" "vmovaps %%ymm11, 32+" #O "(%[" #L "],%[" #I "])\n\t"
#define DOT7_PLAIN(O,D) DOT7_LOAD(O,i)"vbroadcastss " #D "(%[a]), %%ymm12\n\t" "vbroadcastss 32+" #D "(%[a]), %%ymm13\n\t" DOT7_DIFF(O,i,y)DOT7_DIFF(O,i,p)"vfmadd231ps %%ymm10, %%ymm12, %%ymm6\n\t" "vfmadd231ps %%ymm11, %%ymm12, %%ymm7\n\t" "vfmadd231ps %%ymm10, %%ymm13, %%ymm8\n\t" "vfmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
#define DOT7_PAIR(O,H,F,E,R,S) DOT7_LOAD(O,j)"vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #H "\n\t" DOT7_DIFF(O,j,y)"vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #F "\n\t" DOT7_DIFF(O,j,p)"vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #E "\n\t" "vfmadd231ps %%ymm10, %%ymm12, %%ymm" #R "\n\t" "vfmadd231ps %%ymm10, %%ymm13, %%ymm" #S "\n\t" "vfmadd231ps %%ymm11, %%ymm14, %%ymm" #R "\n\t" "vfmadd231ps %%ymm11, %%ymm15, %%ymm" #S "\n\t"
#define DOT7_GROUP(O,D) DOT7_PLAIN(O,D)"vbroadcastss 64+" #D "(%[a]), %%ymm12\n\t" "vbroadcastss 96+" #D "(%[a]), %%ymm13\n\t" "vbroadcastss 68+" #D "(%[a]), %%ymm14\n\t" "vbroadcastss 100+" #D "(%[a]), %%ymm15\n\t" DOT7_PAIR(128+O,0,2,4,6,8)DOT7_PAIR(192+O,1,3,5,7,9)DOT7_PLAIN(256+O,4+D)
static Xd_((Xk_,hot,Xj_,optimize("O3")))void packed_t23(
float*x,float*y,float*p,float*bias,Qf_ left,float*out){
for(long half=0;half<2;++half){
long i=256,j=192*half+256;
Qf_ a=left;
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
:[i]"+&r"(i),[j]"+&r"(j),[a]"+&r"(a)
:[x]"r"(x+16*half),[y]"r"(y+16*half),[p]"r"(p+16*half),
[f]"r"(bias+16*half),[e]"r"(ne_buf+16*half),[c]"r"(out+16*half)
:"ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
}
#undef DOT7_GROUP
#undef DOT7_PAIR
#undef DOT7_PLAIN
#undef DOT7_DIFF
#undef DOT7_LOAD
Xl_ Xd_((always_inline))void vplus(float*d,Qf_ a,int n){for(int i=0;i<n;i +=8)Qo_(d+i,Qr_(Qm_(d+i),Qm_(a+i)));}
Xl_ Xd_((always_inline))void vminus(float*d,Qf_ a,int n){for(int i=0;i<n;i +=8)Qo_(d+i,Qs_(Qm_(d+i),Qm_(a+i)));}
#define ROW2(F,c,n) do{F(c,n,32);F((c)+32,n,32);}while(0)
#define nS (POOL4M.s.saved)
static __m256i KX[2];static float g_ab;
Xl_ Xd_((always_inline))void KM(int w,Qf_ x,int n){const __m256i m=_mm256_set1_epi32(0x7fffffff);__m256i t=KX[w];for(int i=0;i<n;i +=8)t=_mm256_max_epu32(t,_mm256_and_si256(m,_mm256_load_si256((const __m256i*)(x + i))));KX[w]=t;}
static Xd_((Xk_,cold,section(".text.unlikely")))int big_sums(void){float u[16];_mm256_storeu_si256((__m256i*)u,KX[0]);_mm256_storeu_si256((__m256i*)(u + 8),KX[1]);float a=0,b=0;
for(int i=0;i<8;++i){a=u[i]>a?u[i]:a;b=u[8 + i]>b?u[8 + i]:b;}
KX[0]=KX[1]=_mm256_setzero_si256();return!(a + b<=400.f*g_ab);}
static Xd_((Xk_,noclone,hot,Xj_,optimize("O2")))void packed256(
float*A,float*B,float*C,Qf_ next_b,int next_lb,Qf_ p1xi){
float*a11=A,*a12=A+SAQ,*a21=A+2*SAQ,*a22=A+3*SAQ;
float*b12=B+4*PANEL,*b21=B+8*PANEL,*b22=B+12*PANEL;
float*c12=C+RT,*c21=C+DN,*c22=c21+RT,*x1=(float*)p1xi,*x3=x1+(POOL.x31[0]-POOL.x1[0]);(void)next_b;(void)next_lb;x1[0]=x1[1]=0;
for(int k=3;k>=0;--k){
float*p=B+k*PANEL;
first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL);KM(1,p+4096,32);ROW2(vminus,C+CP(k),p+4096);
p128_d150d_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63);
}
x3[0]=x3[1]=0;KM(0,x1,H);KM(0,x3,H);
for(int k=3;k>=0;--k){
float*t=b12+k*PANEL;
first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL);KM(1,ny[k],32);ROW2(vminus,c22+CP(k),ny[k]);vplus(__builtin_memset(nS[k],0,128),ny[k],32);
p128_d150d_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,x3+2,63);
}
sa_s23(a11,a21,a22);POOL.x7[0]=POOL.x7[1]=0;KM(0,xi,H);KM(0,POOL.x4,H);KM(0,POOL.x7,H);
for(int k=0;k<4;++k){
packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k));KM(1,ny[k],32);KM(1,ne_buf,32);KM(1,b22+k*PANEL+4096,32);ROW2(vminus,c21+CP(k),ne_buf);vplus(ny[k],B+k*PANEL+4096,32);vplus(ny[k],nS[k],32);vplus(ny[k],ne_buf,32);vminus(b22+k*PANEL+4096,ne_buf,32);
p128_d150d_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a21+2*H,POOL.x7+2,63);
}
vplus(xi,x1,H);vplus(xi,x3,H);vplus(xi,POOL.x7,H);for(int k=3;k>=0;--k)
p128_d150d_u3a(b12+k*PANEL,ny[k],C+CP(k),a11,xi,64);
sa_tail(a12,a11);KM(0,xi,H);KM(0,POOL.x2,H);vminus(xi,POOL.x7,H);vplus(POOL.x2,x1,H);vminus(POOL.x4,x3,H);
for(int k=0;k<4;++k){
float*p=b22+k*PANEL;
p128_d150d_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,a11,xi,64);
}
for(int k=0;k<4;++k){
float*p=b21+k*PANEL;
first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12);KM(1,p+4096,32);KM(1,ny[k],32);ROW2(vplus,C+CP(k),B+k*PANEL+4096);vplus(p+4096,B+k*PANEL+4096,32);vminus(ny[k],nS[k],32);
if(k<3)for(int i_=0;i_<4128;i_+=16)Xc_(Xg_(p+PANEL+i_),Xi_);p128_d150d_add(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:b12+3*PANEL,32,a12+2*H,POOL.x2+2,63);
}
for(int k=3;k>=0;--k)
p128_d150d_add(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64);__asm__ volatile("jmp 1f\n.skip 3992,0xcc\n1:");
}
#define Z2 (-68368)
Xl_ Xd_((always_inline))void two_rows(float*c,Qf_ z,float*o,const int kind){
for(int r=0;r<2;++r)for(int x=0;x<32;x +=8){const int k=r*32 + x;V v=Qr_(Qm_(c + k),Qm_(z + k));
if(kind==3||kind==6)v=Qr_(v,Qm_(z + k + Z2));
if(kind==1)Qo_(c + k,v);else if(kind>4)_mm256_storeu_ps(o + r*512 + x,v);else _mm256_stream_ps(o + r*512 + x,v);}
}
#define LEAF_AT hot,
#define LEAF(K) static Xd_((Xk_,noclone,LEAF_AT Xj_,optimize("O2"))) void packed256_##K( float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi, const float *Z, float *O) { float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ; float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL; float *c12=C+RT, *c21=C+DN, *c22=c21+RT, *x1=(float *)p1xi, *x3=x1+(POOL.x31[0]-POOL.x1[0]); (void)next_b; (void)next_lb; x1[0]=x1[1]=0; for (int k=3; k>=0; --k) { float *p=B+k*PANEL; first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL); KM(1,p+4096,32); ROW2(vminus,C+CP(k),p+4096); p128_d150d_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63); } x3[0]=x3[1]=0; KM(0,x1,H); KM(0,x3,H); for (int k=3; k>=0; --k) { float *t=b12+k*PANEL; first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL); KM(1,ny[k],32); ROW2(vminus,c22+CP(k),ny[k]); vplus(__builtin_memset(nS[k],0,128),ny[k],32); p128_d150d_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,x3+2,63); } sa_s23(a11,a21,a22); POOL.x7[0]=POOL.x7[1]=0; KM(0,xi,H); KM(0,POOL.x4,H); KM(0,POOL.x7,H); for (int k=0; k<4; ++k) { packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k)); KM(1,ny[k],32); KM(1,ne_buf,32); KM(1,b22+k*PANEL+4096,32); ROW2(vminus,c21+CP(k),ne_buf); vplus(ny[k],B+k*PANEL+4096,32); vplus(ny[k],nS[k],32); vplus(ny[k],ne_buf,32); vminus(b22+k*PANEL+4096,ne_buf,32); p128_d150d_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a21+2*H,POOL.x7+2,63); } vplus(xi,x1,H); vplus(xi,x3,H); vplus(xi,POOL.x7,H); for (int k=3; k>=0; --k) p128_d150d_u3##K(b12+k*PANEL,ny[k],C+CP(k),a11,xi,64,Z+DN+RT+CP(k),O+128*512+128+32*k); sa_tail(a12,a11); KM(0,xi,H); KM(0,POOL.x2,H); vminus(xi,POOL.x7,H); vplus(POOL.x2,x1,H); vminus(POOL.x4,x3,H); for (int k=0; k<4; ++k) { float *p=b22+k*PANEL; p128_d150d_add##K(p,p+4096,c12+CP(k),a11,xi,64,Z+RT+CP(k),O+128+32*k); } for (int k=0; k<4; ++k) { float *p=b21+k*PANEL; first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); KM(1,p+4096,32); KM(1,ny[k],32); ROW2(vplus,C+CP(k),B+k*PANEL+4096); vplus(p+4096,B+k*PANEL+4096,32); vminus(ny[k],nS[k],32); two_rows(C+CP(k),Z+CP(k),O+32*k,K); if(k<3)for(int i_=0;i_<4128;i_+=16)Xc_(Xg_(p+PANEL+i_),Xi_); p128_d150d_add##K(p,p+4096,C+CP(k)+2*PAD_STRIDE,a12+2*H,POOL.x2+2,63,Z+CP(k)+2*PAD_STRIDE,O+32*k+1024); } for (int k=3; k>=0; --k) p128_d150d_add##K(b12+k*PANEL,ny[k],c21+CP(k),a22,POOL.x4,64,Z+DN+CP(k),O+128*512+32*k); if(K==4) __asm__ volatile("jmp 1f\n.skip 124,0xcc\n1:");else if(K==2||K==3)__asm__ volatile("jmp 1f\n.skip 60,0xcc\n1:");}
LEAF(1)
LEAF(2)
LEAF(3)
LEAF(4)
Xl_ Xd_((always_inline))void pack_t1_pair(
Qf_ x,float(*S)[PBUF],int o){
const size_t q=256*512;
V a=Qn_(x),b=Qn_(x+256);
V c=Qn_(x+q),d=Qn_(x+q+256);
V t1=b-a,t2=d-t1;
Qo_(S[QB0]+o,t1);
Qo_(S[QB1]+o,t2);
Qo_(S[QB2]+o,d-b);
Qo_(S[QB3]+o,(t2-c)*0.5f);
Qo_(S[QB4]+o,a);
Qo_(S[QB5]+o,c);
V e=Qn_(x+128)-a,f=Qn_(x+384)-b;
V g=Qn_(x+q+128)-c,h=Qn_(x+q+384)-d;
__asm__("":"+x"(e),"+x"(f),"+x"(g),"+x"(h));
o+=4*PANEL;
V u1=f-e,u2=h-u1;
Qo_(S[QB0]+o,u1);
Qo_(S[QB1]+o,u2);
Qo_(S[QB2]+o,h-f);
Qo_(S[QB3]+o,(u2-g)*0.5f);
Qo_(S[QB4]+o,e);
Qo_(S[QB5]+o,g);
}
static Xd_((Xk_,noclone,hot,Xj_,optimize("O2,no-unroll-loops")))void pack_right(Qe_ X,float(*restrict S)[PBUF]){
__asm__ volatile("jmp 1f\n\t.skip 4608,0xcc\n1:");
enum{s=512,q=256*s,SW=1};V top=Qd_;
Qg_ o0=S[QB0],*restrict o1=S[QB1],*restrict o2=S[QB2],*restrict o3=S[QB3],*restrict o4=S[QB4],*restrict o5=S[QB5],*restrict o6=POOL.q14;
#define ST6(o,a,b,c,d) do{const int k_=(o);V t1=Qs_(b,a),t2=Qs_(d,t1);Qo_(o0+k_,t1);Qo_(o1+k_,t2);Qo_(o2+k_,Qs_(d,b));Qo_(o3+k_,Qs_(c,t2));Qo_(o4+k_,a);Qo_(o5+k_,c);Qo_(o6+k_,d);}while(0)
for(int m=0;m<2;++m)for(int i0=0;i0<64;i0 +=2*SW){
const int nx=i0 + 2*SW,pf=nx<64||!m;Qf_ N=X +(size_t)(nx<64?m*H + nx:H)*s;int n=0;
for(int c=0;c<4;++c)for(int i=i0;i<nx;i +=2,++n){
Qf_ x=X +(size_t)(m*H + i)*s + c*32,*y=x + 64*s,*f=N +(size_t)(n<2*SW?n:64 - 2*SW + n)*s;
for(int g=0;g<2;++g)_Pragma("GCC unroll 8")for(int e=0;e<8;++e){
Qf_ p=e<4?y + g*s + 8*e:x + g*16 +(e & 1)*s +(e & 2)*4;const int l=g*64 + 8*e,o=m*8*PANEL + i*64 + c*PANEL + l;
if(pf)Qb_ for(int u=0;u<32;u +=16){Xc_(Xg_(f + l*4 + u),Xi_);Xc_(Xg_(f + l*4 + u + q),Xi_);}
V a=Qn_(p),b=Qn_(p + 256),d=Qn_(p + q),t=Qn_(p + q + 256);OR4(a,b,d,t);
ST6(o,a,b,d,t);p +=H;
V a2=Qn_(p),b2=Qn_(p + 256),d2=Qn_(p + q),e2=Qn_(p + q + 256);OR4(a2,b2,d2,e2);
if(!m){a2=Qs_(a2,a);b2=Qs_(b2,b);d2=Qs_(d2,d);e2=Qs_(e2,t);}
ST6(o + 4*PANEL,a2,b2,d2,e2);
}
}
}
Qo_(or_top,top);
__asm__ volatile("jmp 1f\n\t.skip 3968,0xcc\n1:");
#undef ST6
}
#undef LEAF_AT
#define LEAF_AT section(".text.kl_unaligned"),
LEAF(5)
LEAF(6)
LEAF(7)
_Static_assert((offsetof(__typeof__(POOL4M.s),q14)- offsetof(__typeof__(POOL4M.s),q)- 13*sizeof POOL.q[0])%4096==0,"place of q14");
Xd_((hot,Xk_,aligned(4096)))static int outer512(Qf_ A,Qf_ B,float*C){
packed_sums_a(A,512,POOL.q);const unsigned ta=or_lane();
pack_right(B,POOL.q);
if(__builtin_expect(!near_top(A,B,ta,or_lane()),0))return 1;
float(*q)[PBUF]=POOL.q;const int al=((uintptr_t)C & 63)==0;
packed256(q[QA5],q[QB4],q[Q_P],q[QB1]+3*PANEL,32,POOL.x1[5]);
packed256_1(q[QA1],q[QB1],q[QA5],q[QB2]+3*PANEL,32,POOL.x1[1],q[Q_P],C);
packed256_1(q[QA2],q[QB2],q[QB4],q[QB0]+3*PANEL,32,POOL.x1[2],q[QA5],C);
if(__builtin_expect(al,1)){
packed256_2(q[QA0],q[QB0],q[QA2],POOL.q14+3*PANEL,32,POOL.x1[0],q[QB4],C + 256*512 + 256);
packed256_3(q[QA3],POOL.q14,q[QB2],q[QB3]+3*PANEL,32,POOL.x1[3],q[QA5],C + 256);
packed256_4(q[QA4],q[QB3],q[QA3],q[QB5]+3*PANEL,32,POOL.x1[4],q[QB4],C + 256*512);
packed256_4(q[QA6],q[QB5],q[QA4],q[QA2],32,POOL.x1[6],q[Q_P],C);
_mm_sfence();
}else{
packed256_5(q[QA0],q[QB0],q[QA2],POOL.q14+3*PANEL,32,POOL.x1[0],q[QB4],C + 256*512 + 256);
packed256_6(q[QA3],POOL.q14,q[QB2],q[QB3]+3*PANEL,32,POOL.x1[3],q[QA5],C + 256);
packed256_7(q[QA4],q[QB3],q[QA3],q[QB5]+3*PANEL,32,POOL.x1[4],q[QB4],C + 256*512);
packed256_7(q[QA6],q[QB5],q[QA4],q[QA2],32,POOL.x1[6],q[Q_P],C);
}
return __builtin_expect(big_sums(),0);
}
#endif
Xd_((hot,Xj_))
void kl_fast(Qe_ A,Qe_ B,Qg_ C,
int M,int N,int K){
#if defined(__x86_64__) && defined(__AVX2__)&& defined(__FMA__)
if(__builtin_expect(((M^512)|(N^512)|(K^512))==0,1)){
if(outer512(A,B,C))cj_n512_v6_fallback(A,B,C,M,N,K);
return;
}
#endif
cj_n512_v6_fallback(A,B,C,M,N,K);
}
static Xd_((noinline,hot,Xj_))void og_fast(Qf_ A,Qf_ B,float*C,int M,int N,int K){
if(__builtin_expect(((M^512)|(N^512)|(K^512))!=0,0)){kl_fast(A,B,C,M,N,K);return;}
#if defined(__x86_64__) && defined(__AVX2__)&& defined(__FMA__)
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static int hp_done;
if(!hp_done){hp_done=1;int saved=errno;madvise(&POOL4M,sizeof POOL4M,MADV_HUGEPAGE);madvise(&POOL4M,sizeof POOL4M,23);madvise(&POOL4M,sizeof POOL4M,25);errno=saved;}
#endif
if(__builtin_expect(outer512(A,B,C),0))cj_n512_v6_fallback(A,B,C,M,N,K);
#else
kl_fast(A,B,C,M,N,K);
#endif
}
/* Overflow guard (coderyaz856, December 28, 2026). An intermediate value that leaves FP32's range raises the IEEE 754
 * overflow flag, and an infinity meeting another raises the invalid flag. Both are sticky bits in MXCSR, so reading MXCSR
 * before and after the fast path shows whether either happened, with no pass over the data. If one did, the product is
 * computed again in FP64 (og_safe64): every product of two FP32 numbers is exact there and no finite FP32 input can
 * overflow (|a b| <= 2^256), so only the last rounding to FP32 remains, and an exact result beyond FP32's range becomes an
 * infinity of its sign. Flags set before the call are cleared for the check and put back afterwards. */

#include <stddef.h>
static inline unsigned og_get(void) { unsigned x; __asm__ volatile("vstmxcsr %0" : "=m"(x) :: "memory"); return x; }
static inline void og_set(unsigned x) { __asm__ volatile("vldmxcsr %0" :: "m"(x) : "memory"); }
static __attribute__((noinline, cold)) void og_safe64(const float *A, const float *B, float *C, int M, int N, int K)
{
    for (int i = 0; i < M; ++i) for (int j0 = 0; j0 < N; j0 += 64) {
        const int w = N - j0 < 64 ? N - j0 : 64; double t[64] = {0};
        for (int k = 0; k < K; ++k) { const double a = A[(size_t)i * K + k]; const float *b = B + (size_t)k * N + j0; for (int j = 0; j < w; ++j) t[j] += a * b[j]; }
        for (int j = 0; j < w; ++j) C[(size_t)i * N + j0 + j] = (float)t[j];
    }
}

void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
{
    const unsigned f0 = og_get();
    if (__builtin_expect(f0 & 9u, 0)) og_set(f0 & ~9u);
    og_fast(A, B, C, M, N, K);
    if (__builtin_expect(og_get() & 9u, 0)) { og_set(f0 & ~9u); og_safe64(A, B, C, M, N, K); }
    if (__builtin_expect(f0 & 9u, 0)) og_set(og_get() | (f0 & 9u));
}
