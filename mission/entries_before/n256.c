/* AutoPrize N = 256 by coderyaz856 (MIT). Built on entry #34749 by SohaibAli9: arithmetic, layout, order of products, tiles and guard are kept, results are bit-identical on ordinary inputs. New here:
 * a second check, KM and big_sums, sends inputs whose entries lean one way to the FP64 path: the base entry misses the accuracy limit there, by up to 1.8 times (idea: kamenlevi #31375);
 * where and when lines are fetched ahead, the gaps between work buffers, some loop unrolling and code places were searched again by timing whole products on Zen 3: 73 settings differ, among them
 * fetches that are gone, reach a different distance or fill another cache level. Kept were only changes that made whole products faster in four separate processes.
 * Credits of the earlier entries follow, all MIT. */
/* Every other earlier entry credited in the direct source (all MIT): #2311 #3515 #3673 #5528 #5577 #5630 #5631 #5635 #5647 #5700 #5717 #5726 #5739 #5771 #5825 #5892 #5893 #5908 #5937 #6314 #6455 #6991 #7421 #7550 #7572 #7652 #7676 #7829 #8347 #8952 #9638 #12269 #13254 #13343 #16910 #24269 #25744 #27957 #28429 #29479 #29768 #29843 #30362 */
/* Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan) */
/*
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize contributor (work_g4_sree)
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
__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 640,0xcc\n.text\n.p2align 12\n.skip 3840,0xcc\n");
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#if defined(__linux__)
#include <sys/mman.h>
#define Qe_ const float*restrict
#define Qf_ const float*
#define Qg_ float*restrict
#define Qm_ _mm256_load_ps
#define Qo_ _mm256_store_ps
#define Qs_ _mm256_sub_ps
#define Qw_ _mm256_max_ps
#define Xd_ __attribute__
#define Xe_ __asm__ __volatile__
#define Xf_ unsigned long
#define Xj_ aligned(64)
#define Xk_ noinline
#define Xl_ static inline
#endif
static Xd_((Xk_,cold))void g4_fallback(
Qe_ A,Qe_ B,Qg_ C,
int M,int N,int K){
if(M<=0||N<=0)return;
if(K<=0){
memset(C,0,sizeof(float)*(size_t)M*(size_t)N);
return;
}
for(int i=0;i<M;++i){
float*c=C +(size_t)i*(size_t)N;
for(int j0=0;j0<N;j0 +=64){
const int w=N - j0<64?N - j0:64;double t[64]={0};
for(int k=0;k<K;++k){
const double a=A[(size_t)i*(size_t)K +(size_t)k];
Qf_ b=B +(size_t)k*(size_t)N + j0;
for(int j=0;j<w;++j)t[j]+=a*b[j];
}
for(int j=0;j<w;++j)c[j0 + j]=(float)t[j];
}
}
}
#if defined(__x86_64__) && defined(__AVX2__)&& defined(__FMA__)
#define H 128
#define CP(k) ((k)*4272)
#define RT 68352
#define PAN_STRIDE 4272
#define BUF Xd_((Xj_))
typedef __m256 V;
static union{
struct{
char gap_2[1728]Xd_((Xj_));float Y[4][PAN_STRIDE]BUF;
float Bp[H*32 + 112]BUF;
float xi[H + 8]BUF;
float ne_buf[32]BUF;
float ny[4][32]BUF;
char gap_7[2048]Xd_((Xj_));float A_str2[H*H + 64]BUF;
float tmp[3*RT/4 + 64]BUF;
char gap_9[2944]Xd_((Xj_));float a12pack[H*H + 64]BUF;
char gap_10[896]Xd_((Xj_));float x12[H + 8]BUF;
float x1[H + 8]BUF,x5[H + 8]BUF,x7[H + 8]BUF;
float n1[4][32]BUF,n5[4][32]BUF,n7[4][32]BUF;
}s;
char _hp[2097152];
}SCR256 Xd_((aligned(2097152)));
_Static_assert(sizeof(SCR256.s)<=sizeof(SCR256._hp),"SCR256 fits in 2MB");
#define Y (SCR256.s.Y)
#define Bp (SCR256.s.Bp)
#define A_str2 (SCR256.s.A_str2)
#define xi (SCR256.s.xi)
#define ne_buf (SCR256.s.ne_buf)
#define ny (SCR256.s.ny)
#define XI_REDUCE(OUT)  "vaddps %%ymm1, %%ymm0, %%ymm0\n\t" "vextractf128 $1, %%ymm0, %%xmm1\n\t" "vaddps %%xmm1, %%xmm0, %%xmm0\n\t" "vpermilps $0x88, %%xmm0, %%xmm1\n\t" "vpermilps $0xdd, %%xmm0, %%xmm0\n\t" "vaddps %%xmm1, %%xmm0, %%xmm0\n\t" "vmovlps %%xmm0, (%[" #OUT "])\n\t"
#define XI_REDUCE4(OUT)  "vaddps %%ymm2, %%ymm0, %%ymm0\n\t" "vaddps %%ymm3, %%ymm1, %%ymm1\n\t" XI_REDUCE(OUT)
#define PA_CP_PAIR(XI_OP,SOFF,DOFF,XREG,R0,R1,R2,R3,R4)  "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n\t" "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n\t" "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n\t" "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n\t" "vmovaps %%ymm" #R0 ", " #DOFF "(%[d])\n\t" "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[d])\n\t" "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[d])\n\t" "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[d])\n\t" "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t" "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R1 "\n\t" XI_OP " %%ymm" #R1 ", %%ymm" #R4 ", %%ymm" #XREG "\n\t"
#define PFX5(SOFF) "prefetcht0 2048+" #SOFF "(%[px0])\n\t" "prefetcht0 3072+" #SOFF "(%[px0])\n\t" "prefetcht0 2048+" #SOFF "(%[px2])\n\t" "prefetcht0 3072+" #SOFF "(%[px2])\n\t"
static Xd_((Xk_,aligned(32)))void prep_a_copy(Qe_ x){
Qf_ px2=x;
Qf_ px0=px2 + 64;
float*d=A_str2;
float*pxi=xi;
Xf_ rcnt=H/2,bcnt=0;
Xe_(
".p2align 4\n\t"
"1:\n\t"
PFX5(0)PA_CP_PAIR("vmulps",0,0,0,8,9,10,11,12)
PA_CP_PAIR("vmulps",32,128,1,4,5,6,7,13)
PFX5(64)PA_CP_PAIR("vmulps",64,256,2,8,9,10,11,12)
PA_CP_PAIR("vmulps",96,384,3,4,5,6,7,13)
PFX5(128)PA_CP_PAIR("vfmadd231ps",128,512,0,8,9,10,11,12)
PA_CP_PAIR("vfmadd231ps",160,640,1,4,5,6,7,13)
PFX5(192)PA_CP_PAIR("vfmadd231ps",192,768,2,8,9,10,11,12)
PA_CP_PAIR("vfmadd231ps",224,896,3,4,5,6,7,13)
XI_REDUCE4(pxi)
"addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t"
"addq $1024, %[d]\n\t"
"addq $8, %[pxi]\n\t"
"decq %[rcnt]\n\t" "jnz 1b\n\t"
:[px0]"+&r"(px0),[px2]"+&r"(px2),[d]"+&r"(d),
[pxi]"+&r"(pxi),[rcnt]"+&r"(rcnt),[bcnt]"+&r"(bcnt)
:
:"ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","cc","memory"
);
}
#define XI_TWINS "vaddps %%ymm1, %%ymm0, %%ymm0\n\t" "vaddps %%ymm3, %%ymm2, %%ymm2\n\t" "vextractf128 $1, %%ymm0, %%xmm1\n\t" "vextractf128 $1, %%ymm2, %%xmm3\n\t" "vaddps %%xmm1, %%xmm0, %%xmm0\n\t" "vaddps %%xmm3, %%xmm2, %%xmm2\n\t" "vshufps $0x88, %%xmm2, %%xmm0, %%xmm1\n\t" "vshufps $0xdd, %%xmm2, %%xmm0, %%xmm3\n\t" "vaddps %%xmm1, %%xmm3, %%xmm1\n\t" "vmovlps %%xmm1, (%[px12])\n\t" "vmovhps %%xmm1, (%[pxi])\n\t"
#define S4_PAIR(SOFF,DOFF,XR12,XRS4,R0,R1,R2,R3,R4)  "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n\t" "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n\t" "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n\t" "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n\t" "vmovaps %%ymm" #R0 ", " #DOFF "(%[d])\n\t" "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[d])\n\t" "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[d])\n\t" "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[d])\n\t" "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t" "vsubps " #DOFF "(%[s]), %%ymm" #R0 ", %%ymm" #R0 "\n\t" "vsubps 32+" #DOFF "(%[s]), %%ymm" #R2 ", %%ymm" #R2 "\n\t" "vmovaps %%ymm" #R0 ", " #DOFF "(%[s])\n\t" "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[s])\n\t" "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R0 "\n\t" "vfmadd231ps %%ymm" #R0 ", %%ymm" #R4 ", %%ymm" #XR12 "\n\t" "vsubps 64+" #DOFF "(%[s]), %%ymm" #R1 ", %%ymm" #R1 "\n\t" "vsubps 96+" #DOFF "(%[s]), %%ymm" #R3 ", %%ymm" #R3 "\n\t" "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[s])\n\t" "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[s])\n\t" "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t" "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R1 "\n\t" "vfmadd231ps %%ymm" #R1 ", %%ymm" #R4 ", %%ymm" #XRS4 "\n\t"
#define PFX4(SOFF) "prefetcht0 2048+" #SOFF "(%[px0])\n\t" "prefetcht0 3072+" #SOFF "(%[px0])\n\t" "prefetcht0 2048+" #SOFF "(%[px2])\n\t" "prefetcht0 3072+" #SOFF "(%[px2])\n\t"
static Xd_((Xk_,aligned(32)))void pack_s4_a12(Qe_ a12){
Qf_ px2=a12,*px0=px2 + 64;
float*s=A_str2;
float*d=SCR256.s.a12pack;
float*pxi=xi,*px12=SCR256.s.x12;
Xf_ rcnt=H/2,bcnt=0;
Xe_(
".p2align 4\n\t"
"1:\n\t"
"vxorps %%xmm0, %%xmm0, %%xmm0\n\t"
"vxorps %%xmm1, %%xmm1, %%xmm1\n\t"
"vxorps %%xmm2, %%xmm2, %%xmm2\n\t"
"vxorps %%xmm3, %%xmm3, %%xmm3\n\t"
"vxorps %%xmm4, %%xmm4, %%xmm4\n\t"
"vxorps %%xmm5, %%xmm5, %%xmm5\n\t"
"vxorps %%xmm6, %%xmm6, %%xmm6\n\t"
"vxorps %%xmm7, %%xmm7, %%xmm7\n\t"
PFX4(0)S4_PAIR(0,0,0,4,8,9,10,11,12)
S4_PAIR(32,128,1,5,8,9,10,11,12)
PFX4(64)S4_PAIR(64,256,2,6,8,9,10,11,12)
S4_PAIR(96,384,3,7,8,9,10,11,12)
PFX4(128)S4_PAIR(128,512,0,4,8,9,10,11,12)
S4_PAIR(160,640,1,5,8,9,10,11,12)
PFX4(192)S4_PAIR(192,768,2,6,8,9,10,11,12)
S4_PAIR(224,896,3,7,8,9,10,11,12)
"vaddps %%ymm1, %%ymm0, %%ymm0\n\t" "vaddps %%ymm3, %%ymm2, %%ymm1\n\t" "vaddps %%ymm5, %%ymm4, %%ymm2\n\t" "vaddps %%ymm7, %%ymm6, %%ymm3\n\t"
XI_TWINS
"addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t"
"addq $1024, %[s]\n\t" "addq $1024, %[d]\n\t"
"addq $8, %[pxi]\n\t" "addq $8, %[px12]\n\t"
"decq %[rcnt]\n\t" "jnz 1b\n\t"
:[px0]"+&r"(px0),[px2]"+&r"(px2),[s]"+&r"(s),[d]"+&r"(d),
[pxi]"+&r"(pxi),[px12]"+&r"(px12),[rcnt]"+&r"(rcnt),[bcnt]"+&r"(bcnt)
:
:"ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","cc","memory"
);
}
#define AP_LD(SOFF)  "vmovups " #SOFF "(%[px0]), %%ymm8\n\t" "vmovups " #SOFF "(%[px2]), %%ymm9\n\t" "vmovups 1024+" #SOFF "(%[px0]), %%ymm10\n\t" "vmovups 1024+" #SOFF "(%[px2]), %%ymm11\n\t"
#define AP_STA(DOFF,XA)  "vmovaps %%ymm8, " #DOFF "(%[d])\n\t" "vmovaps %%ymm10, 32+" #DOFF "(%[d])\n\t" "vmovaps %%ymm9, 64+" #DOFF "(%[d])\n\t" "vmovaps %%ymm11, 96+" #DOFF "(%[d])\n\t" "vshufps $0x88, %%ymm11, %%ymm9, %%ymm12\n\t" "vshufps $0xdd, %%ymm11, %%ymm9, %%ymm13\n\t" "vfmadd231ps %%ymm13, %%ymm12, %%ymm" #XA "\n\t"
#define AP_STB(DOFF,XB)  "vmovaps %%ymm8, " #DOFF "(%[s])\n\t" "vmovaps %%ymm10, 32+" #DOFF "(%[s])\n\t" "vmovaps %%ymm9, 64+" #DOFF "(%[s])\n\t" "vmovaps %%ymm11, 96+" #DOFF "(%[s])\n\t" "vshufps $0x88, %%ymm11, %%ymm9, %%ymm12\n\t" "vshufps $0xdd, %%ymm11, %%ymm9, %%ymm13\n\t" "vfmadd231ps %%ymm13, %%ymm12, %%ymm" #XB "\n\t"
#define PFX(SOFF) "prefetcht0 2048+" #SOFF "(%[px0])\n\t" "prefetcht0 3072+" #SOFF "(%[px0])\n\t" "prefetcht0 2048+" #SOFF "(%[px2])\n\t" "prefetcht0 3072+" #SOFF "(%[px2])\n\t"
#define PFXY(SOFF) PFX(SOFF)"prefetcht0 2048+" #SOFF "(%[py0])\n\t" "prefetcht0 3072+" #SOFF "(%[py0])\n\t" "prefetcht0 2048+" #SOFF "(%[py2])\n\t" "prefetcht0 3072+" #SOFF "(%[py2])\n\t"
#define AP1_STEP(SOFF,DOFF,XA,XB) AP_LD(SOFF)AP_STA(DOFF,XA)"vsubps " #SOFF "(%[py0]), %%ymm8, %%ymm8\n\t" "vsubps " #SOFF "(%[py2]), %%ymm9, %%ymm9\n\t" "vsubps 1024+" #SOFF "(%[py0]), %%ymm10, %%ymm10\n\t" "vsubps 1024+" #SOFF "(%[py2]), %%ymm11, %%ymm11\n\t" AP_STB(DOFF,XB)
#define AP2_STEP(SOFF,DOFF,XA,XB) AP_LD(SOFF)"vsubps " #DOFF "(%[s]), %%ymm8, %%ymm8\n\t" "vsubps 32+" #DOFF "(%[s]), %%ymm10, %%ymm10\n\t" "vsubps 64+" #DOFF "(%[s]), %%ymm9, %%ymm9\n\t" "vsubps 96+" #DOFF "(%[s]), %%ymm11, %%ymm11\n\t" AP_STB(DOFF,XB)"vaddps " #DOFF "(%[d]), %%ymm8, %%ymm8\n\t" "vaddps 32+" #DOFF "(%[d]), %%ymm10, %%ymm10\n\t" "vaddps 64+" #DOFF "(%[d]), %%ymm9, %%ymm9\n\t" "vaddps 96+" #DOFF "(%[d]), %%ymm11, %%ymm11\n\t" AP_STA(DOFF,XA)
#define DEF_AP(NAME,STEP,PF,XI,XT)  static Xd_((Xk_,aligned(32)))void NAME(Qe_ x,Qe_ y){Qf_ px2=x,*px0=px2 + 64,*py2=y,*py0=py2 + 64;float*d=SCR256.s.a12pack,*s=A_str2,*pxi=XI,*px12=XT;Xf_ rcnt=H/2;Xe_(".p2align 4\n\t" "1:\n\t" "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" PF(0)STEP(0,0,0,2)STEP(32,128,1,3)PF(64)STEP(64,256,0,2)STEP(96,384,1,3)PF(128)STEP(128,512,0,2)STEP(160,640,1,3)PF(192)STEP(192,768,0,2)STEP(224,896,1,3)XI_TWINS "addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t" "addq $2048, %[py0]\n\t" "addq $2048, %[py2]\n\t" "addq $1024, %[s]\n\t" "addq $1024, %[d]\n\t" "addq $8, %[pxi]\n\t" "addq $8, %[px12]\n\t" "decq %[rcnt]\n\t" "jnz 1b\n\t":[px0]"+&r"(px0),[px2]"+&r"(px2),[py0]"+&r"(py0),[py2]"+&r"(py2),[s]"+&r"(s),[d]"+&r"(d),[pxi]"+&r"(pxi),[px12]"+&r"(px12),[rcnt]"+&r"(rcnt)::"ymm0","ymm1","ymm2","ymm3","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");}
#define DEF_APGUARD(NAME,STEP,PF,XI,XT)  static Xd_((Xk_,aligned(32)))V NAME(Qe_ x,Qe_ y){Qf_ px2=x,*px0=px2 + 64,*py2=y,*py0=py2 + 64;float*d=SCR256.s.a12pack,*s=A_str2,*pxi=XI,*px12=XT;register V peaks __asm__("ymm4");Xf_ rcnt=H/2;Xe_("vpxor %%xmm4, %%xmm4, %%xmm4\n\t" "vpxor %%xmm5, %%xmm5, %%xmm5\n\t" ".p2align 4\n\t" "1:\n\t" "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" PF(0)AP_LD(0)AP_STA(0,0)"vpslld $1, %%ymm9, %%ymm6\n\t" "vpslld $1, %%ymm11, %%ymm7\n\t" "vmovups (%[py2]), %%ymm14\n\t" "vmovups 1024(%[py2]), %%ymm15\n\t" "vpmaxud %%ymm6, %%ymm4, %%ymm4\n\t" "vpmaxud %%ymm7, %%ymm5, %%ymm5\n\t" "vsubps (%[py0]), %%ymm8, %%ymm8\n\t" "vsubps %%ymm14, %%ymm9, %%ymm9\n\t" "vsubps 1024(%[py0]), %%ymm10, %%ymm10\n\t" "vsubps %%ymm15, %%ymm11, %%ymm11\n\t" "vpslld $1, %%ymm14, %%ymm6\n\t" "vpslld $1, %%ymm15, %%ymm7\n\t" AP_STB(0,2)"vpmaxud %%ymm6, %%ymm4, %%ymm4\n\t" "vpmaxud %%ymm7, %%ymm5, %%ymm5\n\t" STEP(32,128,1,3)PF(64)STEP(64,256,0,2)STEP(96,384,1,3)PF(128)STEP(128,512,0,2)STEP(160,640,1,3)PF(192)STEP(192,768,0,2)STEP(224,896,1,3)XI_TWINS "addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t" "addq $2048, %[py0]\n\t" "addq $2048, %[py2]\n\t" "addq $1024, %[s]\n\t" "addq $1024, %[d]\n\t" "addq $8, %[pxi]\n\t" "addq $8, %[px12]\n\t" "decq %[rcnt]\n\t" "jnz 1b\n\t" "vpmaxud %%ymm4, %%ymm5, %%ymm4\n\t" "vpsrld $1, %%ymm4, %[peaks]\n\t":[peaks]"=x"(peaks),[px0]"+&r"(px0),[px2]"+&r"(px2),[py0]"+&r"(py0),[py2]"+&r"(py2),[s]"+&r"(s),[d]"+&r"(d),[pxi]"+&r"(pxi),[px12]"+&r"(px12),[rcnt]"+&r"(rcnt)::"ymm5","ymm6","ymm7","ymm0","ymm1","ymm2","ymm3","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");return peaks;}
DEF_APGUARD(prep_ap1,AP1_STEP,PFXY,SCR256.s.x7,SCR256.s.x1)
DEF_AP(prep_ap2,AP2_STEP,PFX,xi,SCR256.s.x5)
static Xd_((Xk_,aligned(32)))void prep_t4(Qe_ b,Qg_ y,Qg_ bias){
V e0=_mm256_setzero_ps(),e1=e0,e2=e0,e3=e0;
for(int k=0;k<H*32;k +=128){
#pragma GCC unroll 16
for(int c=0;c<4;++c){V u=Qs_(Qm_(b + k + 8*c),Qm_(y + k + 8*c)),w=Qs_(Qm_(b + k + 64 + 8*c),Qm_(y + k + 64 + 8*c));
Qo_(y + k + 8*c,u);Qo_(y + k + 64 + 8*c,w);}
#define T4P(E,O) {V u=Qs_(Qm_(b + k + O),Qm_(y + k + O)),w=Qs_(Qm_(b + k + O + 8),Qm_(y + k + O + 8));Qo_(y + k + O,u);Qo_(y + k + O + 8,w);E=_mm256_fnmadd_ps(u,w,E);}
T4P(e0,32)T4P(e1,48)T4P(e2,96)T4P(e3,112)
}
Qo_(bias,e0);Qo_(bias + 8,e1);Qo_(bias + 16,e2);Qo_(bias + 24,e3);
}
#define FK_LD_RAW(O,X,D,R) "vmovups " #O "(%[" #X "]), %%ymm" #R "\n\t"
#define FK_LD_ODD(O,X,D,R) "vmovups " #O "(%[" #X "],%[step]), %%ymm" #R "\n\t"
#define FK_ST(D,R) "vmovaps %%ymm" #R ", " #D "(%[d])\n\t"
#define FK_COPY(O,X,D,R) FK_LD_RAW(O,X,D,R)FK_ST(D,R)
#define FK_COPY1(O,X,D,R) FK_LD_ODD(O,X,D,R)FK_ST(D,R)
#define FK_XMO(O,X,D,R) FK_LD_RAW(O,X,D,R)"vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n\t" FK_ST(D,R)
#define FK_XMO1(O,X,D,R) FK_LD_ODD(O,X,D,R)"vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n\t" FK_ST(D,R)
#define FK_EPI_STC(R,O)  "vmovups %%ymm" #R ", " #O "(%[c])\n\t"
#define FK_EPI_ADDC(R,O) "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n\t"
#define FK_EPI_STD(R,O)  "vmovups %%ymm" #R ", " #O "(%[cout])\n\t"
#define FK_EPI_NTD(R,O)  "vmovntps %%ymm" #R ", " #O "(%[cout])\n\t"
#define FK_SCR(E) E(0,0)E(1,32)E(2,64)E(3,96)E(4,128)E(5,160)E(6,192)E(7,224)
#define FK_DST(E) E(0,0)E(1,32)E(2,64)E(3,96)E(4,1024)E(5,1056)E(6,1088)E(7,1120)
#define FK_P6_DUO(R,O,D,S,P,F,ST)  "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n\t" "vmovaps " #O "+136704(%[c]), %%ymm15\n\t" "vaddps " #P "(%[c]), %%ymm" #S ", %%ymm" #S "\n\t" "vmovaps " #P "+136704(%[c]), %%ymm13\n\t" "vaddps " #O "+68352(%[c]), %%ymm" #R ", %%ymm14\n\t" "vaddps " #P "+68352(%[c]), %%ymm" #S ", %%ymm12\n\t" "vaddps %%ymm" #R ", %%ymm15, %%ymm" #R "\n\t" "vaddps %%ymm" #S ", %%ymm13, %%ymm" #S "\n\t" "vaddps %%ymm14, %%ymm15, %%ymm15\n\t" "vaddps %%ymm12, %%ymm13, %%ymm13\n\t" "vmovaps %%ymm14, " #O "+68352(%[c])\n\t" "vmovaps %%ymm12, " #P "+68352(%[c])\n\t" ST " %%ymm15, " #D "(%[cout])\n\t" ST " %%ymm13, " #F "(%[cout])\n\t" "vmovaps %%ymm" #R ", " #O "+136704(%[c])\n\t" "vmovaps %%ymm" #S ", " #P "+136704(%[c])\n\t"
#define FK_EPI_P6(ST) FK_P6_DUO(0,0,0,1,32,32,ST)FK_P6_DUO(4,128,1024,5,160,1056,ST)FK_P6_DUO(2,64,64,3,96,96,ST)FK_P6_DUO(6,192,1088,7,224,1120,ST)
#define FK_STEP(SHIFT,EV,OD)  "prefetchw 3072(%[xs])\n\t" "prefetcht1 3136(%[xs])\n\t" "prefetcht1 4096(%[xs])\n\t" "prefetcht1 4160(%[xs])\n\t" "prefetcht1 5120(%[xp])\n\t" "prefetcht1 3136(%[xp])\n\t" "prefetcht1 4096(%[xp])\n\t" "prefetcht1 4160(%[xp])\n\t" "vbroadcastss 0(%[ap]), %%ymm12\n\t" "vbroadcastss 32(%[ap]), %%ymm13\n\t" EV(0,xp,0,14)EV(32,xp,32,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" EV(64,xp,64,14)EV(96,xp,96,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" "vbroadcastss " #SHIFT "+64(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+96(%[ap]), %%ymm13\n\t" EV(0,xs,128,14)EV(32,xs,192,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" EV(64,xs,384,14)EV(96,xs,448,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" "vbroadcastss " #SHIFT "+68(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+100(%[ap]), %%ymm13\n\t" OD(0,xs,160,14)OD(32,xs,224,15)"vfnmadd231ps 128(%[d]), %%ymm14, %%ymm8\n\t" "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" "vfnmadd231ps 192(%[d]), %%ymm15, %%ymm9\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" OD(64,xs,416,14)OD(96,xs,480,15)"vfnmadd231ps 384(%[d]), %%ymm14, %%ymm10\n\t" "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" "vfnmadd231ps 448(%[d]), %%ymm15, %%ymm11\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" "vbroadcastss 4(%[ap]), %%ymm12\n\t" "vbroadcastss 36(%[ap]), %%ymm13\n\t" OD(0,xp,256,14)OD(32,xp,288,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" OD(64,xp,320,14)OD(96,xp,352,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" "addq $512, %[d]\n\t"
#define DEF_FK_FIRST(NAME,EV,OD,EPI,ATTR)  static Xd_((Xk_,ATTR,aligned(32)))void NAME(Qf_ src,float*dst,float*bias,float*c_scr,float*c_out,Qf_ ap){Qf_ xs=src,*xp=src + 64*256;float*d=dst;Xf_ gc=32;Xe_("vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" "vxorps %%xmm8, %%xmm8, %%xmm8\n\t" "vxorps %%xmm9, %%xmm9, %%xmm9\n\t" "vxorps %%xmm10, %%xmm10, %%xmm10\n\t" "vxorps %%xmm11, %%xmm11, %%xmm11\n\t" ".p2align 5\n\t" "1:\n\t" FK_STEP(0,EV,OD)"addq $2048, %[xp]\n\t" "addq $2048, %[xs]\n\t" "addq $8, %[ap]\n\t" "decl %k[gc]\n\t" "jz 3f\n\t" "testb $3, %b[gc]\n\t" "jnz 1b\n\t" "addq $96, %[ap]\n\t" "jmp 1b\n\t" "3:\n\t" "vmovaps %%ymm8, 0(%[bias])\n\t" "vmovaps %%ymm9, 32(%[bias])\n\t" "vmovaps %%ymm10, 64(%[bias])\n\t" "vmovaps %%ymm11, 96(%[bias])\n\t" EPI:[xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[gc]"+&r"(gc):[c]"r"(c_scr),[cout]"r"(c_out),[bias]"r"(bias),[step]"r"((ptrdiff_t)1024):"ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");}
DEF_FK_FIRST(first_copy_store,FK_COPY,FK_COPY1,FK_SCR(FK_EPI_STC),hot)
DEF_FK_FIRST(first_copy_acc,FK_COPY,FK_COPY1,FK_SCR(FK_EPI_ADDC)FK_DST(FK_EPI_STD),section(".text.rot"))
DEF_FK_FIRST(first_copy_acc_nt,FK_COPY,FK_COPY1,FK_SCR(FK_EPI_ADDC)FK_DST(FK_EPI_NTD),hot)
DEF_FK_FIRST(first_xmo_p6,FK_XMO,FK_XMO1,FK_EPI_P6("vmovups"),section(".text.rot"))
DEF_FK_FIRST(first_xmo_p6_nt,FK_XMO,FK_XMO1,FK_EPI_P6("vmovntps"),hot)
#define FK_STEPW(SHIFT,EV,OD)  "prefetcht1 3072(%[xs])\n\t" "prefetcht1 3136(%[xs])\n\t" "\n\t" "prefetcht0 4160(%[xs])\n\t" "prefetcht0 3136(%[xp])\n\t" "prefetcht0 3136(%[xp])\n\t" "prefetcht0 4096(%[xp])\n\t" "prefetcht0 4160(%[xp])\n\t" "prefetcht0 2656(%[xs])\n\t" "prefetcht0 3680(%[xs])\n\t" "prefetcht0 2656(%[xp])\n\t" "prefetcht0 3680(%[xp])\n\t" "vbroadcastss 0(%[ap]), %%ymm12\n\t" "vbroadcastss 32(%[ap]), %%ymm13\n\t" EV(0,xp,0,14)EV(32,xp,32,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" EV(64,xp,64,14)EV(-416,xp,96,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" "vbroadcastss " #SHIFT "+64(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+96(%[ap]), %%ymm13\n\t" EV(0,xs,128,14)EV(32,xs,192,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" EV(64,xs,384,14)EV(-416,xs,448,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" "vbroadcastss " #SHIFT "+68(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+100(%[ap]), %%ymm13\n\t" OD(0,xs,160,14)OD(32,xs,224,15)"vfnmadd231ps 128(%[d]), %%ymm14, %%ymm8\n\t" "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" "vfnmadd231ps 192(%[d]), %%ymm15, %%ymm9\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" OD(64,xs,416,14)OD(-416,xs,480,15)"vfnmadd231ps 384(%[d]), %%ymm14, %%ymm10\n\t" "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" "vfnmadd231ps 448(%[d]), %%ymm15, %%ymm11\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" "vbroadcastss 4(%[ap]), %%ymm12\n\t" "vbroadcastss 36(%[ap]), %%ymm13\n\t" OD(0,xp,256,14)OD(32,xp,288,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" OD(64,xp,320,14)OD(-416,xp,352,15)"vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" "addq $512, %[d]\n\t"
#define DEF_FK_FIRSTW(NAME,EV,OD,EPI)  static Xd_((Xk_,section(".text.rot"),aligned(32)))void NAME(Qf_ src,float*dst,float*bias,float*c_scr,float*c_out,Qf_ ap){Qf_ xs=src,*xp=src + 64*256;float*d=dst;Xf_ gc=32;Xe_("vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" "vxorps %%xmm8, %%xmm8, %%xmm8\n\t" "vxorps %%xmm9, %%xmm9, %%xmm9\n\t" "vxorps %%xmm10, %%xmm10, %%xmm10\n\t" "vxorps %%xmm11, %%xmm11, %%xmm11\n\t" ".p2align 5\n\t" "1:\n\t" FK_STEPW(0,EV,OD)"addq $2048, %[xp]\n\t" "addq $2048, %[xs]\n\t" "addq $8, %[ap]\n\t" "decl %k[gc]\n\t" "jz 3f\n\t" "testb $3, %b[gc]\n\t" "jnz 1b\n\t" "addq $96, %[ap]\n\t" "jmp 1b\n\t" "3:\n\t" "vmovaps %%ymm8, 0(%[bias])\n\t" "vmovaps %%ymm9, 32(%[bias])\n\t" "vmovaps %%ymm10, 64(%[bias])\n\t" "vmovaps %%ymm11, 96(%[bias])\n\t" EPI:[xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[gc]"+&r"(gc):[c]"r"(c_scr),[cout]"r"(c_out),[bias]"r"(bias),[step]"r"((ptrdiff_t)1024):"ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");}
#define FK_DSTW FK_EPI_NTD(0,0)FK_EPI_NTD(1,32)FK_EPI_STD(2,64)FK_EPI_STD(3,-416)FK_EPI_NTD(4,1024)FK_EPI_NTD(5,1056)FK_EPI_STD(6,1088)FK_EPI_STD(7,608)
#define FK_EPI_P6W FK_P6_DUO(0,0,0,1,32,32,"vmovntps")FK_P6_DUO(4,128,1024,5,160,1056,"vmovntps")FK_P6_DUO(2,64,64,3,96,-416,"vmovups")FK_P6_DUO(6,192,1088,7,224,608,"vmovups")
DEF_FK_FIRSTW(first_copy_store_w,FK_COPY,FK_COPY1,FK_SCR(FK_EPI_STC))
DEF_FK_FIRSTW(first_copy_acc_w,FK_COPY,FK_COPY1,FK_SCR(FK_EPI_ADDC)FK_DSTW)
DEF_FK_FIRSTW(first_xmo_p6_w,FK_XMO,FK_XMO1,FK_EPI_P6W)
#define T31_STEP(C,E,F)  "vmovups " #C "*32(%[xp]), %%ymm0\n\t" "vmovups 1024+" #C "*32(%[xp]), %%ymm1\n\t" "vmovups " #C "*32(%[xb22]), %%ymm2\n\t" "vmovups 1024+" #C "*32(%[xb22]), %%ymm3\n\t" "vsubps %%ymm0, %%ymm2, %%ymm2\n\t" "vsubps %%ymm1, %%ymm3, %%ymm3\n\t" "vsubps " #C "*32(%[y]), %%ymm0, %%ymm0\n\t" "vsubps 256+" #C "*32(%[y]), %%ymm1, %%ymm1\n\t" "vmovaps %%ymm2, " #C "*32(%[d])\n\t" "vmovaps %%ymm3, 256+" #C "*32(%[d])\n\t" "vmovaps %%ymm0, " #C "*32(%[y])\n\t" "vmovaps %%ymm1, 256+" #C "*32(%[y])\n\t" "vmovups " #C "*32(%[xs]), %%ymm0\n\t" "vmovups 1024+" #C "*32(%[xs]), %%ymm1\n\t" "vmovups " #C "*32(%[xs22]), %%ymm2\n\t" "vmovups 1024+" #C "*32(%[xs22]), %%ymm3\n\t" "vsubps %%ymm0, %%ymm2, %%ymm2\n\t" "vsubps %%ymm1, %%ymm3, %%ymm3\n\t" "vsubps 128+" #C "*64+" #C "/2*128(%[y]), %%ymm0, %%ymm0\n\t" "vsubps 160+" #C "*64+" #C "/2*128(%[y]), %%ymm1, %%ymm1\n\t" "vmovaps %%ymm2, 128+" #C "*64+" #C "/2*128(%[d])\n\t" "vmovaps %%ymm3, 160+" #C "*64+" #C "/2*128(%[d])\n\t" "vmovaps %%ymm0, 128+" #C "*64+" #C "/2*128(%[y])\n\t" "vmovaps %%ymm1, 160+" #C "*64+" #C "/2*128(%[y])\n\t" "vfnmadd231ps %%ymm3, %%ymm2, %%ymm" #E "\n\t" "vfnmadd231ps %%ymm1, %%ymm0, %%ymm" #F "\n\t"
static Xd_((Xk_,aligned(32)))void prep_b_t31(
Qe_ x,Qg_ y,Qg_ bias,Qg_ nr){
Qf_ xs=x,*xs22=xs + H*256;
Qf_ xp=x + 64*256,*xb22=xp + H*256;
float*d=Bp;
Xf_ gc=16;
Xe_(
"vxorps %%xmm8, %%xmm8, %%xmm8\n\t" "vxorps %%xmm9, %%xmm9, %%xmm9\n\t"
"vxorps %%xmm10, %%xmm10, %%xmm10\n\t" "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"
"vxorps %%xmm12, %%xmm12, %%xmm12\n\t" "vxorps %%xmm13, %%xmm13, %%xmm13\n\t"
"vxorps %%xmm14, %%xmm14, %%xmm14\n\t" "vxorps %%xmm15, %%xmm15, %%xmm15\n\t"
".p2align 4\n\t"
"1:\n\t"
T31_STEP(0,8,12)
T31_STEP(1,9,13)
T31_STEP(2,10,14)
T31_STEP(3,11,15)
"prefetcht0 3072(%[xs22])\n\t""\n\t""prefetcht0 4096(%[xs22])\n\t""prefetcht0 4160(%[xs22])\n\t""prefetcht0 3072(%[xb22])\n\t""prefetcht0 3136(%[xb22])\n\t""prefetcht0 4096(%[xb22])\n\t""prefetcht0 4160(%[xb22])\n\t"
"addq $512, %[d]\n\t" "addq $512, %[y]\n\t"
"addq $2048, %[xp]\n\t" "addq $2048, %[xb22]\n\t"
"addq $2048, %[xs]\n\t" "addq $2048, %[xs22]\n\t"
T31_STEP(0,8,12)
T31_STEP(1,9,13)
T31_STEP(2,10,14)
T31_STEP(3,11,15)
"prefetcht0 4352(%[xs22])\n\t""prefetcht0 5184(%[xs22])\n\t""prefetcht0 6144(%[xs22])\n\t""prefetcht0 6208(%[xs22])\n\t""prefetcht0 4992(%[xb22])\n\t""prefetcht0 5184(%[xb22])\n\t""prefetcht0 6144(%[xb22])\n\t""prefetcht0 6208(%[xb22])\n\t"
"addq $512, %[d]\n\t" "addq $512, %[y]\n\t"
"addq $2048, %[xp]\n\t" "addq $2048, %[xb22]\n\t"
"addq $2048, %[xs]\n\t" "addq $2048, %[xs22]\n\t"
"decl %k[gc]\n\t" "jnz 1b\n\t"
"vmovaps %%ymm8, 0(%[ne])\n\t" "vmovaps %%ymm9, 32(%[ne])\n\t"
"vmovaps %%ymm10, 64(%[ne])\n\t" "vmovaps %%ymm11, 96(%[ne])\n\t"
"vmovaps %%ymm12, 0(%[yb])\n\t" "vmovaps %%ymm13, 32(%[yb])\n\t"
"vmovaps %%ymm14, 64(%[yb])\n\t" "vmovaps %%ymm15, 96(%[yb])\n\t"
:[xp]"+&r"(xp),[xb22]"+&r"(xb22),[xs]"+&r"(xs),[xs22]"+&r"(xs22),
[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc)
:[ne]"r"(nr),[yb]"r"(bias)
:"ymm0","ymm1","ymm2","ymm3","ymm8","ymm9","ymm10","ymm11",
"ymm12","ymm13","ymm14","ymm15","cc","memory"
);
}
#define T31_STEPW(E,F)  "vmovups -416(%[xp]), %%ymm0\n\t" "vmovups 608(%[xp]), %%ymm1\n\t" "vmovups -416(%[xb22]), %%ymm2\n\t" "vmovups 608(%[xb22]), %%ymm3\n\t" "vsubps %%ymm0, %%ymm2, %%ymm2\n\t" "vsubps %%ymm1, %%ymm3, %%ymm3\n\t" "vsubps 3*32(%[y]), %%ymm0, %%ymm0\n\t" "vsubps 256+3*32(%[y]), %%ymm1, %%ymm1\n\t" "vmovaps %%ymm2, 3*32(%[d])\n\t" "vmovaps %%ymm3, 256+3*32(%[d])\n\t" "vmovaps %%ymm0, 3*32(%[y])\n\t" "vmovaps %%ymm1, 256+3*32(%[y])\n\t" "vmovups -416(%[xs]), %%ymm0\n\t" "vmovups 608(%[xs]), %%ymm1\n\t" "vmovups -416(%[xs22]), %%ymm2\n\t" "vmovups 608(%[xs22]), %%ymm3\n\t" "vsubps %%ymm0, %%ymm2, %%ymm2\n\t" "vsubps %%ymm1, %%ymm3, %%ymm3\n\t" "vsubps 128+3*64+3/2*128(%[y]), %%ymm0, %%ymm0\n\t" "vsubps 160+3*64+3/2*128(%[y]), %%ymm1, %%ymm1\n\t" "vmovaps %%ymm2, 128+3*64+3/2*128(%[d])\n\t" "vmovaps %%ymm3, 160+3*64+3/2*128(%[d])\n\t" "vmovaps %%ymm0, 128+3*64+3/2*128(%[y])\n\t" "vmovaps %%ymm1, 160+3*64+3/2*128(%[y])\n\t" "vfnmadd231ps %%ymm3, %%ymm2, %%ymm" #E "\n\t" "vfnmadd231ps %%ymm1, %%ymm0, %%ymm" #F "\n\t"
static Xd_((Xk_,section(".text.rot"),aligned(32)))void prep_b_t31_w(
Qe_ x,Qg_ y,Qg_ bias,Qg_ nr){
Qf_ xs=x,*xs22=xs + H*256;
Qf_ xp=x + 64*256,*xb22=xp + H*256;
float*d=Bp;
Xf_ gc=16;
Xe_(
"vxorps %%xmm8, %%xmm8, %%xmm8\n\t" "vxorps %%xmm9, %%xmm9, %%xmm9\n\t"
"vxorps %%xmm10, %%xmm10, %%xmm10\n\t" "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"
"vxorps %%xmm12, %%xmm12, %%xmm12\n\t" "vxorps %%xmm13, %%xmm13, %%xmm13\n\t"
"vxorps %%xmm14, %%xmm14, %%xmm14\n\t" "vxorps %%xmm15, %%xmm15, %%xmm15\n\t"
".p2align 4\n\t"
"1:\n\t"
T31_STEP(0,8,12)
T31_STEP(1,9,13)
T31_STEP(2,10,14)
T31_STEPW(11,15)
"\n\t""prefetcht0 5184(%[xs22])\n\t""prefetcht0 4096(%[xs22])\n\t""prefetcht1 4160(%[xs22])\n\t""prefetcht1 3072(%[xb22])\n\t""prefetcht1 3136(%[xb22])\n\t""prefetcht1 4096(%[xb22])\n\t""prefetcht1 4672(%[xb22])\n\t"
"addq $512, %[d]\n\t" "addq $512, %[y]\n\t"
"addq $2048, %[xp]\n\t" "addq $2048, %[xb22]\n\t"
"addq $2048, %[xs]\n\t" "addq $2048, %[xs22]\n\t"
T31_STEP(0,8,12)
T31_STEP(1,9,13)
T31_STEP(2,10,14)
T31_STEPW(11,15)
"prefetcht1 3072(%[xs22])\n\t""prefetcht1 3136(%[xs22])\n\t""prefetcht1 4096(%[xs22])\n\t""prefetcht1 4160(%[xs22])\n\t""\n\t""\n\t""prefetcht0 4096(%[xb22])\n\t""prefetcht0 4160(%[xb22])\n\t"
"addq $512, %[d]\n\t" "addq $512, %[y]\n\t"
"addq $2048, %[xp]\n\t" "addq $2048, %[xb22]\n\t"
"addq $2048, %[xs]\n\t" "addq $2048, %[xs22]\n\t"
"decl %k[gc]\n\t" "jnz 1b\n\t"
"vmovaps %%ymm8, 0(%[ne])\n\t" "vmovaps %%ymm9, 32(%[ne])\n\t"
"vmovaps %%ymm10, 64(%[ne])\n\t" "vmovaps %%ymm11, 96(%[ne])\n\t"
"vmovaps %%ymm12, 0(%[yb])\n\t" "vmovaps %%ymm13, 32(%[yb])\n\t"
"vmovaps %%ymm14, 64(%[yb])\n\t" "vmovaps %%ymm15, 96(%[yb])\n\t"
:[xp]"+&r"(xp),[xb22]"+&r"(xb22),[xs]"+&r"(xs),[xs22]"+&r"(xs22),
[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc)
:[ne]"r"(nr),[yb]"r"(bias)
:"ymm0","ymm1","ymm2","ymm3","ymm8","ymm9","ymm10","ymm11",
"ymm12","ymm13","ymm14","ymm15","cc","memory"
);
}
#define W(d,o) MV " %ymm" #d "," #o "(%r10)\n"
#define V(d,o) MV " %ymm" #d "," #o "(%r11)\n"
#define L(d,o) "vmovaps " #o "(%rdi),%ymm" #d "\n"
#define N(d,o) "vmovaps " #o "(%rsi),%ymm" #d "\n"
#define G(d,o) "vmovaps " #o "(%r10),%ymm" #d "\n"
#define K(d,o) "vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define X(d,o) "vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define A(d,a,b) "vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define U(d,a,b) "vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define F(d,a,b) "vfmadd231ps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define P(d,o) "vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Q(d,o) "vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define S(d,o) "vmovaps %ymm" #d "," #o "(%rdx)\n"
#define T(d,o) "vmovaps %ymm" #d "," #o "(%r10)\n"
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
#define Td(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%r10)\n"
#define U3(d,a,b) "{vex3} vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define O(d) "vxorps %xmm" #d ",%xmm" #d ",%xmm" #d "\n"
#define M(d,a,b) "vmulps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Xd(d,o) "{disp32} vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define N3(d,o) "{vex3} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Qd(d,o) "{disp32} vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define Gs(V,W,Y) L(4,V-192)L(5,V-160)A3(6,3,5)A3(7,2,4)F(8,7,6)A(5,0,5)A(4,1,4)Lb(6,V-128)L(7,V-96)F(12,4,5)A3(4,2,6)A(5,3,7)F(9,4,5)Kd(4,W+0)K(5,W+32)A3(6,1,6)A(7,0,7)F(13,6,7)L3(6,V-256)F(10,4,6)F(14,5,6)L(6,V-224)F(11,4,6)F(15,5,6)L3(6,V-320)L3(7,V-288)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,V+64)L(5,V+96)A(6,1,4)A(4,2,4)A(7,3,5)A(5,0,5)F(14,6,5)L(5,V+128)A3(1,1,5)L(6,V+160)A3(3,3,6)A3(0,0,6)Kd(6,W+4)A(2,2,5)Ld(5,V-32)F(10,4,7)F(15,1,0)F(11,2,3)L3(3,V+32)L(1,V-64)K(4,W+36)K(0,Y+96)F(8,6,1)F(12,4,1)L(7,V+0)F(9,6,5)F(13,4,5)F(10,6,7)K(1,Y+100)K(2,Y+68)F(14,4,7)F(15,4,3)F(11,6,3)Kd(3,Y+64)
#define Ga(V,W,Y)  L3(4,V-192)L3(5,V-160)A(6,1,4)A(7,0,5)A(5,2,5)A(4,3,4)F(12,6,5)F(8,4,7)L(4,V-128)Lb(5,V-96)A3(6,0,5)A3(7,3,4)F(9,7,6)K(6,W+0)K(7,W+32)A3(5,2,5)A(4,1,4)F(13,4,5)L(4,V-256)F(14,7,4)F(10,6,4)L3(4,V-224)F(15,7,4)F(11,6,4)L3(4,V-288)L(5,V-320)F(8,6,5)F(12,7,5)F(13,7,4)F(9,6,4)Lb(4,V+96)A3(5,2,4)A3(4,0,4)L(6,V+64)A(7,3,6)A(6,1,6)F(10,7,4)F(14,6,5)L3(4,V+160)L(5,V+128)A3(3,3,5)A(0,0,4)K(6,W+36)Lb(7,V-64)A3(2,2,4)A(1,1,5)F(11,3,0)F(15,1,2)Lb(1,V-32)K(3,W+4)K(0,Y+64)L(4,V+32)F(9,3,1)F(8,3,7)F(12,6,7)F(13,6,1)K(1,Y+100)K(2,Y+96)Ld(5,V+0)F(10,3,5)F(14,6,5)F(11,3,4)F(15,6,4)K(3,Y+68)
#define Gz(V,W,Y) L3(4,V-192)L3(5,V-160)A3(6,3,4)A(4,0,4)A(7,1,5)A(5,2,5)F(12,4,7)Lb(4,V-128)Lb(7,V-96)F(8,6,5)A(5,3,4)A(6,2,7)F(9,5,6)A3(4,0,4)K(6,W+0)K(5,W+32)A3(7,1,7)F(13,4,7)L(4,V-256)F(14,5,4)F(10,6,4)L(4,V-224)F(11,6,4)F(15,5,4)L3(7,V-320)L(4,V-288)F(12,5,7)F(8,6,7)F(13,5,4)F(9,6,4)L(5,V+64)L(4,V+96)A3(6,1,4)A(4,2,4)A(7,0,5)A(5,3,5)F(14,7,6)F(10,5,4)L(7,V+128)L(5,V+160)A(4,0,7)A3(2,2,5)A(1,1,5)L3(5,V-64)K(0,Y+100)A3(3,3,7)F(15,4,1)F(11,3,2)L(2,V-32)L3(3,V+0)K(1,Y+96)K(4,W+36)Kd(6,W+4)F(12,4,5)F(8,6,5)F(9,6,2)F(13,4,2)F(14,4,3)F(10,6,3)L(2,V+32)F(15,4,2)F(11,6,2)K(3,Y+68)K(2,Y+64)
__asm__(".text\n"
".p2align 7\np128_store:\n"
"add $320,%rdi\n""mov 8(%rsp),%r10\n""mov 16(%rsp),%r11\n"O(8)O(12)O(9)O(13)O(10)O(14)O(11)O(15)".byte 0xe9\n.long 1f-.-4\n.fill 52,1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)"4:\n"Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 5,1,0x90\n3:\n"
L(4,1344)L(5,1376)A3(6,3,5)A3(7,2,4)F(8,7,6)A(5,0,5)A(4,1,4)L3(7,1440)Lb(6,1408)F(12,4,5)A3(4,2,6)A(5,3,7)F(9,4,5)"\n"Kd(4,24)K(5,56)A3(6,1,6)A(7,0,7)
F(13,6,7)L3(6,1280)F(10,4,6)F(14,5,6)L(6,1312)F(11,4,6)F(15,5,6)L3(6,1216)L3(7,1248)F(8,4,6)F(12,5,6)"\n"F(13,5,7)F(9,4,7)L3(4,1600)L(5,1632)A(6,1,4)
A(4,2,4)A(7,3,5)A(5,0,5)F(14,6,5)L(5,1664)A3(1,1,5)L(6,1696)A3(3,3,6)A3(0,0,6)"prefetcht0 0(%r10,%r11)\n"Kd(6,28)A(2,2,5)Ld(5,1504)F(10,4,7)F(15,1,0)F(11,2,3)L(1,1472)K(4,60)"prefetcht1 384(%rdx)\n""lea (%r10,%r11,2),%r10\n"
L3(3,1568)K(0,224)F(8,6,1)F(12,4,1)L(7,1536)K(2,196)F(13,4,5)F(9,6,5)F(10,6,7)K(1,228)F(15,4,3)F(11,6,3)Kd(3,192)F(14,4,7)L(4,-14528)L(5,-14496)
"add $-14336,%rdi\n"A3(7,2,4)A3(6,3,5)S(8,0)A(5,0,5)M(8,7,6)"add $128,%rcx\n"A(4,1,4)Lb(6,-128)L(7,-96)S(12,128)"add $256,%rdx\n"M(12,4,5)A(5,3,7)
A3(4,2,6)"movl $8,%eax\n"S(9,-224)M(9,4,5)Kd(4,0)K(5,32)A3(6,1,6)A(7,0,7)S(13,-96)M(13,6,7)L3(6,-256)S(10,-192)M(10,4,6)S(14,-64)M(14,5,6)L(6,-224)
S(11,-160)M(11,4,6)S(15,-32)M(15,5,6)L3(6,-320)L3(7,-288)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,64)L(5,96)A(7,3,5)A(6,1,4)A3(4,2,4)A(5,0,5)F(14,6,5)
L(5,128)A3(1,1,5)L(6,160)A3(3,3,6)A3(0,0,6)Kd(6,4)A(2,2,5)Ld(5,-32)F(10,4,7)F(15,1,0)F(11,2,3)L3(3,32)L(1,-64)K(4,36)K(0,104)F(8,6,1)F(12,4,1)L(7,0)
F(9,6,5)F(13,4,5)F(10,6,7)K(1,108)K(2,76)F(15,4,3)F(14,4,7)F(11,6,3)Kd(3,72)"decl %r9d\njne 4b\nret\n"
);
#define ACC_CODE ".p2align 7\n" NM ":\n""add $320,%rdi\n""push %rbx\n""push %rbp\n""mov 24(%rsp),%rbx\n""mov 32(%rsp),%rbp\n""mov 40(%rsp),%r10\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill 31,1,0xcc\n""1:\n" "movl $8,%eax\n"K(0,64)K(1,100)K(2,96)K(3,68)"2:\n" Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 12,1,0x90\n""3:\n" L3(4,1344)L3(5,1376)A3(6,1,4)A3(7,3,4)A(4,2,5)F(12,6,4)L3(4,1408)L3(6,1440)"prefetcht0 256(%rdx)\n"A(5,0,5)"prefetcht0 384(%rdx)\n"F(8,7,5)A(5,1,4)A3(7,2,6)A3(4,3,4)F(13,5,7)L(5,1312)Pb(8,0)A(7,0,6)Kd(6,24)F(9,4,7)L(4,1280)F(11,6,5)F(10,6,4)Kd(7,56)F(14,7,4)"prefetcht0 128(%rbx)\n"L3(4,1248)F(15,7,5)L(5,1216)F(9,6,4)F(8,6,5)L(6,1632)F(12,7,5)A(5,0,6)A3(6,2,6)F(13,7,4)L3(4,1600)"prefetcht0 320(%rdx)\n"A(7,3,4)F(10,7,5)A3(5,1,4)F(14,5,6)L(7,1664)L3(4,1696)A(5,1,7)A3(6,3,7)L(1,1504)P3(12,128)A(3,2,4)P(13,160)"prefetcht0 0(%rbx,%rbp)\n"K(7,60)A3(2,0,4)L(0,1472)F(12,7,0)Kd(4,28)F(8,4,0)L3(0,1568)P(14,192)F(15,5,3)X(3,12)F(11,4,0)Nb(5,32)P(10,64)W(8,0)Pd(9,32)F(9,4,1)F(13,7,1)W(9,32)N(1,0)W(12,1024)F(15,7,0)F(11,6,2)Nd(0,64)L(2,1536)"lea (%rbx,%rbp,2),%rbx\n"Xd(6,8)W(13,1056)"prefetcht0 448(%rdx)\n"U(8,1,6)U(9,5,6)F(10,4,2)F(14,7,2)U3(13,5,3)W(14,1088)W(10,64)U(10,0,6)P(15,224)U(12,1,3)N(4,96)U3(14,0,3)P3(11,96)W(15,1120)W(11,96)U3(11,4,6)U(15,4,3)"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""add $2048,%r10\n""decl %r9d\njne 1b\npop %rbp\npop %rbx\nret\n"
#define MV "vmovntps"
#define NM "p128_acc_nt"
__asm__(".text\n" ACC_CODE);
#undef MV
#undef NM
#define MV "vmovups"
#define NM "p128_acc"
__asm__(".section .text.rot,\"ax\",@progbits\n" ACC_CODE ".text\n");
#undef MV
#undef NM
#define P6_CODE ".p2align 7\n" NM ":\n""add $320,%rdi\n""push %rbx\n""push %rbp\n""mov 24(%rsp),%rbx\n""mov 32(%rsp),%rbp\n""mov 40(%rsp),%r11\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)"lea 68352(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill 60,1,0xcc\n""1:\n" "movl $8,%eax\n"K(0,100)K(1,96)K(2,64)K(3,68)"2:\n" Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 2,1,0x90\n""3:\n" L3(4,1344)A(5,3,4)L3(6,1376)A3(7,1,6)A3(6,2,6)A(4,0,4)F(8,5,6)F(12,4,7)L(6,1408)L3(5,1440)A(7,3,6)A(4,0,6)A(6,2,5)F(9,7,6)A(5,1,5)L3(6,1280)Kd(7,24)F(13,4,5)F(10,7,6)K(5,56)L3(4,1216)F(8,7,4)F(12,5,4)F(14,5,6)L3(6,1312)F(15,5,6)F(11,7,6)L(4,1248)F(13,5,4)"prefetcht0 256(%rdx)\n"L3(6,1632)F(9,7,4)A3(5,2,6)L3(4,1600)A3(7,3,4)A(6,1,6)F(10,7,5)A(5,0,4)F(14,5,6)L3(7,1696)K(4,60)A3(6,2,7)K(5,28)"prefetcht0 0(%rbx)\n"A(2,1,7)L3(1,1664)A(3,3,1)F(11,3,6)L3(6,1472)L3(3,1536)F(8,5,6)L(7,1504)A3(0,0,1)F(13,4,7)Pd(8,0)F(9,5,7)F(12,4,6)F(14,4,3)L3(1,1568)F(15,0,2)G(2,68512)G(6,68384)G(0,68352)A(7,0,8)Qd(8,0)F(10,5,3)"prefetcht0 0(%rbx,%rbp)\n"Pb(9,32)P(12,128)F(11,5,1)G(3,68480)A(5,0,8)Td(8,0)A(0,3,12)Q(12,128)V(5,0)A(5,6,9)Q(9,32)T(12,128)A(6,6,9)V(6,32)P(13,160)P(11,96)A(6,3,12)A(3,2,13)F(15,4,1)T(0,68480)G(0,68416)T(7,68352)P(10,64)A(1,0,10)G(4,68448)"prefetcht0 2304(%rdx)\n"Q(10,64)A(7,0,10)P(15,224)T(1,68416)T(5,68384)V(6,1024)A(0,4,11)G(6,68544)T(9,32)Q(13,160)A(1,2,13)Nb(2,32)T(13,160)"prefetcht0 384(%r10)\n"Q(11,96)A(5,4,11)V(1,1056)V(7,64)T(3,68512)Xd(4,12)"lea (%rbx,%rbp,2),%rbx\n"P3(14,192)T(0,68448)G(1,68576)A(3,6,14)A(7,1,15)N3(0,0)V(5,96)Q(15,224)U3(13,2,4)U(12,0,4)T(15,224)X(5,8)T(7,68576)Q(14,192)"\n"A(1,1,15)Td(11,96)U3(8,0,5)T(14,192)T(10,64)N(7,96)U(11,7,5)V(1,1120)Nd(1,64)A(0,6,14)U3(9,2,5)T(3,68544)U(10,1,5)U3(14,1,4)V(0,1088)U3(15,7,4)"add $-14336,%rdi\n" "add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""add $256,%r10\n""add $2048,%r11\n""decl %r9d\njne 1b\npop %rbp\npop %rbx\nret\n"
#define MV "vmovntps"
#define NM "p128_p6_nt"
__asm__(".text\n" P6_CODE);
#undef MV
#undef NM
#define MV "vmovups"
#define NM "p128_p6"
__asm__(".section .text.rot,\"ax\",@progbits\n" P6_CODE ".text\n");
#undef W
#undef V
#undef NM
#define MW_0 "vmovntps"
#define MW_32 MW_0
#define MW_64 "vmovups"
#define MW_1024 MW_0
#define MW_1056 MW_0
#define MW_1088 MW_64
#define MW_96 MW_64
#define MW_1120 MW_64
#define OW_0 "0"
#define OW_32 "32"
#define OW_64 "64"
#define OW_96 "-416"
#define OW_1024 "1024"
#define OW_1056 "1056"
#define OW_1088 "1088"
#define OW_1120 "608"
#define W(d,o) MW_##o " %ymm" #d "," OW_##o "(%r10)\n"
#define V(d,o) MW_##o " %ymm" #d "," OW_##o "(%r11)\n"
#define NM "p128_acc_w"
__asm__(".section .text.rot,\"ax\",@progbits\n" ACC_CODE ".text\n");
#undef NM
#define NM "p128_p6_w"
__asm__(".section .text.rot,\"ax\",@progbits\n" P6_CODE ".text\n");
#undef N
#undef O
#undef M
#undef K
#undef A
#undef P
#undef P3
#undef U3
void p128_storea(Qf_ ,Qf_ ,float*,Qf_ ,Qf_ ,Xf_,Qf_ ,long)__asm__("p128_store");
#define p128_store(B,N,C,NX,LD,I,P) p128_storea(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(Qf_ )(NX):(B),(NX)?(LD)*4L:0)
void p128_acca(Qf_ ,Qf_ ,float*,Qf_ ,Qf_ ,Xf_,Qf_ ,long,float*)__asm__("p128_acc");
#define p128_acc(B,N,C,D,NX,LD,I,P) p128_acca(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(Qf_ )(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_acc_nta(Qf_ ,Qf_ ,float*,Qf_ ,Qf_ ,Xf_,Qf_ ,long,float*)__asm__("p128_acc_nt");
#define p128_acc_nt(B,N,C,D,NX,LD,I,P) p128_acc_nta(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(Qf_ )(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_acc_wa(Qf_ ,Qf_ ,float*,Qf_ ,Qf_ ,Xf_,Qf_ ,long,float*)__asm__("p128_acc_w");
#define p128_acc_w(B,N,C,D,NX,LD,I,P) p128_acc_wa(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(Qf_ )(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_p6a(Qf_ ,Qf_ ,float*,Qf_ ,Qf_ ,Xf_,Qf_ ,long,float*)__asm__("p128_p6");
#define p128_p6(B,N,C,D,NX,LD,I,P) p128_p6a(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(Qf_ )(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_p6_nta(Qf_ ,Qf_ ,float*,Qf_ ,Qf_ ,Xf_,Qf_ ,long,float*)__asm__("p128_p6_nt");
#define p128_p6_nt(B,N,C,D,NX,LD,I,P) p128_p6_nta(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(Qf_ )(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_p6_wa(Qf_ ,Qf_ ,float*,Qf_ ,Qf_ ,Xf_,Qf_ ,long,float*)__asm__("p128_p6_w");
#define p128_p6_w(B,N,C,D,NX,LD,I,P) p128_p6_wa(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(Qf_ )(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
/* Large-sum check. The paired products (a+b)(c+d) are taken apart with the row sums of a_2k a_2k+1 and the column sums of b_2k b_2k+1, and their rounding error grows
 * with these sums. Entries that lean one way make the sums much larger than random signs do, and the result would miss the accuracy limit. KM keeps the largest magnitude of
 * all sums of the seven products (KX[0] rows, KX[1] columns); challenge_gemm then sends such inputs to the FP64 fallback. The idea guards kamenlevi's 1024 entry (#31375). */
static __m256i KX[2];
Xl_ Xd_((always_inline))void KM(int w,Qf_ x,int n){const __m256i m=_mm256_set1_epi32(0x7fffffff);__m256i t=KX[w];_Pragma("GCC unroll 4")for(int i=0;i<n;i +=8)t=_mm256_max_epu32(t,_mm256_and_si256(m,_mm256_load_si256((const __m256i*)(x + i))));KX[w]=t;}
static Xd_((noinline,cold))int big_sums(float ab){float u[16],a=0,b=0;_mm256_storeu_ps(u,_mm256_castsi256_ps(KX[0]));_mm256_storeu_ps(u + 8,_mm256_castsi256_ps(KX[1]));
for(int i=0;i<8;++i){a=u[i]>a?u[i]:a;b=u[8 + i]>b?u[8 + i]:b;}return !(a + b<=200.f*ab);}
Xl_ Xd_((always_inline))void v_add(float*d,Qf_ a,int n){for(int i=0;i<n;i +=8)Qo_(d + i,_mm256_add_ps(Qm_(d + i),Qm_(a + i)));}
Xl_ Xd_((always_inline))void v_sub(float*d,Qf_ a,int n){for(int i=0;i<n;i +=8)Qo_(d + i,Qs_(Qm_(d + i),Qm_(a + i)));}
Xl_ Xd_((always_inline))void v_fix(float*c,Qf_ n,Qf_ x){for(int r=0;r<2;++r){const V e=_mm256_broadcast_ss(x + r);_Pragma("GCC unroll 4")for(int i=0;i<32;i +=8)Qo_(c + 32*r + i,_mm256_add_ps(Qm_(c + 32*r + i),Qs_(Qm_(n + i),e)));}}
#define FINISH(...) do{if(w && j==96)p128_acc_w(__VA_ARGS__);else if(nt)p128_acc_nt(__VA_ARGS__);else p128_acc(__VA_ARGS__);}while(0)
static Xd_((Xk_,noclone,Xj_,optimize("O2")))void wino256(
Qe_ A,Qe_ B,Qg_ C){
const int h=H*256;
float*t11=SCR256.s.tmp,*t21=t11 + RT/4,*t22=t21 + RT/4;
const int w=((uintptr_t)C & 63)==32,nt=w||((uintptr_t)C & 63)==0;
KX[0]=KX[1]=_mm256_setzero_si256();
if(w){B +=8;C +=8;}
float*x1=SCR256.s.x1,*x5=SCR256.s.x5,*x7=SCR256.s.x7,*x12=SCR256.s.x12;
for(int j=96;j>=0;j -=32){
float*y=Y[j/32],*n=ny[j/32];
(w && j==96?first_copy_store_w:first_copy_store)(B + j,y,SCR256.s.n1[j/32],t11 + CP(j/32),NULL,SCR256.s.a12pack);
p128_store(y,SCR256.s.n1[j/32],t11 + CP(j/32),B + H + j,256,1,1);
(w && j==96?prep_b_t31_w:prep_b_t31)(B + H + j,y,SCR256.s.n5[j/32],SCR256.s.n7[j/32]);
p128_store(Bp,SCR256.s.n7[j/32],t21 + CP(j/32),j?B + j - 32:A + h + H + 64,256,0,0);
v_fix(t21 + CP(j/32),SCR256.s.n7[j/32],x7);
KM(1,SCR256.s.n1[j/32],32);KM(1,SCR256.s.n5[j/32],32);KM(1,SCR256.s.n7[j/32],32);
}
prep_ap2(A + h + H,A);
KM(0,xi,H);KM(0,x1,H);KM(0,x5,H);KM(0,x7,H);
#pragma GCC unroll 2
for(int r=0;r<H;r+=8){
V p=Qm_(xi+r)+Qm_(x1+r);
V q=Qm_(x5+r)+Qm_(x7+r);
Qo_(xi+r,p+q);
}
for(int j=96;j>=0;j -=32){
float*y=Y[j/32],*n=ny[j/32];
p128_store(y,SCR256.s.n5[j/32],t22 + CP(j/32),B + h + H + j,256,0,1);
v_fix(t22 + CP(j/32),SCR256.s.n5[j/32],x5);
#define SEED6 KM(1,n,32);v_add(n,SCR256.s.n1[j/32],32);v_add(n,SCR256.s.n5[j/32],32);v_add(n,SCR256.s.n7[j/32],32);
if(w && j==96){
first_xmo_p6_w(B + h + H + j,y,n,t11 + CP(j/32),C + h + H + j,A_str2);
SEED6
p128_p6_w(y,n,t11 + CP(j/32),C + h + H + j,j?Y[j/32 - 1]:A + H + 64,j?32:256,1,0);
}else if(nt){
first_xmo_p6_nt(B + h + H + j,y,n,t11 + CP(j/32),C + h + H + j,A_str2);
SEED6
p128_p6_nt(y,n,t11 + CP(j/32),C + h + H + j,j?Y[j/32 - 1]:A + H + 64,j?32:256,1,0);
}else{
first_xmo_p6(B + h + H + j,y,n,t11 + CP(j/32),C + h + H + j,A_str2);
SEED6
p128_p6(y,n,t11 + CP(j/32),C + h + H + j,j?Y[j/32 - 1]:A + H + 64,j?32:256,1,0);
}
v_add(t21 + CP(j/32),SCR256.s.n5[j/32],32);v_add(t21 + CP(j/32)+ 32,SCR256.s.n5[j/32],32);
}
pack_s4_a12(A + H);
KM(0,xi,H);KM(0,x12,H);
v_sub(xi,x7,H);v_add(x12,x1,H);
for(int j=0;j<H;j +=32){
if(w && j==96)first_copy_acc_w(B + h + H + j,Bp,ne_buf,t22 + CP(j/32),C + H + j,A_str2);
else if(nt)first_copy_acc_nt(B + h + H + j,Bp,ne_buf,t22 + CP(j/32),C + H + j,A_str2);
else first_copy_acc(B + h + H + j,Bp,ne_buf,t22 + CP(j/32),C + H + j,A_str2);
KM(1,ne_buf,32);v_sub(ne_buf,SCR256.s.n7[j/32],32);
FINISH(Bp,ne_buf,t22 + CP(j/32),C + H + j,j<96?B + h + H + j + 32:A + h + H,256,1,0);
}
prep_a_copy(A + h + H);
KM(0,xi,H);
x5[0]=x5[1]=0;v_sub(xi,x5,H);
for(int j=0;j<H;j +=32){
float*y=Y[j/32],*n=ny[j/32];
if(w && j==96)first_copy_acc_w(B + h + j,Bp,ne_buf,t11 + CP(j/32),C + j,SCR256.s.a12pack);
else if(nt)first_copy_acc_nt(B + h + j,Bp,ne_buf,t11 + CP(j/32),C + j,SCR256.s.a12pack);
else first_copy_acc(B + h + j,Bp,ne_buf,t11 + CP(j/32),C + j,SCR256.s.a12pack);
KM(1,ne_buf,32);v_add(ne_buf,SCR256.s.n1[j/32],32);
FINISH(Bp,ne_buf,t11 + CP(j/32),C + j,y,32,1,1);
prep_t4(Bp,y,n);
KM(1,n,32);
v_sub(n,SCR256.s.n5[j/32],32);
FINISH(y,n,t21 + CP(j/32),C + h + j,j<96?B + h + j + 32:NULL,j<96?256:0,0,0);
}
}
#endif
Xd_((hot,Xj_))void challenge_gemm(
Qe_ A,Qe_ B,Qg_ C,
int M,int N,int K){
#if defined(__x86_64__) && defined(__AVX2__)&& defined(__FMA__)
if(__builtin_expect(((M^256)|(N^256)|(K^256))!=0,0)){g4_fallback(A,B,C,M,N,K);return;}
__builtin_prefetch(A + 32896,0,3);
__builtin_prefetch(B + 32896,0,3);
const __m256 g=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
__m256 ma0=_mm256_setzero_ps(),ma1=ma0,ma2=ma0,ma3=ma0;
__m256 mb0=ma0,mb1=ma0,mb2=ma0,mb3=ma0;
#define FPK(M_,P_) M_=Qw_(M_,_mm256_and_ps(_mm256_loadu_ps(P_),g))
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static int hp_done;
if(__builtin_expect(!hp_done,0)){
hp_done=1;
madvise(&SCR256,sizeof(SCR256),MADV_HUGEPAGE);
madvise(&SCR256,sizeof(SCR256),23);
madvise(&SCR256,sizeof(SCR256),25);
}
#endif
ma0=prep_ap1(A,A + 32768);
#pragma GCC unroll 8
for(int j=0;j<256;j +=32){
FPK(ma0,A + j);FPK(ma1,A + j + 8);
FPK(ma2,A + j + 16);FPK(ma3,A + j + 24);
}
#pragma GCC unroll 4
for(int j=0;j<256;j +=32){
FPK(mb0,B + j);FPK(mb1,B + j + 8);
FPK(mb2,B + j + 16);FPK(mb3,B + j + 24);
FPK(mb0,B + 65280 + j);FPK(mb1,B + 65280 + j + 8);
FPK(mb2,B + 65280 + j + 16);FPK(mb3,B + 65280 + j + 24);
}
#undef FPK
__m256 p=Qw_(Qw_(ma0,ma1),Qw_(ma2,ma3));
__m256 q=Qw_(Qw_(mb0,mb1),Qw_(mb2,mb3));
__m256 r=Qw_(_mm256_unpacklo_ps(p,q),_mm256_unpackhi_ps(p,q));
__m128 t=_mm_max_ps(_mm256_castps256_ps128(r),_mm256_extractf128_ps(r,1));
t=_mm_max_ps(t,_mm_movehl_ps(t,t));
Xf_ long w=(Xf_ long)_mm_cvtsi128_si64(_mm_castps_si128(t));
unsigned e=(unsigned)w>>23,f=(unsigned)(w>>55);
if(__builtin_expect(e - f + 3u>6u||e - 64u>122u||f - 64u>122u,0)){g4_fallback(A,B,C,M,N,K);return;}
wino256(A,B,C);
_mm_sfence();
if(__builtin_expect(big_sums(_mm_cvtss_f32(t)*_mm_cvtss_f32(_mm_shuffle_ps(t,t,1))),0))g4_fallback(A,B,C,M,N,K);
return;
#endif
g4_fallback(A,B,C,M,N,K);
}