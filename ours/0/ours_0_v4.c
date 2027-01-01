/* AutoPrize General board by coderyaz856 (MIT). This is entry #35540 by isultanov (after SohaibAli9 #34898) with two changes. For K >= 100 the guard also tests the largest pair sums (tp_ and gk_), because entries that lean one way miss the accuracy limit in the base entry; the idea is kamenlevi's (#31375).
 * The work areas for 31, 45 and 50 cubed start at other places
 * in the page (3328, 3072 and 1152 bytes past C), picked from 32 places each, timed on Zen 3. Arithmetic, order of operations and guards are that entry's; results are bit-identical. Credits follow. */
/* Every other earlier entry credited in the direct source (all MIT): #2589 #3033 #3119 #3541 #7467 #8776 #12473 #13816 #14361 #16887 #16920 #24930 #26112 #26133 #26153 #26208 #26239 #26240 #26250 #26286 #26291 #26336 #26526 #26574 #26717 #26769 #27165 #27188 #27305 #28123 #30463 #30562 #30850 #31473 #33852 #34087 #34140 #34540 #34542 */
/* Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan).; Copyright (c) 2026 SohaibAli9), 2026-12-27. Changes to n0_general_v2:; Copyright (c) 2026 SohaibAli9), 2026-12-27. Changes to n0_general_w4:; Copyright (c) 2026 SohaibAli9): */
/* paired-steps-shapes-42: single precision C = A * B for the General shapes, for Zen 3. tcb_dna, 2026-12-23.
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 tcb_dna and the AutoPrize contributors named here.
 * Two direct depth steps and one pair (a1+b2)(a2+b1) per group, order of the 2 by 32 tile and layout of the packed B: from the N128 kernel
 * autoprize #13816 by apullin with changes by tcb_dna, #16887 by Lexovian and #24930 by SohaibAli9 (MIT). Tiles for 7, 13, 15 and 23 cubed: tcb_dna.
 * B read in place at 48x48x100 and 128x16x128, sums of A 16 rows at a time, jumps between groups, order of the direct 2 by 32 tile: from #26112 by SohaibAli9 (MIT).
 * Rows 5, 5, 5 at 15 cubed: as #26153 by Lexovian (MIT).
 * Packing, first rows and column sums in one pass at 31, 45, 50 and 63 cubed, panels of 16 columns at 48x48x100 and 50 cubed: ideas from #26208 by saatvik-viniak and #26133 by SohaibAli9 (MIT).
 * 50 and 100 cubed: the complete paths of #26239 by saatvik-viniak (MIT), also in #26286 by Lexovian (MIT); credits there.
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
SOFTWARE. */
#include<immintrin.h>
#include<stdint.h>
#include<string.h>
#define Qf_ const float*
#define Qv_ _mm256_set1_ps
#define Qz_ _mm256_unpackhi_ps
#define Xd_ __attribute__
#define Ja _mm256_shuffle_ps
#define Jb _mm256_loadu_ps
#define Jc _mm256_fmadd_ps
#define Jd _mm256_zextps128_ps256
#define Je _mm256_add_ps
#define Jf _mm256_unpacklo_ps
#define Jg _mm_loadu_ps
#define Jh _mm256_setzero_ps
#define Ji _mm256_permute2f128_ps
#define Jj _mm256_mul_ps
#define Jk _mm256_storeu_ps
#define Jl _mm256_castpd_ps
#define Jn always_inline
#define U1 _Pragma("GCC unroll 1")
#define U2 _Pragma("GCC unroll 2")
#define U3 _Pragma("GCC unroll 3")
#define U4 _Pragma("GCC unroll 4")
#define U6 _Pragma("GCC unroll 6")
#define U8 _Pragma("GCC unroll 8")
#define Fm Jc
#define Fn _mm256_fnmadd_ps
#define Lu Jb
#define La _mm256_load_ps
#define Zs Jh
#define Sa _mm256_store_ps
#define Lo _mm256_castps256_ps128
#define Hi _mm256_extractf128_ps
#define Zx Jd
typedef __m256 V;typedef long L;typedef signed char G;
#define AI Xd_((Jn))static inline
#define NI Xd_((used,noinline,noclone,no_reorder,aligned(64)))static
#define NG(n) __asm__(".p2align 12;.skip " #n);NI
#define GA Qf_ a,Qf_ b,float*c
#define PSBIAS 0x31800000u
#define PSMIN (0x3d800000u-PSBIAS)
#define PSMAX (0x42800000u-PSBIAS)
#define GZ _mm256_setzero_si256()
#define GD(x,h,M,N,K) if(__builtin_expect(!gk_(x,h,a,b,K),0)){if(M==48||M==16||M==128)_mm_sfence();fl(a,b,c,M,N,K);}
AI __m256i gm_(__m256i m,Qf_ p){return _mm256_max_epu32(m,_mm256_sub_epi32(_mm256_and_si256(_mm256_set1_epi32(0x7fffffff),_mm256_loadu_si256((const __m256i*)p)),_mm256_set1_epi32(PSBIAS)));}
AI __m256i gd51d_(__m256i m,Qf_ p,int n){__m256i q=GZ;int i=0;for(;i<n-16;i+=16){m=gm_(m,p+i);q=gm_(q,p+i+8);}for(;i<n-8;i+=8)m=gm_(m,p+i);return _mm256_max_epu32(gm_(m,p+n-8),q);}
/* lower bound of the largest |entry|: the first 32 entries */
AI float tp_(Qf_ p){__m256i s=_mm256_set1_epi32(0x7fffffff),m=GZ;for(int i=0;i<32;i+=8)m=_mm256_max_epi32(m,_mm256_and_si256(s,_mm256_loadu_si256((const __m256i*)(p+i))));
__m128i v=_mm_max_epi32(_mm256_castsi256_si128(m),_mm256_extracti128_si256(m,1));v=_mm_max_epi32(v,_mm_shuffle_epi32(v,78));v=_mm_max_epi32(v,_mm_shuffle_epi32(v,177));return _mm_cvtss_f32(_mm_castsi128_ps(v));}
/* the pair sums must be in range and near each other; with 50 or more pairs per sum they must also be at most 20 max|A| max|B|: inputs that lean one way have
   larger sums, and rounding then costs more than the accuracy limit allows. Random inputs of mean zero stay below 20. */
AI int gk_(__m256i x,__m256i e,Qf_ a,Qf_ b,int K){__m256i t=_mm256_max_epu32(_mm256_unpacklo_epi32(x,e),_mm256_unpackhi_epi32(x,e));__m128i v=_mm_max_epu32(_mm256_castsi256_si128(t),_mm256_extracti128_si256(t,1));
v=_mm_max_epu32(v,_mm_shuffle_epi32(v,78));uint64_t w=_mm_cvtsi128_si64(v);uint32_t X=w,E=w>>32;return X-E+0x03000000u<=0x06000000u&&X-PSMIN<PSMAX-PSMIN&&(K<100||_mm_cvtss_f32(_mm_castsi128_ps(_mm_cvtsi32_si128((X>E?X:E)+PSBIAS)))<=20.f*tp_(a)*tp_(b));}
Xd_((noinline,noclone,no_reorder,section(".text.unlikely")))static void fl(Qf_ a,Qf_ b,float*c,L M,L N,L K);
static float RW[73728]Xd_((aligned(4096)));
static inline Xd_((Jn))unsigned hb(Qf_ p){size_t x=(size_t)p>>15;return 1u<<((x^x>>5)&31);}
static inline Xd_((Jn))float*pk(Qf_ a,long m,Qf_ b,long n,Qf_ c,long l,long d){unsigned h=hb(a)|hb(a+m-1)|hb(b)|hb(b+n-1)|hb(c)|hb(c+l-1);
if(m>8192)h|=hb(a+m/2);if(n>8192)h|=hb(b+n/2);if(l>8192)h|=hb(c+l/2);float*o=(float*)(((size_t)RW+32767)&~(size_t)32767),*p=d>0?o:o+57344;
_Pragma("GCC unroll 1")for(int k=0;k<8;k++,p+=d)if(!(h&hb(p)))return p;return o;}
#define HH(a,b)Je(Jf(a,b),Qz_(a,b))
#define H2(a,b)Je(Ja(a,b,0x44),Ja(a,b,0xee))
#define XI1(R,a,x,K){V v[8];_Pragma("GCC unroll 8")for(int t=0;t<8;t++)v[t]=R((a)+t*(K));V p=H2(HH(v[0],v[1]),HH(v[2],v[3])),q=H2(HH(v[4],v[5]),HH(v[6],v[7]));V z_=Je(Ji(p,q,0x20),Ji(p,q,0x31));Jk(x,_mm256_xor_ps(z_,Qv_(-0.f)));}
#define LU Jb
static const __m256i m7_={-1,-1,-1,0xffffffff};
__asm__(".text;.p2align 12;.skip 320");
__asm__(".text\n"
".altmacro;.macro a12 o;.p2align 12;.skip \\o;.endm;.macro KM GG,ZZ;kg=(\\GG)-(\\GG)/4*4;.if (\\GG)==24;kq=96+\\ZZ;.elseif \\ZZ<2;kq=(\\GG)/4*16+kg+kg/2*2+2*\\ZZ;.else;kq=(\\GG)/4*16+6+2*kg+\\ZZ;.endif;.endm;.macro KZ BB,ZZ;g=s-(\\BB);ok=(g>=0)&(g<NG);.if SQ;kk=g*4+\\ZZ-kb;.if HG*(\\ZZ<2);.if g==NG-1;ok=0;.endif;.endif;.endif;.endm;.macro B BB,ZZ,VV,DD;KZ \\BB,\\ZZ;.if ok;vmovups kk*PS+32*\\VV(%rsi),%ymm\\DD;.endif;.endm;.macro A BB,ZZ,RR,DD;KZ \\BB,\\ZZ;.if ok;.if SQ;KM %g,\\ZZ;kk=kq-kb;.endif;vbroadcastss kk*4-128(%r\\RR),%ymm\\DD;.if PA*(((kk+kb)&15)==0);prefetcht0 kk*4-128+PA(%r\\RR);.endif;.endif;.endm;.macro P BB,DD,XX,YY;KZ \\BB,0;.if ok;vaddps %ymm\\YY,%ymm\\XX,%ymm\\DD;.endif;.endm;.macro F BB,ZZ,DD,XX,YY;KZ \\BB,\\ZZ;.if ok;vfmadd231ps %ymm\\YY,%ymm\\XX,%ymm\\DD;.endif;.endm;.macro U0 NN,DD,RR;.if s==\\NN;vmovups \\DD(%rsi),%ymm\\RR;.endif;.endm;.macro U1 NN,DD,GG,RR;.if s==\\NN;vbroadcastss \\DD(%r\\GG),%ymm\\RR;.endif;.endm;.macro U2 NN,AA,BB,CC;.if s==\\NN;vfmadd231ps %ymm\\AA,%ymm\\BB,%ymm\\CC;.endif;.endm;.macro U3 NN,RR,DD;.if s==\\NN;vmovups %ymm\\RR,\\DD(%rdx);.endif;.endm;.macro U4 NN,DD,RR;.if s==\\NN;vmovups \\DD(%rcx),%ymm\\RR;.endif;.endm;.macro U5 NN,DD,RR;.if s==\\NN;vbroadcastss \\DD(%r8),%ymm\\RR;.endif;.endm;.macro U6 NN,AA,BB,CC;.if s==\\NN;vaddps %ymm\\AA,%ymm\\BB,%ymm\\CC;.endif;.endm;.macro XQa RR,UU;vbroadcastss \\RR*SA+4*i(%rdi),%ymm\\UU;.endm;.macro XQf AA,UU,XX;vfmadd231ps %ymm\\XX,%ymm\\UU,%ymm\\AA;.endm;.macro XQz NN;vxorps %xmm\\NN,%xmm\\NN,%xmm\\NN;.endm;.macro XQs AA,OO,BB;vmovups %ymm\\AA,\\OO(%\\BB);.endm;.macro XRv ZZ,VV,XX,NN;vmovups i*SB+32*\\VV(%rsi),%ymm\\XX;vmovaps %ymm\\XX,x\\ZZ\\()_\\VV+128*(gg-gg/4*4)*4(%r8);r=0;.rept HR;XQf %(r*VR+\\VV),%(HR*VR+VR+r),\\XX;r=r+1;.endr;.if \\ZZ==1;vfnmadd231ps x0_\\VV+128*(gg-gg/4*4)*4(%r8),%ymm\\XX,%ymm\\NN;.endif;.endm;.macro XRz ZZ;KM gg,\\ZZ;i=kq-ko;r=0;.rept HR;XQa %r,%(HR*VR+VR+r);r=r+1;.endr;v=0;.rept VR;XRv \\ZZ,%v,%(HR*VR+VR+HR),%(HR*VR+v);v=v+1;.endr;.endm;.macro Ssv3;F 1,0,7,9,10;U3 28,7,496;B 0,2,-8,14;B 0,2,-7,9;B 0,2,-6,13;A 0,2,10,12;B 0,2,-5,10;U4 25,96,9;F 0,2,0,9,11;U3 26,1,32;F 0,2,4,12,9;F 0,2,5,10,12;F 0,2,1,10,11;F 0,2,2,14,11;F 0,2,6,12,14;A 0,1,di,10;A 0,0,10,9;F 0,2,3,13,11;F 0,2,7,12,13;U6 26,13,11,2;B 0,0,4,15;U3 25,3,96;A 0,0,di,11;B 0,1,1,12;P 0,13,10,15;U3 25,2,64;P 0,14,11,12;F 0,0,0,14,13;B 0,0,6,14;P 0,13,9,12;P 0,12,8,15;U6 27,13,14,1;B 0,1,3,15;F 0,0,4,12,13;P 0,13,10,14;P 0,12,11,15;F 0,0,1,12,13;A 0,3,di,12;A 0,3,10,13;P 0,14,8,14;P 0,15,9,15;F 0,0,5,15,14;B 0,3,-4,15;B 0,3,-3,14;U6 25,13,8,0;F 0,3,2,14,12;U6 29,10,9,7;F 0,3,6,14,13;F 0,3,3,15,12;F 0,3,7,15,13;U5 25,12,10;B 0,3,-2,14;B 0,3,-1,15;U6 25,13,9,3;F 0,3,4,14,13;F 0,3,0,14,12;F 0,3,5,15,13;F 0,3,1,15,12;B 0,1,8,14;B 0,0,13,13;P 0,12,11,14;P 0,15,10,13;U3 24,0,0;F 0,0,2,15,12;P 0,14,9,14;B 0,0,14,12;B 0,1,11,15;P 0,13,8,13;U3 25,5,432;U6 27,10,14,5;P 0,10,10,12;U3 24,4,400;U6 31,10,11,6;P 0,11,11,15;F 0,0,6,13,14;U5 24,8,13;U6 26,10,8,4;F 0,0,3,11,10;U4 24,64,11;P 0,9,9,15;U4 24,32,14;U3 24,6,464;P 0,10,8,12;U4 24,0,8;A -1,1,10,8;A -1,2,di,11;.endm;HG=0;NG=25;PS=128;PA=800;SQ=1;kb=0;.p2align 6;sv3:;pushq %rbx;addq $128,%rdi;leaq 400(%rdi),%r10;vmovups 0(%rcx),%ymm8;vmovups 32(%rcx),%ymm9;vmovups 64(%rcx),%ymm10;vmovups 96(%rcx),%ymm11;vbroadcastss 0(%r8),%ymm12;vaddps %ymm12,%ymm8,%ymm0;vaddps %ymm12,%ymm9,%ymm1;vaddps %ymm12,%ymm10,%ymm2;vaddps %ymm12,%ymm11,%ymm3;vbroadcastss 4(%r8),%ymm12;vaddps %ymm12,%ymm8,%ymm4;vaddps %ymm12,%ymm9,%ymm5;vaddps %ymm12,%ymm10,%ymm6;vaddps %ymm12,%ymm11,%ymm7;.p2align 6;1:;s=-1;.rept 2;Ssv3;s=s+1;.endr;movl $5,%ebx;.p2align 6;2:;.rept 4;Ssv3;s=s+1;.endr;addq $64,%rdi;addq $64,%r10;addq $2048,%rsi;decl %ebx;jnz 2b;kb=80;s=21;.rept 11;Ssv3;s=s+1;.endr;addq $480,%rdi;addq $480,%r10;addq $-10240,%rsi;addq $800,%rdx;addq $8,%r8;decq %r9;jnz 1b;popq %rbx;vzeroupper;ret;HR=2;VR=4;PS=128;SB=400;SA=400;x2_0=32;x2_1=96;x2_2=0;x2_3=64;x3_0=320;x3_1=352;x3_2=288;x3_3=256;x0_0=128;x1_0=160;x0_1=192;x1_1=224;x0_2=416;x1_2=384;x0_3=448;x1_3=480;sv4:;n=0;.rept HR*VR+VR;XQz %n;n=n+1;.endr;ko=0;movl $6,%eax;.p2align 5;8:;gg=0;.rept 4;XRz 0;XRz 1;XRz 2;XRz 3;gg=gg+1;.endr;addq $16*SB,%rsi;addq $64,%rdi;addq $16*PS,%r8;decl %eax;jnz 8b;gg=24;ko=96;XRz 0;XRz 1;XRz 2;XRz 3;n=0;.rept VR;XQs %(HR*VR+n),%(32*n),rcx;n=n+1;.endr;n=0;.rept HR*VR;XQs %n,%(n/VR*SB+(n-n/VR*VR)*32),rdx;n=n+1;.endr;ret\n"
);
extern void sv4(Qf_ a,Qf_ b,float*c,float*eta,float*d);
__asm__(".noaltmacro\n");
typedef void PF(Qf_ ,Qf_ ,float*,float*,L,float*);extern PF w50,f128,f128n,f128s;extern void f5(Qf_ ,float*,float*,V*);
extern void sv3(Qf_ a,Qf_ b,float*c,Qf_ eta,Qf_ xi,long n);
__asm__("a12 3072");
#define J2(a,b)_mm256_insertf128_ps(_mm256_castps128_ps256(a),b,1)
extern void f3(float*,Qf_ ,float*,V*);
NI void g100_100_100(GA){float*P=pk(a,10000,b,10000,c,10000,-8192),*e=P+224,*x=P+512;V*D=(V*)(P+7168);Qf_ r=b+96;
#define L2(p,q)J2(Jg(p),Jg(q))
#define T4(a,b,c,d,o){V l=Jf(a,b),h=Qz_(a,b),m=Jf(c,d),n=Qz_(c,d);(o)[0]=Ja(l,m,68);(o)[1]=Ja(l,m,238);(o)[2]=Ja(h,n,68);(o)[3]=Ja(h,n,238);}
_Pragma("GCC unroll 12")for(int k=0;k<12;k++,r+=800)T4(L2(r,r+400),L2(r+100,r+500),L2(r+200,r+600),L2(r+300,r+700),D+4*k)
for(int k=0;k<4;k++)D[48+k]=_mm256_broadcast_ps((const __m128*)(r+k*100));
f3(x,a,c+96,D);
U3 for(int j=0;j<96;j+=32,e+=32){sv4(a,b+j,c+j,e,P+1040);sv3(a+200,P+1040,c+200+j,e,x+2,49);}GD(gd51d_(GZ,x,100),gd51d_(GZ,P+224,96),100,100,100)}
__asm__("a12 832");
#define HP(q)_mm_loadh_pi(_mm_castpd_ps(_mm_load_sd((const double*)(r+(q)))),(const __m64*)(r+(q)+50))
NI void g50_50_50(GA){float*P=(RW+(((L)c+1152&4032)>>2));V*D=(V*)(P+256);Qf_ r=b+48;
U6 for(int k=0;k<6;k++,r+=400){V l=J2(HP(0),HP(200)),h=J2(HP(100),HP(300));D[2*k]=Ja(l,h,0x88);D[2*k+1]=Ja(l,h,0xdd);}
D[12]=Jl(_mm256_permute4x64_pd(_mm256_castps_pd(Zx(HP(0))),0x50));D[13]=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,2,2,1,1,3,3));
f5(a,P+512,c+48,D);__m256i h=GZ;U3 for(int j=0;j<48;j+=16){w50(a,b+j,c+j,P+1040,32,P+512);h=gd51d_(h,P+496,16);}GD(gd51d_(GZ,P+512,50),h,50,50,50)}
__asm__(".p2align 12\n");
static Xd_((used))float W[6528]Xd_((aligned(4096)));
extern PF w31;
#define HB(a,b)Je(Ja(a,b,0x4e),_mm256_blend_ps(a,b,0xcc))
AI void x31(Qf_ a,float*x){V v[4],p,q;U4 for(int t=0;t<4;t++,a+=31){V m=Jj(LU(a),LU(a+16)),n=Jj(LU(a+124),LU(a+140));v[t]=Je(Ji(m,n,0x21),_mm256_blend_ps(m,n,0xf0));}
p=HB(v[0],v[1]);q=HB(v[2],v[3]);Jk(x,_mm256_xor_ps(Je(Ja(p,q,0x88),Ja(p,q,0xdd)),Qv_(-0.f)));}
NG(512)void g31_31_31(GA){float*w=W+(((L)c+3328&4032)>>2),*x=w+1088;x31(a,x);x31(a+248,x+8);x31(a+496,x+16);x31(a+713,x+23);
w31(a,b,c,w,32,x);__m256i h=gd51d_(GZ,x-16,16);w31(a,b+16,c+16,w,28,x);h=gd51d_(h,x-16,16);GD(gd51d_(GZ,x,31),h,31,31,31)}
extern void t63x(Qf_ a,Qf_ bp,float*c,Qf_ eta,Qf_ xi,long n);extern void sw63(Qf_ a,Qf_ b,float*c,float*eta,float*d);
AI V rq63(Qf_ a){return Fm(LU(a),LU(a+15),Jj(_mm256_and_ps(LU(a+8),_mm256_castsi256_ps(m7_)),LU(a+23)));}
NG(2304)void d51d63_63_63(GA){float*P=pk(a,3969,b,3969,c,3969,-8192);for(L i=3;i<63;i+=8){if(i>55)i=55;XI1(rq63,a+i*63,P+64+i,63)}
float*e=P+224;U4 for(L j=0;j<63;j+=16,e+=16){if(j>47)j=47;sw63(a,b+j,c+j,e,P+1040);t63x(a+189,P+1040,c+189+j,e,P+64+3,15);}GD(gd51d_(GZ,P+67,60),gd51d_(GZ,P+224,64),63,63,63)}
__asm__("a12 896");
extern void t48(Qf_ ,Qf_ ,float*,Qf_ ,Qf_ ,long);
typedef void P3(Qf_ ,Qf_ ,Qf_ ,float*,Qf_ ,Qf_ );
extern P3 t48_3n,t48_3s,t48_3u;
AI V rs48(Qf_ a){return Jc(Jb(a),Jb(a+8),Jc(Jb(a+32),Jb(a+40),Jc(Jb(a+64),Jb(a+72),Jj(Zx(_mm_load_ss(a+96)),Zx(_mm_load_ss(a+97))))));}
AI void x3_48(Qf_ a,float*d,float*x){Qf_ p=a+34;V s[3],nz=Qv_(-0.f);U3 for(L r=0;r<3;r++){Qf_ q=p+r*100;V z0=Fn(Lu(q),Lu(q+33),Jj(_mm256_xor_ps(Lu(q+8),nz),Lu(q+41)));V z1=Fn(Lu(q+16),Lu(q+49),Fn(Lu(q+24),Lu(q+57),Zx(_mm_mul_ss(_mm_xor_ps(_mm_load_ss(q+32),_mm_set_ss(-0.f)),_mm_load_ss(q+65)))));s[r]=Je(z0,z1);}V h=H2(HH(s[0],s[1]),HH(s[2],Zs()));_mm_storeu_ps(x,_mm_add_ps(Lo(h),Hi(h,1)));U8 for(L i=0;i<64;i+=8){V y=Lu(p+100+i);Sa(d+i,_mm256_sub_ps(y,Lu(p+i)));Sa(d+72+i,_mm256_sub_ps(Lu(p+200+i),y));}__m128 y=_mm_loadl_pi(_mm_setzero_ps(),(const __m64*)(p+164));_mm_storel_pi((__m64*)(d+64),_mm_sub_ps(y,_mm_loadl_pi(_mm_setzero_ps(),(const __m64*)(p+64))));_mm_storel_pi((__m64*)(d+136),_mm_sub_ps(_mm_loadl_pi(_mm_setzero_ps(),(const __m64*)(p+264)),y));}
NG(2048)void g48_48_100(GA){float*P=pk(a,4800,b,4800,c,2304,-8192),*e=P+224,*x=P+64;V ev[6],fv[6];U6 for(L j=0;j<6;j++)ev[j]=fv[j]=Zs();
if(!(((L)b|(L)c)&63)){
U1 for(int i=0;i<48;i+=8)XI1(rs48,a+i*100,x+i,100)
U1 for(int g=0;g<96;g+=32)U1 for(int k=0;k<8;k+=2){Qf_ r0=b+48*(g+k),*r1=r0+48;U6 for(L j=0;j<6;j++){ev[j]=Fn(Lu(r0+8*j),Lu(r0+384+8*j),ev[j]);fv[j]=Fn(Lu(r1+8*j),Lu(r1+384+8*j),fv[j]);}}
Qf_ q=b+4608;U6 for(L j=0;j<6;j++)Sa(e+8*j,Je(ev[j],Fn(Lu(q+8*j),Lu(q+48+8*j),fv[j])));
U1 for(int j=0;j<48;j+=16)t48(a,b+j,c+j,e+j,x,12);
}else{
float*d=P+512;U1 for(L k=34;k<66;k+=2){Qf_ p0=b+48*k,*p1=p0+48;U6 for(L j=0;j<6;j++){ev[j]=Fn(Lu(p0+8*j),Lu(p0+1584+8*j),ev[j]);fv[j]=Fn(Lu(p1+8*j),Lu(p1+1584+8*j),fv[j]);}}
Qf_ p0=b+3168;U6 for(L j=0;j<6;j++)Sa(e+8*j,Je(ev[j],Fn(Lu(p0+8*j),Lu(p0+1584+8*j),fv[j])));
L ca=(L)c&63;Qf_ ai=a;float*ci=c;
if(!ca){U1 for(L i=0;i<48;i+=3,ai+=300,ci+=144){x3_48(ai,d,x+i);t48_3n(ai,d,b,ci,x+i,e);}}
else if(ca==32){U1 for(L i=0;i<48;i+=3,ai+=300,ci+=144){x3_48(ai,d,x+i);t48_3s(ai,d,b,ci,x+i,e);}}
else{U1 for(L i=0;i<48;i+=3,ai+=300,ci+=144){x3_48(ai,d,x+i);t48_3u(ai,d,b,ci,x+i,e);}}
}
GD(gd51d_(GZ,x,48),gd51d_(GZ,e,48),48,48,100)}
__asm__("a12 3072");
void g23(GA);
void g15_15_15(GA);
void g13_13_13(GA);
extern void t45x(Qf_ a,Qf_ bp,float*c,Qf_ eta,Qf_ xi,long n);
extern void sw45(Qf_ a,Qf_ b,float*c,float*eta,float*d);
static const __m128i m3_={-1,0xffffffff};
AI V rq45(Qf_ a){return Jc(Jd(Jg(a+8)),Jd(_mm_and_ps(Jg(a+19),_mm_castsi128_ps(m3_))),Jj(LU(a),LU(a+11)));}
NG(2048)void d51d45_45_45(GA){float*P=(RW+(((L)c+3072&4032)>>2));float e[16]Xd_((aligned(64)));for(int i=5;i<45;i+=8)XI1(rq45,a+i*45,P+64+i,45)
__m256i h=GZ;U3 for(int j=0;j<45;j+=16){if(j>29)j=29;sw45(a,b+j,c+j,e,P+1040);t45x(a+225,P+1040,c+225+j,e,P+64+5,10);h=gd51d_(h,e,16);}GD(gd51d_(GZ,P+69,40),h,45,45,45)}
AI V r16_128_128(Qf_ a){V s;s=Jj(Jb(a+0),Jb(a+8));s=Jc(Jb(a+32),Jb(a+40),s);s=Jc(Jb(a+64),Jb(a+72),s);s=Jc(Jb(a+96),Jb(a+104),s);return s;}
typedef void P16(Qf_ ,Qf_ ,float*,float*);
extern P16 p16r,p16n,p16w,p16s,p16rs;
AI V r16w(Qf_ a){return Fm(Lu(a),Lu(a+8),Fm(Lu(a+16),Lu(a+24),Fm(Lu(a+32),Lu(a+40),Jj(Lu(a+48),Lu(a+56)))));}
NI void sg16(Qf_ a,Qf_ b,float*c){float*P=pk(a,2048,b,16384,c,2048,-8192);XI1(r16w,a,P+1008,128)XI1(r16w,a+1024,P+1016,128)__m256i h=GZ;L ca=(L)c&63,z=((L)b&63)==32&&!(ca&31)?8:0;P16*f=(ca&31)?p16w:((ca^((L)z<<2))?p16s:p16n),*fr=(ca==32)?p16r:p16rs;U4 for(L j=z;j<128;j+=32){(j==104?fr:f)(a,b+j,c+j,P);h=gd51d_(h,P+864,32);}GD(gd51d_(GZ,P+1008,16),h,16,128,128)}
AI void quarter_cols(Qf_ b,float*e){V x[4],y[4];U4 for(int i=0;i<4;i++)x[i]=y[i]=Zs();U8 for(int j=0;j<8;j++)U4 for(int i=0;i<4;i++){Qf_ r=b+16*(32*i+j);x[i]=Fn(Lu(r),Lu(r+128),x[i]);y[i]=Fn(Lu(r+8),Lu(r+136),y[i]);}Sa(e,Je(Je(x[0],x[2]),Je(x[1],x[3])));Sa(e+8,Je(Je(y[0],y[2]),Je(y[1],y[3])));}
__asm__("a12 1472");
NI void sg128(Qf_ a,Qf_ b,float*c){float*P=pk(a,16384,b,2048,c,2048,-8192);V v[4];U4 for(int t=0;t<4;t++)v[t]=r16_128_128(a+128*t);V p=H2(HH(v[0],v[1]),HH(v[2],v[3]));Sa(P+512,Je(p,Ji(p,p,1)));Sa(P+472,_mm256_castsi256_ps(_mm256_set1_epi32(PSBIAS)));Sa(P+480,_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));Sa(P+488,Zs());quarter_cols(b,P+496);
(((L)c&63)==32?f128s:(L)c&63?f128:f128n)(a,0,c,(float*)b,32,P+512);
GD(_mm256_castps_si256(La(P+488)),gd51d_(GZ,P+496,16),128,16,128)}
Xd_((noinline,noclone,no_reorder,section(".text.unlikely")))static void fl(Qf_ a,Qf_ b,float*c,L M,L N,L K){if(M<=0||N<=0)return;for(L i=0;i<M;i++)for(L j=0;j<N;j+=8){L n=N-j<8?N-j:8;
if(n==8){__m256d v0=_mm256_setzero_pd(),v1=v0;for(L k=0;k<K;k++){float av=a[i*K+k];if(av!=0.0f){__m256d w=_mm256_set1_pd((double)av);v0=_mm256_fmadd_pd(w,_mm256_cvtps_pd(_mm_loadu_ps(b+k*N+j)),v0);v1=_mm256_fmadd_pd(w,_mm256_cvtps_pd(_mm_loadu_ps(b+k*N+j+4)),v1);}}_mm_storeu_ps(c+i*N+j,_mm256_cvtpd_ps(v0));_mm_storeu_ps(c+i*N+j+4,_mm256_cvtpd_ps(v1));}
else{double s[8]={0};for(L k=0;k<K;k++){double av=(double)a[i*K+k];if(av!=0.0)for(L t=0;t<n;t++)s[t]+=av*(double)b[k*N+j+t];}for(L t=0;t<n;t++)c[i*N+j+t]=(float)s[t];}}}
__asm__(".section .rodata.cst8,\"aM\",@progbits,8\n.p2align 3\n.Lg23c:.long 0x7fffffff,0x31800000\n.text\n");
__asm__(".altmacro\n");
__asm__(
".macro A2 BB,ZZ,RR,DD;KZ \\BB,\\ZZ;.if ok;vbroadcastss ((\\ZZ)*GD+HG*(\\ZZ/3)+g-kb/4)*4-128(%r\\RR),%ymm\\DD;.endif;.endm;.macro St63x;F 1,0,6,12,10;F 1,0,7,11,9;A2 0,2,10,9;A2 0,2,11,10;B 0,0,9,12;A2 0,2,di,15;B 0,1,4,14;F 0,2,1,13,15;F 0,2,0,8,15;F 0,2,2,8,9;F 0,2,3,13,9;U1 15,120,10,14;F 0,2,4,8,10;F 0,2,5,13,10;A2 0,0,di,15;P 0,10,15,14;A2 0,2,ax,11;U2 18,12,10,4;U1 18,120,ax,8;U2 18,12,15,5;U3 18,5,536;U2 18,8,10,6;U4 18,32,12;U3 18,6,756;F 0,2,7,13,11;B 0,0,11,9;A2 0,1,di,13;F 0,2,6,8,11;P 0,8,13,9;P 0,13,13,12;B 0,1,8,11;P 0,15,15,11;F 0,0,1,15,8;A2 0,1,10,15;A2 0,0,10,8;F 0,0,0,10,13;P 0,13,15,12;P 0,10,8,14;U2 16,14,10,2;U2 16,11,15,1;U3 16,1,32;F 0,0,2,10,13;B 0,3,6,13;P 0,8,8,11;P 0,10,15,9;B 0,3,7,15;F 0,0,3,8,10;A2 0,3,11,8;F 0,3,5,15,8;F 0,3,4,13,8;A2 0,3,ax,8;F 0,3,6,13,8;F 0,3,7,15,8;A2 0,3,10,8;U5 15,28,9;A2 0,3,di,10;F 0,3,0,13,10;F 0,3,1,15,10;F 0,3,3,15,8;U0 15,4352,10;U1 15,120,11,12;F 0,3,2,13,8;U0 15,4384,15;U1 15,120,di,11;A2 0,1,11,10;P 0,13,10,9;P 0,8,10,12;A2 0,0,11,15;P 0,10,15,14;P 0,15,15,11;F 0,0,5,15,13;A2 0,0,ax,15;A2 0,1,ax,13;F 0,0,4,10,8;P 0,9,13,9;P 0,10,13,12;B -1,2,3,8;B -1,2,4,13;P 0,12,15,14;P 0,11,15,11;U3 19,2,252;U2 19,14,15,3;U5 19,20,13;U2 19,11,10,0;U5 19,16,10;U6 19,10,12,1;U5 19,24,14;U4 19,0,11;U6 19,13,11,2;U3 19,4,504;U2 19,8,15,7;U3 19,0,0;U6 19,9,11,6;U6 19,14,11,4;U3 19,7,788;U6 19,14,12,5;U6 19,10,11,0;U3 19,3,284;U6 19,13,12,3;U6 19,9,12,7;.endm;.macro Uv q;U6 s,10,8,\\q;U6 s,10,9,%(\\q+1);.endm;PS=64;PA=0;SQ=1;.text 1;a12 2720;\n"
"NG=16;HG=1;GD=15;SC=252;DN=5;OFA=120;OFB=4352;kb=0;a12 3392;t63x:;pushq %rbx;addq $128,%rdi;leaq SC(%rdi),%r10;leaq 2*SC(%rdi),%r11;leaq 3*SC(%rdi),%rax;vmovups 0(%rcx),%ymm8;vmovups 32(%rcx),%ymm9;i=0;.rept 4;vbroadcastss 4*i(%r8),%ymm10;Uv %(2*i);i=i+1;.endr;.p2align 5;1:;s=-1;.rept 1;St63x;s=s+1;.endr;.rept 48;St63x;s=s+1;.endr;.irp q,rdi,r10,r11,rax;addq $4*SC,%\\q;.endr;addq $4*SC,%rdx;addq $16,%r8;decq %r9;jnz 1b;popq %rbx;vzeroupper;ret;.text 0\n"
);
__asm__(".noaltmacro\n");
#define dT(n,s) ".macro k" #n " x,y,z\n" s "\n.endm\n"
#define dY(n,o) dT(n,o " %ymm\\x,%ymm\\y,%ymm\\z")
#define dM(n,o,r) dT(n,o " " kE "(%" r "),%ymm\\x")
#define dS(n,o,r) dT(n,o " %ymm\\x," kE "(%" r ")")
#define kE "(\\y*64+\\z)*4-7680"
#define kF "\\z*32-7680"
__asm__(".text\n.altmacro\n.Li=0\n.irpc c,0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_.\n.Lk\\c=.Li\n.Li=.Li+1\n.endr\n"
dY(0,"vfmadd231ps")dY(1,"vaddps")dY(2,"vmulps")dT(3,"vxorps %xmm\\x,%xmm\\y,%xmm\\z")dT(4,"vshufps $221,%ymm\\x,%ymm\\y,%ymm\\z")dT(5,"vshufps $136,%ymm\\x,%ymm\\y,%ymm\\z")dT(6,"vextractf128 $1,%ymm\\x,%xmm\\y")dT(7,"vzeroupper")dT(8,"vmovaps %ymm\\x,%ymm\\y")dY(9,"vfnmadd231ps")dY(10,"vunpcklps")dY(11,"vunpckhps")dT(12,"vaddps %xmm\\x,%xmm\\y,%xmm\\z")dY(13,"{vex3} vaddps")dY(14,"vsubps")dT(15,"vshufps $177,%ymm\\x,%ymm\\y,%ymm\\z")dT(16,"vshufps $68,%ymm\\x,%ymm\\y,%ymm\\z")dT(17,"vshufps $238,%ymm\\x,%ymm\\y,%ymm\\z")dY(19,"{vex3} vmulps")dY(20,"{vex3} vsubps")dT(23,"vpblendd $85,%ymm\\x,%ymm\\y,%ymm\\z")dM(24,"vbroadcastss","rdi")dM(25,"vmovups","rsi")dM(26,"vmovaps","rax")dM(27,"vbroadcastss","rdx")dM(28,"vbroadcastss","r10")dM(29,"vbroadcastss","r11")dT(30,".if tf==1;vmovntps %ymm\\x," kE "(%rdx);.elseif tf==2&&(" kE ")>0&&(" kE ")<224;vmovntps %ymm\\x," kE "(%rdx);.else;vmovups %ymm\\x," kE "(%rdx);.endif")dS(31,"vmovaps","rcx")dM(32,"vbroadcastss","rax")dM(33,"vmovaps","rcx")dM(34,"vmovaps","rsi")dS(35,"vmovaps","r8")dM(36,"vbroadcastss","r8")dM(37,"vbroadcastss","rcx")dS(38,"vmovaps","rax")dT(39,".if (ta==2||ta==4)&&((" kE ")&511)==96;vmovups " kE "-512(%r8),%ymm\\x;.else;vmovups " kE "(%r8),%ymm\\x;.endif")dT(40,".if (ta==2||ta==4)&&((" kE ")&511)==96;vmovups %ymm\\x," kE "-512(%rsi);.elseif (ta==2&&((" kE ")&511)==64)||((ta==3||ta==4)&&(!ph3||(((" kE ")&511)==0||((" kE ")&511)==96)));vmovups %ymm\\x," kE "(%rsi);.elseif ta;vmovntps %ymm\\x," kE "(%rsi);.else;vmovups %ymm\\x," kE "(%rsi);.endif")dM(41,"vmovups","rdi")dM(42,"vbroadcastsd","rdi")dM(44,"vmovaps","r11")dM(46,"vmovups","r9")dM(47,"vmovups","rcx")dM(48,"vmovups","r11")dS(49,"vmovntps","rdx")dT(50,"vmovups %xmm\\x," kE "(%rdx)")dT(51,"vmovups %xmm\\x," kE "(%rcx)")dT(52,"vaddps " kE "(%rcx),%ymm\\x,%ymm\\x")dM(53,"{disp32} vbroadcastsd","rdi")dM(54,"vmovups","rax")dS(55,"vmovups","rcx")dM(58,"{disp32} vmovups","rsi")dM(59,"{vex3} vmovups","rsi")dM(60,"{disp32} vbroadcastss","rdi")dT(61,"vaddps " kF "(%rcx),%ymm\\x,%ymm\\y")dT(62,"vfnmadd231ps " kF "(%rcx),%ymm\\x,%ymm\\y")dM(43,"vmovups","rsi,%r8,1")dM(45,"vbroadcastss","r9")dS(56,"vmovups","rdx,%r8,1")dS(57,"vmovaps","r11")dT(63,"vfnmadd231ps " kF "(%r8),%ymm\\x,%ymm\\y")
"tf=0;ta=0;ph3=0;bm=0;.macro p8 o;prefetcht0 \\o(%r8);.endm;.macro jn l;.byte 15,133;.long \\l-.-4;.endm;.macro kK o,x,y,z\nk\\o \\x,\\y,\\z\n.endm\n.macro kQ s\n.Ln=0\n.irpc c,\\s\n.if .Ln==0\n.Lo=.Lk\\c\n.elseif .Ln==1\n.Lx=.Lk\\c\n.elseif .Ln==2\n.Ly=.Lk\\c\n.if .Lo<24\nkK %.Lo,%(.Lx-.Lx/16*16),%(.Lx/16+(.Ly-.Ly/4*4)*4),%(.Ly/4)\n.Ln=3\n.endif\n.elseif .Lo<61\nkK %.Lo,%.Lx,%.Ly,%.Lk\\c\n.else\nkK %.Lo,%(.Lx-.Lx/16*16),%(.Lx/16+(.Ly-.Ly/4*4)*4),%(.Ly/4+.Lk\\c*16)\n.endif\n.Ln=(.Ln+1)&3\n.endr\n.endm\n"
"a12 3392\n.type t45x,@function\nt45x:\npush %rbx\nadd $128,%rdi\nlea 180(%rdi),%r10\nkQ aAU0\nlea 360(%rdi),%r11\nlea 540(%rdi),%rax\nkQ l8U0l9U81Q61A2aAU11AA1QEaAU21AI1QMaAU31AQ1QU\n.p2align 6\n0:\nkQ P8UmPDUu\nmov $4,%ebx\n.p2align 5\n1:\nkQ OBTsTETsPAV0SCTsP9V80h60R30SB0iEWBTs0RR0hU0UJ0kMOETW1epPBVGOFTh1hxPAVO1vt1w.0l70D3SCTW18tSETh1f.1gx0VB1B.PCVW0_FPDVeTEU10EJ0UNWEU10UV0EROEU10E30U7SFU10VF0FBTETW1hp1exTDTh1Q.1Pt0jJ0FNWEThWFTW1fd1uZ09QPDVuP8Vm1xl1gd0vUSCTtTETtPAW0OBTtP9W80R30h60iE0SB0kM0UJWBTt0RR0hUOETX1epPBWGOFTi1vtPAWO0D3SCTX18t1w.1hx0l7SETi1f.0VB1B.PCWWPDWe1gx0_FTEU20EJ0UNWEU20ER0UVSFU2OEU20E30U70FB0VFTETXTDTi1Q.1Pt1hp1ex\n"
"add $8,%rdi\nkQ 0jJ0FNWCTiWFTX1uZ19d09Q1xl1Ad0vUPDWu\nadd $8,%r10\nadd $8,%r11\nadd $8,%rax\nkQ P8Wm\nadd $512,%rsi\ndec %ebx\njn 1b\nkQ SCTsTETsPAV0OBTsP9V80R30h60kM0UJ0SBWBTs0RR0hUOETW0iEPBVG1epOFTh1vtPAVO0D3SCTW18t1w.1hx0l7SETh1f.0VB1B.PCVWPDVe1gx0_FTEU10UN0EJWEU10ER0UVSFU1OEU10E30U70FB0VFTDThTETW1Q.1hp0FNWCTh1Pt1exWFTW19d1uZ1xl09Q0jJP8VmPDVu1Ad0vUSCTtTETtPAW0OBTtP9W80R30h60kM0UJ0SBWBTt0RR0hUOETX0iE1epPBWGOFTi1vtPAWO0D3SCTX18t1w.1hx0l7SETi1f.0VB1B.PCWWPDWe1gx0_FTEU20UN0EJWEU20ER0UVSFU2OEU20E30U70FB0VFTDTiTETX1Q.1hp0FNWCTi1Pt1exWFTX19d1uZ1xl09Q0jJP8WmPDWu1Ad0vUSCTuTETuPAX0OBTuP9X80R30h60iE0kM0UJ0SBWBTu0RR0hUOETY1epPBXGOFTj1vtPAXO0D3SCTY18t1w.1hx0l7SETj1f.0VB1B.PCXWPDXe1gx0_FTEU30EJ0UNWEU30ER0UVSFU3OEU30E30U70FB0VFTDTjTETY1Q.1hp0FNWCTj1Pt1exWFTY19d1uZ1xl09Q0jJ1AdO8U40vUP9Y0SAU4TBU40QAlCU8PDY80O70O2U1U80QFU2Uj0RNa8U4lAU0WEU4aFU50RI0UQ0UVU6W7U7WFaBU7a9U61BV1lAU4VQU5VY19N1fI\n"
"add $688,%rdi\nkQ U3Ur1hQU0U0\nadd $688,%r10\nkQ 1e2\nadd $688,%r11\nadd $688,%rax\nadd $-2048,%rsi\nadd $720,%rdx\nadd $16,%r8\ndec %r9\nkQ 1FF187\njn 0b\npop %rbx\nkQ 700\nret\na12 1600\n.type sw45,@function\nsw45:\nadd $360,%rsi\nadd $8,%rdi\nkQ 3003H43Y83pC34H3LL3cP3tT38Y3Pc3gg3xk\nmov $11,%eax\n.p2align 5\n0:\nkQ PDSkPCScZCV8ZDVOOET_0j72ix1E0OEUh0jF2ix1k8OEVO0iJ0jNOEW50jV0iROEWo0jd2ixPCaL1EYOEU9PDaT0j70i3OEUs0iB0jFOEVZ0jN0iJOEWG0iR0jVOEWz0iZ2jx.zkF.icFZCUm1UcPCi4ZCUuZDVGPDiCOEUK0j72ix1E0OEV10jF0iBOEVk0jN0iJOEWR0iR2jx1_TOEX8ZDV02ip2Ut1TcPDpxZDVe1CYPCppZCVW\n"
"add $180,%rsi\nkQ OEUV0j70i3OEVC0iB0jFOEVv0jN0iJOEWc0jV2ix1kPOEXJ\nadd $4,%rdi\nadd $256,%r8\nkQ 0jd0iZ\ndec %eax\njn 0b\nkQ tBU8PDpxPCppZCV0ZDV8OEUV0i32jx1U4OEVC0iB2jx1_COEVv0iJ2jx1ULOEWc0jV2ix1kPOEXJ0iZtAU00jdU1U8U0U0U4VQU5VYU6W7U7WFU8WqU9WyU2UjU3Ur\nret\na12 2720\n.type sw63,@function\nsw63:\nkQ 3003H43Y83pC34H3LL3gg3xk\nmov $15,%eax\n.p2align 5\n0:\nkQ OEU0PCU00i3ZCV8PDU80j7ZDVOOEU.0iB0jFOEV_0jNPDiv0iJOEUFPCinZCUm0i30j7OEVE0jF0iBOEWD0iJ.icFPCxY0jN.zkFZDVGPDxgZDV0OEUU0j70i3OEVT0jF0iBOEWS0iJ0jNZCUu\nvmovups 11592(%rsi),%ymm12\nkQ ZCVW\nvmovups 11624(%rsi),%ymm13\n"
"kQ ZDVe\nadd $252,%rsi\nkQ OEUk0i30j7OEVj0jF0iBOEWi\nadd $4,%rdi\nadd $256,%r8\ndec %eax\nkQ 0iJ0jN\njn 0b\nkQ PCxYOEUUPDxg0j70i3OEVT0jF0iBOEWS0jN0iJZCUu\nvmovups 11592(%rsi),%ymm12\nkQ ZDV0\nvmovups 11624(%rsi),%ymm13\nkQ VBU8ZDVeOEUk0j70i3OEVj0iB0jFOEWi0jN0iJ\nvmovups 11876(%rsi),%ymm13\nkQ ZDW8ZCVW\nvmovups 11844(%rsi),%ymm12\nkQ VAU0ZCW0OEUl0j70i3OEVk0jF0iBOEWj0jN0iJU3V7U1U8U4V_U2U.U5W6U0U0\nret\n.macro b16s a,b,c,d,e,f\nkQ R2U\\a\\()Q3\\b\\()0Q5\\c\\()W05W0LmR4W\\a\\()Q5\\c\\()mQ7\\c\\()e0Nq07aQ6\\c\\()u06i1ZS0My0LuR1W\\d\\()05eQ0\\b\\()81GK13DR6U\\d\\()1W10rm0mXQ7\\b\\()OQ3\\b\\()G1dK1J01ZD17T0Jb0mrR0V\\a\\()Q3\\b\\()WR5X\\a\\()Q7\\b\\()m0Nn07W0JvQ7\\b\\()u03e0NrQ3\\b\\()e03i07aQ0\\e\\()0Q7\\e\\()80Jz1NC10L0JvQ5\\e\\()G15H1bC1W81dL0beR0V\\f\\()Q2\\e\\()O1IK1Y50niR1X\\f\\()05z\n.endm\n.macro blk16 N_;ph3=0;rr=0;.if ta==2||ta==4;rr=512;.endif;a12 2816\n.type \\N_,@function\n\\N_:\nmov %rsi,%r8\nmov %rdx,%rsi\nmov %rdi,%rdx\nlea 4032(%rcx),%rdi\nlea 7936(%rcx),%rax\nlea 384(%r8),%r9\nsub %rax,%r9\nand $448,%r9d\nadd %r9,%rax\nadd $3456,%rcx\nprefetcht0 1024(%rdx)\nprefetcht0 1536(%rdx)\nprefetcht0 2048(%rdx)\nprefetcht0 2560(%rdx)\nkQ O8U08O2OAU18w2OCU28S3OEU38_33cP3tT\nmov $4,%r10d\n0:\nmov $4,%r9d\n.p2align 5\n1:\nkQ R2X0R3b0\n"
"vmovups 32800(%r8),%ymm1\nvmovups 32768(%r8),%ymm0\nkQ 0mu0ny\np8 512\nkQ R3Z00We0XiR2V0c0TW0Xad4U0c1Te0nq0WWd1k0c4U0c1U89KOR2U01XK0mmR0U814C0rWd3k8d5U8\np8 5120\nkQ c3UG9rS1Z815002aR0a8c5UOR2a01X414G01v1ZG15004yR4W0R0W8154139\np8 33792\nkQ 0Iid1k0d2U011H12004eR0Y8R4Y015K13D11512001m0Jr\nvmovups 36896(%r8),%ymm1\nvmovups 36864(%r8),%ymm0\nkQ c0Um\np8 37888\nkQ R2V80XaR3b80mu0nyR3X80WW0ni0mec1UuR3Z80mm0nqR2X1R3b1\nvmovups 33312(%r8),%ymm1\nvmovups 33280(%r8),%ymm0\nkQ 0mu0ny\np8 1024\nkQ R3Z10We0XiR2V1c0VW0Xad4W0c1Ve0nq0WWd1m0c4W0c1W89KOR2U11XK0mmR0U914C0rWd3m8d5W8\n"
"p8 5632\nkQ c3WG9rS1Z815002aR0a9c5WOR2a11X414G01v1ZG15004yR4W1R0W9154139\np8 34304\nkQ 0Iid1m0d2W011H12004eR0Y9R4Y115K13D11512001m0Jr\nvmovups 37408(%r8),%ymm1\nvmovups 37376(%r8),%ymm0\nkQ c0Wm\np8 38400\nkQ R2V90XaR3b90mu0nyR3X90WW0ni0mec1WuR3Z90mm0nq\nadd $1024,%r8\nadd $1024,%rax\nadd $8,%rdx\ndec %r9d\njn 1b\nadd $4096,%r8\nadd $32,%rdx\ndec %r10d\njn 0b\nsub $16384,%rax\nsub $32768,%r8\nsub $256,%rdx\nkQ V6U0V7U816Y1Nc1cg1tk16p1Nt1cx1t.e8U0e9U8eAW0eBW8eCY0eDY8eEa0eFa8O8U08O2OAU18w2OCU28S3OEU38_33cP3tT\nmov $4,%r10d\n"
"2:\nmov $4,%r9d\n.p2align 7\n3:\nkQ R2X0R3Z0\nvmovups 32864-rr(%r8),%ymm1\nvmovups 32832(%r8),%ymm0\nkQ 0mm0nq\np8 576\nkQ R3b00We0XiR2V0c0Tm0Xad4UGc1Tu0ny0WWd1kGc4V0c1V89KOR2U01XK0muR0U814C0rWd3kOd5UO\np8 5184\nkQ c5VG9rS1Z815002aR0Y8c3VOR2Y01X414G01n1ZG15004qR4W0R0W8154139\np8 33856\nkQ 0Iid1UGd2kG12H11004eR0a8R4a015K13D12911002u0Jz\nvmovups 36960-rr(%r8),%ymm1\nvmovups 36928(%r8),%ymm0\nkQ c0UW\np8 37952\nkQ R2V80XaR3Z80mm0nqR3X80WW0ni0mec1UeR3b80mu0nyR2X1R3Z1\nvmovups 33376-rr(%r8),%ymm1\nvmovups 33344(%r8),%ymm0\nkQ 0mm0nq\np8 1088\nkQ R3b10We0XiR2V1c0Vm0Xad4WGc1Vu0ny0WWd1mGc4X0c1X89KOR2U11XK0muR0U914C0rWd3mOd5WO\n"
"p8 5696\nkQ c5XG9rS1Z815002aR0Y9c3XOR2Y11X414G01n1ZG15004qR4W1R0W9154139\np8 34368\nkQ 0Iid1WGd2mG12H11004eR0a9R4a115K13D12911002u0Jz\nvmovups 37472-rr(%r8),%ymm1\nvmovups 37440(%r8),%ymm0\nkQ c0WW\np8 38464\nkQ R2V90XaR3Z90mm0nqR3X90WW0ni0mec1WeR3b90mu0ny\nadd $1024,%r8\nadd $1024,%rax\nadd $8,%rdx\ndec %r9d\njn 3b\nadd $4096,%r8\nadd $32,%rdx\ndec %r10d\njn 2b\nsub $16384,%rax\nadd $1792,%rdx\nkQ V6UGV7UO16Y1Nc1cg1tk16p1Nt1cx1t.e8UGe9UOeAWGeBWOeCYGeDYOeEaGeFaOO7U4O3U5\nadd $16,%rdi\nadd $2048,%rsi\nmov $4,%r10d\nmov $6,%r9d\n"
"kQ X0U0X1U81mm1nb1nq\nprefetcht0 1024(%rdx)\nprefetcht0 1536(%rdx)\nkQ X1UG1nfX2UO1oj1nu1oy1mX\n.byte 233,170,0,0,0;.skip 170,144\n"
"ph3=1\n4:\nkQ R0V0R1X0\n5:\nb16s 8,U,T,0,V,1\nb16s 9,W,V,1,X,2\nb16s A,Y,X,2,Z,3\nb16s B,a,Z,3,b,4\nb16s C,c,b,4,d,5\nb16s D,e,d,5,f,6\nb16s E,g,f,6,h,7\n"
"dec %r10d\n.byte 15,132;.long 6f-.-4\nb16s F,i,h,7,j,G\nadd $64,%rdx\n.byte 72,129,192,0,16,0,0\n.byte 0xe9;.long 5b-.-4\n.p2align 4\n6:\nkQ R2W7Q3heQ4hWQ5hm0Km05e0Lu04WQ6hu03aQ7i0Q4i806iR5U7\nprefetcht0 2368(%rdx)\nprefetcht0 1856(%rdx)\nkQ R0UF0Jq0My1aCR1WF1NO17S1KH0qXQ4iGQ7iO0Zn1aO1KD1NG06r17GQ6iuR7XF03bQ3imR4VF03X06b0pnQ3iW0sr03f0pvQ6j0Q3ie03jeDW80pzQ3j816Ge8U0eCW01MS1ZO1JD03fe9U80svQ3jOX4UG1ZOQ2jG1JT12K1ICg1U20syX0U0eEWG0NjX2UO\n"
"vmovshdup %ymm1,%ymm3\nkQ X6U81mm1qu\nvmovsldup %ymm1,%ymm5\nkQ eBUOeFWO1Mb1oy1GXeAUG1sq1Kf1Ij\n.byte 72,129,192,0,208,255,255\nadd $832,%rdx\nadd $8,%rdi\nadd $1024,%rsi\nmov $4,%r10d\ndec %r9d\njn 4b\nkQ 700\nret\n.endm;ta=1;blk16 p16n;.pushsection .text.rot,\"ax\",@progbits;ta=0;blk16 p16w;ta=2;blk16 p16r;ta=3;blk16 p16s;ta=4;blk16 p16rs;.popsection;ta=0\na12 3008\n.type g23,@function\ng23:\nlea W+256(%rip),%r9\nleal 2560(%rdx),%eax\nand $4032,%eax\nadd %rax,%r9\nlea 128(%r9),%rcx\nmov %rdi,-128(%r9)\nmov %rsi,-120(%r9)\nmov %rdx,-112(%r9)\nmov $60,%r8d\nmov %r9,%r11\nkQ P0U0P1UkO2U0P3UsO4UPh5U0V3UWP6VSf7U0P8U8V8U8O9U2V1UO2HgfBUN5xn0We2Js2bu21z4x5OBUN23TP3VaV0U00m_h0UkV0Ue0uU2Sm0Gw0eq2r6V5UGO9UTO8URh2VSOBU403Uf5Uk02606_P8WIV3Uu0psV6Umf3V5005V2V04J15JHO3U6V8VG24KP4WA0OU0ow0sgh0WA0qef2Vpf6VSV0VO0K_55l0mu0uqP8UN0G6V4V85YD4Y145dV8VWP4V5O2U323O3LL_KDF1RoO3U1V4VuO0UO_O1FOBUQh9UN0vu0q_08y0aeP4UV0ue09404S0qqP8VDf0WXh3V5V4Ve0uU0p60eqfBWA0Zu5mA4m222iP2VpV3W8300_44F5hH_IPF_8GF4hj3cP_f9F1qIV9VmOBUSP9VxV9WOV8W0O8U5_ZLFh3VpV3WW0p603w02g_ZXF3pC0vU_9SF09s\nvperm2f128 $33,%ymm4,%ymm12,%ymm9\nkQ V2WGP8WfEva\nvblendps $240,%ymm4,%ymm12,%ymm3\nkQ 0o_P4WXhCWXO2UU_8eF_KbFEJkv0TmO3U7V8Wmf9XFv5Te0eS0uq0i40ayf0Wu0yuO5U9_ijF59W\nvmovups %ymm11,0(%r9)\nkQ P2XkfBXz49a0qeO0UW2OEv6TuP8XNf9Xc5RQ4Rk0OrP9XF09yV8XWV4We08Sh4XFO8UX044h0Wu0KvV0XG0PfVCWuO5UVPCX02sQV9XOOBU8O9UA0STV4XeP4Wu0mw0G5h0Xc0Kz02UV4X0VCX85sK0ys4sm0Isf6YK0060Gw0qgO3UBf4YhPBXc15NPCXz0B_V2Xu4aXO2UY0RgVBXm0iyf9Z2PBY50xqVCY85aHf6ZP24I4MY0hS5MQh9XzV0Y00vu0yeVBYGP0YKhCYKV9YOP3YSVCYmOBUC0f40yw26ch2Yh0psO6UZ0ZT59XV0YW49b0Wz0i51OIPCYh0mgO6UaV3Ye\nvperm2f128 $33,%ymm4,%ymm5,%ymm8\nkQ 3PcP0ZX\nvblendps $240,%ymm4,%ymm5,%ymm11\nkQ VCYuP3ZAP4Z2EOM0Y5O8UD02wh9Z2V2Z8V4ZGP2Yp02sERjV2Z0O5UF0YTO2Uc0CgO8Ub04_0iz0GrPCZP096f6ZP0WS\nvmovups %ymm11,32(%r9)\nkQ V0Zm03UOBUEf0aU0qgVCZef8a70iyf4Zm0Sf0psV3ZO5an4aD40Ih6ZP0vw0MvPBZuO5UdV9ZW50cV6Zu2912yWVBa8h9a740IOCUe50E0RTV9ae131h8ZmP3Zm0c4P4aF0JzO6UG0hrP2a7OBUH04VV3a00Zfh3aUV8aG0vw0evP6aU0O5097O8Uf0qsP5acV3b0O9UI06_02.fCar0og0360JwfBbC0MgV4aWV6am5BFf4bZ4BROBUKfCbw05UV2aO5CX4C92Znh4bC0LsV4bmO3UhP6bK0sS2ea0ss59Z0qw0q4O2UJ49JV5auP9bC0vyV6bePCarV9bWP5az18D0vgVCb8O6Ugh8ar0iz0e5O4UMO9Ui0eu0ie0bTPBbh0bqPCc2h6bZ3Y8VCcOV5bGO5ULV8bO\nvblendps $240,%ymm3,%ymm0,%ymm8\nvperm2f128 $33,%ymm3,%ymm0,%ymm3\nkQ P0bZV0bu0M60Rr0G_0Gfh0bw0RU0MvEZa0CrP5bwO3UjEOA00v0yS0m405f0ryUDU8UAU0uEU0V0cW\nvmovups %ymm2,60(%r9)\nkQ UFUNV5cGu1UNU7UVVBc0V6c8\nadd $184,%rdi\nadd $184,%rdx\nadd $8,%r9\nmov $7,%eax\n.p2align 6\n0:\nkQ O0U8l1XGj2U2i3Tuj4U0l5X8j6U1i7Te1qXi9TmlAX01Kk05i1sm1oq1svOFUV0AW1qG1oD0wx1MU1IQl2XeO9Us01G0rV0np0QEO0U9lFXO0HslAXW0FW0Ai02GO1UWO0Ut0FC0Im0Vu02q0QSlFXmO2UX0AO0LQl1XulAY0l0VWO5U0O9UA0Hk0gm0QI0VYO9Uu0XS0HQl1Ve0lu0VEl2Vm0Qs1HzOAU1zQ6F0Vkzw3F1IbqAUG1GL0rZO5UOOFUN0fI1mdzb2F0fwzLAFzb6F1oN0Lo1nNO9Ul0bUzv3FzP9FOAUk1X61W2q9U80mF0HQO0UYlFYOO1UB1Ycl2YG0FmlAY80Prl9Ym02SO5Uv0Vr0AuO0UC0QW0IP0QD0Ii09G0VGlAYWO5Uwl2YeOFUZl1Yu0wx0QD0AW0vplAZ00Pr02iO9UD0IPO0Ua0oVl5Z80LI0HYl2ZWlFZG05m0QkO9Ux0AS01ul0ZO0HEO1UE0Ls0QQO5Uy0VWOAUb0Gi0lw0GPO9U20WU0IG0VDO0U3l1Vu0YozmFF0IrlAW01HAl5W80oZ1LA1Q_zGIFq0Ue02G0VkO2UP1X0OFUQzVEF0GwzFGF1gaqFUe1b80opO2UnOFUm09SzIIF1w3zYEF1n71rNOFU.0GQz2KF05ql9ZeO2UF0fWl5Zu0XE0bGl0ZmO1Uc0Wi0PuOAUz0GS0WQ0bs0Lml2a8l0a0O5Udl1aG0fEO9UG0ITOAU_0Ik0Gv0HI0GY0YQ0Hnl9aW0Xsl2aO0WEl5WGO1UHO0Ue0IWlAae0QG02u0wt0Am0PilAaml1b009S0oF0vRO0UIl2au0AW02iO9V001GOFUfO0U50wx0oV0QEOAU40Hs0np0IQ1b6zmRF0nZl2WOl9WWzGWF1f_1Ygq0Uu0Ai0VGOAURO0USzmRF1b60nx1Y6zmVF0nV1f6OFUo1ohzWWFO0Up0XmzGSF0QOzWOF1rh0gC1v7O5UJzWYFl2bOl9b8lFbG0XsO0Ug0PX0Vjl1bm02m0IH09u0FSOAV10Ysl5bel0bWO2V20Xq0lQ0fElFc8O9UKOAUh0Lk0GY0WC0Ww0HIO0ULO9U60bOl2c00FG0bU0Xo02il5buO1UilAWm0IS05WO0V302O0Vm0Lu05Cl2WeO1U71IM0FqzndFl0Wu0rZ1QMznhF0rlO5UUzrdF1Gcq1VO0PGO9UT1I60nx1G6zrhF1Qcq5VO0Hn0vVO1Uq1QKO9UrzvhF1Gel0cG0rRzPbF1IyzfiF0gql1cOO9UMlAcW0GY0HkU8U00QIO2V4O8Uj0VD0XO01UUBU800wu4U00WCUEUNU7UV0gq0AouCUNU3UkU6UsuDUk\nadd $276,%rdi\nadd $276,%rdx\nadd $12,%r9\ndec %eax\njne 0b\nvpbroadcastd .Lg23c(%rip),%ymm0\nvpbroadcastd .Lg23c+4(%rip),%ymm7\nvpand 0(%r11),%ymm0,%ymm1\nvpand 32(%r11),%ymm0,%ymm2\nvpand 60(%r11),%ymm0,%ymm3\nvpand -96(%r11),%ymm0,%ymm4\nvpand -64(%r11),%ymm0,%ymm5\nvpand -32(%r11),%ymm0,%ymm6\n.irp x,1,2,3,4,5,6;vpsubd %ymm7,%ymm\\x,%ymm\\x;.endr\nvpmaxud %ymm2,%ymm1,%ymm1\nvpmaxud %ymm5,%ymm4,%ymm4\nvpmaxud %ymm3,%ymm1,%ymm1\nvpmaxud %ymm6,%ymm4,%ymm4\nvpunpckldq %ymm4,%ymm1,%ymm2\nvpunpckhdq %ymm4,%ymm1,%ymm3\nvpmaxud %ymm3,%ymm2,%ymm2\nvextracti128 $1,%ymm2,%xmm3\nvpmaxud %xmm3,%xmm2,%xmm2\nvpshufd $0x4e,%xmm2,%xmm3\nvpmaxud %xmm3,%xmm2,%xmm2\nvmovq %xmm2,%rax\nmov %rax,%rcx\nshr $32,%rcx\nlea 0x3000000(%rax),%r8d\nsub %ecx,%r8d\ncmp $0x6000000,%r8d\nja 1f\nsub $0x0c000000,%eax\ncmp $0x04ffffff,%eax\nja 1f\nvzeroupper\nret\n.pushsection .text.unlikely,\"ax\",@progbits\n1:\nvzeroupper\nmov -128(%r11),%rdi\nmov -120(%r11),%rsi\nmov -112(%r11),%rdx\nmov $23,%ecx\nmov $23,%r8d\nmov $23,%r9d\njmp fl\n.popsection\na12 2560\n.type w31,@function\nw31:\nmov %r9,%r11\nkQ O0U8P1XuO2Udj3U0V1W0j4U1h5U0O6V6j7U2842h9XuPAbm8p201C873hDbm0XT0fn3..9L.V9W809iO6UGO0U00XGV5U81D41A00fWP9U01b91fP0WD0XiVAV0O0UVO6Ul1b51D8VDV81A00IWO2VEV9U01f53kx9fw1fO0GGO9UeO0U_P1Ys1Dq1Aeh0YN0gT1beP6YNV6WGh5Ys0joO2U9ODV70cC0MIV0WO0GphAcF0MV0GYO6UfODUAV5WeO9V80HF0WiP0UVO2UH0bX0LlPDcF0XH0Lo0HUh6UVV1WW1cK1WaO1U1VDVG1T81Q40Hj0IEO1Um1MKVAVO9c_O2UW1ga0PX1GaO5VF1j4O2V9V6UO1MP9Gx0HIO1U.1QahAZLV0UG0gm1TqP1ZL1G1h5fe0fn0DSO9UB0HEh6U_ODUgV1Wm0Qk0QZO0UOVAWu0HJO9VM0XSPAU_0Lo05iV5X8PDfe0DCO1UtO2U2h0ck96y0TG0LW0TUVDX0P5ckO1UI1WaV6Ue1Qq1M40Pi1baO1UXO2Un0PF9Qv1LaV5VW1gq1c81G40XWh1g7VAUWP2g7V0Ve0PJO9VG1MsO6V01QgV1XO1Wb1b1O5VNO6Uu0WU0XXO0UP0Pp0HnOAVOh9VT02C01i0ITPDgcP1VTV2XGO0Uvh5gc0jU0YH0DG05WO2UQ0boV5XeO6UJh0dD1ffVDXW0jCPDdD9Hx0biO5U399y1X91GPV9Uu1TL0ck0bCO6UY1WfO5Uo1P91HL0gWOAVHV1UmO2V1V0Vu1W01j81fc1X60ISOAVPO2Uw0Go1j5h0h5V0Xu0HHP9h5O6VAO1URV9Xmh5Zq0fG0fU0GiVDVmPDZq0WWh2Vy0PCP9di0WoO1Uhh0di0jTOAUC92yVDa00jEV2Y80TG0bkODU4OAUK0bn0LW1GRV5a81Y6O5UZ1Pt0MiP6Vy1c61Pf0TCODUp1G51MN1ItV9Z00HZ9MwV6Y0O1V2ODVI1IB1MR1Pq0jT0QH1GaPDaJh6aJVDaGOAUDO5UiV6aOO1UE0fmh9aoV0Z8O2VB0ck0cm0jSP0ao0Pi0jEP2WRhAWR0MXh6eBV9ae0THODUjO5UL0GJV0aW0PZODVC0GCP1eB0PpV2YG1Qb1IL0GVO0U511q1609gz9IuVAYO0GkO0Ua0TDO9Uq1IsV1ZG11K1Qc1600GYO0VD0LJO9V3O5VJhDbHV6ZO1MQ1I91Qf1HMh1haP9bH0bSO5USO2Uk0jW0fGO2UF0coV9am0ji0fCh6Ww0DmVDauPAWw0HjV1b809SP2haODUxO9VQO0U60ID0IJ0Ho0IU0HZh5egP9egV2b0O1UM15q9Mz1981M00DiODUb1P31Q40IC9QwO2Ur1L71gqV6YeV9ZW0GJh0i31cqO2VK1cO0HZO1UTV5ZeODV41g81LN1PdhDXP0bn0fSVAYWP5iY0GiV0bOO6VR0WnP9i30PCO2Uy0WW0fGOAUNO1VSV9bG0fTP0XPh2iYO9Uz0IY0Im1jQ0LI0LSO9UUV2be0LE1W6V5bW0IkPAf9V0YmO5U7h2f9VAZm1Ib1QL0LCO5Uc0fjO1Us9Ww1Ib9jy1TO0fXV2ZuO9VL1GOO1V51QLvETm0bHVDYu1TM1GQ1Qq1.21Ia1_e0jTvFTuUAU00Pn1Ej1FAu0U0UBUVu2UV1F71_Du1U_U3U_\nmov $7,%eax\nkQ j8U31e31u7j9U41fB1vFjAU51gJ1wNjBU61hR1xV\nadd $372,%rdi\nadd $496,%rsi\nadd $372,%rdx\nadd $12,%r9\n.p2align 6\n0:\nkQ l8W0l9W8OAV6OBU8OCUd09F0u20fMODVb0eI0OROEUe0v608BOFU9lAU80PVlBWGO8U0lCWO0y70iFl9V00hB0x3ODVclEU00SVOFV70xJ0yNlCV8OFUG0RR1_l19s1CY0z2ODUV1wl0u6OFUl1_Z1Pl0BA1wlO8U_OFVE1St0zE1Cs1wl0zMODVj19k1_ZOFVT0BI1vlO8V8O9Vd1Ux0hRlBWe1Qx1yhlDWWOCUAOFUf0gVlAWm0B70xFOEUB0RU0BM0TQ0zBlBUO0DI0D3l9VG0g3lFUGl8WuODUHOCUg0AB08F0e7OCV9lEVO0AJ08NOCVe0AR08VOAU11VZ1ko1fg0A2OAUm1RZ0C6ODUW1lo1PZ08BO8VF1Up1hs1Bg0SFOCU.19t1Ep1FY0iMOCVUOAVk0DI1hs1lYlBX0lFXGOAVN19d1Ex0UV09QOCUtlEX80BBlDUWO9UOO8Vr0U60R2O9VM0EF0RI0UMlCXO0EUO9U2OEUu0BQOBUPl8Ue0y60.20lB0iFOBVslEVe0lI0iMlAVW0yU0.Q1QoOFUI1ul1z.1Uc0v6O9UnOBUX0y31Oo1T_1wc1_k0BF0vBOBVGOCV01Ad1z_0vJO9Vl1u_1ElOCVV0xN1Ok1A.l8XWlAXe1ExlCVm0_U1TwOBUQ0lRODUv0w60u2l9Xm0OB0QFOFVtOEVOlBXu0eJODUw0wV0gNlAVu0uROEUJO8UR0920B60PBOFVPO8U30RFlDUu0xN0vJOFVu0vR0xVO9Uo1jl1A_1CY0.6lFUm1ll0u21VwO8UY1Ck0hBOBV11AwO8VH1Tc0UE1yw1Fc0UI1wwO9VmOBVW1DY1V_1yo1Ts1wc0EM0PV0yROAVflBa8lEaGO8UCO9UhODUDlCa0OFVA0C20B60SA0REl8Y80iQ0yJ0xNl9Z8lCaOOFUi0S70hUOBU40U3OAVB0yF0_BlDZ00iM0kIOFVg0yV0_RlAY0OCUK18x1v_1zk1Ap0l7OFUZOEUp0B31zl1gp0BB1vlOCV2OFVI1ex0hF19l1ux0hN1DlOEVnOCVX1w.0xJOBVC1D.ODVh1gh0lQlFae1ehl8aW19xl9amOCUE0kU083lEYGOAUj0uI0F7lCYO0.M0eA0lEOBUFlAau0VV0ORlFZG0v2O8UkODUL0w6OBVD0AE09AO8Vi0AU09Q0vIO8U5l9ZO0wM1Uh1Fk19Y1St0h2OBUa0O7OAUq1kY1.s1vk0DAODVJ1iY0BE1ShOBV31.Y1Ut0OJO8VY19s1vcOBVo1F_0fMl8bGO9VR1_g1yw0lQOCUSOBUxlFb8lAb00jVODVQ0A30.E0OIOEVv0wA0gRlBYW0F70QJOCUT0lV0VNOAVwlEYelFbO0F70830VMODUMOCUy0lUO9U60FF08B0eQlFZelCZW1UZ1Rh1Ss1Vc096O9UrO8Ub0j21Rs1Fg1Uc1CY0QEOAVK1hc0OBO8V41Cs0TIlDbeO9Vp1FY1kg0eMO8UzOAVZ1io1l_1Rg1Uk0.UlEZuO9Vx0DElFbWOBUU0iQ0z6OCU70FAOAVSl8Zm0lI0TU0.20VQ0jM1EllFYmO9UNlDYu1Tg18p1Vc0S2OCUc0h6O9Usu1U01El1Vg18p0iAOCV5U2UV1Tg0hEO9VL18l1Ehu3UV1Vo0BJ1TkOCVaU0U0O9Vq1Ex18Z0wM1VojAU5jBU408RiFTui8TmU4U_1AA1To0EV1B2U6VTjDU7u7VT1x71DQ1zVj9U619I1wFu5U_1vN\nadd $496,%rdi\nadd $496,%rdx\nadd $16,%r9\ndec %eax\njne 0b\nkQ 700\nret\na12 3072\n.type g15_15_15,@function\ng15_15_15:\npush %rbx\nmov %rdx,%r8\nmov %rdi,%rbx\nsub $-128,%rsi\nmov $128,%ecx\n0:\nlea (%rbx,%rcx,1),%rdi\nlea (%r8,%rcx,1),%rdx\nlea 256(%rdi),%r10\nlea 256(%rsi),%r9\nlea 512(%rsi),%r11\nlea 768(%rsi),%rax\nkQ P0TWO1T_O2TWO3Tl23GP5Td22O2IT2HX21a2JfPBTlOCUS25tPETsOFTm20BO1TX0nQ0lhO3T.OCUD20325p0pc0ZZO5UE0r20XV0.I0bpP3T_O1TYOFUT0nOO5To0.APBU50ltOFTn0pJOEUU0_s0.gOFUF0nU0.oO1U00na0nYP1UK0p30ZBPBUDOFTZ0.QOEUV0nV0rIk3TZOFU10_A0Le0nZ0Xt0.cO5Ta0rSPEUSOFTp0bRO5UG0lJ0Lm0r2O1U30phO5U20rWOBUH0po0bdSFTW0h3O5Tb0ptkBTo0lB0nYO3UI0rUOFTq0.gkETh0bRO5Tc0lJkFTw0po0XdS1TX0XB0Z30nsO3Tr0pJkEU10rR0ZhO1U4OBTs0XZO3UJ0Zp0p3S3TY0nd0bVk1UG0pB0ZtS5TZ0LqkFU90rBO3U50JW0pdOEUK0ng0XpO5TeO3Td0JSO1Tt0_30pR0xJkEUO0bRk3UV0rSSBTa0psOFU60ld0pZ0hBO5UL0neSFTbmBTk0rm0.s0b3O3Tum5Td0JH0XJO1UM0rBOETf0noOFU70_U0rd0bR0pgOETvm3Ts0.Y0H1OFTg0ZJ0pRmBTz0.UO1U80_g0nYO5UN0r00roOFTwSETcm5UC0ZB0_sOEThmBU50na0_Q0rhO1U9O3Tx0.I0nc0bVSFTd0.AOEUO0HX0rtm1UK0JGOFTi0nR0_20bpmBUR0.UOEUA0_YS5Te0rs0XdOFUP0.o0L80pgsETZS5TfO3Tj0n3OBUB0ZR0hdsFTg0pV0xZO1UQ0npO3Ty0ph0ZJOBTk0rt0bBs3TvOFUCs5To0rd0pUU9T_0pZO9Tz0X30JgU8U50LISFTg0rQO1URUATs0rBU4Tl0nmUCUKU2USU6TWU7Td0H1U0UD0ptUDUZ\n"
"add $300,%rcx\ncmp $1028,%rcx\njn 0b\nkQ 700\npop %rbx\nret\na12 512\n.type g13_13_13,@function\ng13_13_13:\nsub $-128,%rdi\nsub $-128,%rsi\nsub $-128,%rdx\nlea 52(%rdi),%r10\nlea 104(%rdi),%r11\nlea 156(%rdi),%rax\nlea 208(%rdi),%r8\nkQ OATWP0TbT3TWP2TWW1TW2XK23W21aS4TW2Ws2YkPATo2aO24Sa4TW2Zu2a4OCTXPFTjS2TX0yl0oR0isWCTXa3TX0YUT2TX0ic0yNPCTw0ox0p724yP4T.0Z_S0TY00T0YYO2TYTATYW3TY00Ra0TY0Ax02l00z02rS2TZ03b0aYaATZ03NO3TZ007P0U7P4UC03i02O02TW2TZTCTZ00x04Z0a_02K0W6OCTa02bPAUP03rP0UKW3Ta0isT2Ta0ZcS4Ta0YY03KP3UX02ua2Ta02400lOCTb0Y_0aU04OS4Tb0qOa0Tb0m4PAUc0W_S0TcT2Tb0ou03l0YYW2Tb0oKP3Uk0aUT4Tc0is0YcP2Up0aW0mOOATc0quWCTc03NT4Td0Ys02d0ZkPCV0PAUx0WSa0Tc0Wya2Td0aw0m4O3TeW0Td0WM02.0Y6O2Td0Yk04Z02tS2TdP4VD0YQ02VTATe0aY00dP0V80Ww03rSCTe00R03ia2TeW3Te02z04V024P2VQ03KS0TfOATf0WS0Ys03bP3VL0mO0ZkaCTf02.037W4TfSCTg0qK0aaT4Tf0aW0quW2TgP3Vda4TgTATgP0VY00R0qy04402K03VO4Tg0qq04i0WwO0ThS4Th0oa0ZYPAVq0Ws0aUP3VlW2ThTCTh0Yc0qO0mia0Th0iY0W_TATiS4Ti03xPCVy0m404R0oKP2W10YYU8T.0AxO3Ti0ZqaATiUETw0Y_0A7W0Ti03l00N0WaU5U7U9UCUDTbUBTWU1UKUFUP0aSU6TjU7To\nadd $52,%rdi\nadd $52,%rdx\nmov $2,%ecx\n.p2align 6\n.nops 5\n1:\nadd $208,%rdi\nadd $208,%rdx\nlea 52(%rdi),%r10\nlea 104(%rdi),%r11\nlea 156(%rdi),%rax\nkQ P0TbP2TWO1TW21KS4TW2XC2aST6TW24aW8TW2ce26iO1TX22o20wPDTjPFTo0nN0HFT6TXW2TX0Mh0sl0IpP8T.S4TX0qdO1TY01M0ox0KVS0TY00cP4TwW2TYT6TY00T06k06f01DPDU702wOFTZ02nW8TZP1UCS0TZ0VF0nN0Ga0GVO0Ta01wPFUP0OpS4TaT6TZ0Mi0MhP2UK0WCP8UXW6Ta0mNT0Ta0ml0WeTDTb0sx0aS0qdO4TbP0Uc0cmWFTb0Gl0DgTDTc0mx0FoS1Tb01U01aO2Tc04E04KP4Uk02DW0TcO6Td0KhP1Up0HlSFTc0IKP2Ux0cC00nP8V00nd0qVTDTd0Gu0Ih0DkPFVD06MW1TdP4V80XmS0Td0WST6Te00cSDTe0KV0zd01wW1TeO0Te01nODTf06fS2Tf00DP8VL0nx0sl0mNP0VQ0DEO6Tg0GN02a02UT4Tf04i04gW1Tf01oS2TgT8TgPDVd01uW1Tg0Id0MNPFVY0sF0uh0OlP8Vl0oVO2Th0npW4Th0HxPDVy02ES6ThP0Vq02K06a06UT1Th01iO2Ti01gP1W104o04uTFTi0nl0VhS6Ti0MV0MaW8TiUATw01wUEUCUBT.0OpU9To0IFUCU7U7Tj0IKU5TbU3TW\ndec %ecx\njnz 1b\nvzeroupper\n"
"ret\na12 496\n.globl kl_gen\n.hidden kl_gen\n.type kl_gen,@function\nkl_gen:\ncmp $7,%r8d\njne .Lnext\ncmp $7,%r9d\njne .Lnext\n{vex3} {disp32} vmovups 56(%rsi),%ymm6\nkQ w2UL\ncmp $7,%ecx\njne .Lnext\nkQ w3USrFU2\nvmovups .Lm7s(%rip),%ymm1\nkQ rDU9x0UZNcWgAUGg7UINY9y4UDOCUK\n{vex3} vshufps $177,%ymm2,%ymm2,%ymm11\nkQ 2ec\nvmaskmovps 168(%rsi),%ymm1,%ymm2\nkQ r5U42Ox02d2wQOCU62.62Rh2u.0au\nvpblendw $204,%ymm0,%ymm3,%ymm4\nvpblendw $51,%ymm0,%ymm3,%ymm13\nvpermilps $177,%ymm13,%ymm3\nkQ xDU70iy0J505zP0U0g5UB0JfgCU00qb05vg5UP0pP\nvpblendw $51,%ymm13,%ymm0,%ymm7\nvblendps $170,%ymm13,%ymm0,%ymm0\nkQ gDUd\nvpermilps $177,%ymm7,%ymm7\n"
"kQ 00.0y5rCU70yf00xgCUE0Ca0yPgCUkFH41V4FgggFUW\n{vex3} vpshufd $177,%ymm6,%ymm6\nkQ 1gxDMQU1U0JKf2rK2C5g9UN2ym\n{vex3} vmovups %ymm14,28(%rdx)\nkQ 2qx0Og\n{disp32} vmovups %ymm6,56(%rdx)\nkQ 2DHg6UL0vMg9Ui2p.0O60Ro2JFg9UUgDUb0R_0Ow06e0DIr9US0RF0dLO8UmgDUgg6UZ0Np0D4yDUR0dD\nvpshufd $177,%ymm12,%ymm11\nkQ 0je0Gw0vz\n.byte 15,31,0\nkQ O9UYODUf0fuFLn1ic06GF.V0e4DnY\n{disp32} vmovdqu %ymm9,84(%rdx)\n{vex3} vshufps $177,%ymm3,%ymm3,%ymm12\nkQ 1_T0IJ\n{vex3} {disp32} vmovups %ymm7,112(%rdx)\nkQ 1C1\nvmovdqu %ymm0,140(%rdx)\nkQ 6u3\n.byte 102,144\nkQ o8Ug\nvpalignr $12,%xmm8,%xmm15,%xmm11\nkQ oBUj\nret\n.p2align 6\n.Lm7s:.long -1,-1,-1,-1,-1,-1,-1,0\n.p2align 6\n.Lnext:mov %ecx,%eax;mov %r8d,%r10d;xor %r8d,%eax;xor %r9d,%r10d;or %r10d,%eax;jne cg2;cmp $13,%ecx;je g13_13_13;cmp $15,%ecx;je g15_15_15;cmp $23,%ecx;je g23;cmp $31,%ecx;je g31_31_31;cmp $45,%ecx;je d51d45_45_45;cmp $50,%ecx;je g50_50_50;cmp $63,%ecx;je d51d63_63_63;cmp $100,%ecx;je g100_100_100;jmp cg2\n"
"a12 2560\nw50:\nmov %r9,%r11\nkQ 3003H43Y83pC34H3LL3cP3tT3kx3..\nmov $3,%r10d\n.p2align 6\n0:\nkQ h8UoP9U0hAU0OBUoOCU0VAU80A7V9U00vA0wE093PDUoOAUpVDUGOBU1O9UqV8UO0uM0jQ0eUOCVAP8VahAVa0zI0OAODU2V8UWVAUe0QEPBWMh9WM0O30Q7O8UrOAU3VBUmV9UuhDmm0hI09U0fMP9mmOAUO0BQVDV80f2hBnY0j6V9V009B0DFP8nYOAUPOCVB08R0hM0BV0eIPCp6hAoKVBVO_xFFPBoK_hJF_f3F_z7FVBVWO9URODVC_eBFV8VGO8UQ0A60B20QFVAVeh8p6_wNFOAVDV8Vu0eUVCVm_iRF0SI0OM_uVFh9dOO8UC0iQV9W8OCU_PAdOVAW00A209F0ABPAeA0RBOCU.0960ARVAWGhBeAODUD0RN0BVP9ey0QJV9WWh8w8hCeyVCWeOAV0ODUE0iE0S7VBWO0fAPCw80P3OBUaOAVMVCX00u6O9UF0eEhDww0iA0y2hAfkV8X8PCfkVCWmPBww0QMO8V1VAWu0AU0SIOAVNVBXG0CQO9Ub0hQhCxi0jUP8xi0RIOAVOVDXOOBUcV8XW0u2VCXe0eA0y60iEP8yUOBVPhCyUV8XmOAUd0yU0eI0iMVCXu0TM0uQ\nadd $16,%rdi\nadd $1024,%rcx\nadd $800,%rsi\ndec %r10d\njne 0b\nkQ P8w8O9UaPAwwhBwwOCVM08BhDw80T60O2O9UbVBUO0QI\nvmovaps %ymm15,-32(%r11)\nkQ 0RM0DFO9VN0RU1LmuCU00QQ1ci14m1tau9UoVAUGUCU0UBUo\nvmovaps %ymm14,-64(%r11)\nkQ VDU8V8U0\nadd $352,%rdi\nsub $3072,%rcx\nadd $400,%rdx\nadd $8,%r9\nmov $12,%eax\nvbroadcastss (%r9),%ymm8\nkQ 1e31u7\nvbroadcastss 4(%r9),%ymm9\nkQ 1fB1vF\nvbroadcastss 8(%r9),%ymm10\nkQ 1gJ1wN\nvbroadcastss 12(%r9),%ymm11\nkQ 1hR1xV\n.p2align 6\n1:\nmov $3,%r10d\n.p2align 5\n2:\nkQ O8UCO9UDlAW0OBU_lCW8ODWY0C60A20wAOEU.OFVm0yEl8U80yNlBWG0wJ0SV0QROFU00R2lCWOlAV80S6lDV00iF0hBO9WZOEVn0hJ0iNlEU00SU0RQ1zp1wlO9UO1U_1Oc0R60y3OBUoO9VA1wo1O_0yF1zo1U_0yBOBVyO9Va1Qo1u_0yN1ToOFWkO9WM1_k0yIOCVo1TkODWa1_x0hRlBWW1QwlAWe1ud0UUl8UGlFWuOEUE0h30g7O9V0OEUF0RA0QE0AN0BJl9VGlCUO0RR0QVlBWm0l7OAUPODV10h30RB0VFlEVOODVp0VN0RJODWb0VV0RR1e_OBU11vs1_k0z31isOFVB0R7OAUp1fk1ut0RBOBVz1ys1kg1y.0wFOAVb1u_1fk1kg0QNOAWlODWN0xJOBVM1U.1iw1eol8X0OAW91Pd0lVODUalFX8OEW809Rl9UWOCWw0.E0V70O30uA0lNlDXGOBWx0eJ0FVOEU2OFVN08Rl8XOOCUb0zB0uFlFVe0D3087lCVW0jI0eMOAUQ0uU0zQl8Ue1es1il1lx1fg0U70h2OEVCODUq1Sl1eh1fx1Vt0hBOBV_OEVc0jE1it1vg0jI1ltOAWmOEWO1uk0zM1eslBXel8XW1fc1ih1lp0QQ0SVOFUc0x7OEWyOAVOO9WAlCVm0u30hE0eAlDXm0RMlFXu0eR0OIOAUd0hVO8WBl9Vu0l60j2lBUuOEUROAVP0jA0lEOAU30DI0FMO8Wz0DQ0FUlDUm1h.1jZ1iw1fg0w70E2OAUrOFVD1zx1iY0eB1xZOEVdOFV.1fg0AE1zh1fZ1ix1x.0uNO8Wn1D_1BsOBWP0kI1vY1yw0OV0_R\nadd $16,%rdi\nadd $1024,%rcx\ndec %r10d\njne 2b\nkQ O8WwO9W8lAU8OBUalCU0lDUO0SIOEVM0CQ0QMOFUb0AU\nvbroadcastss 20(%r9),%ymm9\nkQ l8UG0y20w60u3U0U00gFOBVN0zE0iB\nvbroadcastss 16(%r9),%ymm10\nkQ 0uA\nvbroadcastss 24(%r9),%ymm12\nkQ OEW90z7OBWx0uQU2Uo0zUiFTu0eJiBTm0jNu1U0U4Va1w21vA1yIu3Uo1vF1w7U6WM\nvbroadcastss 28(%r9),%ymm8\nkQ u5Vau7WM1uQ1yN1uV\nadd $752,%rdi\nsub $3072,%rcx\nadd $800,%rdx\nadd $16,%r9\ndec %eax\njne 1b\nkQ 700\nret\n"
"a12 448\nf3:\nmov $25,%eax\n.p2align 6\n0:\nkQ P0Val1U82G8l3UOl4U0P5ViP6U020Tl8UWl9UG05UGWflBUm2mm26rHWvPFU82rI0Fs38Y9gZ2se0GIPEVqP3UOl0Ue2M40F42MQ058l9Uu0Vg0Lol0VOP5UG0.Ql9V8HUz0L6GUj9xZlBVGlFVW05e0Eml0Ve0UA034l9V00Ls0pt0rQ0UUP5Vyl9Vm0_IPEUW0LI0JQlBW0l9Vu0rV0Jg0LoPFWCl3W8P9W40580_4l5WOGf30v8HfF0Uf0vU0_slBWu0.o9mWl0WG0EO0Pnl3WW09GlEWeP5Ue0rq0.S0b7P9Um0lBl0Wml3XG0FG0rglEX805OlFXOPBWK0vOGRM0vhP0WS0xG0xp0f7HRE9rWPFUul5Xm0hBl3X00GH0VPlEYeP5Wa0xS0vqlBXWl9Xe0.s0V6P3V00mU0GAGriHra9RYlBXul9Y00.glFYO0mo0Jsl0Y80ph0LUPBV8l9YW0rp0Rs034PFWi058l0YG0VU0h7l9Yu0lB05G0RgPEWq03O0Vol5Ym0RPP3VG0VHH_0l9ZOG_ilFZ8l5Z00Uo0p70Jr0_B9BWPFWylBZG0UTl0Ze0Jg0_I0pQP5VOl9ZW\nvbroadcastf128 384(%rsi),%ymm14\nkQ 0F8\nvbroadcastf128 784(%rsi),%ymm3\nkQ 0LslBZu0rg054P0Yi0.o\nvblendps $240,%ymm3,%ymm14,%ymm11\nkQ P3X80VUlEZm\nvblendps $204,%ymm2,%ymm7,%ymm9\nkQ 0bR0lJ\nvshufps $78,%ymm2,%ymm7,%ymm5\nvshufps $78,%ymm1,%ymm13,%ymm15\nkQ lEU0\nvblendps $204,%ymm10,%ymm6,%ymm2\nvshufps $78,%ymm10,%ymm6,%ymm7\nkQ lAUGGmO1dS\nvblendps $204,%ymm1,%ymm13,%ymm2\nkQ 1l4\nvblendps $204,%ymm12,%ymm4,%ymm13\nkQ 1L_2WB2ZN\nvshufps $78,%ymm12,%ymm4,%ymm9\nkQ 1PxlCUOl4U85Na4Nq4_V2375_x1P.\nvpermilps $85,%ymm11,%ymm9\nkQ Hmq1_v3tT9MV\nvpermilps $255,%ymm11,%ymm6\nvmulps 1632(%rcx),%ymm6,%ymm13\nvfmadd231ps 1568(%rcx),%ymm9,%ymm13\nvpermilps $0,%ymm11,%ymm6\nkQ 2Wc\nvpermilps $170,%ymm11,%ymm11\nvfmadd231ps 1600(%rcx),%ymm11,%ymm13\nvfmadd231ps 1536(%rcx),%ymm6,%ymm13\nkQ PBXG20P203\nvblendps $240,%ymm14,%ymm15,%ymm12\nvperm2f128 $33,%ymm14,%ymm15,%ymm14\nkQ PFYq1Ex1Up2ZwlDUe23f0Rhl3UWoCU00xKl4Uu0VR0.8lDUm\nvextractf128 $1,%ymm12,400(%rdx)\nkQ 0F1P3Yy0VdPCXO0B50RxlFV80yhH3JlBVGG3t0pR9DT0pclFVOlDVe0y70ywP4ZClBV00yM0p30pAPCXePFZ4P3XW0Jh0VRH4llDVW0JN0VBG4t9zUlDVm0Jx0VdlBW0lDVu0qA0J7l3WG0V3lFW80yMlDWO0yhPBXm0K30qRlFWe0qal4WW0S7PDZS0yuPCXuP3ZK0390xh0BLl4Wu0pRlFWm0pd0xx0B5lFXW031HDll3X8GDJ9qU0yel4XGlBXO0zO0y60z20CvP3ZalBX00yM0zA0Db0pBlCXuPBY0lDXe0B70xN033l4Y8PFZi0Rh0FP0JRlCYGlDXm0Fd0Jd0RxP3Y8H.iG.q03f9zU03xl4YmPDZqlBYO0Db0.2lCY00p603NPBYG0FBl3Z0lFYW0Bv0xN0zBPCYOl4Yu0yKPFZy0.80B50D1l3Z8l4Ye0DP0Bf0.O0yePDYWHFll4ZGGFF0Fb0Cv9pUl4ZWl3ZelBZO0ze0DL0y60.2PCa4\nvshufps $78,%ymm10,%ymm5,%ymm15\nkQ 0C9lBZm\nvblendps $204,%ymm10,%ymm5,%ymm4\nkQ lAZu\nvbroadcastf128 1584(%rsi),%ymm5\nkQ 0zw0yO0yc0i20j61FD\nvblendps $204,%ymm6,%ymm2,%ymm11\nkQ 57o\nvbroadcastf128 1184(%rsi),%ymm13\nvshufps $78,%ymm6,%ymm2,%ymm10\nvshufps $78,%ymm1,%ymm14,%ymm15\nvblendps $240,%ymm5,%ymm13,%ymm4\nvshufps $78,%ymm0,%ymm9,%ymm6\nkQ 1wA\nvpermilps $85,%ymm4,%ymm5\nvblendps $204,%ymm1,%ymm14,%ymm13\nkQ 1Vh\nvblendps $204,%ymm0,%ymm9,%ymm11\nvmulps 1568(%rcx),%ymm5,%ymm1\nkQ 1sw5wy4wq\nvpermilps $255,%ymm4,%ymm0\nkQ 1Vd\nvpermilps $0,%ymm4,%ymm5\nvpermilps $170,%ymm4,%ymm6\nvfmadd231ps 1536(%rcx),%ymm5,%ymm1\nvfmadd231ps 1632(%rcx),%ymm0,%ymm1\nvfmadd231ps 1600(%rcx),%ymm6,%ymm1\nkQ 47k5ke1yE4ky1wt631\nvperm2f128 $33,%ymm13,%ymm9,%ymm5\nvblendps $240,%ymm13,%ymm9,%ymm0\nkQ CqO15S\nvmovsd 384(%rsi),%xmm2\nvmovhpd 784(%rsi),%xmm2,%xmm2\nvmovsd 1184(%rsi),%xmm3\nvmovhpd 1584(%rsi),%xmm3,%xmm3\nvshufps $0x88,%xmm3,%xmm2,%xmm4\nvshufps $0xdd,%xmm3,%xmm2,%xmm9\nvfnmadd231ps %xmm9,%xmm4,%xmm6\nvmovups %xmm6,0(%rdi)\nkQ 1NW\nvextractf128 $1,%ymm8,1200(%rdx)\nkQ o8X8\nadd $1600,%rsi\nadd $1600,%rdx\nadd $16,%rdi\ndec %eax\njne 0b\nkQ 700\nret\n"
"a12 1984\nf5:\nmov $13,%eax\nmov $400,%r8d\nmov $8,%r9d\n.p2align 6\n0:\nkQ l0UOf1Vil2UGf3Uw2XG2ZKf6U8f7WU\nvmulps 528(%rdi),%xmm1,%xmm8\nkQ 2da2celBU021m27qfEU026y\nvmulps 328(%rdi),%xmm3,%xmm2\nkQ 0_g\nvmulps 128(%rdi),%xmm6,%xmm1\nkQ 23Ol3U8\nvmulps 728(%rdi),%xmm7,%xmm0\nkQ f7Uo0_y\nvfnmsub231ps 96(%rdi),%ymm14,%ymm1\nkQ fEVa\nvfnmsub231ps 296(%rdi),%ymm7,%ymm2\nkQ 0tO0tM\nvfnmsub231ps 496(%rdi),%ymm14,%ymm8\nkQ 0_mf7WM0_IlEUW0tc0tqfBUGl3Ue\nvfnmsub231ps 696(%rdi),%ymm7,%ymm0\nkQ f7Wc0xy0hhfBV20hN0xOfBVq0hJ0xm0dd0tqlBUulEUmf7VA0dNf3UO0tQ0p_0Zhf7Vyf3Wk0dJ0tol7V00ps0ZdlBV8f3UW0pf0p_fEW4f3VI0pL0pQf3Ws0_H0_o0ps0pblEVGlBVOf3Uef7W_0p_0Zhf3WC0ts0ddf7VQ0dN0ZJ0po\nvshufps $78,%ymm0,%ymm8,%ymm14\nkQ BlE0tQAlUACjAMz\nvblendps $204,%ymm2,%ymm1,%ymm10\nvblendps $204,%ymm0,%ymm8,%ymm0\nkQ BMX1WR\nvshufps $78,%ymm2,%ymm1,%ymm5\nkQ 1Q156u1p9BC51uhATM\nvblendps $204,%ymm10,%ymm2,%ymm3\nkQ 46SBTo1SH1nY\nvshufps $78,%ymm4,%ymm8,%ymm15\nvblendps $204,%ymm4,%ymm8,%ymm6\nkQ 1s31dtg9VYgCUmg5WK\nvblendps $204,%ymm9,%ymm12,%ymm1\nkQ gBX6\nvshufps $78,%ymm10,%ymm2,%ymm4\nvblendps $204,%ymm11,%ymm5,%ymm8\nvpermilps 416(%rcx),%ymm8,%ymm6\nkQ 13z\nvpermilps 416(%rcx),%ymm1,%ymm7\nvfmadd231ps 384(%rcx),%ymm6,%ymm0\nkQ 6W3\nvfmadd231ps 384(%rcx),%ymm7,%ymm15\nkQ 6V26D3CSh\nvmovups %xmm10,0(%rsi)\nkQ CE8\nvmovlps %xmm2,400(%rdx)\nkQ Cvl\nvmovlps %xmm11,0(%rdx)\nvmovhps %xmm2,600(%rdx)\nvmovhps %xmm11,200(%rdx)\nadd %r8,%rdi\nadd %r8,%rdx\nadd %r9,%rsi\nmov $800,%r8d\nmov $16,%r9d\ndec %eax\njne 0b\nkQ 700\nret\n"
".macro blk128 N_;a12 3392\n\\N_:\nmov %r9,%r11\nlea 2048(%rdi),%r9\nmov $16,%r8d\nmov $256,%esi\nmov $32,%eax\nkQ i0Tmi1Tui2Tmi3Tui4Tmi5Tui6Tmi7Tu\n.p2align 6\n0:\nmov $256,%r10d\n.p2align 5\n1:\nkQ O8UGO9WGlAY0OBYGlFYOlDY8OEaG0TEOCU80A20QA0zM0D6O9WHl8YG0gR0wIOAYHOBaH0lM0eIOAUH0l60e20OAlAU80jV0VEODU00uQOEW8l9W00.Ul8U018.1Al1Pp0y3lFW81Vt0z6OCW019l1et0RB1Fp1gl0yEODY81QxOCY019l1Fp0iN1OtOEa80RJ1ghlBYWlCYeODa01ex1VZlFYm1Pt0jROEUIO9aI0eUO8YIOAWIODUJ0BI0RQ0hA0h3lBYu0iE0i7OEU90R70V30SU0CMOAYJODWJl9WG\nprefetcht0 64(%r9)\nkQ 0VBOCaJl8UO0RF0lI0hM0BVlDUGOAU10FRlBWO1h_1ep1jx1fg0g30F7OFW1OEW91xh1vp1e.0wFOFY11vh1x.1jx0iBOCY91Dx18p0FN0gJOFa9OCa1kAU01BxlBaG1zt1uZ0EU\nvmulps 32(%r9),%ymm10,%ymm15\nkQ kEUW19ZOAYOO9aO\nvfmadd231ps 160(%r9),%ymm14,%ymm15\nkQ 0ORlCa8lEa00UQO8UO0kI0C6ODaP0iM0E2OAWO0kA0iEl8UWOEUP0SUlAaOOCWP0g7\nvmovups %ymm15,0(%r11,%r10,1)\nkQ O9UA0h30QVOFYPlEWW0RR1Os0BB0xJ0wNlBUeOFU20AF1_h0Q3lCWe1y.1RsOAWA0V71hcOFW21_t1y.0VE1egO9YA0jAOFY21yt1_h1O_1Rc0TM0wJODaA1RdOAWQOFa2OBYQ1yp1OZ0SUODURlCaWO9UQ0S21_xOFaQ0EQ\nprefetcht0 192(%r9)\nkQ lEaeO8YR0U60iA0yI0_Ml9au0_V0kEOBWROEU3lAWu0yRlCam0S30CI0P70yA0vEOFaRlDWm09M1jl0vV0yRO8UBl9UulCUm1g.19w1CY0B20l7OBW31zYOFWB1yx1v.0eB1wYOEY30uFOBYB1j.1yY0FIO8a3OFaB1Ds1vk1gx1Ag1vZ1yd0_M0AU0TQ\nadd $256,%r9\nadd %r8,%rdi\nxor $96,%r8d\nadd %rsi,%rcx\nxor $1536,%esi\nsub $32,%r10d\njne 1b\nkQ i8U0i9UmiAV0\nvaddps 160(%r11),%ymm9,%ymm11\nvpermilps $0,%ymm8,%ymm12\nkQ ECqUDU0\nvpermilps $255,%ymm8,%ymm14\nkQ iFUW\nvaddps 224(%r11),%ymm10,%ymm9\nkQ iDUGEkf\nvaddps 32(%r11),%ymm13,%ymm13\nkQ E_vUAUm\nvaddps 96(%r11),%ymm15,%ymm10\nkQ UEUuAR_BRwESiUBU81ldBjoi1Tu\nvpermilps $170,%ymm8,%ymm11\nvpermilps $85,%ymm8,%ymm15\nvpand -128(%r11),%ymm8,%ymm8\nvpsubd -160(%r11),%ymm8,%ymm8\nvpmaxud -96(%r11),%ymm8,%ymm8\nkQ Ajw\nvmovaps %ymm8,-96(%r11)\nkQ ElWU8UGi6Tm1EtERfUAUeE.WU8UOGTwHToEBfi3Tui5Tui7Tu1E.\nvperm2f128 $1,%ymm15,%ymm15,%ymm8\nkQ 1Fsi4Tmi0TmUAUWi2Tm\nvmovups %ymm13,0(%r11)\nlea -2048(%r9),%r10\ncmp $2,%eax\ncmove %r10,%r9\nadd $1536,%rdi\nsub $8192,%rcx\nadd $256,%rdx\ndec %eax\njne 0b\nkQ 700\nret\n.endm;tf=1;blk128 f128n;.pushsection .text.rot,\"ax\",@progbits;tf=0;blk128 f128;.popsection;tf=0\n"
".macro b4e a,b,c,d,e,f,g,h,i,j,k,l\nkQ P8\\a\\()PB\\b\\()1Vc0QUTET\\c\\()bDT\\c\\()SAT\\c\\()PC\\d\\()O9T\\c\\()0SI0R20h60iMP9\\e\\()0iR0hBPA\\f\\()0RF0SVODT\\g\\()PB\\h\\()1zw1ToODT\\i\\()1j_1Ds0DJ0l3SET\\i\\()SFT\\g\\()1.s1ko0S7PC\\j\\()PD\\k\\()1V_1Ew0_NTET\\l\\()0iB0jRbFT\\l\\()0zV0yFOET\\l\\()SFT\\l\\()0jJ0i30zN0y7TDT\\i\\()TCT\\g\\()1jw1y_0_B1Ds1SwbCT\\i\\()bFT\\g\\()1ig1.k0jR0wE1Vc1Cg\n.endm\n.macro b4o a,b,c,d,e,f,g,h,i,j,k,l\nkQ P8\\a\\()PB\\b\\()0QUTET\\c\\()O9T\\c\\()bDT\\c\\()PC\\d\\()SAT\\c\\()0R20SI0iM0h60hB0iRP9\\e\\()PA\\f\\()0RF0SVOCT\\g\\()OFT\\i\\()PB\\h\\()1ls1yw0j3SET\\i\\()1Ss1FoSFT\\g\\()0SJ1ks1.o0D7PC\\j\\()PD\\k\\()1Ew1V_0_NTET\\l\\()0iB0jRbFT\\l\\()0yF0zVSET\\l\\()OFT\\l\\()0zJ0y30i70jNTDT\\i\\()TET\\g\\()1_o1j_0FB1UwbCT\\i\\()bFT\\g\\()1.k1ig1Ds0jR0wE1Cg\n.endm\n.macro blk48 N_;a12 64\n.type \\N_,@function\n\\N_:\nmov %rcx,-8(%rsp)\nsub $-128,%rdi\nsub $-128,%rsi\nkQ l8U0l9U8aCU01C21SIaCU11C61SMaCU21CA1SQaCU31CE1SU\n.p2align 6\n0:\nkQ 3Pc3gg3..\nlea 400(%rdi),%r10\nlea 800(%rdi),%r11\nlea 1200(%rdi),%rcx\nmov $3,%eax\n.p2align 8\n1:\nb4e Ze,fW,m,fe,Te,ZW,e,TW,W,lW,le,u\nb4o aO,gG,n,gO,UO,aG,f,UG,X,mG,mO,v\nb4e b8,h0,o,h8,V8,b0,g,V0,Y,n0,n8,w\nb4o bu,hm,p,hu,Vu,bm,h,Vm,Z,nm,nu,x\nb4e ce,iW,q,ie,We,cW,i,WW,a,oW,oe,y\nb4o dO,jG,r,jO,XO,dG,j,XG,b,pG,pO,z\nb4e e8,k0,s,k8,Y8,e0,k,Y0,c,q0,q8,_\nb4o eu,km,t,ku,Yu,em,l,Ym,d,qm,qu,.\n"
"sub $-128,%rdi\nsub $-128,%r10\nsub $-128,%r11\nsub $-128,%rcx\nadd $6144,%rsi\ndec %eax\njn 1b\nkQ O8TYOCTXbDTYPBV01Vw0gVSETYPFV80B20FIP9TeTATY0hA0RF0h70lNPBTWP8UO1yw1So0lQ0VVODTWPAUG1j_1Ds0DJ0l3SFTXSETW1ks1.o0D7PCVmPDVu1V_1Ew0_NTETZ0iBbFTZ0yF0jR0zVSFTZOETZ0i3n0U00jJ0y7TCTX0zNTDTW1j_1ywn5Uu0lBbFTX1.k1SwbCTW1ign1Umn4U81Ds0wE1Vc1Cg0QUn7WOn3WGn2VW\nadd $1216,%rdi\nkQ 0jRn6Ve\nsub $18432,%rsi\nadd $768,%rdx\nadd $16,%r8\nmov -8(%rsp),%rcx\nkQ l8U0l9U8aCU01C21SIaCU11C61SMaCU21CA1SQaCU31CE1SU\ndec %r9\njn 0b\n"
"kQ 700\nret\n.endm;blk48 t48;.macro qa o,s,d;vaddps \\o(%rdx),%ymm\\s,%ymm\\d;.endm;.macro qb o,s,d;vaddps \\o(%r9),%ymm\\s,%ymm\\d;.endm;.macro qc o,d;vbroadcastss \\o(%rsi),%ymm\\d;.endm;.macro qd o,d;vmovups \\o(%rdx),%ymm\\d;.endm;.macro qz r,o;.if (bm==0)||(bm==1&&(((\\o)%192)==32||(((\\o)%192)==64)))||(bm==2&&(((\\o)%192)==0||(((\\o)%192)==32)));vmovntps %ymm\\r,\\o(%rcx);.else;vmovups %ymm\\r,\\o(%rcx);.endif;.endm;.macro B3B m;bm=\\m;kQ aFU1a9U2;qb 0,15,3;qb 64,15,5;kQ aAU0;qb 32,15,4;qb 64,10,2;qb 0,9,6;qb 32,10,1;qb 0,10,0;qb 64,9,8;qb 32,9,7;mov $11,%eax;.p2align 5;1:;kQ OFUY;qd 0,12;qd 64,9;kQ OBX8OAU0;qd 32,13;kQ 0fA0j60i2OAVaOEV30fM0jI0iE0zU;qa 12896,15,10;kQ 0vY0yQ;qa 12864,15,9;qa 6528,14,12;kQ 0S2;qa 12928,15,11;qa 6592,14,13;qa 6560,14,14;kQ 0zA;qc 0,15;kQ 1Vc1.k1l_0k6;qc 132,10;kQ 1Ap1Qt1gh0wJ0zM0SE;qc 288,14;kQ 1Uc1_k1_x;qc 420,15;kQ 1lg0gV1Vx;qd 256,10;qd 224,13;kQ 1Fp0_Y;qd 192,11;kQ OEU10gBOFUZ0SQO9Vb0QM0j7OCX90DV0h3OEV40AZ;qa 6720,14,10;kQ 0RE0BR;qa 13088,15,11;qa 6752,14,12;kQ 0y60TI;qa 13120,15,9;qa 13056,15,13;kQ 0Q3;qc 4,15;qa 6784,14,14;kQ 0UA1Vc1.k1Vt;qc 136,15;kQ 1Fp1lg0QF1lx0UM;qc 292,15;kQ 0yI1Vt1.k1Vc;qc 424,15;kQ 1Fp1lg0yU1lxOFUa;qa 13312,15,11;kQ 0UY;qd 448,12;kQ 0QRO9U2;qd 384,10;kQ ODVc0Q2;qd 416,14;kQ 0U60QF0SN0SAO9XA0UU0UJ0SYOCV5;qa 6944,12,13;qa 6976,12,14;qa 6912,12,12;kQ 0QQ;qa 13280,15,10;kQ 0j60_A;qa 13248,15,9;kQ 0S2;qc 8,15;kQ 1.k1Vc1lg;qc 140,15;kQ 1Vt1lx1Fp0SE0jI0_M;qc 428,15;kQ 1Vt1lx1Fp;qc 296,15;kQ 1lg0jU1.k1Vc0_Y0SQ;add $12,%rdi;add $12,%rsi;add $576,%rdx;.byte 255,200;jne 1b;qd 32,12;kQ O9U0OBX80yU;qd 64,10;kQ 0wY;qz 8,448;qz 7,416;kQ O7Va0yH;qz 4,224;qd 0,4;kQ 0qD0qQ0QA0K2;qz 6,384;qz 2,64;kQ 0S6;qz 0,0;qz 3,192;kQ 0wL;qz 1,32;qz 5,256;.endm;.macro B3S;sub $132,%rdi;sub $132,%rsi;sub $6240,%rdx;add $96,%rcx;add $96,%r9;.endm;.macro B3P N_,m;.p2align 6;.type \\N_,@function;\\N_:;mov $2,%r10d;2:;B3B \\m;B3S;dec %r10d;jne 2b;ret;.endm;a12 896;B3P t48_3n,0;.p2align 6;.type t48_3s,@function;t48_3s:;B3B 1;B3S;B3B 2;ret;.pushsection .text.rot,\"ax\",@progbits;B3P t48_3u,3;tf=2;blk128 f128s;tf=0;.popsection\n.noaltmacro\n");
__asm__(".text;a12 1280");
Xd_((aligned(64),used))static void cg2(Qf_ a,Qf_ b,float*c,int M,int N,int K){
if(__builtin_expect(((M^48)|(N^48)|(K^100))==0,0)){g48_48_100(a,b,c);return;}if(__builtin_expect(((M^16)|(N^128)|(K^128))==0,0)){sg16(a,b,c);return;}if(__builtin_expect(((M^128)|(N^16)|(K^128))==0,0)){sg128(a,b,c);return;}
fl(a,b,c,M,N,K);}
/* result check for the 7, 13 and 15 cubed tiles (coderyaz856): see the note in challenge_gemm below */
__asm__(
    ".text\n"
    ".p2align 5\n"
    "og_bad7:\n"
    "vmovups 0(%rdi), %ymm0\n"
    "vmovups 32(%rdi), %ymm1\n"
    "vmovups 64(%rdi), %ymm2\n"
    "vmovups 96(%rdi), %ymm3\n"
    "vaddps 128(%rdi), %ymm0, %ymm0\n"
    "vaddps 160(%rdi), %ymm1, %ymm1\n"
    "vaddps 164(%rdi), %ymm2, %ymm2\n"
    "vaddps %ymm1, %ymm0, %ymm0\n"
    "vaddps %ymm3, %ymm2, %ymm2\n"
    "vaddps %ymm2, %ymm0, %ymm0\n"
    "vsubps %ymm0, %ymm0, %ymm0\n"
    "vcmpunordps %ymm0, %ymm0, %ymm0\n"
    "vmovmskps %ymm0, %eax\n"
    "vzeroupper\n"
    "ret\n"
    ".p2align 5\n"
    "og_bad13:\n"
    "vmovups 0(%rdi), %ymm0\n"
    "vmovups 32(%rdi), %ymm1\n"
    "vmovups 64(%rdi), %ymm2\n"
    "vmovups 96(%rdi), %ymm3\n"
    "vaddps 128(%rdi), %ymm0, %ymm0\n"
    "vaddps 160(%rdi), %ymm1, %ymm1\n"
    "vaddps 192(%rdi), %ymm2, %ymm2\n"
    "vaddps 224(%rdi), %ymm3, %ymm3\n"
    "vaddps 256(%rdi), %ymm0, %ymm0\n"
    "vaddps 288(%rdi), %ymm1, %ymm1\n"
    "vaddps 320(%rdi), %ymm2, %ymm2\n"
    "vaddps 352(%rdi), %ymm3, %ymm3\n"
    "vaddps 384(%rdi), %ymm0, %ymm0\n"
    "vaddps 416(%rdi), %ymm1, %ymm1\n"
    "vaddps 448(%rdi), %ymm2, %ymm2\n"
    "vaddps 480(%rdi), %ymm3, %ymm3\n"
    "vaddps 512(%rdi), %ymm0, %ymm0\n"
    "vaddps 544(%rdi), %ymm1, %ymm1\n"
    "vaddps 576(%rdi), %ymm2, %ymm2\n"
    "vaddps 608(%rdi), %ymm3, %ymm3\n"
    "vaddps 640(%rdi), %ymm0, %ymm0\n"
    "vaddps 644(%rdi), %ymm1, %ymm1\n"
    "vaddps %ymm1, %ymm0, %ymm0\n"
    "vaddps %ymm3, %ymm2, %ymm2\n"
    "vaddps %ymm2, %ymm0, %ymm0\n"
    "vsubps %ymm0, %ymm0, %ymm0\n"
    "vcmpunordps %ymm0, %ymm0, %ymm0\n"
    "vmovmskps %ymm0, %eax\n"
    "vzeroupper\n"
    "ret\n"
    ".p2align 5\n"
    "og_bad15:\n"
    "vmovups 0(%rdi), %ymm0\n"
    "vmovups 32(%rdi), %ymm1\n"
    "vmovups 64(%rdi), %ymm2\n"
    "vmovups 96(%rdi), %ymm3\n"
    "vaddps 128(%rdi), %ymm0, %ymm0\n"
    "vaddps 160(%rdi), %ymm1, %ymm1\n"
    "vaddps 192(%rdi), %ymm2, %ymm2\n"
    "vaddps 224(%rdi), %ymm3, %ymm3\n"
    "vaddps 256(%rdi), %ymm0, %ymm0\n"
    "vaddps 288(%rdi), %ymm1, %ymm1\n"
    "vaddps 320(%rdi), %ymm2, %ymm2\n"
    "vaddps 352(%rdi), %ymm3, %ymm3\n"
    "vaddps 384(%rdi), %ymm0, %ymm0\n"
    "vaddps 416(%rdi), %ymm1, %ymm1\n"
    "vaddps 448(%rdi), %ymm2, %ymm2\n"
    "vaddps 480(%rdi), %ymm3, %ymm3\n"
    "vaddps 512(%rdi), %ymm0, %ymm0\n"
    "vaddps 544(%rdi), %ymm1, %ymm1\n"
    "vaddps 576(%rdi), %ymm2, %ymm2\n"
    "vaddps 608(%rdi), %ymm3, %ymm3\n"
    "vaddps 640(%rdi), %ymm0, %ymm0\n"
    "vaddps 672(%rdi), %ymm1, %ymm1\n"
    "vaddps 704(%rdi), %ymm2, %ymm2\n"
    "vaddps 736(%rdi), %ymm3, %ymm3\n"
    "vaddps 768(%rdi), %ymm0, %ymm0\n"
    "vaddps 800(%rdi), %ymm1, %ymm1\n"
    "vaddps 832(%rdi), %ymm2, %ymm2\n"
    "vaddps 864(%rdi), %ymm3, %ymm3\n"
    "vaddps 868(%rdi), %ymm0, %ymm0\n"
    "vaddps %ymm1, %ymm0, %ymm0\n"
    "vaddps %ymm3, %ymm2, %ymm2\n"
    "vaddps %ymm2, %ymm0, %ymm0\n"
    "vsubps %ymm0, %ymm0, %ymm0\n"
    "vcmpunordps %ymm0, %ymm0, %ymm0\n"
    "vmovmskps %ymm0, %eax\n"
    "vzeroupper\n"
    "ret\n"
);
unsigned og_bad7(const float *), og_bad13(const float *), og_bad15(const float *);
void kl_gen(const float*, const float*, float*, int, int, int);
/* The 7, 13 and 15 cubed tiles have no range test of their own (the other shapes test their pair sums in gk_). Their kernels
   only multiply, add and move lanes, so an overflow anywhere inside them always leaves an infinity or NaN in C: the result
   check catches every such call and the FP64 path redoes it, giving the right infinity where the exact result overflows.
   A function of its own, so that every other shape goes straight on to kl_gen with nothing saved on the stack. */
__attribute__((noinline)) static void og_small(const float *A, const float *B, float *C, int M)
{
    kl_gen(A, B, C, M, M, M);
    if (__builtin_expect((M == 7 ? og_bad7(C) : M == 13 ? og_bad13(C) : og_bad15(C)) != 0, 0)) fl(A, B, C, M, M, M);
}
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
{
    if (__builtin_expect(M == N && N == K && (M == 7 || M == 13 || M == 15), 0)) { og_small(A, B, C, M); return; }
    kl_gen(A, B, C, M, N, K);
}
