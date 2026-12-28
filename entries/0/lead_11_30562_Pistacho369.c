/* The 48 x 48 block now writes directly into C at any alignment using
 * cacheable stores. No alignment bounce buffer or post-copy. */
/* MIT. Rias by Pistacho369 and OpenAI Codex. Based on kamenlevi #30463
 * with the notices below. New cache-blocked strip kernel for arbitrary
 * rectangles. Overlap the last strip only after completing all k panels.
 * Vector inner products for N=1 and direct tiles for strided short tails.
 * Scale protection starts at a smaller exponent gap, explicit empty shapes,
 * 64-bit counters, GNU-compatible macro arguments also accepted by LLVM.
 */
/* Changes by kamenlevi, December 2026: the 45 and 63 cubed tiles and packing strips in new instruction orders. Direct source: autoprize #28123 by tcb_dna, MIT; credits follow. 23 cubed: new, 4 pairs of steps as (a+b')(a'+b), tiles of 3 rows by 3 vectors after a first tile that packs B. 7 cubed: new, two steps to one 8-byte broadcast, at the entry itself. 50 cubed: new packing strip. 31 cubed: packed strip at a fixed distance from C. */
/* n0-shape-paths-82: autoprize #27188 by saatvik-viniak with changes by tcb_dna, 2026-12-24 (MIT). Its tiles, its order and places of the code; new here:
 * 63 cubed: its looped 4 by 16 tile of 45 cubed extended to 4 * 15 + 3 depth steps and written out without the loop, with a packing strip for 3 first rows.
 * 31 and 50 cubed: only the row sums that are used, four rows added up by unpack and shuffle (the latter as #27305 by doofzijing, MIT).
 * 100 cubed: exact row sums and the last columns 5 rows at a time, as #27165 by karnati praveen (MIT).
 * 45, 50, 63 and 100 cubed, 16x128x128: packed block at the first of 8 places whose address bits differ from those of A, B and C;
 * tried from the first to the last at 45 cubed and from the last to the first at the others.
 * Row and column sums of 63 cubed, 48x48x100 and 128x16x128, row sums of 45 cubed and column sums of 50 and 100 cubed in that block too.
 * 31 cubed (rows 3 to 30), 63 cubed, 48x48x100: another order of the instructions in the tile.
 * 13 cubed asked for directly, the other cubes through the table. */
/* Derived from autoprize entry #26336 by tcb_dna; changes by saatvik-viniak: its 50 cubed tile and packing strip unchanged but at another code address, looped 4x16 tile for 45 cubed, 100 cubed with B packed in tile order, 16x128x128 with the tile of #26133 by SohaibAli9, 48x48x100 with streaming stores when C is aligned (all as in our #26526); 128x16x128 with the tile of our #26250 at another code address and the column sums of #26769 by isultanov; 15 cubed with the tile of #26717 by doofzijing; 13 cubed first tile in a searched instruction order. */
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
#define Bc _mm256_broadcast_ss
#define Lo _mm256_castps256_ps128
#define Hi _mm256_extractf128_ps
#define Zx Jd
void challenge_gemm(const float*,const float*,float*,int,int,int);
typedef __m256 V;typedef int64_t L;typedef signed char G;
#define AI __attribute__((Jn))static inline
#define NI __attribute__((noinline,noclone,no_reorder,aligned(64)))static
#define NG(n) __asm__(".p2align 12;.skip " #n);NI
#define GA const float*a,const float*b,float*c
/* ---- 50 and 100 cubed: complete paths of autoprize #26239 by saatvik-viniak (MIT; also in #26286 by Lexovian, MIT), derived from #26133 by SohaibAli9
 * (MIT); order of the 2 by 32 group: SohaibAli9, on #16920 by Lexovian, from #8776 and #7467 by apullin, #12473 and #3541 by tcb_dna, #3119 by tugay, #2589 and
 * #3033 by saatvik-viniak. Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan). */
static float RW[73728]__attribute__((aligned(4096)));
/* pk: the packed block at the first (d < 0: last) of 8 places in RW whose address bits 15 to 24 (upper five xor lower five) differ from those of A, B and C; the first place if none does: tcb_dna */
static inline __attribute__((Jn))unsigned hb(const float*p){size_t x=(size_t)p>>15;return 1u<<((x^x>>5)&31);}
static inline __attribute__((Jn))float*pk(const float*a,int64_t m,const float*b,int64_t n,const float*c,int64_t l,int64_t d){unsigned h=hb(a)|hb(a+m-1)|hb(b)|hb(b+n-1)|hb(c)|hb(c+l-1);
if(m>8192)h|=hb(a+m/2);if(n>8192)h|=hb(b+n/2);if(l>8192)h|=hb(c+l/2);float*o=(float*)(((size_t)RW+32767)&~(size_t)32767),*p=d>0?o:o+57344;
_Pragma("GCC unroll 1")for(int k=0;k<8;k++,p+=d)if(!(h&hb(p)))return p;return o;}
#define HH(a,b)Je(Jf(a,b),_mm256_unpackhi_ps(a,b))
#define H2(a,b)Je(Ja(a,b,0x44),Ja(a,b,0xee))
#define XI1(R,a,x,K){V v[8];_Pragma("GCC unroll 8")for(int t=0;t<8;t++)v[t]=R((a)+t*(K));V p=H2(HH(v[0],v[1]),HH(v[2],v[3])),q=H2(HH(v[4],v[5]),HH(v[6],v[7]));V z_=Je(Ji(p,q,0x20),Ji(p,q,0x31));Jk(x,_mm256_xor_ps(z_,_mm256_set1_ps(-0.f)));}
#define LU Jb
static const __m256i m7_={-1,-1,-1,0xffffffff};
__asm__(".text;.p2align 12;.skip 3584");
__asm__(".text\n"
".altmacro;.macro KY ZZ,GG;kk=y\\ZZ\\()_\\GG-kb;.endm;.macro KZ BB,ZZ;g=s-(\\BB);ok=(g>=0)&(g<NG);.if SQ;kk=g*4+\\ZZ-kb;.if HG*(\\ZZ<2);.if g==NG-1;ok=0;.endif;.endif;.elseif ok;.if g<8*FB;kk=g/8*32+g-g/8*8+\\ZZ*8-kb;.else;KY \\ZZ,%g;ok=kk+kb>=0;.endif;.endif;.endm;.macro B BB,ZZ,VV,DD;KZ \\BB,\\ZZ;.if ok;vmovups kk*PS+32*\\VV(%rsi),%ymm\\DD;.endif;.endm;.macro A BB,ZZ,RR,DD;KZ \\BB,\\ZZ;.if ok;vbroadcastss kk*4-128(%r\\RR),%ymm\\DD;.if PA*(((kk+kb)&15)==0);prefetcht0 kk*4-128+PA(%r\\RR);.endif;.endif;.endm;.macro AD BB,ZZ,RR,DD;KZ \\BB,\\ZZ;.if ok;vbroadcastsd kk*4-128(%r\\RR),%ymm\\DD;.endif;.endm;.macro W BB,ZZ,DD,XX;KZ \\BB,\\ZZ;.if ok;vpermilps $0xb1,%ymm\\XX,%ymm\\DD;.endif;.endm;.macro P BB,DD,XX,YY;KZ \\BB,0;.if ok;vaddps %ymm\\YY,%ymm\\XX,%ymm\\DD;.endif;.endm;.macro F BB,ZZ,DD,XX,YY;KZ \\BB,\\ZZ;.if ok;vfmadd231ps %ymm\\YY,%ymm\\XX,%ymm\\DD;.endif;.endm;.macro U0 NN,DD,RR;.if s==\\NN;vmovups \\DD(%rsi),%ymm\\RR;.endif;.endm;.macro U1 NN,DD,GG,RR;.if s==\\NN;vbroadcastss \\DD(%r\\GG),%ymm\\RR;.endif;.endm;.macro U2 NN,AA,BB,CC;.if s==\\NN;vfmadd231ps %ymm\\AA,%ymm\\BB,%ymm\\CC;.endif;.endm;.macro U3 NN,RR,DD;.if s==\\NN;vmovups %ymm\\RR,\\DD(%rdx);.endif;.endm;.macro U4 NN,DD,RR;.if s==\\NN;vmovups \\DD(%rcx),%ymm\\RR;.endif;.endm;.macro U5 NN,DD,RR;.if s==\\NN;vbroadcastss \\DD(%r8),%ymm\\RR;.endif;.endm;.macro U6 NN,AA,BB,CC;.if s==\\NN;vaddps %ymm\\AA,%ymm\\BB,%ymm\\CC;.endif;.endm;.macro T NN,II:vararg;.if s==\\NN;\\II;.endif;.endm;.macro XQa RR,UU;vbroadcastss \\RR*SA+4*i(%rdi),%ymm\\UU;.endm;.macro XQf AA,UU,XX;vfmadd231ps %ymm\\XX,%ymm\\UU,%ymm\\AA;.endm;.macro XQz NN;vxorps %xmm\\NN,%xmm\\NN,%xmm\\NN;.endm;.macro XQs AA,OO,BB;vmovups %ymm\\AA,\\OO(%\\BB);.endm;.macro XRv ZZ,VV,XX,NN;MX=(\\VV==VR-1)*MK;.if MX;vmaskmovps \\ZZ*SB+32*\\VV(%rsi),%ymm15,%ymm\\XX;.else;vmovups \\ZZ*SB+32*\\VV(%rsi),%ymm\\XX;.endif;.if SWD*(\\ZZ>1);vblendps $0xaa,(5-\\ZZ)*SB+32*\\VV(%rsi),%ymm\\XX,%ymm15;vmovaps %ymm15,x\\ZZ\\()_\\VV(%r8);.else;vmovaps %ymm\\XX,x\\ZZ\\()_\\VV(%r8);.endif;r=0;.rept HR;XQf %(r*VR+\\VV+A2*(\\ZZ-\\ZZ/2*2)),%(HR*VR+VR+r),\\XX;r=r+1;.endr;.if \\ZZ==1;vfnmadd231ps x0_\\VV(%r8),%ymm\\XX,%ymm\\NN;.endif;.endm;.macro XRz ZZ;i=\\ZZ;.if PB;prefetcht0 (PB+\\ZZ)*SB(%rsi);prefetcht0 (PB+\\ZZ)*SB+32*VR-4(%rsi);.if VR>2;prefetcht0 (PB+\\ZZ)*SB+64(%rsi);.endif;.endif;r=0;.rept HR;XQa %r,%(HR*VR+VR+r);r=r+1;.endr;v=0;.rept VR;XRv \\ZZ,%v,%(HR*VR+VR+HR),%(HR*VR+v);v=v+1;.endr;.endm;.macro XRe AA,BB;vaddps %ymm\\AA,%ymm\\BB,%ymm\\BB;.endm;.macro Ssv3;F 1,0,7,9,10;U3 28,7,496;B 0,2,-8,14;B 0,2,-7,9;B 0,2,-6,13;A 0,2,10,12;B 0,2,-5,10;U4 25,96,9;F 0,2,0,9,11;U3 26,1,32;F 0,2,4,9,12;F 0,2,5,10,12;F 0,2,1,10,11;F 0,2,2,14,11;F 0,2,6,14,12;A 0,1,di,10;A 0,0,10,9;F 0,2,3,13,11;F 0,2,7,13,12;U6 26,13,11,2;B 0,0,4,13;U3 25,3,96;A 0,0,di,11;B 0,1,1,12;P 0,15,10,13;U3 25,2,64;P 0,14,11,12;F 0,0,0,14,15;B 0,0,6,14;P 0,12,9,12;P 0,13,8,13;U6 27,13,14,1;B 0,1,3,15;F 0,0,4,12,13;P 0,13,10,14;P 0,12,11,15;F 0,0,1,12,13;A 0,3,di,12;A 0,3,10,13;P 0,14,8,14;P 0,15,9,15;F 0,0,5,15,14;B 0,3,-4,15;B 0,3,-3,14;U6 25,13,8,0;F 0,3,2,14,12;U6 29,10,9,7;F 0,3,6,14,13;F 0,3,3,15,12;F 0,3,7,15,13;U5 25,12,10;B 0,3,-2,14;B 0,3,-1,15;U6 25,13,9,3;F 0,3,4,14,13;F 0,3,0,14,12;F 0,3,5,15,13;F 0,3,1,15,12;B 0,1,8,12;B 0,0,13,13;P 0,14,11,12;P 0,15,10,13;U3 24,0,0;F 0,0,2,14,15;P 0,14,9,12;B 0,0,14,12;B 0,1,11,15;P 0,13,8,13;U3 25,5,432;U6 27,10,14,5;P 0,10,10,12;U3 24,4,400;U6 31,10,11,6;P 0,11,11,15;F 0,0,6,14,13;U5 24,8,13;U6 26,10,8,4;F 0,0,3,11,10;U4 24,64,11;P 0,9,9,15;U4 24,32,14;U3 24,6,464;P 0,10,8,12;U4 24,0,8;A -1,1,10,8;A -1,2,di,11;.endm;HG=0;NG=25;FB=3;PS=128;PA=800;SQ=1;kb=0;.p2align 6;sv3:;pushq %rbx;addq $128,%rdi;leaq 400(%rdi),%r10;vmovups 0(%rcx),%ymm8;vmovups 32(%rcx),%ymm9;vmovups 64(%rcx),%ymm10;vmovups 96(%rcx),%ymm11;vbroadcastss 0(%r8),%ymm12;vaddps %ymm12,%ymm8,%ymm0;vaddps %ymm12,%ymm9,%ymm1;vaddps %ymm12,%ymm10,%ymm2;vaddps %ymm12,%ymm11,%ymm3;vbroadcastss 4(%r8),%ymm12;vaddps %ymm12,%ymm8,%ymm4;vaddps %ymm12,%ymm9,%ymm5;vaddps %ymm12,%ymm10,%ymm6;vaddps %ymm12,%ymm11,%ymm7;.p2align 6;1:;s=-1;.rept 2;Ssv3;s=s+1;.endr;movl $11,%ebx;.p2align 6;2:;.rept 2;Ssv3;s=s+1;.endr;addq $32,%rdi;addq $32,%r10;addq $1024,%rsi;decl %ebx;jnz 2b;kb=88;s=23;.rept 9;Ssv3;s=s+1;.endr;addq $448,%rdi;addq $448,%r10;addq $-11264,%rsi;addq $800,%rdx;addq $8,%r8;decq %r9;jnz 1b;popq %rbx;vzeroupper;ret;PB=4;A2=0;SWD=0;MK=0;HR=2;VR=4;PS=128;SB=400;SA=400;x2_0=32;x2_1=96;x2_2=0;x2_3=64;x3_0=320;x3_1=352;x3_2=288;x3_3=256;x0_0=128;x1_0=160;x0_1=192;x1_1=224;x0_2=416;x1_2=384;x0_3=448;x1_3=480;sv4:;n=0;.rept HR*VR+VR;XQz %n;n=n+1;.endr;movl $25,%eax;.p2align 5;8:;XRz 0;XRz 1;XRz 2;XRz 3;addq $4*SB,%rsi;addq $16,%rdi;addq $4*PS,%r8;decl %eax;jnz 8b;n=0;.rept VR;XQs %(HR*VR+n),%(32*n),rcx;n=n+1;.endr;n=0;.rept HR*VR;XQs %n,%(n/VR*SB+(n-n/VR*VR)*32),rdx;n=n+1;.endr;ret\n"
);
extern void sv4(const float*a,const float*b,float*c,float*eta,float*d);
__asm__(
".macro Ssv5;U1 12,68,10,10;U1 12,68,ax,13;U2 12,10,12,3;U2 12,8,11,0;F 0,2,2,9,12;U6 13,10,9,1;F 0,2,0,9,11;A 0,2,ax,14;U2 12,10,11,2;U6 13,11,9,3;U5 13,28,12;F 0,2,3,13,12;U2 12,9,12,5;U0 12,2848,10;U6 15,11,8,4;F 0,2,4,9,8;U6 14,12,8,6;F 0,2,5,13,8;U1 12,48,di,14;U2 12,8,12,1;B 0,3,1,11;B 0,3,0,10;U0 12,2816,8;B 0,0,1,8;A 0,3,di,12;U2 12,13,12,7;F 0,2,6,9,14;F 0,2,7,13,14;U2 12,13,11,6;U1 12,48,10,12;U2 12,14,8,0;B 0,1,0,9;F 0,3,0,10,12;U2 12,12,10,3;F 0,3,1,11,12;U1 12,48,ax,13;U1 12,48,11,15;A 0,3,10,12;U6 13,11,8,2;U3 13,4,400;A 0,3,11,13;F 0,3,3,11,12;F 0,3,4,10,13;F 0,3,5,11,13;F 0,3,2,10,12;A 0,3,ax,15;A 0,0,di,14;U2 12,14,10,1;U2 12,9,11,4;A 0,1,di,13;U2 12,12,8,2;P 0,12,14,9;F 0,3,6,10,15;U2 12,13,8,6;F 0,3,7,11,15;U2 12,15,8,4;B 0,0,0,11;B 0,1,1,10;U4 12,0,8;U3 12,0,0;U4 12,32,9;U2 12,15,10,5;P 0,15,13,8;P 0,14,14,10;U2 12,13,10,7;U5 12,16,10;U5 13,24,11;U6 14,10,8,0;P 0,13,13,11;F 0,0,0,12,13;F 0,0,1,14,15;A 0,0,10,14;A 0,1,10,12;U3 12,6,600;P 0,13,14,9;P 0,14,14,10;P 0,15,12,11;P 0,12,12,8;F 0,0,3,14,12;A 0,1,11,12;A 0,0,11,14;F 0,0,2,13,15;U3 12,2,200;U3 15,7,632;U6 18,12,9,7;P 0,13,14,9;P 0,15,12,11;F 0,0,4,13,15;A 0,0,ax,13;P 0,12,12,8;P 0,15,14,10;U5 12,20,11;A 0,1,ax,14;U3 12,3,232;F 0,0,5,15,12;A -1,2,10,12;P 0,9,13,9;P 0,15,14,11;U3 12,1,32;A -1,2,di,11;F 0,0,6,9,15;U1 11,68,11,9;P 0,10,13,10;U6 14,11,9,5;P 0,8,14,8;U0 11,3136,11;U0 11,3168,12;U3 13,5,432;B -1,2,0,9;B -1,2,1,13;F 0,0,7,10,8;F -1,2,1,13,11;U1 11,68,di,8;A -1,2,11,8;.endm;NG=12;FB=1;PS=64;PA=0;SQ=0;kb=0;y0_8=32;y1_8=36;y2_8=40;y3_8=45;y0_9=33;y1_9=37;y2_9=41;y3_9=46;y0_10=34;y1_10=38;y2_10=42;y3_10=47;y0_11=35;y1_11=39;y2_11=43;y3_11=48;.p2align 6;.p2align 12;.skip 3072;sv5:;pushq %rbx;addq $128,%rdi;leaq 200(%rdi),%r10;leaq 400(%rdi),%r11;leaq 600(%rdi),%rax;vmovups 0(%rcx),%ymm8;vmovups 32(%rcx),%ymm9;vbroadcastss 0(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm0;vaddps %ymm10,%ymm9,%ymm1;vbroadcastss 4(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm2;vaddps %ymm10,%ymm9,%ymm3;vbroadcastss 8(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm4;vaddps %ymm10,%ymm9,%ymm5;vbroadcastss 12(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm6;vaddps %ymm10,%ymm9,%ymm7;.p2align 6;1:;s=-1;.rept 20;Ssv5;s=s+1;.endr;addq $800,%rdi;addq $800,%r10;addq $800,%r11;addq $800,%rax;addq $800,%rdx;addq $16,%r8;decq %r9;jnz 1b;popq %rbx;vzeroupper;ret\n"
);
void s6(const float*a,const float*b,float*c,float*eta,float*d);
__asm__(".text;.p2align 12;.skip 2688");
__asm__(
".macro Ssv1;U4 32,0,8;U4 32,32,9;F 1,0,7,10,11;U5 32,16,10;B 0,2,0,13;U3 32,0,0;U6 32,10,8,0;U3 32,1,32;F 0,2,1,9,12;U6 32,10,9,1;U5 32,20,10;F 0,2,0,13,12\n"
"U3 32,2,64;A 0,2,ax,14;F 0,2,2,13,8;F 0,2,3,9,8;U6 32,10,8,2;U3 32,3,96;A 0,2,11,8;F 0,2,4,13,8;U6 32,10,9,3;U5 32,24,10;F 0,2,5,9,8;A 0,1,di,12;U3 32,4,128\n"
"U6 32,10,8,4;B 0,3,0,10;B 0,3,1,11;A 0,3,di,15;U3 32,5,160;F 0,2,6,13,14;F 0,2,7,9,14;U6 32,10,9,5;B 0,1,0,8;U5 32,28,10;F 0,3,0,10,15;F 0,3,1,11,15;U3 32,6,192\n"
"A 0,3,11,13;U6 32,10,8,6;A 0,3,10,9;U3 32,7,224;F 0,3,2,10,9;U6 32,10,9,7;F 0,3,3,11,9;F 0,3,4,10,13;F 0,3,5,11,13;A 0,3,ax,15;A 0,0,di,14;B 0,0,0,9;P 0,13,14,8\n"
"F 0,3,6,10,15;F 0,3,7,11,15;B 0,1,1,10;B 0,0,1,11;P 0,15,12,9;P 0,12,12,11;P 0,14,14,10;F 0,0,0,13,15;A 0,0,10,13;A 0,1,10,15;F 0,0,1,14,12;P 0,12,15,9\n"
"P 0,15,15,11;P 0,14,13,10;P 0,13,13,8;F 0,0,2,13,12;F 0,0,3,14,15;A 0,0,11,12;A 0,1,11,13;P 0,14,12,8;P 0,15,13,9;F 0,0,4,14,15;P 0,12,12,10;P 0,15,13,11\n"
"A 0,0,ax,13;A 0,1,ax,14;F 0,0,5,12,15;A -1,2,di,12;P 0,8,13,8;P 0,9,14,9;F 0,0,6,8,9;A -1,2,10,8;P 0,11,14,11;P 0,10,13,10;B -1,2,1,9;.endm;NG=32;FB=4;PS=64;PA=0\n"
"SQ=0;kb=0;sv1:;pushq %rbx;addq $128,%rdi;leaq 512(%rdi),%r10;leaq 1024(%rdi),%r11;leaq 1536(%rdi),%rax;vmovups 0(%rcx),%ymm8;vmovups 32(%rcx),%ymm9\n"
"vbroadcastss 0(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm0;vaddps %ymm10,%ymm9,%ymm1;vbroadcastss 4(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm2;vaddps %ymm10,%ymm9,%ymm3\n"
"vbroadcastss 8(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm4;vaddps %ymm10,%ymm9,%ymm5;vbroadcastss 12(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm6;vaddps %ymm10,%ymm9,%ymm7\n"
".p2align 5;1:;s=-1;.rept 2;Ssv1;s=s+1;.endr;movl $3,%ebx;.p2align 6;2:;.rept 8;Ssv1;s=s+1;.endr;addq $128,%rdi;addq $128,%r10;addq $128,%r11;addq $128,%rax\n"
"addq $2048,%rsi;decl %ebx;jnz 2b;kb=96;s=25;.rept 8;Ssv1;s=s+1;.endr;addq $1664,%rdi;addq $1664,%r10;addq $1664,%r11;addq $1664,%rax;addq $-6144,%rsi;addq $256,%rdx;addq $16,%r8;decq %r9;jnz 1b;popq %rbx;vzeroupper;ret\n"
);
extern void sv1(const float*a,const float*b,float*c,const float*eta,const float*xi,int64_t n);
__asm__(".noaltmacro\n");
extern void sv5(const float*a,const float*b,float*c,const float*eta,const float*xi,int64_t n);
extern void sv3(const float*a,const float*b,float*c,const float*eta,const float*xi,int64_t n);
#define Z2(p)Jd(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)(p))))
NI void sx9(const float*a,float*x,int64_t n){for(;n>0;n-=8,a+=800,x+=8){V v[4];
#pragma GCC unroll 4
for(int t=0;t<4;t++){const float*p=a+t*200,*q=p+100;V z=Jh(),l,m,s=z;
#define G5(A,B,C,D)l=Ja(A,B,0x44);m=Ja(C,D,0x44);s=Jc(Ja(l,m,0x88),Ja(l,m,0xdd),s);
#pragma GCC unroll 8
for(int k=0;k<96;k+=16){G5(LU(p+k),LU(p+k+8),LU(q+k),LU(q+k+8))}
G5(Z2(p+96),z,Z2(q+96),z)v[t]=s;}
V h=_mm256_hadd_ps(v[0],v[1]),g=_mm256_hadd_ps(v[2],v[3]);Jk(x,_mm256_xor_ps(Je(Ji(h,g,0x20),Ji(h,g,0x31)),_mm256_set1_ps(-0.f)));}}
/* 5 rows at a time: as #27165 by karnati praveen (MIT) */
void sd4(const float*,const float*,float*,float*);
__asm__(".p2align 12;.skip 3072");
NI void du50(const float*a,const float*b,float*c){V*D=(V*)(RW+4352);
for(int k=0;k<48;k+=4){const float*r=b+50*k;
#define LL(i)Jl(_mm256_broadcast_sd((const double*)(r+50*(i))))
V p=Jf(LL(0),LL(1)),q=Jf(LL(2),LL(3));D[k/4]=_mm256_blend_ps(Ja(p,q,0x44),Ja(p,q,0xee),0xf0);}
{const float*r=b+2400;V p=Jf(LL(0),LL(1)),z=Jh();D[12]=_mm256_blend_ps(Ja(p,z,0x44),Ja(p,z,0xee),0xf0);}
for(int i=0;i<50;i+=10,a+=500,c+=500){V s[10];
#define T10 _Pragma("GCC unroll 10")for(int t=0;t<10;t++)
T10 s[t]=Jj(Jl(_mm256_broadcast_sd((const double*)(a+50*t+48))),D[12]);
#pragma GCC unroll 1
for(int k=0;k<12;k++){V d=D[k];T10 s[t]=Jc(_mm256_broadcast_ps((const __m128*)(a+50*t+4*k)),d,s[t]);}
#pragma GCC unroll 3
for(int t=0;t<10;t+=4){V h=HH(s[t],s[t+1]);h=t<8?H2(h,HH(s[t+2],s[t+3])):H2(h,h);__m128 l=_mm256_castps256_ps128(h),m=_mm256_extractf128_ps(h,1),u=_mm_unpacklo_ps(l,m);
_mm_storel_pi((__m64*)(c+50*t),u);_mm_storeh_pi((__m64*)(c+50*t+50),u);if(t<8){u=_mm_unpackhi_ps(l,m);_mm_storel_pi((__m64*)(c+50*t+100),u);_mm_storeh_pi((__m64*)(c+50*t+150),u);}}}}
NI void g100_100_100(const float*a,const float*b,float*c){float*P=pk(a,10000,b,10000,c,10000,-8192);float*e=P+224;sx9(a+200,P+512+2,96);{const float*p=a+9800,*q=p+100;V s0=Jh(),s1=Jh(),l;_Pragma("GCC unroll 6")for(int k=0;k<96;k+=16){l=Ja(LU(p+k),LU(p+k+8),0x44);s0=Jc(Ja(l,l,0x88),Ja(l,l,0xdd),s0);l=Ja(LU(q+k),LU(q+k+8),0x44);s1=Jc(Ja(l,l,0x88),Ja(l,l,0xdd),s1);}__m128 u0=_mm_add_ps(Lo(s0),Hi(s0,1)),u1=_mm_add_ps(Lo(s1),Hi(s1,1));P[512+98]=-(_mm_cvtss_f32(_mm_hadd_ps(u0,u0))+p[96]*p[97]);P[512+99]=-(_mm_cvtss_f32(_mm_hadd_ps(u1,u1))+q[96]*q[97]);}for(int j=0;j<96;j+=32){sv4(a,b+j,c+j,e,P+1040);sv3(a+200,P+1040,c+200+j,e,P+512+2,49);}sd4(a,b+96,c+96,P+4352);}
AI V r50_50_50(const float*a){V s;s=Jj(Jb(a+0),Jb(a+8));s=Jc(Jd(Jg(a+32)),Jd(Jg(a+36)),s);return s;}
__asm__(".p2align 12;.skip 832");
NI void g50_50_50(const float*a,const float*b,float*c){float*P=pk(a,2500,b,2500,c,2500,-8192);float*e=P+224;for(int i=2;i<50;i+=8)XI1(r50_50_50,a+i*50,P+512+i,50)for(int j=0;j<48;j+=16){s6(a,b+j,c+j,e,P+1040);sv5(a+100,P+1040,c+100+j,e,P+512+2,12);}du50(a,b+48,c+48);}
__asm__(".p2align 12\n");
#define CY "cc","memory","rax","r9","r10","r11","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15"
static float W[6528]__attribute__((aligned(4096)));
#define XI (W+4096+64)
#define ET (W+4096+224)

#define WM ".ifndef .Lwz\n.Lwz=1\n.altmacro\n.Li=0\n.irpc c,\"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz\"\n.L0w\\c=.Li\n.Li=.Li+1\n.endr\n.macro WF b,a,d\nvfmadd231ps %%ymm\\b,%%ymm\\a,%%ymm\\d\n.endm\n.macro WV j,t,q,p,e\nvmovups NB*k+32*\\j(%%rsi),%%ymm\\t\nvmovaps %%ymm\\t,\\p(%%rcx)\n.if ((.Lp)&3)==3\nvfnmadd231ps \\q(%%rcx),%%ymm\\t,%%ymm\\e\n.endif\n.endm\n.macro WA r,a\nvbroadcastss \\r*SA+4*k(%%rdi),%%ymm\\a\n.endm\n.macro WZ r\nvxorps %%xmm\\r,%%xmm\\r,%%xmm\\r\n.endm\n.macro WE r,o\nvmovaps %%ymm\\r,\\o(%%rcx)\n.endm\n.macro WU r,o\nvmovups %%ymm\\r,\\o(%%rdx)\n.endm\n.macro WP t,j\n.if V==2\n.Lw=(.Lp/4*8+\\t*2+\\j)*32\n.else\n.Lw=(.Lp/4*16+((0xFD65EC7498BA3210>>(16*\\t+4*\\j))&15))*32\n.endif\n.endm\n.macro WS s\nk=0\n.irpc c,\"\\s\"\n.Lp=.L0w\\c\n.if V==4\nr=0\n.rept R\nWA %%r,%%(R*V+V+r)\nr=r+1\n.endr\n.endif\nj=0\n.rept V\nWP 2,%%j\n.Lx=.Lw\nWP %%((.Lp)&3),%%j\nWV %%j,%%(15-(4-V)/2*j),%%.Lx,%%.Lw,%%(R*V+j)\n.if V==4\nr=0\n.rept R\nWF 15,%%(R*V+V+r),%%(r*V+j)\nr=r+1\n.endr\n.endif\nj=j+1\n.endr\n.if V==2\nr=0\n.rept R\nWA %%r,13\nWF 15,13,%%(r*2)\nWF 14,13,%%(r*2+1)\nr=r+1\n.endr\n.endif\nk=k+1\n.endr\n.endm\n.macro WK n,s,t\ni=0\n.rept R*V+V\nWZ %%i\ni=i+1\n.endr\n.if \\n\n.if \\n>1\nmovl $\\n,%%eax\n.p2align 5\n1:\n.endif\nWS \\s\naddq $128,%%rdi\naddq $32*NB,%%rsi\naddq $1024*V,%%rcx\n.if \\n>1\ndecl %%eax\njnz 1b\n.endif\n.endif\n.ifnb \\t\nWS \\t\n.endif\ni=0\n.rept V\nWE %%(R*V+i),%%(17280-\\n*1024*V+32*i)\ni=i+1\n.endr\ni=0\n.rept R*V\nWU %%i,%%(i/V*NB+(i-i/V*V)*32)\ni=i+1\n.endr\n.endm\n.endif\n"
#define WN(nm,...)NI void nm(const float*a,const float*b,float*c,float*w){__asm__ volatile(WM __VA_ARGS__:"+D"(a),"+S"(b),"+c"(w):"d"(c):CY);}
/* -sums of p1 * p2 over the columns of B itself, n pair groups */
AI void ed(float*X,const float*b,L N,const G*g,L n,L v){V e[8];L m=8/v;
U8 for(L j=0;j<8;j++)e[j]=Zs();
U1 for(L i=0;i<n;i+=m)
U4 for(L t=0;t<m;t++)if(i+t<n){const float*p=b+g[4*(i+t)+2]*N,*q=b+g[4*(i+t)+3]*N;
U4 for(L j=0;j<v;j++)e[t*v+j]=Fn(Lu(p+8*j),Lu(q+8*j),e[t*v+j]);}
if(v==2){
U4 for(L j=0;j<4;j++)e[j]=Je(e[j],e[j+4]);}
U4 for(L j=0;j<v;j++)Sa(X+8*j,Je(e[j],e[j+v]));}
WN(w31,"R=3;V=2;NB=124;SA=124;WK 0,0,26AEIMQU37BFJNRV048CGKOS159DHLP\n")
__asm__(".p2align 12;.skip 4736\n");
__asm__(".p2align 12;.skip 1920");
/* -sums of a[p1] * a[p2] of every row: h blocks of 8 pairs 32 steps apart, 4 pairs from step q */
AI V xr(const float*a,L h,L q){V x=Zs();
U4 for(L i=0;i<h;i++)x=Fn(Lu(a+32*i),Lu(a+32*i+8),x);
if(q>=0)x=Fn(Zx(Jg(a+q)),Zx(Jg(a+q+4)),x);return x;}
AI void xs(float*X,const float*a,L M,L K,L h,L q){L i=0;for(;i<M;i+=4){L r=M-i;V x=xr(a+i*K,h,q),y=r>1?xr(a+(i+1)*K,h,q):x,z=r>2?xr(a+(i+2)*K,h,q):x,w=r>3?xr(a+(i+3)*K,h,q):x;x=H2(HH(x,y),HH(z,w));_mm_store_ps(X+i,_mm_add_ps(Lo(x),Hi(x,1)));}}
/* the last q columns as dot products, r rows at a time; D = columns of B, one after the other */
void t42_31_31(const float*a,const float*b,float*c,const float*s,const float*e,L n);
NG(512) void g31_31_31(GA){float*w=W+(((L)c+3520&4032)>>2);xs((w+4160),a+3*31,28,31,1,-1);static const G g[]={16,24,0,8,17,25,1,9,18,26,2,10,19,27,3,11,20,28,4,12,21,29,5,13,22,30,6,14,23,-1,7,15};
w31(a,b,c,w);t42_31_31(a+3*31,w,c+3*31,(w+4320),(w+4160),7);
w31(a,b+15,c+15,w);t42_31_31(a+3*31,w,c+3*31+15,(w+4320),(w+4160),7);}
__asm__(".p2align 12;.skip 6656\n");
__asm__(".p2align 12;.skip 2112");
extern void t63x(const float*a,const float*bp,float*c,const float*eta,const float*xi,int64_t n);extern void sw63(const float*a,const float*b,float*c,float*eta,float*d);
AI V rq63(const float*a){return Fm(LU(a),LU(a+15),Jj(_mm256_maskload_ps(a+8,m7_),LU(a+23)));}
NG(2304) void g63_63_63(GA){float*P=pk(a,3969,b,3969,c,3969,-8192);for(L i=3;i<63;i+=8){if(i>55)i=55;XI1(rq63,a+i*63,P+64+i,63)}
for(L j=0;j<63;j+=16){if(j>47)j=47;sw63(a,b+j,c+j,P+224,P+1040);t63x(a+189,P+1040,c+189+j,P+224,P+64+3,15);}}
__asm__(".p2align 12;.skip 896");
void Jm(const float*a,const float*b,float*c,const float*s,const float*e,L n);
/* zbig: 48x48x100: tile of 4 x 16 with the frame of the 2 x 32 tile (A and B change places), written out for 8 groups, 25 pairs, searched */
extern void t48(const float*,const float*,float*,const float*,const float*,int64_t);
AI V rs48(const float*a){return Jc(Jb(a),Jb(a+8),Jc(Jb(a+32),Jb(a+40),Jc(Jb(a+64),Jb(a+72),Jj(Zx(_mm_load_ss(a+96)),Zx(_mm_load_ss(a+97))))));}
NG(2048) void g48_48_100(GA){float*P=pk(a,4800,b,4800,c,2304,-8192);U1 for(int i=0;i<48;i+=8)XI1(rs48,a+i*100,P+64+i,100)
U1 for(int j=0;j<48;j+=16){V x[4],y[4];const float*q=b+j;
U4 for(int i=0;i<4;i++)x[i]=y[i]=Zs();
U8 for(int k=0;k<8;k++)
U3 for(int i=0;i<3;i++){const float*r=q+48*(32*i+k);x[i]=Fn(Lu(r),Lu(r+384),x[i]);y[i]=Fn(Lu(r+8),Lu(r+392),y[i]);}
q+=4608;Sa(P+224,Je(Je(x[0],x[2]),Je(x[1],Fn(Lu(q),Lu(q+48),x[3]))));Sa(P+232,Je(Je(y[0],y[2]),Je(y[1],Fn(Lu(q+8),Lu(q+56),y[3]))));t48(a,b+j,c+j,P+224,P+64,12);}}
__asm__(".p2align 12;.skip 3072");
void g23(GA);
void g15_15_15(GA);
void p52_13_13(const float*a,const float*b,float*c,const float*s,const float*e);
void p42_13_13(const float*a,const float*b,float*c,const float*s,const float*e);
NI void g13_13_13(GA){p52_13_13(a+0*13,b,c+0*13,ET,ET);for(L i=5;i<13;i+=4)p42_13_13(a+i*13,b,c+i*13,ET,ET);}
extern void t45x(const float*a,const float*bp,float*c,const float*eta,const float*xi,int64_t n);
extern void sw45(const float*a,const float*b,float*c,float*eta,float*d);
/* 45 cubed. Rows 0..4: one packing strip that also forms the column sums; rows 5..44: one rolling tile of 4x16. The split 5 rows + 10 tiles is that of #26240/#26291 by tcb_dna (MIT). Group g of the packed B holds the steps g, g+11, g+22, g+33 of B (pairs (k,k+11)). */
/* -sum a[k]*a[k+11], k<11 */
AI V rq45(const float*a){return Jc(Jd(Jg(a+8)),Jd(_mm_maskload_ps(a+19,_mm_setr_epi32(-1,-1,-1,0))),Jj(LU(a),LU(a+11)));}
NG(2048) void g45_45_45(GA){float*P=pk(a,2025,b,2025,c,2025,8192);float e[16]__attribute__((aligned(64)));for(int i=5;i<45;i+=8)XI1(rq45,a+i*45,P+64+i,45)
for(int j=0;j<45;j+=16){if(j>29)j=29;sw45(a,b+j,c+j,e,P+1040);t45x(a+225,P+1040,c+225+j,e,P+64+5,10);}}
/* 16x128x128: the 2x32 tile and the packing pass of our n=128 kernel, from #13816 by apullin, #26574 by tcb_dna, #24930 by SohaibAli9, #16887 by Lexovian (MIT) */
AI V r16_128_128(const float*a){V s;s=Jj(Jb(a+0),Jb(a+8));s=Jc(Jb(a+32),Jb(a+40),s);s=Jc(Jb(a+64),Jb(a+72),s);s=Jc(Jb(a+96),Jb(a+104),s);return s;}
extern void p16w(const float*,const float*,float*,float*);
AI V r16w(const float*a){return Fm(Lu(a),Lu(a+8),Fm(Lu(a+16),Lu(a+24),Fm(Lu(a+32),Lu(a+40),Jj(Lu(a+48),Lu(a+56)))));}
NI void sg16(const float*a,const float*b,float*c){float*P=pk(a,2048,b,16384,c,2048,-8192);XI1(r16w,a,P+1008,128)XI1(r16w,a+1024,P+1016,128)U1 for(L j=0;j<128;j+=32)p16w(a,b+j,c+j,P);}
AI void quarter_cols(const float*b,float*e){
V x[4],y[4];
U4 for(int i=0;i<4;i++){x[i]=Zs(); y[i]=Zs();}
U8 for(int j=0;j<8;j++){
U4 for(int i=0;i<4;i++){
const float*r=b+16*(32*i+j);
x[i]=Fn(Lu(r),Lu(r+128),x[i]);
y[i]=Fn(Lu(r+8),Lu(r+136),y[i]);
}
}
#define SUM4(v) Je(Je(v[0],v[2]),Je(v[1],v[3]))
Sa(e,SUM4(x));Sa(e+8,SUM4(y));
}
__asm__(".p2align 12;.skip 1472");
NI void sg128(const float*a,const float*b,float*c){float*P=pk(a,16384,b,2048,c,2048,-8192);for(int i=0;i<128;i+=8)XI1(r16_128_128,a+i*128,P+64+i,128)
quarter_cols(b,P+224);sv1(a,b,c,P+224,P+64,32);}
__asm__(".p2align 12;.skip 3328");

AI void strip(const float*a,const float*b,float*c,L N,L K,L h,L e,int I){
 V lo[6],hi[6];
 #pragma GCC unroll 6
 for(int q=0;q<I;q++){lo[q]=h?_mm256_loadu_ps(c+q*N):_mm256_setzero_ps();hi[q]=h?_mm256_loadu_ps(c+q*N+8):_mm256_setzero_ps();}
 for(L k=h;k<e;k++){
   V y=_mm256_loadu_ps(b+k*N),z=_mm256_loadu_ps(b+k*N+8);
   #pragma GCC unroll 6
   for(int q=0;q<I;q++){V x=_mm256_broadcast_ss(a+q*K+k);lo[q]=_mm256_fmadd_ps(x,y,lo[q]);hi[q]=_mm256_fmadd_ps(x,z,hi[q]);}
 }
 #pragma GCC unroll 6
 for(int q=0;q<I;q++){_mm256_storeu_ps(c+q*N,lo[q]);_mm256_storeu_ps(c+q*N+8,hi[q]);}
}
NI void fl(const float*a,const float*b,float*c,L M,L N,L K){
 if(N==1){for(L i=0;i<M;i++){float x=0;for(L k=0;k<K;k++)x+=a[i*K+k]*b[k];c[i]=x;}return;}
 if(K==1){for(L i=0;i<M;i++){
 #pragma GCC ivdep
 for(L j=0;j<N;j++)c[i*N+j]=a[i]*b[j];}return;}
 if(N>=16){
 for(L j=0;;j+=16){
 if(j>N-16)j=N-16;
 for(L h=0;h<K;h+=192){
 L e=h+192;if(e>K)e=K;L i=0;
 for(;i+6<=M;i+=6)strip(a+i*K,b+j,c+i*N+j,N,K,h,e,6);
 for(;i+2<=M;i+=2)strip(a+i*K,b+j,c+i*N+j,N,K,h,e,2);
 if(i<M)strip(a+i*K,b+j,c+i*N+j,N,K,h,e,1);
 }
 if(j>=N-16)break;
 }return;}
 if(N>=8){
 for(L j=0;;j=N-8){
 for(L i=0;i<M;i++){
 V x=_mm256_setzero_ps(),y=x;L k=0;
 for(;k+1<K;k+=2){
 x=_mm256_fmadd_ps(_mm256_broadcast_ss(a+i*K+k),_mm256_loadu_ps(b+k*N+j),x);
 y=_mm256_fmadd_ps(_mm256_broadcast_ss(a+i*K+k+1),_mm256_loadu_ps(b+(k+1)*N+j),y);}
 if(k<K)x=_mm256_fmadd_ps(_mm256_broadcast_ss(a+i*K+k),_mm256_loadu_ps(b+k*N+j),x);
 _mm256_storeu_ps(c+i*N+j,_mm256_add_ps(x,y));}
 if(j==N-8)return;
 }}
for(L i=0;i<M;i++){float*d=c+i*N;for(L j=0;j<N;j++)d[j]=0;L k=0;
for(;k+4<=K;k+=4){const float*p=b+k*N,*q=p+N,*r=q+N,*t=r+N;float x=a[i*K+k],y=a[i*K+k+1],z=a[i*K+k+2],w=a[i*K+k+3];
#pragma GCC ivdep
for(L j=0;j<N;j++)d[j]+=x*p[j]+y*q[j]+z*r[j]+w*t[j];}
for(;k<K;k++){float x=a[i*K+k];const float*p=b+k*N;
#pragma GCC ivdep
for(L j=0;j<N;j++)d[j]+=x*p[j];}}}
#define A8 __attribute__((noinline,noclone,no_reorder,aligned(256)))static void
static const int m7[8]__attribute__((aligned(32),used))={-1,-1,-1,-1,-1,-1,-1};
static void(*const TA[128])(GA)={[23]=g23,[31]=g31_31_31,[45]=g45_45_45,[50]=g50_50_50,[63]=g63_63_63,[100]=g100_100_100};
/* the rolling tile and the packing strip of 45 cubed, generated gas; here at the end so that no other code moves */
__asm__(".altmacro\n");
__asm__(
".macro A2 BB,ZZ,RR,DD;KZ \\BB,\\ZZ;.if ok;vbroadcastss ((\\ZZ)*GD+HG*(\\ZZ/3)+g-kb/4)*4-128(%r\\RR),%ymm\\DD;.endif;.endm;.macro St63x;F 1,0,6,12,10;F 1,0,7,11,9;A2 0,2,10,9;A2 0,2,11,10;B 0,0,9,12;A2 0,2,di,15;B 0,1,4,14;F 0,2,1,13,15;F 0,2,0,8,15;F 0,2,2,8,9;F 0,2,3,13,9;U1 15,120,10,14;F 0,2,4,8,10;F 0,2,5,13,10;A2 0,0,di,15;P 0,10,15,14;A2 0,2,ax,11;U2 18,12,10,4;U1 18,120,ax,8;U2 18,12,15,5;U3 18,5,536;U2 18,8,10,6;U4 18,32,12;U3 18,6,756;F 0,2,7,13,11;B 0,0,11,9;A2 0,1,di,13;F 0,2,6,8,11;P 0,8,13,9;P 0,13,13,12;B 0,1,8,11;P 0,15,15,11;F 0,0,1,15,8;A2 0,1,10,15;A2 0,0,10,8;F 0,0,0,10,13;P 0,13,15,12;P 0,10,8,14;U2 16,14,10,2;U2 16,11,15,1;U3 16,1,32;F 0,0,2,10,13;B 0,3,6,13;P 0,8,8,11;P 0,10,15,9;B 0,3,7,15;F 0,0,3,8,10;A2 0,3,11,8;F 0,3,5,15,8;F 0,3,4,13,8;A2 0,3,ax,8;F 0,3,6,13,8;F 0,3,7,15,8;A2 0,3,10,8;U5 15,28,9;A2 0,3,di,10;F 0,3,0,13,10;F 0,3,1,15,10;F 0,3,3,15,8;U0 15,4352,10;U1 15,120,11,12;F 0,3,2,13,8;U0 15,4384,15;U1 15,120,di,11;A2 0,1,11,10;P 0,13,10,9;P 0,8,10,12;A2 0,0,11,15;P 0,10,15,14;P 0,15,15,11;F 0,0,5,15,13;A2 0,0,ax,15;A2 0,1,ax,13;F 0,0,4,10,8;P 0,9,13,9;P 0,10,13,12;B -1,2,3,8;B -1,2,4,13;P 0,12,15,14;P 0,11,15,11;U3 19,2,252;U2 19,14,15,3;U5 19,20,13;U2 19,11,10,0;U5 19,16,10;U6 19,10,12,1;U5 19,24,14;U4 19,0,11;U6 19,13,11,2;U3 19,4,504;U2 19,8,15,7;U3 19,0,0;U6 19,9,11,6;U6 19,14,11,4;U3 19,7,788;U6 19,14,12,5;U6 19,10,11,0;U3 19,3,284;U6 19,13,12,3;U6 19,9,12,7;.endm;.macro Uv q;U6 s,10,8,\\q;U6 s,10,9,%(\\q+1);.endm;FB=1;PS=64;PA=0;SQ=1;.text 1;.p2align 12;.skip 2720;\n"
"NG=16;HG=1;GD=15;SC=252;DN=5;OFA=120;OFB=4352;kb=0;.p2align 12;.skip 3392;t63x:;pushq %rbx;addq $128,%rdi;leaq SC(%rdi),%r10;leaq 2*SC(%rdi),%r11;leaq 3*SC(%rdi),%rax;vmovups 0(%rcx),%ymm8;vmovups 32(%rcx),%ymm9;i=0;.rept 4;vbroadcastss 4*i(%r8),%ymm10;Uv %(2*i);i=i+1;.endr;.p2align 5;1:;s=-1;.rept 1;St63x;s=s+1;.endr;.rept 48;St63x;s=s+1;.endr;.irp q,rdi,r10,r11,rax;addq $4*SC,%\\q;.endr;addq $4*SC,%rdx;addq $16,%r8;decq %r9;jnz 1b;popq %rbx;vzeroupper;ret;.text 0\n"
);
__asm__(".noaltmacro\n");
#define kT(n,s) ".macro k" #n " x,y,z\n" s "\n.endm\n"
#define kE "(\\y*64+\\z)*4-7680"
#define kF "\\z*32-7680"
__asm__(".text\n.altmacro\n.Li=0\n.irpc c,\"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_.\"\n.Lk\\c=.Li\n.Li=.Li+1\n.endr\n"
kT(0,"vfmadd231ps %ymm\\x,%ymm\\y,%ymm\\z")kT(1,"vaddps %ymm\\x,%ymm\\y,%ymm\\z")kT(2,"vmulps %ymm\\x,%ymm\\y,%ymm\\z")kT(3,"vxorps %xmm\\x,%xmm\\y,%xmm\\z")kT(4,"vshufps $221,%ymm\\x,%ymm\\y,%ymm\\z")kT(5,"vshufps $136,%ymm\\x,%ymm\\y,%ymm\\z")kT(6,"vextractf128 $1,%ymm\\x,%xmm\\y")kT(7,"vzeroupper")kT(8,"vmovaps %ymm\\x,%ymm\\y")kT(9,"vfnmadd231ps %ymm\\x,%ymm\\y,%ymm\\z")kT(10,"vunpcklps %ymm\\x,%ymm\\y,%ymm\\z")kT(11,"vunpckhps %ymm\\x,%ymm\\y,%ymm\\z")kT(12,"vaddps %xmm\\x,%xmm\\y,%xmm\\z")kT(13,"{vex3} vaddps %ymm\\x,%ymm\\y,%ymm\\z")kT(14,"vsubps %ymm\\x,%ymm\\y,%ymm\\z")kT(15,"vshufps $177,%ymm\\x,%ymm\\y,%ymm\\z")kT(16,"vshufps $68,%ymm\\x,%ymm\\y,%ymm\\z")kT(17,"vshufps $238,%ymm\\x,%ymm\\y,%ymm\\z")kT(18,"vunpcklps %xmm\\x,%xmm\\y,%xmm\\z")kT(19,"{vex3} vmulps %ymm\\x,%ymm\\y,%ymm\\z")kT(20,"{vex3} vsubps %ymm\\x,%ymm\\y,%ymm\\z")kT(21,"vpermpd $216,%ymm\\x,%ymm\\y")kT(22,"vunpckhps %xmm\\x,%xmm\\y,%xmm\\z")kT(23,"vpblendd $85,%ymm\\x,%ymm\\y,%ymm\\z")kT(24,"vbroadcastss " kE "(%rdi),%ymm\\x")kT(25,"vmovups " kE "(%rsi),%ymm\\x")kT(26,"vmovaps " kE "(%rax),%ymm\\x")kT(27,"vbroadcastss " kE "(%rdx),%ymm\\x")kT(28,"vbroadcastss " kE "(%r10),%ymm\\x")kT(29,"vbroadcastss " kE "(%r11),%ymm\\x")kT(30,"vmovups %ymm\\x," kE "(%rdx)")kT(31,"vmovaps %ymm\\x," kE "(%rcx)")kT(32,"vbroadcastss " kE "(%rax),%ymm\\x")kT(33,"vmovaps " kE "(%rcx),%ymm\\x")kT(34,"vmovaps " kE "(%rsi),%ymm\\x")kT(35,"vmovaps %ymm\\x," kE "(%r8)")kT(36,"vbroadcastss " kE "(%r8),%ymm\\x")kT(37,"vbroadcastss " kE "(%rcx),%ymm\\x")kT(38,"vmovaps %ymm\\x," kE "(%rax)")kT(39,"vmovups " kE "(%r8),%ymm\\x")kT(40,"vmovups %ymm\\x," kE "(%rsi)")kT(41,"vmovups " kE "(%rdi),%ymm\\x")kT(42,"vbroadcastsd " kE "(%rdi),%ymm\\x")kT(43,"vbroadcastf128 " kE "(%r10),%ymm\\x")kT(44,"vmovaps " kE "(%r11),%ymm\\x")kT(45,"vbroadcastf128 " kE "(%r9),%ymm\\x")kT(46,"vmovups " kE "(%r9),%ymm\\x")kT(47,"vmovups " kE "(%rcx),%ymm\\x")kT(48,"vmovups " kE "(%r11),%ymm\\x")kT(49,"vmovups %ymm\\x," kE "(%rdx)")kT(50,"vmovups %xmm\\x," kE "(%rdx)")kT(51,"vmovups %xmm\\x," kE "(%rcx)")kT(52,"vaddps " kE "(%rcx),%ymm\\x,%ymm\\x")kT(53,"{disp32} vbroadcastsd " kE "(%rdi),%ymm\\x")kT(54,"vmovups " kE "(%rax),%ymm\\x")kT(55,"vmovups %ymm\\x," kE "(%rcx)")kT(56,"vmovups " kE "(%rsi),%xmm\\x")kT(57,"vmovapd %ymm\\x," kE "(%rax)")kT(58,"{disp32} vmovups " kE "(%rsi),%ymm\\x")kT(59,"{vex3} vmovups " kE "(%rsi),%ymm\\x")kT(60,"{disp32} vbroadcastss " kE "(%rdi),%ymm\\x")kT(61,"vaddps " kF "(%rcx),%ymm\\x,%ymm\\y")kT(62,"vfnmadd231ps " kF "(%rcx),%ymm\\x,%ymm\\y")kT(63,"vfnmadd231ps " kF "(%r8),%ymm\\x,%ymm\\y")
".macro kK o,x,y,z\nk\\o \\x,\\y,\\z\n.endm\n.macro kQ s\n.Ln=0\n.irpc c,\"\\s\"\n.if .Ln==0\n.Lo=.Lk\\c\n.elseif .Ln==1\n.Lx=.Lk\\c\n.elseif .Ln==2\n.Ly=.Lk\\c\n.if .Lo<24\nkK %.Lo,%(.Lx-.Lx/16*16),%(.Lx/16+(.Ly-.Ly/4*4)*4),%(.Ly/4)\n.Ln=3\n.endif\n.elseif .Lo<61\nkK %.Lo,%.Lx,%.Ly,%.Lk\\c\n.else\nkK %.Lo,%(.Lx-.Lx/16*16),%(.Lx/16+(.Ly-.Ly/4*4)*4),%(.Ly/4+.Lk\\c*16)\n.endif\n.Ln=(.Ln+1)&3\n.endr\n.endm\n"
".p2align 12;.skip 3392\nt45x:\npush %rbx\nadd $128,%rdi\nlea 180(%rdi),%r10\nkQ aAU0\nlea 360(%rdi),%r11\nlea 540(%rdi),%rax\nkQ l8U0l9U81Q61A2aAU11AA1QEaAU21AI1QMaAU31AQ1QU\n.p2align 6\n0:\nkQ P8UmPDUu\nmov $4,%ebx\n.p2align 5\n1:\nkQ OBTsTETsPAV0SCTsP9V80h60R30SB0iEWBTs0RR0hU0UJ0kMOETW1epPBVGOFTh1hxPAVO1vt1w.0l70D3SCTW18tSETh1f.1gx0VB1B.PCVW0_FPDVeTEU10EJ0UNWEU10UV0EROEU10E30U7SFU10VF0FBTETW1hp1exTDTh1Q.1Pt0jJ0FNWEThWFTW1fd1uZ09QPDVuP8Vm1xl1gd0vUSCTtTETtPAW0OBTtP9W80R30h60iE0SB0kM0UJWBTt0RR0hUOETX1epPBWGOFTi1vtPAWO0D3SCTX18t1w.1hx0l7SETi1f.0VB1B.PCWWPDWe1gx0_FTEU20EJ0UNWEU20ER0UVSFU2OEU20E30U70FB0VFTETXTDTi1Q.1Pt1hp1ex\n"
"add $8,%rdi\nkQ 0jJ0FNWCTiWFTX1uZ19d09Q1xl1Ad0vUPDWu\nadd $8,%r10\nadd $8,%r11\nadd $8,%rax\nkQ P8Wm\nadd $512,%rsi\ndec %ebx\n.byte 15,133;.long 1b-.-4\nkQ SCTsTETsPAV0OBTsP9V80R30h60kM0UJ0SBWBTs0RR0hUOETW0iEPBVG1epOFTh1vtPAVO0D3SCTW18t1w.1hx0l7SETh1f.0VB1B.PCVWPDVe1gx0_FTEU10UN0EJWEU10ER0UVSFU1OEU10E30U70FB0VFTDThTETW1Q.1hp0FNWCTh1Pt1exWFTW19d1uZ1xl09Q0jJP8VmPDVu1Ad0vUSCTtTETtPAW0OBTtP9W80R30h60kM0UJ0SBWBTt0RR0hUOETX0iE1epPBWGOFTi1vtPAWO0D3SCTX18t1w.1hx0l7SETi1f.0VB1B.PCWWPDWe1gx0_FTEU20UN0EJWEU20ER0UVSFU2OEU20E30U70FB0VFTDTiTETX1Q.1hp0FNWCTi1Pt1exWFTX19d1uZ1xl09Q0jJP8WmPDWu1Ad0vUSCTuTETuPAX0OBTuP9X80R30h60iE0kM0UJ0SBWBTu0RR0hUOETY1epPBXGOFTj1vtPAXO0D3SCTY18t1w.1hx0l7SETj1f.0VB1B.PCXWPDXe1gx0_FTEU30EJ0UNWEU30ER0UVSFU3OEU30E30U70FB0VFTDTjTETY1Q.1hp0FNWCTj1Pt1exWFTY19d1uZ1xl09Q0jJ1AdO8U40vUP9Y0SAU4TBU40QAlCU8PDY80O70O2U1U80QFU2Uj0RNa8U4lAU0WEU4aFU50RI0UQ0UVU6W7U7WFaBU7a9U61BV1lAU4VQU5VY19N1fI\n"
"add $688,%rdi\nkQ U3Ur1hQU0U0\nadd $688,%r10\nkQ 1e2\nadd $688,%r11\nadd $688,%rax\nadd $18446744073709549568,%rsi\nadd $720,%rdx\nadd $16,%r8\ndec %r9\nkQ 1FF187\n.byte 15,133;.long 0b-.-4\npop %rbx\nkQ 700\nret\n.p2align 12;.skip 1600\nsw45:\nadd $360,%rsi\nadd $8,%rdi\nkQ 3003H43Y83pC34H3LL3cP3tT38Y3Pc3gg3xk\nmov $11,%eax\n.p2align 5\n0:\nkQ PDSkPCScZCV8ZDVOOET_0j72ix1E0OEUh0jF2ix1k8OEVO0iJ0jNOEW50jV0iROEWo0jd2ixPCaL1EYOEU9PDaT0j70i3OEUs0iB0jFOEVZ0jN0iJOEWG0iR0jVOEWz0iZ2jx.zkF.icFZCUm1UcPCi4ZCUuZDVGPDiCOEUK0j72ix1E0OEV10jF0iBOEVk0jN0iJOEWR0iR2jx1_TOEX8ZDV02ip2Ut1TcPDpxZDVe1CYPCppZCVW\n"
"add $180,%rsi\nkQ OEUV0j70i3OEVC0iB0jFOEVv0jN0iJOEWc0jV2ix1kPOEXJ\nadd $4,%rdi\nadd $256,%r8\nkQ 0jd0iZ\ndec %eax\n.byte 15,133;.long 0b-.-4\nkQ tBU8PDpxPCppZCV0ZDV8OEUV0i32jx1U4OEVC0iB2jx1_COEVv0iJ2jx1ULOEWc0jV2ix1kPOEXJ0iZtAU00jdU1U8U0U0U4VQU5VYU6W7U7WFU8WqU9WyU2UjU3Ur\nret\n.p2align 12;.skip 2720\nsw63:\nkQ 3003H43Y83pC34H3LL3gg3xk\nmov $15,%eax\n.p2align 5\n0:\nkQ OEU0PCU00i3ZCV8PDU80j7ZDVOOEU.0iB0jFOEV_0jNPDiv0iJOEUFPCinZCUm0i30j7OEVE0jF0iBOEWD0iJ.icFPCxY0jN.zkFZDVGPDxgZDV0OEUU0j70i3OEVT0jF0iBOEWS0iJ0jNZCUu\nvmovups 11592(%rsi),%ymm12\nkQ ZCVW\nvmovups 11624(%rsi),%ymm13\n"
"kQ ZDVe\nadd $252,%rsi\nkQ OEUk0i30j7OEVj0jF0iBOEWi\nadd $4,%rdi\nadd $256,%r8\ndec %eax\nkQ 0iJ0jN\n.byte 15,133;.long 0b-.-4\nkQ PCxYOEUUPDxg0j70i3OEVT0jF0iBOEWS0jN0iJZCUu\nvmovups 11592(%rsi),%ymm12\nkQ ZDV0\nvmovups 11624(%rsi),%ymm13\nkQ VBU8ZDVeOEUk0j70i3OEVj0iB0jFOEWi0jN0iJ\nvmovups 11876(%rsi),%ymm13\nkQ ZDW8ZCVW\nvmovups 11844(%rsi),%ymm12\nkQ VAU0ZCW0OEUl0j70i3OEVk0jF0iBOEWj0jN0iJU3V7U1U8U4V_U2U.U5W6U0U0\nret\n.p2align 12;.skip 2176\nsd4:\nmov %rcx,%rax\nlea 40000(%rsi),%r8\n.p2align 4\n0:\nkQ u0U0u1Va\nadd $1600,%rsi\nadd $64,%rax\nvinsertf128 $1,-800(%rsi),%ymm0,%ymm3\n"
"vinsertf128 $1,-400(%rsi),%ymm1,%ymm4\nkQ Aq8BqOLI1Ls1v5Tmv7Tu\ncmp %r8,%rsi\njne 0b\nmov $20,%r8d\n.p2align 8\n1:\nkQ 3003H43Y83pC34H3LL3cP3tT38Y3Pc\nmov %rdi,%r9\nlea 800(%rdi),%r10\nmov %rcx,%r11\nmov $5,%eax\n.p2align 6\n2:\nkQ iAU0iBU8jCU0jDVahEU0hFVa0A30B70QB0RF0gJ0hN0wR0xVhCX80AZ0BdiAUGiBUOjCU4jDVehEU4hFVe0A30B70QB0RF0gJ0hN0wR0xVhCXC0AZ0BdiAUWiBUejCU8jDVihEU8hFVi0A30B70QB0RF0gJ0hN0wR0xVhCXG0AZ0BdiAUmiBUujCUCjDVmhEUChFVm0A30B70QB0RF0gJ0hN0wR0xVhCXK0AZ0BdiAV0iBV8jCUGjDVqhEUGhFVq0A30B70QB0RF0gJ0hN0wR0xVhCXO0AZ0Bd\nadd $320,%r11\nadd $80,%r9\nadd $80,%r10\ndec %eax\n.byte 15,133;.long 2b-.-4\n"
"kQ A1mB1q1DpAZuBZy1lxGEtHEp1Sp6S3IDxMD.oEU0oFVaA5nB5r1DpAdvBdz1lxGEtHEp1Sp6S3IDxMD.oEX8oFYiA9oB9s1DpGCtHCp1Sp6S3IDxoEaG\nadd $2000,%rdi\nadd $2000,%rdx\ndec %r8d\n.byte 15,133;.long 1b-.-4\nkQ 700\nret\n.p2align 12;.skip 2816\np16w:\nmov %rsi,%r8\nmov %rdx,%rsi\nmov %rdi,%rdx\nlea 4032(%rcx),%rdi\nlea 7936(%rcx),%rax\nlea 384(%r8),%r9\nsub %rax,%r9\nand $448,%r9d\nadd %r9,%rax\nadd $3456,%rcx\nprefetcht0 1024(%rdx)\nprefetcht0 1536(%rdx)\nprefetcht0 2048(%rdx)\nprefetcht0 2560(%rdx)\nkQ O8U08O2OAU18w2OCU28S3OEU38_33cP3tT\nmov $4,%r10d\n0:\nmov $4,%r9d\n.p2align 5\n1:\nkQ R2X0R3b0\n"
"vmovups 32800(%r8),%ymm1\nvmovups 32768(%r8),%ymm0\nkQ 0mu0ny\nprefetcht0 512(%r8)\nkQ R3Z00We0XiR2V0c0TW0Xad4U0c1Te0nq0WWd1k0c4U0c1U89KOR2U01XK0mmR0U814C0rWd3k8d5U8\nprefetcht0 5120(%r8)\nkQ c3UG9rS1Z815002aR0a8c5UOR2a01X414G01v1ZG15004yR4W0R0W8154139\nprefetcht0 33792(%r8)\nkQ 0Iid1k0d2U011H12004eR0Y8R4Y015K13D11512001m0Jr\nvmovups 36896(%r8),%ymm1\nvmovups 36864(%r8),%ymm0\nkQ c0Um\nprefetcht0 37888(%r8)\nkQ R2V80XaR3b80mu0nyR3X80WW0ni0mec1UuR3Z80mm0nqR2X1R3b1\nvmovups 33312(%r8),%ymm1\nvmovups 33280(%r8),%ymm0\nkQ 0mu0ny\nprefetcht0 1024(%r8)\nkQ R3Z10We0XiR2V1c0VW0Xad4W0c1Ve0nq0WWd1m0c4W0c1W89KOR2U11XK0mmR0U914C0rWd3m8d5W8\n"
"prefetcht0 5632(%r8)\nkQ c3WG9rS1Z815002aR0a9c5WOR2a11X414G01v1ZG15004yR4W1R0W9154139\nprefetcht0 34304(%r8)\nkQ 0Iid1m0d2W011H12004eR0Y9R4Y115K13D11512001m0Jr\nvmovups 37408(%r8),%ymm1\nvmovups 37376(%r8),%ymm0\nkQ c0Wm\nprefetcht0 38400(%r8)\nkQ R2V90XaR3b90mu0nyR3X90WW0ni0mec1WuR3Z90mm0nq\nadd $1024,%r8\nadd $1024,%rax\nadd $8,%rdx\ndec %r9d\n.byte 15,133;.long 1b-.-4\nadd $4096,%r8\nadd $32,%rdx\ndec %r10d\n.byte 15,133;.long 0b-.-4\nsub $16384,%rax\nsub $32768,%r8\nsub $256,%rdx\nkQ V6U0V7U816Y1Nc1cg1tk16p1Nt1cx1t.e8U0e9U8eAW0eBW8eCY0eDY8eEa0eFa8O8U08O2OAU18w2OCU28S3OEU38_33cP3tT\nmov $4,%r10d\n"
"2:\nmov $4,%r9d\n.p2align 7\n3:\nkQ R2X0R3Z0\nvmovups 32864(%r8),%ymm1\nvmovups 32832(%r8),%ymm0\nkQ 0mm0nq\nprefetcht0 576(%r8)\nkQ R3b00We0XiR2V0c0Tm0Xad4UGc1Tu0ny0WWd1kGc4V0c1V89KOR2U01XK0muR0U814C0rWd3kOd5UO\nprefetcht0 5184(%r8)\nkQ c5VG9rS1Z815002aR0Y8c3VOR2Y01X414G01n1ZG15004qR4W0R0W8154139\nprefetcht0 33856(%r8)\nkQ 0Iid1UGd2kG12H11004eR0a8R4a015K13D12911002u0Jz\nvmovups 36960(%r8),%ymm1\nvmovups 36928(%r8),%ymm0\nkQ c0UW\nprefetcht0 37952(%r8)\nkQ R2V80XaR3Z80mm0nqR3X80WW0ni0mec1UeR3b80mu0nyR2X1R3Z1\nvmovups 33376(%r8),%ymm1\nvmovups 33344(%r8),%ymm0\nkQ 0mm0nq\nprefetcht0 1088(%r8)\nkQ R3b10We0XiR2V1c0Vm0Xad4WGc1Vu0ny0WWd1mGc4X0c1X89KOR2U11XK0muR0U914C0rWd3mOd5WO\n"
"prefetcht0 5696(%r8)\nkQ c5XG9rS1Z815002aR0Y9c3XOR2Y11X414G01n1ZG15004qR4W1R0W9154139\nprefetcht0 34368(%r8)\nkQ 0Iid1WGd2mG12H11004eR0a9R4a115K13D12911002u0Jz\nvmovups 37472(%r8),%ymm1\nvmovups 37440(%r8),%ymm0\nkQ c0WW\nprefetcht0 38464(%r8)\nkQ R2V90XaR3Z90mm0nqR3X90WW0ni0mec1WeR3b90mu0ny\nadd $1024,%r8\nadd $1024,%rax\nadd $8,%rdx\ndec %r9d\n.byte 15,133;.long 3b-.-4\nadd $4096,%r8\nadd $32,%rdx\ndec %r10d\n.byte 15,133;.long 2b-.-4\nsub $16384,%rax\nadd $1792,%rdx\nkQ V6UGV7UO16Y1Nc1cg1tk16p1Nt1cx1t.e8UGe9UOeAWGeBWOeCYGeDYOeEaGeFaOO7U4O3U5\nadd $16,%rdi\nadd $2048,%rsi\nmov $4,%r10d\nmov $6,%r9d\n"
"kQ X0U0X1U81mm1nb1nq\nprefetcht0 1024(%rdx)\nprefetcht0 1536(%rdx)\nkQ X1UG1nfX2UO1oj1nu1oy1mX\n.byte 233,170,0,0,0,235,122,235,120,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,46,15,31,132,0,0,0,0,0,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144\n"
"4:\nkQ R0V0R1X0\n5:\nkQ R2U8Q3U0Q4TW04W0KmR4W8Q5TmQ6Te0Mq06aQ6Tu06i1ZS0My0LuR1W005eQ0U81GK13DR6U01W10rm0mXQ0UOQ3UG1WK1JS1ZD1010Jb07qR0V8Q3UWR5X8Q7Um0Nn07W0JvQ7Uu03e0NrQ3Ue03i07aQ0V0Q7V80Jz1NC10L0JvQ3VG13H1ZC1W01d902eR0V1Q2VO1IK1Y50niR1X105zR2U9Q3W0Q4VW04W0KmR4W9Q5VmQ6Ve0Mq06aQ6Vu06i1ZS0My0LuR1W105eQ0W81GK13DR6U11W10rm0mXQ0WOQ3WG1WK1JS1ZD1010Jb07qR0V9Q3WWR5X9Q7Wm0Nn07W0JvQ7Wu03e0NrQ3We03i07aQ0X0Q7X80Jz1NC10L0JvQ3XG13H1ZC1W01d902eR0V2Q2XO1IK1Y50niR1X205zR2UAQ3Y0Q4XW04W0KmR4WAQ5XmQ6Xe0Mq06aQ6Xu06i1ZS0My0LuR1W205eQ0Y81GK13DR6U21W10rm0mXQ0YOQ3YG1WK1JS1ZD1010Jb07qR0VAQ3YWR5XAQ7Ym0Nn07W0JvQ7Yu03e0NrQ3Ye03i07aQ0Z0Q7Z80Jz1NC10L0JvQ3ZG13H1ZC1W01d902eR0V3Q2ZO1IK1Y50niR1X305zR2UBQ3a0Q4ZW04W0KmR4WBQ5ZmQ6Ze0Mq06aQ6Zu06i1ZS0My0LuR1W305eQ0a81GK13DR6U31W10rm0mXQ0aOQ3aG1WK1JS1ZD1010Jb07qR0VBQ3aWR5XBQ7am0Nn07W0JvQ7au03e0NrQ3ae03i07aQ0b0Q7b80Jz1NC10L0JvQ3bG13H1ZC1W01d902eR0V4Q2bO1IK1Y50niR1X405zR2UCQ3c0Q4bW04W0KmR4WCQ5bmQ6be0Mq06aQ6bu06i1ZS0My0LuR1W405eQ0c81GK13DR6U41W10rm0mXQ0cOQ3cG1WK1JS1ZD1010Jb07qR0VCQ3cWR5XCQ7cm0Nn07W0JvQ7cu03e0NrQ3ce03i07aQ0d0Q7d80Jz1NC10L0JvQ3dG13H1ZC1W01d902eR0V5Q2dO1IK1Y50niR1X505zR2UDQ3e0Q4dW04W0KmR4WDQ5dmQ6de0Mq06aQ6du06i1ZS0My0LuR1W505eQ0e81GK13DR6U51W10rm0mXQ0eOQ3eG1WK1JS1ZD1010Jb07qR0VDQ3eWR5XDQ7em0Nn07W0JvQ7eu03e0NrQ3ee03i07aQ0f0Q7f80Jz1NC10L0JvQ3fG13H1ZC1W01d902eR0V6Q2fO1IK1Y50niR1X605zR2UEQ3g0Q4fW04W0KmR4WEQ5fmQ6fe0Mq06aQ6fu06i1ZS0My0LuR1W605eQ0g81GK13DR6U61W10rm0mXQ0gOQ3gG1WK1JS1ZD1010Jb07qR0VEQ3gWR5XEQ7gm0Nn07W0JvQ7gu03e0NrQ3ge03i07aQ0h0Q7h80Jz1NC10L0JvQ3hG13H1ZC1W01d902eR0V7Q2hO1IK1Y50niR1X705z\n"
"dec %r10d\n.byte 15,132;.long 6f-.-4\nkQ R2UFQ3i0Q4hW04W0KmR4WFQ5hmQ6he0Mq06aQ6hu06i1ZS0My0LuR1W705eQ0i81GK13DR6U71W10rm0mXQ0iOQ3iG1WK1JS1ZD1010Jb07qR0VFQ3iWR5XFQ7im0Nn07W0JvQ7iu03e0NrQ3ie03i07aQ0j0Q7j80Jz1NC10L0JvQ3jG13H1ZC1W01d902eR0VGQ2jO1IK1Y50niR1XG05z\nadd $64,%rdx\n.byte 72,129,192,0,16,0,0\n.byte 0xe9;.long 5b-.-4\n.p2align 4\n6:\nkQ R2W7Q3heQ4hWQ5hm0Km05e0Lu04WQ6hu03aQ7i0Q4i806iR5U7\nprefetcht0 2368(%rdx)\nprefetcht0 1856(%rdx)\nkQ R0UF0Jq0My1aCR1WF1NO17S1KH0qXQ4iGQ7iO0Zn1aO1KD1NG06r17GQ6iuR7XF03bQ3imR4VF03X06b0pnQ3iW0sr03f0pvQ6j0Q3ie03jeDW80pzQ3j816Ge8U0eCW01MS1ZO1JD03fe9U80svQ3jOX4UG1ZOQ2jG1JT12K1ICg1U20syX0U0eEWG0NjX2UO\n"
"vmovshdup %ymm1,%ymm3\nkQ X6U81mm1qu\nvmovsldup %ymm1,%ymm5\nkQ eBUOeFWO1Mb1oy1GXeAUG1sq1Kf1Ij\n.byte 72,129,192,0,208,255,255\nadd $832,%rdx\nadd $8,%rdi\nadd $1024,%rsi\nmov $4,%r10d\ndec %r9d\n.byte 15,133;.long 4b-.-4\nkQ 700\nret\n.p2align 12;.skip 0\ng23:\nlea W+128(%rip),%rcx\nsub $18446744073709551488,%rdi\nkQ f2VJf0UbfBUE4mg38Y\nsub $18446744073709551488,%rsi\nkQ 5mEf9UyfDVg5I24Io2ZM207PATe4Hj5HL1r26G0C1mf1W14HxpCcWfBWO5H3f2Wl4os5oMf2X62L72Wl4n_5n6f3XT5ZKfCYY1n36G04ZGC1C25vfFXqf4YB4qt5qB2I34WJf2Zd5W7p3ca1116G0fDZG4Ilf9aLC1yf5Yv55F45x5I72ZJ2n2OETXpFce40z5091o36G0f3aLfBZ_VATeC1mpCci5pI4p62KifCaif0b350F4072J45nMf3ai4nI1516G0PBTlfDb35JIC1y\n"
"sub $18446744073709551488,%rdx\nkQ pFcm4J_f2bQ5INP9Tt4IF2r02qNOCTt5G94GL1I16G0V9TuP4TWO3TWC1qV4TW2x82w4OFTu2BNJq0VBTmPBU63cPJ4F2AJPAT.VAU0pDcn0f3_fnE3tT2xt0g71TLOCTY0wJ0vFPFUMP9UE_BwEVBU82hxPBVB1kqPEUT_wrEVEUW2Eh0930F7OCTv1QB0FJV9UG09F2ExPAUjP9UbV9UeVAUm1ULVFUOODTZPCUqVCUu2Sx_CIF0P30Q71k8OFTwVBVG0wJ0vF_wDF_f9F2ypPFV4O9Ta2Rg1Sv1g8OATbPDUy0T20V6VDV0OCTx0FJP5VJ0DFP9VR2Bl1hlPCVYVCVe_bXFVFV8_CgF2iw0f60b2PDVg1k8OFTy2yh0vJV5VO0rFVDVmOCTc_vbF1w_P5VoV5Vu0570D3OETdV9VWP9Vv29l1h8OCTz05JP5W10DF29tPBWGV9W0P9W9V9WG_vzF2hpVBWO0b3_B2G1i8OCT_0f709JPEWWVEWeP9WO2Bl05F1ztPAWdV5W81R.ODTe0P30U7_bvF2Ql1h8O5T.2Qj1xlPFW_0UH0PDOETfVAWmP5Wt2lh0b7V5X0VFX8V9WWO9U01gq2VA0LIPFXEPCWlVCWu0SE0i3OCTgDoMPBXL0F7OEU12Bh1QBVFXO2htP9X60fF0930lJ1TzP5XbV5XmVBXWOEThPBXi2ht0b7VBXu1jmPDXTOAU22hA0j30jE0bIVDXePDY3DoNV9XGOETiP9Xy2jh1ABV9Y8OCU3PFXq0l30f72Dx0FFPBYQVDYGPAYJ1Ur09JVFY0OFU42xpO5TjP9YB0P10Q5VAYWVBYe2RvPBYn0wJ0vFPAYgV9YO1SNOFTkP9YYV9Ym2xt0v30w7VBZ01ku1j.OCU50AJ09FP9YvVAYu2BxOCTlPDZ8PAZV1UL2DxP2Z1VDZOV2ZG093027OCU62Dl09F02JODU71_B1RvPBZG0RFVBZWV9Z8OFTmVAZm0x3P5ZO0r72wp1iy2QhPCZsP9ZdV5ZeVCa80LJO5Tn2Sr1zBODU8PFZlVFa00VJ0V50P1P5Z_2Sl0PFPDa61gh1hoPAaTV5aGV9ZuV7cGOBU9VAamO9To0T60zI0rEPEaDVDaO2__ODUB0L22UMP9aLDbi1FNPCaaO2Tp0g4VEaWOFUA0f0VCau0wJ2iu2yB0vFPAaqDIL1_oOETqPBax2h.1FBVBbG0g7PCbIPFaiVFb0V9ae0l30QJ0VFVAb8PAbB2R.P9b3V9bO1VrV6c8OFTrO5UC2yx0QH0w71k8VAbW0v3PBbfVBc0VCbe0PD2SzOCTsPAbY\n"
"lea 2248(%rcx),%r8\nkQ V8cOVAbu1VN\nmov $7,%eax\nkQ ODUD0QJP9bQU4T.0930A72Bp0PF2RtU0TWU3Tt1TLU5U6U1TeV9bm1i8U2Tl\nadd $1840,%rdi\nadd $1840,%rdx\n.p2align 6\n0:\nkQ ODTeXAcGa3U0XCc8aFU2a9U1K33EfIXEcOKZ6ElZKZBXBWmE9FElUEFREfNX9We0zAXCWW0D30T6OAT.0QI0wM0AFXAWuODUM0DROCU00zY0TUODTf0j2XFX8X9X00zB0T60iEXDXG0yNOBUN0xZ0RU0SI0hQXBXWXCXOOFTgO9UO0F70.A0V3OFU10VF0.M09V0FJXFXe0vYOBU2XAXm0PRODThOCTWX9Xu0z30TAOEUP0xF0RM0j60kU0hI0_RXBTmODTX0UYX9TWXATe1P.zi.E0_31Q.zi3F0_7zi7F1RpODTu0EBOCTt1P.zi.E0_F1Q.zi3F1RtqCU80SNODUFOCUE0_J1P.zi.E0_RzS2F1Qx0fV1RhzS6F0fYODTiXBY80z6XCY0XFYG0D3O9U30vI09F0zBOEUQ0ER0vN0_UODTjXCYe0_ZXAYW0j6X9YO0DB0T2OEUROBU40RE0hIXFYm0BN0UQO9Tk0kU0EZXAYuXBZ00f6ODU50v30vAX9Z80zF0jIOCTlOEUS0_R0zM0kU0_YXAUOXBZOODU6XFZG0S20y70yAOCTY0zJ0TEOEUT0_Y0UQ0zMODTZXBUW0_VX9UGziNF1P.0_31Q.ziRFqCUu1Rt0SBODTwOCTv0_7ziNF1P.0_FziRF1Q.0_J1RxzyVF0lNOEUGODUH1QhzENF1P.zUQF0fU0yRXFZezEVF1Rl0yYX9ZWOBTm0R20x7XCZmODU70TE0BBOBUV0zJ0DNXAaWOEUUODTn0_V0UQ0EZXEa0XCZu0D3X9a80j70TAOFU80FF0lJ0VMODToOFUW0BR0RY0hVXBaGXEaO0j70z20jAODU9OCTa0zEX9V00jJ0jMODTb0lY0.QXAV80lV1P.zilF0_3zipFXBVG1Q.1RtqCVe0_70SBOCTxODTy1P.zilF0_F1Q.zipF0_JOFUJ1RtzitFOCUI0UNzilF1vt0URzipF1xl1w.zisF0_V0wYX9amXAaeOETp0k20U6ODUA0jE0TIXBau0_A0zMOEUX0kQ0UUXAbG0_YXBb8O9TqXFb00v30v6OCUB0yF0yI0fAXDbOO9UY0iM0vR0vUOFTr0fY0V3XAbW0l6XCbeO9UC0FBXFbu0PF0fIOBUZ0BZ09NOCTc0hU0RRXBc0OEUDODTs0zAX9bm0T20z7OAUa0UE0_JODTd0_M0wV0QQX9Vmzi7G1P.0wYXBW0XAVu0_3U0TWziBG1Q.0_7zyFG1Rx0lBOCTzU1TeODT_1P.zi7G0_F1Q.ziBG0_JU4T.qCWOU3Tt1Rt0SNODUL1P.OCUKzi7G0_RU6UE1Q.1RtziBG0_VU7UM\n"
"add $18446744073709551340,%rdi\nkQ U5U6qCWO0SZU8UTU2Tl\nadd $18446744073709551340,%rdx\nadd $18446744073709551604,%r8\ndec %eax\n.byte 15,133;.long 0b-.-4\nkQ 700\nret\n.p2align 12;.skip 2048\ns6:\nsub $18446744073709551488,%rsi\nsub $18446744073709551488,%rdi\nsub $18446744073709551488,%r8\nkQ 3003H43Y83pC34H3LL3cP3tT\nmov $8,%eax\n.p2align 6\n0:\nkQ P8TWP9TeZ8TWZ9TeOATW0e22fg1g8OBUI0uE2vk1RLP8Zm.enEP9Zu.vrEZ8VWZ9VeOATe0e62fg1g8OBUQ0uI2vk1RLP8g0P9g8Z8XWZ9XeOATm0e22fg1g8OBUY0uE2vk1RLP8mGP9mOZ8ZWZ9ZeOATu0e62fg1g8OBUg0uI2vk1RL\nadd $200,%rsi\nadd $4,%rdi\nadd $64,%r8\ndec %eax\n"
".byte 15,133;.long 0b-.-4\nmov $4,%eax\n.p2align 5\n1:\nkQ P8mGP9mOZ8ZWZ9ZeOATu0e22fg1g8OBUg0uE2vk1RLP8pO.enHP9pW.vrHZ8aWZ9aeOATy0e62fg1g8OBUk0uI2vk1RLP8sWP9seZ8bWZ9beOAU00e22fg1g8OBUo0uE2vk1RLP8veP9vmZ8cWZ9ceOAU40e62fg1g8OBUs0uI2vk1RL\nadd $200,%rsi\nadd $4,%rdi\nadd $64,%r8\ndec %eax\n.byte 15,133;.long 1b-.-4\nkQ P8veP9vmZ8cWZ9ceOAU40e22fg1g8OBUs0uE2vk1RLP8wQP9wYZ8cmZ9cuOAU50e62fg1g8OBUt0uI2vk1RL110U0U0U2U81qCU3UoU5UwV6U0V7U8\nret\n.p2align 12;.skip 1920\nt42_31_31:\npush %r14\nsub $18446744073709551488,%rdx\npush %r13\nmov $7,%r14d\npush %r12\nmov %rcx,%r13\npush %rbp\n"
"lea 128(%rsi),%r12\npush %rbx\nmov %r8,%rbp\nlea 128(%rdi),%rbx\n.p2align 6\n0:\nmov %rbx,%rdi\nmov %r12,%rsi\nmov %r13,%rcx\nmov %rbp,%r8\nlea 124(%rdi),%r10\nlea 248(%rdi),%r11\nlea 372(%rdi),%rax\nmov $256,%r9d\nkQ X2U0X3U8a1U01nOTFTma0U11mK1Xi\njmp 1f\n1:\nkQ 1WGa9U3a7U21I21dm1tW1JgW9TmO2TeY7TeS3TmOETm0Ng0tZY1U8YDTW0pL0P30Ul0dRY9U00Vp0JJY3UO1I_O7TWYEUG1dt0zl1Iq1tyS2TW1YV0VRSFTe1Vs1n.0NJ1oSY2TmYDTu0tNT7Tu0dm0NZWFTu0o30VhSFTu0VNO7Tu0NR0diT7TW0oJTFTe1VA1dt1tS0IpWDTe1TAW9TW1fx0Y31Hx1JASDTn\nadd %r9,%rsi\nkQ 1nF0YhY1U0\njmp 2f\n2:\nkQ 0tWT3TnYFTWY9Te0TM0JYYEU80ppO2Tn0IQ0olW7Tn0zJ0NgY2UOYDUGO9Tf0t31HUO3TX1J.0tl1ZyS7TX1fd1dC0VQSFTf1nd1NV0NI1lVYFTm0pLY3TuW7TvT9Tv0vp0JY0t30teO9Tv0JQ0vlS7Tv0tJ0tKT3TXT9Tf1HU1J.0tpW7Tf1f.1dx1Za0vZS3To1NSW1TX1Xy1HdWDTo0lh0N2OETgO1ToT2To\n"
"add %r9,%rsi\nkQ Y9TWYFTe0Hk0nRO1TY0pN0JIY7U00zh0T20Io0oZ\njmp 3f\n3:\nkQ YDU8YFUGY3UO1dB1nd0Ik1Ud1n80IQS1TYSETg1dd1nB0II1n8Y9TuY1Tm1Ux0YNWETwT2Tw0Im0IY0X30UgO2TwSETw0Ii0IQ0XJT1TgT2TY0UM1ox1nb0Uo1HxW9Tg1o4W2TY1oC1NU0XZ1Px\nadd %r9,%rsi\nkQ 1otY9TeY1TW\njmp 4f\n4:\nkQ 0N30ZhTDTpOFTpS2TpYEUG0VQ0nl0IG0IMO3TZ0HpW7TpY2UO0N00Ng1Z7YFU00TYODTh1zVY9U80nj1T61ZSSDThS3TZ0NO1ZV1Z41TE1zt0nKY3TmY1Tu0NJWDTxT7Tx0tm0NW0Hh0J3SDTxO7Tx0JJ0NO0ti0HNT3ThT7TZ1d71pt0HpWDTZW1Th1n.1jx1JE1dS0_31H_1I7\nadd %r9,%rsi\nkQ Y9TeYEUG0tW0nhYDTWY2U8O7TqS3Tq0Nl0NQT1Tq0JJ0JM\njmp 5f\n5:\nkQ 0Hp0HYW3TqOFTa1lV0JgY1U0O9Ti0J3Y3UO1Hs0Nl1IU1pt0NRS9TaSFTi1oV1n.1ft1Jc0NMY9TmY7Tu0zJTDTy0To0NZWFTy0V20thODTy0NR0TkSFTy0tNT7TiTDTa0VI1jd1Ny0vp1J.1dqW7TiW9Ta1N41dS\n"
"add %r9,%rsi\nkQ Y2TW1fx1Jc0VZY3Te0NgS9TrO7TrYFUG\njmp 6f\n6:\nkQ 0X30tO0II0JM0diTDTrYEU80JZ0IpW1Tr0neO9Tb1vV0X0YDUOO2TjY1U01IC0ti1YV1PF0pPS9TjS2Tb1HU1oF0pHY3TmY7Tu1IB1fd0IMT2Tz0om0oXW9Tz0Ng0J2S9TzO2Tz0oi0JI0NMT9Tb0oPT2Tj1vF1IS0pn1YB1Pd0IYW9TbW2Tj1IS1Y71vF\nadd %r9,%rsi\nkQ Y2TWYFTeTETs1Pd\njmp 7f\n7:\nkQ 0HgYDU8O9Ts0_Z0p1S1Ts0Yp0vRYEUG0XG0IkW9Ts0nN0I20vhO3TcYFU0O1Tk1nB1ZV0di1H7S2TkY9UO1JE0JOS7Tc1d71oF0nG1NE1I7Y2TmY7Tu0JKW1T_T3T_0X00nf0pX0ZmO1T_S3T_0pL0ZG0Xi0nPT1TcT7Tk1NF1XB1tV0on1H6W2Tc1IU1YBWETkW9Tt1Ut0NhO7Td\nadd %r9,%rsi\nkQ YDTW1_x0Y3Y2UG0nWT3TtOETtY1Te0UlSFTt0nN0VJ\njmp 8f\n8:\nkQ 0P30Jp0XR1du0Hg0JWO3TlYDUO1N7YFU01pd0UkYEU8S7Td1Zd1dCUBTWTBTl0HQU6TeS1Tl1ndT6Td1X71NV0NK1MV1x71cO0MmUCUUW6Td1M71ht0NZWBTl1xV1hp1cq0N3U8Uc0JI01hU4T.U5U7U0UzUAV5\n"
"add $496,%rbx\nadd $496,%rdx\nadd $16,%rbp\ndec %r14\n.byte 15,133;.long 0b-.-4\nkQ 700\npop %rbx\npop %rbp\npop %r12\npop %r13\npop %r14\nret\n.p2align 12;.skip 3072\ng15_15_15:\npush %rbx\nmov %rdx,%r8\nmov %rdi,%rbx\nsub $18446744073709551488,%rsi\nmov $128,%ecx\n0:\nlea (%rbx,%rcx,1),%rdi\nlea (%r8,%rcx,1),%rdx\nlea 256(%rdi),%r10\nlea 256(%rsi),%r9\nlea 512(%rsi),%r11\nlea 768(%rsi),%rax\nkQ P0TWO1T_O2TWO3Tl23GP5Td22O2IT2HX21a2JfPBTlOCUS25tPETsOFTm20BO1TX0nQ0lhO3T.OCUD20325p0pc0ZZO5UE0r20XV0.I0bpP3T_O1TYOFUT0nOO5To0.APBU50ltOFTn0pJOEUU0_s0.gOFUF0nU0.oO1U00na0nYP1UK0p30ZBPBUDOFTZ0.QOEUV0nV0rIk3TZOFU10_A0Le0nZ0Xt0.cO5Ta0rSPEUSOFTp0bRO5UG0lJ0Lm0r2O1U30phO5U20rWOBUH0po0bdSFTW0h3O5Tb0ptkBTo0lB0nYO3UI0rUOFTq0.gkETh0bRO5Tc0lJkFTw0po0XdS1TX0XB0Z30nsO3Tr0pJkEU10rR0ZhO1U4OBTs0XZO3UJ0Zp0p3S3TY0nd0bVk1UG0pB0ZtS5TZ0LqkFU90rBO3U50JW0pdOEUK0ng0XpO5TeO3Td0JSO1Tt0_30pR0xJkEUO0bRk3UV0rSSBTa0psOFU60ld0pZ0hBO5UL0neSFTbmBTk0rm0.s0b3O3Tum5Td0JH0XJO1UM0rBOETf0noOFU70_U0rd0bR0pgOETvm3Ts0.Y0H1OFTg0ZJ0pRmBTz0.UO1U80_g0nYO5UN0r00roOFTwSETcm5UC0ZB0_sOEThmBU50na0_Q0rhO1U9O3Tx0.I0nc0bVSFTd0.AOEUO0HX0rtm1UK0JGOFTi0nR0_20bpmBUR0.UOEUA0_YS5Te0rs0XdOFUP0.o0L80pgsETZS5TfO3Tj0n3OBUB0ZR0hdsFTg0pV0xZO1UQ0npO3Ty0ph0ZJOBTk0rt0bBs3TvOFUCs5To0rd0pUU9T_0pZO9Tz0X30JgU8U50LISFTg0rQO1URUATs0rBU4Tl0nmUCUKU2USU6TWU7Td0H1U0UD0ptUDUZ\n"
"add $300,%rcx\ncmp $1028,%rcx\n.byte 15,133;.long 0b-.-4\nkQ 700\npop %rbx\nret\n.p2align 12;.skip 512\np52_13_13:\nsub $18446744073709551488,%rdi\nsub $18446744073709551488,%rsi\nsub $18446744073709551488,%rdx\nlea 52(%rdi),%r10\nlea 104(%rdi),%r11\nlea 156(%rdi),%rax\nlea 208(%rdi),%r8\nmov $256,%r9d\nkQ OATWP0TbT3TWP2TWW1TW2XK23W21aS4TW2Ws2YkPATo2aO24Sa4TW2Zu2a4OCTXPFTjS2TX0yl0oR0isWCTXa3TX0YUT2TX0ic0yNPCTw0ox0p724yP4T.0Z_S0TY00T0YYO2TYTATYW3TY00Ra0TY0Ax02l00z02rS2TZ03b0aYaATZ03NO3TZ007P0U7P4UC03i02O02TW2TZTCTZ00x04Z0a_02K0W6OCTa02bPAUP03rP0UKW3Ta0isT2Ta0ZcS4Ta0YY03KP3UX02ua2Ta02400lOCTb0Y_0aU04OS4Tb0qOa0Tb0m4PAUc0W_S0TcT2Tb0ou03l0YYW2Tb0oKP3Uk0aUT4Tc0is0YcP2Up0aW0mOOATc0quWCTc03NT4Td0Ys02d0ZkPCV0PAUx0WSa0Tc0Wya2Td0aw0m4O3TeW0Td0WM02.0Y6O2Td0Yk04Z02tS2TdP4VD0YQ02VTATe0aY00dP0V80Ww03rSCTe00R03ia2TeW3Te02z04V024P2VQ03KS0TfOATf0WS0Ys03bP3VL0mO0ZkaCTf02.037W4TfSCTg0qK0aaT4Tf0aW0quW2TgP3Vda4TgTATgP0VY00R0qy04402K03VO4Tg0qq04i0WwO0ThS4Th0oa0ZYPAVq0Ws0aUP3VlW2ThTCTh0Yc0qO0mia0Th0iY0W_TATiS4Ti03xPCVy0m404R0oKP2W10YYU8T.0AxO3Ti0ZqaATiUETw0Y_0A7W0Ti03l00N0WaU5U7U9UCUDTbUBTWU1UKUFUP0aSU6TjU7To700\n"
"ret\n.p2align 12;.skip 1856\np42_13_13:\nsub $18446744073709551488,%rdi\nsub $18446744073709551488,%rsi\nsub $18446744073709551488,%rdx\nlea 52(%rdi),%r10\nlea 104(%rdi),%r11\nlea 156(%rdi),%rax\nmov $256,%r9d\nkQ P0TbP2TWO1TW21KS4TW2XC2aST6TW24aW8TW2ce26iO1TX22o20wPDTjPFTo0nN0HFT6TXW2TX0Mh0sl0IpP8T.S4TX0qdO1TY01M0ox0KVS0TY00cP4TwW2TYT6TY00T06k06f01DPDU702wOFTZ02nW8TZP1UCS0TZ0VF0nN0Ga0GVO0Ta01wPFUP0OpS4TaT6TZ0Mi0MhP2UK0WCP8UXW6Ta0mNT0Ta0ml0WeTDTb0sx0aS0qdO4TbP0Uc0cmWFTb0Gl0DgTDTc0mx0FoS1Tb01U01aO2Tc04E04KP4Uk02DW0TcO6Td0KhP1Up0HlSFTc0IKP2Ux0cC00nP8V00nd0qVTDTd0Gu0Ih0DkPFVD06MW1TdP4V80XmS0Td0WST6Te00cSDTe0KV0zd01wW1TeO0Te01nODTf06fS2Tf00DP8VL0nx0sl0mNP0VQ0DEO6Tg0GN02a02UT4Tf04i04gW1Tf01oS2TgT8TgPDVd01uW1Tg0Id0MNPFVY0sF0uh0OlP8Vl0oVO2Th0npW4Th0HxPDVy02ES6ThP0Vq02K06a06UT1Th01iO2Ti01gP1W104o04uTFTi0nl0VhS6Ti0MV0MaW8TiUATw01wUEUCUBT.0OpU9To0IFUCU7U7Tj0IKU5TbU3TW700\n"
"ret\n.p2align 12;.skip 456\n.globl challenge_gemm\nchallenge_gemm:\ncmp $7,%ecx\njne cg2\ncmp $7,%r8d\njne cg2\ncmp $7,%r9d\njne cg2\n{vex3} {disp32} vmovups 56(%rsi),%ymm6\nkQ w2UL\ncmp $7,%ecx\njne cg2\nkQ w3USrFU2\nvmovups m7(%rip),%ymm1\nkQ rDU9x0UZNcWgAUGg7UINY9y4UDOCUK\n{vex3} vshufps $177,%ymm2,%ymm2,%ymm11\nkQ 2ec\nvmaskmovps 168(%rsi),%ymm1,%ymm2\nkQ r5U42Ox02d2wQOCU62.62Rh2u.0au\nvpblendw $204,%ymm0,%ymm3,%ymm4\nvpblendw $51,%ymm0,%ymm3,%ymm13\nvpermilps $177,%ymm13,%ymm3\nkQ xDU70iy0J505zP0U0g5UB0JfgCU00qb05vg5UP0pP\nvpblendw $51,%ymm13,%ymm0,%ymm7\nvblendps $170,%ymm13,%ymm0,%ymm0\nkQ gDUd\nvpermilps $177,%ymm7,%ymm7\n"
"kQ 00.0y5rCU70yf00xgCUE0Ca0yPgCUkFH41V4FgggFUW\n{vex3} vpshufd $177,%ymm6,%ymm6\nkQ 1gxDMQU1U0JKf2rK2C5g9UN2ym\n{vex3} vmovups %ymm14,28(%rdx)\nkQ 2qx0Og\n{disp32} vmovups %ymm6,56(%rdx)\nkQ 2DHg6UL0vMg9Ui2p.0O60Ro2JFg9UUgDUb0R_0Ow06e0DIr9US0RF0dLO8UmgDUgg6UZ0Np0D4yDUR0dD\nvpshufd $177,%ymm12,%ymm11\nkQ 0je0Gw0vz\n.byte 15,31,0\nkQ O9UYODUf0fuFLn1ic06GF.V0e4DnY\n{disp32} vmovdqu %ymm9,84(%rdx)\n{vex3} vshufps $177,%ymm3,%ymm3,%ymm12\nkQ 1_T0IJ\n{vex3} {disp32} vmovups %ymm7,112(%rdx)\nkQ 1C1\nvmovdqu %ymm0,140(%rdx)\nkQ 6u3\n.byte 102,144\nkQ o8Ug\nvpalignr $12,%xmm8,%xmm15,%xmm11\nkQ oBUj\nret\n"
".p2align 12;.skip 64\nt48:\nmov %rcx,-8(%rsp)\nsub $18446744073709551488,%rdi\nsub $18446744073709551488,%rsi\nkQ l8U0l9U8aCU01C21SIaCU11C61SMaCU21CA1SQaCU31CE1SU\n.p2align 6\n0:\nkQ 3Pc3gg3..\nlea 400(%rdi),%r10\nlea 800(%rdi),%r11\nlea 1200(%rdi),%rcx\nmov $3,%eax\n.p2align 8\n1:\nkQ P8ZePBfW1Vc0QUTETmbDTmSATmPCfeO9Tm0SI0R20h60iMP9Te0iR0hBPAZW0RF0SVOCTePBTW1yw1SoODTW1j_1Ds0DJ0l3SETWSFTe1.o1ks0D7PClWPDle1V_1Ew0_NTETu0iB0jRbFTu0zV0yFOETuSFTu0jJ0i30zN0y7TDTWTCTe1j_1yw0lB1Ds1SwbCTWbFTe1ig1.k0jR0wE1Vc1CgP8aOPBgG0QUTETnO9TnbDTnPCgOSATn0R20SI0iM0h60hB0iRP9UOPAaG0RF0SVOCTfODTXPBUG1j_1yw0l3SETX1So1DsSFTf0DJ1ks1.o0D7PCmGPDmO1Ew1V_0_NTETv0iB0jRbFTv0yF0zVSFTvOETv0jJ0i30y70zNTDTXTCTf1yw1j_0lB1SwbCTXbFTf1.k1ig1Ds0jR0wE1CgP8b8PBh01Vc0QUTETobDToSAToPCh8O9To0SI0R20h60iMP9V80iR0hBPAb00RF0SVOCTgPBV01yw1SoODTY1j_1Ds0DJ0l3SETYSFTg1.o1ks0D7PCn0PDn81V_1Ew0_NTETw0iB0jRbFTw0zV0yFOETwSFTw0jJ0i30zN0y7TDTYTCTg1j_1yw0lB1Ds1SwbCTYbFTg1ig1.k0jR0wE1Vc1CgP8buPBhm0QUTETpO9TpbDTpPChuSATp0R20SI0iM0h60hB0iRP9VuPAbm0RF0SVOCThODTZPBVm1j_1yw0l3SETZ1So1DsSFTh0DJ1ks1.o0D7PCnmPDnu1Ew1V_0_NTETx0iB0jRbFTx0yF0zVSFTxOETx0jJ0i30y70zNTDTZTCTh1yw1j_0lB1SwbCTZbFTh1.k1ig1Ds0jR0wE1CgP8cePBiW1Vc0QUTETqbDTqSATqPCieO9Tq0SI0R20h60iMP9We0iR0hBPAcW0RF0SVOCTiPBWW1yw1SoODTa1j_1Ds0DJ0l3SETaSFTi1.o1ks0D7PCoWPDoe1V_1Ew0_NTETy0iB0jRbFTy0zV0yFOETySFTy0jJ0i30zN0y7TDTaTCTi1j_1yw0lB1Ds1SwbCTabFTi1ig1.k0jR0wE1Vc1CgP8dOPBjG0QUTETrO9TrbDTrPCjOSATr0R20SI0iM0h60hB0iRP9XOPAdG0RF0SVOCTjODTbPBXG1j_1yw0l3SETb1So1DsSFTj0DJ1ks1.o0D7PCpGPDpO1Ew1V_0_NTETz0iB0jRbFTz0yF0zVSFTzOETz0jJ0i30y70zNTDTbTCTj1yw1j_0lB1SwbCTbbFTj1.k1ig1Ds0jR0wE1CgP8e8PBk01Vc0QUTETsbDTsSATsPCk8O9Ts0SI0R20h60iMP9Y80iR0hBPAe00RF0SVOCTkPBY01yw1SoODTc1j_1Ds0DJ0l3SETcSFTk1.o1ks0D7PCq0PDq81V_1Ew0_NTET_0iB0jRbFT_0zV0yFOET_SFT_0jJ0i30zN0y7TDTcTCTk1j_1yw0lB1Ds1SwbCTcbFTk1ig1.k0jR0wE1Vc1CgP8euPBkm0QUTETtO9TtbDTtPCkuSATt0R20SI0iM0h60hB0iRP9YuPAem0RF0SVOCTlODTdPBYm1j_1yw0l3SETd1So1DsSFTl0DJ1ks1.o0D7PCqmPDqu1Ew1V_0_NTET.0iB0jRbFT.0yF0zVSFT.OET.0jJ0i30y70zNTDTdTCTl1yw1j_0lB1SwbCTdbFTl1.k1ig1Ds0jR0wE1Cg\n"
"sub $18446744073709551488,%rdi\nsub $18446744073709551488,%r10\nsub $18446744073709551488,%r11\nsub $18446744073709551488,%rcx\nadd $6144,%rsi\ndec %eax\n.byte 15,133;.long 1b-.-4\nkQ O8TYOCTXbDTYPBV01Vw0gVSETYPFV80B20FIP9TeTATY0hA0RF0h70lNPBTWP8UO1yw1So0lQ0VVODTWPAUG1j_1Ds0DJ0l3SFTXSETW1ks1.o0D7PCVmPDVu1V_1Ew0_NTETZ0iBbFTZ0yF0jR0zVSFTZOETZ0i3n0U00jJ0y7TCTX0zNTDTW1j_1ywn5Uu0lBbFTX1.k1SwbCTW1ign1Umn4U81Ds0wE1Vc1Cg0QUn7WOn3WGn2VW\nadd $1216,%rdi\nkQ 0jRn6Ve\nsub $18432,%rsi\nadd $768,%rdx\nadd $16,%r8\nmov -8(%rsp),%rcx\nkQ l8U0l9U8aCU01C21SIaCU11C61SMaCU21CA1SQaCU31CE1SU\ndec %r9\n.byte 15,133;.long 0b-.-4\n"
"kQ 700\nret\n.noaltmacro\n");
__asm__(".text;.p2align 12;.skip 1280");
/* kamenlevi: A and B far apart in size (8 samples each): scale by powers of 2 first, idea Higham / #29169 isultanov */
static float Ka[16384],Kb[16384];
AI int kt(const float*p,int n){unsigned m=0,u;for(int i=0;i<n;i++){__builtin_memcpy(&u,p+i,4);u*=2;if(u>m)m=u;}return m>>24;}
A8 kg(GA,int M,int N,int K,void(*f)(GA)){int m=M*K,n=N*K,i,x=kt(a,m),y=kt(b,n);if(!x||!y||x>254||y>254){fl(a,b,c,M,N,K);return;}x=(x-y)/2;union{int i;float f;}p={(127-x)<<23},q={(127+x)<<23};for(i=0;i<m;i++)Ka[i]=a[i]*p.f;for(i=0;i<n;i++)Kb[i]=b[i]*q.f;f(Ka,Kb,c);}
AI __m128 kv(const float*p,int n){return _mm_max_ps(_mm_andnot_ps(_mm_set1_ps(-0.f),Jg(p)),_mm_andnot_ps(_mm_set1_ps(-0.f),Jg(p+n)));}
__attribute__((aligned(64),used))static void cg2(const float*a,const float*b,float*c,int M,int N,int K){void(*f)(GA);
if(__builtin_expect(M<=0||N<=0,0))return;if(__builtin_expect(K<=0,0)){for(L i=0;i<(L)M*N;i++)c[i]=0;return;}if(M==N&&N==K){if(M==13){g13_13_13(a,b,c);return;}if(M==15){g15_15_15(a,b,c);return;}if((unsigned)M>127||!(f=TA[M]))goto l;}
else if((unsigned)(M|N|K)<256)switch(M*1000000+N*1000+K){case 48048100:f=g48_48_100;break;case 16128128:f=sg16;break;case 128016128:f=sg128;break;default:goto l;}else goto l;
{__m128 x=kv(a,(unsigned)M*K/2),y=kv(b,(unsigned)N*K/2);x=_mm_max_ps(_mm_unpacklo_ps(x,y),_mm_unpackhi_ps(x,y));x=_mm_max_ps(x,_mm_movehl_ps(x,x));uint64_t u=_mm_cvtsi128_si64(_mm_castps_si128(x));if((unsigned)((unsigned)u>>23)-(unsigned)(u>>55)+2>4){kg(a,b,c,M,N,K,f);return;}}
f(a,b,c);return;l:fl(a,b,c,M,N,K);}
