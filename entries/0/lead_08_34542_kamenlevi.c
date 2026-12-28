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
#define Jo _mm256_set1_ps
#define Jp __m256i
#define Jq _mm256_cmp_ps
#define Jr _mm256_and_si256
#define Js _mm256_setzero_si256
#define Jt unsigned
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
#define Zs Jh
#define Sa _mm256_store_ps
#define Lo _mm256_castps256_ps128
#define Hi _mm256_extractf128_ps
#define Zx Jd
typedef __m256 V;typedef long L;typedef signed char G;
#define AI __attribute__((Jn))static inline
#define NI __attribute__((noinline,noclone,no_reorder,aligned(64)))static
#define NG(n) __asm__(".p2align 12;.skip " #n);NI
#define GA const float*a,const float*b,float*c
/* ---- 50 and 100 cubed: complete paths of autoprize #26239 by saatvik-viniak (MIT; also in #26286 by Lexovian, MIT), derived from #26133 by SohaibAli9
 * (MIT); order of the 2 by 32 group: SohaibAli9, on #16920 by Lexovian, from #8776 and #7467 by apullin, #12473 and #3541 by tcb_dna, #3119 by tugay, #2589 and
 * #3033 by saatvik-viniak. Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan). */
static float RW[73728]__attribute__((aligned(4096)));
/* pk: the packed block at the first (d < 0: last) of 8 places in RW whose address bits 15 to 24 (upper five xor lower five) differ from those of A, B and C; the first place if none does: tcb_dna */
static inline __attribute__((Jn))Jt hb(const float*p){size_t x=(size_t)p>>15;return 1u<<((x^x>>5)&31);}
static inline __attribute__((Jn))float*pk(const float*a,long m,const float*b,long n,const float*c,long l,long d){Jt h=hb(a)|hb(a+m-1)|hb(b)|hb(b+n-1)|hb(c)|hb(c+l-1);
if(m>8192)h|=hb(a+m/2);if(n>8192)h|=hb(b+n/2);if(l>8192)h|=hb(c+l/2);float*o=(float*)(((size_t)RW+32767)&~(size_t)32767),*p=d>0?o:o+57344;
_Pragma("GCC unroll 1")for(int k=0;k<8;k++,p+=d)if(!(h&hb(p)))return p;return o;}
#define HH(a,b)Je(Jf(a,b),_mm256_unpackhi_ps(a,b))
#define H2(a,b)Je(Ja(a,b,0x44),Ja(a,b,0xee))
/* kamenlevi: guard over ALL rows and columns, on the correction sums that are there anyway: Gq = lane by lane the largest absolute column sums, as integers, so that not-a-number counts as the largest. Gr = the largest row sums
 * and partial row sums, unsigned with the sign: where products cancel in a row some are large and negative, and these win. The error follows (largest sums + a^2 + b^2) / (a b), a and b the largest entries.
 * Up to 63 cubed (gd): b^2 from one entry of every column (GB) as a floor under Gq, then r < t q and q < t r', r' = r with neighbours exchanged. Larger shapes: ge samples A and B in front: a^2 + b^2 below 5 a b, not both
 * matrices of nearly constant size (rounding errors that add up), then all sums below t a b. All false for not-a-number, infinity, zero */
void kg(GA,int,int,int);static void cg2(GA,int,int,int);
#define GK Jp Gk=_mm256_set1_epi32(0x7fffffff),Gq=Js(),Gr=Gq;
#define Gc(p)Jr(Gk,_mm256_loadu_si256((const Jp*)(p)))
#define Gs _mm256_castps_si256
#define Gf _mm256_castsi256_ps
#define Gm(a,b)a=_mm256_max_epu32(a,b);
#define GQ(p)Gm(Gq,Gc(p))Gm(Gq,Gc((p)+8))
#define GB(n,l)_Pragma("GCC unroll 8")for(L i=0;i<n;i++){Gm(Gq,Gc(b+(i<n-1?8*i:l)))}Gq=Gs(Jj(Gf(Gq),Gf(Gq)));
/* x: n vectors of row sums, the last one at x + l */
#define GR(x,n,l)_Pragma("GCC unroll 16")for(L i=0;i<n;i++)Gm(Gr,_mm256_loadu_si256((const Jp*)((x)+(i<n-1?8*i:l))))
#define GD(n,t)if(__builtin_expect(gd(Jr(Gr,Gk),Gq,t),0)){kg(a,b,c,n,n,n);return;}
#define GZ(M,N,K)Gm(Gq,Jr(Gr,Gk))if(__builtin_expect(_mm256_movemask_ps(Jq(Gf(Gq),Gt,_CMP_NLT_UQ)),0)){kg(a,b,c,M,N,K);return;}
AI int gd(Jp a,Jp b,float l){V r=Gf(a),q=Gf(b),t=Jo(l);return _mm256_movemask_ps(_mm256_or_ps(Jq(r,Jj(q,t),_CMP_NLT_UQ),Jq(q,Jj(Ja(r,r,0xb1),t),_CMP_NLT_UQ)));}
AI V gj(Jp a){Gm(a,_mm256_permute2x128_si256(a,a,1))Gm(a,_mm256_shuffle_epi32(a,0x4e))Gm(a,_mm256_shuffle_epi32(a,0xb1))return Gf(a);}
/* the start of A and B and entries spread over both: largest ones, and the mean square of 64 of each */
#define GE(p,q)_Pragma("GCC unroll 4")for(L i=0;i<4;i++){Jp z=Gc(a+(p)*K+8*i),y=Gc(b+q+8*i);Gm(Gr,z)Gm(Gq,y)u[i]=Jc(Gf(z),Gf(z),u[i]);v[i]=Jc(Gf(y),Gf(y),v[i]);}
AI V gh(V*u){V x=Je(Je(u[0],u[1]),Je(u[2],u[3]));x=Je(x,Ji(x,x,1));x=Je(x,Ja(x,x,0x4e));return Je(x,Ja(x,x,0xb1));}
NI V ge(const float*a,const float*b,L M,L N,L K){GK V u[4]={Jh(),Jh(),Jh(),Jh()},v[4]={Jh(),Jh(),Jh(),Jh()},p,q;GE(0,0)GE(M/4*i+M/8,N+16*i)for(L i=32;i<N;i+=8)Gm(Gq,Gc(b+i))
p=gj(Gr);q=gj(Gq);V w=Jj(Jj(p,q),Jo(32));p=Jj(p,p);q=Jj(q,q);return _mm256_and_ps(w,_mm256_and_ps(Jq(Jj(gh(u),gh(v)),Jj(Jj(p,q),Jo(1024.0f)),_CMP_LT_OQ),Jq(Je(p,q),Jj(w,Jo(.16)),_CMP_LT_OQ)));}
#define XI1(R,a,x,K){V v[8];_Pragma("GCC unroll 8")for(int t=0;t<8;t++)v[t]=R((a)+t*(K));_Pragma("GCC unroll 4")for(int t=0;t<8;t+=2){Gm(Gr,Gs(v[t]))Gm(Gr,Gs(v[t+1]))v[t]=HH(v[t],v[t+1]);}V p=H2(v[0],v[2]),q=H2(v[4],v[6]);V z_=Je(Ji(p,q,0x20),Ji(p,q,0x31));Jk(x,_mm256_xor_ps(z_,Jo(-0.f)));}
#define LU Jb
static const Jp m7_={-1,-1,-1,0xffffffff};
__asm__(".text;.p2align 12;.skip 3584");
__asm__(".text\n"
".altmacro;.macro KY ZZ,GG;kk=y\\ZZ\\()_\\GG-kb;.endm;.macro KZ BB,ZZ;g=s-(\\BB);ok=(g>=0)&(g<NG);.if SQ;kk=g*4+\\ZZ-kb;.if HG*(\\ZZ<2);.if g==NG-1;ok=0;.endif;.endif;.elseif ok;.if g<8*FB;kk=g/8*32+g-g/8*8+\\ZZ*8-kb;.else;KY \\ZZ,%g;ok=kk+kb>=0;.endif;.endif;.endm;.macro B BB,ZZ,VV,DD;KZ \\BB,\\ZZ;.if ok;vmovups kk*PS+32*\\VV(%rsi),%ymm\\DD;.endif;.endm;.macro A BB,ZZ,RR,DD;KZ \\BB,\\ZZ;.if ok;vbroadcastss kk*4-128(%r\\RR),%ymm\\DD;.if PA*(((kk+kb)&15)==0);prefetcht0 kk*4-128+PA(%r\\RR);.endif;.endif;.endm;.macro AD BB,ZZ,RR,DD;KZ \\BB,\\ZZ;.if ok;vbroadcastsd kk*4-128(%r\\RR),%ymm\\DD;.endif;.endm;.macro W BB,ZZ,DD,XX;KZ \\BB,\\ZZ;.if ok;vpermilps $0xb1,%ymm\\XX,%ymm\\DD;.endif;.endm;.macro P BB,DD,XX,YY;KZ \\BB,0;.if ok;vaddps %ymm\\YY,%ymm\\XX,%ymm\\DD;.endif;.endm;.macro F BB,ZZ,DD,XX,YY;KZ \\BB,\\ZZ;.if ok;vfmadd231ps %ymm\\YY,%ymm\\XX,%ymm\\DD;.endif;.endm;.macro U0 NN,DD,RR;.if s==\\NN;vmovups \\DD(%rsi),%ymm\\RR;.endif;.endm;.macro U1 NN,DD,GG,RR;.if s==\\NN;vbroadcastss \\DD(%r\\GG),%ymm\\RR;.endif;.endm;.macro U2 NN,AA,BB,CC;.if s==\\NN;vfmadd231ps %ymm\\AA,%ymm\\BB,%ymm\\CC;.endif;.endm;.macro U3 NN,RR,DD;.if s==\\NN;vmovups %ymm\\RR,\\DD(%rdx);.endif;.endm;.macro U4 NN,DD,RR;.if s==\\NN;vmovups \\DD(%rcx),%ymm\\RR;.endif;.endm;.macro U5 NN,DD,RR;.if s==\\NN;vbroadcastss \\DD(%r8),%ymm\\RR;.endif;.endm;.macro U6 NN,AA,BB,CC;.if s==\\NN;vaddps %ymm\\AA,%ymm\\BB,%ymm\\CC;.endif;.endm;.macro T NN,II:vararg;.if s==\\NN;\\II;.endif;.endm;.macro XQa RR,UU;vbroadcastss \\RR*SA+4*i(%rdi),%ymm\\UU;.endm;.macro XQf AA,UU,XX;vfmadd231ps %ymm\\XX,%ymm\\UU,%ymm\\AA;.endm;.macro XQz NN;vxorps %xmm\\NN,%xmm\\NN,%xmm\\NN;.endm;.macro XQs AA,OO,BB;vmovups %ymm\\AA,\\OO(%\\BB);.endm;.macro XRv ZZ,VV,XX,NN;MX=(\\VV==VR-1)*MK;.if MX;vmaskmovps \\ZZ*SB+32*\\VV(%rsi),%ymm15,%ymm\\XX;.else;vmovups \\ZZ*SB+32*\\VV(%rsi),%ymm\\XX;.endif;.if SWD*(\\ZZ>1);vblendps $0xaa,(5-\\ZZ)*SB+32*\\VV(%rsi),%ymm\\XX,%ymm15;vmovaps %ymm15,x\\ZZ\\()_\\VV(%r8);.else;vmovaps %ymm\\XX,x\\ZZ\\()_\\VV(%r8);.endif;r=0;.rept HR;XQf %(r*VR+\\VV+A2*(\\ZZ-\\ZZ/2*2)),%(HR*VR+VR+r),\\XX;r=r+1;.endr;.if \\ZZ==1;vfnmadd231ps x0_\\VV(%r8),%ymm\\XX,%ymm\\NN;.endif;.endm;.macro XRz ZZ;i=\\ZZ;.if PB;prefetcht0 (PB+\\ZZ)*SB(%rsi);prefetcht0 (PB+\\ZZ)*SB+32*VR-4(%rsi);.if VR>2;prefetcht0 (PB+\\ZZ)*SB+64(%rsi);.endif;.endif;r=0;.rept HR;XQa %r,%(HR*VR+VR+r);r=r+1;.endr;v=0;.rept VR;XRv \\ZZ,%v,%(HR*VR+VR+HR),%(HR*VR+v);v=v+1;.endr;.endm;.macro XRe AA,BB;vaddps %ymm\\AA,%ymm\\BB,%ymm\\BB;.endm;.macro Ssv3;F 1,0,7,9,10;U3 28,7,496;B 0,2,-8,14;B 0,2,-7,9;B 0,2,-6,13;A 0,2,10,12;B 0,2,-5,10;U4 25,96,9;F 0,2,0,9,11;U3 26,1,32;F 0,2,4,9,12;F 0,2,5,10,12;F 0,2,1,10,11;F 0,2,2,14,11;F 0,2,6,14,12;A 0,1,di,10;A 0,0,10,9;F 0,2,3,13,11;F 0,2,7,13,12;U6 26,13,11,2;B 0,0,4,13;U3 25,3,96;A 0,0,di,11;B 0,1,1,12;P 0,15,10,13;U3 25,2,64;P 0,14,11,12;F 0,0,0,14,15;B 0,0,6,14;P 0,12,9,12;P 0,13,8,13;U6 27,13,14,1;B 0,1,3,15;F 0,0,4,12,13;P 0,13,10,14;P 0,12,11,15;F 0,0,1,12,13;A 0,3,di,12;A 0,3,10,13;P 0,14,8,14;P 0,15,9,15;F 0,0,5,15,14;B 0,3,-4,15;B 0,3,-3,14;U6 25,13,8,0;F 0,3,2,14,12;U6 29,10,9,7;F 0,3,6,14,13;F 0,3,3,15,12;F 0,3,7,15,13;U5 25,12,10;B 0,3,-2,14;B 0,3,-1,15;U6 25,13,9,3;F 0,3,4,14,13;F 0,3,0,14,12;F 0,3,5,15,13;F 0,3,1,15,12;B 0,1,8,12;B 0,0,13,13;P 0,14,11,12;P 0,15,10,13;U3 24,0,0;F 0,0,2,14,15;P 0,14,9,12;B 0,0,14,12;B 0,1,11,15;P 0,13,8,13;U3 25,5,432;U6 27,10,14,5;P 0,10,10,12;U3 24,4,400;U6 31,10,11,6;P 0,11,11,15;F 0,0,6,14,13;U5 24,8,13;U6 26,10,8,4;F 0,0,3,11,10;U4 24,64,11;P 0,9,9,15;U4 24,32,14;U3 24,6,464;P 0,10,8,12;U4 24,0,8;A -1,1,10,8;A -1,2,di,11;.endm;HG=0;NG=25;FB=3;PS=128;PA=800;SQ=1;kb=0;.p2align 6;sv3:;pushq %rbx;addq $128,%rdi;leaq 400(%rdi),%r10;vmovups 0(%rcx),%ymm8;vmovups 32(%rcx),%ymm9;vmovups 64(%rcx),%ymm10;vmovups 96(%rcx),%ymm11;vbroadcastss 0(%r8),%ymm12;vaddps %ymm12,%ymm8,%ymm0;vaddps %ymm12,%ymm9,%ymm1;vaddps %ymm12,%ymm10,%ymm2;vaddps %ymm12,%ymm11,%ymm3;vbroadcastss 4(%r8),%ymm12;vaddps %ymm12,%ymm8,%ymm4;vaddps %ymm12,%ymm9,%ymm5;vaddps %ymm12,%ymm10,%ymm6;vaddps %ymm12,%ymm11,%ymm7;.p2align 6;1:;s=-1;.rept 2;Ssv3;s=s+1;.endr;movl $11,%ebx;.p2align 6;2:;.rept 2;Ssv3;s=s+1;.endr;addq $32,%rdi;addq $32,%r10;addq $1024,%rsi;decl %ebx;jnz 2b;kb=88;s=23;.rept 9;Ssv3;s=s+1;.endr;addq $448,%rdi;addq $448,%r10;addq $-11264,%rsi;addq $800,%rdx;addq $8,%r8;decq %r9;jnz 1b;popq %rbx;vzeroupper;ret;PB=4;A2=0;SWD=0;MK=0;HR=2;VR=4;PS=128;SB=400;SA=400;x2_0=32;x2_1=96;x2_2=0;x2_3=64;x3_0=320;x3_1=352;x3_2=288;x3_3=256;x0_0=128;x1_0=160;x0_1=192;x1_1=224;x0_2=416;x1_2=384;x0_3=448;x1_3=480;sv4:;n=0;.rept HR*VR+VR;XQz %n;n=n+1;.endr;movl $25,%eax;.p2align 5;8:;XRz 0;XRz 1;XRz 2;XRz 3;addq $4*SB,%rsi;addq $16,%rdi;addq $4*PS,%r8;decl %eax;jnz 8b;n=0;.rept VR;XQs %(HR*VR+n),%(32*n),rcx;n=n+1;.endr;n=0;.rept HR*VR;XQs %n,%(n/VR*SB+(n-n/VR*VR)*32),rdx;n=n+1;.endr;ret\n"
);
extern void sv4(const float*a,const float*b,float*c,float*eta,float*d);
__asm__(
".macro Ssv5;U1 12,68,10,10;U1 12,68,ax,13;U2 12,10,12,3;U2 12,8,11,0;F 0,2,2,9,12;U6 13,10,9,1;F 0,2,0,9,11;A 0,2,ax,14;U2 12,10,11,2;U6 13,11,9,3;U5 13,28,12;F 0,2,3,13,12;U2 12,9,12,5;U0 12,2848,10;U6 15,11,8,4;F 0,2,4,9,8;U6 14,12,8,6;F 0,2,5,13,8;U1 12,48,di,14;U2 12,8,12,1;B 0,3,1,11;B 0,3,0,10;U0 12,2816,8;B 0,0,1,8;A 0,3,di,12;U2 12,13,12,7;F 0,2,6,9,14;F 0,2,7,13,14;U2 12,13,11,6;U1 12,48,10,12;U2 12,14,8,0;B 0,1,0,9;F 0,3,0,10,12;U2 12,12,10,3;F 0,3,1,11,12;U1 12,48,ax,13;U1 12,48,11,15;A 0,3,10,12;U6 13,11,8,2;U3 13,4,400;A 0,3,11,13;F 0,3,3,11,12;F 0,3,4,10,13;F 0,3,5,11,13;F 0,3,2,10,12;A 0,3,ax,15;A 0,0,di,14;U2 12,14,10,1;U2 12,9,11,4;A 0,1,di,13;U2 12,12,8,2;P 0,12,14,9;F 0,3,6,10,15;U2 12,13,8,6;F 0,3,7,11,15;U2 12,15,8,4;B 0,0,0,11;B 0,1,1,10;U4 12,0,8;U3 12,0,0;U4 12,32,9;U2 12,15,10,5;P 0,15,13,8;P 0,14,14,10;U2 12,13,10,7;U5 12,16,10;U5 13,24,11;U6 14,10,8,0;P 0,13,13,11;F 0,0,0,12,13;F 0,0,1,14,15;A 0,0,10,14;A 0,1,10,12;U3 12,6,600;P 0,13,14,9;P 0,14,14,10;P 0,15,12,11;P 0,12,12,8;F 0,0,3,14,12;A 0,1,11,12;A 0,0,11,14;F 0,0,2,13,15;U3 12,2,200;U3 15,7,632;U6 18,12,9,7;P 0,13,14,9;P 0,15,12,11;F 0,0,4,13,15;A 0,0,ax,13;P 0,12,12,8;P 0,15,14,10;U5 12,20,11;A 0,1,ax,14;U3 12,3,232;F 0,0,5,15,12;A -1,2,10,12;P 0,9,13,9;P 0,15,14,11;U3 12,1,32;A -1,2,di,11;F 0,0,6,9,15;U1 11,68,11,9;P 0,10,13,10;U6 14,11,9,5;P 0,8,14,8;U0 11,3136,11;U0 11,3168,12;U3 13,5,432;B -1,2,0,9;B -1,2,1,13;F 0,0,7,10,8;F -1,2,1,13,11;U1 11,68,di,8;A -1,2,11,8;.endm;NG=12;FB=1;PS=64;PA=0;SQ=0;kb=0;y0_8=32;y1_8=36;y2_8=40;y3_8=45;y0_9=33;y1_9=37;y2_9=41;y3_9=46;y0_10=34;y1_10=38;y2_10=42;y3_10=47;y0_11=35;y1_11=39;y2_11=43;y3_11=48;.p2align 6;.p2align 12;.skip 3072;sv5:;pushq %rbx;addq $128,%rdi;leaq 200(%rdi),%r10;leaq 400(%rdi),%r11;leaq 600(%rdi),%rax;vmovups 0(%rcx),%ymm8;vmovups 32(%rcx),%ymm9;vbroadcastss 0(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm0;vaddps %ymm10,%ymm9,%ymm1;vbroadcastss 4(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm2;vaddps %ymm10,%ymm9,%ymm3;vbroadcastss 8(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm4;vaddps %ymm10,%ymm9,%ymm5;vbroadcastss 12(%r8),%ymm10;vaddps %ymm10,%ymm8,%ymm6;vaddps %ymm10,%ymm9,%ymm7;.p2align 6;1:;s=-1;.rept 20;Ssv5;s=s+1;.endr;addq $800,%rdi;addq $800,%r10;addq $800,%r11;addq $800,%rax;addq $800,%rdx;addq $16,%r8;decq %r9;jnz 1b;popq %rbx;vzeroupper;ret\n"
);
void s6(const float*a,const float*b,float*c,float*eta,float*d);
__asm__(".text;.p2align 12;.skip 640");
__asm__(".noaltmacro\n");
extern void sv5(const float*a,const float*b,float*c,const float*eta,const float*xi,long n);
extern void sv3(const float*a,const float*b,float*c,const float*eta,const float*xi,long n);
#define Z2(p)Jd(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)(p))))
NI Jp sx9(const float*a,float*x,long n){Jp Gr=Js();for(;n>0;n-=8,a+=800,x+=8){V v[4];
#pragma GCC unroll 4
for(int t=0;t<4;t++){const float*p=a+t*200,*q=p+100;V z=Jh(),l,m,s=z;
#define G5(A,B,C,D)l=Ja(A,B,0x44);m=Ja(C,D,0x44);s=Jc(Ja(l,m,0x88),Ja(l,m,0xdd),s);
#pragma GCC unroll 8
for(int k=0;k<96;k+=16){G5(LU(p+k),LU(p+k+8),LU(q+k),LU(q+k+8))}
G5(Z2(p+96),z,Z2(q+96),z)v[t]=s;Gm(Gr,Gs(s))}
V h=_mm256_hadd_ps(v[0],v[1]),g=_mm256_hadd_ps(v[2],v[3]);Jk(x,_mm256_xor_ps(Je(Ji(h,g,0x20),Ji(h,g,0x31)),Jo(-0.f)));}return Gr;}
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
NI void g100_100_100(const float*a,const float*b,float*c){GK V Gt=ge(a,b,100,100,100);float*P=pk(a,10000,b,10000,c,10000,-8192);float*e=P+224;Gr=sx9(a+200,P+512+2,96);{const float*p=a+9800,*q=p+100;V s0=Jh(),s1=Jh(),l;_Pragma("GCC unroll 6")for(int k=0;k<96;k+=16){l=Ja(LU(p+k),LU(p+k+8),0x44);s0=Jc(Ja(l,l,0x88),Ja(l,l,0xdd),s0);l=Ja(LU(q+k),LU(q+k+8),0x44);s1=Jc(Ja(l,l,0x88),Ja(l,l,0xdd),s1);}Gm(Gr,Gs(s0))Gm(Gr,Gs(s1))__m128 u0=_mm_add_ps(Lo(s0),Hi(s0,1)),u1=_mm_add_ps(Lo(s1),Hi(s1,1));P[512+98]=-(_mm_cvtss_f32(_mm_hadd_ps(u0,u0))+p[96]*p[97]);P[512+99]=-(_mm_cvtss_f32(_mm_hadd_ps(u1,u1))+q[96]*q[97]);}for(int j=0;j<96;j+=32){sv4(a,b+j,c+j,e,P+1040);GQ(e)GQ(e+16)if(j==64){GR(P+514,13,90)GZ(100,100,100)}sv3(a+200,P+1040,c+200+j,e,P+512+2,49);}sd4(a,b+96,c+96,P+4352);}
AI V r50_50_50(const float*a){V s;s=Jj(Jb(a+0),Jb(a+8));s=Jc(Jd(Jg(a+32)),Jd(Jg(a+36)),s);return s;}
__asm__(".p2align 12;.skip 832");
NI void g50_50_50(const float*a,const float*b,float*c){GK GB(7,42)float*P=pk(a,2500,b,2500,c,2500,-8192);float*e=P+224;for(int i=2;i<50;i+=8)XI1(r50_50_50,a+i*50,P+512+i,50)for(int j=0;j<48;j+=16){s6(a,b+j,c+j,e,P+1040);GQ(e)if(j==32){GR(P+514,6,40)GD(50,64)}sv5(a+100,P+1040,c+100+j,e,P+512+2,12);}du50(a,b+48,c+48);}
__asm__(".p2align 12\n");
static float W[6528]__attribute__((aligned(4096)));
#define ET (W+4096+224)
/* -sums of p1 * p2 over the columns of B itself, n pair groups */
AI void ed(float*X,const float*b,L N,const G*g,L n,L v){V e[8];L m=8/v;
U8 for(L j=0;j<8;j++)e[j]=Zs();
U1 for(L i=0;i<n;i+=m)
U4 for(L t=0;t<m;t++)if(i+t<n){const float*p=b+g[4*(i+t)+2]*N,*q=b+g[4*(i+t)+3]*N;
U4 for(L j=0;j<v;j++)e[t*v+j]=Fn(Lu(p+8*j),Lu(q+8*j),e[t*v+j]);}
if(v==2){
U4 for(L j=0;j<4;j++)e[j]=Je(e[j],e[j+4]);}
U4 for(L j=0;j<v;j++)Sa(X+8*j,Je(e[j],e[j+v]));}
__asm__(".p2align 12;.skip 4736\n");
__asm__(".p2align 12;.skip 1920");
/* -sums of a[p1] * a[p2] of every row: h blocks of 8 pairs 32 steps apart, 4 pairs from step q */
AI V xr(const float*a,L h,L q){V x=Zs();
U4 for(L i=0;i<h;i++)x=Fn(Lu(a+32*i),Lu(a+32*i+8),x);
if(q>=0)x=Fn(Zx(Jg(a+q)),Zx(Jg(a+q+4)),x);return x;}
AI Jp xs(float*X,const float*a,L M,L K,L h,L q){L i=0;Jp Gr=Js();for(;i<M;i+=4){L r=M-i;V x=xr(a+i*K,h,q),y=r>1?xr(a+(i+1)*K,h,q):x,z=r>2?xr(a+(i+2)*K,h,q):x,w=r>3?xr(a+(i+3)*K,h,q):x;Gm(Gr,Gs(x))Gm(Gr,Gs(y))Gm(Gr,Gs(z))Gm(Gr,Gs(w))x=H2(HH(x,y),HH(z,w));_mm_store_ps(X+i,_mm_add_ps(Lo(x),Hi(x,1)));}return Gr;}
/* the last q columns as dot products, r rows at a time; D = columns of B, one after the other */
void t42_31_31(const float*a,const float*b,float*c,const float*s,const float*e,L n);
extern void y31(const float*,const float*,float*,float*);
NG(512) void g31_31_31(GA){GK GB(4,23)float*w=W+(((L)c+3520&4032)>>2);Jp Gz=xs((w+4160),a+3*31,28,31,1,-1);static const G g[]={16,24,0,8,17,25,1,9,18,26,2,10,19,27,3,11,20,28,4,12,21,29,5,13,22,30,6,14,23,-1,7,15};
y31(a,b,c,w);GQ(w+4320)t42_31_31(a+3*31,w,c+3*31,(w+4320),(w+4160),7);
y31(a,b+15,c+15,w);GQ(w+4320)t42_31_31(a+3*31,w,c+3*31+15,(w+4320),(w+4160),7);Gr=Jr(Gz,Gk);_Pragma("GCC unroll 4")for(L i=0;i<4;i++)Gm(Gr,Gc(w+4160+(i<3?8*i:20)))GD(31,256)}
__asm__(".p2align 12;.skip 6656\n");
__asm__(".p2align 12;.skip 2112");
extern void t63x(const float*a,const float*bp,float*c,const float*eta,const float*xi,long n);extern void sw63(const float*a,const float*b,float*c,float*eta,float*d);
AI V rq63(const float*a){return Fm(LU(a),LU(a+15),Jj(_mm256_maskload_ps(a+8,m7_),LU(a+23)));}
NG(2304) void g63_63_63(GA){GK GB(8,55)float*P=pk(a,3969,b,3969,c,3969,-8192);for(L i=3;i<63;i+=8){if(i>55)i=55;XI1(rq63,a+i*63,P+64+i,63)}
for(L j=0;j<63;j+=16){if(j>47)j=47;sw63(a,b+j,c+j,P+224,P+1040);GQ(P+224)if(j==47){GR(P+67,8,52)GD(63,64)}t63x(a+189,P+1040,c+189+j,P+224,P+64+3,15);}}
__asm__(".p2align 12;.skip 896");
void Jm(const float*a,const float*b,float*c,const float*s,const float*e,L n);
/* zbig: 48x48x100: tile of 4 x 16 with the frame of the 2 x 32 tile (A and B change places), written out for 8 groups, 25 pairs, searched */
extern void t48(const float*,const float*,float*,const float*,const float*,long);
AI V rs48(const float*a){return Jc(Jb(a),Jb(a+8),Jc(Jb(a+32),Jb(a+40),Jc(Jb(a+64),Jb(a+72),Jj(Zx(_mm_load_ss(a+96)),Zx(_mm_load_ss(a+97))))));}
NG(2048) void g48_48_100(GA){GK V Gt=ge(a,b,48,48,100);float*P=pk(a,4800,b,4800,c,2304,-8192);U1 for(int i=0;i<48;i+=8)XI1(rs48,a+i*100,P+64+i,100)
U1 for(int j=0;j<48;j+=16){V x[4],y[4];const float*q=b+j;
U4 for(int i=0;i<4;i++)x[i]=y[i]=Zs();
U8 for(int k=0;k<8;k++)
U3 for(int i=0;i<3;i++){const float*r=q+48*(32*i+k);x[i]=Fn(Lu(r),Lu(r+384),x[i]);y[i]=Fn(Lu(r+8),Lu(r+392),y[i]);}
q+=4608;Sa(P+224,Je(Je(x[0],x[2]),Je(x[1],Fn(Lu(q),Lu(q+48),x[3]))));Sa(P+232,Je(Je(y[0],y[2]),Je(y[1],Fn(Lu(q+8),Lu(q+56),y[3]))));GQ(P+224)if(j==32){GR(P+64,6,40)GZ(48,48,100)}t48(a,b+j,c+j,P+224,P+64,12);}}
__asm__(".p2align 12;.skip 3072");
void g23(GA);
void g15_15_15(GA);
void p52_13_13(const float*a,const float*b,float*c,const float*s,const float*e);
void p42_13_13(const float*a,const float*b,float*c,const float*s,const float*e);
NI void g13_13_13(GA){p52_13_13(a+0*13,b,c+0*13,ET,ET);for(L i=5;i<13;i+=4)p42_13_13(a+i*13,b,c+i*13,ET,ET);}
extern void t45x(const float*a,const float*bp,float*c,const float*eta,const float*xi,long n);
extern void sw45(const float*a,const float*b,float*c,float*eta,float*d);
/* 45 cubed. Rows 0..4: one packing strip that also forms the column sums; rows 5..44: one rolling tile of 4x16. The split 5 rows + 10 tiles is that of #26240/#26291 by tcb_dna (MIT). Group g of the packed B holds the steps g, g+11, g+22, g+33 of B (pairs (k,k+11)). */
/* -sum a[k]*a[k+11], k<11 */
AI V rq45(const float*a){return Jc(Jd(Jg(a+8)),Jd(_mm_maskload_ps(a+19,_mm_setr_epi32(-1,-1,-1,0))),Jj(LU(a),LU(a+11)));}
NG(2048) void g45_45_45(GA){GK GB(6,37)float*P=pk(a,2025,b,2025,c,2025,8192);float e[16]__attribute__((aligned(64)));for(int i=5;i<45;i+=8)XI1(rq45,a+i*45,P+64+i,45)
for(int j=0;j<45;j+=16){if(j>29)j=29;sw45(a,b+j,c+j,e,P+1040);GQ(e)if(j==29){GR(P+69,5,32)GD(45,64)}t45x(a+225,P+1040,c+225+j,e,P+64+5,10);}}
/* 16x128x128: the 2x32 tile and the packing pass of our n=128 kernel, from #13816 by apullin, #26574 by tcb_dna, #24930 by SohaibAli9, #16887 by Lexovian (MIT) */
extern void p16w(const float*,const float*,float*,float*);
AI V r16w(const float*a){return Fm(Lu(a),Lu(a+8),Fm(Lu(a+16),Lu(a+24),Fm(Lu(a+32),Lu(a+40),Jj(Lu(a+48),Lu(a+56)))));}
NI void sg16(const float*a,const float*b,float*c){GK V Gt=ge(a,b,16,128,128);float*P=pk(a,2048,b,16384,c,2048,-8192);XI1(r16w,a,P+1008,128)XI1(r16w,a+1024,P+1016,128)U1 for(L j=0;j<128;j+=32){p16w(a,b+j,c+j,P);GQ(P+864)GQ(P+880)}GR(P+1008,2,8)GZ(16,128,128)}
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
/* zbig: 128x16x128: tile of 4 x 16 with the frame of the 2 x 32 tile (A and B change places); each tile forms the row sums of its own four rows first, searched */
extern void t128(const float*,const float*,float*,const float*,const float*,long);
NI void sg128(const float*a,const float*b,float*c){GK V Gt=ge(a,b,128,16,128);float*P=pk(a,16384,b,2048,c,2048,-8192);quarter_cols(b,P+224);t128(a,b,c,P+224,P+64,32);GQ(P+224)_Pragma("GCC unroll 16")for(L i=0;i<16;i++)Gm(Gq,Gc(P+64+8*i))GZ(128,16,128)}
__asm__(".p2align 12;.skip 3328");
NI void fl(const float*a,const float*b,float*c,L M,L N,L K){for(L i=0;i<M;i++){float*d=c+i*N;memset(d,0,N*4);L k=0;
for(;k+4<=K;k+=4){const float*p=b+k*N,*q=p+N,*r=q+N,*t=r+N;float x=a[i*K+k],y=a[i*K+k+1],z=a[i*K+k+2],w=a[i*K+k+3];
#pragma GCC ivdep
for(L j=0;j<N;j++)d[j]+=x*p[j]+y*q[j]+z*r[j]+w*t[j];}
for(;k<K;k++){float x=a[i*K+k];const float*p=b+k*N;
#pragma GCC ivdep
for(L j=0;j<N;j++)d[j]+=x*p[j];}}}
static const int m7[8]__attribute__((aligned(32),used))={-1,-1,-1,-1,-1,-1,-1};
static const float Kt[1]__attribute__((used))={256};
static void(*const TA[128])(GA)={[23]=g23,[31]=g31_31_31,[45]=g45_45_45,[50]=g50_50_50,[63]=g63_63_63,[100]=g100_100_100};
/* C is written around the cache where its rows are whole cache lines; a C that is not 32-byte aligned goes through CT */
static float CT[2304]__attribute__((aligned(64)));
NI void ng48_48_100(GA){if(!((long)c&31)){g48_48_100(a,b,c);return;}g48_48_100(a,b,CT);memcpy(c,CT,9216);}
/* the rolling tile and the packing strip of 45 cubed, generated gas; here at the end so that no other code moves */
__asm__(".altmacro\n");
__asm__(
".macro A2 BB,ZZ,RR,DD;KZ \\BB,\\ZZ;.if ok;vbroadcastss ((\\ZZ)*GD+HG*(\\ZZ/3)+g-kb/4)*4-128(%r\\RR),%ymm\\DD;.endif;.endm;.macro St63x;F 1,0,6,12,10;F 1,0,7,11,9;A2 0,2,10,9;A2 0,2,11,10;B 0,0,9,12;A2 0,2,di,15;B 0,1,4,14;F 0,2,1,13,15;F 0,2,0,8,15;F 0,2,2,8,9;F 0,2,3,13,9;U1 15,120,10,14;F 0,2,4,8,10;F 0,2,5,13,10;A2 0,0,di,15;P 0,10,15,14;A2 0,2,ax,11;U2 18,12,10,4;U1 18,120,ax,8;U2 18,12,15,5;U3 18,5,536;U2 18,8,10,6;U4 18,32,12;U3 18,6,756;F 0,2,7,13,11;B 0,0,11,9;A2 0,1,di,13;F 0,2,6,8,11;P 0,8,13,9;P 0,13,13,12;B 0,1,8,11;P 0,15,15,11;F 0,0,1,15,8;A2 0,1,10,15;A2 0,0,10,8;F 0,0,0,10,13;P 0,13,15,12;P 0,10,8,14;U2 16,14,10,2;U2 16,11,15,1;U3 16,1,32;F 0,0,2,10,13;B 0,3,6,13;P 0,8,8,11;P 0,10,15,9;B 0,3,7,15;F 0,0,3,8,10;A2 0,3,11,8;F 0,3,5,15,8;F 0,3,4,13,8;A2 0,3,ax,8;F 0,3,6,13,8;F 0,3,7,15,8;A2 0,3,10,8;U5 15,28,9;A2 0,3,di,10;F 0,3,0,13,10;F 0,3,1,15,10;F 0,3,3,15,8;U0 15,4352,10;U1 15,120,11,12;F 0,3,2,13,8;U0 15,4384,15;U1 15,120,di,11;A2 0,1,11,10;P 0,13,10,9;P 0,8,10,12;A2 0,0,11,15;P 0,10,15,14;P 0,15,15,11;F 0,0,5,15,13;A2 0,0,ax,15;A2 0,1,ax,13;F 0,0,4,10,8;P 0,9,13,9;P 0,10,13,12;B -1,2,3,8;B -1,2,4,13;P 0,12,15,14;P 0,11,15,11;U3 19,2,252;U2 19,14,15,3;U5 19,20,13;U2 19,11,10,0;U5 19,16,10;U6 19,10,12,1;U5 19,24,14;U4 19,0,11;U6 19,13,11,2;U3 19,4,504;U2 19,8,15,7;U3 19,0,0;U6 19,9,11,6;U6 19,14,11,4;U3 19,7,788;U6 19,14,12,5;U6 19,10,11,0;U3 19,3,284;U6 19,13,12,3;U6 19,9,12,7;.endm;.macro Uv q;U6 s,10,8,\\q;U6 s,10,9,%(\\q+1);.endm;FB=1;PS=64;PA=0;SQ=1;.purgem W5a;.text 1;.p2align 12;.skip 2720;\n"
"NG=16;HG=1;GD=15;SC=252;DN=5;OFA=120;OFB=4352;kb=0;.p2align 12;.skip 3392;t63x:;pushq %rbx;addq $128,%rdi;leaq SC(%rdi),%r10;leaq 2*SC(%rdi),%r11;leaq 3*SC(%rdi),%rax;vmovups 0(%rcx),%ymm8;vmovups 32(%rcx),%ymm9;i=0;.rept 4;vbroadcastss 4*i(%r8),%ymm10;Uv %(2*i);i=i+1;.endr;.p2align 5;1:;s=-1;.rept 1;St63x;s=s+1;.endr;.rept 48;St63x;s=s+1;.endr;.irp q,rdi,r10,r11,rax;addq $4*SC,%\\q;.endr;addq $4*SC,%rdx;addq $16,%r8;decq %r9;jnz 1b;popq %rbx;vzeroupper;ret;.text 0\n"
);
__asm__(".noaltmacro\n");
#define kT(n,s) ".macro k" #n " x,y,z\n" s "\n.endm\n"
#define kE "(\\y*64+\\z)*4-7680"
#define kF "\\z*32-7680"
__asm__(".text\n.altmacro\n.Li=0\n.irpc c,0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_.\n.Lk\\c=.Li\n.Li=.Li+1\n.endr\n"
kT(0,"vfmadd231ps %ymm\\x,%ymm\\y,%ymm\\z")kT(1,"vaddps %ymm\\x,%ymm\\y,%ymm\\z")kT(2,"vmulps %ymm\\x,%ymm\\y,%ymm\\z")kT(3,"vxorps %xmm\\x,%xmm\\y,%xmm\\z")kT(4,"vshufps $221,%ymm\\x,%ymm\\y,%ymm\\z")kT(5,"vshufps $136,%ymm\\x,%ymm\\y,%ymm\\z")kT(6,"vmovaps %ymm\\x,%ymm\\y")kT(7,"vsubps %ymm\\x,%ymm\\y,%ymm\\z")kT(8,"vzeroupper")kT(9,"vextractf128 $1,%ymm\\x,%xmm\\y")kT(10,"vunpcklps %ymm\\x,%ymm\\y,%ymm\\z")kT(11,"vunpckhps %ymm\\x,%ymm\\y,%ymm\\z")kT(12,"vfnmadd231ps %ymm\\x,%ymm\\y,%ymm\\z")kT(13,"vaddps %xmm\\x,%xmm\\y,%xmm\\z")kT(14,"{vex3} vaddps %ymm\\x,%ymm\\y,%ymm\\z")kT(15,"vshufps $68,%ymm\\x,%ymm\\y,%ymm\\z")kT(16,"vshufps $238,%ymm\\x,%ymm\\y,%ymm\\z")kT(17,"vshufps $177,%ymm\\x,%ymm\\y,%ymm\\z")kT(18,"vunpcklps %xmm\\x,%xmm\\y,%xmm\\z")kT(19,"{vex3} vmulps %ymm\\x,%ymm\\y,%ymm\\z")kT(20,"{vex3} vsubps %ymm\\x,%ymm\\y,%ymm\\z")kT(21,"vpermpd $216,%ymm\\x,%ymm\\y")kT(22,"vbroadcastss " kE "(%rdi),%ymm\\x")kT(23,"vmovups " kE "(%rsi),%ymm\\x")kT(24,"vbroadcastss " kE "(%r10),%ymm\\x")kT(25,"vbroadcastss " kE "(%r11),%ymm\\x")kT(26,"vmovaps " kE "(%rax),%ymm\\x")kT(27,"vmovaps %ymm\\x," kE "(%rcx)")kT(28,"vbroadcastss " kE "(%rdx),%ymm\\x")kT(29,"vmovups %ymm\\x," kE "(%rdx)")kT(30,"vbroadcastss " kE "(%rax),%ymm\\x")kT(31,"vmovaps " kE "(%rcx),%ymm\\x")kT(32,"vbroadcastss " kE "(%rcx),%ymm\\x")kT(33,"vmovaps " kE "(%rsi),%ymm\\x")kT(34,"vmovaps %ymm\\x," kE "(%r8)")kT(35,"vbroadcastss " kE "(%r8),%ymm\\x")kT(36,"vmovaps %ymm\\x," kE "(%rax)")kT(37,"vmovups " kE "(%rdi),%ymm\\x")kT(38,"vmovups " kE "(%r8),%ymm\\x")kT(39,"vmovups %ymm\\x," kE "(%rsi)")kT(40,"vbroadcastsd " kE "(%rdi),%ymm\\x")kT(41,"vbroadcastf128 " kE "(%r10),%ymm\\x")kT(42,"vmovups " kE "(%rcx),%ymm\\x")kT(43,"vmovups " kE "(%r11),%ymm\\x")kT(44,"vmovaps " kE "(%r11),%ymm\\x")kT(45,"vbroadcastf128 " kE "(%r9),%ymm\\x")kT(46,"vmovups " kE "(%r9),%ymm\\x")kT(47,"vmovntps %ymm\\x," kE "(%rdx)")kT(48,"vmovups %xmm\\x," kE "(%rdx)")kT(49,"vmovups %xmm\\x," kE "(%rcx)")kT(50,"vaddps " kE "(%rcx),%ymm\\x,%ymm\\x")kT(51,"{disp32} vbroadcastsd " kE "(%rdi),%ymm\\x")kT(52,"vmovups " kE "(%rax),%ymm\\x")kT(53,"vmovups " kE "(%r10),%ymm\\x")kT(54,"vmovups %ymm\\x," kE "(%rcx)")kT(55,"vmovups " kE "(%rsi),%xmm\\x")kT(56,"vmovapd %ymm\\x," kE "(%rax)")kT(57,"vaddps " kF "(%rcx),%ymm\\x,%ymm\\y")kT(58,"vfnmadd231ps " kF "(%rcx),%ymm\\x,%ymm\\y")kT(59,"vfnmadd231ps " kF "(%r8),%ymm\\x,%ymm\\y")kT(60,"vfmadd231ps " kF "(%r10),%ymm\\x,%ymm\\y")kT(61,"vfmadd231ps " kF "(%rdi),%ymm\\x,%ymm\\y")kT(62,"vfmadd231ps " kF "(%rcx),%ymm\\x,%ymm\\y")kT(63,"vfmadd231ps " kF "(%r11),%ymm\\x,%ymm\\y")
".macro kK o,x,y,z\nk\\o \\x,\\y,\\z\n.endm\n.macro kQ s\n.Ln=0\n.irpc c,\\s\n.if .Ln==0\n.Lo=.Lk\\c\n.elseif .Ln==1\n.Lx=.Lk\\c\n.elseif .Ln==2\n.Ly=.Lk\\c\n.if .Lo<22\nkK %.Lo,%(.Lx-.Lx/16*16),%(.Lx/16+(.Ly-.Ly/4*4)*4),%(.Ly/4)\n.Ln=3\n.endif\n.elseif .Lo<57\nkK %.Lo,%.Lx,%.Ly,%.Lk\\c\n.else\nkK %.Lo,%(.Lx-.Lx/16*16),%(.Lx/16+(.Ly-.Ly/4*4)*4),%(.Ly/4+.Lk\\c*16)\n.endif\n.Ln=(.Ln+1)&3\n.endr\n.endm\n"
".p2align 12;.skip 3392\n.type t45x,@function\nt45x:\npush %rbx\nadd $128,%rdi\nlea 180(%rdi),%r10\nkQ ZAU0\nlea 360(%rdi),%r11\nlea 540(%rdi),%rax\nkQ g8U0g9U81Q61A2ZAU11AA1QEZAU21AI1QMZAU31AQ1QU\n.p2align 6\n0:\nkQ N8UmNDUu\nmov $4,%ebx\n.p2align 5\n1:\nkQ MBTsPETsNAV0OCTsN9V80h60R30SB0iEUBTs0RR0hU0UJ0kMMETW1epNBVGMFTh1hxNAVO1vt1w.0l70D3OCTW18tOETh1f.1gx0VB1B.NCVW0_FNDVePEU10EJ0UNUEU10UV0ERMEU10E30U7OFU10VF0FBPETW1hp1exPDTh1Q.1Pt0jJ0FNUEThUFTW1fd1uZ09QNDVuN8Vm1xl1gd0vUOCTtPETtNAW0MBTtN9W80R30h60iE0SB0kM0UJUBTt0RR0hUMETX1epNBWGMFTi1vtNAWO0D3OCTX18t1w.1hx0l7OETi1f.0VB1B.NCWWNDWe1gx0_FPEU20EJ0UNUEU20ER0UVOFU2MEU20E30U70FB0VFPETXPDTi1Q.1Pt1hp1ex\n"
"add $8,%rdi\nkQ 0jJ0FNUCTiUFTX1uZ19d09Q1xl1Ad0vUNDWu\nadd $8,%r10\nadd $8,%r11\nadd $8,%rax\nkQ N8Wm\nadd $512,%rsi\ndec %ebx\n.byte 15,133;.long 1b-.-4\nkQ OCTsPETsNAV0MBTsN9V80R30h60kM0UJ0SBUBTs0RR0hUMETW0iENBVG1epMFTh1vtNAVO0D3OCTW18t1w.1hx0l7OETh1f.0VB1B.NCVWNDVe1gx0_FPEU10UN0EJUEU10ER0UVOFU1MEU10E30U70FB0VFPDThPETW1Q.1hp0FNUCTh1Pt1exUFTW19d1uZ1xl09Q0jJN8VmNDVu1Ad0vUOCTtPETtNAW0MBTtN9W80R30h60kM0UJ0SBUBTt0RR0hUMETX0iE1epNBWGMFTi1vtNAWO0D3OCTX18t1w.1hx0l7OETi1f.0VB1B.NCWWNDWe1gx0_FPEU20UN0EJUEU20ER0UVOFU2MEU20E30U70FB0VFPDTiPETX1Q.1hp0FNUCTi1Pt1exUFTX19d1uZ1xl09Q0jJN8WmNDWu1Ad0vUOCTuPETuNAX0MBTuN9X80R30h60iE0kM0UJ0SBUBTu0RR0hUMETY1epNBXGMFTj1vtNAXO0D3OCTY18t1w.1hx0l7OETj1f.0VB1B.NCXWNDXe1gx0_FPEU30EJ0UNUEU30ER0UVOFU3MEU30E30U70FB0VFPDTjPETY1Q.1hp0FNUCTj1Pt1exUFTY19d1uZ1xl09Q0jJ1AdM8U40vUN9Y0OAU4PBU40QAgCU8NDY80O70O2T1U80QFT2Uj0RNZ8U4gAU0UEU4ZFU50RI0UQ0UVT6W7T7WFZBU7Z9U61BV1lAT4VQT5VY19N1fI\n"
"add $688,%rdi\nkQ T3Ur1hQT0U0\nadd $688,%r10\nkQ 1e2\nadd $688,%r11\nadd $688,%rax\nadd $18446744073709549568,%rsi\nadd $720,%rdx\nadd $16,%r8\ndec %r9\nkQ 1FF187\n.byte 15,133;.long 0b-.-4\npop %rbx\nkQ 800\nret\n.p2align 12;.skip 1600\n.type sw45,@function\nsw45:\nadd $360,%rsi\nadd $8,%rdi\nkQ 3003H43Y83pC34H3LL3cP3tT38Y3Pc3gg3xk\nmov $11,%eax\n.p2align 5\n0:\nkQ NDSkNCScYCV8YDVOMET_0j72ix1E0MEUh0jF2ix1k8MEVO0iJ0jNMEW50jV0iRMEWo0jd2ixNCaL1EYMEU9NDaT0j70i3MEUs0iB0jFMEVZ0jN0iJMEWG0iR0jVMEWz0iZ2jxxzkFxicFYCUm1UcNCi4YCUuYDVGNDiCMEUK0j72ix1E0MEV10jF0iBMEVk0jN0iJMEWR0iR2jx1_TMEX8YDV02ip2Ut1TcNDpxYDVe1CYNCppYCVW\n"
"add $180,%rsi\nkQ MEUV0j70i3MEVC0iB0jFMEVv0jN0iJMEWc0jV2ix1kPMEXJ\nadd $4,%rdi\nadd $256,%r8\nkQ 0jd0iZ\ndec %eax\n.byte 15,133;.long 0b-.-4\nkQ sBU8NDpxNCppYCV0YDV8MEUV0i32jx1U4MEVC0iB2jx1_CMEVv0iJ2jx1ULMEWc0jV2ix1kPMEXJ0iZsAU00jdT1U8T0U0T4VQT5VYT6W7T7WFT8WqT9WyT2UjT3Ur\nret\n.p2align 12;.skip 2720\n.type sw63,@function\nsw63:\nkQ 3003H43Y83pC34H3LL3gg3xk\nmov $15,%eax\n.p2align 5\n0:\nkQ MEU0NCU00i3YCV8NDU80j7YDVOMEU.0iB0jFMEV_0jNNDiv0iJMEUFNCinYCUm0i30j7MEVE0jF0iBMEWD0iJxicFNCxY0jNxzkFYDVGNDxgYDV0MEUU0j70i3MEVT0jF0iBMEWS0iJ0jNYCUu\nvmovups 11592(%rsi),%ymm12\nkQ YCVW\nvmovups 11624(%rsi),%ymm13\n"
"kQ YDVe\nadd $252,%rsi\nkQ MEUk0i30j7MEVj0jF0iBMEWi\nadd $4,%rdi\nadd $256,%r8\ndec %eax\nkQ 0iJ0jN\n.byte 15,133;.long 0b-.-4\nkQ NCxYMEUUNDxg0j70i3MEVT0jF0iBMEWS0jN0iJYCUu\nvmovups 11592(%rsi),%ymm12\nkQ YDV0\nvmovups 11624(%rsi),%ymm13\nkQ RBU8YDVeMEUk0j70i3MEVj0iB0jFMEWi0jN0iJ\nvmovups 11876(%rsi),%ymm13\nkQ YDW8YCVW\nvmovups 11844(%rsi),%ymm12\nkQ RAU0YCW0MEUl0j70i3MEVk0jF0iBMEWj0jN0iJT3V7T1U8T4V_T2U.T5W6T0U0\nret\n.p2align 12;.skip 2176\n.type sd4,@function\nsd4:\nmov %rcx,%rax\nlea 40000(%rsi),%r8\n.p2align 4\n0:\nkQ t0U0t1Va\nadd $1600,%rsi\nadd $64,%rax\nvinsertf128 $1,-800(%rsi),%ymm0,%ymm3\n"
"vinsertf128 $1,-400(%rsi),%ymm1,%ymm4\nkQ Aq8BqOLI1Ls1u5Tmu7Tu\ncmp %r8,%rsi\njne 0b\nmov $20,%r8d\n.p2align 8\n1:\nkQ 3003H43Y83pC34H3LL3cP3tT38Y3Pc\nmov %rdi,%r9\nlea 800(%rdi),%r10\nmov %rcx,%r11\nmov $5,%eax\n.p2align 6\n2:\nkQ iAU0iBU8jCU0jDVafEU0fFVa0A30B70QB0RF0gJ0hN0wR0xVfCX80AZ0BdiAUGiBUOjCU4jDVefEU4fFVe0A30B70QB0RF0gJ0hN0wR0xVfCXC0AZ0BdiAUWiBUejCU8jDVifEU8fFVi0A30B70QB0RF0gJ0hN0wR0xVfCXG0AZ0BdiAUmiBUujCUCjDVmfEUCfFVm0A30B70QB0RF0gJ0hN0wR0xVfCXK0AZ0BdiAV0iBV8jCUGjDVqfEUGfFVq0A30B70QB0RF0gJ0hN0wR0xVfCXO0AZ0Bd\nadd $320,%r11\nadd $80,%r9\nadd $80,%r10\ndec %eax\n.byte 15,133;.long 2b-.-4\n"
"kQ A1mB1q1DpAZuBZy1lxFEtGEp1Sp9S3IDx\nvunpckhps %xmm13,%xmm12,%xmm15\nkQ mEU0mFVaA5nB5r1DpAdvBdz1lxFEtGEp1Sp9S3IDx\nvunpckhps %xmm13,%xmm12,%xmm15\nkQ mEX8mFYiA9oB9s1DpFCtGCp1Sp9S3IDxmEaG\nadd $2000,%rdi\nadd $2000,%rdx\ndec %r8d\n.byte 15,133;.long 1b-.-4\nkQ 800\nret\n.p2align 12;.skip 2816\n.type p16w,@function\np16w:\nmov %rsi,%r8\nmov %rdx,%rsi\nmov %rdi,%rdx\nlea 4032(%rcx),%rdi\nlea 7936(%rcx),%rax\nlea 384(%r8),%r9\nsub %rax,%r9\nand $448,%r9d\nadd %r9,%rax\nadd $3456,%rcx\nprefetcht0 1024(%rdx)\nprefetcht0 1536(%rdx)\nprefetcht0 2048(%rdx)\nprefetcht0 2560(%rdx)\nkQ M8U06O2MAU16w2MCU26S3MEU36_33cP3tT\n"
"mov $4,%r10d\n0:\nmov $4,%r9d\n.p2align 5\n1:\nkQ S2X0S3b0\nvmovups 32800(%r8),%ymm1\nvmovups 32768(%r8),%ymm0\nkQ 0mu0ny\nprefetcht0 512(%r8)\nkQ S3Z00We0XiS2V0a0TW0Xac4U0a1Te0nq0WWc1k0a4U0a1U8CKOS2U01XK0mmS0U814C0rWc3k8c5U8\nprefetcht0 5120(%r8)\nkQ a3UGCrS1Z815002aS0a8a5UOS2a01X414G01v1ZG15004yS4W0S0W8154139\nprefetcht0 33792(%r8)\nkQ 0Iic1k0c2U011H12004eS0Y8S4Y015K13D11512001m0Jr\nvmovups 36896(%r8),%ymm1\nvmovups 36864(%r8),%ymm0\nkQ a0Um\nprefetcht0 37888(%r8)\nkQ S2V80XaS3b80mu0nyS3X80WW0ni0mea1UuS3Z80mm0nqS2X1S3b1\nvmovups 33312(%r8),%ymm1\nvmovups 33280(%r8),%ymm0\nkQ 0mu0ny\nprefetcht0 1024(%r8)\n"
"kQ S3Z10We0XiS2V1a0VW0Xac4W0a1Ve0nq0WWc1m0a4W0a1W8CKOS2U11XK0mmS0U914C0rWc3m8c5W8\nprefetcht0 5632(%r8)\nkQ a3WGCrS1Z815002aS0a9a5WOS2a11X414G01v1ZG15004yS4W1S0W9154139\nprefetcht0 34304(%r8)\nkQ 0Iic1m0c2W011H12004eS0Y9S4Y115K13D11512001m0Jr\nvmovups 37408(%r8),%ymm1\nvmovups 37376(%r8),%ymm0\nkQ a0Wm\nprefetcht0 38400(%r8)\nkQ S2V90XaS3b90mu0nyS3X90WW0ni0mea1WuS3Z90mm0nq\nadd $1024,%r8\nadd $1024,%rax\nadd $8,%rdx\ndec %r9d\n.byte 15,133;.long 1b-.-4\nadd $4096,%r8\nadd $32,%rdx\ndec %r10d\n.byte 15,133;.long 0b-.-4\nsub $16384,%rax\nsub $32768,%r8\nsub $256,%rdx\nkQ R6U0R7U816Y1Nc1cg1tk16p1Nt1cx1t.d8U0d9U8dAW0dBW8dCY0dDY8dEa0dFa8M8U06O2MAU16w2MCU26S3MEU36_33cP3tT\n"
"mov $4,%r10d\n2:\nmov $4,%r9d\n.p2align 7\n3:\nkQ S2X0S3Z0\nvmovups 32864(%r8),%ymm1\nvmovups 32832(%r8),%ymm0\nkQ 0mm0nq\nprefetcht0 576(%r8)\nkQ S3b00We0XiS2V0a0Tm0Xac4UGa1Tu0ny0WWc1kGa4V0a1V8CKOS2U01XK0muS0U814C0rWc3kOc5UO\nprefetcht0 5184(%r8)\nkQ a5VGCrS1Z815002aS0Y8a3VOS2Y01X414G01n1ZG15004qS4W0S0W8154139\nprefetcht0 33856(%r8)\nkQ 0Iic1UGc2kG12H11004eS0a8S4a015K13D12911002u0Jz\nvmovups 36960(%r8),%ymm1\nvmovups 36928(%r8),%ymm0\nkQ a0UW\nprefetcht0 37952(%r8)\nkQ S2V80XaS3Z80mm0nqS3X80WW0ni0mea1UeS3b80mu0nyS2X1S3Z1\nvmovups 33376(%r8),%ymm1\nvmovups 33344(%r8),%ymm0\nkQ 0mm0nq\nprefetcht0 1088(%r8)\n"
"kQ S3b10We0XiS2V1a0Vm0Xac4WGa1Vu0ny0WWc1mGa4X0a1X8CKOS2U11XK0muS0U914C0rWc3mOc5WO\nprefetcht0 5696(%r8)\nkQ a5XGCrS1Z815002aS0Y9a3XOS2Y11X414G01n1ZG15004qS4W1S0W9154139\nprefetcht0 34368(%r8)\nkQ 0Iic1WGc2mG12H11004eS0a9S4a115K13D12911002u0Jz\nvmovups 37472(%r8),%ymm1\nvmovups 37440(%r8),%ymm0\nkQ a0WW\nprefetcht0 38464(%r8)\nkQ S2V90XaS3Z90mm0nqS3X90WW0ni0mea1WeS3b90mu0ny\nadd $1024,%r8\nadd $1024,%rax\nadd $8,%rdx\ndec %r9d\n.byte 15,133;.long 3b-.-4\nadd $4096,%r8\nadd $32,%rdx\ndec %r10d\n.byte 15,133;.long 2b-.-4\nsub $16384,%rax\nadd $1792,%rdx\nkQ R6UGR7UO16Y1Nc1cg1tk16p1Nt1cx1t.d8UGd9UOdAWGdBWOdCYGdDYOdEaGdFaOM7U4M3U5\n"
"add $16,%rdi\nadd $2048,%rsi\nmov $4,%r10d\nmov $6,%r9d\nkQ V0U0V1U81mm1nb1nq\nprefetcht0 1024(%rdx)\nprefetcht0 1536(%rdx)\nkQ V1UG1nfV2UO1oj1nu1oy1mX\n.byte 233,170,0,0,0,235,122,235,120,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,102,46,15,31,132,0,0,0,0,0,102,46,15,31,132,0,0,0,0,0,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144,144\n"
"4:\nkQ S0V0S1X0\n5:\nkQ S2U8Q3U0Q4TW04W0KmS4W8Q5TmQ6Te0Mq06aQ6Tu06i1ZS0My0LuS1W005eQ0U81GK13DS6U01W10rm0mXQ0UOQ3UG1WK1JS1ZD1010Jb07qS0V8Q3UWS5X8Q7Um0Nn07W0JvQ7Uu03e0NrQ3Ue03i07aQ0V0Q7V80Jz1NC10L0JvQ3VG13H1ZC1W01d902eS0V1Q2VO1IK1Y50niS1X105zS2U9Q3W0Q4VW04W0KmS4W9Q5VmQ6Ve0Mq06aQ6Vu06i1ZS0My0LuS1W105eQ0W81GK13DS6U11W10rm0mXQ0WOQ3WG1WK1JS1ZD1010Jb07qS0V9Q3WWS5X9Q7Wm0Nn07W0JvQ7Wu03e0NrQ3We03i07aQ0X0Q7X80Jz1NC10L0JvQ3XG13H1ZC1W01d902eS0V2Q2XO1IK1Y50niS1X205zS2UAQ3Y0Q4XW04W0KmS4WAQ5XmQ6Xe0Mq06aQ6Xu06i1ZS0My0LuS1W205eQ0Y81GK13DS6U21W10rm0mXQ0YOQ3YG1WK1JS1ZD1010Jb07qS0VAQ3YWS5XAQ7Ym0Nn07W0JvQ7Yu03e0NrQ3Ye03i07aQ0Z0Q7Z80Jz1NC10L0JvQ3ZG13H1ZC1W01d902eS0V3Q2ZO1IK1Y50niS1X305zS2UBQ3a0Q4ZW04W0KmS4WBQ5ZmQ6Ze0Mq06aQ6Zu06i1ZS0My0LuS1W305eQ0a81GK13DS6U31W10rm0mXQ0aOQ3aG1WK1JS1ZD1010Jb07qS0VBQ3aWS5XBQ7am0Nn07W0JvQ7au03e0NrQ3ae03i07aQ0b0Q7b80Jz1NC10L0JvQ3bG13H1ZC1W01d902eS0V4Q2bO1IK1Y50niS1X405zS2UCQ3c0Q4bW04W0KmS4WCQ5bmQ6be0Mq06aQ6bu06i1ZS0My0LuS1W405eQ0c81GK13DS6U41W10rm0mXQ0cOQ3cG1WK1JS1ZD1010Jb07qS0VCQ3cWS5XCQ7cm0Nn07W0JvQ7cu03e0NrQ3ce03i07aQ0d0Q7d80Jz1NC10L0JvQ3dG13H1ZC1W01d902eS0V5Q2dO1IK1Y50niS1X505zS2UDQ3e0Q4dW04W0KmS4WDQ5dmQ6de0Mq06aQ6du06i1ZS0My0LuS1W505eQ0e81GK13DS6U51W10rm0mXQ0eOQ3eG1WK1JS1ZD1010Jb07qS0VDQ3eWS5XDQ7em0Nn07W0JvQ7eu03e0NrQ3ee03i07aQ0f0Q7f80Jz1NC10L0JvQ3fG13H1ZC1W01d902eS0V6Q2fO1IK1Y50niS1X605zS2UEQ3g0Q4fW04W0KmS4WEQ5fmQ6fe0Mq06aQ6fu06i1ZS0My0LuS1W605eQ0g81GK13DS6U61W10rm0mXQ0gOQ3gG1WK1JS1ZD1010Jb07qS0VEQ3gWS5XEQ7gm0Nn07W0JvQ7gu03e0NrQ3ge03i07aQ0h0Q7h80Jz1NC10L0JvQ3hG13H1ZC1W01d902eS0V7Q2hO1IK1Y50niS1X705z\n"
"dec %r10d\n.byte 15,132;.long 6f-.-4\nkQ S2UFQ3i0Q4hW04W0KmS4WFQ5hmQ6he0Mq06aQ6hu06i1ZS0My0LuS1W705eQ0i81GK13DS6U71W10rm0mXQ0iOQ3iG1WK1JS1ZD1010Jb07qS0VFQ3iWS5XFQ7im0Nn07W0JvQ7iu03e0NrQ3ie03i07aQ0j0Q7j80Jz1NC10L0JvQ3jG13H1ZC1W01d902eS0VGQ2jO1IK1Y50niS1XG05z\nadd $64,%rdx\n.byte 72,129,192,0,16,0,0\n.byte 0xe9;.long 5b-.-4\n.p2align 4\n6:\nkQ S2W7Q3heQ4hWQ5hm0Km05e0Lu04WQ6hu03aQ7i0Q4i806iS5U7\nprefetcht0 2368(%rdx)\nprefetcht0 1856(%rdx)\nkQ S0UF0Jq0My1aCS1WF1NO17S1KH0qXQ4iGQ7iO0Zn1aO1KD1NG06r17GQ6iuS7XF03bQ3imS4VF03X06b0pnQ3iW0sr03f0pvQ6j0Q3ie03jdDW80pzQ3j816Gd8U0dCW01MS1ZO1JD03fd9U80svQ3jOV4UG1ZOQ2jG1JT12K1ICe1U20syV0U0dEWG0NjV2UO\n"
"vmovshdup %ymm1,%ymm3\nkQ V6U81mm1qu\nvmovsldup %ymm1,%ymm5\nkQ dBUOdFWO1Mb1oy1GXdAUG1sq1Kf1Ij\n.byte 72,129,192,0,208,255,255\nadd $832,%rdx\nadd $8,%rdi\nadd $1024,%rsi\nmov $4,%r10d\ndec %r9d\n.byte 15,133;.long 4b-.-4\nkQ 800\nret\n.p2align 12;.skip 0\n.type g23,@function\ng23:\nlea W+128(%rip),%rcx\n"
"sub $18446744073709551488,%rdi\n"
"kQ b2VJb0UbbBUE4mg38Y\n"
"sub $18446744073709551488,%rsi\n"
"kQ 5mEb9UybDVg5I24Io2ZM207\n"
"vpmaxud %ymm5,%ymm1,%ymm9\n"
"kQ NATe4Hj5HL1r29G0D1mb1W14HxnCcWbBWO5H3b2Wl4os5oMb2X62L7\n"
"vpmaxud %ymm1,%ymm9,%ymm9\n"
"kQ 2Wl\n"
"vpmaxud %ymm11,%ymm9,%ymm9\n"
"kQ 4n_5n6b3XT5ZKbCYY1n39G04ZGD1C25v\n"
"vpmaxud %ymm14,%ymm9,%ymm5\n"
"kQ bFXqb4YB4qt5qB2I3\n"
"vpmaxud %ymm0,%ymm5,%ymm5\n"
"kQ 4WJb2Zd5W7n3ca1119G0bDZG4Ilb9aLD1y\n"
"vmovdqa %ymm5,%ymm0\n"
"kQ b5Yv55F45x5I72ZJ\n"
"vpmaxud %ymm4,%ymm0,%ymm13\n"
"kQ 2n2\n"
"vpmaxud %ymm0,%ymm13,%ymm13\n"
"kQ METXnFce40z5091o39G0b3aLbBZ_RATeD1mnCci5pI4p62Ki\n"
"vpmaxud %ymm11,%ymm13,%ymm2\n"
"kQ bCaib0b350F4072J4\n"
"vpmaxud %ymm1,%ymm2,%ymm12\n"
"kQ 5nMb3ai4nI1519G0NBTlbDb35JID1y\n"
"sub $18446744073709551488,%rdx\n"
"kQ nFcm4J_b2bQ5INN9Tt4IF2r0\n"
"vpmaxud %ymm0,%ymm12,%ymm13\n"
"kQ 2qN\n"
"vpmaxud %ymm5,%ymm13,%ymm15\n"
"vmovdqa %ymm15,2304(%rcx)\n"
"kQ MCTt5G94GL1I19G0R9TuN4TWM3TWD1qR4TW2x82w4MFTu2BNJq0RBTmNBU63cPJ4F2AJNAT.RAU0nDcn0f3wfnE3tT2xt0g71TLMCTY0wJ0vFNFUMN9UEwBwERBU82hxNBVB1kqNEUTwwrEREUW2Eh0930F7MCTv1QB0FJR9UG09F2ExNAUjN9UbR9UeRAUm1ULRFUOMDTZNCUqRCUu2SxwCIF0P30Q71k8MFTwRBVG0wJ0vFwwDFwf9F2ypNFV4M9Ta2Rg1Sv1g8MATbNDUy0T20V6RDV0MCTx0FJN5VJ0DFN9VR2Bl1hlNCVYRCVewbXFRFV8wCgF2iw0f60b2NDVg1k8MFTy2yh0vJR5VO0rFRDVmMCTcwvbF1w_N5VoR5Vu0570D3METdR9VWN9Vv29l1h8MCTz05JN5W10DF29tNBWGR9W0N9W9R9WGwvzF2hpRBWO0b3wB2G1i8MCT_0f709JNEWWREWeN9WO2Bl05F1ztNAWdR5W81R.MDTe0P30U7wbvF2Ql1h8M5T.2Qj1xlNFW_0UH0PDMETfRAWmN5Wt2lh0b7R5X0RFX8R9WWM9U01gq2VA0LINFXENCWlRCWu0SE0i3MCTgEoMNBXL0F7MEU12Bh1QBRFXO2htN9X60fF0930lJ1TzN5XbR5XmRBXWMEThNBXi2ht0b7RBXu1jmNDXTMAU22hA0j30jE0bIRDXeNDY3EoNR9XGMETiN9Xy2jh1ABR9Y8MCU3NFXq0l30f72Dx0FFNBYQRDYGNAYJ1Ur09JRFY0MFU42xpM5TjN9YB0P10Q5RAYWRBYe2RvNBYn0wJ0vFNAYgR9YO1SNMFTkN9YYR9Ym2xt0v30w7RBZ01ku1j.MCU50AJ09FN9YvRAYu2BxMCTlNDZ8NAZV1UL2DxN2Z1RDZOR2ZG093027MCU62Dl09F02JMDU71_B1RvNBZG0RFRBZWR9Z8MFTmRAZm0x3N5ZO0r72wp1iy2QhNCZsN9ZdR5ZeRCa80LJM5Tn2Sr1zBMDU8NFZlRFa00VJ0V50P1N5Z_2Sl0PFNDa61gh1hoNAaTR5aGR9ZuR7cGMBU9RAamM9To0T60zI0rENEaDRDaO2__MDUB0L22UMN9aLEbi1FNNCaaM2Tp0g4REaWMFUA0f0RCau0wJ2iu2yB0vFNAaqEIL1_oMETqNBax2h.1FBRBbG0g7NCbINFaiRFb0R9ae0l30QJ0VFRAb8NAbB2R.N9b3R9bO1VrR6c8MFTrM5UC2yx0QH0w71k8RAbW0v3NBbfRBc0RCbe0PD2SzMCTsNAbY\n"
"lea 2248(%rcx),%r8\nkQ R8cORAbu1VN\nmov $7,%eax\nkQ MDUD0QJN9bQT4T.0930A72Bp0PF2RtT0TWT3Tt1TLT5U6T1TeR9bm1i8T2Tl\nadd $1840,%rdi\nadd $1840,%rdx\n.p2align 6\n0:\nkQ MDTeVAcGZ3U0VCc8ZFU2Z9U1K337fIVEcOKZ67lZKZBVBWm79F7lU7FR7fNV9We0zAVCWW0D30T6MAT.0QI0wM0AFVAWuMDUM0DRMCU00zY0TUMDTf0j2VFX8V9X00zB0T60iEVDXG0yNMBUN0xZ0RU0SI0hQVBXWVCXOMFTgM9UO0F70.A0V3MFU10VF0.M09V0FJVFXe0vYMBU2VAXm0PRMDThMCTWV9Xu0z30TAMEUP0xF0RM0j60kU0hI0_RVBTmMDTX0UYV9TWVATe1P.vi.E0_31Q.vi3F0_7vi7F1RpMDTu0EBMCTt1P.vi.E0_F1Q.vi3F1RtoCU80SNMDUFMCUE0_J1P.vi.E0_RvS2F1Qx0fV1RhvS6F0fYMDTiVBY80z6VCY0VFYG0D3M9U30vI09F0zBMEUQ0ER0vN0_UMDTjVCYe0_ZVAYW0j6V9YO0DB0T2MEURMBU40RE0hIVFYm0BN0UQM9Tk0kU0EZVAYuVBZ00f6MDU50v30vAV9Z80zF0jIMCTlMEUS0_R0zM0kU0_YVAUOVBZOMDU6VFZG0S20y70yAMCTY0zJ0TEMEUT0_Y0UQ0zMMDTZVBUW0_VV9UGviNF1P.0_31Q.viRFoCUu1Rt0SBMDTwMCTv0_7viNF1P.0_FviRF1Q.0_J1RxvyVF0lNMEUGMDUH1QhvENF1P.vUQF0fU0yRVFZevEVF1Rl0yYV9ZWMBTm0R20x7VCZmMDU70TE0BBMBUV0zJ0DNVAaWMEUUMDTn0_V0UQ0EZVEa0VCZu0D3V9a80j70TAMFU80FF0lJ0VMMDToMFUW0BR0RY0hVVBaGVEaO0j70z20jAMDU9MCTa0zEV9V00jJ0jMMDTb0lY0.QVAV80lV1P.vilF0_3vipFVBVG1Q.1RtoCVe0_70SBMCTxMDTy1P.vilF0_F1Q.vipF0_JMFUJ1RtvitFMCUI0UNvilF1vt0URvipF1xl1w.visF0_V0wYV9amVAaeMETp0k20U6MDUA0jE0TIVBau0_A0zMMEUX0kQ0UUVAbG0_YVBb8M9TqVFb00v30v6MCUB0yF0yI0fAVDbOM9UY0iM0vR0vUMFTr0fY0V3VAbW0l6VCbeM9UC0FBVFbu0PF0fIMBUZ0BZ09NMCTc0hU0RRVBc0MEUDMDTs0zAV9bm0T20z7MAUa0UE0_JMDTd0_M0wV0QQV9Vmvi7G1P.0wYVBW0VAVu0_3T0TWviBG1Q.0_7vyFG1Rx0lBMCTzT1TeMDT_1P.vi7G0_F1Q.viBG0_JT4T.oCWOT3Tt1Rt0SNMDUL1P.MCUKvi7G0_RT6UE1Q.1RtviBG0_VT7UM\n"
"add $18446744073709551340,%rdi\nkQ T5U6oCWO0SZT8UTT2Tl\nadd $18446744073709551340,%rdx\nadd $18446744073709551604,%r8\ndec %eax\n.byte 15,133;.long 0b-.-4\nvpcmpeqd %ymm6,%ymm6,%ymm6;vpsrld $1,%ymm6,%ymm6;vpand 1528(%rsi),%ymm6,%ymm0;vpand 1560(%rsi),%ymm6,%ymm1;vpand 1588(%rsi),%ymm6,%ymm2;vpand 2304(%rcx),%ymm6,%ymm5;vpmaxud %ymm0,%ymm1,%ymm0;vbroadcastss Kt(%rip),%ymm7\nvpand 2080(%rcx),%ymm6,%ymm3;vpmaxud %ymm2,%ymm0,%ymm0;vpand 2112(%rcx),%ymm6,%ymm1;vpand 2144(%rcx),%ymm6,%ymm4;vmulps %ymm0,%ymm0,%ymm0;vpmaxud %ymm1,%ymm4,%ymm4;vpand 2176(%rcx),%ymm6,%ymm8\nvpmaxud %ymm3,%ymm0,%ymm0;vpand 2208(%rcx),%ymm6,%ymm9;vpmaxud %ymm5,%ymm8,%ymm1;vpand 2228(%rcx),%ymm6,%ymm10;vpmaxud %ymm4,%ymm0,%ymm0;vpmaxud %ymm10,%ymm9,%ymm9;vmulps %ymm7,%ymm0,%ymm2;vpmaxud %ymm9,%ymm1,%ymm1\nvpermilps $177,%ymm1,%ymm3;vcmpps $21,%ymm2,%ymm1,%ymm1;vmulps %ymm7,%ymm3,%ymm3;vcmpps $21,%ymm3,%ymm0,%ymm0;vorps %ymm0,%ymm1,%ymm0;vmovmskps %ymm0,%eax;vzeroupper;test %eax,%eax\n.byte 15,133;.long 7f-.-4\nret\n7:\nsub $36,%rdi;sub $128,%rsi;sub $36,%rdx;mov $23,%ecx;mov %ecx,%r8d;mov %ecx,%r9d;jmp kg\n.p2align 12;.skip 2048\n.type s6,@function\ns6:\nsub $18446744073709551488,%rsi\nsub $18446744073709551488,%rdi\nsub $18446744073709551488,%r8\nkQ 3003H43Y83pC34H3LL3cP3tT\nmov $8,%eax\n.p2align 6\n0:\nkQ N8TWN9TeY8TWY9TeMATW0e22fg1g8MBUI0uE2vk1RLN8ZmxenEN9ZuxvrEY8VWY9VeMATe0e62fg1g8MBUQ0uI2vk1RLN8g0N9g8Y8XWY9XeMATm0e22fg1g8MBUY0uE2vk1RLN8mGN9mOY8ZWY9ZeMATu0e62fg1g8MBUg0uI2vk1RL\nadd $200,%rsi\nadd $4,%rdi\nadd $64,%r8\ndec %eax\n"
".byte 15,133;.long 0b-.-4\nmov $4,%eax\n.p2align 5\n1:\nkQ N8mGN9mOY8ZWY9ZeMATu0e22fg1g8MBUg0uE2vk1RLN8pOxenHN9pWxvrHY8aWY9aeMATy0e62fg1g8MBUk0uI2vk1RLN8sWN9seY8bWY9beMAU00e22fg1g8MBUo0uE2vk1RLN8veN9vmY8cWY9ceMAU40e62fg1g8MBUs0uI2vk1RL\nadd $200,%rsi\nadd $4,%rdi\nadd $64,%r8\ndec %eax\n.byte 15,133;.long 1b-.-4\nkQ N8veN9vmY8cWY9ceMAU40e22fg1g8MBUs0uE2vk1RLN8wQN9wYY8cmY9cuMAU50e62fg1g8MBUt0uI2vk1RL110T0U0T2U81qCT3UoT5UwR6U0R7U8\nret\n.p2align 12;.skip 1920\n.type t42_31_31,@function\nt42_31_31:\npush %r14\nsub $18446744073709551488,%rdx\npush %r13\nmov $7,%r14d\npush %r12\nmov %rcx,%r13\npush %rbp\n"
"lea 128(%rsi),%r12\npush %rbx\nmov %r8,%rbp\nlea 128(%rdi),%rbx\n.p2align 6\n0:\nmov %rbx,%rdi\nmov %r12,%rsi\nmov %r13,%rcx\nmov %rbp,%r8\nlea 124(%rdi),%r10\nlea 248(%rdi),%r11\nlea 372(%rdi),%rax\nmov $256,%r9d\nkQ V2U0V3U8Z1U01nOPFTmZ0U11mK1Xi\njmp 1f\n1:\nkQ 1WGZ9U3Z7U21I21dm1tW1JgU9TmM2TeX7TeO3TmMETm0Ng0tZX1U8XDTW0pL0P30Ul0dRX9U00Vp0JJX3UO1I_M7TWXEUG1dt0zl1Iq1tyO2TW1YV0VROFTe1Vs1n.0NJ1oSX2TmXDTu0tNP7Tu0dm0NZUFTu0o30VhOFTu0VNM7Tu0NR0diP7TW0oJPFTe1VA1dt1tS0IpUDTe1TAU9TW1fx0Y31Hx1JAODTn\nadd %r9,%rsi\nkQ 1nF0YhX1U0\njmp 2f\n2:\nkQ 0tWP3TnXFTWX9Te0TM0JYXEU80ppM2Tn0IQ0olU7Tn0zJ0NgX2UOXDUGM9Tf0t31HUM3TX1J.0tl1ZyO7TX1fd1dC0VQOFTf1nd1NV0NI1lVXFTm0pLX3TuU7TvP9Tv0vp0JY0t30teM9Tv0JQ0vlO7Tv0tJ0tKP3TXP9Tf1HU1J.0tpU7Tf1f.1dx1Za0vZO3To1NSU1TX1Xy1HdUDTo0lh0N2METgM1ToP2To\n"
"add %r9,%rsi\nkQ X9TWXFTe0Hk0nRM1TY0pN0JIX7U00zh0T20Io0oZ\njmp 3f\n3:\nkQ XDU8XFUGX3UO1dB1nd0Ik1Ud1n80IQO1TYOETg1dd1nB0II1n8X9TuX1Tm1Ux0YNUETwP2Tw0Im0IY0X30UgM2TwOETw0Ii0IQ0XJP1TgP2TY0UM1ox1nb0Uo1HxU9Tg1o4U2TY1oC1NU0XZ1Px\nadd %r9,%rsi\nkQ 1otX9TeX1TW\njmp 4f\n4:\nkQ 0N30ZhPDTpMFTpO2TpXEUG0VQ0nl0IG0IMM3TZ0HpU7TpX2UO0N00Ng1Z7XFU00TYMDTh1zVX9U80nj1T6ODTh1ZSO3TZ0NO1ZV1Z41TE1zt0nKX3TmX1Tu0NJUDTxP7Tx0tm0NW0Hh0J3ODTxM7Tx0JJ0NO0ti0HNP3ThP7TZ1d71pt0HpUDTZU1Th1n.1jx1JE1dS0_31H_1I7\nadd %r9,%rsi\nkQ X9TeXEUG0tW0nhXDTWX2U8M7TqO3Tq0Nl0NQP1Tq0JJ0JM\njmp 5f\n5:\nkQ 0Hp0HYU3TqMFTa1lV0JgX1U0M9Ti0J3X3UO1Hs0Nl1IU1pt0NRO9TaOFTi1oV1n.1ft1Jc0NMX9TmX7Tu0zJPDTy0To0NZUFTy0V20thMDTy0NR0TkOFTy0tNP7TiPDTa0VI1jd1Ny0vp1J.1dqU7TiU9Ta1N41dS\n"
"add %r9,%rsi\nkQ X2TW1fx1Jc0VZX3Te0NgO9TrM7TrXFUG\njmp 6f\n6:\nkQ 0X30tO0II0JM0diPDTrXEU80JZ0IpU1Tr0neM9Tb1vV0X0XDUOM2TjX1U01IC0ti1YV1PF0pPO9TjO2Tb1HU1oF0pHX3TmX7Tu1IB1fd0IMP2Tz0om0oXU9Tz0Ng0J2O9TzM2Tz0oi0JI0NMP9Tb0oPP2Tj1vF1IS0pn1YB1Pd0IYU9TbU2Tj1IS1Y71vF\nadd %r9,%rsi\nkQ X2TWXFTePETs1Pd\njmp 7f\n7:\nkQ 0HgXDU8M9Ts0_Z0p1O1Ts0Yp0vRXEUG0XG0IkU9Ts0nN0I20vhM3TcXFU0M1Tk1nB1ZV0di1H7O2TkX9UO1JE0JOO7Tc1d71oF0nG1NE1I7X2TmX7Tu0JKU1T_P3T_0X00nf0pX0ZmM1T_O3T_0pL0ZG0Xi0nPP1TcP7Tk1NF1XB1tV0on1H6U2Tc1IU1YBUETkU9Tt1Ut0NhM7Td\nadd %r9,%rsi\nkQ XDTW1_x0Y3X2UG0nWP3TtMETtX1Te0UlOFTt0nN0VJ\njmp 8f\n8:\nkQ 0P30Jp0XR1du0Hg0JWM3TlXDUO1N7XFU01pd0UkXEU8O7Td1Zd1dCTBTWPBTl0HQT6TeO1Tl1ndP6Td1X71NV0NK1MV1x71cO0MmTCUUU6Td1M71ht0NZUBTl1xV1hp1cq0N3T8Uc0JI01hT4T.T5U7T0UzTAV5\n"
"add $496,%rbx\nadd $496,%rdx\nadd $16,%rbp\ndec %r14\n.byte 15,133;.long 0b-.-4\nkQ 800\npop %rbx\npop %rbp\npop %r12\npop %r13\npop %r14\nret\n.p2align 12;.skip 3072\n.type g15_15_15,@function\ng15_15_15:\npush %rbx\nmov %rdx,%r8\nmov %rdi,%rbx\nsub $18446744073709551488,%rsi\nmov $128,%ecx\n0:\nlea (%rbx,%rcx,1),%rdi\nlea (%r8,%rcx,1),%rdx\nlea 256(%rdi),%r10\nlea 256(%rsi),%r9\nlea 512(%rsi),%r11\nlea 768(%rsi),%rax\nkQ N0TWM1T_M2TWM3Tl23GN5Td22O2IT2HX21a2JfNBTlMCUS25tNETsMFTm20BM1TX0nQ0lhM3T.MCUD20325p0pc0ZZM5UE0r20XV0.I0bpN3T_M1TYMFUT0nOM5To0.ANBU50ltMFTn0pJMEUU0_s0.gMFUF0nU0.oM1U00na0nYN1UK0p30ZBNBUDMFTZ0.QMEUV0nV0rIk3TZMFU10_A0Le0nZ0Xt0.cM5Ta0rSNEUSMFTp0bRM5UG0lJ0Lm0r2M1U30phM5U20rWMBUH0po0bdOFTW0h3M5Tb0ptkBTo0lB0nYM3UI0rUMFTq0.gkETh0bRM5Tc0lJkFTw0po0XdO1TX0XB0Z30nsM3Tr0pJkEU10rR0ZhM1U4MBTs0XZM3UJ0Zp0p3O3TY0nd0bVk1UG0pB0ZtO5TZ0LqkFU90rBM3U50JW0pdMEUK0ng0XpM5TeM3Td0JSM1Tt0_30pR0xJkEUO0bRk3UV0rSOBTa0psMFU60ld0pZ0hBM5UL0neOFTbhBTk0rm0.s0b3M3Tuh5Td0JH0XJM1UM0rBMETf0noMFU70_U0rd0bR0pgMETvh3Ts0.Y0H1MFTg0ZJ0pRhBTz0.UM1U80_g0nYM5UN0r00roMFTwOETch5UC0ZB0_sMEThhBU50na0_Q0rhM1U9M3Tx0.I0nc0bVOFTd0.AMEUO0HX0rth1UK0JGMFTi0nR0_20bphBUR0.UMEUA0_YO5Te0rs0XdMFUP0.o0L80pgqETZO5TfM3Tj0n3MBUB0ZR0hdqFTg0pV0xZM1UQ0npM3Ty0ph0ZJMBTk0rt0bBq3TvMFUCq5To0rd0pUT9T_0pZM9Tz0X30JgT8U50LIOFTg0rQM1URTATs0rBT4Tl0nmTCUKT2UST6TWT7Td0H1T0UD0ptTDUZ\n"
"add $300,%rcx\ncmp $1028,%rcx\n.byte 15,133;.long 0b-.-4\nkQ 800\npop %rbx\nret\n.p2align 12;.skip 512\n.type p52_13_13,@function\np52_13_13:\nsub $18446744073709551488,%rdi\nsub $18446744073709551488,%rsi\nsub $18446744073709551488,%rdx\nlea 52(%rdi),%r10\nlea 104(%rdi),%r11\nlea 156(%rdi),%rax\nlea 208(%rdi),%r8\nmov $256,%r9d\nkQ MATWN0TbP3TWN2TWU1TW2XK23W21aO4TW2Ws2YkNATo2aO24SZ4TW2Zu2a4MCTXNFTjO2TX0yl0oR0isUCTXZ3TX0YUP2TX0ic0yNNCTw0ox0p724yN4T.0Z_O0TY00T0YYM2TYPATYU3TY00RZ0TY0Ax02l00z02rO2TZ03b0aYZATZ03NM3TZ007N0U7N4UC03i02O02TU2TZPCTZ00x04Z0a_02K0W6MCTa02bNAUP03rN0UKU3Ta0isP2Ta0ZcO4Ta0YY03KN3UX02uZ2Ta02400lMCTb0Y_0aU04OO4Tb0qOZ0Tb0m4NAUc0W_O0TcP2Tb0ou03l0YYU2Tb0oKN3Uk0aUP4Tc0is0YcN2Up0aW0mOMATc0quUCTc03NP4Td0Ys02d0ZkNCV0NAUx0WSZ0Tc0WyZ2Td0aw0m4M3TeU0Td0WM02.0Y6M2Td0Yk04Z02tO2TdN4VD0YQ02VPATe0aY00dN0V80Ww03rOCTe00R03iZ2TeU3Te02z04V024N2VQ03KO0TfMATf0WS0Ys03bN3VL0mO0ZkZCTf02.037U4TfOCTg0qK0aaP4Tf0aW0quU2TgN3VdZ4TgPATgN0VY00R0qy04402K03VM4Tg0qq04i0WwM0ThO4Th0oa0ZYNAVq0Ws0aUN3VlU2ThPCTh0Yc0qO0miZ0Th0iY0W_PATiO4Ti03xNCVy0m404R0oKN2W10YYT8T.0AxM3Ti0ZqZATiTETw0Y_0A7U0Ti03l00N0WaT5U7T9UCTDTbTBTWT1UKTFUP0aST6TjT7To800\n"
"ret\n.p2align 12;.skip 1856\n.type p42_13_13,@function\np42_13_13:\nsub $18446744073709551488,%rdi\nsub $18446744073709551488,%rsi\nsub $18446744073709551488,%rdx\nlea 52(%rdi),%r10\nlea 104(%rdi),%r11\nlea 156(%rdi),%rax\nmov $256,%r9d\nkQ N0TbN2TWM1TW21KO4TW2XC2aSP6TW24aU8TW2ce26iM1TX22o20wNDTjNFTo0nN0HFP6TXU2TX0Mh0sl0IpN8T.O4TX0qdM1TY01M0ox0KVO0TY00cN4TwU2TYP6TY00T06k06f01DNDU702wMFTZ02nU8TZN1UCO0TZ0VF0nN0Ga0GVM0Ta01wNFUP0OpO4TaP6TZ0Mi0MhN2UK0WCN8UXU6Ta0mNP0Ta0ml0WePDTb0sx0aS0qdM4TbN0Uc0cmUFTb0Gl0DgPDTc0mx0FoO1Tb01U01aM2Tc04E04KN4Uk02DU0TcM6Td0KhN1Up0HlOFTc0IKN2Ux0cC00nN8V00nd0qVPDTd0Gu0Ih0DkNFVD06MU1TdN4V80XmO0Td0WSP6Te00cODTe0KV0zd01wU1TeM0Te01nMDTf06fO2Tf00DN8VL0nx0sl0mNN0VQ0DEM6Tg0GN02a02UP4Tf04i04gU1Tf01oO2TgP8TgNDVd01uU1Tg0Id0MNNFVY0sF0uh0OlN8Vl0oVM2Th0npU4Th0HxNDVy02EO6ThN0Vq02K06a06UP1Th01iM2Ti01gN1W104o04uPFTi0nl0VhO6Ti0MV0MaU8TiTATw01wTEUCTBT.0OpT9To0IFTCU7T7Tj0IKT5TbT3TW800\n"
"ret\n.p2align 12;.skip 456\n.globl challenge_gemm\n.type challenge_gemm,@function\nchallenge_gemm:\ncmp $7,%r8d\njne cg2\ncmp $7,%r9d\njne cg2\n{vex3} {disp32} vmovups 56(%rsi),%ymm6\n{disp32} vmovups 84(%rsi),%ymm2\ncmp $7,%ecx\njne cg2\n{disp32} vmovups 112(%rsi),%ymm3\nkQ pFU2\nvmovups m7(%rip),%ymm1\nkQ pDU9\n{vex3} vmovups 140(%rsi),%ymm0\nvpblendd $85,%ymm6,%ymm2,%ymm8\nkQ eAUGe7UI\nvpblendd $85,%ymm2,%ymm6,%ymm2\n{disp32} vbroadcastss 52(%rdi),%ymm4\nkQ MCUK\n{vex3} vshufps $177,%ymm2,%ymm2,%ymm11\nkQ 2ec\nvmaskmovps 168(%rsi),%ymm1,%ymm2\nkQ p5U42Ox02d2wQMCU62.62Rh2u.0au\nvpblendw $204,%ymm0,%ymm3,%ymm4\nvpblendw $51,%ymm0,%ymm3,%ymm13\n"
"vpermilps $177,%ymm13,%ymm3\n{vex3} vmovups 28(%rsi),%ymm13\nkQ 0iy0J505zN0U0e5UB0JfeCU00qb05ve5UP0pP\nvpblendw $51,%ymm13,%ymm0,%ymm7\nvblendps $170,%ymm13,%ymm0,%ymm0\nkQ eDUd\nvpermilps $177,%ymm7,%ymm7\nkQ 00.0y5pCU70yf00xeCUE0Ca0yPeCUkHH41V4HggeFUW\n{vex3} vpshufd $177,%ymm6,%ymm6\nkQ 1gxEMQT1U0JKf2rK2C5e9UN2ym\n{vex3} vmovups %ymm14,28(%rdx)\nkQ 2qx0Og\n{disp32} vmovups %ymm6,56(%rdx)\nkQ 2DHe6UL0vMe9Ui2p.0O60Ro2JFe9UUeDUb0R_0Ow06e0DIp9US0RF0dLM8UmeDUge6UZ0Np0D4\n{disp32} vbroadcastss 108(%rdi),%ymm13\nkQ 0dD\nvpshufd $177,%ymm12,%ymm11\nkQ 0je0Gw0vz\n.byte 15,31,0\nkQ M9UYMDUf0fuHLn1ic06GH.V0e4EnY\n"
"{disp32} vmovdqu %ymm9,84(%rdx)\n{vex3} vshufps $177,%ymm3,%ymm3,%ymm12\nkQ 1_T0IJ\n{vex3} {disp32} vmovups %ymm7,112(%rdx)\nkQ 1C1\nvmovdqu %ymm0,140(%rdx)\nkQ 9u3\n.byte 102,144\nkQ m8Ug\nvpalignr $12,%xmm8,%xmm15,%xmm11\nkQ mBUj\nret\n.p2align 12;.skip 64\n.type t48,@function\nt48:\nmov %rcx,-8(%rsp)\nsub $18446744073709551488,%rdi\nsub $18446744073709551488,%rsi\nkQ g8U0g9U8ZCU01C21SIZCU11C61SMZCU21CA1SQZCU31CE1SU\n.p2align 6\n0:\nkQ 3Pc3gg3..\nlea 400(%rdi),%r10\nlea 800(%rdi),%r11\nlea 1200(%rdi),%rcx\nmov $3,%eax\n.p2align 8\n1:\nkQ N8ZeNBfW1Vc0QUPETmWDTmOATmNCfeM9Tm0SI0R20h60iMN9Te0iR0hBNAZW0RF0SVMCTeNBTW1yw1SoMDTW1j_1Ds0DJ0l3OETWOFTe1.o1ks0D7NClWNDle1V_1Ew0_NPETu0iB0jRWFTu0zV0yFMETuOFTu0jJ0i30zN0y7PDTWPCTe1j_1yw0lB1Ds1SwWCTWWFTe1ig1.k0jR0wE1Vc1CgN8aONBgG0QUPETnM9TnWDTnNCgOOATn0R20SI0iM0h60hB0iRN9UONAaG0RF0SVMCTfMDTXNBUG1j_1yw0l3OETX1So1DsOFTf0DJ1ks1.o0D7NCmGNDmO1Ew1V_0_NPETv0iB0jRWFTv0yF0zVOFTvMETv0jJ0i30y70zNPDTXPCTf1yw1j_0lB1SwWCTXWFTf1.k1ig1Ds0jR0wE1CgN8b8NBh01Vc0QUPEToWDToOAToNCh8M9To0SI0R20h60iMN9V80iR0hBNAb00RF0SVMCTgNBV01yw1SoMDTY1j_1Ds0DJ0l3OETYOFTg1.o1ks0D7NCn0NDn81V_1Ew0_NPETw0iB0jRWFTw0zV0yFMETwOFTw0jJ0i30zN0y7PDTYPCTg1j_1yw0lB1Ds1SwWCTYWFTg1ig1.k0jR0wE1Vc1CgN8buNBhm0QUPETpM9TpWDTpNChuOATp0R20SI0iM0h60hB0iRN9VuNAbm0RF0SVMCThMDTZNBVm1j_1yw0l3OETZ1So1DsOFTh0DJ1ks1.o0D7NCnmNDnu1Ew1V_0_NPETx0iB0jRWFTx0yF0zVOFTxMETx0jJ0i30y70zNPDTZPCTh1yw1j_0lB1SwWCTZWFTh1.k1ig1Ds0jR0wE1CgN8ceNBiW1Vc0QUPETqWDTqOATqNCieM9Tq0SI0R20h60iMN9We0iR0hBNAcW0RF0SVMCTiNBWW1yw1SoMDTa1j_1Ds0DJ0l3OETaOFTi1.o1ks0D7NCoWNDoe1V_1Ew0_NPETy0iB0jRWFTy0zV0yFMETyOFTy0jJ0i30zN0y7PDTaPCTi1j_1yw0lB1Ds1SwWCTaWFTi1ig1.k0jR0wE1Vc1CgN8dONBjG0QUPETrM9TrWDTrNCjOOATr0R20SI0iM0h60hB0iRN9XONAdG0RF0SVMCTjMDTbNBXG1j_1yw0l3OETb1So1DsOFTj0DJ1ks1.o0D7NCpGNDpO1Ew1V_0_NPETz0iB0jRWFTz0yF0zVOFTzMETz0jJ0i30y70zNPDTbPCTj1yw1j_0lB1SwWCTbWFTj1.k1ig1Ds0jR0wE1CgN8e8NBk01Vc0QUPETsWDTsOATsNCk8M9Ts0SI0R20h60iMN9Y80iR0hBNAe00RF0SVMCTkNBY01yw1SoMDTc1j_1Ds0DJ0l3OETcOFTk1.o1ks0D7NCq0NDq81V_1Ew0_NPET_0iB0jRWFT_0zV0yFMET_OFT_0jJ0i30zN0y7PDTcPCTk1j_1yw0lB1Ds1SwWCTcWFTk1ig1.k0jR0wE1Vc1CgN8euNBkm0QUPETtM9TtWDTtNCkuOATt0R20SI0iM0h60hB0iRN9YuNAem0RF0SVMCTlMDTdNBYm1j_1yw0l3OETd1So1DsOFTl0DJ1ks1.o0D7NCqmNDqu1Ew1V_0_NPET.0iB0jRWFT.0yF0zVOFT.MET.0jJ0i30y70zNPDTdPCTl1yw1j_0lB1SwWCTdWFTl1.k1ig1Ds0jR0wE1Cg\n"
"sub $18446744073709551488,%rdi\nsub $18446744073709551488,%r10\nsub $18446744073709551488,%r11\nsub $18446744073709551488,%rcx\nadd $6144,%rsi\ndec %eax\n.byte 15,133;.long 1b-.-4\nkQ M8TYMCTXWDTYNBV01Vw0gVOETYNFV80B20FIN9TePATY0hA0RF0h70lNNBTWN8UO1yw1So0lQ0VVMDTWNAUG1j_1Ds0DJ0l3OFTXOETW1ks1.o0D7NCVmNDVu1V_1Ew0_NPETZ0iBWFTZ0yF0jR0zVOFTZMETZ0i3l0U00jJ0y7PCTX0zNPDTW1j_1ywl5Uu0lBWFTX1.k1SwWCTW1igl1Uml4U81Ds0wE1Vc1Cg0QUl7WOl3WGl2VW\nadd $1216,%rdi\nkQ 0jRl6Ve\nsub $18432,%rsi\nadd $768,%rdx\nadd $16,%r8\nmov -8(%rsp),%rcx\nkQ g8U0g9U8ZCU01C21SIZCU11C61SMZCU21CA1SQZCU31CE1SU\ndec %r9\n.byte 15,133;.long 0b-.-4\n"
"kQ 800\nret\n.p2align 12;.skip 64\n.type t128,@function\nt128:\nmov %rcx,-8(%rsp)\nsub $18446744073709551488,%rdi\nsub $18446744073709551488,%rsi\n.p2align 7\n0:\nkQ bBU0bFTW\nlea 512(%rdi),%r10\nkQ rAU0rETW\nvmulps -96(%r10),%ymm14,%ymm9\nkQ yQ6F\nlea 1536(%rdi),%rcx\nkQ gATW\nvmulps -96(%rdi),%ymm15,%ymm8\nkQ zB6F\nlea 1024(%rdi),%r11\nkQ hFTW\nvmulps -96(%rcx),%ymm10,%ymm11\nvmulps -96(%r11),%ymm15,%ymm10\nkQ hEU0gDU0_z6F.k6FrDUWyTMFhDV0hEUW.kMFbEUWgCUWzEMF_yMFgCV0bEV0rFV0.jcFzEcFyVcFB9wA9__ycF1ltBh_Aho1yxGU.FUp1yt9D3DSt\nvmovups %xmm13,(%r8)\nmov -8(%rsp),%rcx\nkQ g0U0g4U86G06K16W06a16m06q13Pc3gg\n"
"lea 512(%rdi),%r10\nlea 1024(%rdi),%r11\nlea 1536(%rdi),%rcx\nmov $4,%eax\n1:\nkQ N8VeNBXW0QUOATmM9TmWDTmPETmNFXe0R20VI0h60lMNAVW0hB0lRN9Te0VV0RFMDTW1j_MCTeNBTW1yw0l3OETW1So1DsOFTe0DJ1ks1.o0D7NCZWNDZe1Ew1V_0_NWFTuPETu0iB0jR0yF0zVMETu0jJ0i3OFTu0zN0y7PCTePDTW1yw1j_0lB1SwWFTeWCTW1Ds1ig1.k0jR0wE1Cg1VcN8VuNBXm0QUPETnWDTnM9TnNCXu0R20SIOATn0iM0h6N9Tu0hB0iRNAVm0RF0SVMCTfMDTXNBTm1j_1yw0l3OETX1So1DsOFTf0DJ1ks1.o0D7NCZmNDZu1Ew1V_0_NPETvWFTv0iB0jR0yF0zVOFTvMETv0i30jJ0y70zNPCTfPDTX1yw1j_0lB1Sw1DsWFTfWCTX1ig1.k0jR0wE1Cg1VcN8W8NBY00QUOAToM9ToWDToPEToNFY80R20VI0h60lMNAW00hB0lRN9U80VV0RFMDTY1j_MCTgNBU01yw0l3OETY1So1DsOFTg0DJ1ks1.o0D7NCa0NDa81Ew1V_0_NWFTwPETw0iB0jR0yF0zVMETw0jJ0i3OFTw0zN0y7PCTgPDTY1yw1j_0lB1SwWFTgWCTY1Ds1ig1.k0jR0wE1Cg1VcN8WONBYG0QUPETpWDTpM9TpNCYO0R20SIOATp0iM0h6N9UO0hB0iRNAWG0RF0SVMCThMDTZNBUG1j_1yw0l3OETZ1So1DsOFTh0DJ1ks1.o0D7NCaGNDaO1Ew1V_0_NPETxWFTx0iB0jR0yF0zVOFTxMETx0i30jJ0y70zNPCThPDTZ1yw1j_0lB1Sw1DsWFThWCTZ1ig1.k0jR0wE1Cg1VcN8WeNBYW0QUOATqM9TqWDTqPETqNFYe0R20VI0h60lMNAWW0hB0lRN9Ue0VV0RFMDTa1j_MCTiNBUW1yw0l3OETa1So1DsOFTi0DJ1ks1.o0D7NCaWNDae1Ew1V_0_NWFTyPETy0iB0jR0yF0zVMETy0jJ0i3OFTy0zN0y7PCTiPDTa1yw1j_0lB1SwWFTiWCTa1Ds1ig1.k0jR0wE1Cg1VcN8WuNBYm0QUPETrWDTrM9TrNCYu0R20SIOATr0iM0h6N9Uu0hB0iRNAWm0RF0SVMCTjMDTbNBUm1j_1yw0l3OETb1So1DsOFTj0DJ1ks1.o0D7NCamNDau1Ew1V_0_NPETzWFTz0iB0jR0yF0zVOFTzMETz0i30jJ0y70zNPCTjPDTb1yw1j_0lB1Sw1DsWFTjWCTb1ig1.k0jR0wE1Cg1VcN8X8NBZ00QUOATsM9TsWDTsPETsNFZ80R20VI0h60lMNAX00hB0lRN9V80VV0RFMDTc1j_MCTkNBV01yw0l3OETc1So1DsOFTk0DJ1ks1.o0D7NCb0NDb81Ew1V_0_NWFT_PET_0iB0jR0yF0zVMET_0jJ0i3OFT_0zN0y7PCTkPDTc1yw1j_0lB1SwWFTkWCTc1Ds1ig1.k0jR0wE1Cg1VcN8XONBZG0QUPETtWDTtM9TtNCZO0R20SIOATt0iM0h6N9VO0hB0iRNAXG0RF0SVMCTlMDTdNBVG1j_1yw0l3OETd1So1DsOFTl0DJ1ks1.o0D7NCbGNDbO1Ew1V_0_NPET.WFT.0iB0jR0yF0zVOFT.MET.0i30jJ0y70zNPCTlPDTd1yw1j_0lB1Sw1DsWFTlWCTd1ig1.k0jR0wE1Cg1Vc\n"
"sub $18446744073709551488,%rdi\nsub $18446744073709551488,%r10\nsub $18446744073709551488,%r11\nsub $18446744073709551488,%rcx\nadd $2048,%rsi\ndec %eax\n.byte 15,133;.long 1b-.-4\nkQ 0QUZ8U0780Z9U178H7PLZAU27g8ZBU37xTT0U0T5UO7xCT2UW7gPT6UeT3UmT7Uu\nadd $1536,%rdi\nkQ 7P4T1UG\nsub $8192,%rsi\nkQ T4U8\nadd $256,%rdx\nadd $16,%r8\ndec %r9\n.byte 15,133;.long 0b-.-4\nkQ 800\nret\n.p2align 12;.skip 0\n.type y31,@function\ny31:\nkQ NEU8NFU0MDU03003H40U70V3MDUV3Y83pC0UF0VBMDU_3LL34H0VJ0UNMDU1RFUWNFUVREUeNEUd0U70V3RFVWMDUW0UF0VBMDU.0UN0VJNFU_REVeNEV6MDU20V30U7MDUX0VB0UFMDV00UN0VJMDU33cPREWeNEVbREXeRFWWNFVT0V30U7MDUY0VB0UFMDV10VJ0UNNEW4RFXWMDU4NFVy0U70V3MDUZ0VB0UFMDV20UN0VJMDU5REYe3tTNEWZRFYWREZeNFWR0V30U7MDUa0UF0VBMDV30UN0VJMDU6RFZWNFWwNEX20U70V3MDUb0UF0VBMDV40UN0VJREaeNEXXRFaWNFXPREbeRFbWMDU70U70V3MDUc0VB0UFMDV50VJ0UNNEY0REUuNFXuRFUmw_LFwlHFMDU80U70V3MDUd0UF0VBMDV60UN0VJNFYNNEYVRFVmREVuw_rFwlnFMDU90V30U7MDUe0UF0VBMDV70VJ0UNNFYsNEY_REWuRFWmw_LGwlHGMDUA0U70V3MDUf0UF0VBMDV80UN0VJNEZTREXuNFZLRFXmwlnGw_rGMDUB0U70V3MDUg0VB0UFMDV90VJ0UNNEZyREYuNFZqRFYmwlHHw_LHMDUC0V30U7MDUh0UF0VBMDVA0VJ0UNNFaJMDUDNEaRRFZmwlnHw_rHREZu0U70V3MDUi0VB0UFMDVB0UN0VJNEawNFaoREauMDUE0V3w_LIRFamwlHI0U7MDUj0VB0UFMDVC0UN0VJNFbHRFbmMDUFNEbP0U70V3REbuw_rIwlnIMDUk0UF0VBMDVD0VJ0UNNEbuREU8MDUGNFbm0V30U7MDUl0UF0VBMDVE0UN0VJNEcNRFU0NFcFMDUH0U70V3MDUm0UF0VBMDVF0VJ0UNREV8NEcsRFV0NFckRFW0REW8MDUI0V30U7MDUn0VB0UFMDVG0VJ0UNNFdDNEdLREX8MDUJ0V30U7MDUo0VB0UFMDVH0UN0VJNEdqRFX0NFdiMDUK0U70V3MDUp0VB0UFMDVI0VJ0UNREY8NEeJRFY0NFeBRFZ0REZ8MDUL0U70V3MDUq0VB0UFMDVJ0UN0VJMDUMNFegRFa0NEeo0V30U7MDUr0UF0VBMDVK0UN0VJMDUNNFf9REa8NEfH0U70V3MDUs0VB0UFMDVL0UN0VJREb8NEfmREUOMDUORFb0NFfeRFUG0V30U7MDUt0VB0UFMDVM0UN0VJNFg7NEgFRFVGMDUP0V30U7MDUu0UF0VBMDVN0UN0VJMDUQREVONEgkREWONFgc0U70V3MDUv0VB0UFMDVO0VJ0UNNEhDRFWGREXONFh5RFXGMDUR0U70V3MDUw0VB0UFMDVP0VJ0UNNEhiNFha\n"
"vmovaps %ymm6,17280(%rcx)\nkQ MDUSREYO0V30U7MDUx0VB0UFMDVQ0VJ0UNNEiBRFYG\nvmovaps %ymm7,17312(%rcx)\nkQ NFi3REZORFZGMDUT0V30U7MDUy0UF0VBMDVR0UN0VJNFiYRFaGNEigREaOMDUU0V30U7T0U0T1U8MDUz0UF0VBT2UVMDVS0UN0VJT4U_T5V6T3Ud800\nret\n.noaltmacro\n");
__asm__(".text;.p2align 12;.skip 1280");
/* the slow way when the sums do not fit (idea of the scaling: Higham / #29169 isultanov): powers of 2 bring A and B to the same largest element; plain sums where one is zero, not finite or extreme, or a row of A or a column of B is of another size */
static float Ka[16384],Kb[16384];
AI int kt(const float*p,L n,L d){Jt m=0,u;for(L i=0;i<n;i++){memcpy(&u,p+i*d,4);u*=2;if(u>m)m=u;}return m>>24;}
__attribute__((noinline,noclone,no_reorder,aligned(256)))void kg(GA,int M,int N,int K){int m=M*K,n=N*K,i,x=kt(a,m,1),y=kt(b,n,1),u=a!=Ka&&x&&y&&x<255&&y<255&&x+y>140&&x+y<360;double v=0,w=0;for(i=0;i<m;i++)v+=__builtin_fabsf(a[i]);for(i=0;i<n;i++)w+=__builtin_fabsf(b[i]);
for(i=0;i<M;i++)u&=kt(a+i*K,K,1)+4>x;for(i=0;i<N;i++)u&=kt(b+i,K,N)+4>y;
if(!u||__builtin_ldexp(m,x-126)>16*v||__builtin_ldexp(n,y-126)>16*w){fl(a,b,c,M,N,K);return;}
x=(x-y)/2;union{int i;float f;}p={(127-x)<<23},q={(127+x)<<23};for(i=0;i<m;i++)Ka[i]=a[i]*p.f;for(i=0;i<n;i++)Kb[i]=b[i]*q.f;cg2(Ka,Kb,c,M,N,K);}
__attribute__((aligned(64),used))static void cg2(const float*a,const float*b,float*c,int M,int N,int K){void(*f)(GA);
if(M==N&&N==K){if(M==13){g13_13_13(a,b,c);return;}if(M==15){g15_15_15(a,b,c);return;}if((Jt)M>127||!(f=TA[M]))goto l;}
else if((Jt)(M|N|K)<256)switch(M*1000000+N*1000+K){case 48048100:f=ng48_48_100;break;case 16128128:f=sg16;break;case 128016128:f=sg128;break;default:goto l;}else goto l;
f(a,b,c);return;l:fl(a,b,c,M,N,K);}
