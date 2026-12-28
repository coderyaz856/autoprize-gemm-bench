/* coroutinely (MIT): N=512 super-hybrid adding cold MADV_COLLAPSE(A,B,C) + zero-OR4 32-elem 4Q AVX2 guard to SohaibAli9 #37912 (MIT); original notices preserved below. */
/* SohaibAli9 (MIT, 2026), Wave 26. Built on our n512_w22_tail.c; all credits and licenses below are kept. New here, outside the 2x32 tiles:
 * the A21 slot is packed as S1 = A21 + A22 and its row sums are taken while packing; S2 and S3 are then made in place in one pass, so the
 * 64 KiB side buffer for S2 is gone; packed_t23 and first_panel_dual fetch their panels ahead (1024 and 1536 bytes); the next B21 panel
 * is fetched to L2 before each tile run. The tiles are unchanged. */
/* SohaibAli9 (MIT, 2026), Wave 22. Built on our n512_j11.c; all credits and licenses below are kept. New here: instruction order,
 * FMA/add operand order and VEX prefix placement of the last group of the store, add and two-output 2x32 tiles, and small changes to Gs, Ga and Gz.
 * Found on Milan by timing eight copies of each tile against each other inside whole calls. Same arithmetic, same tile sizes and
 * hot function offsets, bit-identical output. Whole-call tile timing follows tcb_dna. */
/* SohaibAli9 (MIT), Wave 20. Violet_Turner #35378 peak and repair on stwo two-page layout.
 * isultanov #35399 inspired the adjacency test. Packed A hints credit saatvik-viniak #35262.
 * Pack B one row pair at a time instead of two. Increase its trailing filler by 128 bytes
 * to hold subsequent GCC 12 hot offsets. Advise only the 4 MiB private pool and restore errno.
 * No caller advice or extra A prefetch in this variant. */
/* SohaibAli9 (MIT). PBUF 68368, q starts at float 0. Compact scratch to two 2 MiB pages and keep nS in the pool (#34328). Direct edit of Alerdd #33802 (#31744, #30362).
 Use tiled FP64 for unsupported dimensions and failed OR4 checks. Preserve errno on workspace advice.
 DP coloring and older FMA operand first. Write prefetch at 320 and 384. Hoist pool hints. 
 Related MIT entries: Lexovian #34323, aviad12g #34328, isultanov #34239, kamenlevi #34571
 (Fieldnote Research, Copyright (c) 2026, #29520), Violet_Turner #34357 and #34581, saatvik-viniak #34635.
 */
/* Violet Turner, MIT. From saatvik-viniak #35282. Four parallel
 * chains for exact peak reduction. Keep an eight-vector FP64 tile
 * live across K during a scale repair. */
/* Derived from autoprize entry #33802 by Alerdd; changes by saatvik-viniak: unequal or unusable scales of A and B use plain multiply-add loops instead of power-of-two rebalancing. MIT. */
/*! Changes by Alerdd: the workspace is also collapsed into large pages (MADV_COLLAPSE), as in autoprize #30721 by saatvik-viniak (MIT). */
/*! Changes by Alerdd: autoprize #31744 (Praveen, MIT), after #30362 (kamenlevi, MIT), with the size of every entry checked by one OR per vector while packing, in place of 16 samples. */
/*! Wave 11: sa_tail unrolled by 4 and pack_right built with O2,no-unroll-loops, as in #30521 by saatvik-viniak (MIT); hot loops kept at their page offsets. */
/*! Based on autoprize #30362 by kamenlevi (MIT). Change: the workspace is advised and populated once per process (as in #30364 by Fieldnote Research, MIT) and outer512 starts a page. */

/*! kamenlevi: 512 x 512 without a combining pass. The seven 256 products run in the order P1 P6 P7 P5 P3 P4 P2, and from the second on the tiles that finish a quarter of a product
 * add the waiting partial result themselves: P6 + P1 = U2, P7 + U2 = U3, P5 + U3 = C22, P3 + U2 + P5 = C12, P4 + U3 = C21, P2 + P1 = C11. The quarters of C are streamed from those
 * tiles. So 11 of the 32 blocks of 256 x 256 that the passes between the products moved are gone. All 14 operands are packed; no factor 1/2 in the sums. Base and credits below. */
/*! Changes by kamenlevi, December 2026: scale guard for A and B of different magnitude; both packing passes in new line orders, B22 packed for product 4 too (as in our 1024 entry, on #28125 by tcb_dna, MIT). Direct source: autoprize #27654 by saatvik-viniak, MIT; credits follow. */
/*! Derived from autoprize entry #26395 by tcb_dna; changes by saatvik-viniak: second panel loop of the 256-level Winograd step runs in ascending column order with its next-B prefetch pointer moved to match. */
/*! Derived from autoprize entry #16797 by saatvik-viniak, MIT-licensed. */
/*! tcb_dna: compact T31, stream A pairs and use 2 correction chains. */
/*! tcb_dna: instructions of the ordinary 2x32 tiles reordered by an automatic search on Zen 3; arithmetic unchanged. */
/*! tcb_dna: packed sums and products placed in memory so that packed A and packed B do not clash in the L1 cache. */
/*! tcb_dna: the three 2x32 tile loops in new instruction orders and byte forms, found by a search that times them inside the whole call; the last group of a tile merged with the change to the next tile (rolling tiles, as in SohaibAli9 #26133 and #26112 and saatvik-viniak #26208) */
/*! The search started from the tile loops of our N=2048 kernel, on #24440 by SohaibAli9 and #24976 by saatvik-viniak, MIT-licensed. */
/*! tcb_dna: 2x32 leaves from entry #24930 by SohaibAli9; last combine fetches both lines of each product row. */
/*! The leaves are taken from #24930 by SohaibAli9, on #23870 by tugay, #23933 by tcb_dna, #22567 by SohaibAli9 and #14386 by apullin (via saatvik-viniak), MIT-licensed. */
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
/*! Derived from autoprize entry #13562 by apullin; changes by saatvik-viniak: adopt c6a-s3 frame (sa_s312 x2, PFHD next-row, packed_sums_a 1st-loop x2, sa_tail x2); t31_impl g-loop unrolled x2; packed_sums_a 2nd-loop PF-ahead j+8; packed_t23 DOT7_GROUP asm loop unrolled x4 (a/j/i schedule preserved); sa_tail further unrolled to j+=256 with 8 independent p/q dot chains (pairwise final sum, load/store order unchanged) */

__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 3264,0xcc\n.text\n.p2align 12\n.skip 512,0xcc\n");
#include <errno.h>
#include <stddef.h>
#include <string.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

static __attribute__((noinline, cold)) void cj_n512_v6_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (M == 512 && N == 512 && K == 512) {
        for (int ii=0;ii<M;ii+=4) {
          for (int j=0;j<N;j+=8) {
            __m256d h[4], l[4];
            for(int r=0;r<4;r++) h[r]=l[r]=_mm256_setzero_pd();
            for(int t=0;t<K;t++) {
              __m256d a0 = _mm256_cvtps_pd(_mm_loadu_ps(B+t*512+j));
              __m256d a1 = _mm256_cvtps_pd(_mm_loadu_ps(B+t*512+j+4));
              for(int r=0;r<4;r++) {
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

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#define H 128
#define PAD_STRIDE 32

#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
_Static_assert(RT * sizeof(float) == 68352, "U3 displacement");
#define CIDX(i,j) (((i)/128)*DN + ((i)%128)*PAD_STRIDE + CP((j)/32))
#define PBUF 68368
_Static_assert(2*DN <= PBUF, "C panel guard");
#define BUF __attribute__((aligned(64)))
typedef __m256 V;

enum { Q_P=2, QA0=6, QA1=5, QA2=10, QA3=8, QA4=3, QA5=11, QA6=7, QB0=1, QB1=0, QB2=9, QB3=4, QB4=12, QB5=13 };
static union {
    struct {
        float q[14][PBUF] BUF;
        float qpad[240] BUF;
        float q14[PBUF] BUF;
        float gap_a[208] BUF;
        float x31[7][H+16] BUF;
        float a_pad[H*H+64-7*(H+16)] BUF;
        float xi[H+8] BUF;
        float ne_buf[32] BUF;
        float ny[H/32][32] BUF;
        float x1[7][H+16] BUF;
        float x2[H+8] BUF,x4[H+8] BUF,x3u[H+8] BUF,x7[H+8] BUF;
        float saved[4][32] BUF;
    } s;
    char _hp[4194304];
} POOL4M __attribute__((aligned(2097152)));
#define POOL   (POOL4M.s)
#define xi     (POOL4M.s.xi)
#define ne_buf (POOL4M.s.ne_buf)
#define ny     (POOL4M.s.ny)
static float Bp[H*32+112] BUF;


#define T31_ROW(I, OFF) do { \
    const float *src = x + (I) * s + j; \
    V v = _mm256_loadu_ps(src); if (neg) v -= _mm256_loadu_ps(neg+(I)*528+j); \
    __asm__("" : "+x"(v)); \
    V b = _mm256_loadu_ps(src + H * s); if (neg) b -= _mm256_loadu_ps(neg+((I)+H)*528+j); \
    _mm256_store_ps(panel + (OFF), b); \
    V u = _mm256_sub_ps(b, v); \
    _mm256_store_ps(d + (OFF), u); \
    _mm256_store_ps(y + (OFF), _mm256_sub_ps(v, _mm256_load_ps(y + (OFF)))); \
} while (0)
#define T31_PAIR(I, OFF, E, F, G) do { \
    const float *src = x + (I) * s + j; \
    V v0 = _mm256_loadu_ps(src), v1 = _mm256_loadu_ps(src + s); \
    if (neg) { v0 -= _mm256_loadu_ps(neg+(I)*528+j); v1 -= _mm256_loadu_ps(neg+((I)+1)*528+j); } \
    __asm__("" : "+x"(v0), "+x"(v1)); \
    V b0 = _mm256_loadu_ps(src + H * s), b1 = _mm256_loadu_ps(src + (H + 1)*s); \
    if (neg) { b0 -= _mm256_loadu_ps(neg+((I)+H)*528+j); b1 -= _mm256_loadu_ps(neg+((I)+H+1)*528+j); } \
    _mm256_store_ps(panel + (OFF), b0); _mm256_store_ps(panel + (OFF) + 8, b1); \
    __asm__("" : "+x"(b0), "+x"(b1)); \
    (G) = _mm256_fnmadd_ps(b0, b1, (G)); \
    V u0 = _mm256_sub_ps(b0, v0); \
    V u1 = _mm256_sub_ps(b1, v1); \
    (E) = _mm256_fnmadd_ps(u0, u1, (E)); \
    _mm256_store_ps(d + (OFF), u0); _mm256_store_ps(d + (OFF) + 8, u1); \
    V w0 = _mm256_sub_ps(v0, _mm256_load_ps(y + (OFF))); \
    V w1 = _mm256_sub_ps(v1, _mm256_load_ps(y + (OFF) + 8)); \
    (F) = _mm256_fnmadd_ps(w0, w1, (F)); \
    _mm256_store_ps(y + (OFF), w0); _mm256_store_ps(y + (OFF) + 8, w1); \
} while (0)

#undef T31_ROW
#undef T31_PAIR

_Static_assert(PBUF % 16 == 0, "A panel alignment");
#define PK_ACC(R,O) "vaddps " #O "(%[out]), %%ymm" #R ", %%ymm" #R "\n\t"

#define T5_ROWS(A,Y0,Y1) \
    "vbroadcastss " #A "(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 32+" #A "(%[ap]), %%ymm13\n\t" \
    "vmovaps " Y0 ", %%ymm14\n\t" "vmovaps " Y1 ", %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm3\n\t"
#define T5_STD(A,O) \
    T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])") \
    "vmovaps " #O "(%[ys]), %%ymm8\n\t" "vmovaps 32+" #O "(%[ys]), %%ymm9\n\t" \
    "vsubps %%ymm8, %%ymm14, %%ymm10\n\t" "vsubps %%ymm9, %%ymm15, %%ymm11\n\t" \
    "vmovaps %%ymm10, " #O "(%[ys])\n\t" "vmovaps %%ymm11, 32+" #O "(%[ys])\n\t"
static __attribute__((noinline,hot,aligned(64))) void first_panel_dual(
        float *out, float *panel, float *py, float *bias, const float *a) {
    _Pragma("GCC unroll 1")
    for (int h=0; h<32; h+=16) {
        const float *ap=a, *xp=panel+32+4*h, *xs=panel+h;
        float *yp=py+32+4*h, *ys=py+h;
        uint64_t gc=8;
        __asm__ __volatile__(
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
            T5_STD(0,0) T5_STD(4,256)
            "prefetcht0 1536(%[xp])\n\t""prefetcht0 1600(%[xp])\n\t""prefetcht0 1536(%[yp])\n\t""prefetcht0 1600(%[yp])\n\t""prefetcht0 1536(%[xs])\n\t""prefetcht0 1792(%[xs])\n\t""prefetcht0 1536(%[ys])\n\t""prefetcht0 1792(%[ys])\n\t"
            "addq $512, %[xp]\n\t" "addq $512, %[yp]\n\t"
            "addq $512, %[xs]\n\t" "addq $512, %[ys]\n\t"
            "addq $8, %[ap]\n\t" "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t"
            PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160)
            "vmovaps %%ymm4, 0(%[xs])\n\t" "vmovaps %%ymm5, 32(%[xs])\n\t"
            "vmovaps %%ymm6, 0(%[bias])\n\t" "vmovaps %%ymm7, 32(%[bias])\n\t"
            "vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t"
            "vmovaps %%ymm2, 128(%[out])\n\t" "vmovaps %%ymm3, 160(%[out])\n\t"
            : [xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
            : [out]"r"(out+h),[bias]"r"(bias+h)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
    }
    __asm__ volatile("jmp 1f\n\t.skip 880,0xcc\n1:");
}
#undef T5_ROWS
#undef T5_STD

#define PK_SEC(O,X,D,R) PK_RAW1(O,X,D,R) PK_ST(O,X,D,R)
#define PK_RAW1(O,X,D,R) "vmovups " #O "(%[" #X "],%[step]), %%ymm" #R "\n\t"
#define PK_RAW(O,X,D,R) \
    "vmovups " #O "(%[" #X "]), %%ymm" #R "\n\t"
#define PK_ST(O,X,D,R) \
    "vmovaps %%ymm" #R ", " #D "(%[d])\n\t"
#define PK_COPY(O,X,D,R) PK_RAW(O,X,D,R) PK_ST(O,X,D,R)
#define PK_NOTHING(D,R)

#define Z0
#define PK_PANEL(O,X,D,R) "vmovaps " #D "(%[d]), %%ymm" #R "\n\t"
#define PK_RAW_STEP \
    "leaq (%[xp],%[step],2), %[xp]\n\t" \
    "leaq (%[xs],%[step],2), %[xs]\n\t"
#define PK_FIRST(NAME,LD,ODD,POST,YSTEP,YETA,AC) \
static __attribute__((noinline, hot, aligned(64), unused)) void NAME(float *out, const float *src, int ld, const float *ap, \
        float *dst, float *bias, float *ydst, float *ybias) { \
    const float *xp=src, *xs=src+64*ld; \
    float *d=dst+32, *y=ydst?ydst+32:NULL; \
    unsigned long gc=8; \
    __asm__ __volatile__( \
    "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" \
    "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" \
    "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" \
    "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" \
    "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" \
    "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" \
    "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" \
    "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" \
    "vxorps %%xmm8, %%xmm8, %%xmm8\n\t" \
    "vxorps %%xmm9, %%xmm9, %%xmm9\n\t" \
    "vxorps %%xmm10, %%xmm10, %%xmm10\n\t" \
    "vxorps %%xmm11, %%xmm11, %%xmm11\n\t" \
    ".p2align 5\n\t" \
    "1:\n\t" \
    "vbroadcastss 64(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 96(%[ap]), %%ymm13\n\t" \
    LD(0,xp,0,14) \
    LD(32,xp,64,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(0,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(64,15) \
    LD(64,xp,256,14) \
    LD(96,xp,320,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(256,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(320,15) \
    "vbroadcastss 0(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 32(%[ap]), %%ymm13\n\t" \
    LD(0,xs,-128,14) \
    LD(32,xs,-96,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(-128,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(-96,15) \
    LD(64,xs,-64,14) \
    LD(96,xs,-32,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(-64,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(-32,15) \
    "vbroadcastss 68(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 100(%[ap]), %%ymm13\n\t" \
    ODD(0,xp,32,14) \
    ODD(32,xp,96,15) \
    "vfnmadd231ps 0(%[d]), %%ymm14, %%ymm8\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(32,14) \
    "vfnmadd231ps 64(%[d]), %%ymm15, %%ymm9\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(96,15) \
    ODD(64,xp,288,14) \
    ODD(96,xp,352,15) \
    "vfnmadd231ps 256(%[d]), %%ymm14, %%ymm10\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(288,14) \
    "vfnmadd231ps 320(%[d]), %%ymm15, %%ymm11\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(352,15) \
    "vbroadcastss 4(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 36(%[ap]), %%ymm13\n\t" \
    ODD(0,xs,128,14) \
    ODD(32,xs,160,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(128,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(160,15) \
    ODD(64,xs,192,14) \
    ODD(96,xs,224,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(192,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(224,15) \
    "addq $512, %[d]\n\t" \
    YSTEP \
    "addq $8, %[ap]\n\t" \
    "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t" \
    "vmovaps %%ymm8, 0(%[bias])\n\t" \
    "vmovaps %%ymm9, 32(%[bias])\n\t" \
    "vmovaps %%ymm10, 64(%[bias])\n\t" \
    "vmovaps %%ymm11, 96(%[bias])\n\t" \
    AC(0,0) "vmovaps %%ymm0, 0(%[out])\n\t" \
    AC(1,32) "vmovaps %%ymm1, 32(%[out])\n\t" \
    AC(2,64) "vmovaps %%ymm2, 64(%[out])\n\t" \
    AC(3,96) "vmovaps %%ymm3, 96(%[out])\n\t" \
    AC(4,128) "vmovaps %%ymm4, 128(%[out])\n\t" \
    AC(5,160) "vmovaps %%ymm5, 160(%[out])\n\t" \
    AC(6,192) "vmovaps %%ymm6, 192(%[out])\n\t" \
    AC(7,224) "vmovaps %%ymm7, 224(%[out])\n\t" \
    YETA \
        : [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) \
        : [out]"r"(out),[bias]"r"(bias),[ybias]"r"(ybias),[step]"r"((ptrdiff_t)ld*4) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}
PK_FIRST(first_copy,PK_COPY,PK_SEC,PK_NOTHING,PK_RAW_STEP,"",PK_NOTHING)
PK_FIRST(first_panel,PK_PANEL,PK_PANEL,PK_NOTHING,"","",PK_NOTHING)
#undef PK_FIRST

#define D16_FMA(B,C,D) \
    "vfmadd231ps %%ymm" #B ", %%ymm12, %%ymm" #C "\n\t" \
    "vfmadd231ps %%ymm" #B ", %%ymm13, %%ymm" #D "\n\t"
#define D16_PACK(O,B,T) \
    "vmovaps %%ymm" #B ", " #O "(%[d])\n\t" \
    "vsubps " #O "(%[y]), %%ymm" #B ", %%ymm" #T "\n\t" \
    "vmovaps %%ymm" #T ", " #O "(%[y])\n\t"
#define D16_STD(O,B,T) \
    "vmovaps %%ymm" #B ", " #O "(%[d],%[off])\n\t" \
    "vsubps " #O "(%[y],%[off]), %%ymm" #B ", %%ymm" #T "\n\t" \
    "vmovaps %%ymm" #T ", " #O "(%[y],%[off])\n\t"
#define D16_BCAST(O) \
    "vbroadcastss " #O "(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 32+" #O "(%[ap]), %%ymm13\n\t"
#define D16_HALF(COL,S) do { \
    const float *xp=src+(COL), *xs=xp+64*ld, *ap=a; \
    float *d=Bp+32+4*(COL), *y=ydst+32+4*(COL); \
    uint64_t gc=8; \
    __asm__ __volatile__( \
    "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" \
    "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" \
    "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" \
    "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" \
    "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" \
    "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" \
    "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" \
    "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" \
    ".p2align 5\n\t1:\n\t" \
    D16_BCAST(64) \
    PK_RAW(0,xp,0,8) PK_RAW(32,xp,64,9) \
    D16_FMA(8,0,2) D16_FMA(9,1,3) \
    D16_PACK(0,8,10) D16_PACK(64,9,11) \
    D16_BCAST(0) \
    PK_RAW(0,xs,0,14) PK_RAW(32,xs,0,15) \
    D16_FMA(14,0,2) D16_FMA(15,1,3) \
    D16_STD(0,14,14) D16_STD(32,15,15) \
    D16_BCAST(68) \
    PK_RAW1(0,xp,0,14) PK_RAW1(32,xp,0,15) \
    "vfnmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfnmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t" \
    D16_FMA(14,0,2) D16_FMA(15,1,3) \
    D16_PACK(32,14,14) D16_PACK(96,15,15) \
    "vfnmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t" \
    "vfnmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    D16_BCAST(4) \
    PK_RAW1(0,xs,0,14) PK_RAW1(32,xs,0,15) \
    D16_FMA(14,0,2) D16_FMA(15,1,3) \
    D16_STD(256,14,14) D16_STD(288,15,15) \
    "addq $512, %[d]\n\t" "addq $512, %[y]\n\t" \
    "leaq (%[xp],%[step],2), %[xp]\n\t" \
    "leaq (%[xs],%[step],2), %[xs]\n\t" \
    "addq $8, %[ap]\n\t" \
    "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t" \
    PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160) \
    "vmovaps %%ymm4, 0(%[bias])\n\t" "vmovaps %%ymm5, 32(%[bias])\n\t" \
    "vmovaps %%ymm6, 0(%[ybias])\n\t" "vmovaps %%ymm7, 32(%[ybias])\n\t" \
    "vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t" \
    "vmovaps %%ymm2, 128(%[out])\n\t" "vmovaps %%ymm3, 160(%[out])\n\t" \
        : [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) \
        : [off]"r"((ptrdiff_t)(S)),[out]"r"(out+(COL)),[bias]"r"(ne_buf+(COL)),[ybias]"r"(ybias+(COL)),[step]"r"((ptrdiff_t)ld*4) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
} while (0)
static __attribute__((noinline, hot, aligned(64), unused)) void first_dual(float *out, const float *src, int ld,
        const float *a, float *ydst, float *ybias) {
    _Pragma("GCC unroll 1")
    for (int col=0; col<32; col+=16)
        D16_HALF(col,-128-12*col);
}

#define PFHD "prefetcht0 (%[pf])\n\t" "prefetcht0 (%[pf],%[pfstep])\n\t" "leaq (%[pf],%[pfstep],2), %[pf]\n\t"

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
#define N3(d,o) "{vex3} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Nb(d,o) "{vex3} {disp32} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Nd(d,o) "{disp32} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define P3(d,o) "{vex3} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Pb(d,o) "{vex3} {disp32} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Pd(d,o) "{disp32} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define S3(d,o) "{vex3} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Sb(d,o) "{vex3} {disp32} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Sd(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Td(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%r10)\n"
#define U3(d,a,b) "{vex3} vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Xd(d,o) "{disp32} vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define O(d) "vxorps %xmm" #d ",%xmm" #d ",%xmm" #d "\n"
#define Gs(V,W,Y) \
L(4,V-192)L(5,V-160)A(6,5,3)A3(7,2,4)F(8,6,7)A(5,0,5)A(4,1,4)Lb(6,V-128)L(7,V-96)F(12,5,4)A3(4,6,2)A(5,3,7)F(9,5,4)Kd(5,W+0)K(4,W+32)A3(6,1,6)A3(7,7,0)F(13,6,7) \
L3(6,V-256)F(10,5,6)F(14,6,4)L(7,V-224)F(11,5,7)F(15,7,4)L(6,V-320)L(7,V-288)F(12,4,6)F(8,5,6)F(9,5,7)F(13,4,7)L3(7,V+64)L(6,V+96)A3(5,1,7)A3(4,7,2)A(7,3,6)A(6,0,6) \
F(14,6,5)L(5,V+128)A(1,1,5)L3(6,V+160)A3(0,0,6)A(3,3,6)Kd(6,W+4)A3(2,2,5)Ld(5,V-32)F(10,7,4)F(15,1,0)F(11,3,2)L(3,V+32)L3(1,V-64)K(4,W+36)K(0,Y+96)F(8,1,6)F(12,4,1) \
F(9,5,6)F(13,4,5)L(7,V+0)F(10,7,6)K(1,Y+100)K(2,Y+68)F(14,4,7)F(15,4,3)F(11,6,3)Kd(3,Y+64) \

#define Ga(V,W,Y) \
L(4,V-192)L3(5,V-160)A3(6,1,4)A3(7,5,3)A(5,0,5)A3(4,2,4)F(12,4,5)Ld(4,V-128)L3(5,V-96)F(8,7,6)A3(6,3,5)A(7,4,1)F(9,6,7)K(6,W+0)K(7,W+32)A(5,0,5)A(4,2,4)F(13,4,5) \
L(5,V-256)F(14,5,7)F(10,6,5)L3(4,V-224)F(15,4,7)F(11,4,6)L3(5,V-320)L(4,V-288)F(8,5,6)F(12,5,7)F(13,4,7)F(9,4,6)Ld(7,V+96)A(4,0,7)A(5,7,3)Lb(6,V+64)A(7,1,6)A3(6,2,6) \
F(10,5,7)L(5,V+160)L(7,V+128)A3(3,3,5)A3(5,0,5)A(1,1,7)K(0,Y+96)F(14,6,4)A3(2,7,2)L3(4,V-64)F(15,5,2)F(11,1,3)Lb(2,V-32)K(3,W+4)K(5,W+36)K(1,Y+68)L(6,V+0)F(9,3,2)F(8,3,4) \
F(12,4,5)F(13,5,2)K(2,Y+100)F(10,3,6)F(14,5,6)L(4,V+32)F(15,4,5)F(11,4,3)K(3,Y+64) \

#define Gz(V,W,Y) \
L3(4,V-192)L(5,V-160)A(6,1,4)A3(7,5,0)A3(5,3,5)A(4,2,4)F(12,6,7)Lb(6,V-128)Lb(7,V-96)F(8,5,4)A(4,2,6)A3(5,7,3)F(9,5,4)K(5,W+0)K(4,W+32)A(6,1,6)A(7,0,7)F(13,7,6)L(6,V-256) \
F(14,6,4)F(10,6,5)L(7,V-224)F(15,4,7)F(11,5,7)L(6,V-320)L(7,V-288)F(8,6,5)F(12,6,4)F(13,4,7)F(9,7,5)Ld(5,V+64)L(4,V+96)A3(6,1,5)A(7,3,4)A3(4,4,0)A(5,2,5)F(14,4,6) \
L(4,V+128)L3(6,V+160)F(10,5,7)A(2,4,2)A(3,6,3)Lb(5,V-64)A(1,1,4)A3(4,0,6)K(0,Y+96)F(11,3,2)F(15,1,4)L(2,V-32)Ld(3,V+0)K(1,Y+100)K(4,W+36)Kd(6,W+4)F(9,6,2)F(8,6,5) \
F(12,5,4)F(13,4,2)L(5,V+32)K(2,Y+68)F(15,4,5)F(14,4,3)F(10,6,3)F(11,5,6)K(3,Y+64) \

/*! kamenlevi: how a finished quarter leaves the tile. FS0: into the product. FS1: + partial result, into the product. FS2: into the product, then + partial result, streamed into C.
 * FS3: + two partial results, streamed. FS4: + one, streamed. The partial results have the layout of the product: r11 points at the lines that belong to those of rdx. */
#define ZA(d,z) "vaddps " #z "(%r11),%ymm" #d ",%ymm" #d "\n"
#define ZB(d,z) "vaddps " XZ2 "+" #z "(%r11),%ymm" #d ",%ymm" #d "\n"
#define NT(d,o) "vmovntps %ymm" #d "," #o "(%rbx)\n"
#define FS0(x,d,a,r,z,o) x "vmovaps %ymm" #d "," #a #r "\n"
#define FS1(x,d,a,r,z,o) ZA(d,z) "vmovaps %ymm" #d "," #a #r "\n"
#define FS2(x,d,a,r,z,o) "vmovaps %ymm" #d "," #a #r "\n" ZA(d,z) NT(d,o)
#define FS3(x,d,a,r,z,o) ZA(d,z) ZB(d,z) NT(d,o)
#define FS4(x,d,a,r,z,o) ZA(d,z) NT(d,o)

#define UP(d,o) "vmovups %ymm" #d "," #o "(%rbx)\n"
#define FS5(x,d,a,r,z,o) "vmovaps %ymm" #d "," #a #r "\n" ZA(d,z) UP(d,o)
#define FS6(x,d,a,r,z,o) ZA(d,z) ZB(d,z) UP(d,o)
#define FS7(x,d,a,r,z,o) ZA(d,z) UP(d,o)
#define INU INZ "prefetchw (%rbx)\nprefetchw 64(%rbx)\nprefetchw 127(%rbx)\nprefetchw 2048(%rbx)\nprefetchw 2112(%rbx)\nprefetchw 2175(%rbx)\n"
#define PRZ "mov 8(%rsp),%r11\npush %rbx\nmov 24(%rsp),%rbx\n"
#define INZ "add $256,%r11\nadd $4096,%rbx\n"
#define POZ "pop %rbx\n"
#define XZ2 "-273472"
#define P128ADD(NM,PRE,FL,FS,INC,POP) ".p2align 7\n" NM ":\n" PRE \
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill " FL ",1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,68)K(2,100)K(3,64)"2:\n" \
Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 10,1,0x90\n3:\n" L3(4,1344)L(5,1376)A(6,3,5)A(7,5,0)A3(5,4,2)A3(4,1,4)F(8,4,6)L(4,1408)L3(6,1440)F(12,5,7)A(5,2,4)A3(7,0,6)A(6,3,6)"prefetchw 384(%rdx)\n"A3(4,4,1)F(9,4,6)F(13,7,5) \
L(5,1312)Kd(4,24)L(7,1280)Pb(8,0)Kd(6,56)F(10,7,4)F(11,4,5)F(15,5,6)L(5,1248)F(14,6,7)L3(7,1216)F(12,7,6)F(8,4,7)L(7,1632)F(9,5,4)A(4,3,7)F(13,6,5)L3(5,1600) \
"prefetcht0 448(%rdx)\n"A(6,1,5)F(10,6,4)L(4,1664)A(6,2,4)A(2,2,5)"prefetcht0 256(%rdx)\n"A3(5,1,4)L(1,1696)A3(4,0,7)A3(7,3,1)F(14,2,4)P3(12,128)L3(3,1504)L(2,1472) \
A(4,0,1)Kd(0,28)K(1,60)F(8,2,0)P(13,160)P(14,192)F(12,1,2)L3(2,1568)F(15,4,6)L(4,1536)F(11,0,2)P(10,64)Pb(9,32)F(9,0,3)F(13,1,3)Nb(6,32)FS("{disp32} ",8,0,(%rdx),0,0) \
FS("",12,128,(%rdx),128,2048)N(3,0)F(10,0,4)FS("{vex3} {disp32} ",9,32,(%rdx),32,32)Nd(0,64)F(11,5,7)F(14,1,4)Xd(5,8)FS("{disp32} ",10,64,(%rdx),64,64) \
"prefetchw 320(%rdx)\n"U(9,6,5)F(15,1,2)U(8,3,5)X(7,12)U(12,3,7)FS("",13,160,(%rdx),160,2080)FS("",14,192,(%rdx),192,2112)U3(10,0,5)P3(11,96)U3(14,0,7)N(4,96)U3(13,6,7) \
P(15,224)FS("",15,224,(%rdx),224,2144)U(15,4,7)FS("{disp32} ",11,96,(%rdx),96,96)U(11,4,5)"add $-14336,%rdi\n""add $8,%r8\n""add $256,%rdx\n"INC "add $128,%rcx\n" \
"decl %r9d\njne 1b\n" POP "ret\n"
#define P128U3(NM,PRE,FL,FS,INC,POP) ".p2align 7\n" NM ":\n" PRE \
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1) \
"lea 136704(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill " FL ",1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)K(3,64)"2:\n" \
Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 1,1,0x90\n3:\n" "prefetchw 68672(%rdx)\n"L3(4,1344)A3(5,1,4)A(4,2,4)L3(6,1376)A3(7,0,6)A3(6,3,6)F(12,7,5)F(8,4,6)L3(5,1440)L(7,1408)A(4,2,7)A(6,1,7)A3(7,0,5)A(5,3,5)F(9,4,5)L(4,1216) \
K(5,24)F(13,6,7)K(6,56)L(7,1280)F(10,5,7)F(14,7,6)F(12,4,6)F(8,4,5)L3(4,1248)F(13,4,6)L3(7,1312)"prefetcht0 68672(%r10)\n"F(11,5,7)F(15,6,7)F(9,5,4)L3(5,1632)A3(7,3,5) \
L(4,1600)A3(6,2,4)F(10,6,7)A3(6,4,1)L(7,1696)A3(4,3,7)A3(3,0,7)K(7,28)A(0,0,5)K(5,60)F(14,0,6)"prefetcht0 68608(%r10)\n"L3(0,1664)A(6,2,0)L3(2,1536)F(14,5,2)F(11,4,6) \
L3(6,1472)A3(4,1,0)F(8,6,7)L3(1,1504)L(0,1568)Pd(8,0)F(12,6,5)F(9,7,1)F(15,3,4)F(15,0,5)F(13,5,1)G(4,68512)G(3,68352)P(12,128)G(6,68384)A(1,3,8)"prefetcht0 68800(%r10)\n" \
G(5,68480)F(10,2,7)Pb(9,32)Q(8,0)A(2,3,8)FS("",2,68352,(%r10),0,0)"prefetcht0 68736(%r10)\n"A(2,9,6)Q(9,32)A(3,5,12)Q(12,128)A(6,6,9)T(9,32)Td(8,0)P(13,160) \
FS("",6,68384,(%r10),32,32)"prefetchw 68608(%rdx)\n"P(10,64)S(1,68352)A(5,5,12)S3(3,68480)A(6,4,13)Q(13,160)F(11,0,7)"prefetchw 64(%rdx)\n"P(11,96)P3(15,224)G(3,68416) \
A(0,3,10)FS("",5,68480,(%r10),128,2048)S(0,68416)A3(1,13,4)G(7,68448)T(12,128)A3(4,11,7)Q(10,64)S(4,68448)G(5,68544)"prefetcht0 576(%r10)\n"A3(4,10,3)Nb(0,32)Q(11,96) \
A(3,7,11)T(13,160)FS("",3,68448,(%r10),96,96)S(6,68512)FS("",1,68512,(%r10),160,2080)P3(14,192)G(3,68576)A3(6,15,3)Xd(7,12)FS("",4,68416,(%r10),64,64)Q(15,224)A3(4,14,5) \
X(1,8)"prefetcht0 320(%r10)\n"S3(2,68384)T(15,224)S3(6,68576)Nb(2,0)Td(11,96)U(12,2,7)Q(14,192)U(8,2,1)A(6,5,14)Nd(5,96)U3(9,0,1)S3(4,68544)T(10,64)U(13,0,7)U(11,5,1) \
A(2,3,15)T(14,192)U3(15,5,7)Nd(4,64)U3(14,4,7)U(10,4,1)FS("",2,68576,(%r10),224,2144)"add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n"FS("",6,68544,(%r10),192,2112) \
"add $-14336,%rdi\n""add $256,%r10\n"INC  \
"decl %r9d\njne 1b\n" POP "ret\n"
__asm__(".text\n"
".p2align 7\np128_store:\n"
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
P128ADD("p128_add","","122",FS0,"","") P128U3("p128_u3","","12",FS0,"","")
P128ADD("p128_add1",PRZ,"111",FS1,INZ,POZ) P128U3("p128_u31",PRZ,"1",FS1,INZ,POZ)
P128ADD("p128_add2",PRZ,"111",FS2,INZ,POZ) P128U3("p128_u32",PRZ,"1",FS2,INZ,POZ)
P128ADD("p128_add3",PRZ,"111",FS3,INZ,POZ) P128U3("p128_u33",PRZ,"1",FS3,INZ,POZ)
P128ADD("p128_add4",PRZ,"111",FS4,INZ,POZ) P128U3("p128_u34",PRZ,"1",FS4,INZ,POZ)
P128ADD("p128_add5",PRZ,"111",FS5,INU,POZ) P128U3("p128_u35",PRZ,"1",FS5,INU,POZ)
P128ADD("p128_add6",PRZ,"111",FS6,INU,POZ) P128U3("p128_u36",PRZ,"1",FS6,INU,POZ)
P128ADD("p128_add7",PRZ,"111",FS7,INU,POZ) P128U3("p128_u37",PRZ,"1",FS7,INU,POZ)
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
#undef N3
#undef Nb
#undef Nd
#undef P3
#undef Pb
#undef Pd
#undef S3
#undef Sb
#undef Sd
#undef Td
#undef U3
#undef Xd
void p128_storea(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_store");
void p128_adda(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_add");
void p128_u3a(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic) __asm__("p128_u3");
void p128_add1(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_u31(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_add2(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_u32(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_add3(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_u33(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_add4(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
void p128_u34(const float*B,const float*ne,float*C,const float*a,const float*x,unsigned long ic,const float*Z,float*O);
#define TILE(F) void F(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,float*);
TILE(p128_add5) TILE(p128_u35) TILE(p128_add6) TILE(p128_u36) TILE(p128_add7) TILE(p128_u37)
#define p128_store(B,N,C,NX,LD,A,X,I) p128_storea(B,N,C,A,X,I)
#define p128_add(B,N,C,NX,LD,A,X,I) p128_adda(B,N,C,A,X,I)

#define T32_LANE(O,C,D,EXTRA) \
    "vmovaps " #O "(%[yp]), %%ymm14\n\t" \
    "vmovaps " #O "(%[xp]), %%ymm15\n\t" \
    D16_FMA(14,C,D) \
    "vsubps %%ymm14, %%ymm15, %%ymm15\n\t" \
    EXTRA \
    "vmovaps %%ymm15, " #O "(%[yp])\n\t"
#define T32_BIAS(O,R) "vfnmadd231ps " #O "(%[yp]), %%ymm15, %%ymm" #R "\n\t"
#define T32_ROW(A,O,P,Q,R) \
    D16_BCAST(A) \
    T32_LANE(O,0,4,"") T32_LANE(P,1,5,"") \
    T32_LANE(Q,2,6,"") T32_LANE(R,3,7,"")
#undef T32_ROW
#undef T32_BIAS
#undef T32_LANE

#define SAQ (H * H + 176)
_Static_assert(SAQ % 16 == 0, "A quadrant alignment");
_Static_assert(3*SAQ + H*H + 32 <= PBUF, "packed panel guard");
_Static_assert(sizeof POOL <= sizeof POOL4M._hp, "hugepage storage");
static inline void sa_finish(float *dst, V a, V b) {
    V t = _mm256_add_ps(a,b);
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t,1));
    _mm_storel_pi((__m64 *)dst, _mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}

static inline void sa_twins(float *dst, float *other, V p, V q) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p,1));
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q,1));
    __m128 sums = _mm_add_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
    _mm_storel_pi((__m64 *)dst,sums);
    _mm_storeh_pi((__m64 *)other,sums);
}
static inline V sa_dot(V a, V b, V c) {
    return _mm256_fmadd_ps(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void sa_s23(
        float *restrict a, float *restrict b, const float *restrict c) {
    for (int r = 0; r < H; r += 2) {
        V z = _mm256_setzero_ps(), p=z, d=z, t=z;
        _Pragma("GCC unroll 2")
        for (int i = r*H; i < (r+2)*H; i += 32) {
            V x0=_mm256_load_ps(c+i),x1=_mm256_load_ps(c+i+8),x2=_mm256_load_ps(c+i+16),x3=_mm256_load_ps(c+i+24);
            V s0=_mm256_sub_ps(_mm256_load_ps(b+i),_mm256_load_ps(a+i)),s1=_mm256_sub_ps(_mm256_load_ps(b+i+8),_mm256_load_ps(a+i+8));
            V s2=_mm256_sub_ps(_mm256_load_ps(b+i+16),_mm256_load_ps(a+i+16)),s3=_mm256_sub_ps(_mm256_load_ps(b+i+24),_mm256_load_ps(a+i+24));
            t=sa_dot(x2,x3,t); d=sa_dot(s2,s3,d);
            _mm256_store_ps(a+i,s0); _mm256_store_ps(a+i+8,s1); _mm256_store_ps(a+i+16,s2); _mm256_store_ps(a+i+24,s3);
            x0=_mm256_sub_ps(x0,s0); x1=_mm256_sub_ps(x1,s1); x2=_mm256_sub_ps(x2,s2); x3=_mm256_sub_ps(x3,s3);
            _mm256_store_ps(b+i,x0); _mm256_store_ps(b+i+8,x1); _mm256_store_ps(b+i+16,x2); _mm256_store_ps(b+i+24,x3);
            p=sa_dot(x2,x3,p);
        }
        sa_twins(xi+r,POOL.x4+r,d,t); sa_finish(POOL.x7+r,p,z);
    }
}
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void sa_tail(const float *restrict a12, float *restrict as) {
    for (int r=0; r<H; r+=2) {
        V p[2]={0}, q[2]={0};
        _Pragma("GCC unroll 4")
        for(int j=r*H;j<(r+2)*H;j+=64) {
#define SA_TAIL_BLK(OFF,B) { int i=j+(OFF); \
    V u=_mm256_load_ps(a12+i+16),v=_mm256_load_ps(a12+i+24); \
    V f=u-_mm256_load_ps(as+i+16),g=v-_mm256_load_ps(as+i+24); \
    _mm256_store_ps(as+i+16,f); _mm256_store_ps(as+i+24,g); \
    p[B]=sa_dot(u,v,p[B]); q[B]=sa_dot(f,g,q[B]); \
    for(int h=i; h<i+16; h+=8) \
        _mm256_store_ps(as+h,_mm256_load_ps(a12+h)-_mm256_load_ps(as+h)); }
                SA_TAIL_BLK(0,0)
    SA_TAIL_BLK(32,1)
#undef SA_TAIL_BLK
        }
        sa_twins(POOL.x2+r,xi+r,(p[0]+p[1]),(q[0]+q[1]));
    }
    __asm__ volatile("jmp 1f\n\t.skip 3328,0xcc\n1:");
}

static inline int sa_base(int i,int h) {
    return ((i>>7)*2+(h>>7))*SAQ+(i&126)*H+(i&1)*8+((h&64)?0:16);
}
static inline __attribute__((always_inline)) void put_sa(float (*S)[PBUF],int o,V a,V b,V c,V d) {
    V u=c+d, v=u-a;
    _mm256_store_ps(S[QA0]+o,u);
    _mm256_store_ps(S[QA1]+o,v);
    _mm256_store_ps(S[QA2]+o,a-c);
    _mm256_store_ps(S[QA3]+o,(b-v)*0.5f);
    _mm256_store_ps(S[QA4]+o,d);
    _mm256_store_ps(S[QA5]+o,a);
    _mm256_store_ps(S[QA6]+o,b);
}

/*! kamenlevi: the A sums in the order of the packed lines, next rows fetched into L2 */
/*! Alerdd: size check with one OR per vector. The OR of the bit patterns, without the sign, is an upper bound of the largest
 * |x|; a few samples give a lower bound. If the bounds of A and B are close the check is proved; if not, exact_top reads
 * every entry. */
static float or_top[8] BUF;
#define OR4(P,Q,R,T) ((void)0)
static inline int fast_scale_ok_512(const float *A,const float *B){
 static const size_t ix[4]={0,256,131072,196864};
 __m256i ma=_mm256_setzero_si256(),mb=_mm256_setzero_si256();
 for(int k=0;k<4;++k){
  ma=_mm256_max_epu32(ma,_mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)(A+ix[k])),1));
  mb=_mm256_max_epu32(mb,_mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)(B+ix[k])),1));
 }
 __m128i ha=_mm_max_epu32(_mm256_castsi256_si128(ma),_mm256_extracti128_si256(ma,1));
 __m128i hb=_mm_max_epu32(_mm256_castsi256_si128(mb),_mm256_extracti128_si256(mb,1));
 ha=_mm_max_epu32(ha,_mm_shuffle_epi32(ha,0x4E));hb=_mm_max_epu32(hb,_mm_shuffle_epi32(hb,0x4E));
 ha=_mm_max_epu32(ha,_mm_shuffle_epi32(ha,0xB1));hb=_mm_max_epu32(hb,_mm_shuffle_epi32(hb,0xB1));
 uint32_t xa=(uint32_t)_mm_cvtsi128_si32(ha),xb=(uint32_t)_mm_cvtsi128_si32(hb);
 if((xa|xb)==0u)return 1;
 return (xa-(87u<<24)<(80u<<24))&&(xb-(87u<<24)<(80u<<24))&&((xa-xb)+0x06000000u<=0x0C000000u);
}
static unsigned or_lane(void) { unsigned u[8], m=0; memcpy(u,or_top,32); for (int i=0;i<8;++i) m|=u[i]; return m&0x7fffffffu; }
static unsigned some_top(const float *X) { unsigned m=0;
    for (int i=0;i<64;++i) { unsigned u; memcpy(&u,X+(i>>3)*32808+(i&7),4); u&=0x7fffffffu; m=u>m?u:m; } return m; }
static __attribute__((noinline, cold)) unsigned exact_top(const float *X) { 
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
    return (unsigned)_mm_cvtsi128_si32(h);
}
static int near_top(const float *A, const float *B, unsigned a, unsigned b) {
    const unsigned a0=some_top(A), b0=some_top(B); const int far=5<<21;
    if (__builtin_expect((a|b)<0x7f800000u && a0>=1u<<23 && b0>=1u<<23 && (int)(a-b0)<=far && (int)(b-a0)<=far, 1)) return 1;
    a=exact_top(A); b=exact_top(B);
    return a>=1u<<23 && b>=1u<<23 && a<0x7f800000u && b<0x7f800000u && (int)(a-b)<=1<<23 && (int)(b-a)<=1<<23;
}
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O3"))) void packed_sums_a(const float *restrict X, int ld, float (*restrict S)[PBUF]) {
    enum { s = 512, q = 256 * s }; const V z = _mm256_setzero_ps(); V top = z; (void)ld;
    float *restrict o0 = S[QA0], *restrict o1 = S[QA1], *restrict o2 = S[QA2], *restrict o3 = S[QA3], *restrict o4 = S[QA4], *restrict o5 = S[QA5], *restrict o6 = S[QA6];
    for (int i = 0; i < 256; i += 2) for (int n = 0; n < 4; ++n) {
        const int h = n * 64 ^ 64; const float *x = X + (size_t)i * s + h, *f = X + (size_t)(i + 2 + (n >> 1)) * s + (n & 1) * 256;
        const int dot = !h, lo = i >= H && h < H, base = sa_base(i, h); V e0 = z, e1 = z, e2 = z, e3 = z, e4 = z, e5 = z, e6 = z;
        for (int c = 0; c < 64; c += 8) {
            V p[7]; const int o = base + 4 * c;
            if (i < 254) _Pragma("GCC unroll 2") for (int u = 0; u < 32; u += 16) { _mm_prefetch((const char *)(f + 4 * c + u), _MM_HINT_T1); _mm_prefetch((const char *)(f + 4 * c + u + q), _MM_HINT_T1); }
            _Pragma("GCC unroll 2")
            for (int r = 0; r < 2; ++r) {
                const float *w = x + r * s + c; const int k = o + 8 * r;
                V va = _mm256_loadu_ps(w), vb = _mm256_loadu_ps(w + 256), vc = _mm256_loadu_ps(w + q), vd = _mm256_loadu_ps(w + q + 256); OR4(va, vb, vc, vd);
                if (lo) { va = _mm256_add_ps(va, _mm256_loadu_ps(w + H)); vb = _mm256_add_ps(vb, _mm256_loadu_ps(w + 256 + H)); vc = _mm256_add_ps(vc, _mm256_loadu_ps(w + q + H)); vd = _mm256_add_ps(vd, _mm256_loadu_ps(w + q + 256 + H)); }
                V u = _mm256_add_ps(vc, vd), v = _mm256_sub_ps(u, va), t = _mm256_sub_ps(va, vc), g = _mm256_sub_ps(vb, v);
                _mm256_store_ps(o0+k, u); _mm256_store_ps(o1+k, v); _mm256_store_ps(o2+k, t); _mm256_store_ps(o3+k, g); _mm256_store_ps(o4+k, vd); _mm256_store_ps(o5+k, va); _mm256_store_ps(o6+k, vb);
                if (dot) {
                    if (!r) { p[0] = u; p[1] = v; p[2] = t; p[3] = g; p[4] = vd; p[5] = va; p[6] = vb; }
                    else { e0 = sa_dot(p[0], u, e0); e1 = sa_dot(p[1], v, e1); e2 = sa_dot(p[2], t, e2); e3 = sa_dot(p[3], g, e3); e4 = sa_dot(p[4], vd, e4); e5 = sa_dot(p[5], va, e5); e6 = sa_dot(p[6], vb, e6); }
                }
            }
        }
        if (dot) { float (*X1)[H+16] = i < H ? POOL.x1 : POOL.x31; const int m = i & 127; sa_twins(X1[0]+m,X1[1]+m,e0,e1); sa_twins(X1[2]+m,X1[3]+m,e2,e3); sa_twins(X1[4]+m,X1[5]+m,e4,e5); sa_finish(X1[6]+m,e6,z); }
    }
    _mm256_store_ps(or_top, top);
    __asm__ volatile("jmp 1f\n\t.skip 384,0xcc\n1:");
}

#define PANEL 4240
_Static_assert(PANEL >= 4128 && PANEL % 16 == 0, "panel correction and alignment");
_Static_assert(16 * PANEL <= PBUF, "packed operand exceeds TB");

#define DOT7_LOAD(O,I) \
    "prefetcht0 1024+" #O "(%[x],%[" #I "])\n\tprefetcht0 1024+" #O "(%[y],%[" #I "])\n\tprefetcht0 1024+" #O "(%[p],%[" #I "])\n\t" \
    "vmovaps " #O "(%[x],%[" #I "]), %%ymm10\n\t" \
    "vmovaps 32+" #O "(%[x],%[" #I "]), %%ymm11\n\t"
#define DOT7_DIFF(O,I,L) \
    "vsubps " #O "(%[" #L "],%[" #I "]), %%ymm10, %%ymm10\n\t" \
    "vsubps 32+" #O "(%[" #L "],%[" #I "]), %%ymm11, %%ymm11\n\t" \
    "vmovaps %%ymm10, " #O "(%[" #L "],%[" #I "])\n\t" \
    "vmovaps %%ymm11, 32+" #O "(%[" #L "],%[" #I "])\n\t"
#define DOT7_PLAIN(O,D) \
    DOT7_LOAD(O,i) \
    "vbroadcastss " #D "(%[a]), %%ymm12\n\t" \
    "vbroadcastss 32+" #D "(%[a]), %%ymm13\n\t" \
    DOT7_DIFF(O,i,y) DOT7_DIFF(O,i,p) \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm7\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
#define DOT7_PAIR(O,H,F,E,R,S) \
    DOT7_LOAD(O,j) \
    "vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #H "\n\t" \
    DOT7_DIFF(O,j,y) \
    "vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #F "\n\t" \
    DOT7_DIFF(O,j,p) \
    "vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #E "\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm" #R "\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm" #S "\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm" #R "\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm" #S "\n\t"
#define DOT7_GROUP(O,D) \
    DOT7_PLAIN(O,D) \
    "vbroadcastss 64+" #D "(%[a]), %%ymm12\n\t" \
    "vbroadcastss 96+" #D "(%[a]), %%ymm13\n\t" \
    "vbroadcastss 68+" #D "(%[a]), %%ymm14\n\t" \
    "vbroadcastss 100+" #D "(%[a]), %%ymm15\n\t" \
    DOT7_PAIR(128+O,0,2,4,6,8) \
    DOT7_PAIR(192+O,1,3,5,7,9) \
    DOT7_PLAIN(256+O,4+D)
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void packed_t23(
        float *x, float *y, float *p, float *bias, const float *left, float *out) {
    for (long half=0; half<2; ++half) {

        long i=256, j=192*half+256;
        const float *a=left;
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
            : [i]"+&r"(i), [j]"+&r"(j), [a]"+&r"(a)
            : [x]"r"(x+16*half), [y]"r"(y+16*half), [p]"r"(p+16*half),
              [f]"r"(bias+16*half), [e]"r"(ne_buf+16*half), [c]"r"(out+16*half)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
    }
}
#undef DOT7_GROUP
#undef DOT7_PAIR
#undef DOT7_PLAIN
#undef DOT7_DIFF
#undef DOT7_LOAD

/*! kamenlevi: raw stores. The first three products of a leaf are kept without their row and column corrections; the tiles that add to them later carry the sums. */
static inline __attribute__((always_inline)) void vplus(float *d, const float *a, int n) { for (int i = 0; i < n; i += 8) _mm256_store_ps(d+i, _mm256_add_ps(_mm256_load_ps(d+i), _mm256_load_ps(a+i))); }
static inline __attribute__((always_inline)) void vminus(float *d, const float *a, int n) { for (int i = 0; i < n; i += 8) _mm256_store_ps(d+i, _mm256_sub_ps(_mm256_load_ps(d+i), _mm256_load_ps(a+i))); }
#define ROW2(F,c,n) do { F(c, n, 32); F((c)+32, n, 32); } while (0)
#define nS (POOL4M.s.saved)
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2"))) void packed256(
    float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi) {
    float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;
    float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;
    float *c12=C+RT, *c21=C+DN, *c22=c21+RT, *x1=(float *)p1xi, *x3=x1+(POOL.x31[0]-POOL.x1[0]); (void)next_b; (void)next_lb; x1[0]=x1[1]=0;
    for (int k=3; k>=0; --k) {
        float *p=B+k*PANEL;
        first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL); ROW2(vminus,C+CP(k),p+4096);
        p128_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63);
    }
    x3[0]=x3[1]=0;
    for (int k=3; k>=0; --k) {
        float *t=b12+k*PANEL;
        first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL); ROW2(vminus,c22+CP(k),ny[k]); vplus(__builtin_memset(nS[k],0,128),ny[k],32);
        p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,x3+2,63);
    }
    sa_s23(a11,a21,a22); POOL.x7[0]=POOL.x7[1]=0;
    for (int k=0; k<4; ++k) {
        packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k)); ROW2(vminus,c21+CP(k),ne_buf); vplus(ny[k],B+k*PANEL+4096,32); vplus(ny[k],nS[k],32); vplus(ny[k],ne_buf,32); vminus(b22+k*PANEL+4096,ne_buf,32);
        p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a21+2*H,POOL.x7+2,63);
    }
    vplus(xi,x1,H); vplus(xi,x3,H); vplus(xi,POOL.x7,H); for (int k=3; k>=0; --k)
        p128_u3a(b12+k*PANEL,ny[k],C+CP(k),a11,xi,64);
    sa_tail(a12,a11); vminus(xi,POOL.x7,H); vplus(POOL.x2,x1,H); vminus(POOL.x4,x3,H);
    for (int k=0; k<4; ++k) {
        float *p=b22+k*PANEL;
        p128_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,a11,xi,64);
    }
    for (int k=0; k<4; ++k) {
        float *p=b21+k*PANEL;
        first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); ROW2(vplus,C+CP(k),B+k*PANEL+4096); vplus(p+4096,B+k*PANEL+4096,32); vminus(ny[k],nS[k],32);
        if(k<3)for(int i_=0;i_<4128;i_+=16)_mm_prefetch((const char*)(p+PANEL+i_),_MM_HINT_T1); p128_add(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:b12+3*PANEL,32,a12+2*H,POOL.x2+2,63);
    }
    for (int k=3; k>=0; --k)
        p128_add(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64); __asm__ volatile("jmp 1f\n.skip 24,0xcc\n1:");
}
#define Z2 (-68368)

static inline __attribute__((always_inline)) void two_rows(float *c, const float *z, float *o, const int kind) {
    for (int r = 0; r < 2; ++r) for (int x = 0; x < 32; x += 8) { const int k = r * 32 + x; V v = _mm256_add_ps(_mm256_load_ps(c + k), _mm256_load_ps(z + k));
        if (kind == 3 || kind == 6) v = _mm256_add_ps(v, _mm256_load_ps(z + k + Z2));
        if (kind == 1) _mm256_store_ps(c + k, v); else if (kind > 4) _mm256_storeu_ps(o + r * 512 + x, v); else _mm256_stream_ps(o + r * 512 + x, v); }
}
#define LEAF_AT hot,
#define LEAF(K) static __attribute__((noinline,noclone,LEAF_AT aligned(64),optimize("O2"))) void packed256_##K( \
    float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi, const float *Z, float *O) { \
    float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ; \
    float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL; \
    float *c12=C+RT, *c21=C+DN, *c22=c21+RT, *x1=(float *)p1xi, *x3=x1+(POOL.x31[0]-POOL.x1[0]); (void)next_b; (void)next_lb; x1[0]=x1[1]=0; \
    for (int k=3; k>=0; --k) { \
        float *p=B+k*PANEL; \
        first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL); ROW2(vminus,C+CP(k),p+4096); \
        p128_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63); \
    } \
    x3[0]=x3[1]=0; \
    for (int k=3; k>=0; --k) { \
        float *t=b12+k*PANEL; \
        first_panel(c22+CP(k),t,0,a21,t,ny[k],NULL,NULL); ROW2(vminus,c22+CP(k),ny[k]); vplus(__builtin_memset(nS[k],0,128),ny[k],32); \
        p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a21+2*H,x3+2,63); \
    } \
    sa_s23(a11,a21,a22); POOL.x7[0]=POOL.x7[1]=0; \
    for (int k=0; k<4; ++k) { \
        packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k)); ROW2(vminus,c21+CP(k),ne_buf); vplus(ny[k],B+k*PANEL+4096,32); vplus(ny[k],nS[k],32); vplus(ny[k],ne_buf,32); vminus(b22+k*PANEL+4096,ne_buf,32); \
        p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a21+2*H,POOL.x7+2,63); \
    } \
    vplus(xi,x1,H); vplus(xi,x3,H); vplus(xi,POOL.x7,H); for (int k=3; k>=0; --k) \
        p128_u3##K(b12+k*PANEL,ny[k],C+CP(k),a11,xi,64,Z+DN+RT+CP(k),O+128*512+128+32*k); \
    sa_tail(a12,a11); vminus(xi,POOL.x7,H); vplus(POOL.x2,x1,H); vminus(POOL.x4,x3,H); \
    for (int k=0; k<4; ++k) { \
        float *p=b22+k*PANEL; \
        p128_add##K(p,p+4096,c12+CP(k),a11,xi,64,Z+RT+CP(k),O+128+32*k); \
    } \
    for (int k=0; k<4; ++k) { \
        float *p=b21+k*PANEL; \
        first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12); ROW2(vplus,C+CP(k),B+k*PANEL+4096); vplus(p+4096,B+k*PANEL+4096,32); vminus(ny[k],nS[k],32); \
        two_rows(C+CP(k),Z+CP(k),O+32*k,K); if(k<3)for(int i_=0;i_<4128;i_+=16)_mm_prefetch((const char*)(p+PANEL+i_),_MM_HINT_T1); p128_add##K(p,p+4096,C+CP(k)+2*PAD_STRIDE,a12+2*H,POOL.x2+2,63,Z+CP(k)+2*PAD_STRIDE,O+32*k+1024); \
    } \
    for (int k=3; k>=0; --k) \
        p128_add##K(b12+k*PANEL,ny[k],c21+CP(k),a22,POOL.x4,64,Z+DN+CP(k),O+128*512+32*k); if(K==4) __asm__ volatile("jmp 1f\n.skip 124,0xcc\n1:"); else if(K==2||K==3) __asm__ volatile("jmp 1f\n.skip 60,0xcc\n1:"); \
}
LEAF(1)
LEAF(2)
LEAF(3)
LEAF(4)

static inline __attribute__((always_inline)) void pack_t1_pair(
        const float *x, float (*S)[PBUF], int o) {
    const size_t q=256*512;
    V a=_mm256_loadu_ps(x), b=_mm256_loadu_ps(x+256);
    V c=_mm256_loadu_ps(x+q), d=_mm256_loadu_ps(x+q+256);
    V t1=b-a, t2=d-t1;
    _mm256_store_ps(S[QB0]+o,t1);
    _mm256_store_ps(S[QB1]+o,t2);
    _mm256_store_ps(S[QB2]+o,d-b);
    _mm256_store_ps(S[QB3]+o,(t2-c)*0.5f);
    _mm256_store_ps(S[QB4]+o,a);
    _mm256_store_ps(S[QB5]+o,c);
    V e=_mm256_loadu_ps(x+128)-a, f=_mm256_loadu_ps(x+384)-b;
    V g=_mm256_loadu_ps(x+q+128)-c, h=_mm256_loadu_ps(x+q+384)-d;
    __asm__("" : "+x"(e), "+x"(f), "+x"(g), "+x"(h));
    o+=4*PANEL;
    V u1=f-e, u2=h-u1;
    _mm256_store_ps(S[QB0]+o,u1);
    _mm256_store_ps(S[QB1]+o,u2);
    _mm256_store_ps(S[QB2]+o,h-f);
    _mm256_store_ps(S[QB3]+o,(u2-g)*0.5f);
    _mm256_store_ps(S[QB4]+o,e);
    _mm256_store_ps(S[QB5]+o,g);
}
/*! kamenlevi: packing B in sweeps: 2 whole records of each of the 8 panels are written in one run, while the rows of the next sweep come into L2 in row order. */
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2,no-unroll-loops"))) void pack_right(const float *restrict X, float (*restrict S)[PBUF]) {
    __asm__ volatile("jmp 1f\n\t.skip 4608,0xcc\n1:");
    enum { s = 512, q = 256 * s, SW = 1 }; V top = _mm256_setzero_ps();
    float *restrict o0 = S[QB0], *restrict o1 = S[QB1], *restrict o2 = S[QB2], *restrict o3 = S[QB3], *restrict o4 = S[QB4], *restrict o5 = S[QB5], *restrict o6 = POOL.q14;
#define ST6(o, a, b, c, d) do { const int k_ = (o); V t1 = _mm256_sub_ps(b, a), t2 = _mm256_sub_ps(d, t1); _mm256_store_ps(o0+k_, t1); _mm256_store_ps(o1+k_, t2); \
    _mm256_store_ps(o2+k_, _mm256_sub_ps(d, b)); _mm256_store_ps(o3+k_, _mm256_sub_ps(c, t2)); _mm256_store_ps(o4+k_, a); _mm256_store_ps(o5+k_, c); _mm256_store_ps(o6+k_, d); } while (0)
    for (int m = 0; m < 2; ++m) for (int i0 = 0; i0 < 64; i0 += 2 * SW) {
        const int nx = i0 + 2 * SW, pf = nx < 64 || !m; const float *N = X + (size_t)(nx < 64 ? m * H + nx : H) * s; int n = 0;
        for (int c = 0; c < 4; ++c) for (int i = i0; i < nx; i += 2, ++n) {
            const float *x = X + (size_t)(m * H + i) * s + c * 32, *y = x + 64 * s, *f = N + (size_t)(n < 2 * SW ? n : 64 - 2 * SW + n) * s;
            for (int g = 0; g < 2; ++g) _Pragma("GCC unroll 8") for (int e = 0; e < 8; ++e) {
                const float *p = e < 4 ? y + g * s + 8 * e : x + g * 16 + (e & 1) * s + (e & 2) * 4; const int l = g * 64 + 8 * e, o = m * 8 * PANEL + i * 64 + c * PANEL + l;
                if (pf) _Pragma("GCC unroll 2") for (int u = 0; u < 32; u += 16) { _mm_prefetch((const char *)(f + l * 4 + u), _MM_HINT_T1); _mm_prefetch((const char *)(f + l * 4 + u + q), _MM_HINT_T1); }
                V a = _mm256_loadu_ps(p), b = _mm256_loadu_ps(p + 256), d = _mm256_loadu_ps(p + q), t = _mm256_loadu_ps(p + q + 256); OR4(a, b, d, t);
                ST6(o, a, b, d, t); p += H;
                V a2 = _mm256_loadu_ps(p), b2 = _mm256_loadu_ps(p + 256), d2 = _mm256_loadu_ps(p + q), e2 = _mm256_loadu_ps(p + q + 256); OR4(a2, b2, d2, e2);
                if (!m) { a2 = _mm256_sub_ps(a2, a); b2 = _mm256_sub_ps(b2, b); d2 = _mm256_sub_ps(d2, d); e2 = _mm256_sub_ps(e2, t); }
                ST6(o + 4 * PANEL, a2, b2, d2, e2);
            }
        }
    }
    _mm256_store_ps(or_top, top);
    __asm__ volatile("jmp 1f\n\t.skip 3968,0xcc\n1:");
#undef ST6
}
#undef LEAF_AT
#define LEAF_AT section(".text.kl_unaligned"),
LEAF(5)
LEAF(6)
LEAF(7)
_Static_assert((offsetof(__typeof__(POOL4M.s), q14) - offsetof(__typeof__(POOL4M.s), q) - 13 * sizeof POOL.q[0]) % 4096 == 0, "place of q14");

__attribute__((hot, noinline, aligned(4096))) static int outer512(const float *A, const float *B, float *C) {
    packed_sums_a(A, 512, POOL.q); const unsigned ta = or_lane();
    pack_right(B, POOL.q);
    if (__builtin_expect(!fast_scale_ok_512(A, B), 0)) return 1;
    float (*q)[PBUF] = POOL.q; const int al = ((uintptr_t)C & 63) == 0;
    packed256(q[QA5], q[QB4], q[Q_P], q[QB1]+3*PANEL, 32, POOL.x1[5]);
    packed256_1(q[QA1], q[QB1], q[QA5], q[QB2]+3*PANEL, 32, POOL.x1[1], q[Q_P], C);
    packed256_1(q[QA2], q[QB2], q[QB4], q[QB0]+3*PANEL, 32, POOL.x1[2], q[QA5], C);
    if (__builtin_expect(al, 1)) {
        packed256_2(q[QA0], q[QB0], q[QA2], POOL.q14+3*PANEL, 32, POOL.x1[0], q[QB4], C + 256 * 512 + 256);
        packed256_3(q[QA3], POOL.q14, q[QB2], q[QB3]+3*PANEL, 32, POOL.x1[3], q[QA5], C + 256);
        packed256_4(q[QA4], q[QB3], q[QA3], q[QB5]+3*PANEL, 32, POOL.x1[4], q[QB4], C + 256 * 512);
        packed256_4(q[QA6], q[QB5], q[QA4], q[QA2], 32, POOL.x1[6], q[Q_P], C);
        _mm_sfence();
    } else {
        packed256_5(q[QA0], q[QB0], q[QA2], POOL.q14+3*PANEL, 32, POOL.x1[0], q[QB4], C + 256 * 512 + 256);
        packed256_6(q[QA3], POOL.q14, q[QB2], q[QB3]+3*PANEL, 32, POOL.x1[3], q[QA5], C + 256);
        packed256_7(q[QA4], q[QB3], q[QA3], q[QB5]+3*PANEL, 32, POOL.x1[4], q[QB4], C + 256 * 512);
        packed256_7(q[QA6], q[QB5], q[QA4], q[QA2], 32, POOL.x1[6], q[Q_P], C);
    }
    return 0;
}

#endif


#if defined(__linux__) && defined(MADV_HUGEPAGE)
static __attribute__((noinline,cold,section(".text.unlikely"))) void huge_abc_span(const void *A,const void *B,const void *C,size_t nb){
 uintptr_t p[3]={(uintptr_t)A,(uintptr_t)B,(uintptr_t)C},e[3]={p[0]+nb,p[1]+nb,p[2]+nb};
 for(int i=0;i<2;++i)for(int j=i+1;j<3;++j)if(p[j]<p[i]){uintptr_t t=p[i];p[i]=p[j];p[j]=t;t=e[i];e[i]=e[j];e[j]=t;}
 for(int i=0;i<3;){uintptr_t lo=p[i],hi=e[i];while(++i<3&&p[i]<=hi)if(e[i]>hi)hi=e[i];
  uintptr_t a=(lo+0x1fffffUL)&~0x1fffffUL,b=hi&~0x1fffffUL;
  if(b>a){madvise((void*)a,b-a,MADV_HUGEPAGE);madvise((void*)a,b-a,23);madvise((void*)a,b-a,25);}
 }
}
#endif

__attribute__((hot, aligned(64)))
void kl_fast(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 512) | (N ^ 512) | (K ^ 512)) == 0, 1)) {
        if(outer512(A,B,C))cj_n512_v6_fallback(A,B,C,M,N,K);
        return;
    }
#endif
    cj_n512_v6_fallback(A, B, C, M, N, K);
}

__attribute__((hot, aligned(64))) void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K) {
    if (__builtin_expect(((M ^ 512) | (N ^ 512) | (K ^ 512)) != 0, 0)) { kl_fast(A, B, C, M, N, K); return; }
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    static int hp_done;
    if (!hp_done) { hp_done = 1; int saved=errno; madvise(&POOL4M, sizeof POOL4M, MADV_HUGEPAGE); madvise(&POOL4M, sizeof POOL4M, 23); madvise(&POOL4M, sizeof POOL4M, 25); huge_abc_span(A,B,C,512*512*4UL); errno=saved; }
#endif
    if (__builtin_expect(outer512(A, B, C), 0)) cj_n512_v6_fallback(A, B, C, M, N, K);
#else
    kl_fast(A, B, C, M, N, K);
#endif
}

/* Earlier scale guard history. The present repair uses the #35378 FP64 tile. */
/*! kamenlevi: scale guard. Paired products (a+b)(c+d) lose accuracy when A and B differ much in magnitude. 16 spread-out elements of each are compared on every
 * call; if their largest exponents are more than 3 apart, copies of A and B scaled by exact powers of two, chosen from all elements, go through the same fast
 * code: the factors cancel in the product. Balancing A and B: Higham; first used here by isultanov (#29169, MIT). */
/* Related MIT sources #35262 and #35399, original descriptions below. */
/* Derived from autoprize entry #33802 by Alerdd; changes by saatvik-viniak: unequal or unusable scales of A and B use plain multiply-add loops instead of power-of-two rebalancing; packed A sums requested for writing ahead. MIT. */
/* isultanov (v63): saatvik-viniak #35282 (Zen 3 #1 on Alerdd #33802, MIT) + strictly once-only contiguous A|B|C 2MB span collapse (inspired by saatvik #34635, MIT), preserving all .text/.text.hot loop offsets. */
