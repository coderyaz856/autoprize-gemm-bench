/* C = A * B in single precision, 512 x 512. Wertyk.
 * Based on AutoPrize #33802 by Alerdd and the A packing loops of
 * #34635 by saatvik-viniak (both MIT). Credits follow.
 * Use Winograd pairs on all rows, including the first two. Form
 * five column corrections while replacing T1 and B11 by T2 and T3.
 * Finish the last two corrections in the pass that produces T4.
 * Bound both inputs during packing and use direct products on a
 * scale mismatch. Skip loop padding and bound the output prefetch.
 */
/* Derived from autoprize entry #29739 by saatvik-viniak; changes by saatvik-viniak: the scale check now reads every element of A and B inside the operand-sum passes, before any product runs; one-time huge-page hint for A, B and C. */
/* Derived from autoprize entry #27773 by saatvik-viniak (after #25181 SohaibAli9, #23933 tcb_dna, #23870 tugay); changes by saatvik-viniak: two-pass 4-row cmb_u3 + separated dot block in opa_raw; sums_a_raw keeps the first-consumed A sums temporal; sums_b_raw keeps the first-consumed B sums temporal; first A sum group temporal. Scale check before the paired products (as in #29318 by kamenlevi). */
/* Derived from autoprize entry #25181 by SohaibAli9 (N=1024); changes by saatvik-viniak: scratch slot order permuted, found by fresh-process timings on Zen 3. */
/* Derived from autoprize entry #25181 by SohaibAli9 (N=1024 on tugay #23870 / zmtrx #17645); changes by saatvik-viniak: the three 128-level product kernels rewritten as file-local functions with our own instruction order, combine written row by row with prefetch. */
/* Zen 3 SGEMM, N = 1024.
 * Changes by SohaibAli9 (MIT):
 * - Packed Winograd recursion: the 1024 and 512 level operand sums are written straight into the leaf's packed format, the
 *   512 level runs packed to packed and partly in place, and products stay packed until the last combine at each level.
 * - Outer product order P7, P5, P1, P6, P4, P3, P2, which needs 39 operand slots of 256 x 256.
 * - Slot order chosen so that few A, C and correction lines share an L1 set and way-predictor tag with the live B panel.
 * - Leaf loops without next-panel hints and with one 64-bit broadcast for both row corrections.
 * The 256 level engine (packed256_x1, packed_t23_x1, first panels) follows tugay #23870 on zmtrx #17645, and the leaf loops follow
 * tcb_dna #23933. sa_s312_x1 follows saatvik-viniak #16797. */
/* SPDX-License-Identifier: MIT
 * Derived from autoprize entries, all MIT-licensed:
 * tugay #23870/#12269/#5739/#5630; zmtrx #17645; Lexovian #16885/#14933/#6455;
 * tcb_dna #23933/#13254/#12357/#11847/#11220/#9129/#9058/#8983/#8691/#8540/#8467/#8401/#8290/#8230/#7829/#7360/#6991/#5892/
 *   #5821/#5762/#5635/#3515;
 * saatvik-viniak #16797/#11590/#11505/#9018/#7572/#7550/#5700/#3673;
 * apullin #14386/#13562/#11974/#9439/#8826/#8804/#7676/#7652/#5908/#5893/#5825/#5771/#5709/#5647/#5577;
 * CubeJerry #9088/#8507/#2311; zi7fa-agent #9081; antoine-olivier #6314; SohaibAli9 #22567. */
/* MIT License

Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
Copyright (c) 2026 the authors of the upstream entries credited above (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak,
apullin, CubeJerry, zi7fa-agent, antoine-olivier) and SohaibAli9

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

/*! kamenlevi: scale guard. Paired products (a+b)(c+d) lose accuracy when A and B differ much in magnitude. 16 spread-out elements of each are compared on every
 * call; if their largest exponents are more than 3 apart, copies of A and B scaled by exact powers of two, chosen from all elements, go through the same fast
 * code: the factors cancel in the product. Balancing A and B: Higham; first used here by isultanov (#29169, MIT). */
__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 3264,0xcc\n.text\n.p2align 12\n.skip 512,0xcc\n");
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
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (size_t i = 0; i < (size_t)M * (size_t)N; ++i) C[i] = 0.0f;
        return;
    }
    for (int i = 0; i < M; ++i) {
        float *c_row = C + (size_t)i * (size_t)N;
        for (int j = 0; j < N; ++j) c_row[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * (size_t)K + (size_t)k];
            const float *b_row = B + (size_t)k * (size_t)N;
            for (int j = 0; j < N; ++j) c_row[j] += a * b_row[j];
        }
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
#define PBUF 69136
_Static_assert(2*DN <= PBUF, "C panel guard");
#define BUF __attribute__((aligned(64)))
typedef __m256 V;

enum { Q_P=2, QA0=6, QA1=5, QA2=10, QA3=8, QA4=3, QA5=11, QA6=7, QB0=1, QB1=0, QB2=9, QB3=4, QB4=12, QB5=13 };
static union {
    struct {
        float Y[H / 32][4240] BUF;
        float Bp[H * 32 + 112] BUF;
        float xi[H + 8] BUF;
        float ne_buf[32] BUF;
        float ny[H / 32][32] BUF;
        float gap_As2[1024] BUF;
        float A_str2[H * H + 64] BUF;
        float gap_q[8192] BUF;
        float q[14][PBUF];
        float gap_s22[8192] BUF;
        float saved22[4][4240] BUF;
        float x1[7][H + 16] BUF;
        float x2[H+8] BUF, x4[H+8] BUF, x3[H+8] BUF, x7[H+8] BUF;
        float qpad[384] BUF;
        float q14[PBUF] BUF; /*! kamenlevi: B22 packed for product 4 */
    } s;
    char _hp[6291456];
} POOL4M __attribute__((aligned(2097152)));
#define POOL   (POOL4M.s)
#define xi     (POOL4M.s.xi)
#define ne_buf (POOL4M.s.ne_buf)
#define ny     (POOL4M.s.ny)
#define Bp     (POOL4M.s.Bp)
#define Y      (POOL4M.s.Y)
#define A_str2 (POOL4M.s.A_str2)

_Static_assert(PBUF % 16 == 0, "A panel alignment");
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
L(4,V-192)L(5,V-160)A3(6,3,5)A3(7,2,4)F(8,7,6)A(5,0,5)A(4,1,4)Lb(6,V-128)L(7,V-96)F(12,4,5)A3(4,2,6)A(5,3,7)F(9,4,5)Kd(4,W+0)K(5,W+32)A3(6,1,6) \
A(7,0,7)F(13,6,7)L3(6,V-256)F(10,4,6)F(14,5,6)L(6,V-224)F(11,4,6)F(15,5,6)L3(6,V-320)L3(7,V-288)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,V+64)L(5,V+96) \
A(6,1,4)A(4,2,4)A(7,3,5)A(5,0,5)F(14,6,5)L(5,V+128)A3(1,1,5)L(6,V+160)A3(3,3,6)A3(0,0,6)Kd(6,W+4)A(2,2,5)Ld(5,V-32)F(10,4,7)F(15,1,0)F(11,2,3) \
L3(3,V+32)L(1,V-64)K(4,W+36)K(0,Y+96)F(8,6,1)F(12,4,1)L(7,V+0)F(9,6,5)F(13,4,5)F(10,6,7)K(1,Y+100)K(2,Y+68)F(14,4,7)F(15,4,3)F(11,6,3)Kd(3,Y+64)
#define Ga(V,W,Y) \
L(4,V-192)L3(5,V-160)A3(6,1,4)A3(7,3,5)A(5,0,5)A3(4,2,4)F(12,4,5)Ld(4,V-128)L(5,V-96)F(8,6,7)A3(6,3,5)A3(7,1,4)F(9,7,6)A(5,0,5)K(6,W+0)K(7,W+32) \
A(4,2,4)F(13,4,5)L3(4,V-224)L(5,V-256)F(14,7,5)F(10,6,5)F(15,7,4)F(11,6,4)L3(4,V-288)L(5,V-320)F(8,6,5)F(12,7,5)F(13,7,4)F(9,6,4)Ld(4,V+96)A3(5,3,4) \
A3(4,0,4)Lb(6,V+64)A(7,1,6)A3(6,2,6)F(10,7,5)L(5,V+160)L3(7,V+128)A(1,1,7)A(3,3,5)A3(5,0,5)K(0,Y+96)F(14,6,4)A(2,2,7)L(4,V-64)F(11,1,3)F(15,2,5) \
Lb(2,V-32)K(3,W+4)K(5,W+36)L(6,V+0)K(1,Y+68)F(9,3,2)F(8,3,4)F(12,5,4)F(13,5,2)L(4,V+32)K(2,Y+100)F(10,3,6)F(15,5,4)F(11,3,4)F(14,5,6)K(3,Y+64)
#define Gz(V,W,Y) \
L3(4,V-192)L(5,V-160)A(6,1,4)A(7,0,5)A3(5,3,5)A3(4,2,4)F(12,6,7)Lb(6,V-128)Lb(7,V-96)F(8,4,5)A(4,2,6)A(5,3,7)F(9,4,5)K(4,W+0)K(5,W+32)A(6,1,6)A(7,0,7) \
F(13,6,7)L(6,V-256)F(14,5,6)F(10,4,6)L(6,V-224)F(15,5,6)F(11,4,6)L(6,V-320)L(7,V-288)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,V+96)Ld(5,V+64)A3(6,1,5) \
A(7,3,4)A3(4,0,4)A(5,2,5)F(14,6,4)L3(4,V+160)L(6,V+128)F(10,5,7)A(2,2,6)A(3,3,4)Lb(5,V-64)A(1,1,6)A3(4,0,4)K(0,Y+96)F(11,2,3)F(15,1,4)L(2,V-32) \
Ld(3,V+0)K(1,Y+100)K(4,W+36)Kd(6,W+4)F(9,6,2)F(8,6,5)F(12,4,5)F(13,4,2)L(5,V+32)K(2,Y+68)F(15,4,5)F(14,4,3)F(10,6,3)F(11,6,5)K(3,Y+64)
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
#define INU "prefetchw (%rbx)\nprefetchw 64(%rbx)\nprefetchw 127(%rbx)\nprefetchw 2048(%rbx)\nprefetchw 2112(%rbx)\nprefetchw 2175(%rbx)\n" INZ
#define PRZ "mov 8(%rsp),%r11\npush %rbx\nmov 24(%rsp),%rbx\n"
#define INZ "add $256,%r11\nadd $4096,%rbx\n"
#define POZ "pop %rbx\n"
#define XZ2 "-276544"
#define P128ADD(NM,PRE,FL,FS,INC,POP) ".p2align 7\n" NM ":\n" PRE \
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill " FL ",1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,68)K(2,100)K(3,64)"2:\n" \
Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 10,1,0x90\n3:\n" \
"prefetcht0 256(%rdx)\n"L3(4,1344)L3(5,1376)A(6,3,5)A3(7,0,5)A3(5,2,4)A3(4,1,4)F(8,4,6)L(4,1408)L3(6,1440)"prefetcht0 384(%rdx)\n"F(12,5,7)A(5,2,4) \
A3(7,0,6)A(6,3,6)A(4,1,4)F(13,5,7)L(5,1312)L(7,1280)F(9,4,6)Pb(8,0)Kd(4,24)Kd(6,56)F(11,4,5)F(10,4,7)F(15,6,5)L3(5,1248)F(14,6,7)L(7,1216)F(12,6,7) \
F(8,4,7)L(7,1632)F(9,4,5)A(4,3,7)F(13,6,5)L3(5,1600)A(6,1,5)"prefetcht0 448(%rdx)\n"F(10,6,4)L(4,1664)A(6,2,4)A(2,2,5)A3(5,1,4)L(1,1696)A3(4,0,7) \
A3(7,3,1)F(14,2,4)L(3,1504)L(2,1472)A(4,0,1)Kd(0,28)P3(12,128)K(1,60)F(8,0,2)P(13,160)P(14,192)F(12,1,2)L3(2,1568)F(15,6,4)L(4,1536)F(11,0,2)P(10,64) \
Pb(9,32)F(9,0,3)F(13,1,3)Nb(6,32)FS("{disp32} ",8,0,(%rdx),0,0)FS("",12,128,(%rdx),128,2048)N(3,0)F(10,0,4)FS("{vex3} {disp32} ",9,32,(%rdx),32,32)Nd(0,64)F(11,5,7)F(14,1,4)Xd(5,8)FS("{disp32} ",10,64,(%rdx),64,64)"prefetcht0 320(%rdx)\n"U(9,6,5) \
U(8,3,5)X(7,12)F(15,1,2)U(12,3,7)FS("",13,160,(%rdx),160,2080)FS("",14,192,(%rdx),192,2112)U3(10,0,5)P3(11,96)U3(14,0,7)N(4,96)U3(13,6,7)P(15,224)FS("{disp32} ",11,96,(%rdx),96,96)FS("",15,224,(%rdx),224,2144)U(15,4,7)U(11,4,5) \
"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n"INC "decl %r9d\njne 1b\n" POP "ret\n"
#define P128U3(NM,PRE,FL,FS,INC,POP) ".p2align 7\n" NM ":\n" PRE \
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1) \
"lea 136704(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill " FL ",1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)K(3,64)"2:\n" \
Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 1,1,0x90\n3:\n" \
"prefetchw 68672(%rdx)\n"L3(4,1344)A(5,1,4)L3(6,1376)A3(7,0,6)A(4,2,4)A3(6,3,6)F(12,5,7)F(8,4,6)L3(5,1440)L(7,1408)A(4,2,7)A(6,1,7)A(7,0,5)A(5,3,5) \
F(9,4,5)L(4,1216)K(5,24)F(13,6,7)K(6,56)L3(7,1280)F(10,5,7)F(14,6,7)F(12,6,4)F(8,5,4)L(7,1312)"prefetcht0 68672(%r10)\n"F(15,6,7)L3(4,1248)F(9,5,4) \
F(11,5,7)L3(5,1632)A3(7,3,5)F(13,6,4)L3(4,1600)A3(6,2,4)F(10,6,7)A(6,1,4)L3(7,1696)A3(4,3,7)A(3,0,7)K(7,28)A(0,0,5)K(5,60)F(14,6,0)L3(0,1664) \
"prefetcht0 68608(%r10)\n"A(6,2,0)F(11,6,4)L3(2,1536)A3(4,1,0)L3(6,1472)F(14,5,2)F(8,7,6)L3(0,1568)L3(1,1504)Pd(8,0)F(15,4,3)F(12,5,6)F(9,7,1) \
F(15,5,0)F(13,5,1)G(3,68352)G(4,68512)P(12,128)G(6,68384)A(1,3,8)"prefetcht0 68800(%r10)\n"F(10,7,2)G(5,68480)Q(8,0)A(2,3,8)Pb(9,32)FS("",2,68352,(%r10),0,0) \
"prefetcht0 68736(%r10)\n"A(3,5,12)A(2,6,9)Td(8,0)Q(9,32)Q(12,128)T(9,32)A(6,6,9)FS("",6,68384,(%r10),32,32)P(13,160)A(6,4,13)"prefetchw 68608(%rdx)\n"P(10,64) \
A(5,5,12)S3(3,68480)S(1,68352)F(11,7,0)"prefetchw 64(%rdx)\n"P(11,96)G(3,68416)Q(13,160)A(1,4,13)A(0,3,10)FS("",5,68480,(%r10),128,2048)S(0,68416)G(7,68448)T(12,128) \
Q(10,64)A(4,7,11)G(5,68544)"prefetcht0 576(%r10)\n"S(4,68448)Nb(0,32)Q(11,96)A(4,3,10)A(3,7,11)T(13,160)FS("",3,68448,(%r10),96,96)P(15,224)S(6,68512)FS("",1,68512,(%r10),160,2080) \
P3(14,192)Xd(7,12)G(3,68576)A(6,3,15)FS("",4,68416,(%r10),64,64)Q(15,224)X(1,8)"prefetcht0 320(%r10)\n"T(15,224)S3(2,68384)S3(6,68576)A(4,5,14)Nb(2,0)Q(14,192)U(8,2,1) \
A(6,5,14)Nd(5,96)U3(9,0,1)T(10,64)Td(11,96)S3(4,68544)U(12,2,7)U(13,0,7)Nd(4,64)U(11,5,1)A(2,3,15)T(14,192)U3(15,5,7)U3(14,4,7)U3(10,4,1)FS("",6,68544,(%r10),192,2112) \
FS("",2,68576,(%r10),224,2144)"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""add $256,%r10\n"INC "decl %r9d\njne 1b\n" POP "ret\n"
__asm__(".text\n"
".p2align 7\np128_store:\n"
"add $320,%rdi\n"O(8)O(12)O(9)O(13)O(10)O(14)O(11)O(15)".byte 0xe9\n.long 1f-.-4\n.fill 46,1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)"4:\n"Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 5,1,0x90\n3:\n"
L(4,1344)L(5,1376)A3(6,3,5)A3(7,2,4)F(8,7,6)A(5,0,5)A(4,1,4)L3(7,1440)Lb(6,1408)F(12,4,5)A3(4,2,6)A(5,3,7)F(9,4,5)Kd(4,24)K(5,56)A3(6,1,6)A(7,0,7)
F(13,6,7)L3(6,1280)F(10,4,6)F(14,5,6)L(6,1312)F(11,4,6)F(15,5,6)L3(6,1216)L3(7,1248)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,1600)L(5,1632)A(6,1,4)
A(4,2,4)A(7,3,5)A(5,0,5)F(14,6,5)L(5,1664)A3(1,1,5)L(6,1696)A3(3,3,6)A3(0,0,6)Kd(6,28)A(2,2,5)Ld(5,1504)F(10,4,7)F(15,1,0)F(11,2,3)L(1,1472)K(4,60)
L3(3,1568)K(0,224)F(8,6,1)F(12,4,1)L(7,1536)K(2,196)F(13,4,5)F(9,6,5)F(10,6,7)K(1,228)F(15,4,3)F(11,6,3)Kd(3,192)F(14,4,7)L(4,-14528)L(5,-14496)
"add $-14336,%rdi\n"A3(7,2,4)A3(6,3,5)S(8,0)A(5,0,5)M(8,7,6)"add $128,%rcx\n"A(4,1,4)Lb(6,-128)L(7,-96)S(12,128)"add $256,%rdx\n"M(12,4,5)A(5,3,7)
A3(4,2,6)"movl $8,%eax\n"S(9,-224)M(9,4,5)Kd(4,0)K(5,32)A3(6,1,6)A(7,0,7)S(13,-96)M(13,6,7)L3(6,-256)S(10,-192)M(10,4,6)S(14,-64)M(14,5,6)L(6,-224)
S(11,-160)M(11,4,6)S(15,-32)M(15,5,6)L3(6,-320)L3(7,-288)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)L3(4,64)L(5,96)A(7,3,5)A(6,1,4)A3(4,2,4)A(5,0,5)F(14,6,5)
L(5,128)A3(1,1,5)L(6,160)A3(3,3,6)A3(0,0,6)Kd(6,4)A(2,2,5)Ld(5,-32)F(10,4,7)F(15,1,0)F(11,2,3)L3(3,32)L(1,-64)K(4,36)K(0,104)F(8,6,1)F(12,4,1)L(7,0)
F(9,6,5)F(13,4,5)F(10,6,7)K(1,108)K(2,76)F(15,4,3)F(14,4,7)F(11,6,3)Kd(3,72)"decl %r9d\njne 4b\nret\n"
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
#define p128_u3(B,N,C,D,NX,LD) p128_u3a(B,N,C,A_str2,xi,64)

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
#define CLOB16 "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
#define ZXY(r) "vxorps %%xmm" #r ",%%xmm" #r ",%%xmm" #r "\n\t"
#define LDY(m,r) "vmovaps " m ",%%ymm" #r "\n\t"
#define STY(r,m) "vmovaps %%ymm" #r "," m "\n\t"
#define ADDY(a,b,c) "vaddps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define SUBY(a,b,c) "vsubps %%ymm" #a ",%%ymm" #b ",%%ymm" #c "\n\t"
#define SHUF_OP(r0,r1,t0,t1,op,d) "vshufps $0x88,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t0 "\n\tvshufps $0xdd,%%ymm" #r1 ",%%ymm" #r0 ",%%ymm" #t1 "\n\t" op " %%ymm" #t1 ",%%ymm" #t0 ",%%ymm" #d "\n\t"
#define HRED(r0,r1,t0,t1,t2,t3,p0,p1) "vextractf128 $1,%%ymm" #r0 ",%%xmm" #t0 "\n\tvaddps %%xmm" #t0 ",%%xmm" #r0 ",%%xmm" #t0 "\n\tvextractf128 $1,%%ymm" #r1 ",%%xmm" #t1 "\n\tvaddps %%xmm" #t1 ",%%xmm" #r1 ",%%xmm" #t1 "\n\tvshufps $0x88,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t2 "\n\tvshufps $0xdd,%%xmm" #t1 ",%%xmm" #t0 ",%%xmm" #t3 "\n\tvaddps %%xmm" #t3 ",%%xmm" #t2 ",%%xmm" #t2 "\n\tvmovlps %%xmm" #t2 ",(%[" #p0 "])\n\tvmovhps %%xmm" #t2 ",(%[" #p1 "])\n\t"

#define SAS_BLK(O) \
    LDY(#O "+64(%[c])",4) LDY(#O "+96(%[c])",5) LDY(#O "+64(%[b])",6) LDY(#O "+96(%[b])",7) \
    SHUF_OP(4,5,14,15,"vfmadd231ps",3) ADDY(4,6,8) ADDY(5,7,9) \
    LDY(#O "+64(%[a])",10) LDY(#O "+96(%[a])",11) SUBY(6,10,6) SUBY(7,11,7) \
    STY(6,#O "+64(%[b])") STY(7,#O "+96(%[b])") STY(8,#O "+64(%[a])") STY(9,#O "+96(%[a])") \
    SHUF_OP(6,7,14,15,"vfmadd231ps",0) SUBY(10,8,10) SUBY(11,9,11) \
    STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") \
    SHUF_OP(8,9,14,15,"vfmadd231ps",1) SHUF_OP(10,11,14,15,"vfmadd231ps",2) \
    LDY(#O "+0(%[b])",4) LDY(#O "+0(%[a])",5) LDY(#O "+32(%[b])",7) LDY(#O "+32(%[a])",8) \
    "vaddps " #O "+0(%[c]),%%ymm4,%%ymm6\n\tvaddps " #O "+32(%[c]),%%ymm7,%%ymm9\n\t" \
    SUBY(4,5,4) SUBY(7,8,7) STY(4,#O "+0(%[b])") STY(7,#O "+32(%[b])") STY(6,#O "+0(%[a])") STY(9,#O "+32(%[a])") \
    SUBY(5,6,6) SUBY(8,9,9) STY(6,#O "+0(%[as])") STY(9,#O "+32(%[as])")

static __attribute__((noinline,hot,aligned(64))) void sa_s312(float *restrict a, float *restrict b, const float *restrict c) {
    float *as = A_str2, *x7 = POOL.x7, *x3 = POOL.x3, *xp = xi, *x4 = POOL.x4;
    unsigned long rc = 64, kc = 0;
    __asm__ __volatile__(
        "jmp 1f\n\t.p2align 5\n\t1:\n\t" ZXY(0) ZXY(1) ZXY(2) ZXY(3)
        "movl $4,%k[kc]\n\tjmp 2f\n\t.p2align 6\n\t.nops 32\n\t2:\n\t"
        SAS_BLK(0) SAS_BLK(128)
        "addq $256,%[a]\n\taddq $256,%[b]\n\taddq $256,%[c]\n\taddq $256,%[as]\n\tdecl %k[kc]\n\tjnz 2b\n\t"
        HRED(0,1,4,5,6,7,x7,x3) HRED(2,3,4,5,6,7,xp,x4)
        "addq $8,%[x7]\n\taddq $8,%[x3]\n\taddq $8,%[xp]\n\taddq $8,%[x4]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
        : [a]"+&r"(a),[b]"+&r"(b),[c]"+&r"(c),[as]"+&r"(as),[x7]"+&r"(x7),[x3]"+&r"(x3),[xp]"+&r"(xp),[x4]"+&r"(x4),[rc]"+&r"(rc),[kc]"+&r"(kc)
        : : CLOB16);
}
#undef SAS_BLK

#define SAT_BLK(O, P, Q, M) \
    LDY(#O "+64(%[a])",8) LDY(#O "+96(%[a])",9) \
    "vsubps " #O "+64(%[as]),%%ymm8,%%ymm10\n\tvsubps " #O "+96(%[as]),%%ymm9,%%ymm11\n\t" \
    STY(10,#O "+64(%[as])") STY(11,#O "+96(%[as])") \
    SHUF_OP(8,9,12,13,M,P) SHUF_OP(10,11,14,15,M,Q) \
    LDY(#O "+0(%[a])",8) LDY(#O "+32(%[a])",9) \
    "vsubps " #O "+0(%[as]),%%ymm8,%%ymm8\n\tvsubps " #O "+32(%[as]),%%ymm9,%%ymm9\n\t" \
    STY(8,#O "+0(%[as])") STY(9,#O "+32(%[as])")

static __attribute__((noinline,hot,aligned(64))) void sa_tail(const float *restrict a12) {
    float *as = A_str2, *x2 = POOL.x2, *xp = xi;
    unsigned long rc = 64;
    __asm__ __volatile__(
        "jmp 1f\n\t.p2align 6\n\t.nops 32\n\t1:\n\t"
        SAT_BLK(0,0,4,"vmulps") SAT_BLK(128,1,5,"vmulps") SAT_BLK(256,2,6,"vmulps") SAT_BLK(384,3,7,"vmulps")
        SAT_BLK(512,0,4,"vfmadd231ps") SAT_BLK(640,1,5,"vfmadd231ps") SAT_BLK(768,2,6,"vfmadd231ps") SAT_BLK(896,3,7,"vfmadd231ps")
        ADDY(1,0,0) ADDY(3,2,2) ADDY(2,0,0) ADDY(5,4,4) ADDY(7,6,6) ADDY(6,4,4)
        HRED(0,4,8,9,10,11,x2,xp)
        "addq $1024,%[a]\n\taddq $1024,%[as]\n\taddq $8,%[x2]\n\taddq $8,%[xp]\n\tdecl %k[rc]\n\tjnz 1b\n\t"
        : [a]"+&r"(a12),[as]"+&r"(as),[x2]"+&r"(x2),[xp]"+&r"(xp),[rc]"+&r"(rc)
        : : CLOB16);
}
#undef SAT_BLK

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
#define OR4(P,Q,R,T) top=_mm256_or_ps(top,_mm256_or_ps(_mm256_or_ps(P,Q),_mm256_or_ps(R,T)))
static unsigned or_lane(void) { unsigned u[8], m=0; memcpy(u,or_top,32); for (int i=0;i<8;++i) m|=u[i]; return m&0x7fffffffu; }
static unsigned some_top(const float *X) { unsigned m=0;
    for (int i=0;i<64;++i) { unsigned u; memcpy(&u,X+(i>>3)*32808+(i&7),4); u&=0x7fffffffu; m=u>m?u:m; } return m; }
static __attribute__((noinline, cold)) unsigned exact_top(const float *X) { unsigned m=0;
    for (size_t i=0;i<(size_t)512*512;++i) { unsigned u; memcpy(&u,X+i,4); u&=0x7fffffffu; m=u>m?u:m; } return m; }
static int near_top(const float *A, const float *B, unsigned a, unsigned b) {
    const unsigned a0=some_top(A), b0=some_top(B); const int far=5<<21;
    if (__builtin_expect((a|b)<167u<<23 && a0>=87u<<23 && b0>=87u<<23 && (int)(a-b0)<=far && (int)(b-a0)<=far, 1)) return 1;
    a=exact_top(A); b=exact_top(B);
    return a>=87u<<23 && b>=87u<<23 && a<167u<<23 && b<167u<<23 && (int)(a-b)<=1<<23 && (int)(b-a)<=1<<23;
}
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O3"))) void packed_sums_a(const float *restrict X, int ld, float (*restrict S)[PBUF]) {
    enum { s = 512, q = 256 * s }; const V z = _mm256_setzero_ps(); V top = z; (void)ld;
    float *restrict o0 = S[QA0], *restrict o1 = S[QA1], *restrict o2 = S[QA2], *restrict o3 = S[QA3], *restrict o4 = S[QA4], *restrict o5 = S[QA5], *restrict o6 = S[QA6];
    for (int i = 0; i < 256; i += 2) for (int n = 0; n < 4; ++n) {
        const int h = n * 64 ^ 64; const float *x = X + (size_t)i * s + h, *f = X + (size_t)(i + 2 + (n >> 1)) * s + (n & 1) * 256;
        const int dot = i < H && !h, base = sa_base(i, h); V e0 = z, e1 = z, e2 = z, e3 = z, e4 = z, e5 = z, e6 = z;
        for (int c = 0; c < 64; c += 8) {
            V p[7]; const int o = base + 4 * c;
            if (i < 254) _Pragma("GCC unroll 2") for (int u = 0; u < 32; u += 16) { _mm_prefetch((const char *)(f + 4 * c + u), _MM_HINT_T1); _mm_prefetch((const char *)(f + 4 * c + u + q), _MM_HINT_T1); }
            _Pragma("GCC unroll 2")
            for (int r = 0; r < 2; ++r) {
                const float *w = x + r * s + c; const int k = o + 8 * r;
                V va = _mm256_loadu_ps(w), vb = _mm256_loadu_ps(w + 256), vc = _mm256_loadu_ps(w + q), vd = _mm256_loadu_ps(w + q + 256); OR4(va, vb, vc, vd);
                V u = _mm256_add_ps(vc, vd), v = _mm256_sub_ps(u, va), t = _mm256_sub_ps(va, vc), g = _mm256_sub_ps(vb, v);
                _mm256_store_ps(o0+k, u); _mm256_store_ps(o1+k, v); _mm256_store_ps(o2+k, t); _mm256_store_ps(o3+k, g); _mm256_store_ps(o4+k, vd); _mm256_store_ps(o5+k, va); _mm256_store_ps(o6+k, vb);
                if (dot) {
                    if (!r) { p[0] = u; p[1] = v; p[2] = t; p[3] = g; p[4] = vd; p[5] = va; p[6] = vb; }
                    else { e0 = sa_dot(p[0], u, e0); e1 = sa_dot(p[1], v, e1); e2 = sa_dot(p[2], t, e2); e3 = sa_dot(p[3], g, e3); e4 = sa_dot(p[4], vd, e4); e5 = sa_dot(p[5], va, e5); e6 = sa_dot(p[6], vb, e6); }
                }
            }
        }
        if (dot) { sa_twins(POOL.x1[0] + i, POOL.x1[1] + i, e0, e1); sa_twins(POOL.x1[2] + i, POOL.x1[3] + i, e2, e3); sa_twins(POOL.x1[4] + i, POOL.x1[5] + i, e4, e5); sa_finish(POOL.x1[6] + i, e6, z); }
    }
    _mm256_store_ps(or_top, top);
    __asm__ volatile("jmp 1f\n\t.skip 384,0xcc\n1:");
}

#define PANEL 4240
_Static_assert(PANEL >= 4128 && PANEL % 16 == 0, "panel correction and alignment");
_Static_assert(16 * PANEL <= PBUF, "packed operand exceeds TB");

#define VL _mm256_load_ps
#define VS _mm256_store_ps

/* Accumulate the five column corrections while replacing T1,B11 by T2,T3.
 * Each pair in the low half of K occupies two adjacent vectors. */
static __attribute__((noinline,hot,aligned(64))) void bias23(
        float *restrict x, float *restrict y, float *restrict z,
        float *restrict dest, float *restrict saved) {
    _Pragma("GCC unroll 1")
    for (int h=0;h<4;h+=2) {
        V e1[2]={0}, e3[2]={0}, e5[2]={0}, e6[2]={0}, e7[2]={0};
        _Pragma("GCC unroll 2")
        for (int i=0;i<4096;i+=128) {
            _Pragma("GCC unroll 2")
            for (int j=0;j<2;++j) {
                int p=i+32+64*((h+j)>>1)+16*((h+j)&1);
                V a=VL(x+p), b=VL(x+p+8), u=VL(y+p), v=VL(y+p+8);
                V c=VL(z+p), d=VL(z+p+8);
                e3[j]=_mm256_fnmadd_ps(a,b,e3[j]);
                e5[j]=_mm256_fnmadd_ps(u,v,e5[j]);
                e1[j]=_mm256_fnmadd_ps(c,d,e1[j]);
                u=a-u; v=b-v;
                VS(y+p,u); VS(y+p+8,v);
                e6[j]=_mm256_fnmadd_ps(u,v,e6[j]);
                c=u-c; d=v-d;
                VS(z+p,c); VS(z+p+8,d);
                e7[j]=_mm256_fnmadd_ps(c,d,e7[j]);
                _Pragma("GCC unroll 2")
                for (int t=i+8*(h+j);t<i+128;t+=64) {
                    V w=VL(x+t)-VL(y+t);
                    VS(y+t,w); VS(z+t,w-VL(z+t));
                }
            }
        }
        _Pragma("GCC unroll 2")
        for (int j=0;j<2;++j) {
            int k=8*(h+j);
            VS(x+4096+k,e3[j]-e7[j]);
            VS(z+4096+k,e1[j]);
            VS(saved+k,e5[j]);
            VS(dest+k,((e6[j]+e1[j])+e5[j])+e7[j]);
        }
    }
}

static __attribute__((noinline,hot,aligned(64))) void bias4(
        float *restrict x, float *restrict y, float *restrict col,
        const float *restrict saved, const float *restrict e1) {
    V a[4]={0}, b[4]={0};
    _Pragma("GCC unroll 2")
    for (int i=0;i<4096;i+=128) {
        _Pragma("GCC unroll 4")
        for (int j=0;j<4;++j) {
            int p=i+32+64*(j>>1)+16*(j&1);
            V u=VL(x+p), v=VL(x+p+8);
            a[j]=_mm256_fnmadd_ps(u,v,a[j]);
            u-=VL(y+p); v-=VL(y+p+8);
            b[j]=_mm256_fnmadd_ps(u,v,b[j]);
            VS(y+p,u); VS(y+p+8,v);
            _Pragma("GCC unroll 2")
            for (int t=i+8*j;t<i+128;t+=64) VS(y+t,VL(x+t)-VL(y+t));
        }
    }
    for (int j=0;j<4;++j) {
        VS(x+4096+8*j,a[j]+VL(e1+8*j));
        VS(col+8*j,b[j]-VL(saved+8*j));
    }
}
#undef VL
#undef VS
/*! kamenlevi: raw stores. The first three products of a leaf are kept without their row and column corrections; the tiles that add to them later carry the sums. */
static inline __attribute__((always_inline)) void vplus(float *d, const float *a, int n) { for (int i = 0; i < n; i += 8) _mm256_store_ps(d+i, _mm256_add_ps(_mm256_load_ps(d+i), _mm256_load_ps(a+i))); }
static inline __attribute__((always_inline)) void vminus(float *d, const float *a, int n) { for (int i = 0; i < n; i += 8) _mm256_store_ps(d+i, _mm256_sub_ps(_mm256_load_ps(d+i), _mm256_load_ps(a+i))); }
static float nS[4][32] BUF;
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2"))) void packed256(
    float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi) {
    float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;
    float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;
    float *c12=C+RT, *c21=C+DN, *c22=c21+RT; const float *x1=p1xi;
    for (int k=3; k>=0; --k) {
        float *p=B+k*PANEL;
        p128_store(p,p+4096,C+CP(k),k?p-PANEL:b12+3*PANEL,32,a11,p1xi,64);
    }
    sa_s312(a11,a21,a22);
    for (int k=3; k>=0; --k) {
        float *t=b12+k*PANEL;
        p128_store(t,ny[k],c22+CP(k),k?t-PANEL:b22,32,a11,POOL.x3,64);
    }
    for (int k=0; k<4; ++k) {
        bias23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],nS[k]);
        p128_store(B+k*PANEL,ny[k],c21+CP(k),k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a21,POOL.x7,64);
    }
    vplus(xi,x1,H); vplus(xi,POOL.x3,H); vplus(xi,POOL.x7,H); for (int k=3; k>=0; --k)
        p128_u3(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:a12,32);
    sa_tail(a12); vminus(xi,POOL.x7,H); vplus(POOL.x2,x1,H); vminus(POOL.x4,POOL.x3,H);
    for (int k=0; k<4; ++k) {
        float *p=b22+k*PANEL;
        p128_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,A_str2,xi,64);
    }
    for (int k=0; k<4; ++k) {
        float *p=b21+k*PANEL;
        bias4(p,b12+k*PANEL,ny[k],nS[k],B+k*PANEL+4096);
        p128_add(p,p+4096,C+CP(k),k<3?p+PANEL:b12+3*PANEL,32,a12,POOL.x2,64);
    }
    for (int k=3; k>=0; --k)
        p128_add(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64);
}
#define LEAF_AT hot,
#define LEAF(K) static __attribute__((noinline,noclone,LEAF_AT aligned(64),optimize("O2"))) void packed256_##K( \
    float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi, const float *Z, float *O) { \
    float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ; \
    float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL; \
    float *c12=C+RT, *c21=C+DN, *c22=c21+RT; const float *x1=p1xi;  \
    for (int k=3; k>=0; --k) { \
        float *p=B+k*PANEL; \
        p128_store(p,p+4096,C+CP(k),k?p-PANEL:b12+3*PANEL,32,a11,p1xi,64); \
    } \
    sa_s312(a11,a21,a22); \
    for (int k=3; k>=0; --k) { \
        float *t=b12+k*PANEL; \
        p128_store(t,ny[k],c22+CP(k),k?t-PANEL:b22,32,a11,POOL.x3,64); \
    } \
    for (int k=0; k<4; ++k) { \
        bias23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],nS[k]); \
        p128_store(B+k*PANEL,ny[k],c21+CP(k),k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a21,POOL.x7,64); \
    } \
    vplus(xi,x1,H); vplus(xi,POOL.x3,H); vplus(xi,POOL.x7,H); for (int k=3; k>=0; --k) \
        p128_u3##K(b12+k*PANEL,ny[k],C+CP(k),A_str2,xi,64,Z+DN+RT+CP(k),O+128*512+128+32*k); \
    sa_tail(a12); vminus(xi,POOL.x7,H); vplus(POOL.x2,x1,H); vminus(POOL.x4,POOL.x3,H); \
    for (int k=0; k<4; ++k) { \
        float *p=b22+k*PANEL; \
        p128_add##K(p,p+4096,c12+CP(k),A_str2,xi,64,Z+RT+CP(k),O+128+32*k); \
    } \
    for (int k=0; k<4; ++k) { \
        float *p=b21+k*PANEL; \
        bias4(p,b12+k*PANEL,ny[k],nS[k],B+k*PANEL+4096); \
        p128_add##K(p,p+4096,C+CP(k),a12,POOL.x2,64,Z+CP(k),O+32*k); \
    } \
    for (int k=3; k>=0; --k) \
        p128_add##K(b12+k*PANEL,ny[k],c21+CP(k),a22,POOL.x4,64,Z+DN+CP(k),O+128*512+32*k); \
}
LEAF(1)
LEAF(2)
LEAF(3)
LEAF(4)

/*! kamenlevi: packing B in sweeps: 2 whole records of each of the 8 panels are written in one run, while the rows of the next sweep come into L2 in row order. */
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2,no-unroll-loops"))) void pack_right(const float *restrict X, float (*restrict S)[PBUF]) {
    __asm__ volatile("jmp 1f\n\t.skip 4608,0xcc\n1:");
    enum { s = 512, q = 256 * s, SW = 2 }; V top = _mm256_setzero_ps();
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
    __asm__ volatile("jmp 1f\n\t.skip 3840,0xcc\n1:");
#undef ST6
}
#undef LEAF_AT
#define LEAF_AT section(".text.kl_unaligned"),
LEAF(5)
LEAF(6)
LEAF(7)
_Static_assert((offsetof(__typeof__(POOL4M.s), q14) - offsetof(__typeof__(POOL4M.s), q) - 13 * sizeof POOL.q[0]) % 4096 == 0, "place of q14");
__attribute__((hot, noinline, aligned(4096))) static int outer512(const float *A, const float *B, float *C) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    static int hp_done;
    if (!hp_done) { hp_done = 1; madvise(&POOL4M, sizeof POOL4M, MADV_HUGEPAGE); madvise(&POOL4M, sizeof POOL4M, 23); madvise(&POOL4M, sizeof POOL4M, 25); }
#endif
    packed_sums_a(A, 512, POOL.q); const unsigned ta = or_lane();
    pack_right(B, POOL.q);
    if (__builtin_expect(!near_top(A, B, ta, or_lane()), 0)) return 1;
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


__attribute__((hot, aligned(64)))
void challenge_gemm(const float *restrict A, const float *restrict B, float *restrict C,
                    int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (M == 512 && N == 512 && K == 512 && !outer512(A, B, C)) return;
#endif
    cj_n512_v6_fallback(A, B, C, M, N, K);
}
