/* Instruction order of the repeated tile moved by a timed search (coderyaz856, Dec 30, 2026), on Akemi, MIT, 2026. Derived from the N=32 entry #41131 by OpenAI Codex and Cinna Davis (itself built on SohaibAli9 #40407 and every entry credited below).
 * Same arithmetic, guard and fallbacks. New: instruction order and register names of the hot blocks, searched on Zen 3 with paired timings
 * over random L1D way states and a sequential test, so only moves that win on average over those states are kept. All notices below are kept. */
/* MIT. OpenAI Codex and Cinna Davis. Based on SohaibAli9, https://autoprize.org/api/submission?id=40407
 * Request 12 in-bounds A cache lines during the first tile, ahead of the row corrections. Use register-tiled double-precision repairs. Prefetch ablation suggested by saatvik-viniak #40760, MIT. */
/* SohaibAli9, Wave 35, MIT. Derived from SohaibAli9 n32_w24_tail (Wave 24) and all entries credited below. Bit-identical output, same guard and repair.
 * - The row sums sit in reversed pair order and are read upwards, so the read past the last pair stays inside C. No compare and conditional move per tile.
 * - The last 2x32 tile is written out after the loop. It leaves out the row corrections for a next pair and does the guard test's arithmetic instead.
 * - New instruction order and register names in the first and the last tile, timed in whole public calls on Milan. */
/* SohaibAli9, Wave 24, MIT. Derived from SohaibAli9 n32_compact (Wave 21) and the credited #35929 / #34266 / #34409 loop.
 * Same arithmetic, guard and FP64 repair, bit-identical output. First tile and repeated tile: new instruction order and
 * register names, plus three-byte VEX encodings (the {vex3} marks) that move op-cache line breaks. Found by patching the
 * running kernel inside whole public calls on Milan. The loop still covers 47 cache lines and its cmp+jne share one line.
 * All licenses and credits below are kept. */
/* SohaibAli9, Wave 21. Keep the 12 Wave 8 A hints, short size checks
 * and deferred correction guard. Use #35929 descending order and the
 * #34266 / #34409 / #35929 loop on a 64-byte boundary. The code section
 * needs only 128-byte alignment. Compared with Violet_Turner #35365
 * via #34707. All credited upstream sources are MIT licensed. */
/* SohaibAli9: Use a 128-byte aligned code section. */
/* SohaibAli9 Wave 21, derived from Wave 8, #34266 and #29809 (MIT).
 * Compared with isultanov #34409. Direction: fixed descending as in tcb_dna #35929.
 * Repeated tile: tcb_dna #35929, loop offset 0x1380. FP64 rectangular fallback.
 * Retain the Wave 8 correction guard.
 * Historical notes follow. */
/* SPDX-License-Identifier: MIT
 * tcb_dna. Derived from or crediting these autoprize entries: Alerdd #29402; apullin #6973 #11995 #13743; kamenlevi
 * #30116; karnati praveen #21751; RoaringRagnar #10850 #11641; saatvik-viniak #2522 #3044 #10956 #14040 #16930 #29809;
 * SohaibAli9 #22119 #34266; tcb_dna #3180 #9090 #13537 #13884 #26078; tugay #2418; zmtrx #17221. Kernels derived from
 * entry #13743 by apullin must keep a header naming it.
 * Copyright (c) 2026 AutoPrize contributors
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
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
/* Wave 8 by SohaibAli9 (Pod I1). N=32 AVX2/FMA 8-pair Winograd kernel on compact single-path layout.
 * - Re-scheduled the 541-op 2x32 loop body by on-chip timing search on AMD EPYC Milan (Zen 3).
 * - Placed the loop at page offset 0x1398 (mod 64 = 24) so the backedge cmp+jne stays inside one
 *   64-byte cache line for macro-fusion (fixing the 0x1e3f/0x1f3f 64B split) and fits in 47 lines.
 * - Replaced imulq $1,%r9,%r11 + addq %rcx,%r11 with leaq (%rcx,%r9),%r11 and marked cold paths
 *   __attribute__((cold)) to keep fallback code out of the hot .text region.
 * Derived from SohaibAli9 Wave 5 / Wave 4 (MIT, all upstream notices preserved below). */
/* SohaibAli9. Invert the branch so a descending walk falls through,
 * shorten all three size checks, place the entry at byte 128 of a page
 * and keep the repeated tile at byte 948 of the next page. */
/* Wave 5 by SohaibAli9. One copy of the first tile and one shared loop,
 * following the compact layout of #29809 by saatvik-viniak and our Wave 7 pure loop.
 * All alignments use the former Wave 4 aligned path with vmovups, in-place
 * corrections and three guard vectors in the red zone. No stack frame.
 * The old notes on separate paths and guards describe earlier versions. */
/* w4-g by SohaibAli9. The w050 kernel below with a cheaper scale guard when B and C are 32-byte aligned. Ablation on Zen 3 showed that
 * the guard's cost was the wait for late vector results before the 16-tile loop, not its arithmetic. So the last row-sum vector is
 * kept from its register instead of being reloaded after its store, partial results go to the red zone (this path makes no call
 * while they are live), and the only test runs after the loop has left. The test itself is new: four sums per lane are squared
 * and added, for all 32 row and all 32 column sums. The call goes to n32_recheck_and_fallback unless every lane lies in [2^-16, 2^16),
 * so NaN, infinity, very small and very large sums, and any large mismatch between A and B all take the slow path. Tiles, slow path
 * and the arithmetic of the paths for unaligned B or C are unchanged. The notes of w050 and older follow; what they say of the
 * guard's limits and place now holds for the unaligned paths only. */
/* w050 by SohaibAli9. The w049 guard, split in two when B and C are 32-byte aligned. The maxima over the 32 row sums and
 * 32 column sums are taken by ops spread through the row-correction block, which runs once, at places found by timing on Zen 3.
 * One vector goes to the red zone, and the last steps and the tests run after the loop has returned. Done in one piece before
 * the loop, the guard cost about 2% of a call. Both tiles are unchanged, and so are the limits, the slow path and the paths for
 * unaligned B or C. Results are bit-identical to w049. The notice of w049 follows; its remark on where the guard sits now holds
 * for the unaligned paths only. */
/* w049 fast guard, by SohaibAli9. The w045 kernel below with a scale guard. Winograd pairs lose accuracy when A and B differ
 * much in scale, through the products a_s*a_t and b_s*b_t. The guard compares the largest of all 32 row correction sums with the
 * largest of all 32 column correction sums. It runs once per call, after the first tile, and adds nothing to either tile. For aligned
 * B and C it sits out of line, so all code up to the end of the loop keeps its w045 bytes and offsets. It reads only the finished
 * sums, not A or B. If either maximum is outside [1e-24, 1e24], or they
 * differ by more than 64x, n32_recheck_and_fallback takes the exact maxima of A and B and if needed computes C in double precision.
 * The sums are signed. If one row of A or one column of B is far larger than all the rest, its only sum can cancel by chance and hide
 * it (seen in about 1 of 10,000 random calls at 1000x). A mismatch of the whole matrices would need all 32 sums to cancel.
 * The correction-sum test follows saatvik-viniak #29809 (MIT), which compares one sum of each kind. */
/* Private w045. The w043 kernel with a cheaper first tile. Paths, stack use, row corrections and the repeated tile are those of w043.
 * - Column corrections: each Winograd pair of the first tile visits the four column blocks in an order that starts with the two blocks the
 *   pair before it ended with. Those two sums stay in registers over the plain columns in between. This saves 14 loads and 14 stores
 *   and the wait for store forwarding. Products and the order of pairs in each sum are unchanged.
 * - Twelve prefetches of A are back (w043 had none, w042 had 30), for operands in the L2 or L3 cache.
 * - The order of the first tile and the row corrections was searched again on Milan.
 * - The first tile adds the column correction once, at its end. The largest error seen stays near 3e-6 for inputs in [-1,1].
 * - With B and C on 32-byte boundaries the walk direction is chosen by a predicted branch.
 * - B off a 32-byte boundary: the first tile also stores each B row it loads into a 64-byte aligned stack copy, which the other 15
 *   tiles read. Only C off: B is read in place and only the corrections move to the stack. These paths use 4,488 bytes of stack. */
/* Changes by SohaibAli9. N=32 AVX2/FMA, eight Winograd pairs, complete call
 * scheduled by measurement on Zen 3.
 * Derived from saatvik-viniak #16930 / #14040 through SohaibAli9's V6 N=32
 * file, which follows zmtrx #17221, apullin #13743 and karnati #21751.
 * Related work includes tcb_dna #13884 and #13537, apullin #11995,
 * champ_n32_v5/v6, RoaringRagnar #11641 and #10850, and
 * saatvik-viniak #10956. Earlier MIT notices follow.
 *
 * Changes in this version:
 * - The first row pair has its own copy of the 2x32 tile. It accumulates the
 *   column corrections from the B rows it has already loaded, so there is no
 *   separate pass over B, and adds them at its end as the later tiles do.
 * - Row corrections are computed after the first tile.
 * - The loop is entered by a jump over the alignment padding, so no NOPs are
 *   executed there.
 * - The order of all instructions in both tiles was searched with timed runs
 *   of the complete call. Register names follow from the order. In the loop
 *   tile the order of additions into each output element is that of #16930.
 * - Loop tile: columns 10 and 11 of its second row of A are fetched by one
 *   vbroadcastsd and split with vmovsldup/vmovshdup, then the loop order was
 *   searched again. Its arithmetic is unchanged.
 * - Row corrections: the first and last reduction steps use one shuffle and one
 *   blend in place of two shuffles. The sums and their order are unchanged. The
 *   order of the first tile and corrections was then searched again with the
 *   loop tile fixed.
 */
/*
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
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
/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 AutoPrize contributors
 * Based on #9090 by tcb_dna and #6973 by apullin, following
 * tugay (#2418), saatvik-viniak (#2522, #3044) and tcb_dna (#3180).
 */
#pragma GCC optimize("O3,fast-math")
#include <stddef.h>
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
/* Short forms for the last tile. */
#define Bd(o,r) "vbroadcastss " #o "(%rdi),%ymm" #r "\n"
#define La(o,r) "vmovups " #o "(%rax),%ymm" #r "\n"
#define F(a,b,c) "vfmadd231ps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define La3(o,r) "{vex3} vmovups " #o "(%rax),%ymm" #r "\n"
#define Ls(o,r) "vmovups " #o "(%rsi),%ymm" #r "\n"
#define U(a,b,c) "vsubps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define U3(a,b,c) "{vex3} vsubps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define Ls3(o,r) "{vex3} vmovups " #o "(%rsi),%ymm" #r "\n"
#define x_uax(o,r) "vmovups " #o "(%rax),%ymm" #r "\n"
#define x_usi(o,r) "vmovups " #o "(%rsi),%ymm" #r "\n"
#define x_bdi(o,r) "vbroadcastss " #o "(%rdi),%ymm" #r "\n"
#define x_m(a,b,c) "vmulps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x_f(a,b,c) "vfmadd231ps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x_s(a,b,c) "vsubps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x_wcx(r,o) "vmovups %ymm" #r "," #o "(%rcx)\n"
#define x_u9(o,r) "vmovups " #o "(%r9),%ymm" #r "\n"
#define x_a(a,b,c) "vaddps %ymm" #a ",%ymm" #b ",%ymm" #c "\n"
#define x_ucx(o,r) "vmovups " #o "(%rcx),%ymm" #r "\n"
#define x_wsp(r,o) "vmovups %ymm" #r "," #o "(%rsp)\n"
#define x_b8(o,r) "vbroadcastss " #o "(%r8),%ymm" #r "\n"
#define x_wdx(r,o) "vmovups %ymm" #r "," #o "(%rdx)\n"
#define x_usp(o,r) "vmovups " #o "(%rsp),%ymm" #r "\n"
__asm__(

".text\n.p2align 7\n.skip 123,0x90\n.Lrect:\njmp n32_fallback\n.globl challenge_gemm\n.type challenge_gemm,@function\n"
"challenge_gemm:\ncmpl $32,%ecx\njne .Lrect\ncmpl $32,%r8d\njne .Lrect\ncmpl $32,%r9d\njne .Lrect\nleaq 992(%rsi),%rax\n"
"leaq 128(%rdi),%r9\naddq $2944,%rsi\nleaq 128(%rdx),%rcx\n"x_uax(64,12)"addq $3968,%rdi\n"x_usi(-896,10)".Ltmp0:\n"
x_uax(96,11)x_bdi(32,8)"addq $3968,%rdx\nleaq -128(%rcx),%r8\n"x_bdi(-64,9)x_uax(32,13)x_bdi(-96,14)x_m(13,8,15)
x_uax(224,0)x_bdi(64,1)x_uax(128,2)x_m(2,14,7)x_m(11,14,5)x_bdi(36,4)x_m(2,8,3)x_m(12,8,2)x_m(12,14,12)x_m(13,14,13)
x_uax(192,6)x_uax(160,14)x_m(11,8,11)x_bdi(-92,8)x_f(8,14,13)x_f(6,4,2)x_f(14,4,15)x_f(4,0,11)x_f(8,0,5)x_uax(256,14)
x_f(8,6,12)x_f(14,8,7)x_f(14,4,3)x_bdi(-128,14)x_bdi(0,8)x_uax(-992,0)x_s(9,0,4)x_s(10,14,6)x_f(6,4,13)x_s(10,8,6)
x_s(1,0,4)x_m(0,10,10)x_f(4,6,15)x_uax(-960,0)x_usi(-864,6)x_s(6,14,4)x_wcx(10,0)x_s(9,0,10)x_f(10,4,12)x_m(0,6,10)
x_s(1,0,0)x_usi(-832,4)x_s(6,8,6)x_f(6,0,2)x_wcx(10,32)x_uax(-928,10)x_s(4,14,0)x_s(9,10,6)x_f(6,0,5)x_s(1,10,0)
x_s(4,8,6)x_f(6,0,11)x_m(4,10,10)x_uax(-896,0)x_usi(-800,6)x_s(1,0,1)"prefetcht0 3200(%r9)\n"x_s(6,8,8)x_s(9,0,9)
x_bdi(4,4)x_s(6,14,14)x_f(14,9,7)x_f(8,1,3)x_uax(384,8)x_uax(416,9)x_uax(448,14)x_bdi(-84,1)x_m(0,6,6)x_f(1,14,12)
x_f(1,9,13)x_bdi(44,0)x_f(0,14,2)x_f(0,9,15)x_uax(480,9)x_uax(512,14)x_f(9,0,11)x_f(9,1,5)x_f(14,0,3)x_f(14,1,7)
x_uax(288,9)x_bdi(40,14)x_bdi(-88,1)x_f(14,9,15)x_f(1,9,13)x_uax(320,9)x_f(9,1,12)x_bdi(68,0)x_f(9,14,2)x_f(1,8,7)
x_uax(352,9)x_f(14,8,3)"prefetcht0 192(%r9)\n"x_f(9,1,5)x_uax(-800,8)"{vex3} vmovups -704(%rsi),%ymm1\n"x_f(9,14,11)
x_s(1,4,9)x_s(0,8,14)x_f(14,9,11)x_bdi(-60,9)x_f(1,8,10)x_bdi(-124,14)x_s(1,14,1)x_s(9,8,8)x_f(8,1,5)x_wcx(10,64)
x_usi(-672,10)x_uax(-768,8)x_f(8,10,6)x_s(10,14,1)x_wcx(6,96)x_s(9,8,6)x_f(6,1,7)x_s(0,8,8)x_s(10,4,10)
"prefetcht0 2944(%r9)\n"x_uax(-864,1)x_f(10,8,3)x_usi(-768,10)x_s(0,1,8)x_s(10,4,6)x_f(6,8,15)x_s(10,14,8)x_s(9,1,6)
"vfmadd213ps (%rcx),%ymm10,%ymm1\n"x_f(6,8,13)x_usi(-736,10)x_uax(-832,8)x_uax(576,6)x_s(10,4,4)x_s(0,8,0)x_f(0,4,2)
x_bdi(72,0)x_s(10,14,14)x_uax(704,4)x_s(9,8,9)x_f(9,14,12)x_uax(672,9)x_bdi(-76,14)
"vfmadd213ps 32(%rcx),%ymm10,%ymm8\n"x_bdi(52,10)x_f(10,4,2)x_f(14,9,13)x_f(14,4,12)x_f(10,9,15)x_bdi(48,9)
x_uax(768,4)x_f(4,14,7)x_f(4,10,3)"prefetcht0 320(%r9)\n"x_uax(736,4)x_f(4,10,11)x_f(4,14,5)x_uax(544,10)x_f(10,9,15)
x_bdi(-80,14)x_uax(640,4)x_f(4,14,7)x_f(14,10,13)x_bdi(-56,10)x_f(9,6,2)x_f(14,6,12)x_bdi(-120,6)x_f(4,9,3)
x_uax(608,4)x_f(4,9,11)x_uax(-736,9)x_f(4,14,5)"{vex3} vmovups -640(%rsi),%ymm14\n"x_f(14,9,1)x_wcx(1,0)x_s(0,9,1)
x_s(10,9,9)x_s(14,6,4)x_f(4,9,13)x_bdi(8,9)x_s(14,9,14)x_usi(-608,4)x_f(14,1,15)x_uax(-704,14)x_f(14,4,8)x_wcx(8,32)
x_s(4,9,1)x_s(4,6,8)x_s(10,14,4)x_s(0,14,14)"prefetcht0 2688(%r9)\n"x_f(4,8,12)x_usi(-576,8)x_uax(-672,4)x_f(14,1,2)
x_s(10,4,14)x_s(8,6,1)x_f(1,14,5)x_s(0,4,14)x_s(8,9,1)"vfmadd213ps 64(%rcx),%ymm8,%ymm4\n"x_uax(-640,8)x_f(1,14,11)
x_usi(-544,14)x_s(10,8,10)x_uax(992,1)x_s(0,8,0)x_s(14,6,6)"vfmadd213ps 96(%rcx),%ymm14,%ymm8\n"x_s(14,9,9)
x_bdi(-68,14)x_f(6,10,7)x_uax(928,10)x_f(9,0,3)x_bdi(76,9)x_f(10,14,13)x_uax(1024,0)x_bdi(60,6)x_f(14,1,5)x_f(6,1,11)
x_uax(960,1)"prefetcht0 3008(%r9)\n"x_f(1,14,12)x_f(1,6,2)x_f(6,0,3)x_bdi(56,1)x_f(6,10,15)x_bdi(-72,10)x_f(0,14,7)
x_uax(800,14)x_uax(832,6)x_f(14,10,13)x_f(14,1,15)x_f(6,10,12)x_uax(864,14)x_f(6,1,2)x_bdi(-52,0)x_f(14,10,5)
x_f(14,1,11)x_uax(896,14)x_f(14,1,3)x_f(14,10,7)x_usi(-448,10)x_uax(-544,14)x_bdi(12,6)x_f(14,10,4)x_wcx(4,64)
x_s(0,14,1)x_s(9,14,14)x_s(10,6,4)x_f(4,14,11)x_bdi(-116,14)"prefetcht0 2432(%r9)\n"x_s(10,14,10)x_uax(-512,4)
x_f(10,1,5)x_usi(-416,10)x_s(10,14,1)x_f(10,4,8)x_wcx(8,96)x_s(0,4,8)x_s(10,6,10)x_s(9,4,4)x_f(8,1,7)x_f(4,10,3)
x_uax(-608,10)x_s(0,10,8)x_usi(-512,1)x_s(1,14,4)x_f(4,8,13)x_usi(-480,8)x_s(9,10,4)
"vfmadd213ps (%rcx),%ymm1,%ymm10\n"x_s(1,6,1)x_s(8,14,14)x_f(1,4,15)"{vex3} vmovups -576(%rax),%ymm1\n"x_s(8,6,6)
x_s(0,1,0)x_usi(256,4)x_s(9,1,9)"vfmadd213ps 32(%rcx),%ymm8,%ymm1\n"x_f(0,14,12)x_usi(160,8)"prefetcht0 896(%r9)\n"
x_bdi(96,14)x_bdi(-32,0)x_f(9,6,2)x_usi(128,9)x_bdi(16,6)x_f(14,8,2)x_f(0,8,12)"{vex3} vmovups 192(%rsi),%ymm8\n"
x_f(9,0,13)x_f(9,14,15)x_f(8,0,5)x_f(8,14,11)x_usi(224,8)x_bdi(100,9)x_f(8,0,7)x_f(8,14,3)x_bdi(80,8)x_usi(352,14)
x_bdi(-28,0)x_f(9,4,15)x_f(0,4,13)x_usi(288,4)x_f(4,0,12)x_f(0,14,7)x_f(4,9,2)x_usi(320,4)x_f(4,0,5)x_f(4,9,11)
x_uax(-480,0)x_f(14,9,3)x_usi(-384,9)x_s(8,0,4)x_s(9,6,14)"prefetcht0 2176(%r9)\n"x_f(14,4,15)x_bdi(-48,14)x_f(9,0,10)
x_bdi(-112,4)x_s(14,0,0)x_s(9,4,9)x_f(9,0,13)x_wcx(10,0)x_usi(-352,10)x_uax(-448,9)x_s(14,9,0)x_f(9,10,1)x_wcx(1,32)
x_s(10,4,1)x_s(10,6,10)x_f(1,0,12)x_s(8,9,9)x_uax(-416,1)x_usi(-320,0)x_f(9,10,2)x_s(8,1,9)x_s(0,6,10)x_f(10,9,11)
x_s(0,4,10)x_s(14,1,9)"vfmadd213ps 64(%rcx),%ymm0,%ymm1\n"x_f(9,10,5)x_bdi(104,10)x_uax(-384,9)"prefetcht0 960(%r9)\n"
x_usi(-288,0)x_s(8,9,8)x_s(0,4,4)x_s(14,9,14)x_s(0,6,6)x_f(14,4,7)x_bdi(-108,14)x_bdi(-24,4)x_f(6,8,3)x_usi(576,8)
"{vex3} vmovups 384(%rsi),%ymm6\nvfmadd213ps 96(%rcx),%ymm0,%ymm9\n"x_usi(480,0)x_f(6,10,15)x_f(0,10,3)x_f(0,4,7)
x_usi(416,0)x_f(0,10,2)x_f(6,4,13)x_f(0,4,12)x_usi(448,6)x_usi(512,0)x_f(6,4,5)x_usi(544,4)x_f(6,10,11)x_bdi(-20,10)
x_f(10,0,13)x_f(10,4,12)x_bdi(108,6)x_f(6,4,2)x_usi(608,4)x_f(6,8,11)x_f(10,8,5)x_f(6,0,15)x_f(4,6,3)
"prefetcht0 1920(%r9)\n"x_bdi(-44,8)x_f(4,10,7)x_uax(-288,10)"{vex3} vmovups -192(%rsi),%ymm0\n"x_s(0,14,4)x_s(8,10,6)
x_f(6,4,5)x_bdi(20,6)x_f(0,10,1)x_bdi(84,4)x_s(4,10,10)x_s(0,6,0)x_f(0,10,11)x_wcx(1,64)x_usi(-160,10)x_uax(-256,1)
x_f(1,10,9)x_s(10,14,0)x_wcx(9,96)x_s(8,1,9)x_s(10,6,10)"prefetcht0 1984(%r9)\n"x_s(4,1,1)x_f(1,10,3)x_f(9,0,7)
x_uax(-352,10)x_usi(-256,9)x_s(8,10,0)x_s(9,14,1)x_f(1,0,13)x_s(4,10,0)"vfmadd213ps (%rcx),%ymm9,%ymm10\n"
x_uax(-320,1)x_s(9,6,9)x_f(9,0,15)x_s(8,1,8)x_usi(-224,9)x_s(4,1,0)x_uax(-224,4)x_s(9,6,6)x_f(6,0,2)x_usi(672,0)
x_s(9,14,14)"vfmadd213ps 32(%rcx),%ymm9,%ymm1\n"x_usi(736,9)x_bdi(88,6)x_f(14,8,12)x_bdi(-16,8)x_bdi(112,14)
x_f(14,0,2)x_f(8,0,12)x_usi(640,0)x_f(0,14,15)x_f(0,8,13)x_usi(704,0)x_f(8,9,7)x_f(0,8,5)x_usi(768,8)x_f(0,14,11)
x_f(14,9,3)x_usi(800,14)x_bdi(-12,9)x_bdi(116,0)x_f(0,8,15)x_f(0,14,2)x_f(9,8,13)x_usi(832,8)x_f(9,14,12)x_usi(864,14)
x_f(14,9,7)x_f(14,0,3)x_bdi(24,14)x_f(8,0,11)x_f(8,9,5)x_usi(-128,8)x_s(6,4,0)x_s(8,14,9)x_f(9,0,15)x_bdi(-104,9)
x_bdi(-40,0)x_f(8,4,10)x_s(0,4,4)x_wcx(10,0)x_s(8,9,10)x_f(10,4,13)x_usi(-96,10)x_s(10,9,8)x_uax(-192,4)x_f(4,10,1)
x_wcx(1,32)x_s(6,4,1)x_s(0,4,4)x_s(10,14,10)x_f(4,8,12)x_f(10,1,2)x_usi(-64,10)x_uax(-160,8)x_s(10,9,1)x_s(0,8,4)
x_f(4,1,5)x_s(6,8,1)x_s(10,14,4)"vfmadd213ps 64(%rcx),%ymm10,%ymm8\n"x_f(4,1,11)x_usi(-32,10)x_uax(-128,1)x_usi(992,4)
x_s(6,1,6)x_s(10,14,14)x_s(10,9,9)x_s(0,1,0)"vfmadd213ps 96(%rcx),%ymm10,%ymm1\n"x_f(0,9,7)x_f(14,6,3)x_bdi(-8,10)
x_usi(896,9)x_bdi(120,14)x_usi(928,0)x_f(9,10,13)x_f(0,10,12)x_f(14,9,15)x_usi(1024,9)x_usi(960,6)x_f(10,4,7)
x_f(6,10,5)x_f(0,14,2)x_f(6,14,11)x_usi(64,10)x_bdi(-4,0)x_f(14,4,3)x_usi(1056,14)x_usi(1088,6)x_bdi(124,4)x_f(0,9,13)
x_f(14,0,12)x_f(4,9,15)x_f(6,0,5)x_f(4,14,2)x_bdi(92,9)x_usi(1120,14)x_f(4,6,11)x_f(14,0,7)x_uax(-32,0)x_bdi(-100,6)
x_f(14,4,3)x_bdi(-36,14)x_f(0,10,8)x_s(10,6,4)x_wcx(8,64)x_s(14,0,8)x_f(8,4,5)x_bdi(28,8)x_s(10,8,10)x_s(9,0,0)
x_f(0,10,11)x_uax(0,10)x_usi(96,4)x_s(14,10,0)x_f(4,10,1)x_s(9,10,10)x_wcx(1,96)x_s(4,6,1)x_f(1,0,7)x_s(4,8,0)
x_uax(-96,1)x_f(0,10,3)x_usi(0,10)x_s(10,8,4)x_s(9,1,0)x_f(0,4,15)x_s(14,1,0)x_s(10,6,4)x_f(4,0,13)x_uax(-64,0)
x_usi(32,4)x_s(14,0,14)x_s(4,8,8)x_s(4,6,6)x_s(9,0,9)"vfmadd213ps 32(%rcx),%ymm4,%ymm0\n"x_f(9,8,2)
"vfmadd213ps (%rcx),%ymm10,%ymm1\n"x_u9(3840,10)x_f(6,14,12)x_wcx(0,32)x_u9(3456,8)x_u9(3584,9)x_u9(3712,14)
"vmulps 3776(%r9),%ymm14,%ymm14\nvmulps 3904(%r9),%ymm10,%ymm10\nvmulps 3520(%r9),%ymm8,%ymm8\nvmulps 3648(%r9),%ymm9,%ymm9\n"
"vshufps $78,%ymm10,%ymm14,%ymm0\nvblendps $204,%ymm10,%ymm14,%ymm10\nvblendps $204,%ymm9,%ymm8,%ymm14\nvshufps $78,%ymm9,%ymm8,%ymm8\n"
x_a(0,10,10)x_a(14,8,8)"vshufps $136,%ymm8,%ymm10,%ymm9\nvshufps $221,%ymm8,%ymm10,%ymm14\n"x_a(14,9,10)x_u9(3328,14)
x_u9(2944,8)"vmulps 3008(%r9),%ymm8,%ymm8\n"x_u9(3072,9)"vmulps 3392(%r9),%ymm14,%ymm14\n"x_u9(3200,0)
"vmulps 3136(%r9),%ymm9,%ymm9\nvmulps 3264(%r9),%ymm0,%ymm0\nvblendps $204,%ymm14,%ymm0,%ymm6\nvblendps $204,%ymm9,%ymm8,%ymm4\n"
"vshufps $78,%ymm9,%ymm8,%ymm8\nvshufps $78,%ymm14,%ymm0,%ymm9\n"x_a(6,9,9)x_a(4,8,8)
"vshufps $221,%ymm8,%ymm9,%ymm14\nvshufps $136,%ymm8,%ymm9,%ymm8\n"x_wcx(1,0)x_a(14,8,8)
"vperm2f128 $33,%ymm8,%ymm10,%ymm9\n"x_u9(512,14)"vblendps $240,%ymm8,%ymm10,%ymm10\n"x_u9(768,8)x_u9(640,0)
x_a(10,9,10)x_u9(384,9)x_wcx(10,-128)
"vmulps 576(%r9),%ymm14,%ymm10\nvmulps 448(%r9),%ymm9,%ymm9\nvshufps $78,%ymm10,%ymm9,%ymm1\nvmulps 832(%r9),%ymm8,%ymm8\n"
"vmulps 704(%r9),%ymm0,%ymm0\nvshufps $78,%ymm8,%ymm0,%ymm6\nvblendps $204,%ymm8,%ymm0,%ymm8\n"x_u9(-128,4)x_u9(0,14)
"vblendps $204,%ymm10,%ymm9,%ymm10\n"x_u9(256,9)x_a(6,8,8)
"vmulps -64(%r9),%ymm4,%ymm6\nvmulps 320(%r9),%ymm9,%ymm9\nvmulps 64(%r9),%ymm14,%ymm14\n"x_u9(128,0)
"vmulps 192(%r9),%ymm0,%ymm0\nvblendps $204,%ymm9,%ymm0,%ymm4\nvshufps $78,%ymm9,%ymm0,%ymm9\nvblendps $204,%ymm14,%ymm6,%ymm0\n"
"vshufps $78,%ymm14,%ymm6,%ymm14\n"x_a(1,10,10)x_a(4,9,9)x_a(0,14,14)
"vshufps $221,%ymm10,%ymm8,%ymm0\nvshufps $136,%ymm10,%ymm8,%ymm10\nvshufps $221,%ymm14,%ymm9,%ymm8\nvshufps $136,%ymm14,%ymm9,%ymm9\n"
x_a(8,9,8)x_a(0,10,10)x_u9(2816,9)x_u9(2560,14)
"vperm2f128 $33,%ymm8,%ymm10,%ymm6\nvblendps $240,%ymm8,%ymm10,%ymm10\nvmulps 2880(%r9),%ymm9,%ymm9\nvmulps 2624(%r9),%ymm14,%ymm14\n"
x_u9(2688,1)x_u9(2304,4)"vmulps 2752(%r9),%ymm1,%ymm8\n"x_a(6,10,10)
"vblendps $204,%ymm9,%ymm8,%ymm6\nvshufps $78,%ymm9,%ymm8,%ymm8\n"x_u9(2432,9)
"vmulps 2496(%r9),%ymm9,%ymm9\nvblendps $204,%ymm14,%ymm9,%ymm0\n"x_a(6,8,8)"vshufps $78,%ymm14,%ymm9,%ymm9\n"
x_u9(1792,1)x_a(0,9,9)x_wcx(10,-32)"vshufps $221,%ymm9,%ymm8,%ymm14\nvshufps $136,%ymm9,%ymm8,%ymm8\n"x_u9(2176,9)
"vmulps 2240(%r9),%ymm9,%ymm9\nvmulps 2368(%r9),%ymm4,%ymm10\n"x_u9(1920,0)x_u9(2048,6)x_a(14,8,8)
"vshufps $78,%ymm10,%ymm9,%ymm4\nvmulps 2112(%r9),%ymm6,%ymm14\nvblendps $204,%ymm10,%ymm9,%ymm10\nvmulps 1984(%r9),%ymm0,%ymm9\n"
"vmulps 1856(%r9),%ymm1,%ymm0\n"x_u9(1408,1)"vshufps $78,%ymm14,%ymm9,%ymm6\nvblendps $204,%ymm14,%ymm9,%ymm9\n"
x_u9(1664,14)x_a(4,10,10)x_a(6,9,9)
"vmulps 1728(%r9),%ymm14,%ymm14\nvshufps $136,%ymm9,%ymm10,%ymm6\nvshufps $221,%ymm9,%ymm10,%ymm10\nvshufps $78,%ymm0,%ymm14,%ymm9\n"
x_u9(1536,4)x_a(6,10,10)"vperm2f128 $33,%ymm10,%ymm8,%ymm6\nvblendps $240,%ymm10,%ymm8,%ymm10\n"x_a(6,10,10)
x_u9(1152,8)x_u9(1280,6)
"vmulps 1600(%r9),%ymm4,%ymm4\nvblendps $204,%ymm0,%ymm14,%ymm14\nvmulps 1472(%r9),%ymm1,%ymm1\n"x_a(14,9,9)
x_wcx(10,-96)"vblendps $204,%ymm4,%ymm1,%ymm10\nvshufps $78,%ymm4,%ymm1,%ymm14\n"x_a(10,14,10)x_u9(896,14)
"vmulps 1216(%r9),%ymm8,%ymm8\nvmulps 960(%r9),%ymm14,%ymm14\nvshufps $136,%ymm10,%ymm9,%ymm0\nvshufps $221,%ymm10,%ymm9,%ymm10\n"
x_u9(1024,9)"vmulps 1088(%r9),%ymm9,%ymm9\nvmulps 1344(%r9),%ymm6,%ymm1\nvblendps $204,%ymm1,%ymm8,%ymm6\n"
x_a(0,10,10)x_ucx(96,0)
"vshufps $78,%ymm1,%ymm8,%ymm8\nvshufps $78,%ymm9,%ymm14,%ymm1\nvblendps $204,%ymm9,%ymm14,%ymm9\n"x_a(6,8,8)
x_ucx(0,14)x_a(1,9,9)"vshufps $136,%ymm9,%ymm8,%ymm1\nvshufps $221,%ymm9,%ymm8,%ymm8\n"x_a(1,8,8)
"vblendps $240,%ymm8,%ymm10,%ymm9\nvperm2f128 $33,%ymm8,%ymm10,%ymm10\nmovq $-256,%r9\n"x_a(9,10,10)x_ucx(32,6)
"movq $8,%r10\n"x_wcx(10,-64)x_wsp(10,-104)x_b8(0,10)x_b8(4,9)x_a(10,14,1)x_a(0,10,8)x_a(1,13,13)x_a(7,8,8)x_a(0,9,1)
x_ucx(64,4)x_wdx(8,-32)x_a(6,10,7)x_a(1,3,3)x_a(9,14,1)x_a(6,9,8)x_a(1,15,15)x_a(7,12,12)x_a(4,9,9)x_wdx(12,-96)
x_a(2,8,12)x_a(4,10,10)x_ucx(-32,8)x_m(8,8,8)x_wdx(13,-128)x_ucx(-128,2)x_a(9,11,11)x_f(2,2,8)x_wdx(15,0)x_wdx(12,32)
x_a(5,10,12)x_ucx(-96,7)x_m(6,6,1)x_wdx(3,96)x_m(14,14,5)x_wdx(12,-64)x_wdx(11,64)x_f(0,0,1)x_f(4,4,5)
"addq %r9,%rdx\naddq %r10,%r8\n"x_f(7,7,8)"addq %r9,%rdi\n"x_wsp(8,-72)x_b8(0,9)x_a(1,5,3)x_b8(4,15)x_a(15,14,12)
x_a(4,9,10)x_a(0,9,11)"vpaddd .Ltmp1(%rip),%ymm3,%ymm1\n"x_wsp(1,-40)x_a(9,14,8)x_a(6,9,9)x_a(6,15,13)x_a(4,15,14)
x_a(0,15,15)"jmp .Ltmp2\n.org challenge_gemm+4864,204\n.Ltmp2:\n"x_bdi(32,0)x_uax(32,1)x_uax(96,3)x_uax(160,4)
x_bdi(-96,5)x_uax(64,2)x_f(2,5,9)x_f(5,1,8)x_bdi(64,6)x_f(1,0,12)x_uax(128,1)x_f(2,0,13)x_bdi(-64,2)x_uax(-992,7)
x_f(1,5,11)x_f(3,0,14)x_f(5,3,10)x_f(1,0,15)x_uax(224,0)x_bdi(-92,1)x_bdi(36,3)x_f(1,4,8)x_uax(192,5)x_f(3,4,12)
x_f(5,1,9)x_bdi(0,4)x_f(1,0,10)x_f(3,0,14)x_f(5,3,13)x_uax(256,0)x_f(0,1,11)x_usi(-896,1)x_bdi(-128,5)x_f(0,3,15)
x_s(1,5,0)x_s(1,4,1)x_s(6,7,3)x_f(3,1,12)x_usi(-864,1)x_uax(-960,3)x_s(2,7,7)x_f(7,0,8)x_s(2,3,0)x_s(6,3,3)x_s(1,4,7)
x_s(1,5,1)x_f(7,3,13)x_f(1,0,9)x_uax(-928,0)x_usi(-832,1)x_s(1,5,3)x_s(2,0,7)x_f(7,3,10)x_uax(-896,3)
"vbroadcastsd 40(%rdi),%ymm7\n"x_s(1,4,1)x_s(6,0,0)x_f(0,1,14)x_usi(-800,0)x_s(0,5,1)x_s(2,3,2)x_uax(416,5)x_s(0,4,0)
x_s(6,3,3)"vmovshdup %ymm7,%ymm4\n"x_f(3,0,15)x_bdi(-84,6)x_f(2,1,11)x_uax(288,0)x_uax(448,1)x_f(4,5,12)x_f(6,5,8)
x_bdi(68,2)x_f(1,4,13)x_f(1,6,9)x_uax(480,1)x_f(1,6,10)x_uax(512,3)x_f(3,6,11)x_f(1,4,14)x_uax(320,1)x_f(3,4,15)
x_bdi(-60,4)x_uax(-864,3)x_bdi(-88,5)x_uax(352,6)"vmovsldup %ymm7,%ymm7\n"x_f(5,0,8)x_f(7,0,12)x_f(7,1,13)x_f(5,1,9)
x_uax(384,0)x_usi(-768,1)x_f(7,6,14)x_f(6,5,10)x_f(0,5,11)x_f(0,7,15)x_bdi(4,0)x_bdi(-124,5)x_s(4,3,6)x_s(2,3,3)
x_s(1,5,7)x_s(1,0,1)x_f(7,6,8)x_f(1,3,12)x_uax(-832,1)x_usi(-736,3)x_s(4,1,7)x_s(2,1,1)x_s(3,0,6)x_s(3,5,3)x_f(6,1,13)
x_f(3,7,9)x_usi(-704,1)x_uax(-800,3)x_s(4,3,6)x_s(1,5,7)x_f(7,6,10)x_usi(-672,6)x_uax(-768,7)x_s(2,3,3)x_s(1,0,1)
x_f(1,3,14)x_s(4,7,1)x_s(6,5,3)x_bdi(52,4)x_bdi(8,5)x_s(6,0,0)x_s(2,7,2)x_f(3,1,11)x_f(2,0,15)x_bdi(-76,0)x_uax(672,1)
x_f(1,0,8)x_uax(704,2)x_f(2,4,13)x_f(1,4,12)x_bdi(72,1)x_uax(736,3)x_uax(768,6)x_f(2,0,9)x_f(3,4,14)x_f(3,0,10)
x_f(6,0,11)x_f(6,4,15)x_uax(544,0)x_uax(576,2)x_bdi(-120,3)x_uax(608,4)x_bdi(48,6)x_bdi(-80,7)x_f(7,0,8)x_f(6,0,12)
x_f(6,2,13)x_f(7,2,9)x_bdi(-56,0)x_f(7,4,10)x_f(6,4,14)x_uax(640,2)x_f(2,7,11)x_f(2,6,15)x_uax(-736,2)x_usi(-640,4)
x_s(0,2,6)x_s(4,5,7)x_s(4,3,4)x_s(1,2,2)x_f(4,6,8)x_f(2,7,12)x_uax(-704,2)x_usi(-608,4)x_s(0,2,6)x_s(1,2,2)x_s(4,5,7)
x_s(4,3,4)x_f(4,6,9)x_f(7,2,13)x_uax(-672,2)x_usi(-576,4)x_s(0,2,6)x_s(4,3,7)x_f(7,6,10)x_uax(-640,6)x_usi(-544,7)
x_s(1,2,2)x_s(4,5,4)x_s(0,6,0)x_s(7,3,3)x_f(4,2,14)x_f(3,0,11)x_s(7,5,0)x_uax(800,2)x_bdi(60,3)x_uax(928,5)
x_bdi(-68,4)x_s(1,6,1)x_f(1,0,15)x_f(4,5,8)x_uax(960,6)x_uax(992,1)x_f(5,3,12)x_bdi(76,5)x_f(6,3,13)x_f(6,4,9)
x_uax(1024,6)x_bdi(12,7)x_f(1,3,14)x_f(1,4,10)x_f(6,3,15)x_f(6,4,11)x_bdi(-116,0)x_bdi(56,1)x_bdi(-52,3)x_bdi(-72,4)
x_uax(832,6)x_f(4,2,8)x_f(1,2,12)x_f(6,4,9)x_uax(864,2)x_f(2,4,10)x_f(6,1,13)x_uax(896,6)x_f(2,1,14)x_f(6,4,11)
x_uax(-608,2)x_s(3,2,4)x_f(6,1,15)x_usi(-512,1)x_s(5,2,2)x_s(1,0,6)x_s(1,7,1)x_f(6,4,8)x_uax(-576,4)x_usi(-480,6)
x_f(1,2,12)x_s(5,4,1)x_s(3,4,2)x_s(6,7,4)x_s(6,0,6)x_f(6,2,9)x_f(4,1,13)x_uax(-544,1)x_usi(-448,2)x_s(2,0,4)x_s(3,1,6)
x_f(6,4,10)x_s(2,7,2)x_uax(-512,4)x_usi(-416,6)x_s(6,0,0)x_s(3,4,3)x_f(3,0,11)x_bdi(-32,0)x_usi(192,3)x_s(6,7,6)
x_s(5,1,1)x_f(1,2,14)x_s(5,4,1)x_bdi(96,2)x_usi(128,4)x_f(1,6,15)x_usi(160,1)x_uax(-480,5)x_f(1,0,9)x_f(4,2,12)
x_f(4,0,8)x_f(1,2,13)x_bdi(-48,1)x_usi(224,4)x_f(2,3,14)x_f(3,0,10)x_f(4,0,11)x_f(4,2,15)x_bdi(-112,0)x_bdi(100,2)
x_usi(256,3)x_bdi(16,4)x_bdi(-28,6)x_usi(288,7)x_f(6,3,8)x_f(3,2,12)x_f(7,6,9)x_usi(320,3)x_f(3,6,10)x_f(7,2,13)
x_usi(352,7)x_f(3,2,14)x_f(7,6,11)x_bdi(80,3)x_usi(-384,6)x_f(7,2,15)x_s(6,4,2)x_s(6,0,6)x_s(1,5,7)x_s(3,5,5)
x_f(7,6,8)x_f(5,2,12)x_uax(-448,2)x_usi(-352,5)x_s(5,0,6)x_s(1,2,7)x_f(7,6,9)x_s(5,4,5)x_s(3,2,2)x_f(2,5,13)
x_uax(-416,2)x_usi(-320,5)x_s(5,0,6)x_s(1,2,7)x_f(7,6,10)x_s(5,4,5)x_s(3,2,2)x_f(2,5,14)x_uax(-384,2)x_usi(384,5)
x_bdi(-44,6)x_usi(-288,7)x_s(1,2,1)x_s(7,0,0)x_f(0,1,11)x_uax(-352,0)x_s(7,4,1)x_s(3,2,2)x_bdi(-24,3)x_bdi(104,4)
x_usi(416,7)x_f(2,1,15)x_f(3,5,8)x_f(4,5,12)x_usi(448,1)x_f(7,4,13)x_f(7,3,9)x_usi(480,2)x_f(1,3,10)x_f(1,4,14)
x_usi(512,1)x_f(2,4,15)x_f(2,3,11)x_usi(544,2)x_usi(576,3)x_bdi(20,4)x_bdi(-20,5)x_bdi(108,7)x_f(5,1,8)x_f(7,1,12)
x_f(5,2,9)x_bdi(-108,1)x_f(5,3,10)x_f(7,2,13)x_usi(608,2)x_f(7,3,14)x_f(2,5,11)x_usi(-256,3)x_s(3,4,5)x_f(2,7,15)
x_bdi(84,2)x_s(3,1,3)x_s(6,0,7)x_s(2,0,0)x_f(7,3,8)x_usi(-224,3)x_uax(-320,7)x_f(0,5,12)x_s(3,1,0)x_s(6,7,5)x_s(2,7,7)
x_s(3,4,3)x_f(5,0,9)x_f(3,7,13)x_uax(-288,0)x_usi(-192,3)x_s(3,1,5)x_s(6,0,7)x_f(7,5,10)x_uax(-256,5)x_usi(-160,7)
x_s(3,4,3)x_s(7,1,1)x_s(6,5,6)x_s(2,0,0)x_f(0,3,14)x_f(6,1,11)x_s(7,4,0)x_bdi(-40,1)x_bdi(-16,3)x_bdi(112,4)
x_bdi(88,6)x_s(2,5,2)x_f(2,0,15)x_usi(672,0)x_usi(640,2)x_f(2,4,12)x_usi(704,5)x_f(0,4,13)x_f(2,3,8)x_usi(736,2)
x_f(0,3,9)x_bdi(24,0)x_f(5,4,14)x_f(5,3,10)x_f(2,4,15)x_usi(768,4)x_usi(864,5)x_f(2,3,11)x_bdi(116,2)x_bdi(-12,3)
x_usi(800,7)x_f(3,4,8)x_f(7,2,13)x_f(7,3,9)x_usi(832,7)x_f(7,3,10)x_f(7,2,14)x_f(3,5,11)x_f(2,4,12)x_bdi(-104,3)
x_f(2,5,15)x_uax(-224,2)x_usi(-128,4)x_s(4,0,5)x_s(4,3,4)x_s(6,2,7)x_s(1,2,2)x_f(2,4,8)x_f(7,5,12)x_uax(-192,2)
x_usi(-96,4)x_s(1,2,7)x_s(6,2,5)x_s(4,3,2)x_s(4,0,4)x_f(2,7,9)x_usi(-64,2)x_s(2,3,7)x_f(4,5,13)x_uax(-160,4)x_s(1,4,5)
x_f(5,7,10)x_usi(-32,5)x_uax(-128,7)x_s(2,0,2)x_s(6,4,4)x_s(5,3,3)x_s(1,7,1)x_f(4,2,14)x_f(1,3,11)x_usi(928,1)
x_bdi(-36,2)x_s(5,0,0)x_bdi(92,3)x_bdi(120,4)x_s(6,7,5)x_f(5,0,15)x_bdi(-8,0)x_usi(960,5)x_usi(896,6)x_f(5,0,10)
x_usi(992,7)x_f(6,0,8)x_f(0,1,9)x_f(4,1,13)x_f(6,4,12)x_f(7,4,15)x_usi(1024,1)x_usi(1056,6)x_f(5,4,14)x_uax(-96,4)
x_usi(1088,5)x_f(7,0,11)x_bdi(-4,0)x_bdi(124,7)x_f(0,1,8)x_f(0,5,10)x_f(7,1,12)x_bdi(-100,1)x_f(0,6,9)x_f(7,6,13)
x_usi(1120,6)x_f(6,0,11)x_f(7,5,14)x_f(6,7,15)x_usi(0,0)x_bdi(28,5)x_s(2,4,6)x_s(0,1,7)x_f(7,6,8)x_s(3,4,4)x_s(0,5,0)
x_wdx(8,-128)x_f(0,4,12)x_usi(32,8)x_uax(-64,0)x_s(2,0,4)x_s(8,1,6)x_ucx(32,7)x_f(6,4,9)x_s(8,5,8)x_uax(-32,4)
x_s(3,0,0)x_f(0,8,13)x_usi(64,8)x_s(8,1,0)x_wdx(9,-96)x_usi(96,9)x_wdx(13,32)x_s(2,4,13)x_s(3,4,4)x_f(13,0,10)
x_s(8,5,8)"addq %r10,%r8\n"x_wdx(10,-64)x_b8(0,0)x_s(9,5,5)x_b8(4,10)x_ucx(0,6)x_a(7,10,13)x_s(9,1,1)x_a(0,7,9)
"addq %r9,%rdi\n"x_f(8,4,14)x_wdx(12,0)x_uax(0,8)x_s(2,8,12)x_f(12,1,11)x_ucx(64,1)x_a(6,10,12)x_wdx(14,64)x_s(3,8,14)
x_ucx(96,2)x_f(14,5,15)x_wdx(11,-32)x_wdx(15,96)"addq %r9,%rdx\n"x_a(0,6,8)x_a(2,10,15)x_a(1,10,14)x_a(0,1,10)
x_a(0,2,11)"cmpq %rcx,%rdx\njne .Ltmp2\n"x_bdi(32,0)x_uax(32,1)x_uax(96,3)x_uax(160,4)x_bdi(-96,5)x_uax(64,2)
x_f(2,5,9)x_f(5,1,8)x_bdi(64,6)x_f(1,0,12)x_uax(128,1)x_f(2,0,13)x_bdi(-64,2)x_uax(-992,7)x_f(1,5,11)x_f(3,0,14)
x_f(5,3,10)x_f(1,0,15)x_uax(224,0)x_bdi(-92,1)x_bdi(36,3)x_f(1,4,8)x_uax(192,5)x_f(3,4,12)x_f(5,1,9)x_bdi(0,4)
x_f(1,0,10)x_f(3,0,14)x_f(5,3,13)x_uax(256,0)x_f(0,1,11)x_usi(-896,1)x_bdi(-128,5)x_f(0,3,15)x_s(1,5,0)x_s(1,4,1)
x_s(6,7,3)x_f(3,1,12)x_usi(-864,1)x_uax(-960,3)x_s(2,7,7)x_f(7,0,8)x_s(2,3,0)x_s(6,3,3)x_s(1,4,7)x_s(1,5,1)x_f(7,3,13)
x_f(1,0,9)x_uax(-928,0)x_usi(-832,1)x_s(1,5,3)x_s(2,0,7)x_f(7,3,10)x_uax(-896,3)"vbroadcastsd 40(%rdi),%ymm7\n"
x_s(1,4,1)x_s(6,0,0)x_f(0,1,14)x_usi(-800,0)x_s(0,5,1)x_s(2,3,2)x_uax(416,5)x_s(0,4,0)x_s(6,3,3)
"vmovshdup %ymm7,%ymm4\n"x_bdi(-84,6)x_f(3,0,15)x_f(2,1,11)x_uax(288,0)x_uax(448,1)x_f(4,5,12)x_f(6,5,8)x_bdi(68,2)
x_f(1,4,13)x_f(1,6,9)x_uax(480,1)x_f(1,6,10)x_uax(512,3)x_f(3,6,11)x_f(1,4,14)x_uax(-864,1)x_f(3,4,15)x_bdi(-60,4)
x_uax(320,3)x_bdi(-88,5)x_uax(352,6)"vmovsldup %ymm7,%ymm7\n"x_f(5,0,8)x_f(7,0,12)x_f(7,3,13)x_f(5,3,9)x_uax(384,0)
x_usi(-768,3)x_f(7,6,14)x_f(6,5,10)x_f(0,5,11)x_f(0,7,15)x_bdi(4,0)x_bdi(-124,5)x_s(4,1,6)x_s(2,1,1)x_s(3,5,7)
x_s(3,0,3)x_f(7,6,8)x_f(3,1,12)x_uax(-832,1)x_usi(-736,3)x_s(4,1,7)x_s(2,1,1)x_s(3,0,6)x_s(3,5,3)x_f(6,1,13)x_f(3,7,9)
x_usi(-704,1)x_uax(-800,3)x_s(4,3,6)x_s(1,5,7)x_f(7,6,10)x_usi(-672,6)x_uax(-768,7)x_s(2,3,3)x_s(1,0,1)x_f(1,3,14)
x_s(4,7,1)x_s(6,5,3)x_bdi(52,4)x_uax(608,5)x_s(6,0,0)x_s(2,7,2)x_f(3,1,11)x_f(2,0,15)x_bdi(-76,0)x_uax(672,1)
x_f(1,0,8)x_uax(704,2)x_f(2,4,13)x_f(1,4,12)x_bdi(72,1)x_uax(736,3)x_uax(768,6)x_f(2,0,9)x_f(3,4,14)x_f(3,0,10)
x_f(6,0,11)x_f(6,4,15)x_uax(544,0)x_uax(576,2)x_bdi(-120,3)x_bdi(8,4)x_bdi(48,6)x_bdi(-80,7)x_f(7,0,8)x_f(6,0,12)
x_f(6,2,13)x_f(7,2,9)x_bdi(-56,0)x_f(7,5,10)x_f(6,5,14)x_uax(640,2)x_f(2,7,11)x_f(2,6,15)x_uax(-736,2)x_usi(-640,5)
x_s(0,2,6)x_s(5,4,7)x_s(5,3,5)x_s(1,2,2)x_f(5,6,8)x_f(2,7,12)x_uax(-704,2)x_usi(-608,5)x_s(0,2,6)x_s(1,2,2)x_s(5,4,7)
x_s(5,3,5)x_f(5,6,9)x_f(7,2,13)x_uax(-672,2)x_usi(-576,5)x_s(0,2,6)x_s(5,3,7)x_f(7,6,10)x_uax(-640,6)x_usi(-544,7)
x_s(1,2,2)x_s(5,4,5)x_s(0,6,0)x_s(7,3,3)x_f(5,2,14)x_f(3,0,11)x_s(7,4,0)x_uax(800,2)x_bdi(60,3)x_uax(928,5)
x_bdi(-68,4)x_s(1,6,1)x_f(1,0,15)x_f(4,5,8)x_uax(960,6)x_uax(992,1)x_f(5,3,12)x_bdi(76,5)x_f(6,3,13)x_f(6,4,9)
x_uax(1024,6)x_bdi(12,7)x_f(1,3,14)x_f(1,4,10)x_f(6,3,15)x_f(6,4,11)x_bdi(-116,0)x_bdi(56,1)x_bdi(-52,3)x_bdi(-72,4)
x_uax(832,6)x_f(4,2,8)x_f(1,2,12)x_f(6,4,9)x_uax(864,2)x_f(2,4,10)x_f(6,1,13)x_uax(896,6)x_f(2,1,14)x_f(6,4,11)
x_uax(-608,2)x_s(3,2,4)x_f(6,1,15)x_usi(-512,1)x_s(5,2,2)x_s(1,0,6)x_s(1,7,1)x_f(6,4,8)x_uax(-576,4)x_usi(-480,6)
x_f(1,2,12)x_s(5,4,1)x_s(3,4,2)x_s(6,7,4)x_s(6,0,6)x_f(6,2,9)x_f(4,1,13)x_uax(-544,1)x_usi(-448,2)x_s(2,0,4)x_s(3,1,6)
x_f(6,4,10)x_s(2,7,2)x_uax(-512,4)x_usi(-416,6)x_s(6,0,0)x_s(3,4,3)x_f(3,0,11)x_bdi(-32,0)x_usi(192,3)x_s(6,7,6)
x_s(5,1,1)x_f(1,2,14)x_s(5,4,1)x_bdi(96,2)x_usi(128,4)x_f(1,6,15)x_usi(160,1)x_uax(-480,5)x_f(1,0,9)x_f(4,2,12)
x_f(4,0,8)x_f(1,2,13)x_bdi(-48,1)x_usi(224,4)x_f(3,0,10)x_f(2,3,14)x_f(4,0,11)x_f(4,2,15)x_bdi(-112,0)x_bdi(100,2)
x_usi(256,3)x_bdi(16,4)x_bdi(-28,6)x_usi(288,7)x_f(6,3,8)x_f(3,2,12)x_f(7,6,9)x_usi(320,3)x_f(3,6,10)x_f(7,2,13)
x_usi(352,7)x_f(3,2,14)x_f(7,6,11)x_bdi(80,3)x_usi(-384,6)x_f(7,2,15)x_s(6,4,2)x_s(6,0,6)x_s(1,5,7)x_s(3,5,5)
x_f(7,6,8)x_f(5,2,12)x_uax(-448,2)x_usi(-352,5)x_s(5,0,6)x_s(1,2,7)x_f(7,6,9)x_s(5,4,5)x_s(3,2,2)x_f(2,5,13)
x_uax(-416,2)x_usi(-320,5)x_s(5,0,6)x_s(1,2,7)x_f(7,6,10)x_s(5,4,5)x_s(3,2,2)x_f(2,5,14)x_uax(-384,2)x_usi(384,5)
x_bdi(-44,6)x_usi(-288,7)x_s(1,2,1)x_s(7,0,0)x_f(0,1,11)x_uax(-352,0)x_s(7,4,1)x_bdi(-24,7)x_bdi(104,4)x_s(3,2,2)
x_usi(416,3)x_f(2,1,15)x_f(7,5,8)x_f(4,5,12)x_usi(448,1)x_f(3,4,13)x_f(3,7,9)x_usi(480,2)x_f(1,7,10)x_f(1,4,14)
x_usi(512,1)x_f(2,4,15)x_f(2,7,11)x_usi(544,2)x_usi(576,3)x_bdi(20,4)x_bdi(-20,5)x_bdi(108,7)x_f(5,1,8)x_f(7,1,12)
x_f(5,2,9)x_bdi(-108,1)x_f(5,3,10)x_f(7,2,13)x_usi(608,2)x_f(7,3,14)x_f(2,5,11)x_usi(-256,3)x_s(3,4,5)x_f(2,7,15)
x_bdi(84,2)x_s(3,1,3)x_s(6,0,7)x_s(2,0,0)x_f(7,3,8)x_usi(-224,3)x_uax(-320,7)x_f(0,5,12)x_s(3,1,0)x_s(6,7,5)x_s(2,7,7)
x_s(3,4,3)x_f(5,0,9)x_f(3,7,13)x_uax(-288,0)x_usi(-192,3)x_s(3,1,5)x_s(6,0,7)x_f(7,5,10)x_uax(-256,5)x_usi(-160,7)
x_s(3,4,3)x_s(7,1,1)x_s(6,5,6)x_s(2,0,0)x_f(0,3,14)x_f(6,1,11)x_s(7,4,0)x_bdi(-40,1)x_bdi(-16,3)x_bdi(112,4)
x_bdi(88,6)x_s(2,5,2)x_f(2,0,15)x_usi(672,0)x_usi(640,2)x_f(2,4,12)x_usi(704,5)x_f(0,4,13)x_f(2,3,8)x_usi(736,2)
x_f(0,3,9)x_bdi(24,0)x_f(5,4,14)x_f(5,3,10)x_f(2,4,15)x_usi(768,4)x_usi(864,5)x_f(2,3,11)x_bdi(116,2)x_bdi(-12,3)
x_usi(800,7)x_f(3,4,8)x_f(7,2,13)x_f(7,3,9)x_usi(832,7)x_f(7,3,10)x_f(7,2,14)x_f(3,5,11)x_f(2,4,12)x_bdi(-104,3)
x_f(2,5,15)x_uax(-224,2)x_usi(-128,4)x_s(4,0,5)x_s(4,3,4)x_s(6,2,7)x_s(1,2,2)x_f(2,4,8)x_f(7,5,12)x_uax(-192,2)
x_usi(-96,4)x_s(1,2,7)x_s(6,2,5)x_s(4,3,2)x_s(4,0,4)x_f(2,7,9)x_usi(-64,2)x_s(2,3,7)x_f(4,5,13)x_uax(-160,4)x_s(1,4,5)
x_f(5,7,10)x_usi(-32,5)x_uax(-128,7)x_s(2,0,2)x_s(6,4,4)x_s(5,3,3)x_s(1,7,1)x_f(4,2,14)x_f(1,3,11)x_usi(928,1)
x_bdi(-36,2)x_s(5,0,0)x_bdi(92,3)x_bdi(120,4)x_s(6,7,5)x_f(5,0,15)x_bdi(-8,0)x_usi(960,5)x_usi(896,6)x_f(5,0,10)
x_usi(992,7)x_f(6,0,8)x_f(0,1,9)x_f(4,1,13)x_f(6,4,12)x_f(7,4,15)x_usi(1024,1)x_usi(1056,6)x_f(5,4,14)x_uax(-96,4)
x_usi(1088,5)x_f(7,0,11)x_bdi(-4,0)x_bdi(124,7)x_f(0,1,8)x_f(0,5,10)x_f(7,1,12)x_bdi(-100,1)x_f(0,6,9)x_f(7,6,13)
x_usi(1120,6)x_f(6,0,11)x_f(7,5,14)x_f(6,7,15)x_usi(0,0)x_bdi(28,5)x_s(2,4,6)x_s(0,1,7)x_f(7,6,8)x_s(3,4,4)x_s(0,5,0)
x_wdx(8,-128)x_f(0,4,12)x_usi(32,8)x_uax(-64,0)x_s(2,0,4)x_s(8,1,6)x_usp(-104,7)x_f(6,4,9)x_s(8,5,8)x_uax(-32,4)
x_s(3,0,0)x_f(0,8,13)x_usi(64,8)x_s(8,1,0)x_wdx(9,-96)x_usi(96,9)x_wdx(13,32)x_s(2,4,13)x_s(3,4,4)x_f(13,0,10)
x_s(8,5,8)x_wdx(10,-64)x_s(9,1,1)x_s(9,5,5)"vfmadd213ps -72(%rsp),%ymm7,%ymm7\n"x_f(8,4,14)x_wdx(12,0)x_uax(0,8)
x_s(2,8,12)x_f(12,1,11)"vpaddd .Ltmp1(%rip),%ymm7,%ymm7\n"x_wdx(14,64)x_s(3,8,14)"vpor -40(%rsp),%ymm7,%ymm7\n"
x_f(14,5,15)x_wdx(11,-32)x_wdx(15,96)
".Ltmp3:\nvptest .Ltmp1+32(%rip),%ymm7\nvzeroupper\njne .Ltmp4\nretq\n.p2align 4,0xcc\n.Ltmp4:\naddq %r9,%rdi\naddq %r9,%rdx\n"
"movq %r9,%rax\nsarq $63,%rax\nandq $-4352,%rax\naddq $4224,%rax\nsubq %rax,%rdi\nsubq %rax,%rdx\nsubq $2944,%rsi\n"
"xorl %ecx,%ecx\njmp n32_recheck_and_fallback\n.p2align 4,0xcc\n.p2align 6,0xcc\n.Ltmp1:\n.long 3363831808\n.long 3363831808\n"
".long 3363831808\n.long 3363831808\n.long 3363831808\n.long 3363831808\n.long 3363831808\n.long 3363831808\n.long 4026531840\n"
".long 4026531840\n.long 4026531840\n.long 4026531840\n.long 4026531840\n.long 4026531840\n.long 4026531840\n.long 4026531840\n"
".long 1065353216\n.Ltmp5:\n.size challenge_gemm,.Ltmp5-challenge_gemm\n");

#undef Bd
#undef La
#undef F
#undef La3
#undef Ls
#undef U
#undef U3
#undef Ls3

__attribute__((used,noinline,cold))
static void n32_fallback(const float *A, const float *B, float *C, int M, int N, int K)
#else
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
#endif
{
if(M<=0||N<=0)return;
if(K<=0){for(long i=0;i<(long)M*N;i++)C[i]=0;return;}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
const long m=M-M%2,n=N-N%(4*4);
for(long i=0;i<m;i+=2)for(long j=0;j<n;j+=4*4){
 __m256d out[2][4]={0};
 #pragma GCC unroll 4
 for(long k=0;k<K;k++){
  __m256d y[4];
  #pragma GCC unroll 4
  for(int l=0;l<4;l++)y[l]=_mm256_cvtps_pd(_mm_loadu_ps(B+k*N+j+l*4));
  #pragma GCC unroll 8
  for(int r=0;r<2;r++){
   __m256d x=_mm256_set1_pd(A[(i+r)*K+k]);
   #pragma GCC unroll 4
   for(int l=0;l<4;l++)out[r][l]=_mm256_fmadd_pd(x,y[l],out[r][l]);
  }
 }
 for(int r=0;r<2;r++)for(int l=0;l<4;l++)
  _mm_storeu_ps(C+(i+r)*N+j+4*l,_mm256_cvtpd_ps(out[r][l]));
}
for(long i=0;i<m;i+=2)for(long j=n;j<N;j+=4){
 __m128i mask=_mm_cmpgt_epi32(_mm_set1_epi32(N-j),_mm_setr_epi32(0,1,2,3));
 __m256d t[2][2]={0};
 for(long k=0;k<K;k++){
    __m256d b=_mm256_cvtps_pd(_mm_maskload_ps(B+k*N+j,mask));
    int p=k%(2);
    #pragma GCC unroll 8
    for(int r=0;r<2;r++)t[p][r]=_mm256_fmadd_pd(_mm256_set1_pd(A[(i+r)*K+k]),b,t[p][r]);
 }
 for(int r=0;r<2;r++){
    for(int l=1;l<2;l++)t[0][r]=_mm256_add_pd(t[0][r],t[l][r]);
    _mm_maskstore_ps(C+(i+r)*N+j,mask,_mm256_cvtpd_ps(t[0][r]));
 }
}
for(long i=m;i<M;i++)for(long j=0;j<N;j+=4){
 __m128i mask=_mm_cmpgt_epi32(_mm_set1_epi32(N-j),_mm_setr_epi32(0,1,2,3));
 __m256d t[4]={0};
 #pragma GCC unroll 4
 for(long k=0;k<K;k++){
    __m256d b=_mm256_cvtps_pd(_mm_maskload_ps(B+k*N+j,mask));
    t[k&3]=_mm256_fmadd_pd(_mm256_set1_pd(A[i*K+k]),b,t[k&3]);
 }
 __m256d s=_mm256_add_pd(_mm256_add_pd(t[0],t[2]),_mm256_add_pd(t[1],t[3]));
 _mm_maskstore_ps(C+i*N+j,mask,_mm256_cvtpd_ps(s));
}
#else
for(long i=0;i<M;i++)for(long j=0;j<N;j++){
 double v=0;for(long k=0;k<K;k++)v+=(double)A[i*K+k]*B[k*N+j];C[i*N+j]=v;
}
#endif
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
__attribute__((noinline,used,section(".text.pd_tile"),optimize("O3")))
static void n32_recheck_and_fallback(const float *A, const float *B, float *C, int force){
 n32_fallback(A,B,C,32,32,32);
}
#endif
