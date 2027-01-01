/* AutoPrize N = 32 by coderyaz856 (MIT). This is entry #40407 by SohaibAli9 with one change: the hot code starts 2624 bytes into its page.
 * Arithmetic, order of operations, registers and guard are that entry's; results are bit-identical. Its notes and credits follow. */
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
__asm__(".pushsection .text\n.p2align 12\n.skip 2624,0xcc\n.popsection\n");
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
__asm__(
".text\n.p2align 7\n.skip 123,0x90\n.Lrect: jmp n32_fallback\n.globl challenge_gemm\n.type challenge_gemm,@function\n"
"challenge_gemm:\ncmpl $32,%ecx\njne .Lrect\ncmpl $32,%r8d\njne .Lrect\ncmpl $32,%r9d\njne .Lrect\nleaq 992(%rsi),%rax\n"
"leaq 128(%rdi),%r9\naddq $2944,%rsi\nleaq 128(%rdx),%rcx\nvmovups 64(%rax),%ymm12\naddq $3968,%rdi\nvmovups -896(%rsi),%ymm10\n"
"6:\nvmovups 96(%rax),%ymm11\nvbroadcastss 32(%rdi),%ymm8\naddq $3968,%rdx\nleaq -128(%rcx),%r8\n"
"vbroadcastss -64(%rdi),%ymm9\nvmovups 32(%rax),%ymm13\nvbroadcastss -96(%rdi),%ymm14\nvmulps %ymm13,%ymm8,%ymm15\n"
"vmovups 224(%rax),%ymm0\nvbroadcastss 64(%rdi),%ymm1\nvmovups 128(%rax),%ymm2\nvmulps %ymm2,%ymm14,%ymm7\n"
"vmulps %ymm11,%ymm14,%ymm5\nvbroadcastss 36(%rdi),%ymm4\nvmulps %ymm2,%ymm8,%ymm3\nvmulps %ymm12,%ymm8,%ymm2\n"
"vmulps %ymm12,%ymm14,%ymm12\nvmulps %ymm13,%ymm14,%ymm13\nvmovups 192(%rax),%ymm6\nvmovups 160(%rax),%ymm14\n"
"vmulps %ymm11,%ymm8,%ymm11\nvbroadcastss -92(%rdi),%ymm8\nvfmadd231ps %ymm14,%ymm8,%ymm13\nvfmadd231ps %ymm6,%ymm4,%ymm2\n"
"vfmadd231ps %ymm14,%ymm4,%ymm15\nvfmadd231ps %ymm0,%ymm4,%ymm11\nvfmadd231ps %ymm0,%ymm8,%ymm5\nvmovups 256(%rax),%ymm14\n"
"vfmadd231ps %ymm6,%ymm8,%ymm12\nvfmadd231ps %ymm14,%ymm8,%ymm7\nvfmadd231ps %ymm14,%ymm4,%ymm3\nvbroadcastss -128(%rdi),%ymm14\n"
"vbroadcastss 0(%rdi),%ymm8\nvmovups -992(%rax),%ymm0\nvsubps %ymm9,%ymm0,%ymm4\nvsubps %ymm10,%ymm14,%ymm6\n"
"vfmadd231ps %ymm4,%ymm6,%ymm13\nvsubps %ymm10,%ymm8,%ymm6\nvsubps %ymm1,%ymm0,%ymm4\nvmulps %ymm0,%ymm10,%ymm10\n"
"vfmadd231ps %ymm4,%ymm6,%ymm15\nvmovups -960(%rax),%ymm0\nvmovups -864(%rsi),%ymm6\nvsubps %ymm6,%ymm14,%ymm4\n"
"vmovups %ymm10,0(%rcx)\nvsubps %ymm9,%ymm0,%ymm10\nvfmadd231ps %ymm10,%ymm4,%ymm12\nvmulps %ymm0,%ymm6,%ymm10\n"
"vsubps %ymm1,%ymm0,%ymm0\nvmovups -832(%rsi),%ymm4\nvsubps %ymm6,%ymm8,%ymm6\nvfmadd231ps %ymm0,%ymm6,%ymm2\n"
"vmovups %ymm10,32(%rcx)\nvmovups -928(%rax),%ymm10\nvsubps %ymm4,%ymm14,%ymm0\nvsubps %ymm9,%ymm10,%ymm6\n"
"vfmadd231ps %ymm6,%ymm0,%ymm5\nvsubps %ymm1,%ymm10,%ymm0\n{vex3} vsubps %ymm4,%ymm8,%ymm6\nvfmadd231ps %ymm0,%ymm6,%ymm11\n"
"vmulps %ymm10,%ymm4,%ymm10\nvmovups -896(%rax),%ymm0\nvmovups -800(%rsi),%ymm6\nvsubps %ymm1,%ymm0,%ymm1\nprefetcht0 128(%r9)\n"
"vsubps %ymm6,%ymm8,%ymm8\nvsubps %ymm9,%ymm0,%ymm9\nvbroadcastss 4(%rdi),%ymm4\nvsubps %ymm6,%ymm14,%ymm14\n"
"vfmadd231ps %ymm9,%ymm14,%ymm7\nvfmadd231ps %ymm1,%ymm8,%ymm3\nvmovups 384(%rax),%ymm8\nvmovups 416(%rax),%ymm9\n"
"vmovups 448(%rax),%ymm14\nvbroadcastss -84(%rdi),%ymm1\nvmulps %ymm0,%ymm6,%ymm6\nvfmadd231ps %ymm14,%ymm1,%ymm12\n"
"vfmadd231ps %ymm9,%ymm1,%ymm13\nvbroadcastss 44(%rdi),%ymm0\nvfmadd231ps %ymm14,%ymm0,%ymm2\nvfmadd231ps %ymm9,%ymm0,%ymm15\n"
"vmovups 480(%rax),%ymm9\nvmovups 512(%rax),%ymm14\nvfmadd231ps %ymm9,%ymm0,%ymm11\nvfmadd231ps %ymm9,%ymm1,%ymm5\n"
"vfmadd231ps %ymm14,%ymm0,%ymm3\nvfmadd231ps %ymm14,%ymm1,%ymm7\nvmovups 288(%rax),%ymm9\nvbroadcastss 40(%rdi),%ymm14\n"
"vbroadcastss -88(%rdi),%ymm1\nvfmadd231ps %ymm9,%ymm14,%ymm15\nvfmadd231ps %ymm9,%ymm1,%ymm13\nvmovups 320(%rax),%ymm9\n"
"vfmadd231ps %ymm9,%ymm1,%ymm12\nvbroadcastss 68(%rdi),%ymm0\nvfmadd231ps %ymm9,%ymm14,%ymm2\nvfmadd231ps %ymm8,%ymm1,%ymm7\n"
"vmovups 352(%rax),%ymm9\nvfmadd231ps %ymm8,%ymm14,%ymm3\nprefetcht0 192(%r9)\nvfmadd231ps %ymm9,%ymm1,%ymm5\n"
"vmovups -800(%rax),%ymm8\n{vex3} vmovups -0x2c0(%rsi),%ymm1\nvfmadd231ps %ymm9,%ymm14,%ymm11\nvsubps %ymm1,%ymm4,%ymm9\n"
"vsubps %ymm0,%ymm8,%ymm14\nvfmadd231ps %ymm14,%ymm9,%ymm11\nvbroadcastss -60(%rdi),%ymm9\nvfmadd231ps %ymm1,%ymm8,%ymm10\n"
"vbroadcastss -124(%rdi),%ymm14\nvsubps %ymm1,%ymm14,%ymm1\nvsubps %ymm9,%ymm8,%ymm8\nvfmadd231ps %ymm8,%ymm1,%ymm5\n"
"vmovups %ymm10,64(%rcx)\nvmovups -672(%rsi),%ymm10\nvmovups -768(%rax),%ymm8\nvfmadd231ps %ymm10,%ymm8,%ymm6\n"
"vsubps %ymm10,%ymm14,%ymm1\nvmovups %ymm6,96(%rcx)\nvsubps %ymm9,%ymm8,%ymm6\nvfmadd231ps %ymm6,%ymm1,%ymm7\n"
"vsubps %ymm0,%ymm8,%ymm8\nvsubps %ymm10,%ymm4,%ymm10\nprefetcht0 256(%r9)\nvmovups -864(%rax),%ymm1\n"
"vfmadd231ps %ymm8,%ymm10,%ymm3\nvmovups -768(%rsi),%ymm10\nvsubps %ymm0,%ymm1,%ymm8\nvsubps %ymm10,%ymm4,%ymm6\n"
"vfmadd231ps %ymm8,%ymm6,%ymm15\nvsubps %ymm10,%ymm14,%ymm8\nvsubps %ymm9,%ymm1,%ymm6\nvfmadd213ps 0(%rcx),%ymm10,%ymm1\n"
"vfmadd231ps %ymm6,%ymm8,%ymm13\nvmovups -736(%rsi),%ymm10\nvmovups -832(%rax),%ymm8\nvmovups 576(%rax),%ymm6\n"
"vsubps %ymm10,%ymm4,%ymm4\nvsubps %ymm0,%ymm8,%ymm0\nvfmadd231ps %ymm0,%ymm4,%ymm2\nvbroadcastss 72(%rdi),%ymm0\n"
"vsubps %ymm10,%ymm14,%ymm14\nvmovups 704(%rax),%ymm4\nvsubps %ymm9,%ymm8,%ymm9\nvfmadd231ps %ymm9,%ymm14,%ymm12\n"
"vmovups 672(%rax),%ymm9\nvbroadcastss -76(%rdi),%ymm14\nvfmadd213ps 32(%rcx),%ymm10,%ymm8\nvbroadcastss 52(%rdi),%ymm10\n"
"vfmadd231ps %ymm4,%ymm10,%ymm2\nvfmadd231ps %ymm9,%ymm14,%ymm13\nvfmadd231ps %ymm4,%ymm14,%ymm12\nvfmadd231ps %ymm9,%ymm10,%ymm15\n"
"vbroadcastss 48(%rdi),%ymm9\nvmovups 768(%rax),%ymm4\nvfmadd231ps %ymm4,%ymm14,%ymm7\nvfmadd231ps %ymm4,%ymm10,%ymm3\n"
"prefetcht0 320(%r9)\nvmovups 736(%rax),%ymm4\nvfmadd231ps %ymm4,%ymm10,%ymm11\nvfmadd231ps %ymm4,%ymm14,%ymm5\n"
"vmovups 544(%rax),%ymm10\nvfmadd231ps %ymm10,%ymm9,%ymm15\nvbroadcastss -80(%rdi),%ymm14\nvmovups 640(%rax),%ymm4\n"
"vfmadd231ps %ymm4,%ymm14,%ymm7\nvfmadd231ps %ymm10,%ymm14,%ymm13\nvbroadcastss -56(%rdi),%ymm10\nvfmadd231ps %ymm6,%ymm9,%ymm2\n"
"vfmadd231ps %ymm6,%ymm14,%ymm12\nvbroadcastss -120(%rdi),%ymm6\nvfmadd231ps %ymm4,%ymm9,%ymm3\nvmovups 608(%rax),%ymm4\n"
"vfmadd231ps %ymm4,%ymm9,%ymm11\nvmovups -736(%rax),%ymm9\nvfmadd231ps %ymm4,%ymm14,%ymm5\n{vex3} vmovups -0x280(%rsi),%ymm14\n"
"vfmadd231ps %ymm14,%ymm9,%ymm1\nvmovups %ymm1,0(%rcx)\nvsubps %ymm0,%ymm9,%ymm1\nvsubps %ymm10,%ymm9,%ymm9\n"
"vsubps %ymm14,%ymm6,%ymm4\nvfmadd231ps %ymm9,%ymm4,%ymm13\nvbroadcastss 8(%rdi),%ymm9\nvsubps %ymm14,%ymm9,%ymm14\n"
"vmovups -608(%rsi),%ymm4\nvfmadd231ps %ymm1,%ymm14,%ymm15\nvmovups -704(%rax),%ymm14\nvfmadd231ps %ymm4,%ymm14,%ymm8\n"
"vmovups %ymm8,32(%rcx)\nvsubps %ymm4,%ymm9,%ymm1\nvsubps %ymm4,%ymm6,%ymm8\nvsubps %ymm10,%ymm14,%ymm4\n"
"vsubps %ymm0,%ymm14,%ymm14\nprefetcht0 2944(%r9)\nvfmadd231ps %ymm4,%ymm8,%ymm12\nvmovups -576(%rsi),%ymm8\n"
"vmovups -672(%rax),%ymm4\nvfmadd231ps %ymm14,%ymm1,%ymm2\nvsubps %ymm10,%ymm4,%ymm14\nvsubps %ymm8,%ymm6,%ymm1\n"
"vfmadd231ps %ymm14,%ymm1,%ymm5\nvsubps %ymm0,%ymm4,%ymm14\nvsubps %ymm8,%ymm9,%ymm1\nvfmadd213ps 64(%rcx),%ymm8,%ymm4\n"
"vmovups -640(%rax),%ymm8\nvfmadd231ps %ymm14,%ymm1,%ymm11\nvmovups -544(%rsi),%ymm14\nvsubps %ymm10,%ymm8,%ymm10\n"
"vmovups 992(%rax),%ymm1\nvsubps %ymm0,%ymm8,%ymm0\nvsubps %ymm14,%ymm6,%ymm6\nvfmadd213ps 96(%rcx),%ymm14,%ymm8\n"
"vsubps %ymm14,%ymm9,%ymm9\nvbroadcastss -68(%rdi),%ymm14\nvfmadd231ps %ymm10,%ymm6,%ymm7\nvmovups 928(%rax),%ymm10\n"
"vfmadd231ps %ymm0,%ymm9,%ymm3\nvbroadcastss 76(%rdi),%ymm9\nvfmadd231ps %ymm10,%ymm14,%ymm13\nvmovups 1024(%rax),%ymm0\n"
"vbroadcastss 60(%rdi),%ymm6\nvfmadd231ps %ymm1,%ymm14,%ymm5\nvfmadd231ps %ymm1,%ymm6,%ymm11\nvmovups 960(%rax),%ymm1\n"
"prefetcht0 3008(%r9)\nvfmadd231ps %ymm1,%ymm14,%ymm12\nvfmadd231ps %ymm1,%ymm6,%ymm2\nvfmadd231ps %ymm0,%ymm6,%ymm3\n"
"vbroadcastss 56(%rdi),%ymm1\nvfmadd231ps %ymm10,%ymm6,%ymm15\nvbroadcastss -72(%rdi),%ymm10\nvfmadd231ps %ymm0,%ymm14,%ymm7\n"
"vmovups 800(%rax),%ymm14\nvmovups 832(%rax),%ymm6\nvfmadd231ps %ymm14,%ymm10,%ymm13\nvfmadd231ps %ymm14,%ymm1,%ymm15\n"
"vfmadd231ps %ymm6,%ymm10,%ymm12\nvmovups 864(%rax),%ymm14\nvfmadd231ps %ymm6,%ymm1,%ymm2\nvbroadcastss -52(%rdi),%ymm0\n"
"vfmadd231ps %ymm14,%ymm10,%ymm5\nvfmadd231ps %ymm14,%ymm1,%ymm11\nvmovups 896(%rax),%ymm14\nvfmadd231ps %ymm14,%ymm1,%ymm3\n"
"vfmadd231ps %ymm14,%ymm10,%ymm7\nvmovups -448(%rsi),%ymm10\nvmovups -544(%rax),%ymm14\nvbroadcastss 12(%rdi),%ymm6\n"
"vfmadd231ps %ymm10,%ymm14,%ymm4\nvmovups %ymm4,64(%rcx)\nvsubps %ymm0,%ymm14,%ymm1\nvsubps %ymm9,%ymm14,%ymm14\n"
"vsubps %ymm10,%ymm6,%ymm4\nvfmadd231ps %ymm14,%ymm4,%ymm11\nvbroadcastss -116(%rdi),%ymm14\nprefetcht0 3072(%r9)\n"
"vsubps %ymm10,%ymm14,%ymm10\nvmovups -512(%rax),%ymm4\nvfmadd231ps %ymm1,%ymm10,%ymm5\nvmovups -416(%rsi),%ymm10\n"
"vsubps %ymm10,%ymm14,%ymm1\nvfmadd231ps %ymm10,%ymm4,%ymm8\nvmovups %ymm8,96(%rcx)\nvsubps %ymm0,%ymm4,%ymm8\n"
"vsubps %ymm10,%ymm6,%ymm10\nvsubps %ymm9,%ymm4,%ymm4\nvfmadd231ps %ymm8,%ymm1,%ymm7\nvfmadd231ps %ymm4,%ymm10,%ymm3\n"
"vmovups -608(%rax),%ymm10\nvsubps %ymm0,%ymm10,%ymm8\nvmovups -512(%rsi),%ymm1\nvsubps %ymm1,%ymm14,%ymm4\n"
"vfmadd231ps %ymm8,%ymm4,%ymm13\nvmovups -480(%rsi),%ymm8\nvsubps %ymm9,%ymm10,%ymm4\nvfmadd213ps 0(%rcx),%ymm1,%ymm10\n"
"vsubps %ymm1,%ymm6,%ymm1\nvsubps %ymm8,%ymm14,%ymm14\nvfmadd231ps %ymm4,%ymm1,%ymm15\n{vex3} vmovups -0x240(%rax),%ymm1\n"
"vsubps %ymm8,%ymm6,%ymm6\nvsubps %ymm0,%ymm1,%ymm0\nvmovups 256(%rsi),%ymm4\nvsubps %ymm9,%ymm1,%ymm9\n"
"vfmadd213ps 32(%rcx),%ymm8,%ymm1\nvfmadd231ps %ymm0,%ymm14,%ymm12\nvmovups 160(%rsi),%ymm8\nprefetcht0 896(%r9)\n"
"vbroadcastss 96(%rdi),%ymm14\nvbroadcastss -32(%rdi),%ymm0\nvfmadd231ps %ymm9,%ymm6,%ymm2\nvmovups 128(%rsi),%ymm9\n"
"vbroadcastss 16(%rdi),%ymm6\nvfmadd231ps %ymm8,%ymm14,%ymm2\nvfmadd231ps %ymm8,%ymm0,%ymm12\n{vex3} vmovups 0xc0(%rsi),%ymm8\n"
"vfmadd231ps %ymm9,%ymm0,%ymm13\nvfmadd231ps %ymm9,%ymm14,%ymm15\nvfmadd231ps %ymm8,%ymm0,%ymm5\nvfmadd231ps %ymm8,%ymm14,%ymm11\n"
"vmovups 224(%rsi),%ymm8\nvbroadcastss 100(%rdi),%ymm9\nvfmadd231ps %ymm8,%ymm0,%ymm7\nvfmadd231ps %ymm8,%ymm14,%ymm3\n"
"vbroadcastss 80(%rdi),%ymm8\nvmovups 352(%rsi),%ymm14\nvbroadcastss -28(%rdi),%ymm0\nvfmadd231ps %ymm4,%ymm9,%ymm15\n"
"vfmadd231ps %ymm4,%ymm0,%ymm13\nvmovups 288(%rsi),%ymm4\nvfmadd231ps %ymm4,%ymm0,%ymm12\nvfmadd231ps %ymm14,%ymm0,%ymm7\n"
"vfmadd231ps %ymm4,%ymm9,%ymm2\nvmovups 320(%rsi),%ymm4\nvfmadd231ps %ymm4,%ymm0,%ymm5\nvfmadd231ps %ymm4,%ymm9,%ymm11\n"
"vmovups -480(%rax),%ymm0\nvfmadd231ps %ymm14,%ymm9,%ymm3\nvmovups -384(%rsi),%ymm9\nvsubps %ymm8,%ymm0,%ymm4\n"
"vsubps %ymm9,%ymm6,%ymm14\nprefetcht0 3136(%r9)\nvfmadd231ps %ymm4,%ymm14,%ymm15\nvbroadcastss -48(%rdi),%ymm14\n"
"vfmadd231ps %ymm9,%ymm0,%ymm10\nvbroadcastss -112(%rdi),%ymm4\nvsubps %ymm14,%ymm0,%ymm0\nvsubps %ymm9,%ymm4,%ymm9\n"
"vfmadd231ps %ymm0,%ymm9,%ymm13\nvmovups %ymm10,0(%rcx)\nvmovups -352(%rsi),%ymm10\nvmovups -448(%rax),%ymm9\n"
"vsubps %ymm14,%ymm9,%ymm0\nvfmadd231ps %ymm10,%ymm9,%ymm1\nvmovups %ymm1,32(%rcx)\nvsubps %ymm10,%ymm4,%ymm1\n"
"vsubps %ymm10,%ymm6,%ymm10\nvfmadd231ps %ymm0,%ymm1,%ymm12\nvsubps %ymm8,%ymm9,%ymm9\nvmovups -416(%rax),%ymm1\n"
"vmovups -320(%rsi),%ymm0\nvfmadd231ps %ymm9,%ymm10,%ymm2\nvsubps %ymm8,%ymm1,%ymm9\nvsubps %ymm0,%ymm6,%ymm10\n"
"vfmadd231ps %ymm9,%ymm10,%ymm11\nvsubps %ymm0,%ymm4,%ymm10\nvsubps %ymm14,%ymm1,%ymm9\nvfmadd213ps 64(%rcx),%ymm0,%ymm1\n"
"vfmadd231ps %ymm9,%ymm10,%ymm5\nvbroadcastss 104(%rdi),%ymm10\nvmovups -384(%rax),%ymm9\nprefetcht0 960(%r9)\n"
"vmovups -288(%rsi),%ymm0\nvsubps %ymm8,%ymm9,%ymm8\nvsubps %ymm0,%ymm4,%ymm4\nvsubps %ymm14,%ymm9,%ymm14\n"
"vsubps %ymm0,%ymm6,%ymm6\nvfmadd231ps %ymm14,%ymm4,%ymm7\nvbroadcastss -108(%rdi),%ymm14\nvbroadcastss -24(%rdi),%ymm4\n"
"vfmadd231ps %ymm8,%ymm6,%ymm3\nvmovups 576(%rsi),%ymm8\n{vex3} vmovups 0x180(%rsi),%ymm6\nvfmadd213ps 96(%rcx),%ymm0,%ymm9\n"
"vmovups 480(%rsi),%ymm0\nvfmadd231ps %ymm6,%ymm10,%ymm15\nvfmadd231ps %ymm0,%ymm10,%ymm3\nvfmadd231ps %ymm0,%ymm4,%ymm7\n"
"vmovups 416(%rsi),%ymm0\nvfmadd231ps %ymm0,%ymm10,%ymm2\nvfmadd231ps %ymm6,%ymm4,%ymm13\nvfmadd231ps %ymm0,%ymm4,%ymm12\n"
"vmovups 448(%rsi),%ymm6\nvmovups 512(%rsi),%ymm0\nvfmadd231ps %ymm6,%ymm4,%ymm5\nvmovups 544(%rsi),%ymm4\n"
"vfmadd231ps %ymm6,%ymm10,%ymm11\nvbroadcastss -20(%rdi),%ymm10\nvfmadd231ps %ymm0,%ymm10,%ymm13\n"
"vfmadd231ps %ymm4,%ymm10,%ymm12\nvbroadcastss 108(%rdi),%ymm6\nvfmadd231ps %ymm4,%ymm6,%ymm2\nvmovups 608(%rsi),%ymm4\n"
"vfmadd231ps %ymm8,%ymm6,%ymm11\nvfmadd231ps %ymm8,%ymm10,%ymm5\nvfmadd231ps %ymm0,%ymm6,%ymm15\nvfmadd231ps %ymm4,%ymm6,%ymm3\n"
"prefetcht0 1920(%r9)\nvbroadcastss -44(%rdi),%ymm8\nvfmadd231ps %ymm4,%ymm10,%ymm7\nvmovups -288(%rax),%ymm10\n"
"{vex3} vmovups -0xc0(%rsi),%ymm0\nvsubps %ymm0,%ymm14,%ymm4\nvsubps %ymm8,%ymm10,%ymm6\nvfmadd231ps %ymm6,%ymm4,%ymm5\n"
"vbroadcastss 20(%rdi),%ymm6\nvfmadd231ps %ymm0,%ymm10,%ymm1\nvbroadcastss 84(%rdi),%ymm4\nvsubps %ymm4,%ymm10,%ymm10\n"
"vsubps %ymm0,%ymm6,%ymm0\nvfmadd231ps %ymm10,%ymm0,%ymm11\nvmovups %ymm1,64(%rcx)\nvmovups -160(%rsi),%ymm10\n"
"vmovups -256(%rax),%ymm1\nvfmadd231ps %ymm10,%ymm1,%ymm9\nvsubps %ymm10,%ymm14,%ymm0\nvmovups %ymm9,96(%rcx)\n"
"vsubps %ymm8,%ymm1,%ymm9\nvsubps %ymm10,%ymm6,%ymm10\nprefetcht0 1984(%r9)\nvsubps %ymm4,%ymm1,%ymm1\n"
"vfmadd231ps %ymm1,%ymm10,%ymm3\nvfmadd231ps %ymm9,%ymm0,%ymm7\nvmovups -352(%rax),%ymm10\nvmovups -256(%rsi),%ymm9\n"
"vsubps %ymm8,%ymm10,%ymm0\nvsubps %ymm9,%ymm14,%ymm1\nvfmadd231ps %ymm0,%ymm1,%ymm13\nvsubps %ymm4,%ymm10,%ymm0\n"
"vfmadd213ps 0(%rcx),%ymm9,%ymm10\nvmovups -320(%rax),%ymm1\nvsubps %ymm9,%ymm6,%ymm9\nvfmadd231ps %ymm0,%ymm9,%ymm15\n"
"vsubps %ymm8,%ymm1,%ymm8\nvmovups -224(%rsi),%ymm9\nvsubps %ymm4,%ymm1,%ymm0\nvmovups -224(%rax),%ymm4\nvsubps %ymm9,%ymm6,%ymm6\n"
"vfmadd231ps %ymm0,%ymm6,%ymm2\n{vex3} vmovups 0x2a0(%rsi),%ymm0\nvsubps %ymm9,%ymm14,%ymm14\nvfmadd213ps 32(%rcx),%ymm9,%ymm1\n"
"vmovups 736(%rsi),%ymm9\nvbroadcastss 88(%rdi),%ymm6\nvfmadd231ps %ymm8,%ymm14,%ymm12\nvbroadcastss -16(%rdi),%ymm8\n"
"vbroadcastss 112(%rdi),%ymm14\nvfmadd231ps %ymm0,%ymm14,%ymm2\nvfmadd231ps %ymm0,%ymm8,%ymm12\nvmovups 640(%rsi),%ymm0\n"
"vfmadd231ps %ymm0,%ymm14,%ymm15\nvfmadd231ps %ymm0,%ymm8,%ymm13\nvmovups 704(%rsi),%ymm0\nvfmadd231ps %ymm9,%ymm8,%ymm7\n"
"vfmadd231ps %ymm0,%ymm8,%ymm5\nvmovups 768(%rsi),%ymm8\nvfmadd231ps %ymm0,%ymm14,%ymm11\nvfmadd231ps %ymm9,%ymm14,%ymm3\n"
"{vex3} vmovups 0x320(%rsi),%ymm14\nvbroadcastss -12(%rdi),%ymm9\nvbroadcastss 116(%rdi),%ymm0\nvfmadd231ps %ymm8,%ymm0,%ymm15\n"
"vfmadd231ps %ymm14,%ymm0,%ymm2\nvfmadd231ps %ymm8,%ymm9,%ymm13\nvmovups 832(%rsi),%ymm8\nvfmadd231ps %ymm14,%ymm9,%ymm12\n"
"{vex3} vmovups 0x360(%rsi),%ymm14\nvfmadd231ps %ymm14,%ymm9,%ymm7\nvfmadd231ps %ymm14,%ymm0,%ymm3\nvbroadcastss 24(%rdi),%ymm14\n"
"vfmadd231ps %ymm8,%ymm0,%ymm11\nvfmadd231ps %ymm8,%ymm9,%ymm5\nvmovups -128(%rsi),%ymm8\nvsubps %ymm6,%ymm4,%ymm0\n"
"vsubps %ymm8,%ymm14,%ymm9\nvfmadd231ps %ymm0,%ymm9,%ymm15\nvbroadcastss -104(%rdi),%ymm9\nvbroadcastss -40(%rdi),%ymm0\n"
"vfmadd231ps %ymm8,%ymm4,%ymm10\nvsubps %ymm0,%ymm4,%ymm4\nvmovups %ymm10,0(%rcx)\nvsubps %ymm8,%ymm9,%ymm10\n"
"vfmadd231ps %ymm4,%ymm10,%ymm13\nvmovups -96(%rsi),%ymm10\nvsubps %ymm10,%ymm9,%ymm8\nvmovups -192(%rax),%ymm4\n"
"vfmadd231ps %ymm10,%ymm4,%ymm1\nvmovups %ymm1,32(%rcx)\n{vex3} vsubps %ymm6,%ymm4,%ymm1\nvsubps %ymm0,%ymm4,%ymm4\n"
"vsubps %ymm10,%ymm14,%ymm10\nvfmadd231ps %ymm4,%ymm8,%ymm12\nvfmadd231ps %ymm1,%ymm10,%ymm2\nvmovups -64(%rsi),%ymm10\n"
"vmovups -160(%rax),%ymm8\nvsubps %ymm10,%ymm9,%ymm1\nvsubps %ymm0,%ymm8,%ymm4\nvfmadd231ps %ymm4,%ymm1,%ymm5\n"
"vsubps %ymm6,%ymm8,%ymm1\nvsubps %ymm10,%ymm14,%ymm4\nvfmadd213ps 64(%rcx),%ymm10,%ymm8\nvfmadd231ps %ymm1,%ymm4,%ymm11\n"
"vmovups -32(%rsi),%ymm10\n{vex3} vmovups -0x80(%rax),%ymm1\nvmovups 992(%rsi),%ymm4\nvsubps %ymm6,%ymm1,%ymm6\nvsubps %ymm10,%ymm14,%ymm14\n"
"vsubps %ymm10,%ymm9,%ymm9\nvsubps %ymm0,%ymm1,%ymm0\nvfmadd213ps 96(%rcx),%ymm10,%ymm1\nvfmadd231ps %ymm0,%ymm9,%ymm7\n"
"vfmadd231ps %ymm6,%ymm14,%ymm3\nvbroadcastss -8(%rdi),%ymm10\n{vex3} vmovups 0x380(%rsi),%ymm9\nvbroadcastss 120(%rdi),%ymm14\n"
"{vex3} vmovups 0x3a0(%rsi),%ymm0\nvfmadd231ps %ymm9,%ymm10,%ymm13\nvfmadd231ps %ymm0,%ymm10,%ymm12\nvfmadd231ps %ymm9,%ymm14,%ymm15\n"
"vmovups 1024(%rsi),%ymm9\n{vex3} vmovups 0x3c0(%rsi),%ymm6\nvfmadd231ps %ymm4,%ymm10,%ymm7\nvfmadd231ps %ymm6,%ymm10,%ymm5\n"
"vfmadd231ps %ymm0,%ymm14,%ymm2\nvfmadd231ps %ymm6,%ymm14,%ymm11\nvmovups 64(%rsi),%ymm10\nvbroadcastss -4(%rdi),%ymm0\n"
"vfmadd231ps %ymm4,%ymm14,%ymm3\nvmovups 1056(%rsi),%ymm14\n{vex3} vmovups 0x440(%rsi),%ymm6\nvbroadcastss 124(%rdi),%ymm4\n"
"vfmadd231ps %ymm9,%ymm0,%ymm13\nvfmadd231ps %ymm14,%ymm0,%ymm12\nvfmadd231ps %ymm9,%ymm4,%ymm15\nvfmadd231ps %ymm6,%ymm0,%ymm5\n"
"vfmadd231ps %ymm14,%ymm4,%ymm2\nvbroadcastss 92(%rdi),%ymm9\n{vex3} vmovups 0x460(%rsi),%ymm14\nvfmadd231ps %ymm6,%ymm4,%ymm11\n"
"vfmadd231ps %ymm14,%ymm0,%ymm7\nvmovups -32(%rax),%ymm0\nvbroadcastss -100(%rdi),%ymm6\nvfmadd231ps %ymm14,%ymm4,%ymm3\n"
"vbroadcastss -36(%rdi),%ymm14\nvfmadd231ps %ymm10,%ymm0,%ymm8\nvsubps %ymm10,%ymm6,%ymm4\nvmovups %ymm8,64(%rcx)\n"
"vsubps %ymm14,%ymm0,%ymm8\nvfmadd231ps %ymm8,%ymm4,%ymm5\nvbroadcastss 28(%rdi),%ymm8\nvsubps %ymm10,%ymm8,%ymm10\n"
"vsubps %ymm9,%ymm0,%ymm0\nvfmadd231ps %ymm0,%ymm10,%ymm11\nvmovups 0(%rax),%ymm10\nvmovups 96(%rsi),%ymm4\n"
"vsubps %ymm14,%ymm10,%ymm0\nvfmadd231ps %ymm4,%ymm10,%ymm1\nvsubps %ymm9,%ymm10,%ymm10\nvmovups %ymm1,96(%rcx)\n"
"vsubps %ymm4,%ymm6,%ymm1\nvfmadd231ps %ymm0,%ymm1,%ymm7\nvsubps %ymm4,%ymm8,%ymm0\nvmovups -96(%rax),%ymm1\n"
"vfmadd231ps %ymm10,%ymm0,%ymm3\nvmovups 0(%rsi),%ymm10\nvsubps %ymm10,%ymm8,%ymm4\nvsubps %ymm9,%ymm1,%ymm0\n"
"vfmadd231ps %ymm0,%ymm4,%ymm15\nvsubps %ymm14,%ymm1,%ymm0\nvsubps %ymm10,%ymm6,%ymm4\nvfmadd231ps %ymm0,%ymm4,%ymm13\n"
"vmovups -64(%rax),%ymm0\nvmovups 32(%rsi),%ymm4\nvsubps %ymm14,%ymm0,%ymm14\nvsubps %ymm4,%ymm8,%ymm8\nvsubps %ymm4,%ymm6,%ymm6\n"
"vsubps %ymm9,%ymm0,%ymm9\nvfmadd213ps 32(%rcx),%ymm4,%ymm0\nvfmadd231ps %ymm9,%ymm8,%ymm2\nvfmadd213ps 0(%rcx),%ymm10,%ymm1\n"
"vmovups 3840(%r9),%ymm10\nvfmadd231ps %ymm14,%ymm6,%ymm12\nvmovups %ymm0,32(%rcx)\nvmovups 3456(%r9),%ymm8\nvmovups 3584(%r9),%ymm9\n"
"vmovups 3712(%r9),%ymm14\nvmulps 3776(%r9),%ymm14,%ymm14\nvmulps 3904(%r9),%ymm10,%ymm10\nvmulps 3520(%r9),%ymm8,%ymm8\n"
"vmulps 3648(%r9),%ymm9,%ymm9\nvshufps $78,%ymm10,%ymm14,%ymm0\nvblendps $204,%ymm10,%ymm14,%ymm10\nvblendps $204,%ymm9,%ymm8,%ymm14\n"
"vshufps $78,%ymm9,%ymm8,%ymm8\nvaddps %ymm10,%ymm0,%ymm10\nvaddps %ymm14,%ymm8,%ymm8\nvshufps $136,%ymm8,%ymm10,%ymm9\n"
"vshufps $221,%ymm8,%ymm10,%ymm14\nvaddps %ymm14,%ymm9,%ymm10\nvmovups 3328(%r9),%ymm14\nvmovups 2944(%r9),%ymm8\n"
"vmulps 3008(%r9),%ymm8,%ymm8\nvmovups 3072(%r9),%ymm9\nvmulps 3392(%r9),%ymm14,%ymm14\nvmovups 3200(%r9),%ymm0\n"
"vmulps 3136(%r9),%ymm9,%ymm9\nvmulps 3264(%r9),%ymm0,%ymm0\nvblendps $204,%ymm14,%ymm0,%ymm6\nvblendps $204,%ymm9,%ymm8,%ymm4\n"
"vshufps $78,%ymm9,%ymm8,%ymm8\nvshufps $78,%ymm14,%ymm0,%ymm9\nvaddps %ymm6,%ymm9,%ymm9\nvaddps %ymm4,%ymm8,%ymm8\n"
"vshufps $221,%ymm8,%ymm9,%ymm14\nvshufps $136,%ymm8,%ymm9,%ymm8\nvmovups %ymm1,0(%rcx)\nvaddps %ymm14,%ymm8,%ymm8\n"
"vperm2f128 $33,%ymm8,%ymm10,%ymm9\nvmovups 512(%r9),%ymm14\nvblendps $240,%ymm8,%ymm10,%ymm10\nvmovups 768(%r9),%ymm8\n"
"vmovups 640(%r9),%ymm0\nvaddps %ymm10,%ymm9,%ymm10\nvmovups 384(%r9),%ymm9\n{vex3} vmovups %ymm10,-0x80(%rcx)\n"
"vmulps 576(%r9),%ymm14,%ymm10\nvmulps 448(%r9),%ymm9,%ymm9\nvshufps $78,%ymm10,%ymm9,%ymm1\nvmulps 832(%r9),%ymm8,%ymm8\n"
"vmulps 704(%r9),%ymm0,%ymm0\nvshufps $78,%ymm8,%ymm0,%ymm6\nvblendps $204,%ymm8,%ymm0,%ymm8\nvmovups -128(%r9),%ymm4\n"
"vmovups 0(%r9),%ymm14\nvblendps $204,%ymm10,%ymm9,%ymm10\nvmovups 256(%r9),%ymm9\nvaddps %ymm8,%ymm6,%ymm8\n"
"vmulps -64(%r9),%ymm4,%ymm6\nvmulps 320(%r9),%ymm9,%ymm9\nvmulps 64(%r9),%ymm14,%ymm14\nvmovups 128(%r9),%ymm0\n"
"vmulps 192(%r9),%ymm0,%ymm0\nvblendps $204,%ymm9,%ymm0,%ymm4\nvshufps $78,%ymm9,%ymm0,%ymm9\nvblendps $204,%ymm14,%ymm6,%ymm0\n"
"vshufps $78,%ymm14,%ymm6,%ymm14\nvaddps %ymm10,%ymm1,%ymm10\nvaddps %ymm4,%ymm9,%ymm9\nvaddps %ymm0,%ymm14,%ymm14\n"
"vshufps $221,%ymm10,%ymm8,%ymm0\nvshufps $136,%ymm10,%ymm8,%ymm10\nvshufps $221,%ymm14,%ymm9,%ymm8\nvshufps $136,%ymm14,%ymm9,%ymm9\n"
"vaddps %ymm8,%ymm9,%ymm8\nvaddps %ymm0,%ymm10,%ymm10\nvmovups 2816(%r9),%ymm9\nvmovups 2560(%r9),%ymm14\n"
"vperm2f128 $33,%ymm8,%ymm10,%ymm6\nvblendps $240,%ymm8,%ymm10,%ymm10\nvmulps 2880(%r9),%ymm9,%ymm9\nvmulps 2624(%r9),%ymm14,%ymm14\n"
"vmovups 2688(%r9),%ymm1\nvmovups 2304(%r9),%ymm4\nvmulps 2752(%r9),%ymm1,%ymm8\nvaddps %ymm10,%ymm6,%ymm10\n"
"vblendps $204,%ymm9,%ymm8,%ymm6\nvshufps $78,%ymm9,%ymm8,%ymm8\nvmovups 2432(%r9),%ymm9\nvmulps 2496(%r9),%ymm9,%ymm9\n"
"vblendps $204,%ymm14,%ymm9,%ymm0\nvaddps %ymm6,%ymm8,%ymm8\nvshufps $78,%ymm14,%ymm9,%ymm9\nvmovups 1792(%r9),%ymm1\n"
"vaddps %ymm0,%ymm9,%ymm9\nvmovups %ymm10,-32(%rcx)\nvshufps $221,%ymm9,%ymm8,%ymm14\nvshufps $136,%ymm9,%ymm8,%ymm8\n"
"vmovups 2176(%r9),%ymm9\nvmulps 2240(%r9),%ymm9,%ymm9\nvmulps 2368(%r9),%ymm4,%ymm10\nvmovups 1920(%r9),%ymm0\n"
"vmovups 2048(%r9),%ymm6\nvaddps %ymm14,%ymm8,%ymm8\nvshufps $78,%ymm10,%ymm9,%ymm4\nvmulps 2112(%r9),%ymm6,%ymm14\n"
"vblendps $204,%ymm10,%ymm9,%ymm10\nvmulps 1984(%r9),%ymm0,%ymm9\nvmulps 1856(%r9),%ymm1,%ymm0\nvmovups 1408(%r9),%ymm1\n"
"vshufps $78,%ymm14,%ymm9,%ymm6\nvblendps $204,%ymm14,%ymm9,%ymm9\nvmovups 1664(%r9),%ymm14\nvaddps %ymm10,%ymm4,%ymm10\n"
"vaddps %ymm9,%ymm6,%ymm9\nvmulps 1728(%r9),%ymm14,%ymm14\nvshufps $136,%ymm9,%ymm10,%ymm6\nvshufps $221,%ymm9,%ymm10,%ymm10\n"
"vshufps $78,%ymm0,%ymm14,%ymm9\nvmovups 1536(%r9),%ymm4\nvaddps %ymm10,%ymm6,%ymm10\nvperm2f128 $33,%ymm10,%ymm8,%ymm6\n"
"vblendps $240,%ymm10,%ymm8,%ymm10\nvaddps %ymm10,%ymm6,%ymm10\nvmovups 1152(%r9),%ymm8\nvmovups 1280(%r9),%ymm6\n"
"vmulps 1600(%r9),%ymm4,%ymm4\nvblendps $204,%ymm0,%ymm14,%ymm14\nvmulps 1472(%r9),%ymm1,%ymm1\nvaddps %ymm14,%ymm9,%ymm9\n"
"vmovups %ymm10,-96(%rcx)\nvblendps $204,%ymm4,%ymm1,%ymm10\nvshufps $78,%ymm4,%ymm1,%ymm14\nvaddps %ymm10,%ymm14,%ymm10\n"
"vmovups 896(%r9),%ymm14\nvmulps 1216(%r9),%ymm8,%ymm8\nvmulps 960(%r9),%ymm14,%ymm14\nvshufps $136,%ymm10,%ymm9,%ymm0\n"
"vshufps $221,%ymm10,%ymm9,%ymm10\nvmovups 1024(%r9),%ymm9\nvmulps 1088(%r9),%ymm9,%ymm9\nvmulps 1344(%r9),%ymm6,%ymm1\n"
"vblendps $204,%ymm1,%ymm8,%ymm6\nvaddps %ymm10,%ymm0,%ymm10\nvmovups 96(%rcx),%ymm0\nvshufps $78,%ymm1,%ymm8,%ymm8\n"
"vshufps $78,%ymm9,%ymm14,%ymm1\nvblendps $204,%ymm9,%ymm14,%ymm9\nvaddps %ymm6,%ymm8,%ymm8\nvmovups 0(%rcx),%ymm14\n"
"vaddps %ymm9,%ymm1,%ymm9\nvshufps $136,%ymm9,%ymm8,%ymm1\nvshufps $221,%ymm9,%ymm8,%ymm8\nvaddps %ymm8,%ymm1,%ymm8\n"
"vblendps $240,%ymm8,%ymm10,%ymm9\nvperm2f128 $33,%ymm8,%ymm10,%ymm10\nmovq $-256,%r9\nvaddps %ymm9,%ymm10,%ymm10\nvmovups 32(%rcx),%ymm6\n"
"movq $8,%r10\nvmovups %ymm10,-64(%rcx)\nvmovups %ymm10,-104(%rsp)\nvbroadcastss 0(%r8),%ymm10\n"
"vbroadcastss 4(%r8),%ymm9\nvaddps %ymm10,%ymm14,%ymm1\nvaddps %ymm10,%ymm0,%ymm8\n{vex3} vaddps %ymm1,%ymm13,%ymm13\n"
"vaddps %ymm8,%ymm7,%ymm8\nvaddps %ymm9,%ymm0,%ymm1\nvmovups 64(%rcx),%ymm4\nvmovups %ymm8,-32(%rdx)\nvaddps %ymm10,%ymm6,%ymm7\n"
"{vex3} vaddps %ymm1,%ymm3,%ymm3\nvaddps %ymm9,%ymm14,%ymm1\nvaddps %ymm9,%ymm6,%ymm8\nvaddps %ymm1,%ymm15,%ymm15\n"
"vaddps %ymm7,%ymm12,%ymm12\nvaddps %ymm9,%ymm4,%ymm9\nvmovups %ymm12,-96(%rdx)\nvaddps %ymm8,%ymm2,%ymm12\n"
"vaddps %ymm10,%ymm4,%ymm10\nvmovups -32(%rcx),%ymm8\nvmulps %ymm8,%ymm8,%ymm8\n{vex3} vmovups %ymm13,-0x80(%rdx)\n"
"vmovups -128(%rcx),%ymm2\nvaddps %ymm9,%ymm11,%ymm11\nvfmadd231ps %ymm2,%ymm2,%ymm8\nvmovups %ymm15,0(%rdx)\n"
"{vex3} vmovups %ymm12,0x20(%rdx)\nvaddps %ymm10,%ymm5,%ymm12\nvmovups -96(%rcx),%ymm7\nvmulps %ymm6,%ymm6,%ymm1\n"
"vmovups %ymm3,96(%rdx)\nvmulps %ymm14,%ymm14,%ymm5\nvmovups %ymm12,-64(%rdx)\nvmovups %ymm11,64(%rdx)\n"
"vfmadd231ps %ymm0,%ymm0,%ymm1\nvfmadd231ps %ymm4,%ymm4,%ymm5\naddq %r9,%rdx\naddq %r10,%r8\nvfmadd231ps %ymm7,%ymm7,%ymm8\n"
"addq %r9,%rdi\nvmovups %ymm8,-72(%rsp)\nvbroadcastss 0(%r8),%ymm9\nvaddps %ymm1,%ymm5,%ymm3\nvbroadcastss 4(%r8),%ymm15\n"
"vaddps %ymm15,%ymm14,%ymm12\nvaddps %ymm9,%ymm4,%ymm10\nvaddps %ymm9,%ymm0,%ymm11\nvpaddd 9f(%rip),%ymm3,%ymm1\n"
"vmovups %ymm1,-40(%rsp)\nvaddps %ymm9,%ymm14,%ymm8\nvaddps %ymm9,%ymm6,%ymm9\nvaddps %ymm15,%ymm6,%ymm13\n"
"vaddps %ymm15,%ymm4,%ymm14\nvaddps %ymm15,%ymm0,%ymm15\njmp 1f\n.org challenge_gemm+4864,0xcc\n"
"1:\nvbroadcastss 32(%rdi),%ymm0\nvmovups 32(%rax),%ymm1\nvmovups 96(%rax),%ymm3\n"
"vmovups 160(%rax),%ymm4\nvbroadcastss -96(%rdi),%ymm5\nvmovups 64(%rax),%ymm2\nvfmadd231ps %ymm2,%ymm5,%ymm9\n"
"vfmadd231ps %ymm1,%ymm5,%ymm8\nvbroadcastss 64(%rdi),%ymm6\nvfmadd231ps %ymm1,%ymm0,%ymm12\nvmovups 128(%rax),%ymm1\n"
"vfmadd231ps %ymm2,%ymm0,%ymm13\nvbroadcastss -64(%rdi),%ymm2\nvmovups -992(%rax),%ymm7\nvfmadd231ps %ymm1,%ymm5,%ymm11\n"
"vfmadd231ps %ymm3,%ymm0,%ymm14\nvfmadd231ps %ymm3,%ymm5,%ymm10\nvfmadd231ps %ymm1,%ymm0,%ymm15\n{vex3} vmovups 0xe0(%rax),%ymm0\n"
"vbroadcastss -92(%rdi),%ymm1\nvbroadcastss 36(%rdi),%ymm3\nvfmadd231ps %ymm4,%ymm1,%ymm8\nvmovups 192(%rax),%ymm5\n"
"vfmadd231ps %ymm4,%ymm3,%ymm12\nvfmadd231ps %ymm5,%ymm1,%ymm9\nvbroadcastss 0(%rdi),%ymm4\nvfmadd231ps %ymm0,%ymm1,%ymm10\n"
"vfmadd231ps %ymm0,%ymm3,%ymm14\nvfmadd231ps %ymm5,%ymm3,%ymm13\nvmovups 256(%rax),%ymm0\nvfmadd231ps %ymm0,%ymm1,%ymm11\n"
"vmovups -896(%rsi),%ymm1\nvbroadcastss -128(%rdi),%ymm5\nvfmadd231ps %ymm0,%ymm3,%ymm15\nvsubps %ymm1,%ymm5,%ymm0\n"
"vsubps %ymm1,%ymm4,%ymm1\nvsubps %ymm6,%ymm7,%ymm3\nvfmadd231ps %ymm3,%ymm1,%ymm12\nvmovups -864(%rsi),%ymm1\n"
"vmovups -960(%rax),%ymm3\n{vex3} vsubps %ymm2,%ymm7,%ymm7\nvfmadd231ps %ymm7,%ymm0,%ymm8\nvsubps %ymm2,%ymm3,%ymm0\n"
"vsubps %ymm6,%ymm3,%ymm3\nvsubps %ymm1,%ymm4,%ymm7\nvsubps %ymm1,%ymm5,%ymm1\nvfmadd231ps %ymm3,%ymm7,%ymm13\n"
"vfmadd231ps %ymm0,%ymm1,%ymm9\nvmovups -928(%rax),%ymm0\nvmovups -832(%rsi),%ymm1\n{vex3} vsubps %ymm1,%ymm5,%ymm3\n"
"vsubps %ymm2,%ymm0,%ymm7\nvfmadd231ps %ymm7,%ymm3,%ymm10\nvmovups -896(%rax),%ymm3\nvbroadcastsd 40(%rdi),%ymm7\n"
"vsubps %ymm1,%ymm4,%ymm1\nvsubps %ymm6,%ymm0,%ymm0\nvfmadd231ps %ymm0,%ymm1,%ymm14\nvmovups -800(%rsi),%ymm0\n"
"vsubps %ymm0,%ymm5,%ymm1\nvsubps %ymm2,%ymm3,%ymm2\nvmovups 416(%rax),%ymm5\n{vex3} vsubps %ymm0,%ymm4,%ymm0\nvsubps %ymm6,%ymm3,%ymm3\n"
"vmovshdup %ymm7,%ymm4\nvbroadcastss -84(%rdi),%ymm6\nvfmadd231ps %ymm3,%ymm0,%ymm15\nvfmadd231ps %ymm2,%ymm1,%ymm11\n"
"vmovups 288(%rax),%ymm0\nvmovups 448(%rax),%ymm1\nvfmadd231ps %ymm5,%ymm4,%ymm12\nvfmadd231ps %ymm5,%ymm6,%ymm8\n"
"vbroadcastss 68(%rdi),%ymm2\nvfmadd231ps %ymm1,%ymm4,%ymm13\nvfmadd231ps %ymm1,%ymm6,%ymm9\nvmovups 480(%rax),%ymm1\n"
"vfmadd231ps %ymm1,%ymm6,%ymm10\nvmovups 512(%rax),%ymm3\nvfmadd231ps %ymm3,%ymm6,%ymm11\nvfmadd231ps %ymm1,%ymm4,%ymm14\n"
"{vex3} vmovups -0x360(%rax),%ymm1\nvfmadd231ps %ymm3,%ymm4,%ymm15\nvbroadcastss -60(%rdi),%ymm4\nvmovups 320(%rax),%ymm3\n"
"vbroadcastss -88(%rdi),%ymm5\n{vex3} vmovups 0x160(%rax),%ymm6\nvmovsldup %ymm7,%ymm7\nvfmadd231ps %ymm0,%ymm5,%ymm8\n"
"vfmadd231ps %ymm0,%ymm7,%ymm12\nvfmadd231ps %ymm3,%ymm7,%ymm13\nvfmadd231ps %ymm3,%ymm5,%ymm9\nvmovups 384(%rax),%ymm0\n"
"{vex3} vmovups -0x300(%rsi),%ymm3\nvfmadd231ps %ymm6,%ymm7,%ymm14\nvfmadd231ps %ymm6,%ymm5,%ymm10\nvfmadd231ps %ymm0,%ymm5,%ymm11\n"
"vfmadd231ps %ymm0,%ymm7,%ymm15\nvbroadcastss 4(%rdi),%ymm0\nvbroadcastss -124(%rdi),%ymm5\nvsubps %ymm4,%ymm1,%ymm6\n"
"vsubps %ymm2,%ymm1,%ymm1\nvsubps %ymm3,%ymm5,%ymm7\nvsubps %ymm3,%ymm0,%ymm3\nvfmadd231ps %ymm6,%ymm7,%ymm8\n"
"vfmadd231ps %ymm1,%ymm3,%ymm12\nvmovups -832(%rax),%ymm1\nvmovups -736(%rsi),%ymm3\nvsubps %ymm4,%ymm1,%ymm7\n"
"{vex3} vsubps %ymm2,%ymm1,%ymm1\nvsubps %ymm3,%ymm0,%ymm6\nvsubps %ymm3,%ymm5,%ymm3\nvfmadd231ps %ymm1,%ymm6,%ymm13\n"
"vfmadd231ps %ymm7,%ymm3,%ymm9\nvmovups -704(%rsi),%ymm1\n{vex3} vmovups -0x320(%rax),%ymm3\nvsubps %ymm4,%ymm3,%ymm6\n"
"vsubps %ymm1,%ymm5,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\nvmovups -672(%rsi),%ymm6\nvmovups -768(%rax),%ymm7\n"
"vsubps %ymm2,%ymm3,%ymm3\nvsubps %ymm1,%ymm0,%ymm1\nvfmadd231ps %ymm3,%ymm1,%ymm14\nvsubps %ymm4,%ymm7,%ymm1\n"
"vsubps %ymm6,%ymm5,%ymm3\nvbroadcastss 52(%rdi),%ymm4\nvmovups 608(%rax),%ymm5\n{vex3} vsubps %ymm6,%ymm0,%ymm0\n"
"{vex3} vsubps %ymm2,%ymm7,%ymm2\nvfmadd231ps %ymm1,%ymm3,%ymm11\nvfmadd231ps %ymm2,%ymm0,%ymm15\nvbroadcastss -76(%rdi),%ymm0\n"
"vmovups 672(%rax),%ymm1\nvfmadd231ps %ymm1,%ymm0,%ymm8\nvmovups 704(%rax),%ymm2\nvfmadd231ps %ymm2,%ymm4,%ymm13\n"
"vfmadd231ps %ymm1,%ymm4,%ymm12\nvbroadcastss 72(%rdi),%ymm1\nvmovups 736(%rax),%ymm3\nvmovups 768(%rax),%ymm6\n"
"vfmadd231ps %ymm2,%ymm0,%ymm9\nvfmadd231ps %ymm3,%ymm4,%ymm14\nvfmadd231ps %ymm3,%ymm0,%ymm10\nvfmadd231ps %ymm6,%ymm0,%ymm11\n"
"vfmadd231ps %ymm6,%ymm4,%ymm15\nvmovups 544(%rax),%ymm0\nvmovups 576(%rax),%ymm2\nvbroadcastss -120(%rdi),%ymm3\n"
"vbroadcastss 8(%rdi),%ymm4\nvbroadcastss 48(%rdi),%ymm6\nvbroadcastss -80(%rdi),%ymm7\nvfmadd231ps %ymm0,%ymm7,%ymm8\n"
"vfmadd231ps %ymm0,%ymm6,%ymm12\nvfmadd231ps %ymm2,%ymm6,%ymm13\nvfmadd231ps %ymm2,%ymm7,%ymm9\nvbroadcastss -56(%rdi),%ymm0\n"
"vfmadd231ps %ymm5,%ymm7,%ymm10\nvfmadd231ps %ymm5,%ymm6,%ymm14\nvmovups 640(%rax),%ymm2\nvfmadd231ps %ymm2,%ymm7,%ymm11\n"
"vfmadd231ps %ymm2,%ymm6,%ymm15\nvmovups -736(%rax),%ymm2\nvmovups -640(%rsi),%ymm5\nvsubps %ymm0,%ymm2,%ymm6\n"
"vsubps %ymm5,%ymm4,%ymm7\nvsubps %ymm5,%ymm3,%ymm5\nvsubps %ymm1,%ymm2,%ymm2\nvfmadd231ps %ymm6,%ymm5,%ymm8\n"
"vfmadd231ps %ymm2,%ymm7,%ymm12\nvmovups -704(%rax),%ymm2\nvmovups -608(%rsi),%ymm5\nvsubps %ymm0,%ymm2,%ymm6\n"
"vsubps %ymm1,%ymm2,%ymm2\nvsubps %ymm5,%ymm4,%ymm7\nvsubps %ymm5,%ymm3,%ymm5\nvfmadd231ps %ymm6,%ymm5,%ymm9\n"
"vfmadd231ps %ymm2,%ymm7,%ymm13\nvmovups -672(%rax),%ymm2\nvmovups -576(%rsi),%ymm5\nvsubps %ymm0,%ymm2,%ymm6\n"
"{vex3} vsubps %ymm5,%ymm3,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm10\nvmovups -640(%rax),%ymm6\nvmovups -544(%rsi),%ymm7\n"
"vsubps %ymm1,%ymm2,%ymm2\nvsubps %ymm5,%ymm4,%ymm5\nvsubps %ymm0,%ymm6,%ymm0\nvsubps %ymm7,%ymm3,%ymm3\n"
"vfmadd231ps %ymm2,%ymm5,%ymm14\nvfmadd231ps %ymm0,%ymm3,%ymm11\nvsubps %ymm7,%ymm4,%ymm0\nvmovups 800(%rax),%ymm2\n"
"vbroadcastss 60(%rdi),%ymm3\nvmovups 928(%rax),%ymm5\nvbroadcastss -68(%rdi),%ymm4\nvsubps %ymm1,%ymm6,%ymm1\n"
"vfmadd231ps %ymm1,%ymm0,%ymm15\nvfmadd231ps %ymm5,%ymm4,%ymm8\nvmovups 960(%rax),%ymm6\nvmovups 992(%rax),%ymm1\n"
"vfmadd231ps %ymm5,%ymm3,%ymm12\nvbroadcastss 76(%rdi),%ymm5\nvfmadd231ps %ymm6,%ymm3,%ymm13\nvfmadd231ps %ymm6,%ymm4,%ymm9\n"
"vmovups 1024(%rax),%ymm6\nvbroadcastss 12(%rdi),%ymm7\nvfmadd231ps %ymm1,%ymm3,%ymm14\nvfmadd231ps %ymm1,%ymm4,%ymm10\n"
"vfmadd231ps %ymm6,%ymm3,%ymm15\nvfmadd231ps %ymm6,%ymm4,%ymm11\nvbroadcastss -116(%rdi),%ymm0\nvbroadcastss 56(%rdi),%ymm1\n"
"vbroadcastss -52(%rdi),%ymm3\nvbroadcastss -72(%rdi),%ymm4\nvmovups 832(%rax),%ymm6\nvfmadd231ps %ymm2,%ymm4,%ymm8\n"
"vfmadd231ps %ymm2,%ymm1,%ymm12\nvfmadd231ps %ymm6,%ymm4,%ymm9\nvmovups 864(%rax),%ymm2\nvfmadd231ps %ymm2,%ymm4,%ymm10\n"
"vfmadd231ps %ymm6,%ymm1,%ymm13\nvmovups 896(%rax),%ymm6\nvfmadd231ps %ymm2,%ymm1,%ymm14\nvfmadd231ps %ymm6,%ymm4,%ymm11\n"
"vmovups -608(%rax),%ymm2\nvsubps %ymm3,%ymm2,%ymm4\nvfmadd231ps %ymm6,%ymm1,%ymm15\nvmovups -512(%rsi),%ymm1\n"
"vsubps %ymm5,%ymm2,%ymm2\nvsubps %ymm1,%ymm0,%ymm6\nvsubps %ymm1,%ymm7,%ymm1\nvfmadd231ps %ymm4,%ymm6,%ymm8\n"
"vmovups -576(%rax),%ymm4\nvmovups -480(%rsi),%ymm6\nvfmadd231ps %ymm2,%ymm1,%ymm12\nvsubps %ymm5,%ymm4,%ymm1\n"
"vsubps %ymm3,%ymm4,%ymm2\nvsubps %ymm6,%ymm7,%ymm4\nvsubps %ymm6,%ymm0,%ymm6\nvfmadd231ps %ymm2,%ymm6,%ymm9\n"
"vfmadd231ps %ymm1,%ymm4,%ymm13\n{vex3} vmovups -0x220(%rax),%ymm1\nvmovups -448(%rsi),%ymm2\nvsubps %ymm2,%ymm0,%ymm4\n"
"vsubps %ymm3,%ymm1,%ymm6\nvfmadd231ps %ymm6,%ymm4,%ymm10\nvsubps %ymm2,%ymm7,%ymm2\nvmovups -512(%rax),%ymm4\n"
"vmovups -416(%rsi),%ymm6\nvsubps %ymm6,%ymm0,%ymm0\nvsubps %ymm3,%ymm4,%ymm3\nvfmadd231ps %ymm3,%ymm0,%ymm11\n"
"vbroadcastss -32(%rdi),%ymm0\nvmovups 192(%rsi),%ymm3\nvsubps %ymm6,%ymm7,%ymm6\nvsubps %ymm5,%ymm1,%ymm1\n"
"vfmadd231ps %ymm1,%ymm2,%ymm14\nvsubps %ymm5,%ymm4,%ymm1\nvbroadcastss 96(%rdi),%ymm2\nvmovups 128(%rsi),%ymm4\n"
"vfmadd231ps %ymm1,%ymm6,%ymm15\nvmovups 160(%rsi),%ymm1\nvmovups -480(%rax),%ymm5\nvfmadd231ps %ymm1,%ymm0,%ymm9\n"
"vfmadd231ps %ymm4,%ymm2,%ymm12\nvfmadd231ps %ymm4,%ymm0,%ymm8\nvfmadd231ps %ymm1,%ymm2,%ymm13\nvbroadcastss -48(%rdi),%ymm1\n"
"vmovups 224(%rsi),%ymm4\nvfmadd231ps %ymm3,%ymm0,%ymm10\nvfmadd231ps %ymm3,%ymm2,%ymm14\nvfmadd231ps %ymm4,%ymm0,%ymm11\n"
"vfmadd231ps %ymm4,%ymm2,%ymm15\nvbroadcastss -112(%rdi),%ymm0\nvbroadcastss 100(%rdi),%ymm2\nvmovups 256(%rsi),%ymm3\n"
"vbroadcastss 16(%rdi),%ymm4\nvbroadcastss -28(%rdi),%ymm6\nvmovups 288(%rsi),%ymm7\nvfmadd231ps %ymm3,%ymm6,%ymm8\n"
"vfmadd231ps %ymm3,%ymm2,%ymm12\nvfmadd231ps %ymm7,%ymm6,%ymm9\nvmovups 320(%rsi),%ymm3\nvfmadd231ps %ymm3,%ymm6,%ymm10\n"
"vfmadd231ps %ymm7,%ymm2,%ymm13\nvmovups 352(%rsi),%ymm7\nvfmadd231ps %ymm3,%ymm2,%ymm14\nvfmadd231ps %ymm7,%ymm6,%ymm11\n"
"vbroadcastss 80(%rdi),%ymm3\nvmovups -384(%rsi),%ymm6\nvfmadd231ps %ymm7,%ymm2,%ymm15\nvsubps %ymm6,%ymm4,%ymm2\n"
"vsubps %ymm6,%ymm0,%ymm6\nvsubps %ymm1,%ymm5,%ymm7\nvsubps %ymm3,%ymm5,%ymm5\nvfmadd231ps %ymm7,%ymm6,%ymm8\n"
"vfmadd231ps %ymm5,%ymm2,%ymm12\nvmovups -448(%rax),%ymm2\nvmovups -352(%rsi),%ymm5\nvsubps %ymm5,%ymm0,%ymm6\n"
"{vex3} vsubps %ymm1,%ymm2,%ymm7\nvfmadd231ps %ymm7,%ymm6,%ymm9\nvsubps %ymm5,%ymm4,%ymm5\nvsubps %ymm3,%ymm2,%ymm2\n"
"vfmadd231ps %ymm2,%ymm5,%ymm13\n{vex3} vmovups -0x1a0(%rax),%ymm2\nvmovups -320(%rsi),%ymm5\nvsubps %ymm5,%ymm0,%ymm6\n"
"vsubps %ymm1,%ymm2,%ymm7\nvfmadd231ps %ymm7,%ymm6,%ymm10\nvsubps %ymm5,%ymm4,%ymm5\nvsubps %ymm3,%ymm2,%ymm2\n"
"vfmadd231ps %ymm2,%ymm5,%ymm14\nvmovups -384(%rax),%ymm2\nvmovups 384(%rsi),%ymm5\nvbroadcastss -44(%rdi),%ymm6\n"
"vmovups -288(%rsi),%ymm7\nvsubps %ymm1,%ymm2,%ymm1\nvsubps %ymm7,%ymm0,%ymm0\nvfmadd231ps %ymm1,%ymm0,%ymm11\n"
"vmovups -352(%rax),%ymm0\nvsubps %ymm7,%ymm4,%ymm1\nvsubps %ymm3,%ymm2,%ymm2\nvbroadcastss -24(%rdi),%ymm3\n"
"vbroadcastss 104(%rdi),%ymm4\nvmovups 416(%rsi),%ymm7\nvfmadd231ps %ymm2,%ymm1,%ymm15\nvfmadd231ps %ymm5,%ymm3,%ymm8\n"
"vfmadd231ps %ymm5,%ymm4,%ymm12\nvmovups 448(%rsi),%ymm1\nvfmadd231ps %ymm7,%ymm4,%ymm13\nvfmadd231ps %ymm7,%ymm3,%ymm9\n"
"vmovups 480(%rsi),%ymm2\nvfmadd231ps %ymm1,%ymm3,%ymm10\nvfmadd231ps %ymm1,%ymm4,%ymm14\nvmovups 512(%rsi),%ymm1\n"
"vfmadd231ps %ymm2,%ymm4,%ymm15\nvfmadd231ps %ymm2,%ymm3,%ymm11\nvmovups 544(%rsi),%ymm2\nvmovups 576(%rsi),%ymm3\n"
"vbroadcastss 20(%rdi),%ymm4\nvbroadcastss -20(%rdi),%ymm5\nvbroadcastss 108(%rdi),%ymm7\nvfmadd231ps %ymm1,%ymm5,%ymm8\n"
"vfmadd231ps %ymm1,%ymm7,%ymm12\nvfmadd231ps %ymm2,%ymm5,%ymm9\nvbroadcastss -108(%rdi),%ymm1\nvfmadd231ps %ymm3,%ymm5,%ymm10\n"
"vfmadd231ps %ymm2,%ymm7,%ymm13\nvmovups 608(%rsi),%ymm2\nvfmadd231ps %ymm3,%ymm7,%ymm14\nvfmadd231ps %ymm2,%ymm5,%ymm11\n"
"{vex3} vmovups -0x100(%rsi),%ymm3\nvsubps %ymm3,%ymm4,%ymm5\nvfmadd231ps %ymm2,%ymm7,%ymm15\nvbroadcastss 84(%rdi),%ymm2\n"
"vsubps %ymm3,%ymm1,%ymm3\nvsubps %ymm6,%ymm0,%ymm7\nvsubps %ymm2,%ymm0,%ymm0\nvfmadd231ps %ymm7,%ymm3,%ymm8\n"
"vmovups -224(%rsi),%ymm3\nvmovups -320(%rax),%ymm7\nvfmadd231ps %ymm0,%ymm5,%ymm12\nvsubps %ymm3,%ymm1,%ymm0\n"
"vsubps %ymm6,%ymm7,%ymm5\nvsubps %ymm2,%ymm7,%ymm7\nvsubps %ymm3,%ymm4,%ymm3\nvfmadd231ps %ymm5,%ymm0,%ymm9\n"
"vfmadd231ps %ymm7,%ymm3,%ymm13\nvmovups -288(%rax),%ymm0\nvmovups -192(%rsi),%ymm3\nvsubps %ymm3,%ymm1,%ymm5\n"
"vsubps %ymm6,%ymm0,%ymm7\nvfmadd231ps %ymm7,%ymm5,%ymm10\nvmovups -256(%rax),%ymm5\nvmovups -160(%rsi),%ymm7\n"
"vsubps %ymm3,%ymm4,%ymm3\nvsubps %ymm7,%ymm1,%ymm1\nvsubps %ymm6,%ymm5,%ymm6\nvsubps %ymm2,%ymm0,%ymm0\n"
"vfmadd231ps %ymm0,%ymm3,%ymm14\nvfmadd231ps %ymm6,%ymm1,%ymm11\nvsubps %ymm7,%ymm4,%ymm0\nvbroadcastss -40(%rdi),%ymm1\n"
"vbroadcastss -16(%rdi),%ymm3\nvbroadcastss 112(%rdi),%ymm4\nvbroadcastss 88(%rdi),%ymm6\nvsubps %ymm2,%ymm5,%ymm2\n"
"vfmadd231ps %ymm2,%ymm0,%ymm15\nvmovups 672(%rsi),%ymm0\nvmovups 640(%rsi),%ymm2\nvfmadd231ps %ymm2,%ymm4,%ymm12\n"
"{vex3} vmovups 0x2c0(%rsi),%ymm5\nvfmadd231ps %ymm0,%ymm4,%ymm13\nvfmadd231ps %ymm2,%ymm3,%ymm8\nvmovups 736(%rsi),%ymm2\n"
"vfmadd231ps %ymm0,%ymm3,%ymm9\nvbroadcastss 24(%rdi),%ymm0\nvfmadd231ps %ymm5,%ymm4,%ymm14\nvfmadd231ps %ymm5,%ymm3,%ymm10\n"
"vfmadd231ps %ymm2,%ymm4,%ymm15\nvmovups 768(%rsi),%ymm4\nvmovups 864(%rsi),%ymm5\nvfmadd231ps %ymm2,%ymm3,%ymm11\n"
"vbroadcastss 116(%rdi),%ymm2\nvbroadcastss -12(%rdi),%ymm3\nvmovups 800(%rsi),%ymm7\nvfmadd231ps %ymm4,%ymm3,%ymm8\n"
"vfmadd231ps %ymm7,%ymm2,%ymm13\nvfmadd231ps %ymm7,%ymm3,%ymm9\nvmovups 832(%rsi),%ymm7\nvfmadd231ps %ymm7,%ymm3,%ymm10\n"
"vfmadd231ps %ymm7,%ymm2,%ymm14\nvfmadd231ps %ymm5,%ymm3,%ymm11\nvfmadd231ps %ymm4,%ymm2,%ymm12\nvbroadcastss -104(%rdi),%ymm3\n"
"vfmadd231ps %ymm5,%ymm2,%ymm15\n{vex3} vmovups -0xe0(%rax),%ymm2\nvmovups -128(%rsi),%ymm4\nvsubps %ymm4,%ymm0,%ymm5\n"
"vsubps %ymm4,%ymm3,%ymm4\nvsubps %ymm6,%ymm2,%ymm7\nvsubps %ymm1,%ymm2,%ymm2\nvfmadd231ps %ymm2,%ymm4,%ymm8\n"
"vfmadd231ps %ymm7,%ymm5,%ymm12\nvmovups -192(%rax),%ymm2\nvmovups -96(%rsi),%ymm4\n{vex3} vsubps %ymm1,%ymm2,%ymm7\n"
"vsubps %ymm6,%ymm2,%ymm5\nvsubps %ymm4,%ymm3,%ymm2\nvsubps %ymm4,%ymm0,%ymm4\nvfmadd231ps %ymm7,%ymm2,%ymm9\n"
"vmovups -64(%rsi),%ymm2\nvsubps %ymm2,%ymm3,%ymm7\nvfmadd231ps %ymm5,%ymm4,%ymm13\nvmovups -160(%rax),%ymm4\n"
"vsubps %ymm1,%ymm4,%ymm5\nvfmadd231ps %ymm5,%ymm7,%ymm10\nvmovups -32(%rsi),%ymm5\nvmovups -128(%rax),%ymm7\n"
"vsubps %ymm2,%ymm0,%ymm2\nvsubps %ymm6,%ymm4,%ymm4\n{vex3} vsubps %ymm5,%ymm3,%ymm3\nvsubps %ymm1,%ymm7,%ymm1\n"
"vfmadd231ps %ymm4,%ymm2,%ymm14\nvfmadd231ps %ymm1,%ymm3,%ymm11\nvmovups 928(%rsi),%ymm1\nvbroadcastss -36(%rdi),%ymm2\n"
"vsubps %ymm5,%ymm0,%ymm0\nvbroadcastss 92(%rdi),%ymm3\nvbroadcastss 120(%rdi),%ymm4\nvsubps %ymm6,%ymm7,%ymm5\n"
"vfmadd231ps %ymm5,%ymm0,%ymm15\nvbroadcastss -8(%rdi),%ymm0\nvmovups 960(%rsi),%ymm5\nvmovups 896(%rsi),%ymm6\n"
"vfmadd231ps %ymm5,%ymm0,%ymm10\n{vex3} vmovups 0x3e0(%rsi),%ymm7\nvfmadd231ps %ymm6,%ymm0,%ymm8\nvfmadd231ps %ymm1,%ymm0,%ymm9\n"
"vfmadd231ps %ymm1,%ymm4,%ymm13\nvfmadd231ps %ymm6,%ymm4,%ymm12\nvfmadd231ps %ymm7,%ymm4,%ymm15\n{vex3} vmovups 0x400(%rsi),%ymm1\n"
"vmovups 1056(%rsi),%ymm6\nvfmadd231ps %ymm5,%ymm4,%ymm14\nvmovups -96(%rax),%ymm4\nvmovups 1088(%rsi),%ymm5\n"
"vfmadd231ps %ymm7,%ymm0,%ymm11\nvbroadcastss -4(%rdi),%ymm0\nvbroadcastss 124(%rdi),%ymm7\nvfmadd231ps %ymm1,%ymm0,%ymm8\n"
"vfmadd231ps %ymm5,%ymm0,%ymm10\nvfmadd231ps %ymm1,%ymm7,%ymm12\nvbroadcastss -100(%rdi),%ymm1\nvfmadd231ps %ymm6,%ymm0,%ymm9\n"
"vfmadd231ps %ymm6,%ymm7,%ymm13\nvmovups 1120(%rsi),%ymm6\nvfmadd231ps %ymm6,%ymm0,%ymm11\nvfmadd231ps %ymm5,%ymm7,%ymm14\n"
"vfmadd231ps %ymm6,%ymm7,%ymm15\nvmovups 0(%rsi),%ymm0\nvbroadcastss 28(%rdi),%ymm5\nvsubps %ymm2,%ymm4,%ymm6\n"
"vsubps %ymm0,%ymm1,%ymm7\nvfmadd231ps %ymm6,%ymm7,%ymm8\nvsubps %ymm3,%ymm4,%ymm4\nvsubps %ymm0,%ymm5,%ymm0\n"
"vmovups %ymm8, -128(%rdx)\nvfmadd231ps %ymm4,%ymm0,%ymm12\nvmovups 32(%rsi),%ymm8\nvmovups -64(%rax),%ymm0\n"
"vsubps %ymm2,%ymm0,%ymm4\nvsubps %ymm8,%ymm1,%ymm6\nvmovups 32(%rcx),%ymm7\nvfmadd231ps %ymm4,%ymm6,%ymm9\n"
"vsubps %ymm8,%ymm5,%ymm8\nvmovups -32(%rax),%ymm4\nvsubps %ymm3,%ymm0,%ymm0\nvfmadd231ps %ymm0,%ymm8,%ymm13\n"
"vmovups 64(%rsi),%ymm8\nvsubps %ymm8,%ymm1,%ymm0\nvmovups %ymm9, -96(%rdx)\nvmovups 96(%rsi),%ymm9\nvmovups %ymm13, 32(%rdx)\n"
"vsubps %ymm2,%ymm4,%ymm13\n{vex3} vsubps %ymm3,%ymm4,%ymm4\nvfmadd231ps %ymm13,%ymm0,%ymm10\nvsubps %ymm8,%ymm5,%ymm8\naddq %r10,%r8\n"
"vmovups %ymm10, -64(%rdx)\nvbroadcastss 0(%r8),%ymm0\nvsubps %ymm9,%ymm5,%ymm5\nvbroadcastss 4(%r8),%ymm10\n"
"vmovups 0(%rcx),%ymm6\nvaddps %ymm10,%ymm7,%ymm13\nvsubps %ymm9,%ymm1,%ymm1\n{vex3} vaddps %ymm0,%ymm7,%ymm9\naddq %r9,%rdi\n"
"vfmadd231ps %ymm4,%ymm8,%ymm14\n{vex3} vmovups %ymm12,(%rdx)\nvmovups 0(%rax),%ymm8\nvsubps %ymm2,%ymm8,%ymm12\n"
"vfmadd231ps %ymm12,%ymm1,%ymm11\nvmovups 64(%rcx),%ymm1\nvaddps %ymm6,%ymm10,%ymm12\nvmovups %ymm14, 64(%rdx)\n"
"vsubps %ymm3,%ymm8,%ymm14\nvmovups 96(%rcx),%ymm2\nvfmadd231ps %ymm14,%ymm5,%ymm15\n{vex3} vmovups %ymm11,-0x20(%rdx)\n"
"vmovups %ymm15, 96(%rdx)\naddq %r9,%rdx\nvaddps %ymm0,%ymm6,%ymm8\nvaddps %ymm2,%ymm10,%ymm15\nvaddps %ymm1,%ymm10,%ymm14\n"
"vaddps %ymm0,%ymm1,%ymm10\nvaddps %ymm0,%ymm2,%ymm11\ncmpq %rcx,%rdx\njne 1b\n"
Bd(32,0)La(32,1)La(96,3)La(160,4)Bd(-96,5)La(64,2)F(2,5,9)F(1,5,8)Bd(64,6)F(1,0,12)La(128,1)F(2,0,13)Bd(-64,2)La(-992,7)F(1,5,11)F(3,0,14)F(3,5,10)F(1,0,15)
La3(0xe0,0)Bd(-92,1)Bd(36,3)F(4,1,8)La(192,5)F(4,3,12)F(5,1,9)Bd(0,4)F(0,1,10)F(0,3,14)F(5,3,13)La(256,0)F(0,1,11)Ls(-896,1)Bd(-128,5)F(0,3,15)U(1,5,0)
U(1,4,1)U(6,7,3)F(3,1,12)Ls(-864,1)La(-960,3)U3(2,7,7)F(7,0,8)U(2,3,0)U(6,3,3)U(1,4,7)U(1,5,1)F(3,7,13)F(0,1,9)La(-928,0)Ls(-832,1)U3(1,5,3)U(2,0,7)F(7,3,10)
La(-896,3)"vbroadcastsd 40(%rdi),%ymm7\n"U(1,4,1)U(6,0,0)F(0,1,14)Ls(-800,0)U(0,5,1)U(2,3,2)La(416,5)U3(0,4,0)U(6,3,3)"vmovshdup %ymm7,%ymm4\n"Bd(-84,6)
F(3,0,15)F(2,1,11)La(288,0)La(448,1)F(5,4,12)F(5,6,8)Bd(68,2)F(1,4,13)F(1,6,9)La3(0x1e0,1)F(1,6,10)La(512,3)F(3,6,11)F(1,4,14)La3(-0x360,1)F(3,4,15)Bd(-60,4)
La(320,3)Bd(-88,5)La3(0x160,6)"vmovsldup %ymm7,%ymm7\n"F(0,5,8)F(0,7,12)F(3,7,13)F(3,5,9)La(384,0)Ls3(-0x300,3)F(6,7,14)F(6,5,10)F(0,5,11)F(0,7,15)Bd(4,0)
Bd(-124,5)U3(4,1,6)U3(2,1,1)U(3,5,7)U(3,0,3)F(6,7,8)F(1,3,12)La(-832,1)Ls(-736,3)U(4,1,7)U3(2,1,1)U(3,0,6)U(3,5,3)F(1,6,13)F(7,3,9)Ls(-704,1)La3(-0x320,3)
U(4,3,6)U(1,5,7)F(6,7,10)Ls(-672,6)La(-768,7)U(2,3,3)U(1,0,1)F(3,1,14)U(4,7,1)U(6,5,3)Bd(52,4)La(608,5)U3(6,0,0)U3(2,7,2)F(1,3,11)F(2,0,15)Bd(-76,0)La(672,1)
F(1,0,8)La(704,2)F(2,4,13)F(1,4,12)Bd(72,1)La(736,3)La(768,6)F(2,0,9)F(3,4,14)F(3,0,10)F(6,0,11)F(6,4,15)La(544,0)La(576,2)Bd(-120,3)Bd(8,4)Bd(48,6)Bd(-80,7)
F(0,7,8)F(0,6,12)F(2,6,13)F(2,7,9)Bd(-56,0)F(5,7,10)F(5,6,14)La(640,2)F(2,7,11)F(2,6,15)La(-736,2)Ls(-640,5)U(0,2,6)U(5,4,7)U(5,3,5)U(1,2,2)F(6,5,8)F(2,7,12)
La(-704,2)Ls3(-0x260,5)U(0,2,6)U(1,2,2)U(5,4,7)U(5,3,5)F(6,5,9)F(2,7,13)La(-672,2)Ls(-576,5)U(0,2,6)U3(5,3,7)F(6,7,10)La(-640,6)Ls(-544,7)U(1,2,2)U(5,4,5)
U(0,6,0)U(7,3,3)F(2,5,14)F(0,3,11)U(7,4,0)La(800,2)Bd(60,3)La(928,5)Bd(-68,4)U(1,6,1)F(1,0,15)F(5,4,8)La(960,6)La(992,1)F(5,3,12)Bd(76,5)F(6,3,13)F(6,4,9)
La(1024,6)Bd(12,7)F(1,3,14)F(1,4,10)F(6,3,15)F(6,4,11)Bd(-116,0)Bd(56,1)Bd(-52,3)Bd(-72,4)La(832,6)F(2,4,8)F(2,1,12)F(6,4,9)La(864,2)F(2,4,10)F(6,1,13)
La(896,6)F(2,1,14)F(6,4,11)La(-608,2)U(3,2,4)F(6,1,15)Ls(-512,1)U3(5,2,2)U(1,0,6)U(1,7,1)F(4,6,8)La(-576,4)Ls(-480,6)F(2,1,12)U(5,4,1)U(3,4,2)U(6,7,4)U(6,0,6)
F(2,6,9)F(1,4,13)La3(-0x220,1)Ls(-448,2)U(2,0,4)U(3,1,6)F(6,4,10)U(2,7,2)La(-512,4)Ls(-416,6)U(6,0,0)U(3,4,3)F(3,0,11)Bd(-32,0)Ls(192,3)U(6,7,6)U(5,1,1)
F(1,2,14)U(5,4,1)Bd(96,2)Ls(128,4)F(1,6,15)Ls(160,1)La(-480,5)F(1,0,9)F(4,2,12)F(4,0,8)F(1,2,13)Bd(-48,1)Ls(224,4)F(3,0,10)F(3,2,14)F(4,0,11)F(4,2,15)Bd(-112,0)
Bd(100,2)Ls(256,3)Bd(16,4)Bd(-28,6)Ls(288,7)F(3,6,8)F(3,2,12)F(7,6,9)Ls(320,3)F(3,6,10)F(7,2,13)Ls(352,7)F(3,2,14)F(7,6,11)Bd(80,3)Ls(-384,6)F(7,2,15)U3(6,4,2)
U(6,0,6)U(1,5,7)U3(3,5,5)F(7,6,8)F(5,2,12)La(-448,2)Ls(-352,5)U(5,0,6)U3(1,2,7)F(7,6,9)U(5,4,5)U(3,2,2)F(2,5,13)La3(-0x1a0,2)Ls(-320,5)U(5,0,6)U(1,2,7)
F(7,6,10)U(5,4,5)U(3,2,2)F(2,5,14)La(-384,2)Ls(384,5)Bd(-44,6)Ls(-288,7)U(1,2,1)U(7,0,0)F(1,0,11)La(-352,0)U(7,4,1)Bd(-24,7)Bd(104,4)U(3,2,2)Ls(416,3)F(2,1,15)
F(5,7,8)F(5,4,12)Ls(448,1)F(3,4,13)F(3,7,9)Ls(480,2)F(1,7,10)F(1,4,14)Ls(512,1)F(2,4,15)F(2,7,11)Ls(544,2)Ls(576,3)Bd(20,4)Bd(-20,5)Bd(108,7)F(1,5,8)F(1,7,12)
F(2,5,9)Bd(-108,1)F(3,5,10)F(2,7,13)Ls(608,2)F(3,7,14)F(2,5,11)Ls3(-0x100,3)U(3,4,5)F(2,7,15)Bd(84,2)U(3,1,3)U3(6,0,7)U3(2,0,0)F(7,3,8)Ls(-224,3)La(-320,7)
F(0,5,12)U3(3,1,0)U(6,7,5)U(2,7,7)U(3,4,3)F(5,0,9)F(7,3,13)La(-288,0)Ls(-192,3)U(3,1,5)U(6,0,7)F(7,5,10)La(-256,5)Ls(-160,7)U(3,4,3)U(7,1,1)U(6,5,6)U(2,0,0)
F(0,3,14)F(6,1,11)U(7,4,0)Bd(-40,1)Bd(-16,3)Bd(112,4)Bd(88,6)U(2,5,2)F(2,0,15)Ls(672,0)Ls3(0x280,2)F(2,4,12)Ls3(0x2c0,5)F(0,4,13)F(2,3,8)Ls(736,2)F(0,3,9)
Bd(24,0)F(5,4,14)F(5,3,10)F(2,4,15)Ls(768,4)Ls(864,5)F(2,3,11)Bd(116,2)Bd(-12,3)Ls(800,7)F(4,3,8)F(7,2,13)F(7,3,9)Ls(832,7)F(7,3,10)F(7,2,14)F(5,3,11)F(4,2,12)
Bd(-104,3)F(5,2,15)La3(-0xe0,2)Ls(-128,4)U(4,0,5)U(4,3,4)U(6,2,7)U(1,2,2)F(2,4,8)F(7,5,12)La(-192,2)Ls3(-0x60,4)U3(1,2,7)U(6,2,5)U(4,3,2)U3(4,0,4)F(7,2,9)
Ls3(-0x40,2)U(2,3,7)F(5,4,13)La3(-0xa0,4)U(1,4,5)F(5,7,10)Ls(-32,5)La(-128,7)U(2,0,2)U(6,4,4)U3(5,3,3)U(1,7,1)F(4,2,14)F(1,3,11)Ls(928,1)Bd(-36,2)U(5,0,0)
Bd(92,3)Bd(120,4)U(6,7,5)F(5,0,15)Bd(-8,0)Ls(960,5)Ls(896,6)F(5,0,10)Ls3(0x3e0,7)F(6,0,8)F(1,0,9)F(1,4,13)F(6,4,12)F(7,4,15)Ls3(0x400,1)Ls(1056,6)F(5,4,14)
La(-96,4)Ls(1088,5)F(7,0,11)Bd(-4,0)Bd(124,7)F(1,0,8)F(5,0,10)F(1,7,12)Bd(-100,1)F(6,0,9)F(6,7,13)Ls(1120,6)F(6,0,11)F(5,7,14)F(6,7,15)Ls(0,0)Bd(28,5)U(2,4,6)
U(0,1,7)F(6,7,8)U(3,4,4)U3(0,5,0)"vmovups %ymm8, -128(%rdx)\n"F(4,0,12)Ls3(0x20,8)La(-64,0)U(2,0,4)U(8,1,6)"vmovups -104(%rsp),%ymm7\n"F(4,6,9)U(8,5,8)
La(-32,4)U3(3,0,0)F(0,8,13)Ls(64,8)U(8,1,0)"vmovups %ymm9, -96(%rdx)\n"Ls(96,9)"vmovups %ymm13, 32(%rdx)\n"U(2,4,13)U3(3,4,4)F(13,0,10)U(8,5,8)"vmovups %ymm10, -64(%rdx)\n"
U(9,1,1)U(9,5,5)"vfmadd213ps -72(%rsp),%ymm7,%ymm7\n"F(4,8,14)"{vex3} vmovups %ymm12,(%rdx)\n"La3(0,8)U(2,8,12)F(12,1,11)"vpaddd 9f(%rip),%ymm7,%ymm7\n"
"vmovups %ymm14, 64(%rdx)\n"U(3,8,14)"vpor -40(%rsp),%ymm7,%ymm7\n"F(14,5,15)"{vex3} vmovups %ymm11,-0x20(%rdx)\n""vmovups %ymm15, 96(%rdx)\n"
"8:\nvptest 9f+32(%rip),%ymm7\nvzeroupper\njnz 13f\nret\n.p2align 4,0xcc\n"
"13:\naddq %r9,%rdi\naddq %r9,%rdx\nmovq %r9,%rax\nsarq $63,%rax\nandq $-4352,%rax\naddq $4224,%rax\nsubq %rax,%rdi\nsubq %rax,%rdx\nsubq $2944,%rsi\n"
"xorl %ecx,%ecx\njmp n32_recheck_and_fallback\n.p2align 4,0xcc\n.p2align 6,0xcc\n"
"9:\n.rept 8\n.long 0xc8800000\n.endr\n.rept 8\n.long 0xf0000000\n.endr\n.long 0x3f800000\n.size challenge_gemm,.-challenge_gemm\n");
#undef Bd
#undef La
#undef F
#undef La3
#undef Ls
#undef U
#undef U3
#undef Ls3

__attribute__((used, noinline, cold, optimize("Os,no-unroll-loops")))
static void n32_fallback(const float *A, const float *B, float *C, int M, int N, int K)
#else
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
#endif
{
    if (M <= 0 || N <= 0) return;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double dot = 0.0;
            for (int k = 0; k < K; ++k) dot += (double)A[k] * B[(size_t)k * N + j];
            C[j] = dot;
        }
        C += N;
        if (K > 0) A += K;
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
/* Largest magnitude of the 32 x 32 floats, as bits. Inf and NaN compare above every finite value. */
static unsigned n32_max(const float *p) {
  __m256i m = _mm256_setzero_si256(), a = _mm256_set1_epi32(0x7fffffff);
  unsigned v[8], r = 0;
  for (int i = 0; i < 1024; i += 8)
    m = _mm256_max_epu32(m, _mm256_and_si256(a, _mm256_loadu_si256((const __m256i *)(p + i))));
  _mm256_storeu_si256((__m256i *)v, m);
  for (int i = 0; i < 8; ++i) if (v[i] > r) r = v[i];
  return r;
}

/* Reached only when the correction sums look wrong. If redo is 0, C holds the kernel's result, and it stands when
 * the exact maxima of A and B lie in [1e-15, 1e15] and within a factor of 8. Otherwise all of C is written again:
 * zeros if A or B is zero (and the other finite), else plain products summed in double precision. */
__attribute__((used, noinline, cold))
static void n32_recheck_and_fallback(const float *A, const float *B, float *C, int redo) {
  unsigned x = n32_max(A), y = n32_max(B), lo = x < y ? x : y, hi = x < y ? y : x;
  if (!lo && hi < 0x7f800000U) {
    for (int i = 0; i < 1024; i += 8) _mm256_storeu_ps(C + i, _mm256_setzero_ps());
    return;
  }
  if (!redo && lo >= 0x26901d7dU && hi <= 0x58635fa9U && hi - lo <= 3U << 23) return;
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; j += 16) {
      __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
      for (int k = 0; k < 32; ++k) {
        const float *b = B + 32 * k + j;
        __m256d a = _mm256_set1_pd(A[32 * i + k]);
        s0 = _mm256_fmadd_pd(a, _mm256_cvtps_pd(_mm_loadu_ps(b)), s0);
        s1 = _mm256_fmadd_pd(a, _mm256_cvtps_pd(_mm_loadu_ps(b + 4)), s1);
        s2 = _mm256_fmadd_pd(a, _mm256_cvtps_pd(_mm_loadu_ps(b + 8)), s2);
        s3 = _mm256_fmadd_pd(a, _mm256_cvtps_pd(_mm_loadu_ps(b + 12)), s3);
      }
      float *c = C + 32 * i + j;
      _mm_storeu_ps(c, _mm256_cvtpd_ps(s0));
      _mm_storeu_ps(c + 4, _mm256_cvtpd_ps(s1));
      _mm_storeu_ps(c + 8, _mm256_cvtpd_ps(s2));
      _mm_storeu_ps(c + 12, _mm256_cvtpd_ps(s3));
    }
}
#endif
