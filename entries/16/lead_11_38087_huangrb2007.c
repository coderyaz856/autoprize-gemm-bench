/* Cassia by huangrb2007 with Qwen4. MIT. Derived from Anise #37873.
 * Align entry on a cache line and issue the two independent loads first.
 * Use three-byte VEX for each load to preserve the first broadcast. */
/* Anise, huangrb2007 with Qwen4. MIT. Based on Dill. Use a
 * single fixed XOR traversal for all alignments. Test the original
 * magnitude flags with vptest. No change to either recovery. */
/* Dill, huangrb2007 with Qwen4, MIT. From Fennel. Compute the
 * alignment difference between the two independent reads and
 * let vptest set the flags for the scale branch. */
/* Fennel, huangrb2007 with Qwen4. MIT. Based on our Laurel.
 * Test M, K, N (also seen in Lexovian #36539). Place the first panel
 * at 0x37 mod 64 after all scale checks. Keep both alignment paths.
 * Test exponent bit 30 in place with VPTEST. */
/* Laurel, huangrb2007 with Qwen4, MIT. Derived from SohaibAli9 #34156.
 * Exact unsigned magnitude check via four independent AVX2 streams and a register tree.
 * Add a joint early scale alarm. Tighten the recheck before accepting cancellation. */
/* SohaibAli9. Rephase the first panel for the public dispatcher.
 * Drop the entry shld, keep the later one and pad the first panel. */
/* Wave 5 by SohaibAli9. Same arithmetic as the Wave 4 final path, including
 * the alternate k permutation. Use unaligned vector loads at every alignment.
 * Removed the stack copy of B. The entry and guard below supersede earlier notes.
 * Guard: combine the three A and two B correction vectors separately.
 * Recheck when any magnitude lies outside [2^-13,8). Cancellation can cause a recheck.
 * Placement follows the page-offset experiments of saatvik-viniak #33848
 * and kamenlevi #30247 (MIT). No static scratch buffers. */
/* Wave 4 by SohaibAli9, from Wave 50 below (MIT, all notices kept). Arithmetic as in Wave 48.
 * - Two copies of the main path, picked by bit 5 of A xor B. When A and B sit on opposite 32-byte halves of a line, the
 *   second copy takes k in the order k xor 8. Loads then meet the same L1 banks as in the first copy.
 * - New guard. The bits of eight column sums are subtracted from those of eight row sums, which gives the logarithm of their ratio.
 *   One ratio within 2^7 is enough to go on, otherwise n16_recheck_fp64 looks at A and B as before. This finds a mismatch in scale
 *   between the whole of A and the whole of B, at any common scale. It does not look for one large row or column.
 * - The order of all instructions was searched again by timing on Zen 3 over unrelated page offsets.
 * B off 32 bytes: the Wave 50 path with its own guard, unchanged. */
/* Wave 50 by SohaibAli9. Wave 49 with its guard ops moved. Taking the two maxima in one block cost about 5% of a call
 * on Zen 3, because the ops form one long chain. They are now spread among the last instructions, at places found by timing on
 * Zen 3. Same sums, limits and slow path, and results are bit-identical to Wave 49. All other instructions keep their order
 * and registers. The notice of Wave 49 follows; its remark on where the guard sits is out of date. */
/* Wave 49 by SohaibAli9, fast guard. The Winograd pairs add entries of A to
 * entries of B, so they lose accuracy when the two differ greatly in size.
 * C holds the 12 row sums of A and the 16 column sums of B until the last
 * eight stores. Just before those, the largest of each kind is taken, and after
 * them the two are compared. If they are zero, not finite, extreme or more than
 * 64x apart (8x in scale), n16_recheck_fp64 takes exact maxima and recomputes C
 * in double precision unless they match. Every Wave 48 instruction is unchanged
 * and in the same order. Testing the correction sums follows kamenlevi #30247
 * and saatvik-viniak #29809 (MIT), which use one sum of each kind.
 * Earlier notices follow and describe older versions. */
/* Wave 48 by SohaibAli9. B not aligned to 32 bytes: now the design of the
 * aligned path (four Winograd pairs in each later panel) instead of two. The
 * first panel saves every B vector to an aligned stack copy after loading it,
 * and the later panels read the copy. Order refined by timing on Zen 3.
 * FP32 reduction order on that path differs from Wave 42.
 * Aligned B: Wave 47, unchanged. Earlier notices follow and describe older
 * versions. */
/* Wave 47 by SohaibAli9. Aligned B: the arithmetic of Wave 42 with
 * staggered panel seams. Each row of a panel is finished, stored and restarted
 * in turn over one shared column, instead of all rows together. The order was
 * then refined by timing changes in groups on Zen 3, mostly with the same change
 * made in all three later panels.
 * B not aligned to 32 bytes: the Wave 42 path, unchanged.
 * FP32 reduction order differs from Wave 42. Earlier notices follow and
 * describe older versions. */
/* Wave 36 by SohaibAli9, h3_2. Retains the Wave 33 FP32 reduction order.
 * Check B after two B vectors and one A broadcast. Aligned B uses the
 * original body. For other B addresses, save each vector on first use
 * and read its aligned stack slot on subsequent panels.
 * The scratch path preserves rsp in r9 and uses 1024 bytes in a frame
 * of at most 4095 bytes. It makes no calls. Earlier notices follow. */
/* Wave 33 by SohaibAli9. Split final accumulator chains and recombine by addition.
 * The new reduction order can change FP32 rounding. Earlier notices follow. */
/* Wave 33. s252 */
/* Wave 29. Final panel scheduling from Wave 27. */
/* Wave 27. Joint B reuse, Wave 005 factor swap and whole-call schedule.
 * The carry variant also swaps K1 and K9 in panel zero, changing FP32 order.
 * Earlier notices follow. */
/* Changes by SohaibAli9. N=16 AVX2/FMA, complete call scheduled by measurement
 * on Zen 3.
 * Starts from Lexovian #24234 (C used as scratch, first panel direct, two
 * Winograd pairs in each later panel). The order of every instruction in the
 * call, across panel boundaries, was searched with timed runs of the complete
 * call. Register names follow from the order. The order of additions into each
 * output element is unchanged, so results are bit-identical to #14037.
 * #14037 itself derives from apullin #12600 through saatvik-viniak #12980.
 * Earlier notices follow.
 */
/* Derived from autoprize entries #14329 (apullin), #14037 (saatvik-viniak), and #22128 (SohaibAli9), MIT-licensed.
 * WERR Zen 3 Milan N=16 in-place C scratch + FP-domain SEED16 + destructive PAIR16 microarchitecture upgrade by Lexovian.
 */
/* SPDX-License-Identifier: MIT
 * Derived from apullin champ_n16_v6 and saatvik-viniak #14037.
 * Schedule the B half-row loads around independent row products.
 * Based on cedarloop27 #12138, tcb_dna #12334, saatvik-viniak #12223,
 * and apullin's champ_n16_v4. Copyright (c) 2026 AutoPrize contributors.
 * Keep (4,6) and (5,7) corrections in the first panel's direct stream.
 * For each of the last three panels, seed the next two accumulators
 * as soon as their predecessors have been stored. In the final panel
 * each completed row is written immediately.
 *
 * Mixed direct and Winograd panels inspired by saatvik-viniak #10218
 * and #9888, tcb_dna #9805/#9357/#2669, apullin #9295/#7393,
 * sgemm-claude #1632, Thijs-Missiaen #1792, saatvik-viniak #2999
 * and tugay #3225.
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize contributors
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
#include <stddef.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#if defined(__ELF__) && defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
__asm__(
".text\n.p2align 12\n.Lslow: jmp n16_fallback\n.skip 59,0x90\n.globl challenge_gemm\n.type challenge_gemm,@function\n"
"challenge_gemm:\ncmpl $16,%ecx\njne .Lslow\ncmpl $16,%r9d\njne .Lslow\ncmpl $16,%r8d\njne .Lslow\n.macro qa args:vararg\nvaddps \\args\n"
".endm\n.macro qb args:vararg\nvblendps \\args\n.endm\n.macro qc args:vararg\nvbroadcastss \\args\n.endm\n.macro qd args:vararg\n"
"vfmadd231ps \\args\n.endm\n.macro qe args:vararg\nvmovshdup \\args\n.endm\n.macro qf args:vararg\nvmovups \\args\n.endm\n"
".macro qg args:vararg\nvmulps \\args\n.endm\n.macro qh args:vararg\nvshufpd \\args\n.endm\n.macro qi args:vararg\nvsubps \\args\n.endm\n"
".macro qj args:vararg\nvfnmadd231ps \\args\n.endm\n.macro za a,b,c\nvaddps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zd a,b,c\n"
"vfmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zi a,b,c\nvsubps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zj a,b,c\n"
"vfnmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro qz a,b\nlea 0x80(%rdi),%rax\nqc (12^\\a)-128(%rax),%ymm0\n"
"qc (132^\\a)-128(%rax),%ymm1\nqf 64^\\b(%rsi),%ymm2\nqg %ymm1,%ymm2,%ymm3\nqc (4^\\a)-128(%rax),%ymm4\nqf 96^\\b(%rsi),%ymm5\n"
"qg %ymm1,%ymm5,%ymm1\nqc (196^\\a)-128(%rax),%ymm6\nqg %ymm4,%ymm5,%ymm8\nqg %ymm6,%ymm5,%ymm7\nqg %ymm6,%ymm2,%ymm6\n"
"qc (68^\\a)-128(%rax),%ymm9\n.nops 4\nqg %ymm2,%ymm9,%ymm10\nqg %ymm5,%ymm9,%ymm9\nqg %ymm4,%ymm2,%ymm4\nqf 192^\\b(%rsi),%ymm11\n"
"qf 224^\\b(%rsi),%ymm12\nqc (204^\\a)-128(%rax),%ymm13\nzd 0,12,8\nqc (140^\\a)-128(%rax),%ymm14\nzd 14,11,3\nzd 0,11,4\n"
"qc (76^\\a)-128(%rax),%ymm0\nzd 13,11,6\nzd 0,12,9\nzd 0,11,10\nzd 13,12,7\nqg %ymm2,%ymm11,%ymm2\nqf 320^\\a(%rdi),%ymm13\n"
"qg %ymm5,%ymm12,%ymm5\nzd 14,12,1\nqf 256^\\a(%rdi),%ymm0\nqb $204,%ymm13,%ymm0,%ymm11\nqh $5,%ymm13,%ymm0,%ymm0\n"
"qg %ymm0,%ymm11,%ymm0\nqc (144^\\a)-128(%rax),%ymm11\nqf 384^\\a(%rdi),%ymm12\nqf 448^\\a(%rdi),%ymm13\nqb $204,%ymm13,%ymm12,%ymm14\n"
"qh $5,%ymm13,%ymm12,%ymm12\nqg %ymm12,%ymm14,%ymm12\nqc (16^\\a)-128(%rax),%ymm13\nqf 288^\\b(%rsi),%ymm14\n.nops 4\n"
"qb $240,%ymm12,%ymm0,%ymm15\nvperm2f128 $33,%ymm12,%ymm0,%ymm0\nza 0,15,0\nqe %ymm0,%ymm12\nqc (208^\\a)-128(%rax),%ymm15\n"
"zd 13,14,8\nzd 15,14,7\nza 0,12,0\nqf 256^\\b(%rsi),%ymm12\nlea 0x3c0(%rdx),%rcx\nqf %ymm0,(%rcx)\nqf 416^\\b(%rsi),%ymm0\nzd 15,12,6\n"
"zd 11,14,1\nzd 13,12,4\nqc (80^\\a)-128(%rax),%ymm13\nqf 384^\\b(%rsi),%ymm15\nzd 11,12,3\nzd 13,14,9\nzd 0,14,5\nzd 15,12,2\n"
"qc (88^\\a)-128(%rax),%ymm11\nqf 512^\\a(%rdi),%ymm14\nzd 13,12,10\nzd 11,0,9\nqc (216^\\a)-128(%rax),%ymm12\n"
"qc (152^\\a)-128(%rax),%ymm13\nzd 12,0,7\nzd 11,15,10\nzd 12,15,6\nzd 13,15,3\nqf 576^\\a(%rdi),%ymm11\nqc (24^\\a)-128(%rax),%ymm12\n"
"zd 12,15,4\nzd 13,0,1\nzd 12,0,8\nqc (148^\\a)-128(%rax),%ymm12\nqb $204,%ymm11,%ymm14,%ymm13\nqf 640^\\a(%rdi),%ymm0\n"
"qh $5,%ymm11,%ymm14,%ymm11\nqg %ymm11,%ymm13,%ymm11\nqf 704^\\a(%rdi),%ymm13\nqf 320^\\b(%rsi),%ymm14\nqh $5,%ymm13,%ymm0,%ymm15\n"
"qb $204,%ymm13,%ymm0,%ymm0\nqg %ymm0,%ymm15,%ymm0\nqf 352^\\b(%rsi),%ymm13\nzd 12,14,3\nqb $240,%ymm0,%ymm11,%ymm15\n"
"vperm2f128 $33,%ymm0,%ymm11,%ymm0\nza 0,15,0\nqe %ymm0,%ymm11\nqc (20^\\a)-128(%rax),%ymm15\nza 0,11,0\nzd 12,13,1\n"
"qc (156^\\a)-128(%rax),%ymm12\nqc (212^\\a)-128(%rax),%ymm11\nzd 11,14,6\nqf %ymm0,-32(%rcx)\nzd 15,14,4\nqc (84^\\a)-128(%rax),%ymm0\n"
"zd 0,13,9\nzd 15,13,8\nzd 11,13,7\nqf 448^\\b(%rsi),%ymm11\nzd 0,14,10\nzd 11,14,2\nqf 480^\\b(%rsi),%ymm0\nzd 12,0,1\n"
"qc (92^\\a)-128(%rax),%ymm14\nqc (220^\\a)-128(%rax),%ymm15\nshldq $1,%rcx,%r11\nzd 14,11,10\nzd 12,11,3\nzd 14,0,9\n"
"qf 768^\\a(%rdi),%ymm12\nqc (28^\\a)-128(%rax),%ymm14\nzd 15,11,6\nzd 15,0,7\nqf 128^\\b(%rsi),%ymm15\nzd 14,11,4\nzd 14,0,8\n"
"qf 960^\\a(%rdi),%ymm11\nzd 0,13,5\nqf 896^\\a(%rdi),%ymm0\nqf 832^\\a(%rdi),%ymm13\nqh $5,%ymm13,%ymm12,%ymm14\n"
"qb $204,%ymm13,%ymm12,%ymm12\nqh $5,%ymm11,%ymm0,%ymm13\nqg %ymm14,%ymm12,%ymm12\nqb $204,%ymm11,%ymm0,%ymm0\n"
"qf 0^\\b(%rsi),%ymm11\nqg %ymm0,%ymm13,%ymm0\nqb $240,%ymm0,%ymm12,%ymm13\nvperm2f128 $33,%ymm0,%ymm12,%ymm0\nza 0,13,0\n"
"qe %ymm0,%ymm12\nza 0,12,0\nqc (0^\\a)-128(%rax),%ymm12\nqc (64^\\a)-128(%rax),%ymm14\nqf 32^\\b(%rsi),%ymm13\nqf %ymm0,768(%rdx)\n"
"qc (128^\\a)-128(%rax),%ymm0\nzd 0,11,3\nzd 14,11,10\nzd 14,13,9\nqf 160^\\b(%rsi),%ymm14\nzd 0,13,1\nqc (192^\\a)-128(%rax),%ymm0\n"
"zd 0,11,6\nzd 12,11,4\nzd 0,13,7\nzd 12,13,8\nqc (72^\\a)-128(%rax),%ymm12\nqc (136^\\a)-128(%rax),%ymm0\nzd 0,14,1\nzd 0,15,3\n"
"qc (200^\\a)-128(%rax),%ymm0\nzd 12,15,10\nzd 0,15,6\nzd 0,14,7\nzd 15,11,2\nqc (8^\\a)-128(%rax),%ymm11\nzd 12,14,9\n"
"qf 896^\\b(%rsi),%ymm12\nzd 11,15,4\nqf %ymm2,-64(%rcx)\nzd 11,14,8\nzd 14,13,5\nqf %ymm5,-96(%rcx)\nqf 928^\\b(%rsi),%ymm0\n"
"qc (184^\\a)-128(%rax),%ymm2\nzd 2,0,1\nzd 2,12,3\nqc (248^\\a)-128(%rax),%ymm2\nzd 2,0,7\nzd 2,12,6\nqc (120^\\a)-128(%rax),%ymm2\n"
"qc (52^\\a)-128(%rax),%ymm5\nqc (56^\\a)-128(%rax),%ymm11\nzd 2,12,10\nzd 2,0,9\nzd 11,12,4\nqf 864^\\b(%rsi),%ymm2\n"
"qc (116^\\a)-128(%rax),%ymm12\nzd 11,0,8\nqc (244^\\a)-128(%rax),%ymm0\nqf 832^\\b(%rsi),%ymm11\nzd 5,2,8\n"
"qc (172^\\a)-128(%rax),%ymm13\nqc (180^\\a)-128(%rax),%ymm14\nzd 14,2,1\nzd 14,11,3\nzd 0,11,6\nqf 704^\\b(%rsi),%ymm14\nzd 12,11,10\n"
"zd 13,14,3\nqf 736^\\b(%rsi),%ymm15\nzd 0,2,7\nzd 5,11,4\nqc (108^\\a)-128(%rax),%ymm0\nqc (44^\\a)-128(%rax),%ymm5\n"
"qc (236^\\a)-128(%rax),%ymm11\nzd 0,15,9\nzd 13,15,1\nzd 0,14,10\nqf 768^\\b(%rsi),%ymm0\nzd 11,14,6\nzd 5,14,4\nzd 5,15,8\n"
"qf 800^\\b(%rsi),%ymm5\nqc (176^\\a)-128(%rax),%ymm13\nzd 11,15,7\nzd 13,5,1\nzd 12,2,9\nzd 13,0,3\nqc (252^\\a)-128(%rax),%ymm2\n"
"qc (240^\\a)-128(%rax),%ymm11\nqc (104^\\a)-128(%rax),%ymm12\nqc (112^\\a)-128(%rax),%ymm13\nqc (168^\\a)-128(%rax),%ymm14\nzd 13,5,9\n"
"qc (48^\\a)-128(%rax),%ymm15\nzd 15,0,4\nzd 15,5,8\nqf 672^\\b(%rsi),%ymm15\nzd 11,5,7\nzd 13,0,10\nqf 640^\\b(%rsi),%ymm5\n"
"qc (232^\\a)-128(%rax),%ymm13\nzd 14,15,1\nzd 11,0,6\nqc (40^\\a)-128(%rax),%ymm0\nzd 12,15,9\nzd 14,5,3\nzd 13,5,6\nzd 0,5,4\n"
"qc (188^\\a)-128(%rax),%ymm11\nzd 13,15,7\nqf 960^\\b(%rsi),%ymm13\nzd 11,13,3\nzd 0,15,8\nqf 992^\\b(%rsi),%ymm0\nzd 11,0,1\nzd 2,13,6\n"
"zd 12,5,10\nqf 512^\\b(%rsi),%ymm5\nqc (60^\\a)-128(%rax),%ymm11\nqc (224^\\a)-128(%rax),%ymm12\nzd 11,0,8\n"
"qc (124^\\a)-128(%rax),%ymm14\nzd 2,0,7\nzd 14,0,9\nqf 544^\\b(%rsi),%ymm0\nzd 11,13,4\nqf 576^\\b(%rsi),%ymm2\n"
"qc (160^\\a)-128(%rax),%ymm11\nqc (164^\\a)-128(%rax),%ymm15\nzd 11,5,3\nzd 11,0,1\nzd 12,5,6\nzd 12,0,7\nqc (96^\\a)-128(%rax),%ymm11\n"
"zd 11,5,10\nzd 11,0,9\nzd 14,13,10\nqc (32^\\a)-128(%rax),%ymm11\nzd 11,5,4\nzd 11,0,8\nqf 608^\\b(%rsi),%ymm11\nqf -64(%rcx),%ymm12\n"
"zd 15,11,1\nzd 15,2,3\nqf %ymm1,160(%rdx)\nqf %ymm3,128(%rdx)\nqc 24(%rcx),%ymm1\nza 1,12,3\nqf -96(%rcx),%ymm13\nza 1,13,1\n"
"lea 0x180(%rdi),%r8\nqc (484^\\a)-384(%r8),%ymm14\nqc (228^\\a)-128(%rax),%ymm15\nzd 14,2,3\nzd 14,11,1\nzd 15,2,6\nzd 15,11,7\n"
"qf %ymm6,192(%rdx)\nqc 8(%rcx),%ymm6\nza 6,13,14\nqc (356^\\a)-384(%r8),%ymm15\nza 6,12,6\nzd 15,11,14\nzd 15,2,6\nqf %ymm7,224(%rdx)\n"
"qc 16(%rcx),%ymm7\nqc (100^\\a)-128(%rax),%ymm15\nzd 15,2,10\nzd 15,11,9\nqc (420^\\a)-384(%r8),%ymm15\nqf %ymm9,96(%rdx)\n"
"qf %ymm10,64(%rdx)\nza 7,12,9\nza 7,13,7\nzd 15,2,9\nzd 15,11,7\nqc (36^\\a)-128(%rax),%ymm10\nzd 10,11,8\nzd 10,2,4\nqf %ymm4,(%rdx)\n"
"qc (352^\\a)-384(%r8),%ymm4\nqc (%rcx),%ymm10\nza 10,12,12\nza 10,13,10\nqc (292^\\a)-384(%r8),%ymm15\nzd 15,11,10\nzd 15,2,12\n"
"qc (480^\\a)-384(%r8),%ymm2\nzd 2,0,1\nzd 2,5,3\nqf %ymm8,32(%rdx)\nzd 4,5,6\nzd 4,0,14\nqc (416^\\a)-384(%r8),%ymm4\nzd 4,5,9\n"
"zd 4,0,7\nqf 64^\\b(%rsi),%ymm4\nqf 96^\\b(%rsi),%ymm2\nqc (288^\\a)-384(%r8),%ymm8\nzd 8,5,12\nzd 8,0,10\nqc (460^\\a)-384(%r8),%ymm0\n"
"zi 2,0,5\nzi 4,0,11\nqf 224^\\b(%rsi),%ymm0\nqc (452^\\a)-384(%r8),%ymm8\nqf 192^\\b(%rsi),%ymm13\nzi 13,8,15\nzj 15,11,3\n"
"qc (388^\\a)-384(%r8),%ymm11\nzi 0,8,8\nzi 13,11,15\nzj 8,5,1\nqc (396^\\a)-384(%r8),%ymm5\nzi 4,5,8\nzi 2,5,5\nzi 0,11,11\nzj 11,5,7\n"
"zj 15,8,9\nqc (324^\\a)-384(%r8),%ymm5\nqc (332^\\a)-384(%r8),%ymm8\nzi 13,5,11\nzi 4,8,15\nzj 11,15,6\nqc (260^\\a)-384(%r8),%ymm11\n"
"zi 0,5,5\nqc (268^\\a)-384(%r8),%ymm15\nzi 2,8,8\nzj 5,8,14\nzi 2,15,2\nzi 13,11,5\nqc (360^\\a)-384(%r8),%ymm8\nzi 4,15,4\nzi 0,11,0\n"
"qf 256^\\b(%rsi),%ymm11\nqc (488^\\a)-384(%r8),%ymm13\nzj 0,2,10\nzj 5,4,12\nqf 672^\\b(%rsi),%ymm0\nqf 640^\\b(%rsi),%ymm2\n"
"qc (424^\\a)-384(%r8),%ymm4\nqf 384^\\b(%rsi),%ymm5\nzd 13,2,3\nzd 4,2,9\nzd 8,0,14\nzd 13,0,1\nzd 4,0,7\nqc (464^\\a)-384(%r8),%ymm15\n"
"qc (296^\\a)-384(%r8),%ymm13\nzd 8,2,6\nzd 13,0,10\nqc (472^\\a)-384(%r8),%ymm0\nqf 416^\\b(%rsi),%ymm4\nzd 13,2,12\nzi 11,0,2\n"
"zi 4,15,8\nzi 5,15,13\nqc (408^\\a)-384(%r8),%ymm15\nzj 13,2,3\nqf 288^\\b(%rsi),%ymm2\nzi 2,0,0\nzj 8,0,1\nzi 2,15,0\n"
"qc (400^\\a)-384(%r8),%ymm8\nzi 4,8,13\nzi 11,15,15\nzj 13,0,7\nzi 5,8,0\nqc (344^\\a)-384(%r8),%ymm8\nzj 0,15,9\n"
"qc (336^\\a)-384(%r8),%ymm0\nzi 11,8,13\nzi 5,0,15\nzj 15,13,6\nzi 2,8,8\nzi 4,0,0\nqc (272^\\a)-384(%r8),%ymm13\n"
"qc (280^\\a)-384(%r8),%ymm15\nzj 0,8,14\nzi 11,15,0\nzi 4,13,4\nzi 5,13,5\nzi 2,15,2\nzj 5,0,12\nqc (376^\\a)-384(%r8),%ymm0\n"
"qc (492^\\a)-384(%r8),%ymm5\nqf 736^\\b(%rsi),%ymm8\nqf 704^\\b(%rsi),%ymm11\nzd 5,11,3\nqc (364^\\a)-384(%r8),%ymm13\n"
"qf 320^\\b(%rsi),%ymm15\nzj 4,2,10\nqc (300^\\a)-384(%r8),%ymm2\nqc (428^\\a)-384(%r8),%ymm4\nzd 13,8,14\nzd 13,11,6\n"
"qc (440^\\a)-384(%r8),%ymm13\nzd 5,8,1\nzd 4,8,7\nqf 928^\\b(%rsi),%ymm5\nzd 2,8,10\nzd 4,11,9\nzd 2,11,12\nqc (312^\\a)-384(%r8),%ymm2\n"
"qc (504^\\a)-384(%r8),%ymm4\nqf 896^\\b(%rsi),%ymm8\nqf 448^\\b(%rsi),%ymm11\nzd 4,8,3\nzd 13,5,7\nzd 4,5,1\nqf 352^\\b(%rsi),%ymm4\n"
"zd 0,8,6\nzd 13,8,9\nqc (476^\\a)-384(%r8),%ymm13\nzd 2,8,12\nzd 2,5,10\nzi 15,13,2\nzd 0,5,14\nqf 480^\\b(%rsi),%ymm0\n"
"qc (468^\\a)-384(%r8),%ymm5\nzi 4,13,8\nzi 11,5,13\nzj 2,13,3\nqc (412^\\a)-384(%r8),%ymm2\nzi 0,5,5\nzj 8,5,1\n"
"qc (404^\\a)-384(%r8),%ymm5\nzi 4,2,8\nzi 15,2,2\nzi 11,5,13\nzi 0,5,5\nzj 8,5,7\nqc (340^\\a)-384(%r8),%ymm8\nzi 0,8,5\nzj 2,13,9\n"
"qc (348^\\a)-384(%r8),%ymm2\nzi 15,2,13\nzi 11,8,8\nzj 13,8,6\nqf 32^\\b(%rsi),%ymm13\nqc (276^\\a)-384(%r8),%ymm8\nzi 0,8,0\nzi 4,2,2\n"
"zi 11,8,8\nqc (284^\\a)-384(%r8),%ymm11\nzj 2,5,14\nzi 15,11,2\nzi 4,11,4\nqc (500^\\a)-384(%r8),%ymm5\nqf 832^\\b(%rsi),%ymm11\n"
"qf 864^\\b(%rsi),%ymm15\nzj 2,8,12\nqc (436^\\a)-384(%r8),%ymm2\nzd 5,15,1\nzd 5,11,3\nqf 128^\\b(%rsi),%ymm5\nzj 4,0,10\nzd 2,15,7\n"
"qc (308^\\a)-384(%r8),%ymm0\nqc (448^\\a)-384(%r8),%ymm4\nqc (372^\\a)-384(%r8),%ymm8\nzd 8,11,6\nzd 8,15,14\nzi 5,4,8\nzd 2,11,9\n"
"zd 0,11,12\nqc (456^\\a)-384(%r8),%ymm2\nqf 0^\\b(%rsi),%ymm11\nzd 0,15,10\nzi 11,2,0\nzj 0,8,3\nqf 160^\\b(%rsi),%ymm0\nzi 0,4,4\n"
"qc (392^\\a)-384(%r8),%ymm8\nzi 13,2,2\nzj 2,4,1\nqc (384^\\a)-384(%r8),%ymm2\nzi 11,8,4\nzi 13,8,8\nzi 5,2,15\nzj 4,15,9\nzi 0,2,2\n"
"qc (320^\\a)-384(%r8),%ymm4\nzj 8,2,7\nzi 5,4,2\nqc (328^\\a)-384(%r8),%ymm8\nzi 11,8,15\nzi 13,8,8\nzi 0,4,4\nzj 15,2,6\n"
"qc (256^\\a)-384(%r8),%ymm2\nqc (264^\\a)-384(%r8),%ymm15\nzj 8,4,14\nzi 0,2,0\nzi 13,15,8\nqf 800^\\b(%rsi),%ymm4\nzi 11,15,11\n"
"zi 5,2,2\nzj 11,2,12\nzj 8,0,10\nqc (496^\\a)-384(%r8),%ymm0\nqf 768^\\b(%rsi),%ymm2\nqf 960^\\b(%rsi),%ymm5\n"
"qc (432^\\a)-384(%r8),%ymm8\nzd 0,2,3\nzd 0,4,1\nqc (368^\\a)-384(%r8),%ymm0\nzd 0,2,6\nzd 0,4,14\nqf -96(%rcx),%ymm0\nzd 8,4,7\n"
"qc (508^\\a)-384(%r8),%ymm11\nqc (304^\\a)-384(%r8),%ymm13\nzd 8,2,9\nzd 13,4,10\nzd 13,2,12\nqf 992^\\b(%rsi),%ymm8\nzd 11,8,1\n"
"zd 11,5,3\nqf -64(%rcx),%ymm11\nqf %ymm3,448(%rdx)\nqc -24(%rcx),%ymm3\nza 3,0,13\nqf %ymm1,480(%rdx)\nza 3,11,1\n"
"lea 0x280(%rdi),%rax\nqc (636^\\a)-640(%rax),%ymm3\nzd 3,5,1\nzd 3,8,13\nqc (380^\\a)-384(%r8),%ymm3\nzd 3,5,6\nzd 3,8,14\n"
"qf %ymm6,320(%rdx)\nqf %ymm14,352(%rdx)\nqc -32(%rcx),%ymm6\nza 6,0,3\nqc (572^\\a)-640(%rax),%ymm14\nza 6,11,6\nzd 14,5,6\nzd 14,8,3\n"
"qc -16(%rcx),%ymm14\nqc (444^\\a)-384(%r8),%ymm15\nzd 15,5,9\nzd 15,8,7\nqf %ymm9,384(%rdx)\nqc (700^\\a)-640(%rax),%ymm9\n"
"za 14,11,15\nqf %ymm7,416(%rdx)\nza 0,14,14\nzd 9,5,15\nzd 9,8,14\nqc (316^\\a)-384(%r8),%ymm7\nzd 7,5,12\nzd 7,8,10\n"
"qf %ymm12,256(%rdx)\nqc -8(%rcx),%ymm7\nqf %ymm10,288(%rdx)\nqc (624^\\a)-640(%rax),%ymm10\nza 7,11,9\nqc (764^\\a)-640(%rax),%ymm12\n"
"za 7,0,0\nzd 12,5,9\nzd 12,8,0\nqc (560^\\a)-640(%rax),%ymm5\nzd 10,4,13\nzd 10,2,1\nzd 5,4,3\nzd 5,2,6\nqc (604^\\a)-640(%rax),%ymm5\n"
"qc (688^\\a)-640(%rax),%ymm7\nzd 7,4,14\nqf 320^\\b(%rsi),%ymm8\nqc (752^\\a)-640(%rax),%ymm10\nzd 7,2,15\nzd 10,2,9\nzd 10,4,0\n"
"qf 352^\\b(%rsi),%ymm2\nqc (596^\\a)-640(%rax),%ymm4\nqf 480^\\b(%rsi),%ymm10\nqf 448^\\b(%rsi),%ymm11\nzi 8,5,12\nzi 11,4,7\nzj 7,12,1\n"
"zi 2,5,5\nqc (660^\\a)-640(%rax),%ymm12\nzi 10,4,4\nzi 11,12,7\nzj 4,5,13\nqc (668^\\a)-640(%rax),%ymm4\nzi 8,4,5\nzi 2,4,4\n"
"zi 10,12,12\nzj 12,4,14\nqc (532^\\a)-640(%rax),%ymm4\nqc (540^\\a)-640(%rax),%ymm12\nzj 7,5,15\nzi 8,12,5\nzi 11,4,7\nzj 7,5,6\n"
"qc (724^\\a)-640(%rax),%ymm5\nzi 10,4,4\nqc (732^\\a)-640(%rax),%ymm7\nzi 2,12,12\nzj 4,12,3\nqc (568^\\a)-640(%rax),%ymm4\nzi 8,7,8\n"
"zi 10,5,10\nzi 11,5,5\nqf 0^\\b(%rsi),%ymm11\nqc (632^\\a)-640(%rax),%ymm12\nzi 2,7,2\nzj 10,2,0\nzj 5,8,9\nqf 928^\\b(%rsi),%ymm2\n"
"qf 896^\\b(%rsi),%ymm5\nqc (696^\\a)-640(%rax),%ymm7\nqc (760^\\a)-640(%rax),%ymm10\nzd 7,2,14\nzd 7,5,15\nzd 4,5,6\nzd 10,5,9\n"
"zd 12,5,1\nzd 12,2,13\nzd 4,2,3\nqf 128^\\b(%rsi),%ymm7\nqc (576^\\a)-640(%rax),%ymm12\nqc (584^\\a)-640(%rax),%ymm4\nzi 11,4,5\n"
"qf 160^\\b(%rsi),%ymm8\nzd 10,2,0\nzi 8,12,10\nzi 7,12,12\nqc (648^\\a)-640(%rax),%ymm2\nzj 12,5,1\nqf 32^\\b(%rsi),%ymm5\nzi 5,4,4\n"
"zj 10,4,13\nzi 5,2,4\nqc (640^\\a)-640(%rax),%ymm10\nzi 8,10,12\nzi 11,2,2\nzj 12,4,14\nzi 7,10,4\nqc (520^\\a)-640(%rax),%ymm10\n"
"zj 4,2,15\nqc (512^\\a)-640(%rax),%ymm2\nzi 11,10,4\nzi 8,2,12\nzi 7,2,2\nzi 5,10,10\nzj 12,10,3\nzj 2,4,6\n"
"qc (704^\\a)-640(%rax),%ymm2\nqc (712^\\a)-640(%rax),%ymm10\nzi 11,10,11\nzi 5,10,5\nzi 7,2,7\nzj 7,11,9\nqc (672^\\a)-640(%rax),%ymm4\n"
"zi 8,2,2\nqc (616^\\a)-640(%rax),%ymm7\nqf 640^\\b(%rsi),%ymm10\nqf 672^\\b(%rsi),%ymm11\nqc (552^\\a)-640(%rax),%ymm12\nzj 2,5,0\n"
"zd 7,10,1\nqf 544^\\b(%rsi),%ymm2\nqc (736^\\a)-640(%rax),%ymm5\nzd 7,11,13\nqc (744^\\a)-640(%rax),%ymm7\n"
"qc (680^\\a)-640(%rax),%ymm8\nzd 12,11,3\nzd 12,10,6\nzd 8,11,14\nqc (608^\\a)-640(%rax),%ymm12\nzd 7,11,0\nzd 8,10,15\nzd 7,10,9\n"
"qf 64^\\b(%rsi),%ymm7\nqc (544^\\a)-640(%rax),%ymm8\nqf 512^\\b(%rsi),%ymm10\nqf 192^\\b(%rsi),%ymm11\nzd 12,10,1\nzd 12,2,13\n"
"zd 4,10,15\nzd 5,10,9\nzd 4,2,14\nqf 96^\\b(%rsi),%ymm4\nzd 8,10,6\nzd 8,2,3\nqc (588^\\a)-640(%rax),%ymm8\nzi 7,8,10\nzd 5,2,0\n"
"qf 224^\\b(%rsi),%ymm2\nzi 4,8,5\nqc (580^\\a)-640(%rax),%ymm12\nzi 11,12,8\nzj 10,8,1\nqc (652^\\a)-640(%rax),%ymm8\nzi 2,12,12\n"
"zj 5,12,13\nqc (644^\\a)-640(%rax),%ymm5\nzi 2,5,12\nzi 4,8,10\nzi 7,8,8\nzi 11,5,5\nzj 10,12,14\nqc (516^\\a)-640(%rax),%ymm12\n"
"zi 2,12,10\nzi 11,12,12\nzj 8,5,15\nqc (524^\\a)-640(%rax),%ymm5\nzi 7,5,8\nzj 8,12,6\nqc (708^\\a)-640(%rax),%ymm8\nzi 4,5,5\n"
"qc (692^\\a)-640(%rax),%ymm12\nzi 2,8,2\nzi 11,8,8\nzj 5,10,3\nqc (716^\\a)-640(%rax),%ymm5\nzi 7,5,7\nqc (628^\\a)-640(%rax),%ymm10\n"
"qf 832^\\b(%rsi),%ymm11\nzi 4,5,4\nqf 864^\\b(%rsi),%ymm5\nzj 7,8,9\nqf 288^\\b(%rsi),%ymm7\nzd 10,5,13\nzj 4,2,0\nzd 12,5,14\n"
"zd 10,11,1\nqf 384^\\b(%rsi),%ymm2\nqc (564^\\a)-640(%rax),%ymm4\nqc (592^\\a)-640(%rax),%ymm8\nzd 4,11,6\nzd 12,11,15\n"
"qc (756^\\a)-640(%rax),%ymm10\nzd 10,11,9\nqc (600^\\a)-640(%rax),%ymm11\nzi 2,8,12\nzd 4,5,3\nqf 256^\\b(%rsi),%ymm4\nzd 10,5,0\n"
"zi 4,11,10\nzj 10,12,1\nqf 416^\\b(%rsi),%ymm10\nqc (664^\\a)-640(%rax),%ymm12\nzi 7,11,5\nzi 10,8,8\nzj 5,8,13\nzi 4,12,5\nzi 7,12,8\n"
"qc (656^\\a)-640(%rax),%ymm12\nzi 2,12,11\nzj 5,11,15\nzi 10,12,5\nqc (528^\\a)-640(%rax),%ymm12\nzj 8,5,14\nzi 2,12,5\n"
"qc (536^\\a)-640(%rax),%ymm8\nzi 4,8,11\nzj 11,5,6\nzi 10,12,5\nzi 7,8,8\nqc (720^\\a)-640(%rax),%ymm12\nzi 10,12,10\nzj 8,5,3\n"
"qc (728^\\a)-640(%rax),%ymm5\nzi 7,5,7\nzi 4,5,4\nzi 2,12,5\nqf 608^\\b(%rsi),%ymm2\nzj 4,5,9\nzj 7,10,0\nqf 576^\\b(%rsi),%ymm4\n"
"qc (612^\\a)-640(%rax),%ymm5\nqf 704^\\b(%rsi),%ymm7\nqc (676^\\a)-640(%rax),%ymm10\nzd 5,2,13\nqc (548^\\a)-640(%rax),%ymm8\n"
"zd 10,2,14\nzd 8,4,6\nzd 8,2,3\nqf -64(%rcx),%ymm8\nqc (620^\\a)-640(%rax),%ymm11\nzd 10,4,15\nqc (740^\\a)-640(%rax),%ymm10\n"
"zd 10,2,0\nzd 10,4,9\nqf 736^\\b(%rsi),%ymm10\nzd 11,10,13\nzd 11,7,1\nqc 768(%rdx),%ymm11\nzd 5,4,1\nqf %ymm13,608(%rdx)\n"
"qf -96(%rcx),%ymm5\nqc (556^\\a)-640(%rax),%ymm12\nlea 0x380(%rdi),%r8\nqc (812^\\a)-896(%r8),%ymm13\nqf %ymm1,576(%rdx)\nza 8,11,1\n"
"za 5,11,11\nzd 13,10,11\nzd 13,7,1\nzd 12,10,3\nzd 12,7,6\nqf %ymm3,544(%rdx)\nqc 792(%rdx),%ymm3\nqc (1004^\\a)-896(%r8),%ymm13\n"
"za 3,8,12\nza 3,5,3\nqf %ymm6,512(%rdx)\nzd 13,7,12\nzd 13,10,3\nqc 784(%rdx),%ymm6\nqc (684^\\a)-640(%rax),%ymm13\nzd 13,7,15\n"
"zd 13,10,14\nqf %ymm15,640(%rdx)\nqf %ymm14,672(%rdx)\nqc (940^\\a)-896(%r8),%ymm13\nza 6,8,14\nza 6,5,6\nzd 13,7,14\nzd 13,10,6\n"
"qc (748^\\a)-640(%rax),%ymm13\nzd 13,7,9\nzd 13,10,0\nqf %ymm9,704(%rdx)\nqc 776(%rdx),%ymm9\nqf %ymm0,736(%rdx)\nza 8,9,0\n"
"qc (932^\\a)-896(%r8),%ymm8\nzd 8,4,14\nzd 8,2,6\nqc (876^\\a)-896(%r8),%ymm13\nqc (804^\\a)-896(%r8),%ymm8\nza 5,9,5\nzd 13,10,5\n"
"zd 13,7,0\nzd 8,4,1\nzd 8,2,11\nqc (996^\\a)-896(%r8),%ymm7\nzd 7,2,3\nqf 128^\\b(%rsi),%ymm8\nqc (868^\\a)-896(%r8),%ymm9\nzd 7,4,12\n"
"qf 160^\\b(%rsi),%ymm7\nqc (768^\\a)-896(%r8),%ymm10\nzd 9,2,5\nzd 9,4,0\nqc (776^\\a)-896(%r8),%ymm2\nqf 32^\\b(%rsi),%ymm4\nzi 8,10,9\n"
"qf 0^\\b(%rsi),%ymm13\nzi 13,2,15\nzj 15,9,1\nzi 7,10,9\nqc (904^\\a)-896(%r8),%ymm10\nzi 4,2,2\nqc (896^\\a)-896(%r8),%ymm15\n"
"zj 2,9,11\nzi 4,10,2\nzi 13,10,9\nzi 7,15,10\nzi 8,15,15\nzj 2,10,6\nzj 9,15,14\nqc (968^\\a)-896(%r8),%ymm2\n"
"qc (960^\\a)-896(%r8),%ymm9\nzi 8,9,10\nzi 13,2,15\nzj 15,10,12\nqc (840^\\a)-896(%r8),%ymm10\nzi 4,2,2\nqc (832^\\a)-896(%r8),%ymm15\n"
"zi 7,9,9\nzj 2,9,3\nzi 7,15,2\nqc (1016^\\a)-896(%r8),%ymm7\nzi 4,10,4\nzi 13,10,9\nqf 256^\\b(%rsi),%ymm10\nzi 8,15,8\n"
"qf 928^\\b(%rsi),%ymm13\nzj 4,2,5\nzj 9,8,0\nqc (824^\\a)-896(%r8),%ymm2\nqf 896^\\b(%rsi),%ymm4\nqc (952^\\a)-896(%r8),%ymm8\n"
"qf 384^\\b(%rsi),%ymm9\nzd 2,4,1\nzd 8,4,14\nzd 2,13,11\nzd 7,13,3\nqc (888^\\a)-896(%r8),%ymm2\nqc (784^\\a)-896(%r8),%ymm15\n"
"zd 8,13,6\nzd 7,4,12\nzd 2,13,5\nqc (792^\\a)-896(%r8),%ymm7\nqf 416^\\b(%rsi),%ymm8\nzd 2,4,0\nzi 10,7,2\nzi 8,15,4\nzi 9,15,13\n"
"qc (920^\\a)-896(%r8),%ymm15\nzj 13,2,1\nqf 288^\\b(%rsi),%ymm2\nzi 2,7,7\nzj 4,7,11\nzi 2,15,4\nqc (912^\\a)-896(%r8),%ymm7\nzi 8,7,13\n"
"zi 10,15,15\nzj 13,4,6\nzi 9,7,4\nqc (984^\\a)-896(%r8),%ymm7\nzj 4,15,14\nqc (976^\\a)-896(%r8),%ymm4\nzi 10,7,13\nzi 9,4,15\nzi 8,4,4\n"
"zi 2,7,7\nzj 15,13,12\nqc (848^\\a)-896(%r8),%ymm13\nqc (856^\\a)-896(%r8),%ymm15\nzj 4,7,3\nzi 10,15,4\nzi 8,13,7\nzi 9,13,8\n"
"zi 2,15,2\nzj 8,4,0\nqf 960^\\b(%rsi),%ymm10\nqc (828^\\a)-896(%r8),%ymm4\nqc (1008^\\a)-896(%r8),%ymm8\nqf 992^\\b(%rsi),%ymm9\n"
"zd 4,10,1\nqc (1020^\\a)-896(%r8),%ymm13\nqf 192^\\b(%rsi),%ymm15\nzj 7,2,5\nqc (956^\\a)-896(%r8),%ymm2\nzd 13,10,12\nzd 13,9,3\n"
"qf 800^\\b(%rsi),%ymm13\nqc (892^\\a)-896(%r8),%ymm7\nzd 4,9,11\nzd 2,9,6\nqc (816^\\a)-896(%r8),%ymm4\nzd 7,9,5\n"
"qc (880^\\a)-896(%r8),%ymm9\nzd 7,10,0\nzd 2,10,14\nqc (944^\\a)-896(%r8),%ymm2\nqf 768^\\b(%rsi),%ymm7\nqf 64^\\b(%rsi),%ymm10\n"
"zd 4,7,1\nzd 2,13,6\nzd 4,13,11\nqf 224^\\b(%rsi),%ymm4\nzd 8,7,12\nzd 2,7,14\nzd 8,13,3\nzd 9,7,0\nqc (772^\\a)-896(%r8),%ymm2\n"
"zi 15,2,7\nzd 9,13,5\nqf 96^\\b(%rsi),%ymm8\nqc (780^\\a)-896(%r8),%ymm9\nzi 4,2,2\nzi 10,9,13\nzj 7,13,1\nqc (900^\\a)-896(%r8),%ymm7\n"
"zi 8,9,9\nzj 2,9,11\nqc (908^\\a)-896(%r8),%ymm2\nzi 4,7,9\nzi 15,7,7\nzi 8,2,13\nzj 9,13,6\nqc (972^\\a)-896(%r8),%ymm9\nzi 10,9,13\n"
"zi 8,9,9\nzi 10,2,2\nzj 7,2,14\nqc (964^\\a)-896(%r8),%ymm2\nzi 15,2,7\nzj 7,13,12\nqc (844^\\a)-896(%r8),%ymm13\nzi 4,2,2\nzi 10,13,10\n"
"zj 2,9,3\nqc (936^\\a)-896(%r8),%ymm2\nqc (836^\\a)-896(%r8),%ymm7\nzi 8,13,8\nqf 640^\\b(%rsi),%ymm9\nqc (808^\\a)-896(%r8),%ymm13\n"
"zi 15,7,15\nzi 4,7,4\nqf 672^\\b(%rsi),%ymm7\nzj 15,10,0\nqf 352^\\b(%rsi),%ymm10\nqf 448^\\b(%rsi),%ymm15\nzj 4,8,5\nzd 13,7,11\n"
"zd 13,9,1\nzd 2,7,6\nqc (872^\\a)-896(%r8),%ymm4\nqc (788^\\a)-896(%r8),%ymm8\nqc (1000^\\a)-896(%r8),%ymm13\nzd 13,9,12\nzd 2,9,14\n"
"zi 15,8,2\nzd 13,7,3\nzd 4,9,0\nqc (796^\\a)-896(%r8),%ymm9\nqf 320^\\b(%rsi),%ymm13\nzd 4,7,5\nzi 13,9,4\nzi 10,9,7\n"
"qf 480^\\b(%rsi),%ymm9\nzj 4,2,1\nqc (924^\\a)-896(%r8),%ymm2\nzi 9,8,4\nzj 7,4,11\nzi 13,2,7\nzi 10,2,8\nqc (916^\\a)-896(%r8),%ymm2\n"
"zi 15,2,4\nzj 7,4,14\nzi 9,2,7\nqc (980^\\a)-896(%r8),%ymm2\nzj 8,7,6\nzi 15,2,7\nqc (988^\\a)-896(%r8),%ymm8\nzi 9,2,2\nzi 10,8,4\n"
"zi 13,8,8\nzj 8,7,12\nqc (852^\\a)-896(%r8),%ymm7\nqc (860^\\a)-896(%r8),%ymm8\nzj 4,2,3\nzi 10,8,2\nzi 9,7,4\nzi 13,8,8\nzi 15,7,7\n"
"qf 864^\\b(%rsi),%ymm9\nqc (820^\\a)-896(%r8),%ymm10\nqf 832^\\b(%rsi),%ymm13\nqc (948^\\a)-896(%r8),%ymm15\nzj 8,7,0\nzj 2,4,5\n"
"zd 10,9,11\nzd 10,13,1\nqf (%rcx),%ymm2\nzd 15,13,14\nzd 15,9,6\nqf -96(%rcx),%ymm15\nqi -32(%rcx),%ymm2,%ymm2\n"
"qc (1012^\\a)-896(%r8),%ymm7\nqc (884^\\a)-896(%r8),%ymm4\nzd 7,13,12\nqi -64(%rcx),%ymm15,%ymm15\nqf 544^\\b(%rsi),%ymm8\nzd 4,13,0\n"
"qa 768(%rdx),%ymm2,%ymm2\nzd 4,9,5\nqc (992^\\a)-896(%r8),%ymm4\nqc (800^\\a)-896(%r8),%ymm10\nvpsubd .Lk(%rip),%ymm2,%ymm2\n"
"zd 10,8,11\nzd 7,9,3\nqf 512^\\b(%rsi),%ymm7\nqc (928^\\a)-896(%r8),%ymm9\nvpsubd .Lk(%rip),%ymm15,%ymm15\nzd 10,7,1\nzd 4,8,3\n"
"vpor %ymm15,%ymm2,%ymm2\nqf %ymm11,800(%rdx)\nzd 9,7,14\nvptest 32+.Lk(%rip),%ymm2\nqc (864^\\a)-896(%r8),%ymm2\nzd 2,8,5\nzd 2,7,0\n"
"qf %ymm5,-96(%rcx)\nzd 4,7,12\nzd 9,8,6\nqf %ymm0,-128(%rcx)\nqf %ymm12,(%rcx)\nqf %ymm14,-64(%rcx)\nqf %ymm1,768(%rdx)\n"
"qf %ymm3,32(%rcx)\nqf %ymm6,-32(%rcx)\njnz .Lrec\nvzeroupper\nret\n.endm\n{vex3} vmovups (%rdi),%ymm0\n{vex3} vmovups (%rsi),%ymm2\nvorps 32(%rdi),%ymm0,%ymm1\nvorps 960(%rsi),%ymm2,%ymm3\nvorps %ymm1,%ymm3,%ymm2\nvptest 64+.Lk(%rip),%ymm2\njnz .Lslow\nqz 0,0\n.Lrec: vzeroupper\njmp n16_recheck_fp64\n.p2align 6\n.Lk: .fill 8,4,0x39000000\n"
".fill 8,4,0x78000000\n.fill 8,4,0x40000000\n.purgem qj\n.purgem qa\n.purgem qb\n.purgem qc\n.purgem qd\n.purgem qe\n.purgem qf\n.purgem qg\n.purgem qh\n"
".purgem qi\n.size challenge_gemm,.-challenge_gemm\n");

/* Reached only when the sums look wrong; C holds the finished Winograd result.
 * Bits of |x| sort like the floats, with Inf and NaN on top, and -ffast-math
 * cannot drop an integer test. C stands when the exact maxima of A and B lie in
 * [1e-15, 2) and within a factor of 8. Otherwise it is written again. */
static unsigned n16_red(__m256i m)
{
    __m128i v = _mm_max_epu32(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
    v = _mm_max_epu32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
    v = _mm_max_epu32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    return (unsigned)_mm_cvtsi128_si32(v);
}

static unsigned n16_max(const float *p)          /* 256 floats = 32 ymm */
{
    const __m256i k = _mm256_set1_epi32(0x7fffffff);
    __m256i m0 = _mm256_setzero_si256(), m1 = m0, m2 = m0, m3 = m0;
    for (int i = 0; i < 256; i += 32) {
        m0 = _mm256_max_epu32(m0, _mm256_and_si256(k, _mm256_loadu_si256((const __m256i *)(p + i))));
        m1 = _mm256_max_epu32(m1, _mm256_and_si256(k, _mm256_loadu_si256((const __m256i *)(p + i + 8))));
        m2 = _mm256_max_epu32(m2, _mm256_and_si256(k, _mm256_loadu_si256((const __m256i *)(p + i + 16))));
        m3 = _mm256_max_epu32(m3, _mm256_and_si256(k, _mm256_loadu_si256((const __m256i *)(p + i + 24))));
    }
    return n16_red(_mm256_max_epu32(_mm256_max_epu32(m0, m1), _mm256_max_epu32(m2, m3)));
}
__attribute__((used, noinline))
static void n16_recheck_fp64(const float *A, const float *B, float *C)
{
    unsigned x = n16_max(A), y = n16_max(B), lo = x < y ? x : y, hi = x < y ? y : x;
    if (!lo && hi < 0x7f800000u) {
        for (int i = 0; i < 256; i += 8) _mm256_storeu_ps(C + i, _mm256_setzero_ps());
        return;
    }
    if (lo >= 0x26901d7du && hi < 0x40000000u && hi - lo <= 3u << 23) return;
    for (int i = 0; i < 16; i += 2, A += 32)
        for (int j = 0; j < 16; j += 8) {
            __m256d s = _mm256_setzero_pd(), t = s, u = s, v = s;
            for (int k = 0; k < 16; ++k) {
                __m256d p = _mm256_cvtps_pd(_mm_loadu_ps(B + 16 * k + j)), q = _mm256_cvtps_pd(_mm_loadu_ps(B + 16 * k + j + 4));
                __m256d a = _mm256_set1_pd(A[k]), b = _mm256_set1_pd(A[16 + k]);
                s = _mm256_fmadd_pd(a, p, s);
                t = _mm256_fmadd_pd(a, q, t);
                u = _mm256_fmadd_pd(b, p, u);
                v = _mm256_fmadd_pd(b, q, v);
            }
            float *c = C + 16 * i + j;
            _mm_storeu_ps(c, _mm256_cvtpd_ps(s));
            _mm_storeu_ps(c + 4, _mm256_cvtpd_ps(t));
            _mm_storeu_ps(c + 16, _mm256_cvtpd_ps(u));
            _mm_storeu_ps(c + 20, _mm256_cvtpd_ps(v));
        }
}

__attribute__((used, noinline))
static void n16_fallback(const float *A, const float *B, float *C, int M, int N, int K)
#else
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
#endif
{
    if (M<=0 || N<=0) return;
    int i=0;
#if defined(__AVX2__) && defined(__FMA__)
    /* B is widened just once per pair of output rows. */
    for (;i<M-1;i+=2) {
        int j=0;
        for (;j<=N-8;j+=8) {
            __m256d p=_mm256_setzero_pd(),q=p,r=p,s=p;
            for (int t=0;t<K;t++) {
                const float *row=B+(size_t)t*N+j;
                __m256d l=_mm256_cvtps_pd(_mm_loadu_ps(row));
                __m256d h=_mm256_cvtps_pd(_mm_loadu_ps(row+4));
                __m256d x=_mm256_set1_pd(A[(size_t)i*K+t]);
                __m256d y=_mm256_set1_pd(A[(size_t)(i+1)*K+t]);
                p=_mm256_fmadd_pd(x,l,p);
                q=_mm256_fmadd_pd(x,h,q);
                r=_mm256_fmadd_pd(y,l,r);
                s=_mm256_fmadd_pd(y,h,s);
            }
            float *dst=C+(size_t)i*N+j;
            _mm_storeu_ps(dst,_mm256_cvtpd_ps(p));
            _mm_storeu_ps(dst+4,_mm256_cvtpd_ps(q));
            _mm_storeu_ps(dst+N,_mm256_cvtpd_ps(r));
            _mm_storeu_ps(dst+N+4,_mm256_cvtpd_ps(s));
        }
        for (;j<N;j++) {
            double x=0,y=0;
            for (int t=0;t<K;t++) {
                double v=B[(size_t)t*N+j];
                x+=A[(size_t)i*K+t]*v;
                y+=A[(size_t)(i+1)*K+t]*v;
            }
            C[(size_t)i*N+j]=(float)x;
            C[(size_t)(i+1)*N+j]=(float)y;
        }
    }
#endif
    for (;i<M;i++) for (int j=0;j<N;j++) {
        double dot=0;
        for (int t=0;t<K;t++) dot+=(double)A[(size_t)i*K+t]*B[(size_t)t*N+j];
        C[(size_t)i*N+j]=(float)dot;
    }
}
