/* Violet Turner, MIT. From SohaibAli9 #34156.
 * Reassign YMM live ranges in the two alignment paths using the
 * scheduling approach from my 64-wide tile. Older FMA inputs first.
 * Per path, writes within three instructions of the preceding
 * write to the same register change from 106 to 81.
 * Keep arithmetic dependencies and instruction widths fixed. */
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
#pragma GCC optimize("O3,fast-math")
#include <stddef.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
__asm__(
".text\n.p2align 12\n.Lslow: jmp n16_fallback\n.skip 18,0x90\n.globl challenge_gemm\n.type challenge_gemm,@function\n"
"challenge_gemm:\ncmpl $16,%ecx\njne .Lslow\ncmpl $16,%r8d\njne .Lslow\ncmpl $16,%r9d\njne .Lslow\n.macro qa args:vararg\nvaddps \\args\n"
".endm\n.macro qb args:vararg\nvblendps \\args\n.endm\n.macro qc args:vararg\nvbroadcastss \\args\n.endm\n.macro qd args:vararg\n"
"vfmadd231ps \\args\n.endm\n.macro qe args:vararg\nvmovshdup \\args\n.endm\n.macro qf args:vararg\nvmovups \\args\n.endm\n"
".macro qg args:vararg\nvmulps \\args\n.endm\n.macro qh args:vararg\nvshufpd \\args\n.endm\n.macro qi args:vararg\nvsubps \\args\n.endm\n"
".macro qj args:vararg\nvfnmadd231ps \\args\n.endm\n.macro za a,b,c\nvaddps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zd a,b,c\n"
"vfmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zi a,b,c\nvsubps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zj a,b,c\n"
"vfnmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro qz a,b\nlea 0x80(%rdi),%rax\nqc (12^\\a)-128(%rax),%ymm0\nqc (132^\\a)-128(%rax),%ymm1\nqf 64^\\b(%rsi),%ymm2\n"
"qg %ymm1,%ymm2,%ymm3\nqc (4^\\a)-128(%rax),%ymm4\nqf 96^\\b(%rsi),%ymm5\nqg %ymm1,%ymm5,%ymm1\n"
"qc (196^\\a)-128(%rax),%ymm6\nqg %ymm4,%ymm5,%ymm8\nqg %ymm6,%ymm5,%ymm7\nqg %ymm6,%ymm2,%ymm6\n"
"qc (68^\\a)-128(%rax),%ymm9\n.nops 4\nqg %ymm2,%ymm9,%ymm10\nqg %ymm5,%ymm9,%ymm11\nqg %ymm4,%ymm2,%ymm4\n"
"qf 192^\\b(%rsi),%ymm12\nqf 224^\\b(%rsi),%ymm13\nqc (204^\\a)-128(%rax),%ymm14\nzd 0,13,8\n"
"qc (140^\\a)-128(%rax),%ymm15\nzd 12,15,3\nzd 0,12,4\nqc (76^\\a)-128(%rax),%ymm0\nzd 12,14,6\nzd 13,0,11\nzd 12,0,10\n"
"zd 13,14,7\nqg %ymm2,%ymm12,%ymm2\nqf 320^\\a(%rdi),%ymm9\nqg %ymm5,%ymm13,%ymm5\nzd 13,15,1\nqf 256^\\a(%rdi),%ymm0\n"
"qb $204,%ymm9,%ymm0,%ymm12\nqh $5,%ymm9,%ymm0,%ymm0\nqg %ymm0,%ymm12,%ymm0\nqc (144^\\a)-128(%rax),%ymm13\n"
"qf 384^\\a(%rdi),%ymm14\nqf 448^\\a(%rdi),%ymm15\nqb $204,%ymm15,%ymm14,%ymm9\nqh $5,%ymm15,%ymm14,%ymm12\n"
"qg %ymm12,%ymm9,%ymm14\nqc (16^\\a)-128(%rax),%ymm15\nqf 288^\\b(%rsi),%ymm9\n.nops 4\nqb $240,%ymm14,%ymm0,%ymm12\n"
"vperm2f128 $33,%ymm14,%ymm0,%ymm0\nza 0,12,0\nqe %ymm0,%ymm14\nqc (208^\\a)-128(%rax),%ymm12\nzd 15,9,8\nzd 9,12,7\n"
"za 0,14,0\nqf 256^\\b(%rsi),%ymm14\nlea 0x3c0(%rdx),%rcx\nqf %ymm0,(%rcx)\nqf 416^\\b(%rsi),%ymm0\nzd 12,14,6\nzd 13,9,1\n"
"zd 15,14,4\nqc (80^\\a)-128(%rax),%ymm15\nqf 384^\\b(%rsi),%ymm12\nzd 13,14,3\nzd 9,15,11\nzd 9,0,5\nzd 14,12,2\n"
"qc (88^\\a)-128(%rax),%ymm13\nqf 512^\\a(%rdi),%ymm9\nzd 14,15,10\nzd 0,13,11\nqc (216^\\a)-128(%rax),%ymm14\n"
"qc (152^\\a)-128(%rax),%ymm15\nzd 0,14,7\nzd 12,13,10\nzd 12,14,6\nzd 12,15,3\nqf 576^\\a(%rdi),%ymm13\n"
"qc (24^\\a)-128(%rax),%ymm14\nzd 12,14,4\nzd 0,15,1\nzd 0,14,8\nqc (148^\\a)-128(%rax),%ymm12\n"
"qb $204,%ymm13,%ymm9,%ymm15\nqf 640^\\a(%rdi),%ymm0\nqh $5,%ymm13,%ymm9,%ymm9\nqg %ymm9,%ymm15,%ymm13\n"
"qf 704^\\a(%rdi),%ymm14\nqf 320^\\b(%rsi),%ymm15\nqh $5,%ymm14,%ymm0,%ymm9\nqb $204,%ymm14,%ymm0,%ymm0\n"
"qg %ymm0,%ymm9,%ymm0\nqf 352^\\b(%rsi),%ymm14\nzd 12,15,3\nqb $240,%ymm0,%ymm13,%ymm9\nvperm2f128 $33,%ymm0,%ymm13,%ymm0\n"
"za 0,9,0\nqe %ymm0,%ymm13\nqc (20^\\a)-128(%rax),%ymm9\nza 0,13,0\nzd 12,14,1\nqc (156^\\a)-128(%rax),%ymm12\n"
"qc (212^\\a)-128(%rax),%ymm13\nzd 15,13,6\nqf %ymm0,-32(%rcx)\nzd 15,9,4\nqc (84^\\a)-128(%rax),%ymm0\nzd 14,0,11\n"
"zd 14,9,8\nzd 14,13,7\nqf 448^\\b(%rsi),%ymm9\nzd 15,0,10\nzd 15,9,2\nqf 480^\\b(%rsi),%ymm0\nzd 12,0,1\n"
"qc (92^\\a)-128(%rax),%ymm15\nqc (220^\\a)-128(%rax),%ymm13\nshldq $1,%rcx,%r11\nzd 9,15,10\nzd 12,9,3\nzd 0,15,11\n"
"qf 768^\\a(%rdi),%ymm12\nqc (28^\\a)-128(%rax),%ymm15\nzd 9,13,6\nzd 0,13,7\nqf 128^\\b(%rsi),%ymm13\nzd 9,15,4\n"
"zd 0,15,8\nqf 960^\\a(%rdi),%ymm9\nzd 14,0,5\nqf 896^\\a(%rdi),%ymm0\nqf 832^\\a(%rdi),%ymm14\n"
"qh $5,%ymm14,%ymm12,%ymm15\nqb $204,%ymm14,%ymm12,%ymm12\nqh $5,%ymm9,%ymm0,%ymm14\nqg %ymm15,%ymm12,%ymm15\n"
"qb $204,%ymm9,%ymm0,%ymm0\nqf 0^\\b(%rsi),%ymm9\nqg %ymm0,%ymm14,%ymm0\nqb $240,%ymm0,%ymm15,%ymm12\n"
"vperm2f128 $33,%ymm0,%ymm15,%ymm0\nza 0,12,0\nqe %ymm0,%ymm14\nza 0,14,0\nqc (0^\\a)-128(%rax),%ymm15\n"
"qc (64^\\a)-128(%rax),%ymm12\nqf 32^\\b(%rsi),%ymm14\nqf %ymm0,768(%rdx)\nqc (128^\\a)-128(%rax),%ymm0\nzd 9,0,3\n"
"zd 9,12,10\nzd 12,14,11\nqf 160^\\b(%rsi),%ymm12\nzd 14,0,1\nqc (192^\\a)-128(%rax),%ymm0\nzd 9,0,6\nzd 9,15,4\n"
"zd 14,0,7\nzd 15,14,8\nqc (72^\\a)-128(%rax),%ymm15\nqc (136^\\a)-128(%rax),%ymm0\nzd 12,0,1\nzd 13,0,3\n"
"qc (200^\\a)-128(%rax),%ymm0\nzd 13,15,10\nzd 13,0,6\nzd 12,0,7\nzd 13,9,2\nqc (8^\\a)-128(%rax),%ymm9\nzd 12,15,11\n"
"qf 896^\\b(%rsi),%ymm15\nzd 13,9,4\nqf %ymm2,-64(%rcx)\nzd 12,9,8\nzd 14,12,5\nqf %ymm5,-96(%rcx)\n"
"qf 928^\\b(%rsi),%ymm0\nqc (184^\\a)-128(%rax),%ymm2\nzd 0,2,1\nzd 15,2,3\nqc (248^\\a)-128(%rax),%ymm5\nzd 0,5,7\n"
"zd 15,5,6\nqc (120^\\a)-128(%rax),%ymm2\nqc (52^\\a)-128(%rax),%ymm5\nqc (56^\\a)-128(%rax),%ymm13\nzd 15,2,10\n"
"zd 0,2,11\nzd 15,13,4\nqf 864^\\b(%rsi),%ymm2\nqc (116^\\a)-128(%rax),%ymm14\nzd 0,13,8\nqc (244^\\a)-128(%rax),%ymm0\n"
"qf 832^\\b(%rsi),%ymm12\nzd 5,2,8\nqc (172^\\a)-128(%rax),%ymm9\nqc (180^\\a)-128(%rax),%ymm15\nzd 2,15,1\nzd 12,15,3\n"
"zd 0,12,6\nqf 704^\\b(%rsi),%ymm13\nzd 14,12,10\nzd 9,13,3\nqf 736^\\b(%rsi),%ymm15\nzd 2,0,7\nzd 5,12,4\n"
"qc (108^\\a)-128(%rax),%ymm5\nqc (44^\\a)-128(%rax),%ymm0\nqc (236^\\a)-128(%rax),%ymm12\nzd 15,5,11\nzd 9,15,1\n"
"zd 13,5,10\nqf 768^\\b(%rsi),%ymm5\nzd 13,12,6\nzd 13,0,4\nzd 15,0,8\nqf 800^\\b(%rsi),%ymm0\n"
"qc (176^\\a)-128(%rax),%ymm9\nzd 15,12,7\nzd 0,9,1\nzd 2,14,11\nzd 5,9,3\nqc (252^\\a)-128(%rax),%ymm2\n"
"qc (240^\\a)-128(%rax),%ymm14\nqc (104^\\a)-128(%rax),%ymm13\nqc (112^\\a)-128(%rax),%ymm15\n"
"qc (168^\\a)-128(%rax),%ymm12\nzd 0,15,11\nqc (48^\\a)-128(%rax),%ymm9\nzd 5,9,4\nzd 0,9,8\nqf 672^\\b(%rsi),%ymm9\n"
"zd 0,14,7\nzd 5,15,10\nqf 640^\\b(%rsi),%ymm0\nqc (232^\\a)-128(%rax),%ymm15\nzd 12,9,1\nzd 5,14,6\n"
"qc (40^\\a)-128(%rax),%ymm5\nzd 13,9,11\nzd 12,0,3\nzd 0,15,6\nzd 0,5,4\nqc (188^\\a)-128(%rax),%ymm14\nzd 9,15,7\n"
"qf 960^\\b(%rsi),%ymm12\nzd 14,12,3\nzd 9,5,8\nqf 992^\\b(%rsi),%ymm5\nzd 14,5,1\nzd 2,12,6\nzd 13,0,10\n"
"qf 512^\\b(%rsi),%ymm0\nqc (60^\\a)-128(%rax),%ymm13\nqc (224^\\a)-128(%rax),%ymm9\nzd 5,13,8\n"
"qc (124^\\a)-128(%rax),%ymm15\nzd 2,5,7\nzd 5,15,11\nqf 544^\\b(%rsi),%ymm2\nzd 12,13,4\nqf 576^\\b(%rsi),%ymm5\n"
"qc (160^\\a)-128(%rax),%ymm14\nqc (164^\\a)-128(%rax),%ymm13\nzd 0,14,3\nzd 2,14,1\nzd 0,9,6\nzd 9,2,7\n"
"qc (96^\\a)-128(%rax),%ymm9\nzd 0,9,10\nzd 2,9,11\nzd 12,15,10\nqc (32^\\a)-128(%rax),%ymm12\nzd 0,12,4\nzd 2,12,8\n"
"qf 608^\\b(%rsi),%ymm15\nqf -64(%rcx),%ymm14\nzd 13,15,1\nzd 5,13,3\nqf %ymm1,160(%rdx)\nqf %ymm3,128(%rdx)\n"
"qc 24(%rcx),%ymm1\nza 1,14,3\nqf -96(%rcx),%ymm13\nza 1,13,1\nlea 0x180(%rdi),%r8\nqc (484^\\a)-384(%r8),%ymm9\n"
"qc (228^\\a)-128(%rax),%ymm12\nzd 5,9,3\nzd 15,9,1\nzd 5,12,6\nzd 15,12,7\nqf %ymm6,192(%rdx)\nqc 8(%rcx),%ymm6\n"
"za 6,13,9\nqc (356^\\a)-384(%r8),%ymm12\nza 6,14,6\nzd 15,12,9\nzd 5,12,6\nqf %ymm7,224(%rdx)\nqc 16(%rcx),%ymm7\n"
"qc (100^\\a)-128(%rax),%ymm12\nzd 5,12,10\nzd 15,12,11\nqc (420^\\a)-384(%r8),%ymm12\nqf %ymm11,96(%rdx)\n"
"qf %ymm10,64(%rdx)\nza 7,14,10\nza 7,13,7\nzd 5,12,10\nzd 15,12,7\nqc (36^\\a)-128(%rax),%ymm11\nzd 15,11,8\nzd 5,11,4\n"
"qf %ymm4,(%rdx)\nqc (352^\\a)-384(%r8),%ymm4\nqc (%rcx),%ymm12\nza 12,14,14\nza 12,13,13\nqc (292^\\a)-384(%r8),%ymm11\n"
"zd 15,11,13\nzd 5,11,14\nqc (480^\\a)-384(%r8),%ymm5\nzd 2,5,1\nzd 0,5,3\nqf %ymm8,32(%rdx)\nzd 0,4,6\nzd 2,4,9\n"
"qc (416^\\a)-384(%r8),%ymm4\nzd 0,4,10\nzd 2,4,7\nqf 64^\\b(%rsi),%ymm5\nqf 96^\\b(%rsi),%ymm4\n"
"qc (288^\\a)-384(%r8),%ymm15\nzd 0,15,14\nzd 2,15,13\nqc (460^\\a)-384(%r8),%ymm0\nzi 4,0,2\nzi 5,0,8\n"
"qf 224^\\b(%rsi),%ymm0\nqc (452^\\a)-384(%r8),%ymm12\nqf 192^\\b(%rsi),%ymm11\nzi 11,12,15\nzj 8,15,3\n"
"qc (388^\\a)-384(%r8),%ymm8\nzi 0,12,12\nzi 11,8,15\nzj 2,12,1\nqc (396^\\a)-384(%r8),%ymm2\nzi 5,2,12\nzi 4,2,2\n"
"zi 0,8,8\nzj 2,8,7\nzj 15,12,10\nqc (324^\\a)-384(%r8),%ymm2\nqc (332^\\a)-384(%r8),%ymm15\nzi 11,2,12\nzi 5,15,8\n"
"zj 12,8,6\nqc (260^\\a)-384(%r8),%ymm12\nzi 0,2,2\nqc (268^\\a)-384(%r8),%ymm8\nzi 4,15,15\nzj 2,15,9\nzi 4,8,4\n"
"zi 11,12,2\nqc (360^\\a)-384(%r8),%ymm11\nzi 5,8,5\nzi 0,12,0\nqf 256^\\b(%rsi),%ymm12\nqc (488^\\a)-384(%r8),%ymm8\n"
"zj 4,0,13\nzj 2,5,14\nqf 672^\\b(%rsi),%ymm4\nqf 640^\\b(%rsi),%ymm2\nqc (424^\\a)-384(%r8),%ymm5\n"
"qf 384^\\b(%rsi),%ymm0\nzd 8,2,3\nzd 2,5,10\nzd 11,4,9\nzd 8,4,1\nzd 4,5,7\nqc (464^\\a)-384(%r8),%ymm15\n"
"qc (296^\\a)-384(%r8),%ymm8\nzd 11,2,6\nzd 4,8,13\nqc (472^\\a)-384(%r8),%ymm4\nqf 416^\\b(%rsi),%ymm5\nzd 2,8,14\n"
"zi 12,4,2\nzi 5,15,11\nzi 0,15,15\nqc (408^\\a)-384(%r8),%ymm8\nzj 2,15,3\nqf 288^\\b(%rsi),%ymm2\nzi 2,4,4\nzj 11,4,1\n"
"zi 2,8,4\nqc (400^\\a)-384(%r8),%ymm11\nzi 5,11,15\nzi 12,8,8\nzj 4,15,7\nzi 0,11,4\nqc (344^\\a)-384(%r8),%ymm11\n"
"zj 8,4,10\nqc (336^\\a)-384(%r8),%ymm4\nzi 12,11,15\nzi 0,4,8\nzj 15,8,6\nzi 2,11,11\nzi 5,4,4\n"
"qc (272^\\a)-384(%r8),%ymm15\nqc (280^\\a)-384(%r8),%ymm8\nzj 11,4,9\nzi 12,8,4\nzi 5,15,5\nzi 0,15,0\nzi 2,8,2\n"
"zj 4,0,14\nqc (376^\\a)-384(%r8),%ymm4\nqc (492^\\a)-384(%r8),%ymm0\nqf 736^\\b(%rsi),%ymm12\nqf 704^\\b(%rsi),%ymm11\n"
"zd 0,11,3\nqc (364^\\a)-384(%r8),%ymm15\nqf 320^\\b(%rsi),%ymm8\nzj 5,2,13\nqc (300^\\a)-384(%r8),%ymm5\n"
"qc (428^\\a)-384(%r8),%ymm2\nzd 12,15,9\nzd 11,15,6\nqc (440^\\a)-384(%r8),%ymm15\nzd 0,12,1\nzd 12,2,7\n"
"qf 928^\\b(%rsi),%ymm0\nzd 12,5,13\nzd 11,2,10\nzd 11,5,14\nqc (312^\\a)-384(%r8),%ymm5\nqc (504^\\a)-384(%r8),%ymm2\n"
"qf 896^\\b(%rsi),%ymm12\nqf 448^\\b(%rsi),%ymm11\nzd 2,12,3\nzd 15,0,7\nzd 0,2,1\nqf 352^\\b(%rsi),%ymm2\nzd 4,12,6\n"
"zd 15,12,10\nqc (476^\\a)-384(%r8),%ymm15\nzd 5,12,14\nzd 0,5,13\nzi 8,15,5\nzd 4,0,9\nqf 480^\\b(%rsi),%ymm4\n"
"qc (468^\\a)-384(%r8),%ymm0\nzi 2,15,15\nzi 11,0,12\nzj 5,12,3\nqc (412^\\a)-384(%r8),%ymm5\nzi 4,0,0\nzj 15,0,1\n"
"qc (404^\\a)-384(%r8),%ymm0\nzi 2,5,15\nzi 8,5,5\nzi 11,0,12\nzi 4,0,0\nzj 15,0,7\nqc (340^\\a)-384(%r8),%ymm15\n"
"zi 4,15,0\nzj 5,12,10\nqc (348^\\a)-384(%r8),%ymm5\nzi 8,5,12\nzi 11,15,15\nzj 12,15,6\nqf 32^\\b(%rsi),%ymm12\n"
"qc (276^\\a)-384(%r8),%ymm15\nzi 4,15,4\nzi 2,5,5\nzi 11,15,11\nqc (284^\\a)-384(%r8),%ymm15\nzj 0,5,9\nzi 8,15,0\n"
"zi 2,15,2\nqc (500^\\a)-384(%r8),%ymm5\nqf 832^\\b(%rsi),%ymm8\nqf 864^\\b(%rsi),%ymm15\nzj 11,0,14\n"
"qc (436^\\a)-384(%r8),%ymm0\nzd 5,15,1\nzd 5,8,3\nqf 128^\\b(%rsi),%ymm5\nzj 4,2,13\nzd 15,0,7\n"
"qc (308^\\a)-384(%r8),%ymm4\nqc (448^\\a)-384(%r8),%ymm2\nqc (372^\\a)-384(%r8),%ymm11\nzd 8,11,6\nzd 15,11,9\nzi 5,2,11\n"
"zd 8,0,10\nzd 8,4,14\nqc (456^\\a)-384(%r8),%ymm0\nqf 0^\\b(%rsi),%ymm8\nzd 15,4,13\nzi 8,0,4\nzj 11,4,3\n"
"qf 160^\\b(%rsi),%ymm4\nzi 4,2,2\nqc (392^\\a)-384(%r8),%ymm15\nzi 12,0,0\nzj 2,0,1\nqc (384^\\a)-384(%r8),%ymm2\n"
"zi 8,15,0\nzi 12,15,15\nzi 5,2,11\nzj 0,11,10\nzi 4,2,2\nqc (320^\\a)-384(%r8),%ymm0\nzj 15,2,7\nzi 5,0,2\n"
"qc (328^\\a)-384(%r8),%ymm15\nzi 8,15,11\nzi 12,15,15\nzi 4,0,0\nzj 2,11,6\nqc (256^\\a)-384(%r8),%ymm2\n"
"qc (264^\\a)-384(%r8),%ymm11\nzj 15,0,9\nzi 4,2,4\nzi 12,11,12\nqf 800^\\b(%rsi),%ymm0\nzi 8,11,8\nzi 5,2,5\nzj 8,5,14\n"
"zj 4,12,13\nqc (496^\\a)-384(%r8),%ymm2\nqf 768^\\b(%rsi),%ymm4\nqf 960^\\b(%rsi),%ymm5\nqc (432^\\a)-384(%r8),%ymm15\n"
"zd 2,4,3\nzd 0,2,1\nqc (368^\\a)-384(%r8),%ymm2\nzd 4,2,6\nzd 0,2,9\nqf -96(%rcx),%ymm2\nzd 0,15,7\n"
"qc (508^\\a)-384(%r8),%ymm11\nqc (304^\\a)-384(%r8),%ymm12\nzd 4,15,10\nzd 0,12,13\nzd 4,12,14\nqf 992^\\b(%rsi),%ymm8\n"
"zd 11,8,1\nzd 5,11,3\nqf -64(%rcx),%ymm15\nqf %ymm3,448(%rdx)\nqc -24(%rcx),%ymm3\nza 3,2,11\nqf %ymm1,480(%rdx)\n"
"za 3,15,1\nlea 0x280(%rdi),%rax\nqc (636^\\a)-640(%rax),%ymm3\nzd 5,3,1\nzd 8,3,11\nqc (380^\\a)-384(%r8),%ymm3\n"
"zd 5,3,6\nzd 8,3,9\nqf %ymm6,320(%rdx)\nqf %ymm9,352(%rdx)\nqc -32(%rcx),%ymm3\nza 3,2,6\nqc (572^\\a)-640(%rax),%ymm12\n"
"za 3,15,3\nzd 5,12,3\nzd 8,12,6\nqc -16(%rcx),%ymm9\nqc (444^\\a)-384(%r8),%ymm12\nzd 5,12,10\nzd 8,12,7\n"
"qf %ymm10,384(%rdx)\nqc (700^\\a)-640(%rax),%ymm12\nza 9,15,10\nqf %ymm7,416(%rdx)\nza 2,9,9\nzd 5,12,10\nzd 8,12,9\n"
"qc (316^\\a)-384(%r8),%ymm7\nzd 5,7,14\nzd 8,7,13\nqf %ymm14,256(%rdx)\nqc -8(%rcx),%ymm7\nqf %ymm13,288(%rdx)\n"
"qc (624^\\a)-640(%rax),%ymm12\nza 7,15,15\nqc (764^\\a)-640(%rax),%ymm14\nza 7,2,2\nzd 5,14,15\nzd 8,14,2\n"
"qc (560^\\a)-640(%rax),%ymm5\nzd 0,12,11\nzd 4,12,1\nzd 0,5,6\nzd 4,5,3\nqc (604^\\a)-640(%rax),%ymm7\n"
"qc (688^\\a)-640(%rax),%ymm5\nzd 0,5,9\nqf 320^\\b(%rsi),%ymm8\nqc (752^\\a)-640(%rax),%ymm13\nzd 4,5,10\nzd 4,13,15\n"
"zd 0,13,2\nqf 352^\\b(%rsi),%ymm0\nqc (596^\\a)-640(%rax),%ymm4\nqf 480^\\b(%rsi),%ymm12\nqf 448^\\b(%rsi),%ymm14\n"
"zi 8,7,13\nzi 14,4,5\nzj 13,5,1\nzi 0,7,7\nqc (660^\\a)-640(%rax),%ymm13\nzi 12,4,4\nzi 14,13,5\nzj 7,4,11\n"
"qc (668^\\a)-640(%rax),%ymm7\nzi 8,7,4\nzi 0,7,7\nzi 12,13,13\nzj 7,13,9\nqc (532^\\a)-640(%rax),%ymm7\n"
"qc (540^\\a)-640(%rax),%ymm13\nzj 5,4,10\nzi 8,13,5\nzi 14,7,4\nzj 5,4,3\nqc (724^\\a)-640(%rax),%ymm5\nzi 12,7,7\n"
"qc (732^\\a)-640(%rax),%ymm4\nzi 0,13,13\nzj 7,13,6\nqc (568^\\a)-640(%rax),%ymm7\nzi 8,4,8\nzi 12,5,12\nzi 14,5,5\n"
"qf 0^\\b(%rsi),%ymm14\nqc (632^\\a)-640(%rax),%ymm13\nzi 0,4,0\nzj 12,0,2\nzj 8,5,15\nqf 928^\\b(%rsi),%ymm4\n"
"qf 896^\\b(%rsi),%ymm5\nqc (696^\\a)-640(%rax),%ymm0\nqc (760^\\a)-640(%rax),%ymm8\nzd 4,0,9\nzd 5,0,10\nzd 7,5,3\n"
"zd 5,8,15\nzd 13,5,1\nzd 13,4,11\nzd 7,4,6\nqf 128^\\b(%rsi),%ymm7\nqc (576^\\a)-640(%rax),%ymm12\n"
"qc (584^\\a)-640(%rax),%ymm5\nzi 14,5,0\nqf 160^\\b(%rsi),%ymm13\nzd 4,8,2\nzi 13,12,8\nzi 7,12,12\n"
"qc (648^\\a)-640(%rax),%ymm4\nzj 0,12,1\nqf 32^\\b(%rsi),%ymm0\nzi 0,5,5\nzj 8,5,11\nzi 0,4,5\n"
"qc (640^\\a)-640(%rax),%ymm8\nzi 13,8,12\nzi 14,4,4\nzj 5,12,9\nzi 7,8,5\nqc (520^\\a)-640(%rax),%ymm8\nzj 4,5,10\n"
"qc (512^\\a)-640(%rax),%ymm4\nzi 14,8,5\nzi 13,4,12\nzi 7,4,4\nzi 0,8,8\nzj 12,8,6\nzj 5,4,3\n"
"qc (704^\\a)-640(%rax),%ymm5\nqc (712^\\a)-640(%rax),%ymm12\nzi 14,12,14\nzi 0,12,0\nzi 7,5,7\nzj 14,7,15\n"
"qc (672^\\a)-640(%rax),%ymm4\nzi 13,5,5\nqc (616^\\a)-640(%rax),%ymm7\nqf 640^\\b(%rsi),%ymm13\nqf 672^\\b(%rsi),%ymm8\n"
"qc (552^\\a)-640(%rax),%ymm12\nzj 0,5,2\nzd 7,13,1\nqf 544^\\b(%rsi),%ymm0\nqc (736^\\a)-640(%rax),%ymm5\nzd 7,8,11\n"
"qc (744^\\a)-640(%rax),%ymm7\nqc (680^\\a)-640(%rax),%ymm14\nzd 8,12,6\nzd 13,12,3\nzd 8,14,9\n"
"qc (608^\\a)-640(%rax),%ymm12\nzd 8,7,2\nzd 13,14,10\nzd 13,7,15\nqf 64^\\b(%rsi),%ymm7\nqc (544^\\a)-640(%rax),%ymm13\n"
"qf 512^\\b(%rsi),%ymm8\nqf 192^\\b(%rsi),%ymm14\nzd 12,8,1\nzd 0,12,11\nzd 4,8,10\nzd 5,8,15\nzd 4,0,9\n"
"qf 96^\\b(%rsi),%ymm4\nzd 13,8,3\nzd 0,13,6\nqc (588^\\a)-640(%rax),%ymm12\nzi 7,12,13\nzd 0,5,2\nqf 224^\\b(%rsi),%ymm0\n"
"zi 4,12,5\nqc (580^\\a)-640(%rax),%ymm8\nzi 14,8,12\nzj 13,12,1\nqc (652^\\a)-640(%rax),%ymm13\nzi 0,8,8\nzj 5,8,11\n"
"qc (644^\\a)-640(%rax),%ymm5\nzi 0,5,12\nzi 4,13,8\nzi 7,13,13\nzi 14,5,5\nzj 12,8,9\nqc (516^\\a)-640(%rax),%ymm12\n"
"zi 0,12,8\nzi 14,12,12\nzj 13,5,10\nqc (524^\\a)-640(%rax),%ymm5\nzi 7,5,13\nzj 12,13,3\nqc (708^\\a)-640(%rax),%ymm12\n"
"zi 4,5,5\nqc (692^\\a)-640(%rax),%ymm13\nzi 0,12,0\nzi 14,12,14\nzj 8,5,6\nqc (716^\\a)-640(%rax),%ymm5\nzi 7,5,7\n"
"qc (628^\\a)-640(%rax),%ymm8\nqf 832^\\b(%rsi),%ymm12\nzi 4,5,4\nqf 864^\\b(%rsi),%ymm5\nzj 14,7,15\n"
"qf 288^\\b(%rsi),%ymm7\nzd 8,5,11\nzj 0,4,2\nzd 13,5,9\nzd 8,12,1\nqf 384^\\b(%rsi),%ymm0\nqc (564^\\a)-640(%rax),%ymm4\n"
"qc (592^\\a)-640(%rax),%ymm14\nzd 12,4,3\nzd 13,12,10\nqc (756^\\a)-640(%rax),%ymm13\nzd 12,13,15\n"
"qc (600^\\a)-640(%rax),%ymm8\nzi 0,14,12\nzd 5,4,6\nqf 256^\\b(%rsi),%ymm4\nzd 5,13,2\nzi 4,8,13\nzj 12,13,1\n"
"qf 416^\\b(%rsi),%ymm12\nqc (664^\\a)-640(%rax),%ymm13\nzi 7,8,5\nzi 12,14,14\nzj 5,14,11\nzi 4,13,5\nzi 7,13,13\n"
"qc (656^\\a)-640(%rax),%ymm8\nzi 0,8,14\nzj 5,14,10\nzi 12,8,5\nqc (528^\\a)-640(%rax),%ymm8\nzj 13,5,9\nzi 0,8,5\n"
"qc (536^\\a)-640(%rax),%ymm13\nzi 4,13,14\nzj 5,14,3\nzi 12,8,5\nzi 7,13,13\nqc (720^\\a)-640(%rax),%ymm8\nzi 12,8,12\n"
"zj 5,13,6\nqc (728^\\a)-640(%rax),%ymm5\nzi 7,5,7\nzi 4,5,4\nzi 0,8,0\nqf 608^\\b(%rsi),%ymm5\nzj 4,0,15\nzj 12,7,2\n"
"qf 576^\\b(%rsi),%ymm7\nqc (612^\\a)-640(%rax),%ymm4\nqf 704^\\b(%rsi),%ymm0\nqc (676^\\a)-640(%rax),%ymm14\nzd 5,4,11\n"
"qc (548^\\a)-640(%rax),%ymm13\nzd 5,14,9\nzd 7,13,3\nzd 5,13,6\nqf -64(%rcx),%ymm8\nqc (620^\\a)-640(%rax),%ymm12\n"
"zd 7,14,10\nqc (740^\\a)-640(%rax),%ymm14\nzd 5,14,2\nzd 7,14,15\nqf 736^\\b(%rsi),%ymm13\nzd 12,13,11\nzd 0,12,1\n"
"qc 768(%rdx),%ymm12\nzd 7,4,1\nqf %ymm11,608(%rdx)\nqf -96(%rcx),%ymm4\nqc (556^\\a)-640(%rax),%ymm14\n"
"lea 0x380(%rdi),%r8\nqc (812^\\a)-896(%r8),%ymm11\nqf %ymm1,576(%rdx)\nza 8,12,1\nza 4,12,12\nzd 13,11,12\nzd 0,11,1\n"
"zd 13,14,6\nzd 0,14,3\nqf %ymm6,544(%rdx)\nqc 792(%rdx),%ymm6\nqc (1004^\\a)-896(%r8),%ymm14\nza 6,8,11\nza 6,4,6\n"
"qf %ymm3,512(%rdx)\nzd 0,14,11\nzd 13,14,6\nqc 784(%rdx),%ymm3\nqc (684^\\a)-640(%rax),%ymm14\nzd 0,14,10\nzd 13,14,9\n"
"qf %ymm10,640(%rdx)\nqf %ymm9,672(%rdx)\nqc (940^\\a)-896(%r8),%ymm14\nza 3,8,10\nza 3,4,3\nzd 0,14,10\nzd 13,14,3\n"
"qc (748^\\a)-640(%rax),%ymm9\nzd 0,9,15\nzd 13,9,2\nqf %ymm15,704(%rdx)\nqc 776(%rdx),%ymm14\nqf %ymm2,736(%rdx)\n"
"za 8,14,2\nqc (932^\\a)-896(%r8),%ymm8\nzd 7,8,10\nzd 5,8,3\nqc (876^\\a)-896(%r8),%ymm9\nqc (804^\\a)-896(%r8),%ymm15\n"
"za 4,14,4\nzd 13,9,4\nzd 0,9,2\nzd 7,15,1\nzd 5,15,12\nqc (996^\\a)-896(%r8),%ymm0\nzd 5,0,6\nqf 128^\\b(%rsi),%ymm13\n"
"qc (868^\\a)-896(%r8),%ymm14\nzd 7,0,11\nqf 160^\\b(%rsi),%ymm0\nqc (768^\\a)-896(%r8),%ymm8\nzd 5,14,4\nzd 7,14,2\n"
"qc (776^\\a)-896(%r8),%ymm5\nqf 32^\\b(%rsi),%ymm7\nzi 13,8,9\nqf 0^\\b(%rsi),%ymm15\nzi 15,5,14\nzj 9,14,1\nzi 0,8,8\n"
"qc (904^\\a)-896(%r8),%ymm9\nzi 7,5,5\nqc (896^\\a)-896(%r8),%ymm14\nzj 8,5,12\nzi 7,9,5\nzi 15,9,9\nzi 0,14,8\n"
"zi 13,14,14\nzj 5,8,3\nzj 9,14,10\nqc (968^\\a)-896(%r8),%ymm5\nqc (960^\\a)-896(%r8),%ymm9\nzi 13,9,8\nzi 15,5,14\n"
"zj 8,14,11\nqc (840^\\a)-896(%r8),%ymm8\nzi 7,5,5\nqc (832^\\a)-896(%r8),%ymm14\nzi 0,9,9\nzj 5,9,6\nzi 0,14,0\n"
"qc (1016^\\a)-896(%r8),%ymm5\nzi 7,8,7\nzi 15,8,15\nqf 256^\\b(%rsi),%ymm8\nzi 13,14,13\nqf 928^\\b(%rsi),%ymm14\n"
"zj 0,7,4\nzj 15,13,2\nqc (824^\\a)-896(%r8),%ymm0\nqf 896^\\b(%rsi),%ymm7\nqc (952^\\a)-896(%r8),%ymm9\n"
"qf 384^\\b(%rsi),%ymm15\nzd 0,7,1\nzd 7,9,10\nzd 14,0,12\nzd 5,14,6\nqc (888^\\a)-896(%r8),%ymm0\n"
"qc (784^\\a)-896(%r8),%ymm13\nzd 14,9,3\nzd 5,7,11\nzd 14,0,4\nqc (792^\\a)-896(%r8),%ymm5\nqf 416^\\b(%rsi),%ymm14\n"
"zd 7,0,2\nzi 8,5,7\nzi 14,13,0\nzi 15,13,13\nqc (920^\\a)-896(%r8),%ymm9\nzj 7,13,1\nqf 288^\\b(%rsi),%ymm7\nzi 7,5,5\n"
"zj 0,5,12\nzi 7,9,0\nqc (912^\\a)-896(%r8),%ymm5\nzi 14,5,13\nzi 8,9,9\nzj 0,13,3\nzi 15,5,5\n"
"qc (984^\\a)-896(%r8),%ymm0\nzj 9,5,10\nqc (976^\\a)-896(%r8),%ymm5\nzi 8,0,13\nzi 15,5,9\nzi 14,5,5\nzi 7,0,0\n"
"zj 13,9,11\nqc (848^\\a)-896(%r8),%ymm13\nqc (856^\\a)-896(%r8),%ymm9\nzj 5,0,6\nzi 8,9,5\nzi 14,13,0\nzi 15,13,15\n"
"zi 7,9,7\nzj 5,15,2\nqf 960^\\b(%rsi),%ymm8\nqc (828^\\a)-896(%r8),%ymm5\nqc (1008^\\a)-896(%r8),%ymm14\n"
"qf 992^\\b(%rsi),%ymm13\nzd 8,5,1\nqc (1020^\\a)-896(%r8),%ymm9\nqf 192^\\b(%rsi),%ymm15\nzj 0,7,4\n"
"qc (956^\\a)-896(%r8),%ymm0\nzd 8,9,11\nzd 13,9,6\nqf 800^\\b(%rsi),%ymm9\nqc (892^\\a)-896(%r8),%ymm7\nzd 5,13,12\n"
"zd 13,0,3\nqc (816^\\a)-896(%r8),%ymm5\nzd 13,7,4\nqc (880^\\a)-896(%r8),%ymm13\nzd 8,7,2\nzd 8,0,10\n"
"qc (944^\\a)-896(%r8),%ymm0\nqf 768^\\b(%rsi),%ymm7\nqf 64^\\b(%rsi),%ymm8\nzd 5,7,1\nzd 9,0,3\nzd 9,5,12\n"
"qf 224^\\b(%rsi),%ymm5\nzd 14,7,11\nzd 0,7,10\nzd 14,9,6\nzd 13,7,2\nqc (772^\\a)-896(%r8),%ymm0\nzi 15,0,7\nzd 9,13,4\n"
"qf 96^\\b(%rsi),%ymm14\nqc (780^\\a)-896(%r8),%ymm9\nzi 5,0,0\nzi 8,9,13\nzj 7,13,1\nqc (900^\\a)-896(%r8),%ymm7\n"
"zi 14,9,9\nzj 0,9,12\nqc (908^\\a)-896(%r8),%ymm0\nzi 5,7,13\nzi 15,7,7\nzi 14,0,9\nzj 13,9,3\n"
"qc (972^\\a)-896(%r8),%ymm13\nzi 8,13,9\nzi 14,13,13\nzi 8,0,0\nzj 7,0,10\nqc (964^\\a)-896(%r8),%ymm7\nzi 15,7,0\n"
"zj 9,0,11\nqc (844^\\a)-896(%r8),%ymm9\nzi 5,7,7\nzi 8,9,8\nzj 13,7,6\nqc (936^\\a)-896(%r8),%ymm0\n"
"qc (836^\\a)-896(%r8),%ymm7\nzi 14,9,14\nqf 640^\\b(%rsi),%ymm13\nqc (808^\\a)-896(%r8),%ymm9\nzi 15,7,15\nzi 5,7,5\n"
"qf 672^\\b(%rsi),%ymm7\nzj 8,15,2\nqf 352^\\b(%rsi),%ymm8\nqf 448^\\b(%rsi),%ymm15\nzj 14,5,4\nzd 9,7,12\nzd 13,9,1\n"
"zd 0,7,3\nqc (872^\\a)-896(%r8),%ymm5\nqc (788^\\a)-896(%r8),%ymm14\nqc (1000^\\a)-896(%r8),%ymm9\nzd 13,9,11\n"
"zd 0,13,10\nzi 15,14,0\nzd 7,9,6\nzd 13,5,2\nqc (796^\\a)-896(%r8),%ymm13\nqf 320^\\b(%rsi),%ymm9\nzd 7,5,4\nzi 9,13,7\n"
"zi 8,13,5\nqf 480^\\b(%rsi),%ymm13\nzj 0,7,1\nqc (924^\\a)-896(%r8),%ymm0\nzi 13,14,7\nzj 5,7,12\nzi 9,0,5\nzi 8,0,14\n"
"qc (916^\\a)-896(%r8),%ymm0\nzi 15,0,7\nzj 5,7,10\nzi 13,0,5\nqc (980^\\a)-896(%r8),%ymm0\nzj 14,5,3\nzi 15,0,7\n"
"qc (988^\\a)-896(%r8),%ymm14\nzi 13,0,0\nzi 8,14,5\nzi 9,14,14\nzj 7,14,11\nqc (852^\\a)-896(%r8),%ymm7\n"
"qc (860^\\a)-896(%r8),%ymm14\nzj 0,5,6\nzi 8,14,0\nzi 13,7,5\nzi 9,14,9\nzi 15,7,7\nqf 864^\\b(%rsi),%ymm8\n"
"qc (820^\\a)-896(%r8),%ymm15\nqf 832^\\b(%rsi),%ymm13\nqc (948^\\a)-896(%r8),%ymm14\nzj 9,7,2\nzj 0,5,4\nzd 8,15,12\n"
"zd 15,13,1\nqf (%rcx),%ymm0\nzd 13,14,10\nzd 8,14,3\nqf -96(%rcx),%ymm9\nqi -32(%rcx),%ymm0,%ymm0\n"
"qc (1012^\\a)-896(%r8),%ymm5\nqc (884^\\a)-896(%r8),%ymm7\nzd 13,5,11\nqi -64(%rcx),%ymm9,%ymm9\nqf 544^\\b(%rsi),%ymm15\n"
"zd 13,7,2\nqa 768(%rdx),%ymm0,%ymm0\nzd 8,7,4\nqc (992^\\a)-896(%r8),%ymm7\nqc (800^\\a)-896(%r8),%ymm13\n"
"vpsubd .Lk(%rip),%ymm0,%ymm0\nzd 15,13,12\nzd 8,5,6\nqf 512^\\b(%rsi),%ymm5\nqc (928^\\a)-896(%r8),%ymm8\n"
"vpsubd .Lk(%rip),%ymm9,%ymm9\nzd 13,5,1\nzd 15,7,6\nvpor %ymm9,%ymm0,%ymm0\nqf %ymm12,800(%rdx)\nzd 5,8,10\n"
"vptest 32+.Lk(%rip),%ymm0\nqc (864^\\a)-896(%r8),%ymm0\nzd 15,0,4\nzd 5,0,2\nqf %ymm4,-96(%rcx)\nzd 7,5,11\nzd 15,8,3\n"
"qf %ymm2,-128(%rcx)\nqf %ymm11,(%rcx)\nqf %ymm10,-64(%rcx)\nqf %ymm1,768(%rdx)\nqf %ymm6,32(%rcx)\nqf %ymm3,-32(%rcx)\n"
"jnz .Lrec\nvzeroupper\nret\n.endm\nnop\nnop\nnop\nmovl %esi,%eax\nxorl %edi,%eax\ntestb $32,%al\n"
"jne .Lodd\nqz 0,0\n.p2align 6\n.Lodd: qz 32,512\n.Lrec: vzeroupper\njmp n16_recheck_fp64\n.p2align 6\n.Lk: .fill 8,4,0x39000000\n"
".fill 8,4,0x78000000\n.purgem qj\n.purgem qa\n.purgem qb\n.purgem qc\n.purgem qd\n.purgem qe\n.purgem qf\n.purgem qg\n.purgem qh\n"
".purgem qi\n.size challenge_gemm,.-challenge_gemm\n");

/* Reached only when the sums look wrong; C holds the finished Winograd result.
 * Bits of |x| sort like the floats, with Inf and NaN on top, and -ffast-math
 * cannot drop an integer test. C stands when the exact maxima of A and B lie in
 * [1e-15, 1e15] and within a factor of 8. Otherwise it is written again. */
#include <immintrin.h>
static unsigned n16_max(const float *p)
{
    __m256i m = _mm256_setzero_si256();
    unsigned v[8], r = 0;
    for (int i = 0; i < 256; i += 8)
        m = _mm256_max_epu32(m, _mm256_and_si256(_mm256_set1_epi32(0x7fffffff), _mm256_loadu_si256((const __m256i *)(p + i))));
    _mm256_storeu_si256((__m256i *)v, m);
    for (int i = 0; i < 8; ++i) if (v[i] > r) r = v[i];
    return r;
}
__attribute__((used, noinline))
static void n16_recheck_fp64(const float *A, const float *B, float *C)
{
    unsigned x = n16_max(A), y = n16_max(B), lo = x < y ? x : y, hi = x < y ? y : x;
    if (!lo && hi < 0x7f800000u) {
        for (int i = 0; i < 256; i += 8) _mm256_storeu_ps(C + i, _mm256_setzero_ps());
        return;
    }
    if (lo >= 0x26901d7du && hi <= 0x58635fa9u && hi - lo <= 3u << 23) return;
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

__attribute__((used, noinline, optimize("Os,no-unroll-loops")))
static void n16_fallback(const float *A, const float *B, float *C, int M, int N, int K)
#else
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
#endif
{
    if (M <= 0 || N <= 0) return;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float dot = 0.0f;
            for (int k = 0; k < K; ++k) dot += A[k] * B[(size_t)k * N + j];
            C[j] = dot;
        }
        C += N;
        if (K > 0) A += K;
    }
}
