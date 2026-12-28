/* C = A * B in single precision, 128 x 128. Wertyk.
 * Based on AutoPrize #33931 by kamenlevi (MIT). Credits follow.
 * Compute ax + by as (a + y)(b + x) - ab - xy on half of K.
 * The other half uses direct products. Bound every pair on both
 * sides. Bit 30 clear in an OR means every magnitude is below 2.
 * For the first two A groups check the product and two-term sum
 * (so the second product is at most 4 up to rounding). For the
 * last two groups and all of B check the entries themselves.
 * The first 16 entries on either side can only certify a lower
 * bound of 1/2. If in doubt, use both full maxima.
 * Compute rows 124 to 127 while packing B. The remaining 62
 * row pairs can now prefetch A without a branch or an overrun.
 * Shorten the C hints and pull back the two highest B hints in
 * the last group. Jump over alignment padding on loop entry.
 */
/* kamenlevi, 26 December 2026: the guard also compares the correction sums and sampled entries of C with sampled entries of A and B; new slow path. */
/* kamenlevi, 26 December 2026: fewer instructions at the start and the end of a call, the guard over all rows and columns in the row pass, after each panel and in three comparisons; order from a timing search. Same arithmetic. */
/* kamenlevi, 26 December 2026: rows. Which row of B (column of A) each step of the 2x32 tile uses, the place of every packed vector, and the instruction order again, chosen by timing (same arithmetic); packed panel, row sums and column sums at other places of the scratch block. */
/* Changes by kamenlevi, December 2026: instruction order and registers from a timing search on Zen 3, same arithmetic. Direct source: autoprize #26741 by tcb_dna, MIT. */
/* MIT License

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
/* Derived from autoprize entry #13816 by apullin (apullin-n128-c6a-s4-6882), the n=128 #2 on 2026-12-15,
 * MIT-licensed public entry. Kernels derived from it must keep
 * a header naming entry #13816 by apullin. */
/* tcb_dna: changed from the entry above: instruction order of the main tile,
 * place of each vector in the packed B,
 * the start of the next tile mixed into the last group, one load for both row sums. Found by a timing search on Zen 3, arithmetic unchanged.
 * B is now packed by two passes of four rows by 16 columns each, instead of one pass of two rows by 32,
 * and the packed panel starts at a fixed distance from the B columns of its panel (tcb_dna).
 * This version: new instruction order, searched by timing whole calls; the scratch block is chosen from the addresses of A, B and C, no clock and no state between calls; fixed registers for the pointers (tcb_dna).
 * Register reuse in this tile was also studied in entry #16887 by Lexovian.
 * The tile change started from the leaf of entry #24930 by SohaibAli9. */
/* SPDX-License-Identifier: MIT
 * Adapt the early B loads of champ_n32_v7 to packed Winograd sums.
 * After the top FMA for columns 16..23, load both vectors for
 * columns 24..31 into ymm0/1. Finish the bottom row in ymm4/5,
 * then reuse those registers for the last vector's top row.
 * Keep the eight accumulators in ymm8..15 for shorter VEX encodings
 * on the additions that form the two factors.
 * Copyright (c) 2026 AutoPrize contributors
 * Adapted from apullin champ_n128_v5. Prefetch the two outside lines
 * of each row of the reduction slice, eight rows ahead. Its 12 scratch
 * windows are gone here. The B panel starts at float 1952.
 * Based on tcb_dna #12463, tugay #12348 and apullin champ_n128_v4
 * and #10268. Pack four eta vectors while computing the first tile.
 * Keep the two high-half loads ahead of the low-half streaming stores.
 *
 * Zen 3 SGEMM for 128 x 128, derived from MIT-licensed AutoPrize work by
 * CubeJerry (#2176), tcb_dna (#2278, #2743, #2917, #4091, #4599),
 * saatvik-viniak (#2328, #2835, #2944, #4671) and tugay (#4561).
 * The packed loop follows the paired stores and the vector load order
 * developed with Lexovian (#7768). The packed loop alignment and the
 * offset of the B panel are tuned together. Workspace selection uses
 * the input addresses to stagger the scratch and matrix streams.
 *
 * Four 32-column panels share a row correction pass. In each panel the
 * first four rows pack B while accumulating their results. The remaining
 * tiles reuse that 16 KiB copy. Each group combines two direct products
 * and a Winograd pair with k indices eight apart. The corrections remove
 * the extra row and column products introduced by the pair.
 */
/* The scratch holds the row sums, the column sums and one packed panel,
 * 24 KiB inside one block of 32 KiB. A block is described by the bits
 * 15..18 XOR 20..23 of its address. A, B and C touch at most three
 * blocks each, so at most nine of the sixteen values are taken: use the
 * first scratch block with a value that none of them has.
 * The choice depends on the addresses only: no clock is read and nothing
 * is kept between calls. */
/* The values of the blocks that a matrix of 64 KiB touches, one bit each. */
/* Descend in four-row groups, prefetch distance 8 rows (apullin w89). */
/* Consume one packed group per step.
 * For k = 16*b + q, use k and k+8 as a pair and k+64 and k+72 directly. */
/* Four rows by 16 columns: pack half a panel of B while it computes the first four rows,
 * twice per panel. Each line of B is read in one pass only. The eight sums and both eta
 * sums stay in registers. s0..s7 are the places of the eight vectors in the packed group. */
/* Set gc ahead of tile entry to keep the packed loop aligned. */
/* addq $4096, bp */
/* addq $-12288, bp */
/* Use streaming stores only for complete aligned cache lines. */
/* One-letter macros: M fused multiply-add, A add, S subtract, B broadcast, L/U aligned/unaligned move, N negative fused multiply-add,
 * P multiply, E broadcast pair, H shuffle, T/W prefetch; then encoding length (3 vex3, 4 disp32) and operand kinds. */
__asm__(
".text\n"
".macro Axxx a,b,c\n"
"vaddps %xmm\\a,%xmm\\b,%xmm\\c\n"
".endm\n"
".macro Ayyy a,b,c\n"
"vaddps %ymm\\a,%ymm\\b,%ymm\\c\n"
".endm\n"
".macro Bdiy a,b\n"
"vbroadcastss \\a(%rdi),%ymm\\b\n"
".endm\n"
".macro Bdxy a,b\n"
"vbroadcastss \\a(%rdx),%ymm\\b\n"
".endm\n"
".macro Ediy a,b\n"
"vbroadcastsd \\a(%rdi),%ymm\\b\n"
".endm\n"
".macro Laxy a,b\n"
"vmovaps \\a(%rax),%ymm\\b\n"
".endm\n"
".macro Lcxy a,b\n"
"vmovaps \\a(%rcx),%ymm\\b\n"
".endm\n"
".macro Lxbx a,b\n"
"vmovaps %xmm\\a,\\b(%rbx)\n"
".endm\n"
".macro Lyax a,b\n"
"vmovaps %ymm\\a,\\b(%rax)\n"
".endm\n"
".macro Lycx a,b\n"
"vmovaps %ymm\\a,\\b(%rcx)\n"
".endm\n"
".macro Lyy a,b\n"
"vmovaps %ymm\\a,%ymm\\b\n"
".endm\n"
".macro Myyy a,b,c\n"
"vfmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n"
".endm\n"
".macro Nbpyy a,b,c\n"
"vfnmadd231ps \\a(%rbp),%ymm\\b,%ymm\\c\n"
".endm\n"
".macro Nyyy a,b,c\n"
"vfnmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n"
".endm\n"
".macro Pbpyy a,b,c\n"
"vmulps \\a(%rbp),%ymm\\b,%ymm\\c\n"
".endm\n"
".macro T8 a\n"
"prefetcht0 \\a(%r8)\n"
".endm\n"
".macro Tbp a\n"
"prefetcht0 \\a(%rbp)\n"
".endm\n"
".macro Tdx a\n"
"prefetcht0 \\a(%rdx)\n"
".endm\n"
".macro U8y a,b\n"
"vmovups \\a(%r8),%ymm\\b\n"
".endm\n"
".macro Ubpy a,b\n"
"vmovups \\a(%rbp),%ymm\\b\n"
".endm\n"
".macro Uysi a,b\n"
"vmovups %ymm\\a,\\b(%rsi)\n"
".endm\n"
".p2align 12\n"
".skip 128,0x90\n"
"L1080:\n"
"test %ecx,%ecx;jle L1148;test %r8d,%r8d;setle %al;jle L1148;push %r15;push %r14;push %r13;push %r12;push %rbp;movslq %r8d,%rbp\n"
"push %rbx;mov %rsi,%rbx;mov %rdx,%rsi;mov %ecx,%edx;test %r9d,%r9d;jg L10c4;movslq %ecx,%rdx;mov %rsi,%rdi;imul %rbp,%rdx\n"
"lea 0(,%rdx,4),%rcx;rep stos %al,%es:(%rdi);jmp L113d\n"
"L10c4:\n"
"mov %r8d,%ecx;mov %rdi,%r15;lea 0(,%rbp,4),%r13;movslq %r9d,%r12;shl $0x2,%rcx;xor %r11d,%r11d;xor %r10d,%r10d;mov %rcx,-8(%rsp)\n"
"L10e4:\n"
"mov -8(%rsp),%rcx;mov %rsi,%rdi;xor %eax,%eax;lea (%r15,%r11,4),%r14;mov %r14,-16(%rsp);rep stos %al,%es:(%rdi);xor %edi,%edi\n"
"L10fb:\n"
"mov -16(%rsp),%rax;lea (%rbx,%rdi,4),%r14;vmovss (%rax,%rcx,4),%xmm0;xor %eax,%eax\n"
"L110b:\n"
"vmovss (%r14,%rax,4),%xmm1;vfmadd213ss (%rsi,%rax,4),%xmm0,%xmm1;vmovss %xmm1,(%rsi,%rax,4);inc %rax;cmp %eax,%r8d;jg L110b;inc %rcx\n"
"add %rbp,%rdi;cmp %ecx,%r9d;jg L10fb;inc %r10d;add %r13,%rsi;add %r12,%r11;cmp %r10d,%edx;jg L10e4\n"
"L113d:\n"
"pop %rbx;pop %rbp;pop %r12;pop %r13;pop %r14;pop %r15;ret\n"
"L1148:\n"
"ret\n"
".p2align 9\n"
".skip 128,0xcc\n"
/* The packing tile starts at byte 63488 in A and C and uses
 * row corrections at 5120 + 496. L2c00 does the same for unaligned C. */
/* The four B loads are still live after the first row FMA.
 * Keep one OR vector before each panel's 32 column corrections. */
".macro pairbits\n"
"vorps %ymm4,%ymm1,%ymm0;vorps %ymm5,%ymm3,%ymm2;vorps %ymm2,%ymm0,%ymm0\n"
"vorps -32(%rcx),%ymm0,%ymm0;vmovaps %ymm0,-32(%rcx)\n"
".endm\n"
"L1280:\n"
"push %r11;vpxor %xmm0,%xmm0,%xmm0;vmovaps %ymm0,-32(%rcx);mov %rsi,%r8;lea 8448(%r11),%rax;lea 63488(%rdx),%rsi;lea 4480(%r8),%rdx;mov %rdi,%r9;lea 5616(%r11),%rdi;sub %rax,%rdx\n"
"and $0x1c0,%edx;add %rdx,%rax;lea 63488(%r9),%rdx;Tdx 1536;Tdx 1024;Tdx -63488;Tdx -62976;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11\n"
"Bdiy 8,12;Lyy 12,13;vxorps %xmm6,%xmm6,%xmm6;Bdiy 12,14;Lyy 14,15;mov $0x4,%r10d;vxorps %xmm7,%xmm7,%xmm7\n"
/* r10d counts down from 4. In the last group the high B stream
 * can reach byte 27648 + 384 + 38464, so subtract 1024 then. */
"L1309:\n"
"cmp $2,%r10d;sbb %r11,%r11;and $-1024,%r11;mov $4,%r9d;jmp L1320\n"
".p2align 5\n"
".skip 40,0xcc\n"
"L1320:\n"
"U8y 32800,1;U8y 32768,0;Bdxy 768,2;Bdxy 1792,3;Myyy 0,3,14;Myyy 1,3,15;T8 512;Bdxy 1280,3;Myyy 1,2,11;Myyy 0,2,10;Bdxy 256,2\n"
"Lyax 0,-128;U8y 0,4;Myyy 1,2,9;Lyax 1,-96;Myyy 1,3,13;Myyy 0,2,8;U8y 4096,1;Lyax 4,0;Lyax 1,32;Bdxy 0,2;Nyyy 4,1,6;Ayyy 1,2,5\n"
"Myyy 0,3,12;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4128,3;U8y 32,5;T8 5120;Lyax 3,-64;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;pairbits\n"
"Bdxy 1568,0;Lyax 5,96;Bdxy 1536,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 5,0,0;Ayyy 3,2,4;Myyy 4,0,15;Bdxy 512,4;Bdxy 544,0\n"
"Ayyy 5,0,1;Ayyy 3,4,2;T8 33792;Myyy 2,1,11;U8y 4096,1;U8y 0,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1056,0;Bdxy 1024,4;Ayyy 1,4,1\n"
"Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 36896,1;U8y 36864,0;Lyax 0,192;prefetcht0 37888(%r8,%r11);Bdxy 288,2\n"
"Myyy 1,2,9;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 800,3;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,224;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13\n"
"Myyy 0,2,8;Bdxy 772,2;Bdxy 1796,3;U8y 33312,1;U8y 33280,0;Myyy 0,3,14;Myyy 1,3,15;T8 1024;Bdxy 1284,3;Myyy 0,2,10;Myyy 1,2,11\n"
"Bdxy 260,2;Lyax 0,384;Myyy 1,2,9;Lyax 1,416;U8y 512,4;Myyy 1,3,13;Myyy 0,2,8;U8y 4608,1;Lyax 4,512;Lyax 1,544;Nyyy 4,1,6;Bdxy 4,2\n"
"Ayyy 1,2,5;Myyy 0,3,12;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4640,3;U8y 544,5;T8 5632;Lyax 3,448;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0\n"
"Myyy 2,0,9;pairbits;Bdxy 1572,0;Lyax 5,608;Bdxy 1540,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 516,4\n"
"Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;Myyy 2,1,11;T8 34304;U8y 4608,1;U8y 512,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1028,4;Bdxy 1060,0\n"
"Ayyy 5,0,5;Ayyy 3,4,3;Myyy 3,5,13;Ayyy 1,4,3;Ayyy 2,0,0;Myyy 3,0,12;U8y 37408,1;U8y 37376,0;Lyax 0,704;prefetcht0 38400(%r8,%r11)\n"
"add $0x400,%r8;Bdxy 292,2;Myyy 1,2,9;Myyy 0,2,8;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;Lyax 1,736;Bdxy 804,3;Myyy 0,3,10;Myyy 1,3,11\n"
"Bdxy 1316,3;Myyy 1,3,13;Myyy 0,3,12;add $0x400,%rax;add $0x8,%rdx;dec %r9d;jne L1320;add $0x1000,%r8;add $0x20,%rdx;dec %r10d\n"
"jne L1309;sub $0x4000,%rax;Ayyy 6,10,10;vmovntps %ymm10,512(%rsi);sub $0x8000,%r8;sub $0x100,%rdx;Lycx 6,0;Lycx 7,32;Ayyy 6,8,8\n"
"Ayyy 7,9,10;Ayyy 7,11,11;Ayyy 7,13,13;Ayyy 6,12,12;vmovntps %ymm8,(%rsi);vmovntps %ymm10,32(%rsi);vmovntps %ymm11,544(%rsi)\n"
"Ayyy 6,14,14;vmovntps %ymm12,1024(%rsi);vmovntps %ymm13,1056(%rsi);Ayyy 7,15,10;vmovntps %ymm10,1568(%rsi);Bdiy 0,8;Lyy 8,9\n"
"vmovntps %ymm14,1536(%rsi);Bdiy 4,10;Bdiy 8,12;Lyy 10,11;Lyy 12,13;Bdiy 12,14;Lyy 14,15;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d\n"
"vxorps %xmm6,%xmm6,%xmm6\n"
"L17ea:\n"
"cmp $2,%r10d;sbb %r11,%r11;and $-1024,%r11;mov $4,%r9d;jmp L1800\n"
".p2align 5\n"
".skip 16,0xcc\n"
"L1800:\n"
"Bdxy 768,2;U8y 32864,1;Bdxy 1280,3;Myyy 1,3,13;U8y 32832,0;Myyy 0,3,12;T8 576;Bdxy 1792,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2\n"
"Myyy 1,2,9;Lyax 0,64;Lyax 1,-32;Myyy 0,2,8;Myyy 1,3,15;U8y 64,4;U8y 4160,1;Lyax 4,128;Lyax 1,352;Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5\n"
"Myyy 0,3,14;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4192,3;U8y 96,5;T8 5184;Lyax 5,320;Nyyy 5,3,7;Ayyy 5,0,0;Ayyy 3,2,2;Myyy 2,0,9;pairbits\n"
"Bdxy 1056,0;Lyax 3,160;Bdxy 1024,2;Ayyy 4,0,4;Ayyy 1,2,1;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,2;Myyy 4,2,13;Bdxy 512,4;Bdxy 544,0\n"
"Ayyy 5,0,1;Ayyy 3,4,2;T8 33856;Myyy 2,1,11;U8y 64,1;U8y 4160,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1568,0;Bdxy 1536,4;Ayyy 5,0,5\n"
"Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 36960,1;U8y 36928,4;Lyax 4,256;prefetcht0 37952(%r8,%r11);Bdxy 288,2\n"
"Myyy 1,2,9;Bdxy 1312,3;Myyy 4,3,12;Myyy 1,3,13;Bdxy 800,3;Myyy 4,2,8;Myyy 1,3,11;Myyy 4,3,10;Lyax 1,288;Bdxy 1824,3;Myyy 4,3,14\n"
"Myyy 1,3,15;Bdxy 772,2;Bdxy 1284,3;U8y 33376,1;U8y 33344,0;Myyy 0,3,12;Myyy 1,3,13;T8 1088;Bdxy 1796,3;Myyy 0,2,10;Myyy 1,2,11\n"
"Bdxy 260,5;Lyax 0,576;Myyy 1,5,9;U8y 576,4;Lyax 1,480;Myyy 1,3,15;Myyy 0,5,8;U8y 4672,1;Lyax 4,640;Lyax 1,864;Nyyy 4,1,6;Bdxy 4,2\n"
"Ayyy 1,2,5;Myyy 0,3,14;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4704,3;U8y 608,5;T8 5696;Lyax 5,832;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0\n"
"Myyy 2,0,9;pairbits;Bdxy 1060,0;Lyax 3,672;Bdxy 1028,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 516,4\n"
"Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 34368;Myyy 2,1,11;U8y 576,1;U8y 4672,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1572,0;Bdxy 1540,4\n"
"Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,1;Myyy 2,1,14;Myyy 3,5,15;U8y 37472,1;U8y 37440,0;Lyax 0,768;prefetcht0 38464(%r8,%r11)\n"
"Bdxy 292,2;Myyy 1,2,9;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,800;Bdxy 1828,3\n"
"Myyy 0,3,14;Myyy 1,3,15;add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d;jne L1800;add $0x1000,%r8;add $0x20,%rdx;dec %r10d\n"
"jne L17ea;sub $0x4000,%rax;mov %r13,%rdx;Lycx 6,64;Lycx 7,96;Ayyy 6,8,8;Ayyy 7,15,15;Ayyy 6,10,10;Ayyy 7,9,1;Ayyy 7,11,11\n"
"Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 6,12,12;vmovntps %ymm8,64(%rsi)\n"
"vmovntps %ymm1,96(%rsi);vmovntps %ymm11,608(%rsi);Tdx 1536;vmovntps %ymm12,1088(%rsi);vmovntps %ymm10,576(%rsi)\n"
"vmovntps %ymm14,1600(%rsi);Bdiy -496,7;vmovntps %ymm13,1120(%rsi);Bdiy -492,3;vmovntps %ymm15,1632(%rsi);mov $0x4,%r10d\n"
"sub $496,%rdi;sub $63488,%rsi;Lcxy 32,1;mov $0x3e,%r9d;Ayyy 1,7,9;Lcxy 0,0;Ayyy 0,3,12;Ayyy 1,3,13;Tdx 1024;Lcxy 64,1;Ayyy 1,3,14\n"
"Ayyy 1,7,10;Lcxy 96,2;Ayyy 2,7,11;Ayyy 0,7,8;Ayyy 2,3,15;pop %r11;jmp L1d90\n"
".org L1280+0xbdc,0xcc\n"
"L1d90:\n"
"Bdxy 256,0;Bdxy 768,1\n"
"L1da2:\n"
"Bdxy 32,2;Bdxy 0,3;Bdxy 544,4;Laxy -128,6;Laxy -32,5;Laxy -96,7;Myyy 6,0,8;Myyy 6,1,12;Myyy 7,0,9;Myyy 7,1,13;Myyy 5,1,15;Laxy 32,6\n"
"Laxy 64,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Laxy 0,7;Ayyy 7,4,1;Ayyy 7,2,5;Bdxy 512,7;Ayyy 6,3,0;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12\n"
"Laxy -64,0;Ayyy 0,3,1;Laxy 96,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 288,1;Myyy 0,6,13;Laxy 288,6;Bdxy 800,0;Laxy 256,5\n"
"Myyy 5,0,14;Myyy 5,1,10;Laxy 192,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 224,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 128,6\n"
"Laxy 352,1;Ayyy 6,4,5;Ayyy 6,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 320,6;Laxy 160,0;Ayyy 6,2,2;Ayyy 0,7,7;Ayyy 0,3,3;Bdxy 260,0\n"
"Myyy 1,5,14;Ayyy 6,4,4;Bdxy 772,1;Myyy 3,2,11;Myyy 7,4,15;Bdxy 36,2;Bdxy 4,3;Bdxy 548,4;Laxy 480,5;Laxy 384,6;Myyy 6,1,12\n"
"Myyy 5,1,15;Laxy 416,7;Myyy 7,1,13;Myyy 7,0,9;Myyy 6,0,8;Laxy 544,6;Laxy 576,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0\n"
"Laxy 512,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 516,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 448,0;Ayyy 0,3,1;Laxy 608,5;Ayyy 5,4,6;Ayyy 5,2,5\n"
"Myyy 1,5,9;Ayyy 0,7,5;Bdxy 292,1;Myyy 5,6,13;Laxy 768,5;Bdxy 804,0;Myyy 5,1,10;Myyy 5,0,14;Laxy 800,6;Laxy 704,5;Myyy 6,1,11\n"
"Myyy 6,0,15;Laxy 736,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 640,0;Laxy 864,1;Ayyy 1,3,6;Ayyy 0,4,5;Ayyy 0,2,0\n"
"Ayyy 1,7,1;Myyy 6,0,10;Laxy 832,6;Laxy 672,0;Ayyy 0,7,7;Ayyy 6,2,2;Myyy 1,5,14;Ayyy 0,3,5;Bdxy 264,0;Bdxy 776,1;Ayyy 6,4,4\n"
"Myyy 5,2,11;Myyy 7,4,15;Laxy 928,7;Bdxy 8,3;Bdxy 552,4;Laxy 992,5;Laxy 896,6;Bdxy 40,2;Myyy 6,0,8;Myyy 6,1,12;Myyy 5,1,15\n"
"Myyy 7,1,13;Myyy 7,0,9;Laxy 1056,6;Laxy 1088,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1024,1;Ayyy 1,2,5;Ayyy 1,4,1\n"
"Bdxy 520,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 960,0;Ayyy 0,3,1;Laxy 1120,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0\n"
"Bdxy 296,1;Myyy 0,6,13;Laxy 1280,6;Bdxy 808,0;Myyy 6,0,14;Myyy 6,1,10;Laxy 1312,6;Laxy 1216,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 1248,6\n"
"Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 1152,6;Laxy 1376,1;Ayyy 6,2,0;Ayyy 6,4,5;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10\n"
"Laxy 1344,6;Ayyy 6,2,2;Laxy 1184,0;Ayyy 0,3,3;Ayyy 0,7,7;Bdxy 268,0;Myyy 1,5,14;Bdxy 780,1;Ayyy 6,4,5;Myyy 3,2,11;Myyy 7,5,15\n"
"Bdxy 44,2;Bdxy 12,3;Bdxy 556,4;Laxy 1504,5;Laxy 1408,6;Laxy 1440,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9\n"
"Laxy 1568,6;Laxy 1600,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Laxy 1536,1;Ayyy 1,2,7;Ayyy 6,3,0;Myyy 0,7,8;Laxy 1472,0;Bdxy 524,7\n"
"Ayyy 1,4,1;Ayyy 6,7,6;Myyy 6,1,12;Ayyy 0,3,1;Laxy 1632,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 300,1;Myyy 0,6,13\n"
"Bdxy 812,0;Laxy 1792,6;Myyy 6,1,10;Myyy 6,0,14;Laxy 1728,5;Laxy 1824,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1760,6;Myyy 5,1,8;Myyy 6,1,9\n"
"Myyy 6,0,13;Myyy 5,0,12;Laxy 1664,0;Laxy 1888,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 1856,6;Laxy 1696,0\n"
"Ayyy 0,3,3;Ayyy 0,7,7;Myyy 1,5,14;Ayyy 6,4,5;Bdxy 784,1;Bdxy 272,0;Ayyy 6,2,2;Myyy 3,2,11;Bdxy 48,2;Bdxy 16,3;Myyy 7,5,15;Bdxy 560,4\n"
"Laxy 2016,5;Laxy 1920,6;Laxy 1952,7;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Myyy 5,0,11;Myyy 6,1,12;Laxy 2080,6;Laxy 2112,5\n"
"Myyy 5,0,10;Myyy 5,1,14;Ayyy 6,3,0;Laxy 2048,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 528,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 1984,0\n"
"Ayyy 0,3,1;Laxy 2144,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 304,1;Myyy 0,6,13;Bdxy 816,0;Laxy 2304,5;Myyy 5,1,10\n"
"Myyy 5,0,14;Laxy 2336,6;Laxy 2240,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 2272,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2176,1\n"
"Ayyy 1,4,5;Ayyy 1,2,0;Laxy 2400,1;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2368,6;Laxy 2208,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2\n"
"Bdxy 276,0;Myyy 1,5,14;Bdxy 788,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 52,2;Bdxy 20,3;Bdxy 564,4;Laxy 2528,5;Laxy 2432,6\n"
"Laxy 2464,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 7,1,13;Myyy 7,0,9;Laxy 2592,6;Laxy 2624,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Myyy 5,1,15\n"
"Ayyy 6,3,0;Laxy 2560,7;Ayyy 7,2,5;Ayyy 7,4,1;Bdxy 532,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 2496,0;Ayyy 0,3,1;Laxy 2656,5\n"
"Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 308,1;Myyy 0,6,13;Bdxy 820,0;Laxy 2816,6;Myyy 6,1,10;Myyy 6,0,14;Laxy 2752,5\n"
"Laxy 2848,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 2784,6;Myyy 6,0,13;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Laxy 2688,0;Laxy 2912,1;Ayyy 0,4,5\n"
"Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2880,6;Laxy 2720,0;Ayyy 0,7,7;Ayyy 6,2,2;Ayyy 0,3,3;Bdxy 280,0;Myyy 1,5,14\n"
"Bdxy 792,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 60,2;Bdxy 28,3;Bdxy 572,4;Laxy 3040,5;Laxy 2944,6;Laxy 2976,7;Myyy 6,1,12\n"
"Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3616,6;Laxy 3136,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3584,7\n"
"Ayyy 7,2,5;Ayyy 7,4,1;Bdxy 540,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3520,0;Ayyy 0,3,1;Laxy 3680,5;Ayyy 5,4,6;Ayyy 5,2,5\n"
"Myyy 1,5,9;Ayyy 0,7,0;Bdxy 312,1;Myyy 0,6,13;Laxy 3328,5;Bdxy 824,0;Myyy 5,0,14;Myyy 5,1,10;Laxy 3264,5;Laxy 3360,6;Myyy 6,0,15\n"
"Myyy 6,1,11;Laxy 3296,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3712,0;Laxy 3936,1;Ayyy 1,3,6;Ayyy 0,4,5;Ayyy 0,2,0\n"
"Ayyy 1,7,1;Myyy 6,0,10;Laxy 3904,6;Laxy 3744,0;Ayyy 0,3,3;Ayyy 0,7,7;Ayyy 6,2,2;Bdxy 284,0;Myyy 1,5,14;Bdxy 796,1;Ayyy 6,4,4\n"
"Myyy 3,2,11;Myyy 7,4,15;dec %r10d;je L2980;Bdxy 56,2;Bdxy 24,3;Bdxy 568,4;Laxy 3552,5;Laxy 3456,6;Laxy 3488,7;Myyy 6,1,12;Myyy 6,0,8\n"
"Myyy 7,0,9;Myyy 7,1,13;Myyy 5,0,11;Laxy 3104,6;Laxy 3648,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,1,15;Ayyy 6,3,0;Laxy 3072,1;Ayyy 1,2,5\n"
"Ayyy 1,4,1;Bdxy 536,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3008,0;Ayyy 0,3,1;Laxy 3168,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9\n"
"Ayyy 0,7,0;Bdxy 316,1;Myyy 0,6,13;Laxy 3840,5;Bdxy 828,0;Myyy 5,0,14;Myyy 5,1,10;Laxy 3776,5;Laxy 3872,6;Myyy 6,1,11;Myyy 6,0,15\n"
"Laxy 3808,6;Myyy 5,0,12;Myyy 6,1,9;Myyy 6,0,13;Myyy 5,1,8;Laxy 3200,6;Laxy 3424,1;Ayyy 6,4,5;Ayyy 6,2,0;Ayyy 1,3,6;Ayyy 1,7,1\n"
"Myyy 6,0,10;Laxy 3392,6;Laxy 3232,0;Ayyy 0,7,7;Ayyy 0,3,3;Myyy 1,5,14;Bdxy 832,1;Bdxy 320,0;add $0x40,%rdx;Ayyy 6,2,2;Ayyy 6,4,4\n"
"Myyy 3,2,11;Myyy 7,4,15;add $4096,%rax;jmp L1da2\n"
".p2align 6\n"
/* Here rdx is 192 bytes into the pair. Even on row 122
 * both hints are in bounds, at the starts of rows 127 and 126. */
"L2980:\n"
"Laxy 3104,2;Laxy 3552,5;Laxy 3648,4;Laxy 3488,3;Laxy 3456,6;Tdx 2368;Myyy 4,0,10;Myyy 5,1,15;Laxy 3072,7;Myyy 4,1,14;Myyy 5,0,11\n"
"Myyy 6,1,12;Myyy 3,1,13;Bdxy 568,4;Bdxy 56,5;Myyy 3,0,9;Laxy 3168,1;Bdxy 536,3;Myyy 6,0,8;Ayyy 2,3,0;Ayyy 7,4,6;Myyy 0,6,12\n"
"Bdxy 24,0;Ayyy 2,0,6;Ayyy 7,5,7;Myyy 6,7,8;Laxy 3008,7;Ayyy 1,5,2;Ayyy 7,0,6;Myyy 6,2,9;Ayyy 7,3,2;Ayyy 1,4,6;Bdxy 828,7;Laxy 3776,1\n"
"Myyy 1,7,12;Myyy 2,6,13;Laxy 3872,2;Bdxy 316,6;Myyy 2,7,15;Myyy 2,6,11;Laxy 3840,2;Myyy 1,6,8;Laxy 3808,1;vmovntps %ymm12,512(%rsi)\n"
"Myyy 1,6,9;Myyy 1,7,13;vmovntps %ymm13,544(%rsi);vmovntps %ymm8,(%rsi);Myyy 2,6,10;Myyy 2,7,14;Laxy 3200,1;Ayyy 1,5,6;Laxy 3424,2\n"
"Ayyy 2,0,13;Myyy 13,6,10;Laxy 3392,6;Ayyy 6,5,5;Laxy 3232,7;Ayyy 7,0,0;Myyy 0,5,11;vmovntps %ymm11,96(%rsi);Ediy 8,0\n"
"vmovntps %ymm10,64(%rsi);vmovntps %ymm9,32(%rsi);Ayyy 6,4,5;Ayyy 2,3,6;Tdx 1856;Lcxy 96,2;Ayyy 7,3,9;Ayyy 1,4,7\n"
"vmovshdup %ymm0,%ymm4;Myyy 9,5,15;Lcxy 0,1;vmovsldup %ymm0,%ymm3;Lcxy 32,5;Lcxy 64,0;Ayyy 1,4,12;Ayyy 5,3,9\n"
"vmovntps %ymm15,608(%rsi);Ayyy 1,3,8;Ayyy 5,4,13;Ayyy 2,4,15;Myyy 6,7,14;vmovntps %ymm14,576(%rsi);Ayyy 0,3,10;Ayyy 0,4,14\n"
"Ayyy 2,3,11;add $-12288,%rax;add $0x340,%rdx;add $0x8,%rdi;add $0x400,%rsi;mov $0x4,%r10d;dec %r9d;jne L1d90;vzeroupper;ret\n"
".p2align 9\n"
"L2c00:\n"
"push %r11;vpxor %xmm0,%xmm0,%xmm0;vmovaps %ymm0,-32(%rcx);mov %rsi,%r8;lea 8448(%r11),%rax;lea 63488(%rdx),%rsi;mov %rdi,%r9;lea 4480(%r8),%rdx;lea 5616(%r11),%rdi;sub %rax,%rdx\n"
"and $0x1c0,%edx;add %rdx,%rax;lea 63488(%r9),%rdx;Tdx 1024;Tdx 1536;prefetchw -63488(%rsi);prefetchw -63424(%rsi)\n"
"prefetchw -62976(%rsi);prefetchw -62912(%rsi);Tdx -63488;Tdx -62976;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13\n"
"Bdiy 12,14;Lyy 14,15;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d\n"
"L2ca5:\n"
"cmp $2,%r10d;sbb %r11,%r11;and $-1024,%r11;mov $4,%r9d;jmp L2cc0\n"
".p2align 5\n"
".skip 40,0xcc\n"
"L2cc0:\n"
"Bdxy 768,2;Bdxy 1792,3;U8y 32800,1;U8y 32768,0;Myyy 0,3,14;Myyy 1,3,15;T8 512;Bdxy 1280,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2\n"
"Lyax 0,-128;Myyy 1,2,9;U8y 0,4;Lyax 1,-96;Myyy 1,3,13;Myyy 0,2,8;U8y 4096,1;Lyax 4,0;Lyax 1,32;Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5\n"
"Myyy 0,3,12;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4128,3;U8y 32,5;T8 5120;Lyax 3,64;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;pairbits\n"
"Bdxy 1568,0;Lyax 5,96;Bdxy 1536,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 512,4;Bdxy 544,0\n"
"Ayyy 5,0,1;Ayyy 3,4,2;T8 33792;Myyy 2,1,11;U8y 4096,1;U8y 0,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1056,0;Bdxy 1024,4;Ayyy 5,0,5\n"
"Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 36896,1;U8y 36864,0;Lyax 0,192;prefetcht0 37888(%r8,%r11);Bdxy 288,2\n"
"Myyy 1,2,9;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 800,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,224;Bdxy 1312,3;Myyy 0,3,12\n"
"Myyy 1,3,13;Bdxy 772,2;Bdxy 1796,3;U8y 33312,1;U8y 33280,0;Myyy 0,3,14;Myyy 1,3,15;T8 1024;Bdxy 1284,3;Myyy 0,2,10;Myyy 1,2,11\n"
"Bdxy 260,2;Lyax 0,384;Myyy 1,2,9;U8y 512,4;Lyax 1,416;Myyy 1,3,13;Myyy 0,2,8;U8y 4608,1;Lyax 4,512;Lyax 1,544;Nyyy 4,1,6;Bdxy 4,2\n"
"Ayyy 1,2,5;Myyy 0,3,12;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4640,3;U8y 544,5;T8 5632;Lyax 3,576;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0\n"
"Myyy 2,0,9;pairbits;Bdxy 1572,0;Lyax 5,608;Bdxy 1540,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 516,4\n"
"Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 34304;Myyy 2,1,11;U8y 4608,1;U8y 512,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1060,0;Bdxy 1028,4\n"
"Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 37408,1;U8y 37376,0;Lyax 0,704;prefetcht0 38400(%r8,%r11)\n"
"Bdxy 292,2;Myyy 1,2,9;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,736;Bdxy 1316,3\n"
"Myyy 0,3,12;Myyy 1,3,13;add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d;jne L2cc0;add $0x1000,%r8;add $0x20,%rdx;dec %r10d\n"
"jne L2ca5;sub $0x4000,%rax;sub $0x8000,%r8;sub $0x100,%rdx;Lycx 6,0;Lycx 7,32;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11\n"
"Ayyy 6,12,12;Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 7,15,15;Uysi 8,0;Uysi 9,32;Uysi 10,512;Uysi 11,544;Uysi 12,1024;Uysi 13,1056\n"
"Uysi 14,1536;Uysi 15,1568;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;Bdiy 12,14;Lyy 14,15;vxorps %xmm6,%xmm6,%xmm6\n"
"vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d\n"
"L318a:\n"
"cmp $2,%r10d;sbb %r11,%r11;and $-1024,%r11;mov $4,%r9d;jmp L31a0\n"
".p2align 5\n"
".skip 16,0xcc\n"
"L31a0:\n"
"Bdxy 768,2;Bdxy 1280,3;U8y 32864,1;U8y 32832,0;Myyy 0,3,12;Myyy 1,3,13;T8 576;Bdxy 1792,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2\n"
"Lyax 0,-64;Myyy 1,2,9;U8y 64,4;Lyax 1,-32;Myyy 1,3,15;Myyy 0,2,8;U8y 4160,1;Lyax 4,256;Lyax 1,288;Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5\n"
"Myyy 0,3,14;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4192,3;U8y 96,5;T8 5184;Lyax 5,320;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;pairbits\n"
"Bdxy 1056,0;Lyax 3,352;Bdxy 1024,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 512,4;Bdxy 544,0\n"
"Ayyy 5,0,1;Ayyy 3,4,2;T8 33856;Myyy 2,1,11;U8y 64,1;U8y 4160,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1568,0;Bdxy 1536,4;Ayyy 5,0,5\n"
"Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 36960,1;U8y 36928,0;Lyax 0,128;prefetcht0 37952(%r8,%r11);Bdxy 288,2\n"
"Myyy 1,2,9;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 800,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,160;Bdxy 1824,3;Myyy 0,3,14\n"
"Myyy 1,3,15;Bdxy 772,2;Bdxy 1284,3;U8y 33376,1;U8y 33344,0;Myyy 0,3,12;Myyy 1,3,13;T8 1088;Bdxy 1796,3;Myyy 0,2,10;Myyy 1,2,11\n"
"Bdxy 260,2;Lyax 0,448;Myyy 1,2,9;U8y 576,4;Lyax 1,480;Myyy 1,3,15;Myyy 0,2,8;U8y 4672,1;Lyax 4,768;Lyax 1,800;Nyyy 4,1,6;Bdxy 4,2\n"
"Ayyy 1,2,5;Myyy 0,3,14;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4704,3;U8y 608,5;T8 5696;Lyax 5,832;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0\n"
"Myyy 2,0,9;pairbits;Bdxy 1060,0;Lyax 3,864;Bdxy 1028,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 516,4\n"
"Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 34368;Myyy 2,1,11;U8y 576,1;U8y 4672,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1572,0;Bdxy 1540,4\n"
"Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 37472,1;U8y 37440,0;Lyax 0,640;prefetcht0 38464(%r8,%r11)\n"
"Bdxy 292,2;Myyy 1,2,9;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,672;Bdxy 1828,3\n"
"Myyy 0,3,14;Myyy 1,3,15;add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d;jne L31a0;add $0x1000,%r8;add $0x20,%rdx;dec %r10d\n"
"jne L318a;sub $0x4000,%rax;mov %r13,%rdx;Lycx 6,64;Lycx 7,96;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11;Ayyy 6,12,12\n"
"Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 7,15,15;Uysi 8,64;Uysi 9,96;Uysi 10,576;Uysi 11,608\n"
"Uysi 12,1088;Uysi 13,1120;Uysi 14,1600;Uysi 15,1632;Bdiy -496,7;Bdiy -492,3;sub $496,%rdi;sub $63488,%rsi;mov $0x4,%r10d\n"
"mov $0x3e,%r9d;Lcxy 0,0;Lcxy 32,1;Ayyy 0,3,12;Ayyy 1,7,9;Ayyy 1,3,13;Tdx 1024;Tdx 1536;prefetchw 2048(%rsi);prefetchw 2112(%rsi)\n"
"prefetchw 2560(%rsi);prefetchw 2624(%rsi);Lcxy 64,1;Ayyy 1,7,10;Lcxy 96,2;Ayyy 2,7,11;Ayyy 1,3,14;Ayyy 2,3,15;Ayyy 0,7,8;pop %r11\n"
"jmp L3710\n"
".p2align 6\n"
".skip 16,0xcc\n"
"L3710:\n"
"Bdxy 256,0;Bdxy 768,1\n"
"L3722:\n"
"Bdxy 32,2;Bdxy 0,3;Bdxy 544,4;Laxy -32,5;Laxy -128,6;Laxy -96,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 32,6\n"
"Laxy -64,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 0,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 512,7;Ayyy 6,7,6;Myyy 0,5,8\n"
"Myyy 6,1,12;Laxy 64,0;Ayyy 0,3,1;Laxy 96,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 288,1;Myyy 0,6,13;Bdxy 800,0;Laxy 128,5\n"
"Myyy 5,1,10;Myyy 5,0,14;Laxy 192,5;Laxy 160,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 224,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13\n"
"Laxy 256,0;Laxy 288,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 320,6;Laxy 352,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2\n"
"Bdxy 260,0;Myyy 1,5,14;Bdxy 772,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 36,2;Bdxy 4,3;Bdxy 548,4;Laxy 480,5;Laxy 384,6;Laxy 416,7\n"
"Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 544,6;Laxy 448,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0\n"
"Laxy 512,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 516,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 576,0;Ayyy 0,3,1;Laxy 608,5;Ayyy 5,4,6;Ayyy 5,2,5\n"
"Myyy 1,5,9;Ayyy 0,7,0;Bdxy 292,1;Myyy 0,6,13;Bdxy 804,0;Laxy 640,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 704,5;Laxy 672,6;Myyy 6,1,11\n"
"Myyy 6,0,15;Laxy 736,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 768,0;Laxy 800,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6\n"
"Ayyy 1,7,1;Myyy 6,0,10;Laxy 832,6;Laxy 864,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 264,0;Myyy 1,5,14;Bdxy 776,1;Ayyy 6,4,4\n"
"Myyy 3,2,11;Myyy 7,4,15;Bdxy 40,2;Bdxy 8,3;Bdxy 552,4;Laxy 992,5;Laxy 896,6;Laxy 928,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15\n"
"Myyy 7,1,13;Myyy 7,0,9;Laxy 1056,6;Laxy 960,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1024,1;Ayyy 1,2,5;Ayyy 1,4,1\n"
"Bdxy 520,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 1088,0;Ayyy 0,3,1;Laxy 1120,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0\n"
"Bdxy 296,1;Myyy 0,6,13;Bdxy 808,0;Laxy 1152,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 1216,5;Laxy 1184,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1248,6\n"
"Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 1280,0;Laxy 1312,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10\n"
"Laxy 1344,6;Laxy 1376,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 268,0;Myyy 1,5,14;Bdxy 780,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15\n"
"Bdxy 44,2;Bdxy 12,3;Bdxy 556,4;Laxy 1504,5;Laxy 1408,6;Laxy 1440,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9\n"
"Laxy 1568,6;Laxy 1472,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1536,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 524,7;Ayyy 6,7,6\n"
"Myyy 0,5,8;Myyy 6,1,12;Laxy 1600,0;Ayyy 0,3,1;Laxy 1632,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 300,1;Myyy 0,6,13\n"
"Bdxy 812,0;Laxy 1664,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 1728,5;Laxy 1696,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1760,6;Myyy 5,0,12;Myyy 5,1,8\n"
"Myyy 6,1,9;Myyy 6,0,13;Laxy 1792,0;Laxy 1824,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 1856,6;Laxy 1888,0\n"
"Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 272,0;Myyy 1,5,14;Bdxy 784,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 48,2;Bdxy 16,3;Bdxy 560,4\n"
"Laxy 2016,5;Laxy 1920,6;Laxy 1952,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 2080,6;Laxy 1984,7;Myyy 7,0,10\n"
"Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 2048,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 528,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 2112,0\n"
"Ayyy 0,3,1;Laxy 2144,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 304,1;Myyy 0,6,13;Bdxy 816,0;Laxy 2176,5;Myyy 5,1,10\n"
"Myyy 5,0,14;Laxy 2240,5;Laxy 2208,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 2272,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2304,0\n"
"Laxy 2336,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2368,6;Laxy 2400,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2\n"
"Bdxy 276,0;Myyy 1,5,14;Bdxy 788,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 52,2;Bdxy 20,3;Bdxy 564,4;Laxy 2528,5;Laxy 2432,6\n"
"Laxy 2464,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 2592,6;Laxy 2496,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11\n"
"Ayyy 6,3,0;Laxy 2560,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 532,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 2624,0;Ayyy 0,3,1;Laxy 2656,5\n"
"Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 308,1;Myyy 0,6,13;Bdxy 820,0;Laxy 2688,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2752,5\n"
"Laxy 2720,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 2784,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2816,0;Laxy 2848,1;Ayyy 0,4,5\n"
"Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2880,6;Laxy 2912,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 280,0;Myyy 1,5,14\n"
"Bdxy 792,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 56,2;Bdxy 24,3;Bdxy 568,4;Laxy 3040,5;Laxy 2944,6;Laxy 2976,7;Myyy 6,1,12\n"
"Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3104,6;Laxy 3008,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3072,1\n"
"Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 536,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3136,0;Ayyy 0,3,1;Laxy 3168,5;Ayyy 5,4,6;Ayyy 5,2,5\n"
"Myyy 1,5,9;Ayyy 0,7,0;Bdxy 312,1;Myyy 0,6,13;Bdxy 824,0;Laxy 3200,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 3264,5;Laxy 3232,6;Myyy 6,1,11\n"
"Myyy 6,0,15;Laxy 3296,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3328,0;Laxy 3360,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6\n"
"Ayyy 1,7,1;Myyy 6,0,10;Laxy 3392,6;Laxy 3424,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 284,0;Myyy 1,5,14;Bdxy 796,1;Ayyy 6,4,4\n"
"Myyy 3,2,11;Myyy 7,4,15;dec %r10d;je L4300;Bdxy 60,2;Bdxy 28,3;Bdxy 572,4;Laxy 3552,5;Laxy 3456,6;Laxy 3488,7;Myyy 6,1,12;Myyy 6,0,8\n"
"Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3616,6;Laxy 3520,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3584,1;Ayyy 1,2,5\n"
"Ayyy 1,4,1;Bdxy 540,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3648,0;Ayyy 0,3,1;Laxy 3680,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9\n"
"Ayyy 0,7,0;Bdxy 316,1;Myyy 0,6,13;Bdxy 828,0;Laxy 3712,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 3776,5;Laxy 3744,6;Myyy 6,1,11;Myyy 6,0,15\n"
"Laxy 3808,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3840,0;Laxy 3872,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1\n"
"Myyy 6,0,10;Laxy 3904,6;Laxy 3936,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 320,0;Myyy 1,5,14;Bdxy 832,1;Ayyy 6,4,4;Myyy 3,2,11\n"
"Myyy 7,4,15;add $0x40,%rdx;add $4096,%rax;jmp L3722\n"
".p2align 6\n"
"L4300:\n"
"Laxy 3616,2;Laxy 3488,3;Laxy 3520,4;Laxy 3552,5;Laxy 3456,6;Tdx 2368;prefetchw 2048(%rsi);prefetchw 2112(%rsi);prefetchw 2560(%rsi)\n"
"prefetchw 2624(%rsi);Myyy 4,0,10;Myyy 5,1,15;Laxy 3584,7;Myyy 4,1,14;Myyy 5,0,11;Myyy 6,1,12;Myyy 3,1,13;Bdxy 572,4;Bdxy 60,5\n"
"Myyy 3,0,9;Laxy 3680,1;Bdxy 540,3;Myyy 6,0,8;Ayyy 2,3,0;Ayyy 7,4,6;Myyy 0,6,12;Bdxy 28,0;Ayyy 2,0,6;Ayyy 7,5,2;Myyy 6,2,8\n"
"Laxy 3648,7;Ayyy 1,5,2;Ayyy 7,0,6;Myyy 6,2,9;Ayyy 7,3,2;Ayyy 1,4,6;Bdxy 828,7;Laxy 3776,1;Myyy 1,7,12;Myyy 2,6,13;Laxy 3744,2\n"
"Bdxy 316,6;Myyy 2,7,15;Myyy 2,6,11;Laxy 3712,2;Myyy 1,6,8;Laxy 3808,1;Uysi 12,512;Myyy 1,6,9;Myyy 1,7,13;Uysi 13,544;Uysi 8,0\n"
"Myyy 2,6,10;Myyy 2,7,14;Laxy 3840,1;Ayyy 1,5,6;Laxy 3872,2;Ayyy 2,0,7;Myyy 7,6,10;Laxy 3904,6;Laxy 3936,7;Ayyy 6,5,5;Ayyy 7,0,0\n"
"Myyy 0,5,11;Ediy 8,0;Uysi 10,64;Uysi 11,96;Uysi 9,32;Ayyy 6,4,5;Ayyy 2,3,6;Tdx 1856;Lcxy 96,2;Ayyy 7,3,3;Ayyy 1,4,7;Myyy 3,5,15\n"
"Lcxy 0,1;vmovshdup %ymm0,%ymm4;vmovsldup %ymm0,%ymm3;Lcxy 32,5;Lcxy 64,0;Ayyy 1,4,12;Ayyy 5,3,9;Uysi 15,608;Ayyy 1,3,8;Ayyy 5,4,13\n"
"Ayyy 2,4,15;Myyy 6,7,14;Uysi 14,576;Ayyy 0,3,10;Ayyy 0,4,14;Ayyy 2,3,11;add $-12288,%rax;add $0x340,%rdx;add $0x8,%rdi\n"
"add $0x400,%rsi;mov $0x4,%r10d;dec %r9d;jne L3710;vzeroupper;ret\n"
".p2align 6\n"
".globl challenge_gemm\n"
".type challenge_gemm,@function\n"
"challenge_gemm:\n"
"cmp $0x80,%ecx;jne L4bad;cmp $0x80,%r8d;jne L4bad;cmp $0x80,%r9d;jne L4bad;push %rbx;push %rbp;push %r13;mov %rdx,%rbp;mov %rsi,%rbx\n"
"mov %rdi,%r13;xor %edx,%edx;rorx $0xf,%rdi,%rax;rorx $0x5,%eax,%ecx;lea 1(%rax),%r8d;xor %eax,%ecx;add $0x2,%eax;bts %ecx,%edx\n"
"rorx $0x5,%r8d,%r9d;rorx $0x5,%eax,%ecx;xor %r8d,%r9d;xor %eax,%ecx;bts %r9d,%edx;bts %ecx,%edx;rorx $0xf,%rsi,%rax\n"
"rorx $0x5,%eax,%ecx;lea 1(%rax),%r8d;xor %eax,%ecx;add $0x2,%eax;bts %ecx,%edx;rorx $0x5,%r8d,%r9d;rorx $0x5,%eax,%ecx;xor %r8d,%r9d\n"
"xor %eax,%ecx;bts %r9d,%edx;bts %ecx,%edx;rorx $0xf,%rbp,%rax;rorx $0x5,%eax,%ecx;lea 1(%rax),%r8d;xor %eax,%ecx;add $0x2,%eax\n"
"bts %ecx,%edx;rorx $0x5,%r8d,%r9d;rorx $0x5,%eax,%ecx;xor %r8d,%r9d;xor %eax,%ecx;bts %r9d,%edx;bts %ecx,%edx;rorx $0x10,%edx,%eax\n"
"or %edx,%eax;not %eax;tzcnt %eax,%ecx;lea D_bss+528383(%rip),%rax;and $0xfffffffffff80000,%rax;rorx $0x14,%rax,%rdx;mov %ebp,%r11d\n"
"xor %edx,%ecx;and $0x40,%r11d;and $0xf,%ecx;add %rax,%r11;shl $0xf,%ecx;add %rcx,%r11;lea 5616(%r11),%rcx;lea 63488(%r13),%rax\n"
"lea 4096(%r13),%rdi;vpxor %xmm8,%xmm8,%xmm8;jmp L4720\n"
".p2align 5\n"
".macro rows128\n"
".irp k,0,64,128,192\n"
".irp i,0,1,2,3\n"
".if \\k<128;vmovups 512*\\i+\\k(%rax),%ymm4\n"
".if \\k==0;vmulps 512*\\i+\\k+32(%rax),%ymm4,%ymm\\i\n"
".else;vfnmsub231ps 512*\\i+\\k+32(%rax),%ymm4,%ymm\\i;.endif\n"
"vorps %ymm\\i,%ymm8,%ymm8\n"
".else;vmovups 512*\\i+\\k(%rax),%ymm4;vmovups 512*\\i+\\k+32(%rax),%ymm5\n"
"vorps %ymm4,%ymm5,%ymm6;vfnmadd231ps %ymm4,%ymm5,%ymm\\i;vorps %ymm6,%ymm8,%ymm8;.endif\n"
".endr;.endr\n"
"vunpcklps %ymm1,%ymm0,%ymm4;vunpckhps %ymm1,%ymm0,%ymm0;Ayyy 0,4,4;vunpcklps %ymm3,%ymm2,%ymm5\n"
"vunpckhps %ymm3,%ymm2,%ymm2;Ayyy 2,5,5;vshufps $0x44,%ymm5,%ymm4,%ymm6;vshufps $0xee,%ymm5,%ymm4,%ymm4;Ayyy 4,6,6\n"
"vextractf128 $1,%ymm6,%xmm7;Axxx 7,6,6;vmovaps %xmm6,(%rcx);sub $2048,%rax;sub $16,%rcx\n"
".endm\n"
"L4720:\n"
"prefetcht0 -4096(%rax);prefetcht0 -3904(%rax);prefetcht0 -3584(%rax);prefetcht0 -3392(%rax);prefetcht0 -3072(%rax)\n"
"prefetcht0 -2880(%rax);prefetcht0 -2560(%rax);prefetcht0 -2368(%rax)\n"
"rows128;cmp %rdi,%rax;ja L4720;jmp L48a0\n"
".p2align 5\n"
"L48a0:\n"
"rows128;cmp %r13,%rax;jae L48a0\n"
"vmovaps %ymm8,2080(%r11);vzeroupper;test $0x3f,%bpl;jne L4a80;lea 2560(%r11),%rcx;lea 0(%rbp),%rdx;lea 0(%rbx),%rsi;mov %r13,%rdi;call L1280\n"
"lea 2752(%r11),%rcx;lea 128(%rbp),%rdx;lea 128(%rbx),%rsi;mov %r13,%rdi;call L1280;lea 2944(%r11),%rcx;lea 256(%rbp),%rdx\n"
"lea 256(%rbx),%rsi;mov %r13,%rdi;call L1280;lea 3136(%r11),%rcx;lea 384(%rbp),%rdx;lea 384(%rbx),%rsi;mov %r13,%rdi;call L1280\n"
"L4z1:\n"
/* Invalid or overflow on the direct terms also requires a scan.
 * Adding two exponent units sets bit 30 for a witness >= 1/2. */
"sfence;vstmxcsr -4(%rsp);vmovaps 2080(%r11),%ymm0;vmovaps 2720(%r11),%ymm1\n"
"vorps 2528(%r11),%ymm0,%ymm0\n"
"vorps 2912(%r11),%ymm0,%ymm0\n"
"vorps 3104(%r11),%ymm0,%ymm0;vorps %ymm1,%ymm0,%ymm0\n"
"vpbroadcastd guard128(%rip),%ymm6;vpbroadcastd guard128+4(%rip),%ymm7\n"
"vpaddd (%r13),%ymm6,%ymm2;vpaddd 32(%r13),%ymm6,%ymm3;vpaddd (%rbx),%ymm6,%ymm4;vpaddd 32(%rbx),%ymm6,%ymm5\n"
"vpor %ymm3,%ymm2,%ymm2;vpor %ymm5,%ymm4,%ymm4;vptest %ymm7,%ymm0;jnz L4z2\n"
"vptest %ymm7,%ymm2;jz L4z2;vptest %ymm7,%ymm4;jz L4z2;testb $9,-4(%rsp);jnz L4z2\n"
"vzeroupper;pop %r13;pop %rbp;pop %rbx;ret\n"
"L4z2:\n"
"vzeroupper;mov %r13,%rdi;mov %rbx,%rsi;mov %rbp,%rdx;pop %r13;pop %rbp;pop %rbx;jmp recompute\n"
"L4bad:\n"
"jmp L1080\n"
"L4a80:\n"
"lea 2560(%r11),%rcx;lea 0(%rbp),%rdx;lea 0(%rbx),%rsi;mov %r13,%rdi;call L2c00;lea 2752(%r11),%rcx;lea 128(%rbp),%rdx\n"
"lea 128(%rbx),%rsi;mov %r13,%rdi;call L2c00;lea 2944(%r11),%rcx;lea 256(%rbp),%rdx;lea 256(%rbx),%rsi;mov %r13,%rdi;call L2c00\n"
"lea 3136(%r11),%rcx;lea 384(%rbp),%rdx;lea 384(%rbx),%rsi;mov %r13,%rdi;call L2c00;jmp L4z1\n"
".section .rodata;.p2align 3;guard128:.long 0x01000000,0x40000000;.bss\n"
".p2align 12\n"
"D_bss:\n"
".zero 1052672\n"
".text\n"
);

/* Scaled but balanced matrices can keep the FP32 result. */
static float peak(const float*p,int n,int d){
    float m=0;
    for(int i=0;i<n;i+=d)m=__builtin_fmaxf(m,__builtin_fabsf(p[i]));
    return m;
}
__attribute__((noinline, used))
static void recompute(const float *A, const float *B, float *C) {
    float x=peak(A,16384,1), y=peak(B,16384,1);
    if(x>=0x1p-44f && y>=0x1p-44f && x<0x1p55f && y<0x1p55f &&
       x<=4.125f*y && y<=4.125f*x) {
        /* Large values at disjoint depths can give tiny direct products. */
        float z=__builtin_fmaxf(x,y);
        for(int k=0;k<128;k++)
            if(z*z<=4.125f*peak(A+k,16384,128)*peak(B+k*128,128,1)) return;
    }
    for (int i = 0; i < 128; ++i) {
        double row[128] = {0};
        for (int k = 0; k < 128; ++k)
            for (int j = 0; j < 128; ++j)
                row[j] += (double)A[128*i+k] * B[128*k+j];
        for (int j = 0; j < 128; ++j) C[128*i+j] = (float)row[j];
    }
}
