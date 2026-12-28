/* Copyright (c) 2026 SohaibAli9. MIT.
 * Adapt Lexovian #29562 (from kamenlevi #29495) to the row and column guard
 * of kamenlevi #33931. Keep #33931's tile for cached C and the rotated tail.
 * For C at +32 bytes, shift three full panels by eight columns. In .text.rot,
 * wrap the last vector to columns 0..7, hold each odd row's final vector
 * until its neighbor is ready, and cache the two half-lines at the ends.
 * Hint B 32 bytes later, A five rows ahead in the full panels, and writable
 * C two rows ahead on the cached path. Based on SohaibAli9 Wave 3.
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
".globl kl_fast\n"
".type kl_fast,@function\n"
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
"L1080:;test %ecx,%ecx\n"
".byte 0x0f,142\n"
".long L1148-.-4\n"
"test %r8d,%r8d;setle %al\n"
".byte 0x0f,142\n"
".long L1148-.-4\n"
"push %r15;push %r14;push %r13;push %r12;push %rbp;movslq %r8d,%rbp;push %rbx;mov %rsi,%rbx;mov %rdx,%rsi;mov %ecx,%edx;test %r9d,%r9d;jg L10c4;movslq %ecx,%rdx;mov %rsi,%rdi;imul %rbp,%rdx\n"
"lea 0(,%rdx,4),%rcx;rep stos %al,%es:(%rdi);jmp L113d\n"
"L10c4:;mov %r8d,%ecx;mov %rdi,%r15;lea 0(,%rbp,4),%r13;movslq %r9d,%r12;shl $0x2,%rcx;xor %r11d,%r11d;xor %r10d,%r10d;mov %rcx,-8(%rsp)\n"
"L10e4:;mov -8(%rsp),%rcx;mov %rsi,%rdi;xor %eax,%eax;lea (%r15,%r11,4),%r14;mov %r14,-16(%rsp);rep stos %al,%es:(%rdi);xor %edi,%edi\n"
"L10fb:;mov -16(%rsp),%rax;lea (%rbx,%rdi,4),%r14;vmovss (%rax,%rcx,4),%xmm0;xor %eax,%eax\n"
"L110b:;vmovss (%r14,%rax,4),%xmm1;vfmadd213ss (%rsi,%rax,4),%xmm0,%xmm1;vmovss %xmm1,(%rsi,%rax,4);inc %rax;cmp %eax,%r8d;jg L110b;inc %rcx;add %rbp,%rdi;cmp %ecx,%r9d;jg L10fb;inc %r10d\n"
"add %r13,%rsi;add %r12,%r11;cmp %r10d,%edx;jg L10e4\n"
"L113d:;pop %rbx;pop %rbp;pop %r12;pop %r13;pop %r14;pop %r15;ret\n"
"L1148:;ret\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
"L1180:;pop %rax;pop %rbx;mov %r10,%rdx;pop %rbp;pop %r12;pop %r13;pop %r14;pop %r15\n"
".byte 0xe9\n"
".long L1080-.-4\n"
".byte 102,46,15,31,132,0,0,0,0,0\n"
".byte 15,31,0\n"
".skip 224,0x90\n"
".macro panel tag,wrap,edge,full=vmovntps,cached=0\n"
"\\tag\\()1280:;mov %rsi,%r8;lea 8448(%rcx),%rax;mov %rdx,%rsi;lea 4480(%r8),%rdx;mov %rdi,%r9;lea 5120(%rcx),%rdi;add $0x740,%rcx;sub %rax,%rdx;and $0x1c0,%edx;add %rdx,%rax;mov %r9,%rdx\n"
"Tdx 1536;Tdx 1024;Tdx 2048;Tdx 2560;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;vxorps %xmm6,%xmm6,%xmm6;Bdiy 12,14;Lyy 14,15;mov $0x4,%r10d;vxorps %xmm7,%xmm7,%xmm7\n"
"\\tag\\()1309:\n"
".byte 102,15,31,68,0,0\n"
"mov $0x4,%r9d\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
"\\tag\\()1320:;U8y 32800,1;U8y 32768,0;Bdxy 768,2;Bdxy 1792,3;Myyy 0,3,14;Myyy 1,3,15;T8 544;Bdxy 1280,3;Myyy 1,2,11;Myyy 0,2,10;Bdxy 256,2;Lyax 0,-128;U8y 0,4;Myyy 1,2,9;Lyax 1,-96;Myyy 1,3,13\n"
"Myyy 0,2,8;U8y 4096,1;Lyax 4,0;Lyax 1,32;Bdxy 0,2;Nyyy 4,1,6;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4128,3;U8y 32,5;T8 5152;Lyax 3,-64;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0\n"
"Myyy 2,0,9;Bdxy 1568,0;Lyax 5,96;Bdxy 1536,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 5,0,0;Ayyy 3,2,4;Myyy 4,0,15;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33824;Myyy 2,1,11;U8y 4096,1\n"
"U8y 0,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1056,0;Bdxy 1024,4;Ayyy 1,4,1;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 36896,1;U8y 36864,0;Lyax 0,192;T8 37920;Bdxy 288,2\n"
"Myyy 1,2,9;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 800,3;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,224;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Myyy 0,2,8;Bdxy 772,2;Bdxy 1796,3;U8y 33312,1;U8y 33280,0\n"
"Myyy 0,3,14;Myyy 1,3,15;T8 1056;Bdxy 1284,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 260,2;Lyax 0,384;Myyy 1,2,9;Lyax 1,416;U8y 512,4;Myyy 1,3,13;Myyy 0,2,8;U8y 4608,1;Lyax 4,512;Lyax 1,544;Nyyy 4,1,6\n"
"Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4640,3;U8y 544,5;T8 5664;Lyax 3,448;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1572,0;Lyax 5,608;Bdxy 1540,2\n"
"Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 516,4;Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;Myyy 2,1,11;T8 34336;U8y 4608,1;U8y 512,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10\n"
"Bdxy 1028,4;Bdxy 1060,0;Ayyy 5,0,5;Ayyy 3,4,3;Myyy 3,5,13;Ayyy 1,4,3;Ayyy 2,0,0;Myyy 3,0,12;U8y 37408,1;U8y 37376,0;Lyax 0,704;T8 38432;add $0x400,%r8;Bdxy 292,2;Myyy 1,2,9;Myyy 0,2,8\n"
"Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;Lyax 1,736;Bdxy 804,3;Myyy 0,3,10;Myyy 1,3,11;Bdxy 1316,3;Myyy 1,3,13;Myyy 0,3,12;add $0x400,%rax;add $0x8,%rdx;dec %r9d\n"
".byte 0x0f,133\n"
".long \\tag\\()1320-.-4\n"
"add $0x1000,%r8;add $0x20,%rdx;dec %r10d\n"
".byte 0x0f,133\n"
".long \\tag\\()1309-.-4\n"
"sub $0x4000,%rax;Ayyy 6,10,10;\\full %ymm10,512(%rsi);sub $0x8000,%r8;sub $0x100,%rdx;Lycx 6,0;Lycx 7,32;Ayyy 6,8,8;Ayyy 7,9,10;Ayyy 7,11,11;Ayyy 7,13,13;Ayyy 6,12,12;\\full %ymm8,(%rsi)\n"
"\\full %ymm10,32(%rsi);\\full %ymm11,544(%rsi);Ayyy 6,14,14;\\full %ymm12,1024(%rsi);\\full %ymm13,1056(%rsi);Ayyy 7,15,10;\\full %ymm10,1568(%rsi);Bdiy 0,8;Lyy 8,9;\\full %ymm14,1536(%rsi)\n"
"Bdiy 4,10;Bdiy 8,12;Lyy 10,11;Lyy 12,13;Bdiy 12,14;Lyy 14,15;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;vxorps %xmm6,%xmm6,%xmm6\n"
"\\tag\\()17ea:\n"
".byte 15,31,68,0,0\n"
"mov $0x4,%r9d\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
"\\tag\\()1800:;Bdxy 768,2;U8y 32864+\\wrap,1;Bdxy 1280,3;Myyy 1,3,13;U8y 32832,0;Myyy 0,3,12;T8 608;Bdxy 1792,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2;Myyy 1,2,9;Lyax 0,64;Lyax 1,-32;Myyy 0,2,8\n"
"Myyy 1,3,15;U8y 64,4;U8y 4160,1;Lyax 4,128;Lyax 1,352;Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4192+\\wrap,3;U8y 96+\\wrap,5;T8 5216;Lyax 5,320;Nyyy 5,3,7\n"
"Ayyy 5,0,0;Ayyy 3,2,2;Myyy 2,0,9;Bdxy 1056,0;Lyax 3,160;Bdxy 1024,2;Ayyy 4,0,4;Ayyy 1,2,1;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,2;Myyy 4,2,13;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33888\n"
"Myyy 2,1,11;U8y 64,1;U8y 4160,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1568,0;Bdxy 1536,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 36960+\\wrap,1;U8y 36928,4\n"
"Lyax 4,256;T8 37984;Bdxy 288,2;Myyy 1,2,9;Bdxy 1312,3;Myyy 4,3,12;Myyy 1,3,13;Bdxy 800,3;Myyy 4,2,8;Myyy 1,3,11;Myyy 4,3,10;Lyax 1,288;Bdxy 1824,3;Myyy 4,3,14;Myyy 1,3,15;Bdxy 772,2\n"
"Bdxy 1284,3;U8y 33376+\\wrap,1;U8y 33344,0;Myyy 0,3,12;Myyy 1,3,13;T8 1120;Bdxy 1796,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 260,5;Lyax 0,576;Myyy 1,5,9;U8y 576,4;Lyax 1,480;Myyy 1,3,15;Myyy 0,5,8\n"
"U8y 4672,1;Lyax 4,640;Lyax 1,864;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4704+\\wrap,3;U8y 608+\\wrap,5;T8 5728;Lyax 5,832;Nyyy 5,3,7;Ayyy 3,2,2\n"
"Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1060,0;Lyax 3,672;Bdxy 1028,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 516,4;Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 34400;Myyy 2,1,11\n"
"U8y 576,1;U8y 4672,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1572,0;Bdxy 1540,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,1;Myyy 2,1,14;Myyy 3,5,15;U8y 37472+\\wrap,1;U8y 37440,0;Lyax 0,768\n"
"T8 38496;Bdxy 292,2;Myyy 1,2,9;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,800;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;add $0x400,%r8;add $0x400,%rax\n"
"add $0x8,%rdx;dec %r9d\n"
".byte 0x0f,133\n"
".long \\tag\\()1800-.-4\n"
"add $0x1000,%r8;add $0x20,%rdx;dec %r10d\n"
".byte 0x0f,133\n"
".long \\tag\\()17ea-.-4\n"
"sub $0x4000,%rax;add $0x700,%rdx;Lycx 6,64;Lycx 7,96;Ayyy 6,8,8;Ayyy 7,15,15;Ayyy 6,10,10;Ayyy 7,9,1;Ayyy 7,11,11;Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 6,12,12;vmovaps %ymm8,320(%rcx);vmovaps %ymm14,288(%rcx)\n"
"\\edge %ymm8,64(%rsi)\n"
".if \\wrap\n"
"vmovaps %ymm1,-416(%rsi)\n"
".else\n"
"\\edge %ymm1,96+\\wrap(%rsi)\n"
".endif\n"
"\\edge %ymm11,608+\\wrap(%rsi);Tdx 1536;\\edge %ymm12,1088(%rsi);\\edge %ymm10,576(%rsi)\n"
".if \\wrap\n"
"vmovaps %ymm14,128(%rcx)\n"
".else\n"
"\\edge %ymm14,1600(%rsi)\n"
".endif\n"
"Bdiy 16,7;\\edge %ymm13,1120+\\wrap(%rsi);Bdiy 20,3;\\edge %ymm15,1632+\\wrap(%rsi);mov $0x4,%r10d;add $0x10,%rdi;add $0x800,%rsi;Lcxy 32,1;mov $0x3e,%r9d;Ayyy 1,7,9;Lcxy 0,0;Ayyy 0,3,12\n"
"Ayyy 1,3,13;Tdx 1024;Lcxy 64,1;Ayyy 1,3,14;Ayyy 1,7,10;Lcxy 96,2;Ayyy 2,7,11;Ayyy 0,7,8;Ayyy 2,3,15\n"
".byte 0xe9\n"
".long \\tag\\()1d90-.-4\n"
".byte 235,122\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 144\n"
"\\tag\\()1d80:\n"
"\\tag\\()1d90:;Bdxy 256,0;Bdxy 768,1\n"
"\\tag\\()1da2:;Bdxy 32,2;Bdxy 0,3;Bdxy 544,4;Laxy -128,6;Laxy -32,5;Laxy -96,7;Myyy 6,0,8;Myyy 6,1,12;Myyy 7,0,9;Myyy 7,1,13;Myyy 5,1,15;Laxy 32,6;Laxy 64,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11\n"
"Laxy 0,7;Ayyy 7,4,1;Ayyy 7,2,5;Bdxy 512,7;Ayyy 6,3,0;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy -64,0;Ayyy 0,3,1;Laxy 96,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 288,1;Myyy 0,6,13\n"
"Laxy 288,6;Bdxy 800,0;Laxy 256,5;Myyy 5,0,14;Myyy 5,1,10;Laxy 192,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 224,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 128,6;Laxy 352,1;Ayyy 6,4,5\n"
"Ayyy 6,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 320,6;Laxy 160,0;Ayyy 6,2,2;Ayyy 0,7,7;Ayyy 0,3,3;Bdxy 260,0;Myyy 1,5,14;Ayyy 6,4,4;Bdxy 772,1;Myyy 3,2,11;Myyy 7,4,15;Bdxy 36,2;Bdxy 4,3\n"
"Bdxy 548,4;Laxy 480,5;Laxy 384,6;Myyy 6,1,12;Myyy 5,1,15;Laxy 416,7;Myyy 7,1,13;Myyy 7,0,9;Myyy 6,0,8;Laxy 544,6;Laxy 576,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 512,1\n"
"Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 516,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 448,0;Ayyy 0,3,1;Laxy 608,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,5;Bdxy 292,1;Myyy 5,6,13;Laxy 768,5;Bdxy 804,0\n"
"Myyy 5,1,10;Myyy 5,0,14;Laxy 800,6;Laxy 704,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 736,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 640,0;Laxy 864,1;Ayyy 1,3,6;Ayyy 0,4,5;Ayyy 0,2,0\n"
"Ayyy 1,7,1;Myyy 6,0,10;Laxy 832,6;Laxy 672,0;Ayyy 0,7,7;Ayyy 6,2,2;Myyy 1,5,14;Ayyy 0,3,5;Bdxy 264,0;Bdxy 776,1;Ayyy 6,4,4;Myyy 5,2,11;Myyy 7,4,15;Laxy 928,7;Bdxy 8,3;Bdxy 552,4;Laxy 992,5\n"
"Laxy 896,6;Bdxy 40,2;Myyy 6,0,8;Myyy 6,1,12;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1056,6;Laxy 1088,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1024,1;Ayyy 1,2,5;Ayyy 1,4,1\n"
"Bdxy 520,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 960,0;Ayyy 0,3,1;Laxy 1120,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 296,1;Myyy 0,6,13;Laxy 1280,6;Bdxy 808,0;Myyy 6,0,14;Myyy 6,1,10\n"
"Laxy 1312,6;Laxy 1216,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 1248,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 1152,6;Laxy 1376,1;Ayyy 6,2,0;Ayyy 6,4,5;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10\n"
"Laxy 1344,6;Ayyy 6,2,2;Laxy 1184,0;Ayyy 0,3,3;Ayyy 0,7,7;Bdxy 268,0;Myyy 1,5,14;Bdxy 780,1;Ayyy 6,4,5;Myyy 3,2,11;Myyy 7,5,15;Bdxy 44,2;Bdxy 12,3;Bdxy 556,4;Laxy 1504,5;Laxy 1408,6;Laxy 1440,7\n"
"Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1568,6;Laxy 1600,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Laxy 1536,1;Ayyy 1,2,7;Ayyy 6,3,0;Myyy 0,7,8;Laxy 1472,0;Bdxy 524,7\n"
"Ayyy 1,4,1;Ayyy 6,7,6;Myyy 6,1,12;Ayyy 0,3,1;Laxy 1632,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 300,1;Myyy 0,6,13;Bdxy 812,0;Laxy 1792,6;Myyy 6,1,10;Myyy 6,0,14;Laxy 1728,5\n"
"Laxy 1824,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1760,6;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Myyy 5,0,12;Laxy 1664,0;Laxy 1888,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 1856,6\n"
"Laxy 1696,0;Ayyy 0,3,3;Ayyy 0,7,7;Myyy 1,5,14;Ayyy 6,4,5;Bdxy 784,1;Bdxy 272,0;Ayyy 6,2,2;Myyy 3,2,11;Bdxy 48,2;Bdxy 16,3;Myyy 7,5,15;Bdxy 560,4;Laxy 2016,5;Laxy 1920,6;Laxy 1952,7;Myyy 6,0,8\n"
"Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Myyy 5,0,11;Myyy 6,1,12;Laxy 2080,6;Laxy 2112,5;Myyy 5,0,10;Myyy 5,1,14;Ayyy 6,3,0;Laxy 2048,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 528,7;Ayyy 6,7,6;Myyy 0,5,8\n"
"Myyy 6,1,12;Laxy 1984,0;Ayyy 0,3,1;Laxy 2144,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 304,1;Myyy 0,6,13;Bdxy 816,0;Laxy 2304,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2336,6;Laxy 2240,5\n"
"Myyy 6,1,11;Myyy 6,0,15;Laxy 2272,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2176,1;Ayyy 1,4,5;Ayyy 1,2,0;Laxy 2400,1;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2368,6;Laxy 2208,0\n"
"Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 276,0;Myyy 1,5,14;Bdxy 788,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 52,2;Bdxy 20,3;Bdxy 564,4;Laxy 2528,5;Laxy 2432,6;Laxy 2464,7;Myyy 6,1,12;Myyy 6,0,8\n"
"Myyy 7,1,13;Myyy 7,0,9;Laxy 2592,6;Laxy 2624,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Myyy 5,1,15;Ayyy 6,3,0;Laxy 2560,7;Ayyy 7,2,5;Ayyy 7,4,1;Bdxy 532,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12\n"
"Laxy 2496,0;Ayyy 0,3,1;Laxy 2656,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 308,1;Myyy 0,6,13;Bdxy 820,0;Laxy 2816,6;Myyy 6,1,10;Myyy 6,0,14;Laxy 2752,5;Laxy 2848,6;Myyy 6,1,11\n"
"Myyy 6,0,15;Laxy 2784,6;Myyy 6,0,13;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Laxy 2688,0;Laxy 2912,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2880,6;Laxy 2720,0;Ayyy 0,7,7\n"
"Ayyy 6,2,2;Ayyy 0,3,3;Bdxy 280,0;Myyy 1,5,14;Bdxy 792,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 60,2;Bdxy 28,3;Bdxy 572,4;Laxy 3040,5;Laxy 2944,6;Laxy 2976,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15\n"
"Myyy 7,1,13;Myyy 7,0,9;Laxy 3616,6;Laxy 3136,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3584,7;Ayyy 7,2,5;Ayyy 7,4,1;Bdxy 540,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3520,0\n"
"Ayyy 0,3,1;Laxy 3680,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 312,1;Myyy 0,6,13;Laxy 3328,5;Bdxy 824,0;Myyy 5,0,14;Myyy 5,1,10;Laxy 3264,5;Laxy 3360,6;Myyy 6,0,15;Myyy 6,1,11\n"
"Laxy 3296,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3712,0;Laxy 3936,1;Ayyy 1,3,6;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,7,1;Myyy 6,0,10;Laxy 3904,6;Laxy 3744,0;Ayyy 0,3,3;Ayyy 0,7,7\n"
"Ayyy 6,2,2;Bdxy 284,0;Myyy 1,5,14;Bdxy 796,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;dec %r10d\n"
".byte 0x0f,132\n"
".long \\tag\\()2980-.-4\n"
"Bdxy 56,2;Bdxy 24,3;Bdxy 568,4;Laxy 3552,5;Laxy 3456,6;Laxy 3488,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 7,0,9;Myyy 7,1,13;Myyy 5,0,11;Laxy 3104,6;Laxy 3648,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,1,15\n"
"Ayyy 6,3,0;Laxy 3072,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 536,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3008,0;Ayyy 0,3,1;Laxy 3168,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 316,1;Myyy 0,6,13\n"
"Laxy 3840,5;Bdxy 828,0;Myyy 5,0,14;Myyy 5,1,10;Laxy 3776,5;Laxy 3872,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3808,6;Myyy 5,0,12;Myyy 6,1,9;Myyy 6,0,13;Myyy 5,1,8;Laxy 3200,6;Laxy 3424,1;Ayyy 6,4,5\n"
"Ayyy 6,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 3392,6;Laxy 3232,0;Ayyy 0,7,7;Ayyy 0,3,3;Myyy 1,5,14;Bdxy 832,1;Bdxy 320,0;add $0x40,%rdx;Ayyy 6,2,2;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15\n"
".byte 72,129,192,0,16,0,0\n"
".byte 0xe9\n"
".long \\tag\\()1da2-.-4\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 15,31,64,0\n"
"\\tag\\()2980:;Laxy 3104,2;Laxy 3552,5;Laxy 3648,4;Laxy 3488,3;Laxy 3456,6;Tdx 2368\n"
".if \\cached\n"
"prefetchw 1024(%rsi);prefetchw 1088(%rsi);prefetchw 1536(%rsi);prefetchw 1600(%rsi)\n"
".endif\n"
"Myyy 4,0,10;Myyy 5,1,15;Laxy 3072,7;Myyy 4,1,14;Myyy 5,0,11;Myyy 6,1,12;Myyy 3,1,13;Bdxy 568,4;Bdxy 56,5;Myyy 3,0,9;Laxy 3168,1;Bdxy 536,3;Myyy 6,0,8;Ayyy 2,3,0;Ayyy 7,4,6;Myyy 0,6,12\n"
"Bdxy 24,0;Ayyy 2,0,6;Ayyy 7,5,7;Myyy 6,7,8;Laxy 3008,7;Ayyy 1,5,2;Ayyy 7,0,6;Myyy 6,2,9;Ayyy 7,3,2;Ayyy 1,4,6;Bdxy 828,7;Laxy 3776,1;Myyy 1,7,12;Myyy 2,6,13;Laxy 3872,2;Bdxy 316,6;Myyy 2,7,15\n"
"Myyy 2,6,11;Laxy 3840,2;Myyy 1,6,8;Laxy 3808,1;\\full %ymm12,512(%rsi);Myyy 1,6,9;Myyy 1,7,13;\\full %ymm13,544(%rsi);\\full %ymm8,(%rsi);Myyy 2,6,10;Myyy 2,7,14;Laxy 3200,1;Ayyy 1,5,6\n"
"Laxy 3424,2;Ayyy 2,0,13;Myyy 13,6,10;Laxy 3392,6;Ayyy 6,5,5;Laxy 3232,7;Ayyy 7,0,0;Myyy 0,5,11;\\edge %ymm11,96+\\wrap(%rsi);Ediy 8,0\n"
".if \\wrap\n"
"\\edge %ymm10,64(%rsi);vmovaps 128(%rcx),%ymm10;\\full %ymm10,-448(%rsi)\n"
".else\n"
"\\edge %ymm10,64(%rsi)\n"
".endif\n"
"\\full %ymm9,32(%rsi);Ayyy 6,4,5;Ayyy 2,3,6;Tdx 1856;Lcxy 96,2;Ayyy 7,3,9;Ayyy 1,4,7;vmovshdup %ymm0,%ymm4;Myyy 9,5,15;Lcxy 0,1;vmovsldup %ymm0,%ymm3;Lcxy 32,5;Lcxy 64,0;Ayyy 1,4,12;Ayyy 5,3,9\n"
"\\edge %ymm15,608+\\wrap(%rsi);Ayyy 1,3,8;Ayyy 5,4,13;Ayyy 2,4,15;Myyy 6,7,14\n"
".if \\wrap\n"
"vmovaps %ymm14,128(%rcx)\n"
".else\n"
"\\edge %ymm14,576(%rsi)\n"
".endif\n"
"Ayyy 0,3,10;Ayyy 0,4,14;Ayyy 2,3,11\n"
".byte 72,129,192,0,208,255,255\n"
"add $0x340,%rdx;add $0x8,%rdi;add $0x400,%rsi;mov $0x4,%r10d;dec %r9d\n"
".byte 0x0f,133\n"
".long \\tag\\()1d90-.-4\n"
"vzeroupper\n"
".if \\wrap\n"
"vmovaps 128(%rcx),%ymm0;vmovaps %ymm0,-448(%rsi)\n"
".endif\n"
"ret\n"
".endm\n"
"L1280:;mov %rsi,%r8;lea 7936(%rcx),%rax;mov %rdx,%rsi;mov %rdi,%r9;lea 384(%r8),%rdx;lea 5120(%rcx),%rdi;add $0x740,%rcx;sub %rax,%rdx;and $0x1c0,%edx;add %rdx,%rax;mov %r9,%rdx;Tdx 1024\n"
"Tdx 1536;Tdx 2048;Tdx 2560;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;Bdiy 12,14;Lyy 14,15;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d\n"
"L1309:;mov $0x4,%r9d\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,15,31,68,0,0\n"
"L1320:;Bdxy 768,2;Bdxy 1792,3;U8y 32800,1;U8y 32768,0;Myyy 0,3,14;Myyy 1,3,15;T8 544;Bdxy 1280,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2;Lyax 0,-128;U8y 0,4;Myyy 1,2,9;Lyax 1,-96;Myyy 1,3,13\n"
"Myyy 0,2,8;U8y 4096,1;Lyax 4,0;Lyax 1,32;Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4128,3;U8y 32,5;T8 5152;Lyax 3,64;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0\n"
"Myyy 2,0,9;Bdxy 1568,0;Lyax 5,96;Bdxy 1536,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 5,0,0;Ayyy 3,2,4;Myyy 4,0,15;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33824;Myyy 2,1,11;U8y 4096,1\n"
"U8y 0,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1056,0;Bdxy 1024,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 36896,1;U8y 36864,0;Lyax 0,192;T8 37920;Bdxy 288,2\n"
"Myyy 1,2,9;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 800,3;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,224;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Myyy 0,2,8;Bdxy 772,2;Bdxy 1796,3;U8y 33312,1;U8y 33280,0\n"
"Myyy 0,3,14;Myyy 1,3,15;T8 1056;Bdxy 1284,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 260,2;Lyax 0,384;Myyy 1,2,9;Lyax 1,416;U8y 512,4;Myyy 1,3,13;Myyy 0,2,8;U8y 4608,1;Lyax 4,512;Lyax 1,544;Nyyy 4,1,6\n"
"Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4640,3;U8y 544,5;T8 5664;Lyax 3,576;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1572,0;Lyax 5,608;Bdxy 1540,2\n"
"Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 516,4;Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;Myyy 2,1,11;T8 34336;U8y 4608,1;U8y 512,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10\n"
"Bdxy 1060,0;Bdxy 1028,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 37408,1;U8y 37376,0;Lyax 0,704;T8 38432;Bdxy 292,2;Myyy 1,2,9;Bdxy 1828,3;Myyy 0,3,14\n"
"Myyy 1,3,15;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,736;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d\n"
".byte 0x0f,133\n"
".long L1320-.-4\n"
"add $0x1000,%r8;add $0x20,%rdx;dec %r10d\n"
".byte 0x0f,133\n"
".long L1309-.-4\n"
"sub $0x4000,%rax;sub $0x8000,%r8;sub $0x100,%rdx;Lycx 6,0;Lycx 7,32;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11;Ayyy 6,12,12;Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 7,15,15;vmovntps %ymm8,(%rsi)\n"
"vmovntps %ymm9,32(%rsi);vmovntps %ymm10,512(%rsi);vmovntps %ymm11,544(%rsi);vmovntps %ymm12,1024(%rsi);vmovntps %ymm13,1056(%rsi);vmovntps %ymm14,1536(%rsi);vmovntps %ymm15,1568(%rsi)\n"
"Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;Bdiy 12,14;Lyy 14,15;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d\n"
"L17ea:;mov $0x4,%r9d\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 15,31,68,0,0\n"
"L1800:;Bdxy 768,2;Bdxy 1280,3;U8y 32864,1;U8y 32832,0;Myyy 0,3,12;Myyy 1,3,13;T8 608;Bdxy 1792,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2;Lyax 0,-64;Myyy 1,2,9;U8y 64,4;Lyax 1,-32;Myyy 1,3,15\n"
"Myyy 0,2,8;U8y 4160,1;Lyax 4,256;Lyax 1,288;Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4192,3;U8y 96,5;T8 5216;Lyax 5,320;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0\n"
"Myyy 2,0,9;Bdxy 1056,0;Lyax 3,352;Bdxy 1024,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33888;Myyy 2,1,11;U8y 64,1\n"
"U8y 4160,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1568,0;Bdxy 1536,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 36960,1;U8y 36928,0;Lyax 0,128;T8 37984;Bdxy 288,2\n"
"Myyy 1,2,9;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 800,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,160;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 772,2;Bdxy 1284,3;U8y 33376,1;U8y 33344,0\n"
"Myyy 0,3,12;Myyy 1,3,13;T8 1120;Bdxy 1796,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 260,2;Lyax 0,448;Myyy 1,2,9;U8y 576,4;Lyax 1,480;Myyy 1,3,15;Myyy 0,2,8;U8y 4672,1;Lyax 4,768;Lyax 1,800;Nyyy 4,1,6\n"
"Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4704,3;U8y 608,5;T8 5728;Lyax 5,832;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1060,0;Lyax 3,864;Bdxy 1028,2\n"
"Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 516,4;Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 34400;Myyy 2,1,11;U8y 576,1;U8y 4672,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10\n"
"Bdxy 1572,0;Bdxy 1540,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 37472,1;U8y 37440,0;Lyax 0,640;T8 38496;Bdxy 292,2;Myyy 1,2,9;Bdxy 1316,3;Myyy 0,3,12\n"
"Myyy 1,3,13;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,672;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d\n"
".byte 0x0f,133\n"
".long L1800-.-4\n"
"add $0x1000,%r8;add $0x20,%rdx;dec %r10d\n"
".byte 0x0f,133\n"
".long L17ea-.-4\n"
"sub $0x4000,%rax;add $0x700,%rdx;Lycx 6,64;Lycx 7,96;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11;Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 7,15,15;vmovaps %ymm8,320(%rcx);vmovaps %ymm14,288(%rcx)\n"
"vmovntps %ymm8,64(%rsi);vmovntps %ymm9,96(%rsi);vmovntps %ymm10,576(%rsi);vmovntps %ymm11,608(%rsi);Ayyy 6,12,12;vmovntps %ymm12,1088(%rsi);vmovntps %ymm14,1600(%rsi);vmovntps %ymm13,1120(%rsi)\n"
"vmovntps %ymm15,1632(%rsi);Bdiy 16,7;Bdiy 20,3;add $0x10,%rdi;add $0x800,%rsi;mov $0x4,%r10d;mov $0x3e,%r9d;Lcxy 0,0;Lcxy 32,1;Ayyy 0,3,12;Ayyy 1,7,9;Ayyy 1,3,13;Tdx 1024;Tdx 1536;Lcxy 64,1\n"
"Ayyy 1,7,10;Lcxy 96,2;Ayyy 2,3,15;Ayyy 2,7,11;Ayyy 1,3,14;Ayyy 0,7,8\n"
".byte 0xe9\n"
".long L1d90-.-4\n"
".org L1280+2832,0x90\n"
"L1d90:;Bdxy 256,0;Bdxy 768,1\n"
"L1da2:;Bdxy 32,2;Bdxy 0,3;Laxy -32,5;Laxy -128,6;Bdxy 544,4;Laxy -96,7;Myyy 6,0,8;Myyy 6,1,12;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 32,6;Laxy -64,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11\n"
"Ayyy 6,3,0;Laxy 0,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 512,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 64,0;Ayyy 0,3,1;Laxy 96,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 288,1;Myyy 0,6,13\n"
"Laxy 160,6;Bdxy 800,0;Laxy 128,5;Myyy 5,0,14;Myyy 5,1,10;Laxy 192,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 224,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 256,0;Laxy 288,1;Ayyy 0,4,5\n"
"Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 320,6;Laxy 352,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 260,0;Myyy 1,5,14;Ayyy 6,4,4;Bdxy 772,1;Myyy 3,2,11;Myyy 7,4,15;Bdxy 36,2;Bdxy 4,3\n"
"Bdxy 548,4;Laxy 480,5;Laxy 384,6;Myyy 6,1,12;Myyy 5,1,15;Laxy 416,7;Myyy 7,1,13;Myyy 7,0,9;Myyy 6,0,8;Laxy 544,6;Laxy 448,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 512,1\n"
"Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 516,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 576,0;Ayyy 0,3,1;Laxy 608,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 292,1;Myyy 0,6,13;Laxy 640,5;Bdxy 804,0\n"
"Myyy 5,1,10;Myyy 5,0,14;Laxy 672,6;Laxy 704,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 736,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 768,0;Laxy 800,1;Ayyy 1,3,6;Ayyy 0,4,5;Ayyy 0,2,0\n"
"Ayyy 1,7,1;Myyy 6,0,10;Laxy 832,6;Laxy 864,0;Ayyy 0,3,3;Ayyy 0,7,7;Myyy 1,5,14;Ayyy 6,2,2;Bdxy 264,0;Bdxy 776,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 40,2;Bdxy 8,3;Bdxy 552,4;Laxy 992,5\n"
"Laxy 896,6;Laxy 928,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1056,6;Laxy 960,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1024,1;Ayyy 1,2,5;Ayyy 1,4,1\n"
"Bdxy 520,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 1088,0;Ayyy 0,3,1;Laxy 1120,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,5;Bdxy 296,1;Myyy 5,6,13;Laxy 1152,5;Bdxy 808,0;Myyy 5,1,10\n"
"Myyy 5,0,14;Laxy 1216,5;Laxy 1184,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1248,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 1280,0;Laxy 1312,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1\n"
"Myyy 6,0,10;Laxy 1344,6;Ayyy 6,2,2;Laxy 1376,0;Ayyy 0,3,3;Ayyy 0,7,7;Bdxy 268,0;Myyy 1,5,14;Bdxy 780,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 44,2;Bdxy 12,3;Bdxy 556,4;Laxy 1504,5;Laxy 1408,6\n"
"Laxy 1440,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1568,6;Laxy 1472,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1536,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 524,7\n"
"Ayyy 6,7,6;Myyy 6,1,12;Myyy 0,5,8;Laxy 1600,0;Ayyy 0,3,1;Laxy 1632,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 300,1;Myyy 0,6,13;Bdxy 812,0;Laxy 1664,5;Myyy 5,1,10;Myyy 5,0,14\n"
"Laxy 1728,5;Laxy 1696,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1760,6;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Myyy 5,0,12;Laxy 1792,0;Laxy 1824,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10\n"
"Laxy 1856,6;Laxy 1888,0;Ayyy 0,3,3;Ayyy 0,7,7;Ayyy 6,2,2;Bdxy 272,0;Myyy 1,5,14;Bdxy 784,1;Ayyy 6,4,4;Myyy 3,2,11;Bdxy 48,2;Bdxy 16,3;Myyy 7,4,15;Bdxy 560,4;Laxy 2016,5;Laxy 1920,6;Laxy 1952,7\n"
"Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Myyy 5,0,11;Myyy 6,1,12;Laxy 2080,6;Laxy 1984,7;Myyy 7,0,10;Myyy 7,1,14;Ayyy 6,3,0;Laxy 2048,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 528,7;Ayyy 6,7,6\n"
"Myyy 0,5,8;Myyy 6,1,12;Laxy 2112,0;Ayyy 0,3,1;Laxy 2144,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 304,1;Myyy 0,6,13;Bdxy 816,0;Laxy 2176,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2240,5\n"
"Laxy 2208,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 2272,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2304,0;Ayyy 0,4,5;Ayyy 0,2,0;Laxy 2336,1;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2368,6\n"
"Laxy 2400,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 276,0;Myyy 1,5,14;Bdxy 788,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 52,2;Bdxy 20,3;Bdxy 564,4;Laxy 2528,5;Laxy 2432,6;Laxy 2464,7;Myyy 6,1,12\n"
"Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 2592,6;Laxy 2496,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 2560,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 532,7;Ayyy 6,7,6;Myyy 0,5,8\n"
"Myyy 6,1,12;Laxy 2624,0;Ayyy 0,3,1;Laxy 2656,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 308,1;Myyy 0,6,13;Bdxy 820,0;Laxy 2688,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2752,5;Laxy 2720,6\n"
"Myyy 6,1,11;Myyy 6,0,15;Laxy 2784,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2816,0;Laxy 2848,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2880,6;Laxy 2912,0\n"
"Ayyy 0,7,7;Ayyy 6,2,2;Ayyy 0,3,3;Bdxy 280,0;Myyy 1,5,14;Bdxy 792,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 56,2;Bdxy 24,3;Bdxy 568,4;Laxy 3040,5;Laxy 2944,6;Laxy 2976,7;Myyy 6,1,12;Myyy 6,0,8\n"
"Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3104,6;Laxy 3008,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3072,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 536,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12\n"
"Laxy 3136,0;Ayyy 0,3,1;Laxy 3168,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 312,1;Myyy 0,6,13;Laxy 3200,6;Bdxy 824,0;Myyy 6,1,10;Myyy 6,0,14;Laxy 3264,5;Laxy 3232,6;Myyy 6,1,11\n"
"Myyy 6,0,15;Laxy 3296,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3328,0;Laxy 3360,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 3392,6;Laxy 3424,0;Ayyy 0,7,7\n"
"Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 284,0;Myyy 1,5,14;Bdxy 796,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;dec %r10d\n"
".byte 0x0f,132\n"
".long L2980-.-4\n"
"Bdxy 60,2;Bdxy 28,3;Bdxy 572,4;Laxy 3552,5;Laxy 3456,6;Laxy 3488,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3616,6;Laxy 3520,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11\n"
"Ayyy 6,3,0;Laxy 3584,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 540,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3648,0;Ayyy 0,3,1;Laxy 3680,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 316,1;Myyy 0,6,13\n"
"Laxy 3712,5;Bdxy 828,0;Myyy 5,1,10;Myyy 5,0,14;Laxy 3776,5;Laxy 3744,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3808,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3840,0;Laxy 3872,1;Ayyy 0,4,5\n"
"Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 3904,6;Laxy 3936,0;Ayyy 0,7,7;Ayyy 0,3,3;Myyy 1,5,14;Bdxy 832,1;Bdxy 320,0;add $0x40,%rdx;Ayyy 6,2,2;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15\n"
".byte 72,129,192,0,16,0,0\n"
".byte 0xe9\n"
".long L1da2-.-4\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 15,31,64,0\n"
"L2980:;Laxy 3616,2;Laxy 3488,3;Laxy 3520,4;Laxy 3552,5;Laxy 3456,6;Tdx 2880;Myyy 4,0,10;Myyy 5,1,15;Laxy 3584,7;Myyy 4,1,14;Myyy 5,0,11;Myyy 6,1,12;Myyy 3,1,13;Bdxy 572,4;Bdxy 60,5;Myyy 3,0,9\n"
"Laxy 3680,1;Bdxy 540,3;Myyy 6,0,8;Ayyy 2,3,0;Ayyy 7,4,6;Myyy 0,6,12;Bdxy 28,0;Ayyy 2,0,6;Ayyy 7,5,2;Myyy 6,2,8;Laxy 3648,7;Ayyy 1,5,2;Ayyy 7,0,6;Myyy 6,2,9;Ayyy 7,3,2;Ayyy 1,4,6;Bdxy 828,7\n"
"Laxy 3776,1;Myyy 1,7,12;Myyy 2,6,13;Laxy 3744,2;Bdxy 316,6;Myyy 2,7,15;Myyy 2,6,11;Laxy 3712,2;Myyy 1,6,8;Laxy 3808,1;vmovntps %ymm12,512(%rsi);Myyy 1,6,9;Myyy 1,7,13;vmovntps %ymm13,544(%rsi)\n"
"vmovntps %ymm8,(%rsi);Myyy 2,6,10;Myyy 2,7,14;Laxy 3840,1;Ayyy 1,5,6;Laxy 3872,2;Ayyy 2,0,7;Myyy 7,6,10;Laxy 3904,6;Ayyy 6,5,5;Laxy 3936,7;Ayyy 7,0,0;Myyy 0,5,11;vmovntps %ymm11,96(%rsi)\n"
"Ediy 8,0;vmovntps %ymm10,64(%rsi);vmovntps %ymm9,32(%rsi);Ayyy 6,4,5;Ayyy 2,3,6;Tdx 2368;Lcxy 96,2;Ayyy 7,3,3;Ayyy 1,4,7;vmovshdup %ymm0,%ymm4;Myyy 3,5,15;Lcxy 0,1;vmovsldup %ymm0,%ymm3\n"
"Lcxy 32,5;Lcxy 64,0;Ayyy 1,4,12;Ayyy 5,3,9;vmovntps %ymm15,608(%rsi);Ayyy 1,3,8;Ayyy 5,4,13;Ayyy 2,4,15;Myyy 6,7,14;vmovntps %ymm14,576(%rsi);Ayyy 0,3,10;Ayyy 0,4,14;Ayyy 2,3,11\n"
".byte 72,129,192,0,208,255,255\n"
"add $0x340,%rdx;add $0x8,%rdi;add $0x400,%rsi;mov $0x4,%r10d;dec %r9d\n"
".byte 0x0f,133\n"
".long L1d90-.-4\n"
"vzeroupper;ret\n"
".byte 235,104\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 15,31,68,0,0\n"
".p2align 7\n"
"panel U,0,vmovups,vmovups,1\n"
".p2align 6\n"
"L4e0:.skip 123,0xcc\n"
".globl challenge_gemm\n"
".type challenge_gemm,@function\n"
"challenge_gemm:\n"
"kl_fast:;cmp $0x80,%ecx\n"
".byte 0x0f,133\n"
".long L4bad-.-4\n"
"cmp $0x80,%r8d\n"
".byte 0x0f,133\n"
".long L4bad-.-4\n"
"cmp $0x80,%r9d\n"
".byte 0x0f,133\n"
".long L4bad-.-4\n"
"push %rbx;push %rbp;push %r13;mov %rdx,%rbp;mov %rsi,%rbx;mov %rdi,%r13;xor %edx,%edx;rorx $0xf,%rdi,%rax;rorx $0x5,%eax,%ecx;lea 1(%rax),%r8d;xor %eax,%ecx;add $0x2,%eax;bts %ecx,%edx\n"
"rorx $0x5,%r8d,%r9d;rorx $0x5,%eax,%ecx;xor %r8d,%r9d;xor %eax,%ecx;bts %r9d,%edx;bts %ecx,%edx;rorx $0xf,%rsi,%rax;rorx $0x5,%eax,%ecx;lea 1(%rax),%r8d;xor %eax,%ecx;add $0x2,%eax;bts %ecx,%edx\n"
"rorx $0x5,%r8d,%r9d;rorx $0x5,%eax,%ecx;xor %r8d,%r9d;xor %eax,%ecx;bts %r9d,%edx;bts %ecx,%edx;rorx $0xf,%rbp,%rax;rorx $0x5,%eax,%ecx;lea 1(%rax),%r8d;xor %eax,%ecx;add $0x2,%eax;bts %ecx,%edx\n"
"rorx $0x5,%r8d,%r9d;rorx $0x5,%eax,%ecx;xor %r8d,%r9d;xor %eax,%ecx;bts %r9d,%edx;bts %ecx,%edx;rorx $0x10,%edx,%eax;or %edx,%eax;not %eax;tzcnt %eax,%ecx;lea D_bss+528383(%rip),%rax\n"
"and $0xfffffffffff80000,%rax;rorx $0x14,%rax,%rdx;mov %ebp,%r11d;xor %edx,%ecx;and $0x40,%r11d;and $0xf,%ecx;add %rax,%r11;shl $0xf,%ecx;add %rcx,%r11;lea 5616(%r11),%rcx;lea 63488(%r13),%rax\n"
"lea 4096(%r13),%rdi;vpcmpeqd %ymm8,%ymm8,%ymm8;vpxor %xmm9,%xmm9,%xmm9;vpsrld $0x1,%ymm8,%ymm8;vmovdqa %xmm8,%xmm10\n"
"L4720:;prefetcht0 -4096(%rax);prefetcht0 -3904(%rax);prefetcht0 -3584(%rax);prefetcht0 -3392(%rax);prefetcht0 -3072(%rax);prefetcht0 -2880(%rax);prefetcht0 -2560(%rax);prefetcht0 -2368(%rax)\n"
"vmovups (%rax),%ymm0;vmulps 32(%rax),%ymm0,%ymm0;vmovups 512(%rax),%ymm1;vmulps 544(%rax),%ymm1,%ymm1;vmovups 1024(%rax),%ymm2;vmulps 1056(%rax),%ymm2,%ymm2;vmovups 1536(%rax),%ymm3\n"
"vmulps 1568(%rax),%ymm3,%ymm3;vmovups 64(%rax),%ymm4;vfnmsub231ps 96(%rax),%ymm4,%ymm0;vmovups 576(%rax),%ymm5;vfnmsub231ps 608(%rax),%ymm5,%ymm1;vmovups 1088(%rax),%ymm6;vfnmsub231ps 1120(%rax),%ymm6,%ymm2\n"
"vmovups 1600(%rax),%ymm7;vfnmsub231ps 1632(%rax),%ymm7,%ymm3;vmovups 128(%rax),%ymm4;vfnmadd231ps 160(%rax),%ymm4,%ymm0;vmovups 640(%rax),%ymm5;vfnmadd231ps 672(%rax),%ymm5,%ymm1;vmovups 1152(%rax),%ymm6\n"
"vfnmadd231ps 1184(%rax),%ymm6,%ymm2;vmovups 1664(%rax),%ymm7;vfnmadd231ps 1696(%rax),%ymm7,%ymm3;vmovups 192(%rax),%ymm4;vfnmadd231ps 224(%rax),%ymm4,%ymm0;vmovups 704(%rax),%ymm5;vfnmadd231ps 736(%rax),%ymm5,%ymm1\n"
"vmovups 1216(%rax),%ymm6;vfnmadd231ps 1248(%rax),%ymm6,%ymm2;vmovups 1728(%rax),%ymm7;vfnmadd231ps 1760(%rax),%ymm7,%ymm3;vunpcklps %ymm1,%ymm0,%ymm4;vunpckhps %ymm1,%ymm0,%ymm0;Ayyy 0,4,4\n"
"vunpcklps %ymm3,%ymm2,%ymm5;vunpckhps %ymm3,%ymm2,%ymm2;Ayyy 2,5,5;vshufps $0x44,%ymm5,%ymm4,%ymm6;vshufps $0xee,%ymm5,%ymm4,%ymm4;Ayyy 4,6,6;vextractf128 $0x1,%ymm6,%xmm7;Axxx 7,6,6\n"
"vmovaps %xmm6,(%rcx);vpand %xmm8,%xmm6,%xmm6;vpmaxsw %xmm6,%xmm9,%xmm9;vpminsw %xmm6,%xmm10,%xmm10;sub $0x800,%rax;sub $0x10,%rcx;cmp %rdi,%rax\n"
".byte 0x0f,135\n"
".long L4720-.-4\n"
".byte 102,15,31,132,0,0,0,0,0\n"
".byte 102,15,31,132,0,0,0,0,0\n"
".byte 15,31,0\n"
"L48a0:;vmovups (%rax),%ymm0;vmulps 32(%rax),%ymm0,%ymm0;vmovups 512(%rax),%ymm1;vmulps 544(%rax),%ymm1,%ymm1;vmovups 1024(%rax),%ymm2;vmulps 1056(%rax),%ymm2,%ymm2;vmovups 1536(%rax),%ymm3\n"
"vmulps 1568(%rax),%ymm3,%ymm3;vmovups 64(%rax),%ymm4;vfnmsub231ps 96(%rax),%ymm4,%ymm0;vmovups 576(%rax),%ymm5;vfnmsub231ps 608(%rax),%ymm5,%ymm1;vmovups 1088(%rax),%ymm6;vmovups 128(%rax),%ymm4\n"
"vfnmadd231ps 160(%rax),%ymm4,%ymm0;vfnmsub231ps 1120(%rax),%ymm6,%ymm2;vmovups 1152(%rax),%ymm6;vmovups 1600(%rax),%ymm7;vmovups 640(%rax),%ymm5;vfnmadd231ps 672(%rax),%ymm5,%ymm1;vfnmadd231ps 1184(%rax),%ymm6,%ymm2\n"
"vmovups 192(%rax),%ymm4;vfnmsub231ps 1632(%rax),%ymm7,%ymm3;vmovups 1664(%rax),%ymm7;vfnmadd231ps 1696(%rax),%ymm7,%ymm3;vfnmadd231ps 224(%rax),%ymm4,%ymm0;vmovups 704(%rax),%ymm5;vfnmadd231ps 736(%rax),%ymm5,%ymm1\n"
"vmovups 1216(%rax),%ymm6;vfnmadd231ps 1248(%rax),%ymm6,%ymm2;vmovups 1728(%rax),%ymm7;vfnmadd231ps 1760(%rax),%ymm7,%ymm3;vunpcklps %ymm1,%ymm0,%ymm4;vunpckhps %ymm1,%ymm0,%ymm0;Ayyy 0,4,4\n"
"vunpcklps %ymm3,%ymm2,%ymm5;vunpckhps %ymm3,%ymm2,%ymm2;Ayyy 2,5,5;vshufps $0x44,%ymm5,%ymm4,%ymm6;vshufps $0xee,%ymm5,%ymm4,%ymm4;Ayyy 4,6,6;vextractf128 $0x1,%ymm6,%xmm7;Axxx 7,6,6\n"
"vmovaps %xmm6,(%rcx);vpand %xmm8,%xmm6,%xmm6;vpmaxsw %xmm6,%xmm9,%xmm9;vpminsw %xmm6,%xmm10,%xmm10;sub $0x800,%rax;sub $0x10,%rcx;cmp %r13,%rax\n"
".byte 0x0f,131\n"
".long L48a0-.-4\n"
"vpxor %xmm8,%xmm9,%xmm0;vpsrld $0x10,%xmm0,%xmm0;vinserti128 $0x1,%xmm10,%ymm10,%ymm2\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n"
"vpackusdw %xmm0,%xmm0,%xmm0;vphminposuw %xmm0,%xmm0;vpcmpeqd %ymm3,%ymm3,%ymm3;vpsrlw $0x1,%ymm3,%ymm8;vmovdqa %ymm8,2112(%r11);vmovdqa %ymm2,2080(%r11);vmovd %xmm0,%eax;and $0x7f80,%eax\n"
"neg %eax;lea 32255(%rax),%edx;lea 30207(%rax),%r8d;mov $0x7fff,%r9d;cmp $0x200,%edx;cmovl %r9d,%r8d;vmovdqa %xmm9,2240(%r11);vmovd %r8d,%xmm3;vpbroadcastw %xmm3,%ymm3;vmovdqa %ymm3,2208(%r11)\n"
"vzeroupper;test $0x3f,%bpl\n"
".byte 0x0f,133\n"
".long L4a80-.-4\n"
"mov %r11,%rcx;lea 0(%rbp),%rdx;lea 0(%rbx),%rsi;mov %r13,%rdi;call L1280;vmovdqa 2112(%r11),%ymm7;vpand 1856(%r11),%ymm7,%ymm0;vpand 1888(%r11),%ymm7,%ymm1;vpand 1920(%r11),%ymm7,%ymm2\n"
"vpand 1952(%r11),%ymm7,%ymm3;vpminsw %ymm3,%ymm2,%ymm5;vpminsw %ymm1,%ymm0,%ymm4;vpmaxsw %ymm1,%ymm0,%ymm0;vpmaxsw %ymm3,%ymm2,%ymm3;vpminsw %ymm5,%ymm4,%ymm2;vpminsw 2080(%r11),%ymm2,%ymm2\n"
"vpmaxsw %ymm3,%ymm0,%ymm0;vpand 2176(%r11),%ymm7,%ymm1;vpmaxsw %ymm1,%ymm0,%ymm0;vpand 2144(%r11),%ymm7,%ymm3;vpmaxsw %ymm3,%ymm0,%ymm0;vmovdqa %ymm0,2048(%r11);vmovdqa %ymm2,2080(%r11)\n"
"mov %r11,%rcx;lea 128(%rbp),%rdx;lea 128(%rbx),%rsi;mov %r13,%rdi;call L1280;vmovdqa 2112(%r11),%ymm7;vpand 1856(%r11),%ymm7,%ymm0;vpand 1952(%r11),%ymm7,%ymm3;vpand 1920(%r11),%ymm7,%ymm2\n"
"vpand 1888(%r11),%ymm7,%ymm1;vpminsw %ymm1,%ymm0,%ymm4;vpminsw %ymm3,%ymm2,%ymm5;vpmaxsw %ymm1,%ymm0,%ymm0;vpmaxsw %ymm3,%ymm2,%ymm3;vpminsw %ymm5,%ymm4,%ymm2;vpmaxsw %ymm3,%ymm0,%ymm0\n"
"vpminsw 2080(%r11),%ymm2,%ymm2;vpmaxsw 2048(%r11),%ymm0,%ymm0;vpand 2176(%r11),%ymm7,%ymm1;vpmaxsw %ymm1,%ymm0,%ymm0;vpand 2144(%r11),%ymm7,%ymm3;vpmaxsw %ymm3,%ymm0,%ymm0;vmovdqa %ymm0,2048(%r11)\n"
"vmovdqa %ymm2,2080(%r11);mov %r11,%rcx;lea 256(%rbp),%rdx;lea 256(%rbx),%rsi;mov %r13,%rdi;call L1280;vmovdqa 2112(%r11),%ymm7;vpand 1888(%r11),%ymm7,%ymm1;vpand 1920(%r11),%ymm7,%ymm2\n"
"vpand 1856(%r11),%ymm7,%ymm0;vpand 1952(%r11),%ymm7,%ymm4;vpminsw %ymm4,%ymm2,%ymm5;vpmaxsw %ymm4,%ymm2,%ymm3;vpminsw %ymm1,%ymm0,%ymm4;vpminsw %ymm5,%ymm4,%ymm2;vpmaxsw %ymm1,%ymm0,%ymm0\n"
"vpminsw 2080(%r11),%ymm2,%ymm2;vpmaxsw %ymm3,%ymm0,%ymm0;vpmaxsw 2048(%r11),%ymm0,%ymm0;vpand 2176(%r11),%ymm7,%ymm1;vpmaxsw %ymm1,%ymm0,%ymm0;vpand 2144(%r11),%ymm7,%ymm3;vpmaxsw %ymm3,%ymm0,%ymm0\n"
"vmovdqa %ymm0,2048(%r11);vmovdqa %ymm2,2080(%r11);mov %r11,%rcx;lea 384(%rbp),%rdx;lea 384(%rbx),%rsi;mov %r13,%rdi;call L1280\n"
"L4z1:;sfence;vmovdqa 2112(%r11),%ymm7;vpand 1856(%r11),%ymm7,%ymm0;vpand 1888(%r11),%ymm7,%ymm1;vpand 1920(%r11),%ymm7,%ymm2;vpminsw %ymm1,%ymm0,%ymm4;vpand 1952(%r11),%ymm7,%ymm3;vpminsw %ymm3,%ymm2,%ymm5\n"
"vpmaxsw %ymm1,%ymm0,%ymm0;vpmaxsw %ymm3,%ymm2,%ymm3;vpminsw %ymm5,%ymm4,%ymm5;vpmaxsw %ymm3,%ymm0,%ymm4;vpminsw 2080(%r11),%ymm5,%ymm2;vpmaxsw 2048(%r11),%ymm4,%ymm0;vpand 2176(%r11),%ymm7,%ymm1\n"
"vpmaxsw %ymm1,%ymm0,%ymm0;vpand 2144(%r11),%ymm7,%ymm3;vpmaxsw %ymm3,%ymm0,%ymm0;vpand 2560(%r13),%ymm7,%ymm1;vpand 23200(%r13),%ymm7,%ymm3;vpand 40224(%r13),%ymm7,%ymm5;vpand 58816(%r13),%ymm7,%ymm6\n"
"vpmaxsw %ymm6,%ymm5,%ymm5;vpmaxsw %ymm3,%ymm1,%ymm1;vpmaxsw %ymm5,%ymm1,%ymm1;vpand 10304(%rbx),%ymm7,%ymm8;vpand 30944(%rbx),%ymm7,%ymm9;vpand 47968(%rbx),%ymm7,%ymm10;vpand 63456(%rbx),%ymm7,%ymm11\n"
"vpmaxsw %ymm11,%ymm10,%ymm10;vpmaxsw %ymm9,%ymm8,%ymm8;vpmaxsw %ymm10,%ymm8,%ymm8;vpcmpgtw 2208(%r11),%ymm2,%ymm4;vmovmskps %ymm4,%eax;vmovdqa 2240(%r11),%xmm9;vperm2i128 $0x31,%ymm0,%ymm9,%ymm2\n"
"vperm2i128 $0x20,%ymm0,%ymm9,%ymm0;vperm2i128 $0x31,%ymm8,%ymm1,%ymm3;vperm2i128 $0x20,%ymm8,%ymm1,%ymm1;vpmaxsw %ymm2,%ymm0,%ymm0;vpmaxsw %ymm3,%ymm1,%ymm1;vpunpckhqdq %ymm1,%ymm0,%ymm2\n"
"vpunpcklqdq %ymm1,%ymm0,%ymm0;vpmaxsw %ymm2,%ymm0,%ymm0;vpshufd $0xb1,%ymm0,%ymm1;vpmaxsw %ymm1,%ymm0,%ymm0;vextracti128 $1,%ymm0,%xmm1;vaddps %xmm1,%xmm0,%xmm2;vmulps %xmm1,%xmm0,%xmm3\n"
"vpshufd $0xaa,%xmm2,%xmm5;vpshufd $0xaa,%xmm3,%xmm3;vmulss %xmm5,%xmm5,%xmm5;vfmadd231ss kl_k(%rip),%xmm5,%xmm2;vmulss kl_k+4(%rip),%xmm3,%xmm3;vucomiss %xmm2,%xmm3;vzeroupper;jbe L4z2\n"
"cmp $0xff,%eax;jne L4z3;pop %r13;pop %rbp;pop %rbx;ret;L4z3: mov $1,%ecx;jmp L4z4;L4z2: xor %ecx,%ecx;L4z4: mov %r13,%rdi;mov %rbx,%rsi;mov %rbp,%rdx;pop %r13;pop %rbp;pop %rbx;jmp kl_late\n"
"L4bad:;jmp L1080\n"
"L4a80:;test $31,%bpl;jz Lrot;mov %r11,%rcx;mov %rbp,%rdx;mov %rbx,%rsi;mov %r13,%rdi;call U1280;vmovdqa 2112(%r11),%ymm7;vpand 1856(%r11),%ymm7,%ymm0;vpand 1888(%r11),%ymm7,%ymm1;vpand 1920(%r11),%ymm7,%ymm2\n"
"vpand 1952(%r11),%ymm7,%ymm3;vpminsw %ymm1,%ymm0,%ymm4;vpminsw %ymm3,%ymm2,%ymm5;vpmaxsw %ymm1,%ymm0,%ymm0;vpmaxsw %ymm3,%ymm2,%ymm3;vpminsw %ymm5,%ymm4,%ymm2;vpmaxsw %ymm3,%ymm0,%ymm0\n"
"vpminsw 2080(%r11),%ymm2,%ymm2;vpand 2176(%r11),%ymm7,%ymm1;vpmaxsw %ymm1,%ymm0,%ymm0;vpand 2144(%r11),%ymm7,%ymm3;vpmaxsw %ymm3,%ymm0,%ymm0;vmovdqa %ymm0,2048(%r11);vmovdqa %ymm2,2080(%r11)\n"
"mov %r11,%rcx;lea 128(%rbp),%rdx;lea 128(%rbx),%rsi;mov %r13,%rdi;call U1280;vmovdqa 2112(%r11),%ymm7;vpand 1856(%r11),%ymm7,%ymm0;vpand 1888(%r11),%ymm7,%ymm1;vpand 1920(%r11),%ymm7,%ymm2\n"
"vpand 1952(%r11),%ymm7,%ymm3;vpminsw %ymm1,%ymm0,%ymm4;vpminsw %ymm3,%ymm2,%ymm5;vpmaxsw %ymm1,%ymm0,%ymm0;vpmaxsw %ymm3,%ymm2,%ymm3;vpminsw %ymm5,%ymm4,%ymm2;vpmaxsw %ymm3,%ymm0,%ymm0\n"
"vpminsw 2080(%r11),%ymm2,%ymm2;vpmaxsw 2048(%r11),%ymm0,%ymm0;vpand 2176(%r11),%ymm7,%ymm1;vpmaxsw %ymm1,%ymm0,%ymm0;vpand 2144(%r11),%ymm7,%ymm3;vpmaxsw %ymm3,%ymm0,%ymm0;vmovdqa %ymm0,2048(%r11)\n"
"vmovdqa %ymm2,2080(%r11);mov %r11,%rcx;lea 256(%rbp),%rdx;lea 256(%rbx),%rsi;mov %r13,%rdi;call U1280;vmovdqa 2112(%r11),%ymm7;vpand 1856(%r11),%ymm7,%ymm0;vpand 1888(%r11),%ymm7,%ymm1\n"
"vpand 1920(%r11),%ymm7,%ymm2;vpand 1952(%r11),%ymm7,%ymm3;vpminsw %ymm1,%ymm0,%ymm4;vpminsw %ymm3,%ymm2,%ymm5;vpmaxsw %ymm1,%ymm0,%ymm0;vpmaxsw %ymm3,%ymm2,%ymm3;vpminsw %ymm5,%ymm4,%ymm2\n"
"vpmaxsw %ymm3,%ymm0,%ymm0;vpminsw 2080(%r11),%ymm2,%ymm2;vpmaxsw 2048(%r11),%ymm0,%ymm0;vpand 2176(%r11),%ymm7,%ymm1;vpmaxsw %ymm1,%ymm0,%ymm0;vpand 2144(%r11),%ymm7,%ymm3;vpmaxsw %ymm3,%ymm0,%ymm0\n"
"vmovdqa %ymm0,2048(%r11);vmovdqa %ymm2,2080(%r11);mov %r11,%rcx;lea 384(%rbp),%rdx;lea 384(%rbx),%rsi;mov %r13,%rdi;call U1280;jmp L4z1\n"
".section .text.rot,\"ax\",@progbits\n"
".p2align 12\n"
".skip 640,0xcc\n"
"panel R,-512,vmovntps\n"
"Lrot:;mov %r11,%rcx;lea 32(%rbp),%rdx;lea 32(%rbx),%rsi;mov %r13,%rdi;call L1280;vmovdqa 2112(%r11),%ymm7;vpand 1856(%r11),%ymm7,%ymm0;vpand 1888(%r11),%ymm7,%ymm1;vpand 1920(%r11),%ymm7,%ymm2\n"
"vpand 1952(%r11),%ymm7,%ymm3;vpminsw %ymm3,%ymm2,%ymm5;vpminsw %ymm1,%ymm0,%ymm4;vpmaxsw %ymm1,%ymm0,%ymm0;vpmaxsw %ymm3,%ymm2,%ymm3;vpminsw %ymm5,%ymm4,%ymm2;vpminsw 2080(%r11),%ymm2,%ymm2\n"
"vpmaxsw %ymm3,%ymm0,%ymm0;vpand 2176(%r11),%ymm7,%ymm1;vpmaxsw %ymm1,%ymm0,%ymm0;vpand 2144(%r11),%ymm7,%ymm3;vpmaxsw %ymm3,%ymm0,%ymm0;vmovdqa %ymm0,2048(%r11);vmovdqa %ymm2,2080(%r11)\n"
"mov %r11,%rcx;lea 160(%rbp),%rdx;lea 160(%rbx),%rsi;mov %r13,%rdi;call L1280;vmovdqa 2112(%r11),%ymm7;vpand 1856(%r11),%ymm7,%ymm0;vpand 1952(%r11),%ymm7,%ymm3;vpand 1920(%r11),%ymm7,%ymm2\n"
"vpand 1888(%r11),%ymm7,%ymm1;vpminsw %ymm1,%ymm0,%ymm4;vpminsw %ymm3,%ymm2,%ymm5;vpmaxsw %ymm1,%ymm0,%ymm0;vpmaxsw %ymm3,%ymm2,%ymm3;vpminsw %ymm5,%ymm4,%ymm2;vpmaxsw %ymm3,%ymm0,%ymm0\n"
"vpminsw 2080(%r11),%ymm2,%ymm2;vpmaxsw 2048(%r11),%ymm0,%ymm0;vpand 2176(%r11),%ymm7,%ymm1;vpmaxsw %ymm1,%ymm0,%ymm0;vpand 2144(%r11),%ymm7,%ymm3;vpmaxsw %ymm3,%ymm0,%ymm0;vmovdqa %ymm0,2048(%r11)\n"
"vmovdqa %ymm2,2080(%r11);mov %r11,%rcx;lea 288(%rbp),%rdx;lea 288(%rbx),%rsi;mov %r13,%rdi;call L1280;vmovdqa 2112(%r11),%ymm7;vpand 1888(%r11),%ymm7,%ymm1;vpand 1920(%r11),%ymm7,%ymm2\n"
"vpand 1856(%r11),%ymm7,%ymm0;vpand 1952(%r11),%ymm7,%ymm4;vpminsw %ymm4,%ymm2,%ymm5;vpmaxsw %ymm4,%ymm2,%ymm3;vpminsw %ymm1,%ymm0,%ymm4;vpminsw %ymm5,%ymm4,%ymm2;vpmaxsw %ymm1,%ymm0,%ymm0\n"
"vpminsw 2080(%r11),%ymm2,%ymm2;vpmaxsw %ymm3,%ymm0,%ymm0;vpmaxsw 2048(%r11),%ymm0,%ymm0;vpand 2176(%r11),%ymm7,%ymm1;vpmaxsw %ymm1,%ymm0,%ymm0;vpand 2144(%r11),%ymm7,%ymm3;vpmaxsw %ymm3,%ymm0,%ymm0\n"
"vmovdqa %ymm0,2048(%r11);vmovdqa %ymm2,2080(%r11);mov %r11,%rcx;lea 416(%rbp),%rdx;lea 416(%rbx),%rsi;mov %r13,%rdi;call R1280;jmp L4z1\n"
".text\n"
".section .rodata\n"
".p2align 3\n"
"kl_k:\n"
".float 4,56\n"
".bss\n"
".p2align 12\n"
"D_bss:\n"
".zero 1052672\n"
".text\n"
);

/* kamenlevi, 26 December 2026: guard over every row and every column. A paired product (a+b)(c+d) loses accuracy where both numbers of a pair in one matrix are large against the other matrix. Exactly these products
 * are summed in the correction sums. At the end of the call R, S = largest |row sum of A|, |column sum of B| over all rows and columns (pairs k, k + 8 for k < 64; the rest is multiplied directly); a, b = largest of 32 entries of A, B spread over the matrices, c = largest of 64 entries in rows 0 and 3 of C, taken from the registers. The rounding
 * errors follow (R + S + |c|) / (a b), also where all have one size (constants, sign patterns). If R + max(S, c) + 4 (a a + b b) > 48 a b, or the smallest sum is more than 19 exponents below the largest, or a sum
 * is huge or not finite, kl_late decides with the true maxima of all entries. A sampled maximum is never above the true one: sampling can cause a false alarm, it cannot hide R or S.
 * The smallest sum is near 0 by chance in 1 of 1000 random matrices: kl_late(.., 1) then first looks only at the rows and columns with such sums. */
#include <string.h>
#include <immintrin.h>
void kl_fast(const float *, const float *, float *, int, int, int);
enum { KN = 128 };
static float kl_a[KN * KN] __attribute__((aligned(64))), kl_b[KN * KN] __attribute__((aligned(64)));
/* classic product: packed, 6 x 16 registers, no pairs; runs of 32 steps in float, their sums in double */
static __attribute__((noinline, target("avx2,fma"))) void kl_classic(const float *A, const float *B, float *C) {
    static float p[KN * KN] __attribute__((aligned(64))), s[6][16] __attribute__((aligned(64))); double t[6][16];
    for (int j = 0; j < KN; j += 16) for (int k = 0; k < KN; ++k) memcpy(p + j * KN + k * 16, B + k * KN + j, 64);
    for (int i = 0; i < KN; i += 6) { const int m = KN - i < 6 ? KN - i : 6; const float *a[6]; for (int r = 0; r < 6; ++r) a[r] = A + (i + (r < m ? r : 0)) * KN;
        for (int j = 0; j < KN; j += 16) { const float *b = p + j * KN; memset(t, 0, sizeof t);
            for (int k = 0; k < KN;) { const int z = k + 32;
#define R6_ R_(0) R_(1) R_(2) R_(3) R_(4) R_(5)
#define R_(r) __m256 u##r = _mm256_setzero_ps(), v##r = u##r;
                R6_
#undef R_
#define R_(r) { const __m256 w = _mm256_broadcast_ss(a[r] + k); u##r = _mm256_fmadd_ps(w, x, u##r); v##r = _mm256_fmadd_ps(w, y, v##r); }
                for (; k < z; ++k, b += 16) { const __m256 x = _mm256_load_ps(b), y = _mm256_load_ps(b + 8); R6_ }
#undef R_
#define R_(r) _mm256_store_ps(s[r], u##r); _mm256_store_ps(s[r] + 8, v##r);
                R6_
                for (int r = 0; r < 6; ++r) for (int x = 0; x < 16; ++x) t[r][x] += s[r][x]; }
            for (int r = 0; r < m; ++r) for (int x = 0; x < 16; ++x) C[(i + r) * KN + j + x] = (float)t[r][x]; } }
}
/* |row sums of A|, |column sums of B| as the kernel forms them (pairs k, k + 8 for k < 64), and the largest ones */
static __attribute__((noinline, target("avx2,fma"))) void kl_sums(const float *A, const float *B, float *r, float *c, float *R, float *S) {
    memset(c, 0, KN * 4); *R = *S = 0;
    for (int i = 0; i < KN; ++i) { const float *a = A + i * KN, *b = B + i * KN; __m256 s = _mm256_setzero_ps(); float t[8], v = 0;
        for (int h = 0; h < KN / 2; h += 16) s = _mm256_fmadd_ps(_mm256_loadu_ps(a + h), _mm256_loadu_ps(a + h + 8), s);
        _mm256_storeu_ps(t, s); for (int k = 0; k < 8; ++k) v += t[k];
        r[i] = v < 0 ? -v : v; *R = r[i] > *R ? r[i] : *R;
        if (!(i & 72)) for (int j = 0; j < KN; ++j) c[j] += b[j] * b[j + 8 * KN]; }
    for (int j = 0; j < KN; ++j) { c[j] = c[j] < 0 ? -c[j] : c[j]; *S = c[j] > *S ? c[j] : *S; }
}
/* the test of the guard with all entries of C and the true maxima x, y of |A|, |B| */
static int kl_ok(const float *A, const float *B, const float *C, float x, float y) {
    float r[KN], c[KN], R, S, m = 0; kl_sums(A, B, r, c, &R, &S);
    for (int i = 0; i < KN * KN; ++i) { const float v = C[i] < 0 ? -C[i] : C[i]; m = v > m ? v : m; }
    return R + (S > m ? S : m) + 4 * (x * x + y * y) <= 48 * x * y;
}
__attribute__((noinline, used, visibility("hidden"))) void kl_late(const float *A, const float *B, float *C, int only) {
    if (A == kl_a) return; /* the evened copies: looked at below in any case */
    if (only) { float r[KN], c[KN], R, S; int n = 0; kl_sums(A, B, r, c, &R, &S); /* only a small sum: does its row or column hold entries of the usual size (not much smaller, nor larger with products that cancel)? */
        if (R > 1e-25f && R < 1e25f && S > 1e-25f && S < 1e25f) {
            for (int i = 0; i < KN; ++i) { if (r[i] * 65536 < R) { float m = 0; for (int k = 0; k < KN; ++k) { const float v = A[i * KN + k] * A[i * KN + k]; m = v > m ? v : m; } n += m * 100 < R || m > 4 * R; }
                if (c[i] * 65536 < S) { float m = 0; for (int k = 0; k < KN; ++k) { const float v = B[k * KN + i] * B[k * KN + i]; m = v > m ? v : m; } n += m * 100 < S || m > 4 * S; } }
            if (!n) { /*KQ*/ return; } } }
    /*KL*/
    unsigned f[KN], g[KN], t[KN], a = 0, b = 0, ra = ~0u, cb = ~0u; memset(g, 0, sizeof g); /* largest |entry| of each row of A and each column of B, as bits */
    for (int i = 0; i < KN; ++i) { unsigned m = 0; memcpy(t, A + i * KN, sizeof t); for (int j = 0; j < KN; ++j) { const unsigned u = t[j] & 0x7fffffffu; m = u > m ? u : m; } f[i] = m; a = m > a ? m : a; ra = m < ra ? m : ra; }
    for (int i = 0; i < KN; ++i) { memcpy(t, B + i * KN, sizeof t); for (int j = 0; j < KN; ++j) { const unsigned u = t[j] & 0x7fffffffu; g[j] = u > g[j] ? u : g[j]; } }
    for (int j = 0; j < KN; ++j) { b = g[j] > b ? g[j] : b; cb = g[j] < cb ? g[j] : cb; }
    float x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4);
    const int p = a >> 23, q = b >> 23; /* one size everywhere, only the samples or the sums were unusual: C stands */
    if (p - (int)(ra >> 23) < 3 && q - (int)(cb >> 23) < 3 && p > 80 && p < 170 && q > 80 && q < 170 && kl_ok(A, B, C, x, y)) return;
    /* rows of A and columns of B divided by their largest elements, less their means: a_ik = f_i (x_ik + u_i), b_kj = g_j (y_kj + v_j), so c_ij = f_i g_j (sum of x y + u_i sum of y + v_j (sum of x + K u_i)). Balancing:
     * Higham; first used here by isultanov (#29169, MIT). Not finite, near the ends of the range, or large sums again: classic product */
    float F[KN], G[KN], r[KN], h[KN], u[KN], w[KN], v[KN], z[KN]; int k = 1;
    for (int i = 0; i < KN; ++i) { memcpy(F + i, f + i, 4); memcpy(G + i, g + i, 4); k &= f[i] < 250u << 23 && (!f[i] || f[i] > 27u << 23) && g[i] < 250u << 23 && (!g[i] || g[i] > 27u << 23); v[i] = z[i] = 0; }
    if (k) {
        for (int i = 0; i < KN; ++i) { r[i] = f[i] ? 1 / F[i] : 0; h[i] = g[i] ? 1 / G[i] : 0; }
        for (int i = 0; i < KN; ++i) { const float *c = A + i * KN, *d = B + i * KN, e = r[i]; float *o = kl_a + i * KN, s = 0, n = 0;
            for (int j = 0; j < KN; ++j) v[j] += d[j] * h[j];
            for (int j = 0; j < KN; ++j) s += c[j] * e;
            s /= KN; for (int j = 0; j < KN; ++j) { const float l = c[j] * e - s; o[j] = l; n += l; }
            u[i] = s; w[i] = n + KN * s; }
        for (int j = 0; j < KN; ++j) v[j] /= KN;
        for (int i = 0; i < KN; ++i) { const float *d = B + i * KN; float *o = kl_b + i * KN; for (int j = 0; j < KN; ++j) { const float l = d[j] * h[j] - v[j]; o[j] = l; z[j] += l; } }
        kl_fast(kl_a, kl_b, C, KN, KN, KN);
        if (kl_ok(kl_a, kl_b, C, 1, 1)) { /* the size to compare with is that before the means were taken out: 1 */
            for (int i = 0; i < KN; ++i) { float *c = C + i * KN; const float s = u[i], n = w[i]; const double e = F[i]; for (int j = 0; j < KN; ++j) c[j] = (float)((c[j] + s * z[j] + n * v[j]) * (e * G[j])); } return; }
    }
    kl_classic(A, B, C);
}
