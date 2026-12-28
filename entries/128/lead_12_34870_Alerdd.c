/*! Changes by Alerdd: autoprize #30481 (kamenlevi, MIT), matrix kernel unchanged, with the check of #30557 (huangrb2007 and Qwen4, MIT, after #29683:
 * row sums against column sums) and with the first members of all pairs of A and B checked as well. */
/*! kamenlevi, 26 December 2026: rows. Which row of B (column of A) each step of the 2x32 tile uses, the place of every packed vector, and the instruction order again, chosen by timing (same arithmetic); packed panel, row sums and column sums at other places of the scratch block. */
/*! Changes by kamenlevi, December 2026: instruction order and registers from a timing search on Zen 3, same arithmetic. Direct source: autoprize #26741 by tcb_dna, MIT. */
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
/*! Derived from autoprize entry #13816 by apullin (apullin-n128-c6a-s4-6882), the n=128 #2 on 2026-12-15,
 * MIT-licensed public entry. Kernels derived from it must keep
 * a header naming entry #13816 by apullin. */
/*! tcb_dna: changed from the entry above: instruction order of the main tile,
 * place of each vector in the packed B,
 * the start of the next tile mixed into the last group, one load for both row sums. Found by a timing search on Zen 3, arithmetic unchanged.
 * B is now packed by two passes of four rows by 16 columns each, instead of one pass of two rows by 32,
 * and the packed panel starts at a fixed distance from the B columns of its panel (tcb_dna).
 * This version: new instruction order, searched by timing whole calls; the scratch block is chosen from the addresses of A, B and C, no clock and no state between calls; fixed registers for the pointers (tcb_dna).
 * Register reuse in this tile was also studied in entry #16887 by Lexovian.
 * The tile change started from the leaf of entry #24930 by SohaibAli9. */
/*! SPDX-License-Identifier: MIT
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
/*! The scratch holds the row sums, the column sums and one packed panel,
 * 24 KiB inside one block of 32 KiB. A block is described by the bits
 * 15..18 XOR 20..23 of its address. A, B and C touch at most three
 * blocks each, so at most nine of the sixteen values are taken: use the
 * first scratch block with a value that none of them has.
 * The choice depends on the addresses only: no clock is read and nothing
 * is kept between calls. */
/*! The values of the blocks that a matrix of 64 KiB touches, one bit each. */
/*! Descend in four-row groups, prefetch distance 8 rows (apullin w89). */
/*! Consume one packed group per step.
 * For k = 16*b + q, use k and k+8 as a pair and k+64 and k+72 directly. */
/*! Four rows by 16 columns: pack half a panel of B while it computes the first four rows,
 * twice per panel. Each line of B is read in one pass only. The eight sums and both eta
 * sums stay in registers. s0..s7 are the places of the eight vectors in the packed group. */
/*! Set gc ahead of tile entry to keep the packed loop aligned. */
/*! addq $4096, bp */
/*! addq $-12288, bp */
/*! Use streaming stores only for complete aligned cache lines. */
/*! One-letter macros: M fused multiply-add, A add, S subtract, B broadcast, L/U aligned/unaligned move, N negative fused multiply-add,
 * P multiply, E broadcast pair, H shuffle, T/W prefetch; then encoding length (3 vex3, 4 disp32) and operand kinds. */
#include <stddef.h>
#if defined(__ELF__) && defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__BMI__) && defined(__BMI2__)
__asm__(
".text\n.globl kl_fast\n.type kl_fast,@function\n.macro Axxx a,b,c\nvaddps %xmm\\a,%xmm\\b,%xmm\\c\n.endm\n.macro Ayyy a,b,c\nvaddps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro Bdiy a,b\nvbroadcastss \\a(%rdi),%ymm\\b\n"
".endm\n.macro Bdxy a,b\nvbroadcastss \\a(%rdx),%ymm\\b\n.endm\n.macro Ediy a,b\nvbroadcastsd \\a(%rdi),%ymm\\b\n.endm\n.macro Laxy a,b\nvmovaps \\a(%rax),%ymm\\b\n.endm\n.macro Lcxy a,b\nvmovaps \\a(%rcx),%ymm\\b\n"
".endm\n.macro Lxbx a,b\nvmovaps %xmm\\a,\\b(%rbx)\n.endm\n.macro Lyax a,b\nvmovaps %ymm\\a,\\b(%rax)\n.endm\n.macro Lycx a,b\nvmovaps %ymm\\a,\\b(%rcx)\n.endm\n.macro Lyy a,b\nvmovaps %ymm\\a,%ymm\\b\n"
".endm\n.macro Myyy a,b,c\nvfmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro Nbpyy a,b,c\nvfnmadd231ps \\a(%rbp),%ymm\\b,%ymm\\c\n.endm\n.macro Nyyy a,b,c\nvfnmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n"
".macro Pbpyy a,b,c\nvmulps \\a(%rbp),%ymm\\b,%ymm\\c\n.endm\n.macro T8 a\nprefetcht0 \\a(%r8)\n.endm\n.macro Tbp a\nprefetcht0 \\a(%rbp)\n.endm\n.macro Tdx a\nprefetcht0 \\a(%rdx)\n.endm\n.macro U8y a,b\n"
"vmovups \\a(%r8),%ymm\\b\n.endm\n.macro Ubpy a,b\nvmovups \\a(%rbp),%ymm\\b\n.endm\n.macro Uysi a,b\nvmovups %ymm\\a,\\b(%rsi)\n.endm\n.p2align 12;.skip 128,0x90\nL1080:\ntest %ecx,%ecx;.byte 0x0f,142;.long L1148-.-4\n"
"test %r8d,%r8d;setle %al;.byte 0x0f,142;.long L1148-.-4\npush %r15;push %r14;push %r13;push %r12;push %rbp;\nmovslq %r8d,%rbp;push %rbx;mov %rsi,%rbx;mov %rdx,%rsi;mov %ecx,%edx;test %r9d,%r9d;jg L10c4;movslq %ecx,%rdx;mov %rsi,%rdi;imul %rbp,%rdx;lea 0(,%rdx,4),%rcx;rep stos %al,%es:(%rdi);jmp L113d;L10c4:\n"
"\nmov %r8d,%ecx;mov %rdi,%r15;lea 0(,%rbp,4),%r13;movslq %r9d,%r12;shl $0x2,%rcx;xor %r11d,%r11d;xor %r10d,%r10d;mov %rcx,-8(%rsp);L10e4:\nmov -8(%rsp),%rcx;mov %rsi,%rdi;xor %eax,%eax;\nlea (%r15,%r11,4),%r14;mov %r14,-16(%rsp);rep stos %al,%es:(%rdi);xor %edi,%edi;L10fb:\n"
"mov -16(%rsp),%rax;lea (%rbx,%rdi,4),%r14;vmovss (%rax,%rcx,4),%xmm0;xor %eax,%eax;L110b:\n\nvmovss (%r14,%rax,4),%xmm1;vfmadd213ss (%rsi,%rax,4),%xmm0,%xmm1;vmovss %xmm1,(%rsi,%rax,4);inc %rax;cmp %eax,%r8d;jg L110b;inc %rcx;add %rbp,%rdi;cmp %ecx,%r9d;jg L10fb;inc %r10d;add %r13,%rsi;\n"
"add %r12,%r11;cmp %r10d,%edx;jg L10e4;L113d:\npop %rbx;pop %rbp;pop %r12;pop %r13;pop %r14;pop %r15;ret;L1148:\nret;.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n\n.byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\nL1180:\npop %rax;pop %rbx;mov %r10,%rdx;pop %rbp;pop %r12;pop %r13;pop %r14;pop %r15;\n.byte 0xe9;.long L1080-.-4\n.byte 102,46,15,31,132,0,0,0,0,0\n"
".byte 15,31,0\n.skip 224,0x90\nL1280:\nmov %rsi,%r8;lea 8448(%rcx),%rax;mov %rdx,%rsi;lea 4480(%r8),%rdx;mov %rdi,%r9;lea 5120(%rcx),%rdi;add $0x740,%rcx;sub %rax,%rdx;and $0x1c0,%edx;add %rdx,%rax;mov %r9,%rdx;"
"Tdx 1024;Tdx 1536;Tdx 2048;Tdx 2560;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;Bdiy 12,14;Lyy 14,15;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;L1309:\nmov $0x4,%r9d;"
".byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,15,31,68,0,0\nL1320:\nBdxy 768,2;Bdxy 1792,3;U8y 32800,1;U8y 32768,0;Myyy 0,3,14;Myyy 1,3,15;T8 512;Bdxy 1280,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2;Lyax 0,-128;"
"U8y 0,4;Myyy 1,2,9;Lyax 1,-96;Myyy 1,3,13;Myyy 0,2,8;U8y 4096,1;Lyax 4,0;Lyax 1,32;Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4128,3;U8y 32,5;T8 5120;Lyax 3,-64;Nyyy 5,3,7;"
"Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1568,0;Lyax 5,96;Bdxy 1536,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 5,0,0;Ayyy 3,2,4;Myyy 4,0,15;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33792;Myyy 2,1,11;U8y 4096,1;"
"U8y 0,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1056,0;Bdxy 1024,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 36896,1;U8y 36864,0;Lyax 0,192;T8 37888;Bdxy 288,2;Myyy 1,2,9;Bdxy 1824,3;"
"Myyy 0,3,14;Myyy 1,3,15;Bdxy 800,3;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,224;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Myyy 0,2,8;Bdxy 772,2;Bdxy 1796,3;U8y 33312,1;U8y 33280,0;Myyy 0,3,14;Myyy 1,3,15;T8 1024;Bdxy 1284,3;"
"Myyy 0,2,10;Myyy 1,2,11;Bdxy 260,2;Lyax 0,384;Myyy 1,2,9;Lyax 1,416;U8y 512,4;Myyy 1,3,13;Myyy 0,2,8;U8y 4608,1;Lyax 4,512;Lyax 1,544;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;"
"U8y 4640,3;U8y 544,5;T8 5632;Lyax 3,448;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1572,0;Lyax 5,608;Bdxy 1540,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 516,4;Bdxy 548,0;"
"Ayyy 5,0,1;Ayyy 3,4,2;Myyy 2,1,11;T8 34304;U8y 4608,1;U8y 512,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1060,0;Bdxy 1028,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 37408,1;"
"U8y 37376,0;Lyax 0,704;T8 38400;Bdxy 292,2;Myyy 1,2,9;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,736;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;add $0x400,%r8;add $0x400,%rax;"
"add $0x8,%rdx;dec %r9d;.byte 0x0f,133;.long L1320-.-4\nadd $0x1000,%r8;add $0x20,%rdx;dec %r10d;.byte 0x0f,133;.long L1309-.-4\nAyyy 6,10,10;vmovntps %ymm10,512(%rsi);sub $0x4000,%rax;sub $0x8000,%r8;sub $0x100,%rdx;"
"Lycx 6,0;Lycx 7,32;Ayyy 6,8,8;vmovntps %ymm8,(%rsi);Ayyy 7,9,9;Ayyy 7,11,11;Ayyy 7,13,13;Ayyy 6,14,14;vmovntps %ymm9,32(%rsi);vmovntps %ymm11,544(%rsi);Ayyy 6,12,12;vmovntps %ymm12,1024(%rsi);vmovntps %ymm13,1056(%rsi);"
"Ayyy 7,15,15;vmovntps %ymm15,1568(%rsi);Bdiy 0,8;Lyy 8,9;vmovntps %ymm14,1536(%rsi);Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;Bdiy 12,14;Lyy 14,15;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;"
"L17ea:\nmov $0x4,%r9d;.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 15,31,68,0,0\nL1800:\nBdxy 768,2;Bdxy 1280,3;U8y 32864,1;U8y 32832,0;Myyy 0,3,12;Myyy 1,3,13;T8 576;Bdxy 1792,3;Myyy 0,2,10;Myyy 1,2,11;"
"Bdxy 256,2;Lyax 0,64;Myyy 1,2,9;U8y 64,4;Lyax 1,-32;Myyy 1,3,15;Myyy 0,2,8;U8y 4160,1;Lyax 4,128;Lyax 1,352;Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4192,3;U8y 96,5;"
"T8 5184;Lyax 5,320;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1056,0;Lyax 3,160;Bdxy 1024,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;"
"T8 33856;Myyy 2,1,11;U8y 64,1;U8y 4160,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1568,0;Bdxy 1536,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 36960,1;U8y 36928,0;Lyax 0,256;"
"T8 37952;Bdxy 288,2;Myyy 1,2,9;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 800,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,288;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 772,2;Bdxy 1284,3;U8y 33376,1;U8y 33344,0;"
"Myyy 0,3,12;Myyy 1,3,13;T8 1088;Bdxy 1796,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 260,2;Lyax 0,576;Myyy 1,2,9;U8y 576,4;Lyax 1,480;Myyy 1,3,15;Myyy 0,2,8;U8y 4672,1;Lyax 4,640;Lyax 1,864;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;"
"Myyy 0,3,14;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4704,3;U8y 608,5;T8 5696;Lyax 5,832;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1060,0;Lyax 3,672;Bdxy 1028,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;"
"Ayyy 5,0,0;Myyy 4,0,13;Bdxy 516,4;Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 34368;Myyy 2,1,11;U8y 576,1;U8y 4672,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1572,0;Bdxy 1540,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;"
"Myyy 2,0,14;Myyy 3,5,15;U8y 37472,1;U8y 37440,0;Lyax 0,768;T8 38464;Bdxy 292,2;Myyy 1,2,9;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,800;Bdxy 1828,3;Myyy 0,3,14;"
"Myyy 1,3,15;add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d;.byte 0x0f,133;.long L1800-.-4\nadd $0x1000,%r8;add $0x20,%rdx;dec %r10d;.byte 0x0f,133;.long L17ea-.-4\nsub $0x4000,%rax;add $0x700,%rdx;"
"Lycx 6,64;Lycx 7,96;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11;Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 7,15,15;vmovntps %ymm8,64(%rsi);vmovntps %ymm9,96(%rsi);vmovntps %ymm10,576(%rsi);vmovntps %ymm11,608(%rsi);"
"Ayyy 6,12,12;vmovntps %ymm12,1088(%rsi);Tdx 1536;vmovntps %ymm14,1600(%rsi);Bdiy 16,7;vmovntps %ymm13,1120(%rsi);vmovntps %ymm15,1632(%rsi);Bdiy 20,3;mov $0x4,%r10d;add $0x10,%rdi;add $0x800,%rsi;Lcxy 32,1;"
"mov $0x3e,%r9d;Lcxy 0,0;Ayyy 1,7,9;Ayyy 0,3,12;Ayyy 1,3,13;Tdx 1024;Lcxy 64,1;Ayyy 1,7,10;Lcxy 96,2;Ayyy 1,3,14;Ayyy 2,7,11;Ayyy 0,7,8;Ayyy 2,3,15;.byte 0xe9;.long L1d90-.-4\n.byte 235,122\n.byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 144\nL1d80:\n.byte 144\n.byte 144\n.byte 144\n"
".byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\nL1d90:\nBdxy 256,0;Bdxy 768,1;L1da2:\nBdxy 32,2;Bdxy 0,3;Laxy -32,5;"
"Laxy -128,6;Bdxy 544,4;Laxy -96,7;Myyy 6,0,8;Myyy 6,1,12;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 32,6;Laxy 64,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 0,7;Ayyy 7,2,5;Ayyy 7,4,1;Bdxy 512,7;"
"Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy -64,0;Ayyy 0,3,1;Laxy 96,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 288,1;Myyy 0,6,13;Laxy 288,6;Bdxy 800,0;Laxy 256,5;Myyy 5,0,14;Myyy 5,1,10;Laxy 192,5;"
"Myyy 6,1,11;Myyy 6,0,15;Laxy 224,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 128,6;Laxy 352,1;Ayyy 6,4,5;Ayyy 6,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 320,6;Laxy 160,0;Ayyy 0,7,7;Ayyy 0,3,3;"
"Ayyy 6,2,2;Bdxy 260,0;Myyy 1,5,14;Ayyy 6,4,4;Bdxy 772,1;Myyy 3,2,11;Myyy 7,4,15;Bdxy 36,2;Bdxy 4,3;Bdxy 548,4;Laxy 480,5;Laxy 384,6;Myyy 6,1,12;Myyy 5,1,15;Laxy 416,7;Myyy 7,1,13;Myyy 7,0,9;Myyy 6,0,8;"
"Laxy 544,6;Laxy 576,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 512,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 516,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 448,0;Ayyy 0,3,1;Laxy 608,5;Ayyy 5,4,6;Ayyy 5,2,5;"
"Myyy 1,5,9;Ayyy 0,7,0;Bdxy 292,1;Myyy 0,6,13;Laxy 768,5;Bdxy 804,0;Myyy 5,1,10;Myyy 5,0,14;Laxy 800,6;Laxy 704,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 736,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 640,0;"
"Laxy 864,1;Ayyy 1,3,6;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,7,1;Myyy 6,0,10;Laxy 832,6;Laxy 672,0;Ayyy 0,3,3;Ayyy 6,2,2;Myyy 1,5,14;Ayyy 0,7,7;Bdxy 264,0;Bdxy 776,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 40,2;"
"Bdxy 8,3;Bdxy 552,4;Laxy 992,5;Laxy 896,6;Laxy 928,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1056,6;Laxy 1088,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1024,1;Ayyy 1,2,5;"
"Ayyy 1,4,1;Bdxy 520,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 960,0;Ayyy 0,3,1;Laxy 1120,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,5;Bdxy 296,1;Myyy 5,6,13;Laxy 1280,5;Bdxy 808,0;Myyy 5,1,10;Myyy 5,0,14;"
"Laxy 1312,6;Laxy 1216,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 1248,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 1152,0;Laxy 1376,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 1344,6;Ayyy 6,2,2;"
"Laxy 1184,0;Ayyy 0,3,3;Ayyy 0,7,7;Bdxy 276,0;Myyy 1,5,14;Bdxy 788,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 44,2;Bdxy 12,3;Bdxy 556,4;Laxy 2528,5;Laxy 2432,6;Laxy 2464,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;"
"Myyy 7,1,13;Myyy 7,0,9;Laxy 1568,6;Laxy 2624,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1536,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 524,7;Ayyy 6,7,6;Myyy 6,1,12;Myyy 0,5,8;Laxy 1472,0;Ayyy 0,3,1;Laxy 1632,5;"
"Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 300,1;Myyy 0,6,13;Bdxy 812,0;Laxy 1792,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 1728,5;Laxy 1824,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1760,6;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;"
"Myyy 5,0,12;Laxy 1664,0;Laxy 1888,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 1856,6;Laxy 1696,0;Ayyy 0,3,3;Ayyy 0,7,7;Ayyy 6,2,2;Bdxy 272,0;Myyy 1,5,14;Bdxy 784,1;Ayyy 6,4,4;Myyy 3,2,11;"
"Bdxy 48,2;Bdxy 16,3;Myyy 7,4,15;Bdxy 560,4;Laxy 2016,5;Laxy 1920,6;Laxy 1952,7;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Myyy 5,0,11;Myyy 6,1,12;Laxy 2080,6;Laxy 2112,7;Myyy 7,0,10;Myyy 7,1,14;Ayyy 6,3,0;"
"Laxy 2048,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 528,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 1984,0;Ayyy 0,3,1;Laxy 2144,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 304,1;Myyy 0,6,13;Bdxy 816,0;Laxy 2304,5;"
"Myyy 5,1,10;Myyy 5,0,14;Laxy 2240,5;Laxy 2336,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 2272,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2176,0;Ayyy 0,4,5;Ayyy 0,2,0;Laxy 2400,1;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;"
"Laxy 2368,6;Laxy 2208,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 268,0;Myyy 1,5,14;Bdxy 780,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 52,2;Bdxy 20,3;Bdxy 564,4;Laxy 1504,5;Laxy 1408,6;Laxy 1440,7;Myyy 6,1,12;"
"Myyy 6,0,8;Myyy 7,1,13;Myyy 7,0,9;Laxy 2592,6;Laxy 1600,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,1,15;Myyy 5,0,11;Ayyy 6,3,0;Laxy 2560,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 532,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 2496,0;"
"Ayyy 0,3,1;Laxy 2656,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 308,1;Myyy 0,6,13;Bdxy 820,0;Laxy 2816,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2752,5;Laxy 2848,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 2784,6;Myyy 5,0,12;"
"Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2688,0;Laxy 2912,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2880,6;Laxy 2720,0;Ayyy 0,7,7;Ayyy 6,2,2;Ayyy 0,3,3;Bdxy 280,0;Myyy 1,5,14;Bdxy 792,1;"
"Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 60,2;Bdxy 28,3;Bdxy 572,4;Laxy 3040,5;Laxy 2944,6;Laxy 2976,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3616,6;Laxy 3136,7;Myyy 7,0,10;Myyy 7,1,14;"
"Myyy 5,0,11;Ayyy 6,3,0;Laxy 3584,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 540,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3520,0;Ayyy 0,3,1;Laxy 3680,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,5;Bdxy 312,1;Myyy 5,6,13;"
"Laxy 3328,6;Bdxy 824,0;Myyy 6,1,10;Myyy 6,0,14;Laxy 3264,5;Laxy 3360,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3296,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3712,0;Laxy 3936,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;"
"Ayyy 1,7,1;Myyy 6,0,10;Laxy 3904,6;Laxy 3744,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 284,0;Myyy 1,5,14;Bdxy 796,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;dec %r10d;.byte 0x0f,132;.long L2980-.-4\nBdxy 56,2;"
"Bdxy 24,3;Bdxy 568,4;Laxy 3552,5;Laxy 3456,6;Laxy 3488,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 7,0,9;Myyy 7,1,13;Myyy 5,1,15;Laxy 3104,6;Laxy 3648,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3072,1;Ayyy 1,2,5;"
"Ayyy 1,4,1;Bdxy 536,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3008,0;Ayyy 0,3,1;Laxy 3168,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 316,1;Myyy 0,6,13;Laxy 3840,5;Bdxy 828,0;Myyy 5,1,10;Myyy 5,0,14;"
"Laxy 3776,5;Laxy 3872,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3808,6;Myyy 5,0,12;Myyy 6,1,9;Myyy 6,0,13;Myyy 5,1,8;Laxy 3200,0;Laxy 3424,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 3392,6;Laxy 3232,0;"
"Ayyy 0,7,7;Ayyy 0,3,3;Myyy 1,5,14;Bdxy 832,1;Bdxy 320,0;add $0x40,%rdx;Ayyy 6,2,2;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;.byte 72,129,192,0,16,0,0\n.byte 0xe9;.long L1da2-.-4\n.byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 15,31,64,0\nL2980:\nLaxy 3104,2;Laxy 3488,3;Laxy 3648,4;Laxy 3552,5;Laxy 3456,6;Tdx 2368;Myyy 4,0,10;Myyy 5,1,15;Laxy 3072,7;Myyy 4,1,14;Myyy 5,0,11;Myyy 6,1,12;Myyy 3,1,13;Bdxy 568,4;Bdxy 56,5;Myyy 3,0,9;"
"Laxy 3168,1;Bdxy 536,3;Myyy 6,0,8;Ayyy 2,3,0;Ayyy 7,4,6;Myyy 0,6,12;Bdxy 24,0;Ayyy 2,0,6;Ayyy 7,5,2;Myyy 6,2,8;Laxy 3008,7;Ayyy 1,5,2;Ayyy 7,0,6;Myyy 6,2,9;Ayyy 7,3,2;Ayyy 1,4,6;Bdxy 828,7;Laxy 3776,1;"
"Myyy 1,7,12;Myyy 2,6,13;Laxy 3872,2;Bdxy 316,6;Myyy 2,7,15;Myyy 2,6,11;Laxy 3840,2;Myyy 1,6,8;Laxy 3808,1;vmovntps %ymm12,512(%rsi);Myyy 1,6,9;Myyy 1,7,13;vmovntps %ymm13,544(%rsi);vmovntps %ymm8,(%rsi);"
"Myyy 2,6,10;Myyy 2,7,14;Laxy 3200,1;Ayyy 1,5,6;Laxy 3424,2;Ayyy 2,0,7;Myyy 7,6,10;Laxy 3392,6;Ayyy 6,5,5;Laxy 3232,7;Ayyy 7,0,0;Myyy 0,5,11;vmovntps %ymm11,96(%rsi);Ediy 8,0;vmovntps %ymm10,64(%rsi);vmovntps %ymm9,32(%rsi);"
"Ayyy 6,4,5;Ayyy 2,3,6;Tdx 1856;Lcxy 96,2;Ayyy 7,3,3;Ayyy 1,4,7;vmovshdup %ymm0,%ymm4;Myyy 3,5,15;Lcxy 0,1;vmovsldup %ymm0,%ymm3;Lcxy 32,5;Lcxy 64,0;Ayyy 1,4,12;Ayyy 5,3,9;vmovntps %ymm15,608(%rsi);Ayyy 1,3,8;"
"Ayyy 5,4,13;Ayyy 2,4,15;Myyy 6,7,14;vmovntps %ymm14,576(%rsi);Ayyy 0,3,10;Ayyy 0,4,14;Ayyy 2,3,11;.byte 72,129,192,0,208,255,255\nadd $0x340,%rdx;add $0x8,%rdi;add $0x400,%rsi;mov $0x4,%r10d;dec %r9d;.byte 0x0f,133;.long L1d90-.-4\n"
"vzeroupper;ret;.byte 235,104\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 15,31,68,0,0\nL2c00:\nmov %rsi,%r8;lea 8448(%rcx),%rax;mov %rdx,%rsi;mov %rdi,%r9;lea 4480(%r8),%rdx;lea 5120(%rcx),%rdi;add $1856,%rcx;sub %rax,%rdx;and $0x1c0,%edx;add %rdx,%rax;mov %r9,%rdx;\n"
"Tdx 1024;Tdx 1536;prefetchw 2048(%rsi);prefetchw 2112(%rsi);prefetchw 2560(%rsi);prefetchw 2624(%rsi);Tdx 2048;Tdx 2560;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;Bdiy 12,14;Lyy 14,15;\nvxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;L2ca5:\n"
"mov $0x4,%r9d;.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,46,15,31,132,0,0,0,0,0\nL2cc0:\nBdxy 768,2;Bdxy 1792,3;\nU8y 32800,1;U8y 32768,0;Myyy 0,3,14;Myyy 1,3,15;T8 512;Bdxy 1280,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2;Lyax 0,-128;Myyy 1,2,9;U8y 0,4;Lyax 1,-96;Myyy 1,3,13;Myyy 0,2,8;U8y 4096,1;Lyax 4,0;Lyax 1,32;\n"
"Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4128,3;U8y 32,5;T8 5120;Lyax 3,64;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1568,0;Lyax 5,96;Bdxy 1536,2;\nAyyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33792;Myyy 2,1,11;U8y 4096,1;U8y 0,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1056,0;\n"
"Bdxy 1024,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 36896,1;U8y 36864,0;Lyax 0,192;T8 37888;Bdxy 288,2;Myyy 1,2,9;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 800,3;\nMyyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,224;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 772,2;Bdxy 1796,3;U8y 33312,1;U8y 33280,0;Myyy 0,3,14;Myyy 1,3,15;T8 1024;Bdxy 1284,3;Myyy 0,2,10;Myyy 1,2,11;\n"
"Bdxy 260,2;Lyax 0,384;Myyy 1,2,9;U8y 512,4;Lyax 1,416;Myyy 1,3,13;Myyy 0,2,8;U8y 4608,1;Lyax 4,512;Lyax 1,544;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4640,3;\nU8y 544,5;T8 5632;Lyax 3,576;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1572,0;Lyax 5,608;Bdxy 1540,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 516,4;Bdxy 548,0;\n"
"Ayyy 5,0,1;Ayyy 3,4,2;T8 34304;Myyy 2,1,11;U8y 4608,1;U8y 512,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1060,0;Bdxy 1028,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;\nU8y 37408,1;U8y 37376,0;Lyax 0,704;T8 38400;Bdxy 292,2;Myyy 1,2,9;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,736;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;\n"
"add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d;.byte 0x0f,133;.long L2cc0-.-4\nadd $0x1000,%r8;add $0x20,%rdx;dec %r10d;.byte 0x0f,133;.long L2ca5-.-4\nsub $0x4000,%rax;sub $0x8000,%r8;\nsub $0x100,%rdx;Lycx 6,0;Lycx 7,32;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11;Ayyy 6,12,12;Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 7,15,15;Uysi 8,0;Uysi 9,32;Uysi 10,512;Uysi 11,544;Uysi 12,1024;\n"
"Uysi 13,1056;Uysi 14,1536;Uysi 15,1568;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;Bdiy 12,14;Lyy 14,15;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;L318a:\n\nmov $0x4,%r9d;.byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 15,31,68,0,0\nL31a0:\nBdxy 768,2;Bdxy 1280,3;U8y 32864,1;U8y 32832,0;Myyy 0,3,12;Myyy 1,3,13;T8 576;Bdxy 1792,3;Myyy 0,2,10;Myyy 1,2,11;\nBdxy 256,2;Lyax 0,-64;Myyy 1,2,9;U8y 64,4;Lyax 1,-32;Myyy 1,3,15;Myyy 0,2,8;U8y 4160,1;Lyax 4,256;Lyax 1,288;Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4192,3;\n"
"U8y 96,5;T8 5184;Lyax 5,320;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1056,0;Lyax 3,352;Bdxy 1024,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 512,4;Bdxy 544,0;\nAyyy 5,0,1;Ayyy 3,4,2;T8 33856;Myyy 2,1,11;U8y 64,1;U8y 4160,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1568,0;Bdxy 1536,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 36960,1;\n"
"U8y 36928,0;Lyax 0,128;T8 37952;Bdxy 288,2;Myyy 1,2,9;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 800,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,160;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 772,2;\nBdxy 1284,3;U8y 33376,1;U8y 33344,0;Myyy 0,3,12;Myyy 1,3,13;T8 1088;Bdxy 1796,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 260,2;Lyax 0,448;Myyy 1,2,9;U8y 576,4;Lyax 1,480;Myyy 1,3,15;Myyy 0,2,8;U8y 4672,1;\n"
"Lyax 4,768;Lyax 1,800;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4704,3;U8y 608,5;T8 5696;Lyax 5,832;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1060,0;\nLyax 3,864;Bdxy 1028,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 516,4;Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 34368;Myyy 2,1,11;U8y 576,1;U8y 4672,2;Ayyy 2,4,4;Ayyy 1,0,0;\n"
"Myyy 4,0,10;Bdxy 1572,0;Bdxy 1540,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 37472,1;U8y 37440,0;Lyax 0,640;T8 38464;Bdxy 292,2;Myyy 1,2,9;Bdxy 1316,3;Myyy 0,3,12;\nMyyy 1,3,13;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,672;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d;.byte 0x0f,133;.long L31a0-.-4\n"
"\nadd $0x1000,%r8;add $0x20,%rdx;dec %r10d;.byte 0x0f,133;.long L318a-.-4\nsub $0x4000,%rax;add $0x700,%rdx;Lycx 6,64;Lycx 7,96;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11;Ayyy 6,12,12;Ayyy 7,13,13;\n"
"Ayyy 6,14,14;Ayyy 7,15,15;Uysi 8,64;Uysi 9,96;Uysi 10,576;Uysi 11,608;Uysi 12,1088;Uysi 13,1120;Uysi 14,1600;Uysi 15,1632;Bdiy 16,7;Bdiy 20,3;add $0x10,%rdi;add $0x800,%rsi;mov $0x4,%r10d;\nmov $0x3e,%r9d;Lcxy 0,0;Lcxy 32,1;Ayyy 0,3,12;Ayyy 1,7,9;Ayyy 1,3,13;Tdx 1024;Tdx 1536;prefetchw 2048(%rsi);prefetchw 2112(%rsi);prefetchw 2560(%rsi);prefetchw 2624(%rsi);Lcxy 64,1;Ayyy 1,7,10;\n"
"Lcxy 96,2;Ayyy 2,7,11;Ayyy 1,3,14;Ayyy 2,3,15;Ayyy 0,7,8;jmp L3710;.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n\n.byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n\n.byte 144\n.byte 144\n.byte 144\n.byte 144\n"
".byte 144\n.byte 144\n.byte 144\n.byte 144\n.byte 144\nL3710:\nBdxy 256,0;Bdxy 768,1;L3722:\nBdxy 32,2;Bdxy 0,3;Bdxy 544,4;Laxy -32,5;Laxy -128,6;Laxy -96,7;\nMyyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 32,6;Laxy -64,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 0,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 512,7;Ayyy 6,7,6;Myyy 0,5,8;\n"
"Myyy 6,1,12;Laxy 64,0;Ayyy 0,3,1;Laxy 96,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 288,1;Myyy 0,6,13;Bdxy 800,0;Laxy 128,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 192,5;Laxy 160,6;Myyy 6,1,11;\nMyyy 6,0,15;Laxy 224,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 256,0;Laxy 288,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 320,6;Laxy 352,0;Ayyy 0,7,7;Ayyy 0,3,3;\n"
"Ayyy 6,2,2;Bdxy 260,0;Myyy 1,5,14;Bdxy 772,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 36,2;Bdxy 4,3;Bdxy 548,4;Laxy 480,5;Laxy 384,6;Laxy 416,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;\n"
"Laxy 544,6;Laxy 448,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 512,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 516,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 576,0;Ayyy 0,3,1;Laxy 608,5;Ayyy 5,4,6;\nAyyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 292,1;Myyy 0,6,13;Bdxy 804,0;Laxy 640,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 704,5;Laxy 672,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 736,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;\n"
"Myyy 6,0,13;Laxy 768,0;Laxy 800,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 832,6;Laxy 864,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 264,0;Myyy 1,5,14;Bdxy 776,1;Ayyy 6,4,4;\nMyyy 3,2,11;Myyy 7,4,15;Bdxy 40,2;Bdxy 8,3;Bdxy 552,4;Laxy 992,5;Laxy 896,6;Laxy 928,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1056,6;Laxy 960,7;Myyy 7,0,10;Myyy 7,1,14;\n"
"Myyy 5,0,11;Ayyy 6,3,0;Laxy 1024,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 520,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 1088,0;Ayyy 0,3,1;Laxy 1120,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 296,1;\nMyyy 0,6,13;Bdxy 808,0;Laxy 1152,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 1216,5;Laxy 1184,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1248,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 1280,0;Laxy 1312,1;Ayyy 0,4,5;\n"
"Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 1344,6;Laxy 1376,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 268,0;Myyy 1,5,14;Bdxy 780,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 44,2;Bdxy 12,3;\nBdxy 556,4;Laxy 1504,5;Laxy 1408,6;Laxy 1440,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1568,6;Laxy 1472,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1536,1;Ayyy 1,2,5;\n"
"Ayyy 1,4,1;Bdxy 524,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 1600,0;Ayyy 0,3,1;Laxy 1632,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 300,1;Myyy 0,6,13;Bdxy 812,0;Laxy 1664,5;Myyy 5,1,10;\nMyyy 5,0,14;Laxy 1728,5;Laxy 1696,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1760,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 1792,0;Laxy 1824,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;\n"
"Laxy 1856,6;Laxy 1888,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 272,0;Myyy 1,5,14;Bdxy 784,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 48,2;Bdxy 16,3;Bdxy 560,4;Laxy 2016,5;Laxy 1920,6;Laxy 1952,7;\nMyyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 2080,6;Laxy 1984,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 2048,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 528,7;Ayyy 6,7,6;Myyy 0,5,8;\n"
"Myyy 6,1,12;Laxy 2112,0;Ayyy 0,3,1;Laxy 2144,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 304,1;Myyy 0,6,13;Bdxy 816,0;Laxy 2176,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2240,5;Laxy 2208,6;Myyy 6,1,11;\nMyyy 6,0,15;Laxy 2272,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2304,0;Laxy 2336,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2368,6;Laxy 2400,0;Ayyy 0,7,7;Ayyy 0,3,3;\n"
"Ayyy 6,2,2;Bdxy 276,0;Myyy 1,5,14;Bdxy 788,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 52,2;Bdxy 20,3;Bdxy 564,4;Laxy 2528,5;Laxy 2432,6;Laxy 2464,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;\nMyyy 7,0,9;Laxy 2592,6;Laxy 2496,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 2560,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 532,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 2624,0;Ayyy 0,3,1;Laxy 2656,5;\n"
"Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 308,1;Myyy 0,6,13;Bdxy 820,0;Laxy 2688,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2752,5;Laxy 2720,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 2784,6;Myyy 5,0,12;Myyy 5,1,8;\nMyyy 6,1,9;Myyy 6,0,13;Laxy 2816,0;Laxy 2848,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2880,6;Laxy 2912,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 280,0;Myyy 1,5,14;Bdxy 792,1;\n"
"Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 56,2;Bdxy 24,3;Bdxy 568,4;Laxy 3040,5;Laxy 2944,6;Laxy 2976,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3104,6;Laxy 3008,7;Myyy 7,0,10;\nMyyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3072,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 536,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3136,0;Ayyy 0,3,1;Laxy 3168,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;\n"
"Bdxy 312,1;Myyy 0,6,13;Bdxy 824,0;Laxy 3200,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 3264,5;Laxy 3232,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3296,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3328,0;Laxy 3360,1;\n"
"Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 3392,6;Laxy 3424,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 284,0;Myyy 1,5,14;Bdxy 796,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;dec %r10d;\n.byte 0x0f,132;.long L4300-.-4\n"
"Bdxy 60,2;Bdxy 28,3;Bdxy 572,4;Laxy 3552,5;Laxy 3456,6;Laxy 3488,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3616,6;Laxy 3520,7;Myyy 7,0,10;\nMyyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3584,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 540,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3648,0;Ayyy 0,3,1;Laxy 3680,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;\n"
"Bdxy 316,1;Myyy 0,6,13;Bdxy 828,0;Laxy 3712,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 3776,5;Laxy 3744,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3808,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3840,0;Laxy 3872,1;\n"
"Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 3904,6;Laxy 3936,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 320,0;Myyy 1,5,14;Bdxy 832,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;add $0x40,%rdx;\n.byte 72,129,192,0,16,0,0\n"
".byte 0xe9;.long L3722-.-4\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 15,31,64,0\nL4300:\nLaxy 3616,2;Laxy 3488,3;Laxy 3520,4;Laxy 3552,5;Laxy 3456,6;Tdx 2368;\nprefetchw 3072(%rsi);prefetchw 3136(%rsi);prefetchw 3584(%rsi);prefetchw 3648(%rsi);Myyy 4,0,10;Myyy 5,1,15;Laxy 3584,7;Myyy 4,1,14;Myyy 5,0,11;Myyy 6,1,12;Myyy 3,1,13;Bdxy 572,4;Bdxy 60,5;Myyy 3,0,9;\n"
"Laxy 3680,1;Bdxy 540,3;Myyy 6,0,8;Ayyy 2,3,0;Ayyy 7,4,6;Myyy 0,6,12;Bdxy 28,0;Ayyy 2,0,6;Ayyy 7,5,2;Myyy 6,2,8;Laxy 3648,7;Ayyy 1,5,2;Ayyy 7,0,6;Myyy 6,2,9;Ayyy 7,3,2;Ayyy 1,4,6;Bdxy 828,7;Laxy 3776,1;\n"
"Myyy 1,7,12;Myyy 2,6,13;Laxy 3744,2;Bdxy 316,6;Myyy 2,7,15;Myyy 2,6,11;Laxy 3712,2;Myyy 1,6,8;Laxy 3808,1;Uysi 12,512;Myyy 1,6,9;Myyy 1,7,13;Uysi 13,544;Uysi 8,0;Myyy 2,6,10;Myyy 2,7,14;Laxy 3840,1;\nAyyy 1,5,6;Laxy 3872,2;Ayyy 2,0,7;Myyy 7,6,10;Laxy 3904,6;Laxy 3936,7;Ayyy 6,5,5;Ayyy 7,0,0;Myyy 0,5,11;Ediy 8,0;Uysi 10,64;Uysi 11,96;Uysi 9,32;Ayyy 6,4,5;Ayyy 2,3,6;Tdx 1856;Lcxy 96,2;Ayyy 7,3,3;\n"
"Ayyy 1,4,7;Myyy 3,5,15;Lcxy 0,1;vmovshdup %ymm0,%ymm4;vmovsldup %ymm0,%ymm3;Lcxy 32,5;Lcxy 64,0;Ayyy 1,4,12;Ayyy 5,3,9;Uysi 15,608;Ayyy 1,3,8;Ayyy 5,4,13;Ayyy 2,4,15;Myyy 6,7,14;Uysi 14,576;\nAyyy 0,3,10;Ayyy 0,4,14;Ayyy 2,3,11;.byte 72,129,192,0,208,255,255\n"
"add $0x340,%rdx;add $0x8,%rdi;add $0x400,%rsi;mov $0x4,%r10d;dec %r9d;.byte 0x0f,133;.long L3710-.-4\nvzeroupper;ret;\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n"
".byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 102,102,46,15,31,132,0,0,0,0,0\n.byte 144\nkl_fast:\n.byte 243,15,30,250\nmov %rdx,%r10;mov %r8d,%eax;mov %r9d,%edx;push %r15;xor $0x80,%al;push %r14;\n"
"xor $0x80,%dl;push %r13;push %r12;push %rbp;push %rbx;mov %ecx,%ebx;or %edx,%eax;xor $0x80,%bl;sub $0x8,%rsp;mov %rdi,%r13;or %ebx,%eax;.byte 0x0f,133;.long L1180-.-4\nlea 32768(%r10),%rbp;\nmov %rsi,%r11;mov %rsi,%rax;mov $0x1,%r15d;shr $0x14,%rax;mov %rbp,%r14;shr $0xf,%r11;shr $0x14,%rbp;xor %eax,%r11d;shr $0xf,%r14;lea 65535(%r10),%r12;mov %r10,%rbx;xor %ebp,%r14d;and $0xf,%r11d;\n"
"mov %r10,%rbp;shr $0xf,%rbx;and $0xf,%r14d;shlx %r11d,%r15d,%edx;shr $0x14,%rbp;lea 32768(%rdi),%r8;bts %r14d,%edx;mov %r12,%r14;shr $0x14,%r12;xor %ebp,%ebx;shr $0xf,%r14;and $0xf,%ebx;\nlea 65535(%rdi),%rcx;mov %r13,%rax;xor %r12d,%r14d;lea 32768(%rsi),%rdi;shr $0xf,%rax;lea 65535(%rsi),%r9;and $0xf,%r14d;mov %rdi,%r11;shr $0x14,%rdi;shlx %r14d,%r15d,%r12d;shr $0xf,%r11;\n"
"bts %ebx,%r12d;mov %r13,%rbx;xor %r11d,%edi;shr $0x14,%rbx;and $0xf,%edi;xor %ebx,%eax;or %r12d,%edx;mov %r10,%r12;and $0xf,%eax;shlx %eax,%r15d,%ebp;lea D_bss+528383(%rip),%rax;bts %edi,%ebp;\nmov %r9,%rdi;shr $0x14,%r9;mov %rax,%r14;shr $0xf,%rdi;xor %edi,%r9d;lea 4096(%r13),%rdi;and $0xf,%r9d;bts %r9d,%ebp;mov %r8,%r9;shr $0x14,%r8;shr $0x14,%rax;shr $0xf,%r9;and $0xf,%eax;\n"
"and $0xfffffffffff80000,%r14;and $0x40,%r12d;or %edx,%ebp;mov %rcx,%rdx;shr $0x14,%rcx;xor %r9d,%r8d;shr $0xf,%rdx;and $0xf,%r8d;or %r14,%r12;xor %edx,%ecx;and $0xf,%ecx;shlx %ecx,%r15d,%ecx;\nbts %r8d,%ecx;or %ecx,%ebp;mov %ebp,%r8d;lea 63488(%r13),%rbp;not %r8d;tzcnt %r8d,%r15d;xor %r15d,%eax;shl $0xf,%eax;lea (%rax,%r12,1),%r11;lea 5616(%rax,%r12,1),%rbx;\n"
"vxorps %xmm12,%xmm12,%xmm12;vxorps %xmm13,%xmm13,%xmm13;vxorps %xmm14,%xmm14,%xmm14;vxorps %xmm15,%xmm15,%xmm15;\n.byte 102,102,46,15,31,132,0,0,0,0,0\nL4720:\nTbp -4096;Tbp -3904;Tbp -3584;Tbp -3392;Tbp -3072;Tbp -2880;Tbp -2560;Tbp -2368;Ubpy 0,0;vorps %ymm0,%ymm12,%ymm12;"
"Pbpyy 32,0,0;Ubpy 512,1;vorps %ymm1,%ymm13,%ymm13;Pbpyy 544,1,1;Ubpy 1024,2;vorps %ymm2,%ymm14,%ymm14;Pbpyy 1056,2,2;Ubpy 1536,3;vorps %ymm3,%ymm15,%ymm15;Pbpyy 1568,3,3;Ubpy 64,4;vorps %ymm4,%ymm12,%ymm12;vfnmsub231ps 96(%rbp),%ymm4,%ymm0;Ubpy 576,5;vorps %ymm5,%ymm13,%ymm13;vfnmsub231ps 608(%rbp),%ymm5,%ymm1;Ubpy 1088,6;vorps %ymm6,%ymm14,%ymm14;vfnmsub231ps 1120(%rbp),%ymm6,%ymm2;"
"Ubpy 1600,7;vorps %ymm7,%ymm15,%ymm15;vfnmsub231ps 1632(%rbp),%ymm7,%ymm3;Ubpy 128,4;vorps %ymm4,%ymm12,%ymm12;Nbpyy 160,4,0;Ubpy 640,5;vorps %ymm5,%ymm13,%ymm13;Nbpyy 672,5,1;Ubpy 1152,6;vorps %ymm6,%ymm14,%ymm14;Nbpyy 1184,6,2;Ubpy 1664,7;vorps %ymm7,%ymm15,%ymm15;Nbpyy 1696,7,3;Ubpy 192,4;vorps %ymm4,%ymm12,%ymm12;Nbpyy 224,4,0;Ubpy 704,5;vorps %ymm5,%ymm13,%ymm13;Nbpyy 736,5,1;"
"Ubpy 1216,6;vorps %ymm6,%ymm14,%ymm14;Nbpyy 1248,6,2;Ubpy 1728,7;vorps %ymm7,%ymm15,%ymm15;Nbpyy 1760,7,3;vunpcklps %ymm1,%ymm0,%ymm4;vunpckhps %ymm1,%ymm0,%ymm0;Ayyy 0,4,4;vunpcklps %ymm3,%ymm2,%ymm5;vunpckhps %ymm3,%ymm2,%ymm2;Ayyy 2,5,5;vshufps $0x44,%ymm5,%ymm4,%ymm6;"
"vshufps $0xee,%ymm5,%ymm4,%ymm4;Ayyy 4,6,6;vextractf128 $0x1,%ymm6,%xmm7;Axxx 7,6,6;Lxbx 6,0;sub $0x800,%rbp;sub $0x10,%rbx;cmp %rdi,%rbp;.byte 0x0f,135;.long L4720-.-4\nL48a0:\nUbpy 0,0;vorps %ymm0,%ymm12,%ymm12;Pbpyy 32,0,0;Ubpy 512,1;vorps %ymm1,%ymm13,%ymm13;"
"Pbpyy 544,1,1;Ubpy 1024,2;vorps %ymm2,%ymm14,%ymm14;Pbpyy 1056,2,2;Ubpy 1536,3;vorps %ymm3,%ymm15,%ymm15;Pbpyy 1568,3,3;Ubpy 64,4;vorps %ymm4,%ymm12,%ymm12;vfnmsub231ps 96(%rbp),%ymm4,%ymm0;Ubpy 576,5;vorps %ymm5,%ymm13,%ymm13;vfnmsub231ps 608(%rbp),%ymm5,%ymm1;Ubpy 1088,6;vorps %ymm6,%ymm14,%ymm14;Ubpy 128,4;vorps %ymm4,%ymm15,%ymm15;Nbpyy 160,4,0;vfnmsub231ps 1120(%rbp),%ymm6,%ymm2;"
"Ubpy 1152,6;vorps %ymm6,%ymm12,%ymm12;Ubpy 1600,7;vorps %ymm7,%ymm13,%ymm13;Ubpy 640,5;vorps %ymm5,%ymm14,%ymm14;Nbpyy 672,5,1;Nbpyy 1184,6,2;Ubpy 192,4;vorps %ymm4,%ymm15,%ymm15;vfnmsub231ps 1632(%rbp),%ymm7,%ymm3;Ubpy 1664,7;vorps %ymm7,%ymm12,%ymm12;Nbpyy 1696,7,3;Nbpyy 224,4,0;Ubpy 704,5;vorps %ymm5,%ymm13,%ymm13;Nbpyy 736,5,1;Ubpy 1216,6;vorps %ymm6,%ymm14,%ymm14;Nbpyy 1248,6,2;"
"Ubpy 1728,7;vorps %ymm7,%ymm15,%ymm15;Nbpyy 1760,7,3;vunpcklps %ymm1,%ymm0,%ymm4;vunpckhps %ymm1,%ymm0,%ymm0;Ayyy 0,4,4;vunpcklps %ymm3,%ymm2,%ymm5;vunpckhps %ymm3,%ymm2,%ymm2;Ayyy 2,5,5;vshufps $0x44,%ymm5,%ymm4,%ymm6;vshufps $0xee,%ymm5,%ymm4,%ymm4;"
"Ayyy 4,6,6;vextractf128 $0x1,%ymm6,%xmm7;Axxx 7,6,6;Lxbx 6,0;sub $0x800,%rbp;sub $0x10,%rbx;cmp %r13,%rbp;.byte 0x0f,131;.long L48a0-.-4\nvorps %ymm12,%ymm13,%ymm12;vorps %ymm14,%ymm15,%ymm14;vorps %ymm12,%ymm14,%ymm12;vmovaps %ymm12,firsts_A(%rip)\nlea 384(%r10),%rbp;lea 256(%r10),%r9;mov %r10,%rdx;lea 128(%r10),%r15;"
"and $0x3f,%r10d;lea 128(%rsi),%r14;mov %r9,(%rsp);lea 256(%rsi),%r12;lea 384(%rsi),%rbx;mov %r11,%rcx;mov %r13,%rdi;jmp .Lpanels128\n"
".macro CF first\n"
"vpcmpeqd %ymm5,%ymm5,%ymm5\n"
"vpsrld $1,%ymm5,%ymm5\n"
"vpand 1856(%r11),%ymm5,%ymm0\n"
"vpand 1888(%r11),%ymm5,%ymm1\n"
"vpand 1920(%r11),%ymm5,%ymm2\n"
"vpand 1952(%r11),%ymm5,%ymm3\n"
"vpmaxud %ymm0,%ymm1,%ymm0\n"
"vpmaxud %ymm2,%ymm3,%ymm2\n"
"vpmaxud %ymm0,%ymm2,%ymm4\n"
".if !\\first\n"
"vpmaxud firsts_A+32(%rip),%ymm4,%ymm4\n"
".endif\n"
"vmovdqa %ymm4,firsts_A+32(%rip)\n"
".endm\n"
".macro AllPanels fn\n"
"vzeroupper;call \\fn\nCF 1\n"
"mov %r11,%rcx;mov %r15,%rdx;mov %r14,%rsi;mov %r13,%rdi;call \\fn\nCF 0\n"
"mov (%rsp),%rdx;mov %r11,%rcx;mov %r12,%rsi;mov %r13,%rdi;call \\fn\nCF 0\n"
"mov %r11,%rcx;mov %rbp,%rdx;mov %rbx,%rsi;mov %r13,%rdi;call \\fn\nCF 0\n.endm\n"
".Lpanels128:\ntestl %r10d,%r10d;jne L4a80\nAllPanels L1280\nsfence\njmp .Lfinish128\n"
"L4a80:\nAllPanels L2c00\n"
".Lfinish128:\nmov %r11,%rax;vzeroupper;add $0x8,%rsp;pop %rbx;pop %rbp;pop %r12;pop %r13;pop %r14;pop %r15;ret\n"
".purgem CF\n.purgem AllPanels\n"
".bss\n.p2align 12\nD_bss:\n.zero 1052672\nfirsts_A:\n.zero 64\n.text\n\n\n\n\n\n"
);

#include <immintrin.h>
const float *kl_fast(const float *,const float *,float *,int,int,int);
extern __m256i firsts_A[2] __attribute__((visibility("hidden")));
static inline int balanced(const float *s){
    const __m256i mask=_mm256_set1_epi32(0x7fffffff);
    __m256i a=_mm256_setzero_si256(),b=a,c=a,d=a;
    for(int i=0;i<128;i+=32){
        const __m256i *u=(const __m256i*)(s+1280+i);
        a=_mm256_max_epu32(a,_mm256_and_si256(_mm256_load_si256(u),mask));
        b=_mm256_max_epu32(b,_mm256_and_si256(_mm256_load_si256(u+1),mask));
        c=_mm256_max_epu32(c,_mm256_and_si256(_mm256_load_si256(u+2),mask));
        d=_mm256_max_epu32(d,_mm256_and_si256(_mm256_load_si256(u+3),mask));
    }
    a=_mm256_max_epu32(_mm256_max_epu32(a,b),_mm256_max_epu32(c,d));
    b=_mm256_load_si256(firsts_A+1);
    __m256i u=_mm256_max_epu32(_mm256_unpacklo_epi64(a,b),_mm256_unpackhi_epi64(a,b));
    __m128i v=_mm_max_epu32(_mm256_castsi256_si128(u),_mm256_extracti128_si256(u,1));
    v=_mm_max_epu32(v,_mm_shuffle_epi32(v,177));
    unsigned x=(unsigned)_mm_cvtsi128_si32(v),y=(unsigned)_mm_extract_epi32(v,2);
    return x-y+0x02800000u<=0x05000000u&&x-0x12800000u<0x5a000000u;
}
/*! Alerdd: sums of products can cancel, so the first member of every pair (k & 8 zero, k < 64) of A and of B is checked too, one OR per vector (those of A in the row sums, which already load them):
 * an upper bound of the largest |x|. With 64 samples of A and of B as lower bounds of their largest |x|, |a1| <= 4 max|B| and |b1| <= 4 max|A|
 * bound every product a1 a2 and b1 b2 by 4 max|A| max|B|. */
static inline unsigned top8(__m256i m){
    __m128i v=_mm_max_epu32(_mm256_castsi256_si128(m),_mm256_extracti128_si256(m,1));
    v=_mm_max_epu32(v,_mm_shuffle_epi32(v,78));v=_mm_max_epu32(v,_mm_shuffle_epi32(v,177));return(unsigned)_mm_cvtsi128_si32(v);
}
static inline unsigned or8(__m256i m){
    __m128i v=_mm_or_si128(_mm256_castsi256_si128(m),_mm256_extracti128_si256(m,1));
    v=_mm_or_si128(v,_mm_shuffle_epi32(v,78));v=_mm_or_si128(v,_mm_shuffle_epi32(v,177));return(unsigned)_mm_cvtsi128_si32(v)&0x7fffffffu;
}
static inline unsigned some(const float*X){
    __m256i m=_mm256_setzero_si256();
    for(int i=0;i<8;++i)m=_mm256_max_epu32(m,_mm256_and_si256(_mm256_loadu_si256((const __m256i*)(X+i*2088)),_mm256_set1_epi32(0x7fffffff)));
    return top8(m);
}
#define OR_(v,p) v=_mm256_or_si256(v,_mm256_loadu_si256((const __m256i*)(p)))
static inline int pairs(const float*A,const float*B){
    __m256i e=_mm256_setzero_si256(),f=e,g=e,h=e;
    for(int q=0;q<8192;q+=2048)for(int j=q;j<q+1024;j+=64){
        OR_(e,B+j);OR_(f,B+j+8);OR_(g,B+j+16);OR_(h,B+j+24);OR_(e,B+j+32);OR_(f,B+j+40);OR_(g,B+j+48);OR_(h,B+j+56);
    }
    const unsigned P=or8(_mm256_load_si256(firsts_A)),Q=or8(_mm256_or_si256(_mm256_or_si256(e,f),_mm256_or_si256(g,h)));
    const unsigned la=some(A),lb=some(B);
    return P<0x7f800000u&&Q<0x7f800000u&&la>=0x20000000u&&lb>=0x20000000u&&P<=lb+0x01000000u&&Q<=la+0x01000000u;
}
#endif
static __attribute__((noinline,cold)) void plain(const float*A,const float*B,float*C,int M,int N,int K){
    for(int i=0;i<M;i++){
        float *c=C+(size_t)i*N;
        for(int j=0;j<N;j++) c[j]=0;
        for(int k=0;k<K;k++){
            float v=A[(size_t)i*K+k];const float*b=B+(size_t)k*N;
            for(int j=0;j<N;j++)c[j]+=v*b[j];
        }
    }
}
__attribute__((hot,aligned(64))) void challenge_gemm(const float*A,const float*B,float*C,int M,int N,int K){
    if(M<=0||N<=0)return;
#if defined(__ELF__) && defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__BMI__) && defined(__BMI2__)
    if(__builtin_expect(M==128&&N==128&&K==128,1)){
        const float *s=kl_fast(A,B,C,M,N,K);
        if(__builtin_expect(balanced(s)&&pairs(A,B),1))return;
    }
#endif
    plain(A,B,C,M,N,K);
}
