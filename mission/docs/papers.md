# The eight papers you sent (December 30, 02:30 UTC), checked against the judge

The judge times one FP32 product per call, single-threaded, on Zen 3, with any finite input, readable C only.
I read the two with the largest claims at the source (Springer, arXiv). The others are well-known papers that I describe from
what is known of them; I did not open them again.

| Paper | What it gives | Here |
|---|---|---|
| Schwartz, Toledo, Vaknin, Wiernik, Alternative basis matrix multiplication is fast and stable, Numer. Math. 2026 | Leading coefficient 5 instead of Winograd's 6, first error bound; timed in parallel FP64 with MKL at the leaves, 4096 to 8192 | Same products as the entries' Winograd recursion; measured below, at most about 0.4% at 2048 |
| Carneiro et al., LP-GEMM, arXiv 2604.04599 (2026) | 2.25x over OpenBLAS for chains of dependent products, by not repacking between them | Nothing: the judge times one product per call, and the entries pack once inside it |
| Pebbling game and alternative basis, SIAM 2023 | Memory schedules for the recursion | Points the right way (writes are the cost, see below); the entries already stream each sum once and searched their buffer order |
| Huang et al., Strassen's algorithm reloaded, SC16 | Sums folded into the packing, no extra workspace | Already in the entries: the last two levels form their sums inside the leaf packing |
| Benson and Ballard, practical fast matrix multiplication, 2014 | Best scheme depends on shape | Boards are fixed squares; the General board's shapes are too small for fast schemes |
| Ballard et al., improving the stability of fast matrix multiplication, 2016 | Diagonal scaling | Already in the 2048 entry (balancing after Higham); timed inputs are even, so no speed change |
| Ballard et al., graph expansion and communication costs, 2012 | Lower bounds on data movement | No algorithm; agrees with the measurement below |
| LIBXSMM, SC16 | Kernels generated at run time | Barred: entries must be readable C without machine code; the entries are already kernels made for one size |
| AlphaTensor, Nature 2022 | New schemes found by search | Its 47-product 4 x 4 scheme holds only modulo 2, so it is wrong for real numbers; schemes over the reals: see algebra.md |
| Randomized low rank (in the table) | Approximate products | Barred: the product must be computed for any input |

## The alternative basis, measured (search/altbasis_passes.py, bench/sumpass.c, bench/ab.sh)
1. The alternative basis forms exactly the 7^L products of the Winograd recursion it is derived from (U = U_core phi,
   V = V_core psi, W = nu^-1 W_core, checked exactly; full products with 1 to 3 levels exact on integer matrices).
   Only the order of the additions changes: each basis change is done once per level on the whole matrix.
2. So a pass that forms several levels at once writes the same 7^k - 3^k operand blocks either way.
3. In the 2048 entry's pass layout, with the basis changes folded into its first pass, it would write 4 MB less and read
   4 MB less per side (212 against 196 chunks of 256 x 256 written, 128 against 112 read).
4. On 2 Zen 3 machines (EPYC 7763), the entry's level-2 pass with streamed stores takes 1.10 ms for 6 passes with
   Winograd's 4 sums and 0.84 ms with the core's 3. The controls show why: 4 additions with 3 writes take 0.83 ms, and 3
   additions with 4 writes 1.10 ms. Additions are free; each MB written costs about 43 microseconds.
5. Our 2048 call takes 97.1 to 98.4 ms there, so 8 MB fewer writes are worth about 0.35 ms, or 0.4%. That is an upper bound:
   it assumes the first pass can take four quarters instead of three at no cost, and the output side gains nothing (doing its
   basis change at every node costs Winograd's 7 additions; doing it once needs an extra pass over C).
6. To get it, every hand-tuned pass of the 2048 entry would be rewritten, its rounding changes, and its accuracy guards
   would be fitted again. We already lead 2048 by about 0.4%, and the site's runs swing by 2 to 6%, so I did not do it.
   At 1024 the gain is smaller (fewer levels) and the file has 17 bytes left under the size limit.

For your optimization framing (cost = a R + b additions + c memory traffic + d error): on this chip b is about 0 and c
decides the sum passes; R is fixed by the leaves, and those already run within a few percent of the chip's limits.

## Built and timed (December 30, after your go-ahead)
The level-2 part of the alternative basis is now in bench/variants/ours_2048_v7.c. Two choices kept the change small: the basis
changes are made where a row of the first pass already holds both quarters (A: S1 = a21 + a22 replaces a21; B: T1 = b12 - b11
replaces b12, both inside one row), and only the three level-2 sum passes per side that the entry runs get the 3-sum core; the
seventh product (special) and the leaves are unchanged. It is correct (all accuracy tests above pass) and writes 6 MB less per
call, but on 4 Zen 3 machines it is 0.17% slower on average: the first pass now handles both halves of a row at once, with 8 load
and 8 store streams instead of 4, and that costs more than the saved writes (the A side alone is -0.07%, the B side alone -0.23%).
So the measured part of the cost function also has a term for the number of memory streams, which the write count misses. Our
2048 file stays as it was. The timed search over the 32 kernel's instruction order found nothing either (ablation.md).
