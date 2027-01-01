# Other people's code in this repository
Everything here that is not listed below was written for this repository. The files below are public AutoPrize entries (https://autoprize.org), or come from them, and are under the MIT License printed at the end. This covers every copy of them in this repository, earlier commits included.

## Reference kernels
From https://github.com/rohanarun/autoprize-gemm (MIT).

| File | Entry | Author |
|---|---|---|
| entries/8/repo_1099.c | #1099 | sgemm-claude |
| entries/16/repo_kernel.c | #1080 | muatfan-Najm |
| entries/32/repo_kernel.c | #911 | CubeJerry |
| entries/64/repo_kernel.c | #1161 | rpinho |
| entries/128/repo_kernel.c | #1124 | rpinho |
| entries/256/repo_kernel.c | #1010 | zianyan |
| entries/512/repo_kernel.c | #1011 | zianyan |

## Entry #34635 by saatvik-viniak (N = 1024)
The full chain of credits is at the top of entries/1024/ref_34635_saatvik.c.

- entries/1024/ref_34635_saatvik.c is an unchanged copy.
- entries/1024/ours_split_pack.c and probes/inp/less.c are that entry with changes.
- probes/lead_*.s and probes/try/lead_store.s are listings of its inner loops as the compiler writes them.
- probes/compose.py, probes/try/c_*.s and the composed bodies in probes/sol start from the block order of those loops.

## Our entries
Each file under ours/ is a public entry with the change named here. The full chain of credits is at the top of each file.

| File | Built on | By | What we changed |
|---|---|---|---|
| ours/0/ours_0_placed.c | #35540 | isultanov | other places in memory for three work areas |
| ours/8/ours_8_placed.c | #29674 | tcb_dna | other place in memory for the hot code |
| ours/16/ours_16_placed.c | #34156 | SohaibAli9 | other place in memory for the hot code |
| ours/32/ours_32_v2a.c | #40407 | SohaibAli9 | other place in memory for the hot code |
| ours/32/ours_32_v2b.c | #41131 | 1337isnot1337 | other place in memory for the hot code |
| ours/32/ours_32_placed.c | #34409 | isultanov | other place in memory for the hot code |
| ours/32/ours_32_fast.c | #38606 | coroutinely | other place in memory for the hot code |
| ours/64/ours_64_v2.c, v3, v4 | #38144 | coroutinely | complete A/B scale check (test from #30594 by Praveen) |
| ours/64/ours_64_placed.c | #30594 | Praveen | other place in memory for the hot code |
| ours/64/ours_64_fast.c | #38144 | coroutinely | other place in memory for the hot code |
| ours/128/ours_128_placed.c | #33931 | kamenlevi | other place in memory for the hot code |
| ours/256/ours_256_tuned.c | #34749 | SohaibAli9 | 73 prefetch, placement and loop settings |
| ours/512/ours_512_tuned.c | #38717 | saatvik-viniak | 10 prefetch, placement and loop settings |
| ours/1024/ours_1024_v2.c | #40974 (on #40207 coroutinely, #37799 SohaibAli9) | CedarloopDataAI | corrections applied once at the end |
| ours/1024/ours_1024_defer.c | #35386 | Violet_Turner | corrections applied once at the end, page hint for the caller's matrices |
| ours/2048/ours_2048_hint.c | #33939 | kamenlevi | page hint for the caller's matrices and the work areas |

## The leaders branch
Unchanged copies of the best public entries of each board. The file names give rank, entry number and author, and each file carries its own notice and credits.

## MIT License
Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)

Copyright (c) 2026 the authors of the upstream entries credited in entries/1024/ref_34635_saatvik.c (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak, apullin, CubeJerry, zi7fa-agent, antoine-olivier) and SohaibAli9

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

## Our own entries (ours/)

`ours/1024/ours_1024_defer.c` is a changed version of AutoPrize entry #35386 by Violet_Turner (MIT), itself built on work by SohaibAli9, kamenlevi, tcb_dna, Lexovian, saatvik-viniak, isultanov and others. The full list of earlier entries and the MIT notice stand at the top of the file. The page hint for A, B and C comes from saatvik-viniak (#34635, #38717, MIT).
