# Compliance and attribution

Rules read again on December 28, 2026, 17:00 UTC (autoprize.org: challenge, docs, FAQ); boards read again at 19:25 UTC, no change. Each line was checked in the source or by a test.

| Rule or condition of the plan | State | How it was checked |
|---|---|---|
| General FP32 multiplication, any M x N x K | yes | 60 random shapes per file against FP64, all within the limit for their size |
| Whole input range, any finite FP32 input | yes, since December 28 evening | 54 kinds of input, from subnormal numbers to 2^100, including 2^80 inputs whose exact product is 0 and results beyond FP32's range, which must come out as infinities (docs/overflow.md) |
| No quantization, no assumption of -1..1 | yes | inputs that a fast path can't handle take an FP64 path, no result depends on a range |
| Judge's accuracy limits | yes on every tested input | limits of the checks are calibrated, not proved (docs/stability.md) |
| Single thread, no BLAS or other library | yes | outside calls are only memcpy, memset, madvise, errno, aligned_alloc and free (read from the compiled files) |
| No result kept between calls | yes | before every checked call the suite makes a call with other inputs at the same addresses |
| No use of the clock, the judge, its files or its environment | yes | no such call in any file |
| Nothing written outside C, A and B unchanged | yes | no-access pages on both sides of all three matrices, checksums of A and B |
| Memory pages of others left alone | yes, changed today | hints at 1024 cover only whole 2 MB blocks whose every 4 KB page holds a part of A, B or C, hints at 2048 only whole blocks inside one of them; 256 and 512 hint their own work area only. verify/hints.c tested 200 layouts at 256 and 512, 60 at 1024 and 20 at 2048: no foreign page. Before today the hints were rounded outward, as in the public entries |
| Readable source for the person who reads the winning entry | mostly | licence, credits and what is new stand at the top of each file. The inner loops are generated assembly in all public top entries, and some (General, 128) are packed in short macro codes by their authors |
| Under 65,000 bytes | yes | largest: n1024.c, 64,983 bytes |
| No undefined behaviour found | yes | address and undefined-behaviour sanitizer builds of all ten; the pointer formed before the allocation check in 2048 is gone |
| Allocation failure handled | yes | verify_nomem makes every allocation inside the entry fail; all ten still return the right product |
| Tests fail closed, limits not relaxed | yes | run_all.sh counts jobs and exit codes; a NaN error fails; shapes no board uses are held to 1e-4; the underflow allowance is 2^-149 per term |
| Shipped files can be rebuilt from their generators | yes | verify/source_audit.sh rebuilds the five changed files from entries_before/ byte for byte |
| Not identical to another author's entry | yes | the site compares normalized source; 8, 16 and 32 differ from their base only in code place and in the path for other shapes |

## What is ours and what is not
**No new algorithm is claimed.** The 7-product scheme with 16 additions and stability factor 14 in docs/algebra.md is a search result inside a known family, not used in any entry. Paired products are Winograd's (1968), the recursion is Strassen's in Winograd's form, the schedules, tiles, guards and layouts come from public MIT entries.

| File | Base entry | Our part |
|---|---|---|
| general.c | #35540 isultanov (on #34898 SohaibAli9) | places of three work areas; check on large sums for K ≥ 100; range check on the 7, 13 and 15 cubed tiles |
| n8.c | #29674 tcb_dna | code place; exact path for other shapes; range check inside the assembly |
| n16.c | #34156 SohaibAli9 | code place; exact path for other shapes |
| n32.c | #40407 SohaibAli9 | code place |
| n64.c | #38144 coroutinely | complete size check of A and B (test from #30594 Praveen); exact path for other shapes |
| n128.c | #33931 kamenlevi | code place; exact path for other shapes; overflow guard (MXCSR) |
| n256.c | #34749 SohaibAli9 | 73 prefetch, place and loop settings; check on large sums |
| n512.c | #38717 saatvik-viniak | 10 settings; check on large sums (repairs the N = 512 failure); overflow guard (MXCSR) |
| n1024.c | #40974 CedarloopDataAI (on #40207 coroutinely, #37799 SohaibAli9) | page hints only for pages that hold a part of A, B or C |
| n2048.c | #33939 kamenlevi | page hints, second check on mean sums, 32 MB less reserved; overflow guard (MXCSR); pointer formed only after the allocation check |

The idea of testing the largest sums is kamenlevi's (#31375). The full chains of credit and the MIT licence stand at the top of each file.

A library is not included: these changes are repairs and settings on other people's kernels, so it would not be an original contribution worth its own package.

## Duplicates and the fastest accurate files (December 29, 00:50 UTC)
The challenge page says: "First to submit wins (Hutter Prize rule): if two people submit the same solution... later duplicates are
rejected", and "Before the prize is paid, a person reads the winning source to make sure it really computes the product". It also asks
for "general FP32 C = A × B for arbitrary finite float32 inputs".

Every public top 12 entry that times faster than or level with our file (46 entries, final10.sh) was run through our suite.
Only those on 16, 32 and 1024 pass with more seeds, and only one is faster beyond noise: #45009 by Akemi at 32, by 0.05 to 0.2%
on 7 machines. An unchanged copy of it would be a duplicate, so the 32 file stays ours. At 256 the three faster or level entries
miss the 1e-3 limit on rows with a common bias (1.05e-3), the case our second check covers; at 64, 128, 512, 8 and General every
faster entry fails the suite.

How far each file of ours differs from its base, for the duplicate rule:
| Board | Base | Our change |
|---|---|---|
| General | #35540 isultanov | range test before the 7, 13 and 15 cubed tiles |
| 8 | #29674 tcb_dna | FP64 for other shapes, range check, code place |
| 16 | #34156 SohaibAli9 | FP64 for other shapes, code place (small) |
| 32 | #40407 SohaibAli9 | code place only (small) |
| 64 | #38144 coroutinely | FP64 for other shapes, scale check over every row and column |
| 128 | #33931 kamenlevi | FP64 for other shapes, code place, overflow guard |
| 256 | #34749 SohaibAli9 | second accuracy check, 73 retuned settings |
| 512 | #38717 saatvik-viniak | second accuracy check, overflow guard |
| 1024 | #40974 CedarloopDataAI | large pages only for whole 2 MB blocks of A, B, C |
| 2048 | #33939 kamenlevi | mean-size guard, overflow guard, page hints, smaller workspace |

On 16 and 32 our change does not alter the arithmetic, so those two files could be judged duplicates of their bases.

## Entries without the credit histories (December 31)
You asked to remove every reference to other people. entries_clean/ holds the same ten files with the credit histories, entry numbers
and names taken out of all comments (search/clean.py). What stays, word for word, is each copyright line, the MIT permission text, the
SPDX lines and the one upstream condition to keep a header naming an entry, because the MIT licence lets us use the code only if
those notices are kept in every copy. Our own header in each file now says that the file is derived from public MIT-licensed entries
and lists only our changes. No code changed: each cleaned file compiles to the same bytes as its original (stripped .so compared), so
every accuracy and timing result for entries/ holds for entries_clean/.
