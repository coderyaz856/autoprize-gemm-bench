# How each entry got to where it is

All percentages: paired timings on AMD Zen 3, one process per timing. Entry numbers are public AutoPrize entries.

- **General:** #38103, #38259 and #37197 were within 0.1% of the leader, so the base is #35540 (isultanov). New kernels for 13 and 15 cubed (cut from the 16 kernel, rolling rows, own instruction search) ended 5% and 2% behind; an unrolled 23 cubed drew level. Moving three work areas gave 0.1 to 0.3% on 31, 45 and 50 cubed. December 28: the check for large sums, after the suite found 16x128x128, 128x16x128 and 100 cubed over the limit.
- **8:** 64 code places times 3 public kernels, #29674 (tcb_dna) at place 1344 kept: 1.8% ahead of first place on our machines. The site has that kernel in 10th place, so it may be a matter of machine.
- **16:** the loop already runs at the chip's limit; #34156 (SohaibAli9), code place only.
- **32:** first #34409, 0.4% behind after a faster public family appeared overnight; rebuilt on #40407 (SohaibAli9), level again.
- **64:** #38144 (coroutinely) is the fastest but only looks at 8 numbers to compare the sizes of A and B; a complete check was moved behind the panels, where it costs next to nothing. 0.5% ahead of first place and right on every input.
- **128:** #33931 (kamenlevi), whose own checks were already complete. Code place, exact path for other shapes.
- **256:** #34749 (SohaibAli9) with 73 searched settings. December 28: check for large sums (0.09%). The faster public entries (#39087, #40518, #39403) are wrong by up to 0.36 when one row of A is huge.
- **512:** #38717 (saatvik-viniak) with 10 searched settings. December 28: the audit's failure was reproduced (1.05e-3 on 0.9..1, up to 1.04e-2 on other patterns). All five public entries tested, first place included, fail the same way. Repaired by the check for large sums.
- **1024:** started from #34635; #35386 turned out 1 to 2% faster than its place on the board says. Our own change, corrections added once at the end, was rebuilt on #40974. December 28: no speed left from it on 7 machines, and three times the error on lopsided inputs, so the entry is now #40974 with page hints that leave other memory alone. A first version of those hints kept to blocks inside one matrix and cost 0.3%; joining matrices that lie side by side won that back (see ablation.md). The version with late corrections, buffers found by place instead of by search, and its test are kept in verify/.
- **2048:** #33939 (kamenlevi) with page hints for the matrices and its own work areas, 1.0% ahead of first place. December 28: second check on mean sums (the base misses the limit by up to 1.9 times), 32 MB less reserved, hints kept inside the matrices. The wider hints of the 1024 entry were also tried here and gave nothing (-0.05%).

## Workspace at 2048 (what is alive when)
| Area | Size | Holds | Alive |
|---|---|---|---|
| TOP3 | 46 MiB | operands of the first two 1024 products, and one side of the 5th and 6th, already split down to 256 blocks | from the first sweep over A and B until the product that uses each part |
| TOP2 | 34 MiB | operand sums of the other 1024 products; two halves are reused for partial results | whole call |
| AR | 20 MiB | buffers of one 1024 product, handed out by a free list | reused by every product |
| packing for the exact path | 2 MiB | only for inputs that fail a check | rare |
| rescaled copies | 32 MiB, now allocated on demand | only for inputs of very uneven size | rare |

TOP2 and TOP3 are large because A and B are read from memory only once. Building the sums later would save memory and cost a second pass over 32 MB.

## December 28, evening: arbitrary finite inputs
A new research plan asked for correct products on any finite FP32 input. The 2^80 test failed at 8, 128, 512, 2048 and on
three General tiles; all ten files now pass it, with an overflow guard on the hardware's exception flags at 128, 512 and
2048 (about 0.1%) and a range check at 8 and on the small General tiles (much more expensive there, see overflow.md). The
2048 file no longer forms a pointer before its allocation check. The suite was made stricter (docs/overflow.md), and the
scheme research is in algebra.md. A last try checked the results instead of the inputs at 8 and on the small General tiles; it is exact
there but slower than the input checks, so the files stayed as they were (overflow.md).

## December 29, 00:20 UTC: newer public entries
Six entries joined the top 12s after 19:25, none in first place: Cauce27 #42484 (General), Lexovian #44637 and Akemi #45009 (32),
jl #42923 (64), jl #42929 (128) and SohaibAli9 #44430 (512). Our suite fails four of them: #42923 and #42929 on one huge row or
column, #44430 beyond 1e-3 on plain positive inputs, #42484 on the 16x128x128, 128x16x128 and 100 cubed shapes and on overflow.
Both 32 entries pass. #45009 is 0.1 to 0.2% faster than our 32 file on 7 machines; 64 code places for it, for #44637 and for
their base #41131 gave nothing beyond noise (probes/place32.sh). Our files stay as they were. The two public entries that time
faster than ours at 64 (#38144, #38359) and 128 (#35344) also fail the suite.
You then asked for the fastest files that pass our checks. All 46 public entries that time faster than or level with ours went
through the suite (compliance.md): ours stay the fastest accurate files on every board but 32, where Akemi's #45009 is about 0.1%
faster and accurate but could only be entered as a duplicate.
You asked for a better 32 file built on Akemi's entry instead of a copy. search/newer_first.py put all 586 register FMAs of
#45009 in the operand order Lexovian #44637 uses (the factor written last first); results stayed bit-identical (verify/dump.c) and
the suite passed, but it timed exactly like #45009 (+0.00%, 2 machines, probes/k32.sh), and the same pass on our 64 file changed
nothing either (k64.sh). Akemi's 0.17% over our 32 file comes from its instruction-order search; the 32 file stays ours.
You then suggested treating it as an optimization problem: kernel_bounds.md sets the 32 kernel up that way. It sits within a few
percent of the load and multiply limits of Zen 3, and the Zen 3 model in llvm-mca ranks the measured schedules the wrong way
round, so only an optimizer driven by measured time could add anything, about 0.1 to 0.2% at most.

December 30: you sent eight papers to try. papers.md checks each against the judge. The alternative basis forms the very same
products as the entries' Winograd recursion and changes only the order of the additions; measured on Zen 3, the sum passes are
held by their writes, not their additions, so it would win about 0.4% at 2048 at most, after rewriting every pass of that entry.
You then said yes to any gain. I built the level-2 alternative basis into the 2048 entry: correct, but 0.17% slower on 4 machines,
because the fused first pass costs more than the 6 MB of writes it saves. A timed search over the 32 kernel's instruction order
(48 versions, 7 machines in all) found no move faster than Akemi's order by more than the 0.02% the timings resolve. No file changed.
