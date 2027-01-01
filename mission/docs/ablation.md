# What each change is worth

Paired timings, one process per timing, random order, AMD EPYC 7763 (Zen 3, the judge's kind of chip). Mean over 7 machines, 255 rounds each at 256 and above and 1,096 on General. The spread between machines is about 0.1%, so anything below 0.1% is zero.

| Change | Board | Speed | Accuracy | Decision |
|---|---|---|---|---|
| Check on large sums | General | -0.01% | worst error 1.76e-4 → 4.1e-5 (limit 1e-4) | keep |
| Check on large sums | 256 | -0.09% | 1.78e-3 → 4.5e-4 (limit 1e-3) | keep |
| Check on large sums | 512 | -0.02% | 1.04e-2 → 7.7e-4 (limit 1e-3) | keep |
| Check on stored corrections | 1024 | -0.07% | 3.87e-3 → 1.7e-3 (limit 2e-3) | not needed once the late corrections are out |
| Corrections added once at the end | 1024 | +0.01% with its check, +0.06% without | largest error on lopsided inputs x3 | **out**: no measurable speed, less safe |
| Check on mean sums | 2048 | -0.03% | 3.80e-3 → 1.9e-3 (limit 2e-3) | keep |
| Page hints only inside one matrix | 1024 | -0.16% | same results | replaced by the next row |
| Page hints for blocks that A, B and C fill together | 1024 | +0.08% over the row above, -0.03% against the public base (4 machines, 144 rounds each) | same results | keep |
| Page hints only inside one matrix | 2048 | -0.03% | same results | keep |
| Page hints for blocks that A, B and C fill together | 2048 | -0.05% against the row above | same results | out: no gain, more code |
| No hint for the caller's matrices | 512 | +0.07% | same results | keep |
| Overflow guard, MXCSR flags around the fast path | 128 | about -0.1% (6 machines) | 2^80 and 2^64 inputs: NaN -> exact | keep |
| Overflow guard, MXCSR flags | 512 | about 0 (6 machines) | same | keep |
| Overflow guard, MXCSR flags | 2048 | about -0.05% (8 machines) | same | keep |
| Range check inside the asm: every entry of A and B below 2^60 in size, or FP64 | 8 | 1.51 times slower (5 machines) | same | keep, by the plan's rule on arbitrary inputs; MXCSR (2.2x), reloading C (1.67x) and a C wrapper (1.79x) were slower |
| Range check on the 7, 13 and 15 cubed tiles | General | geometric mean -10.8% (5 machines) | same | keep, same reason; MXCSR on every shape -11.4%, testing C -17.4% |
| 32 MB allocated only when needed | 2048 | 0 (that path isn't timed) | same results; reserved memory 142 → 110 MiB | keep |
| Inner code of #40974 in place of #33939's | 2048 | 0.3% per 256 product at best, about 0.2% in all | same method | not moved: below what can be shown, and four of its tiles would have to be rewritten |
| Prefetch, place and loop settings | 256, 512 | 0.0 to +0.1% | bit-identical | keep |

## Tried and dropped earlier (see experiments.csv for the timings, history.md for the story)
| Idea | Result on Zen 3 |
|---|---|
| Two A values per load in the 2x32 tile (nine pairs) | best 49.6 cycles per 16 steps, the public tile takes 47.9 |
| Reordering all 16 tiles inside real 1024, 512 and 256 products | 0 to 1% slower than the public order |
| Prefetching A lines by hand in the 1024 tile | 2% slower |
| New kernels for 13 and 15 cubed | 13: 178 cycles against 169.5; 15: 230 against 226 |
| Rows that roll through the registers (13, 15) | 40% slower |
| Unrolled 23 cubed | level |
| Closing the seams between tiles at 32 and 64 | already at the chip's limit |
| Taking the fastest public kernel for each of the 12 General shapes | no public entry beats ours by more than 0.4% on any shape (23 cubed, #38259), so at most 0.1% in all |
| Making every run as fast as the best runs | 580 to 1,160 fresh processes per size (256 to 2048) on 4 quiet machines stay within 1% of each other, and neither the places of A, B and C nor huge pages explain what is left; the 2 to 6% between tries on the site come from its machine, not from the code |
| One more recursion level (64 leaves) | on paper: saves about 9,000 cycles per 128 product, costs about 10,000 |
| Checking the results instead of the inputs at 8 and on 7, 13, 15 cubed (exact for those kernels) | 8: 4.6% slower than the input check; General: geometric mean -11.8% against -10.8% |
| Moving the code of the new 32 entries (#44637, #45009, #41131) to 64 places in its page | within 0.07% of the original on 3 machines, a different best place on each |
| Putting the factor written last first in every register FMA (Lexovian #44637's Zen 3 rule, applied by search/newer_first.py; results bit-identical) on Akemi #45009 (586 FMAs) and on our 64 file (345 FMAs) | 32: +0.00% against #45009 on 2 machines; 64: -0.03 to 0.00% on 3 machines; #44637 itself is level with its base #41131 |
| Dropping halves in the 2048 sums | not tried |
| Building the 2048 sums product by product instead of in one sweep | not built; the older public family that does so, judging by its comments (#28125 and its descendants), is 0.7% slower in typical runs |

## Why there is little left to win
Zen 3 finishes at most two adds and two fused multiply-adds per cycle. A paired step needs two adds and one multiply, so the best mix is one paired and one plain step per cycle: 48 FP32 operations per cycle. The leading entries reach about 40, and 84 to 90% of a large product is spent in tiles that take 400 to 440 cycles against a limit of 384. All leaders at a board lie within 1% of each other on our machines, while one scoring run on the site moves by 2 to 6%.
| Alternative basis at level 2 in the 2048 entry (bench/variants/ours_2048_v7.c: the first pass stores S1, S3, S4 with the bottom-right quarter added to the bottom-left one, and T1, T3, T4 with the top-left quarter taken from the top-right one, so each of the three level-2 passes per side writes 3 sums instead of 4; 6 MB fewer writes per call; all 54 accuracy kinds, held-out seeds, failed allocations, other shapes and page hints pass, worst 1.57e-3 against 1.54e-3) | 0.17% slower on average on 4 Zen 3 machines (-0.11, -0.19, +0.12, -0.49); A side alone (v7a) -0.07, B side alone (v7b) -0.23. The fused first pass, with twice as many load and store streams, costs more than the writes it saves. Not used |
| Timed search over the instruction order of the 32 loop body (search/reorder32.py: moves only past independent instructions, results bit-identical, checked byte for byte) on Akemi #45009 with newer-input-first FMAs | round 1, 24 versions with 4 moves each, 5 machines: all 0.14 to 2.6% slower, the unchanged copy +0.006; round 2, 24 single moves, 2 machines: 7 within +-0.02% of the original (best +0.013), the rest 0.2 to 1.5% slower. No measurable gain; the order is a local optimum to within the 0.02% that the timings resolve |

## January 1, 2027: today's public entries

| Change | Board | Speed, Zen 3 | Accuracy | Decision |
|---|---|---|---|---|
| Large-sum check (lean_sums) added to #47258, the fastest 256 family, which misses 1e-3 on leaning inputs (1.05e-3) | 256 | +0.62% over our previous 256 (4 machines: +0.69, +0.68, +0.60, +0.49); the check costs about 0.07% | all 56 kinds x 40 inputs pass, leaning case 7.6e-6; never fires on 400 random calls | **new entries_jan1/n256.c** |
| Whole-block page hints put into #45967, a faster 1024 entry that hints 2 MB blocks holding other memory | 1024 | +0.30% over our previous 1024 (2 machines: +0.25, +0.36) | all kinds pass; 30 layouts, 0 foreign hints | **new entries_jan1/n1024.c** |
| New first places at 32, 64, 128 (#62641, #62378, #62480) | 32-128 | 0.5 to 0.8% faster than ours | 32 and 64 fail our overflow tests; all three check only samples of the inputs and say so in their notes | not used |
| New leaders at 2048 | 2048 | 0.6 to 1.2% slower than ours on average | all fail our accuracy tests | ours stays |
