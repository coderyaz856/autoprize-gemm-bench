# AutoPrize: ten entries, tests and evidence (December 28 to 29, 2026)

**Nothing has been entered.** The submission script is off and sends nothing unless you switch it on yourself.

## State in six lines (December 29, 00:45 UTC)
1. All ten files give the right product for any finite FP32 input, including the 2^80 test whose exact answer is 0 and results beyond FP32's range, which come out as infinities (docs/overflow.md). The full suite passes: 94 of 94 jobs, about 97,000 products, with failed allocations, zero sizes and sanitizer builds.
2. The overflow checks cost about 0.1% at 128, 512 and 2048, but 39% at 8 and 11% on General, where a whole call takes 30 to 200 cycles. The public leaders of those two boards have no such check.
3. Speed against the boards of December 29, 00:20 UTC (4 Zen 3 machines, docs/leaderboard.md; 6 machines at 19:32 gave the same picture): ahead on 64, 128, 1024 and 2048 by 0.3 to 1.2%, level on 16, 32 and 512, 0.15% behind on 256, far behind on 8 and General because of the checks. About 57 of 100 points on speed alone, 73 without the checks at 8 and General, where the unchecked files are 2.2% ahead of and level with first place. First overall is now SohaibAli9 with 73. Of the six public entries new since 19:25, four fail our accuracy suite; the accurate one at 32 (#45009) is 0.1 to 0.2% faster than ours, and moving its code in the page adds nothing measurable.
4. 100 of 100 can't be promised: the top entries lie within about 0.2% of each other, one scoring run on the site moves by 2 to 6%, and the leaf kernels already run near the chip's limit.
5. Scheme research (docs/algebra.md): an exact checker, a search of all 7-product schemes reachable by simple basis changes (one new trade-off point: 16 additions, stability 14), and a cost model calibrated on Zen 3. No scheme helps on the boards where points are open.
6. No new algorithm is claimed in the entries: they are public MIT entries with repairs, checks and settings of ours (docs/compliance.md, docs/requirements.md).

## What is where
| Folder | Content |
|---|---|
| entries/ | the ten C files, SHA256.json, credits |
| entries_before/ | the ten files of 17:56, without the overflow checks; source_audit.sh rebuilds the five changed files from them |
| verify/ | verify.c (54 kinds of input, FP64 reference, no-access pages, input checksums, failed allocations with -DNOMEM, held-out seeds), source_audit.sh, hints.c (large-page requests never touch other memory), run_all.sh, tools that set the limits of the checks |
| bench/ | timers and scripts: one process per timing, random order, fixed cores, paired differences, bootstrap intervals, best 2, 5, 10 and 50% of runs |
| search/ | kernel tools: ssa.cpp (operations as a graph, own register choice, search on the chip), insitu and whole (reorder a tile inside real products), tune.py and race.c (settings), the scripts that made each repair |
| docs/ | leaderboard.md, overflow.md, algebra.md, requirements.md, stability.md, ablation.md, history.md, compliance.md, experiments.csv |
| algebra/ | tensor.py (exact check of schemes), orbit.py, altbasis.py, costmodel.py and its Zen 3 calibration |
| bench/raw/ | what each test machine sent back this evening, raw timings included |
| submit/ | submit.py: checks the files; live only with --live, a handle, a contact and a typed sentence |

## Try it
```
cd verify && ./run_all.sh          # about 15 minutes on 4 cores; HOLDOUT=1 for the held-out seeds
./source_audit.sh                  # the five changed files, rebuilt from entries_before/ byte for byte
cd ../submit && python3 submit.py  # checks files and licences, sends nothing
```

## What was not done, and why
- **Hardware counters:** the test machines are virtual and don't expose them. Cycle counts come from the time-stamp counter.
- **Cold caches:** the judge times warm calls, so only warm calls were compared.
- **A separate library:** the changes are repairs of other people's kernels, not an original library.
- **Proof of accuracy on every input:** only the FP64 path is proved. The limits that lead to it are calibrated on thousands of mixes (docs/stability.md).
