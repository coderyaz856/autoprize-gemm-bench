# Requirements audit (December 28, 2026, evening)

Each requirement of the research plan, where it is met, and how. "Measured" means timed or tested here; "model" means
an estimate from algebra/costmodel.py; nothing on this page is an official AutoPrize result.

| Requirement | State | Evidence |
|---|---|---|
| Single thread, no BLAS or other matrix library | met | compliance.md; outside calls read from the compiled files |
| Genuine product on arbitrary finite FP32 inputs | met since this evening | overflow.md; verify.c kinds 46 to 53 |
| 2^80 cancellation test gives 0, not NaN | met on all ten | verify.c kind 46; run_all.sh |
| No assumption about the input distribution | met | fast paths are protected by range checks and FP64 paths, not by a range of values |
| No caching, no timing tricks, no judge manipulation, no partial computation | met | source review (compliance.md); repeat-call test at the same addresses |
| Compatible with -O3 -march=native -ffast-math | met | all checks use integer operations or hardware flags, which -ffast-math cannot remove |
| Official tolerances, never relaxed | met | verify.c uses 1e-4, 1e-3, 2e-3 per board and 1e-4 for shapes no board uses; NaN fails |
| Allocation failures handled, no early pointer arithmetic, no undefined behaviour found | met | overflow.md; verify_nomem; sanitizer builds |
| Verification scripts fail closed | met | run_all.sh counts jobs and exit codes |
| Dependencies and raw evidence packaged | met | bench/raw/ (raw timing lines from this evening's runs), algebra/calibration_raw_zen3.txt |
| Licences, credits, no inherited work shown as ours | met | compliance.md; credits at the top of every file |
| Exact verification of every decomposition | met | algebra/tensor.py checks all Brent equations in exact rational arithmetic |
| Search for new decompositions, rejected if slower | done | algebra.md: one new Pareto point (16 additions, e = 14) in the 7-product family; alternative basis and 48-product 4 x 4 rejected by the calibrated model for the boards with points open |
| Calibrated cost model, checked against measurements | done | algebra/costmodel.py; fitted on Zen 3; predicts the sums' share and the leaf time of 512, 1024, 2048 |
| Paired, interleaved, repeated timings with intervals and raw logs | met | bench/final9 results, experiments.csv, leaderboard.md |
| Held-out test inputs | met | HOLDOUT=1 in verify.c, run once at the end: 94 of 94 jobs passed |
| Generated source audited against its generator | met | verify/source_audit.sh |
| Hardware performance counters | not available | the test machines are virtual and do not expose them |
| Microkernel synthesis engine | existing, not extended | search/ssa.cpp and search.cpp from earlier work; no new kernel beat the public tiles (ablation.md) |
| Ten submission-ready files | met | entries/, all under 65,000 bytes |
| 100 of 100 | not reached | leaderboard.md: estimate on speed alone; luck of the site's timing decides much of the rest |
| Nothing submitted without your authorization | met | submit.py is off; nothing was entered |
