# Huge inputs, overflow and the other defects of December 28 evening

## What the audit found, reproduced here
| Defect | Where | Reproduced |
|---|---|---|
| A = 2^80 everywhere, rows of B alternate +-2^80: the exact product is 0 for even K, the entries returned NaN | 8, 128, 512, 2048, General 7 x 7 x 7 | yes (verify.c kind 46) |
| 2^64 with random signs: results beyond FP32's range came out NaN instead of an infinity of the right sign | 8, 128, 512, General 7, 13, 15 cubed | yes (kind 53) |
| 2^63.5 with rows of B in sign pattern + + - - | 8, 128, 512 | yes (kind 52) |
| 2048 formed a pointer 16 MB past the result of aligned_alloc before testing it for NULL (undefined behaviour) | 2048 | yes, by reading the source |
| The suite let shapes that no board uses pass at 1e-3 on the General file (the General limit is 1e-4) | verify.c rect mode | yes |
| A NaN error could count as passing (a comparison e > limit is false for NaN) | verify.c | yes |
| run_all.sh said "all passed" if a job crashed before printing FAIL | run_all.sh | yes |
| An allowance of FLT_MIN (1.2e-38) per term for products below FP32's normal range | verify.c | yes: larger than needed; now 2^-149 per term, the smallest FP32 step |

16, 32, 64, 256 and 1024 passed all the new tests before any change: their base entries already read the largest
|a| and |b| as integers and send out-of-range inputs to an FP64 path (n16_recheck_fp64, the check in n32, the complete
size check in n64, KM in n256, g_scan in n1024).

## The fixes
**128, 512, 2048: IEEE exception flags.** An intermediate value that leaves FP32's range raises the overflow flag, and
an infinity meeting another raises the invalid flag. Both are sticky bits in MXCSR, set by the hardware whatever the
compiler did, so reading MXCSR before and after the fast path shows whether either happened, with no pass over the data.
If one did, the product is computed again in FP64 (og_safe64): every product of two FP32 numbers is exact in FP64 and no
finite FP32 input can overflow there (|a b| <= 2^256, K <= 2^31), so only the final rounding to FP32 remains, and a result
beyond FP32's range becomes an infinity of its sign. Flags that were already set before the call are cleared for the check
and put back afterwards. The fast path sits in its own function, so no floating-point operation can move across the reads.

**8 and the 7, 13, 15 cubed General tiles: an integer range check before the kernel.** Reading MXCSR costs 80 to 90% of
these calls (it waits for every earlier floating-point operation), so here the largest |a| and |b| are read as integers
(the bits of |x| sort like the floats, and -ffast-math leaves integer operations alone). If every |a| and |b| is below 2^60:
a product stays below 2^120, a pair (a1 + b2)(a2 + b1) below (2^61)^2 = 2^122, and with at most 15 terms every partial
result stays below 2^126 < FLT_MAX, so nothing can overflow. Otherwise the call goes to the FP64 path. At 8 the check sits
inside the assembly (in a C wrapper it cost 58% instead of 41%).

**2048: allocation.** The pointer into the second half of the 32 MB copy is formed only after the allocation succeeded; if
it fails, the call takes the plain path, and the overflow guard still covers it. verify_nomem makes every allocation inside
the entry fail and checks the product: all ten pass.

## What the fixes cost on Zen 3 (paired, one process per timing; probes/og9.sh and og10.sh)
| Board | Fix | Change in time per call | Machines |
|---|---|---|---|
| 128 | MXCSR flags | -0.06 to -0.48%, about -0.1% typical | 6 |
| 512 | MXCSR flags | -0.06 to +0.07%, about 0 | 6 |
| 2048 | MXCSR flags | -0.16 to +0.35%, about -0.05% typical | 8 |
| 8 | MXCSR flags | 2.2 times slower | 6 |
| 8 | reloading the results and testing them | 1.67 times slower | 6 |
| 8 | range check in a C wrapper | 1.79 times slower | 5 |
| 8 | adding up the 64 results inside the assembly and testing the sum once (search/post_check.py, n8_post) | 1.58 times slower (log -46%), 4.6% slower than the range check | 4 |
| 8 | **range check inside the assembly (kept)** | **1.51 times slower (log -41%)** | 5 |
| General | MXCSR flags on every shape | geometric mean -11.4% (7 cubed: 2.4 times slower) | 2 |
| General | testing C after every shape | geometric mean -17.4% | 2 |
| General | the same sum test of C on 7, 13, 15 cubed only (general_post) | geometric mean -11.8% (7 cubed -90%, 13 cubed -29%, 15 cubed -21%) | 4 |
| General | **range check on 7, 13, 15 cubed only (kept)** | **geometric mean -10.8%** (7 cubed -76%, 13 and 15 cubed -27%, others within 0.3%) | 5 |

The two result checks are exact for these kernels: they only multiply, fuse multiply-adds, add and move lanes, so an overflow
anywhere inside them always leaves an infinity or a NaN in C, and a finite C means no partial sum overflowed. Both pass all
54 kinds of input and are bit-identical to the unchecked files on normal inputs. They still lose: reading C back straight
after the kernel's own stores costs more than reading A and B before it (probes/post12.sh, post13.sh; raw files
out_52373*.txt). The input checks stay.

So the guarantee is cheap where the products are large and expensive where a whole call takes 30 to 200 cycles: there
any extra instruction shows. The public leaders of 8 and General have no such check; the judge never sends inputs
beyond +-1000, so it would not see the difference in accuracy, only in speed. Whether to enter the guarded or the
unguarded file on those two boards is a decision for you; docs/leaderboard.md shows what the guarded files would score.

## Tests added (verify.c, run_all.sh)
- kinds 46 to 53: 2^80 cancelling, 2^63 cancelling, A 2^100 with B 2^-100, near overflow with random signs, exponents
  spread over 2^-60..2^60, 2^-70 (products below the normal range), 2^63.5 with sign pattern + + - -, 2^64 random signs;
- an exact result beyond FP32's range must come out as an infinity of its sign;
- K = 0 must give a zero C, M = 0 must touch nothing;
- a first call with other inputs at the same addresses before every checked call;
- failed allocations (verify_nomem), page hints that touch foreign memory (hints.c);
- held-out seeds (HOLDOUT=1), never used while the entries were built: run once at the end, 94 of 94 jobs passed (verify/run_all_holdout_result.txt);
- builds with -fsanitize=address,undefined: no report on any of the ten files;
- run_all.sh fails closed: every job must exit with 0 and print its summary, and the count must match.
