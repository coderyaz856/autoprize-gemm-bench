# The 32 kernel as an optimization problem (December 29, 23:00 UTC)

Question: can a better instruction order or kernel shape at 32 be found by optimization instead of trial and error?

## Formulation
Variables: the order of the instructions in the first tile, the loop body and the last tile (a permutation that keeps every
register and memory dependence), and, one level up, the tile shape and how many products use the Winograd pair trick.
Objective: time per call on Zen 3. Constraints on Zen 3 per cycle: 2 pipes for multiplies and FMAs, 2 for additions,
2 vector loads of 256 bits, 6 operations dispatched; 16 vector registers.

## Bounds for Akemi #45009 (one 32 x 32 x 32 call, counted from the compiled code, search/trace32.py)
| Resource | Work per call | Cycles at full rate |
|---|---|---|
| Multiplies and FMAs (2 pipes) | 3,144 | 1,572 |
| Additions and subtractions (2 pipes) | 2,213 | 1,107 |
| Vector loads and broadcasts (2 per cycle) | 3,185 | 1,593 |
| All operations (6 dispatched per cycle) | about 8,900 | about 1,480 |

The kernel is held by loads and multiplies at almost the same level; trading multiplies for additions (more Winograd
pairs) would leave the load bound in place, and a tile with fewer loads per FMA needs more than 16 registers. Our earlier
tile timings put a whole call at about 1,550 to 1,650 cycles, within a few percent of these bounds.

## Can a model replace the timing?
llvm-mca 18 with its Zen 3 model was asked to rank four schedules of the same arithmetic. It puts Akemi #45009 0.6% behind
#41131, #44637 and our 32 file; measured on Zen 3, #45009 is 0.17% ahead of all three (probes/k32.sh, 2 machines). The
static model cannot see the effects that decide the last 0.1 to 0.2% (micro-op cache lines, cache ways, operand
bypass), so an optimizer driven by it would chase the wrong objective. Only an optimizer whose objective is measured,
paired time on Zen 3 can work there, and its ceiling is about the 0.17% Akemi found.
