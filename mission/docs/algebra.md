# Fast multiplication schemes: what was checked, found and rejected

All results here come from algebra/ and can be rerun: `python3 tensor.py`, `python3 orbit.py`, `python3 altbasis.py`,
`python3 costmodel.py calibration_raw_zen3.txt`. Every scheme is checked with exact rational arithmetic against all
Brent equations of the matrix multiplication tensor, so a scheme that is valid only modulo 2 (as some published
4 x 4 schemes are) is rejected automatically.

## 1. The checker reproduces the published figures
| Scheme | Products | Additions (with shared sums) | Stability factor e | Exact over the reals |
|---|---|---|---|---|
| Classical 2 x 2 | 8 | 4 | 2 | yes |
| Strassen (1969) | 7 | 18 | 12 | yes |
| Winograd's variant | 7 | 15 | 18 | yes |

e = max over the outputs of sum over products |w| ||u||_1 ||v||_1, as defined by Ballard, Benson, Druinsky, Lipshitz and
Schwartz (2016). The values 12 and 18 are the published ones, which is the check that the definition is implemented right.
The additions after sharing come from a greedy common-subexpression pass, so they are upper bounds; on Winograd's
scheme it finds his 15.

## 2. Search over all 7-product schemes reachable by simple basis changes
By de Groote's theorem every 7-product 2 x 2 scheme is Strassen's after a change A -> P^-1 A Q, B -> Q^-1 B R,
C -> P C R^-1 (and transposition). orbit.py takes every P, Q, R with entries -1, 0, 1 and determinant +-1
(40 matrices, 256,000 schemes, 128,000 distinct), checks each exactly, and keeps the best per stability factor.

Pareto front of (stability factor, additions):
| e | Additions | Scheme |
|---|---|---|
| 12 | 18 | Strassen |
| **14** | **16** | found by the search (below) |
| 18 | 15 | Winograd |

The middle point, exact over the integers:
```
M1 = (a11 + a22) * (b11 + b12 - b22)
M2 = (a11 - a21) * b11
M3 = (a11 + a12) * b22
M4 = (a22 - a12) * (-b21)
M5 = a11 * (b12 - b22)
M6 = (-a21 - a22) * (b11 + b12)
M7 = (-a22) * (b11 + b12 - b21 - b22)
c11 = M1 + M4 - M5 + M7
c12 = M3 + M5
c21 = M1 - M2 - M5 + M7
c22 = -M1 + M2 + M5 - M6
```
(printed by orbit.py from orbit.json and checked against all 64 Brent equations)
I do not claim it is new: the search space is small and the literature on 2 x 2 schemes is large. It shows that
within this family nothing beats Winograd's 15 additions, and that one addition more buys a stability factor of 14
instead of 18. The entries do not need it: they already pass every accuracy test with Winograd's scheme and guards.

## 3. Alternative basis (Karstadt and Schwartz, 2017)
altbasis.py changes the bases of A, B and C so that the core scheme becomes sparse. It finds the published result:
a core with 12 additions per level (3 + 3 + 6) after basis changes that cost 1 addition each per level, checked exactly.

## 4. What the measured costs say (costmodel.py, calibrated on Zen 3)
Measured on a Zen 3 test machine: one block addition costs 0.12 to 0.35 ns per element (more for large blocks), the 256
product takes 0.251 ms, 512 1.86 ms, 1024 13.8 ms, 2048 97.9 ms. With the 256 product as leaf, the fitted share of the
sums in the whole product is 5.3% at 512, 10.7% at 1024 and 11.9% at 2048; the fused sums of the entries cost about
half of what separate addition passes would (fitted factor 0.48 to 0.65).
| Idea | 512 | 1024 | 2048 |
|---|---|---|---|
| Alternative basis, basis changes as separate passes | +1.2% slower | +0.3% slower | +0.2% slower |
| Alternative basis, basis changes fused as well as the sums | 0 | -0.6% | -1.1% |
| One 4 x 4 level with 48 products instead of two 2 x 2 levels | (one level only) | pays only below about 190 additions | pays only below about 250 additions |

So the only scheme-level gain the model allows is about 1% at 1024 and 2048, the two boards where the entries are already
first, and only with a fully fused basis change, which would mean rewriting the sums of both entries; at 1024 there are
17 bytes left under the 65,000-byte limit. A 4 x 4 scheme with 48 products would need fewer than about 190 to 250
additions per level to pay off at these sizes. I did not implement either: on the boards where points are still open
(256, 512, General, 16, 32) the time is in the leaf kernels, which run near the chip's limit, and no scheme changes them.

## 5. Limits of these findings
- The cost model is fitted on one machine type and on the entries' own code; it is an estimate, not a measurement of
  the rewritten entries.
- The orbit search covers only basis changes with entries -1, 0, 1; schemes needing other coefficients are not covered.
- Additions are counted with a greedy sharing pass, which gives upper bounds.
