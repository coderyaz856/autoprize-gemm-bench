# Rounding errors: what is proved and what is measured

u = 2^-24 = 5.96e-8 (FP32 unit roundoff). α = max|A|, β = max|B|. The judge's error is max|C - C64| / (αβ) for inputs filled with random numbers in -1..1 and -1000..1000; its limits are 1e-4 (up to 128 and General), 1e-3 (256, 512) and 2e-3 (1024, 2048).

## 1. Plain FP32 sums
A chain of K fused multiply-adds gives |ĉ - c| ≤ K u Σ|a||b| ≤ K² u αβ (first order in u).

| K | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|---|---|
| K² u | 3.8e-6 | 1.5e-5 | 6.1e-5 | 2.4e-4 | 9.8e-4 | 3.9e-3 | 1.6e-2 | 6.3e-2 | 2.5e-1 |
| limit | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-3 | 1e-3 | 2e-3 | 2e-3 |

So from 64 on not even the plain FP32 loop has a proof that it meets the limit. It really misses it: a plain loop at N = 512 gives 3.4e-3 when A and B are constants such as 1/3 and 0.7. Every fast FP32 entry therefore depends on typical inputs, or needs a check with an exact way out.

## 2. Paired products (Winograd 1968)
c = Σ_p (a1 + b2)(a2 + b1) - ξ - η with ξ = Σ_p a1 a2 (one number per row of A) and η = Σ_p b1 b2 (one per column of B), K/2 pairs.
Counting one rounding per sum, per product and per addition gives, to first order,

|ĉ - c| ≤ (K/2 + 2)(K/2) u [ (α + β)² + α² + β² ].

- For α = β this is about 1.5 K² u αβ: 1.5 times the plain bound.
- With ρ = α/β it is (K/2 + 2)(K/2) u αβ (2ρ + 2/ρ + 2): it grows without limit when A and B have different sizes. This is why each entry compares the sizes of A and B first.
- The part that depends on the data: the chain adds up to c + ξ + η, and each step rounds in proportion to the partial sum. With random signs the partial sums grow like √K; when entries lean one way they grow like K. ξ and η are known at no cost, so their size tells the two cases apart. **All large-sum checks here rest on this.**

## 3. Strassen-Winograd levels
Higham (Accuracy and Stability of Numerical Algorithms, 2nd ed., Theorem 23.3), leaf size n0, n = 2^k n0:

‖C - Ĉ‖ ≤ [ 18^k (n0² + 6 n0) - 6 n ] u αβ.

With n0 = 128 this is 1.8e-2 (256), 3.3e-1 (512), 6.0 (1024) and 107 (2048). These are correct but say nothing useful about a limit of 1e-3: the constant assumes that every rounding error of every level points the same way. What is left is measurement plus a check.

## 4. Corrections added late (our former 1024 entry)
If products are stored without subtracting ξ and η, each buffer holds P + ξ_i + η_j, and every later addition of buffers rounds in proportion to that larger number. The bound gains a term u · (additions) · max|sum of stored corrections|. For random signs this added 25% to the average error. For inputs that lean one way it tripled the largest error: up to 3.9e-3 against a limit of 2e-3, while the entry it was built on stayed at 1.2e-3. It gave no measurable speed on 7 machines, so it is not used any more.

## 5. The exact way out
Inputs that fail a check are multiplied with FP64 sums, rounded once at the end:

|ĉ - c| ≤ (K² 2^-53 + K u) αβ, that is at most 1.2e-4 at K = 2048 and 7.6e-6 at K = 128.

This path **is** proved to meet every limit. It is slow (about the speed of a tidy FP64 loop), and inputs like the judge's never take it.

## 6. The checks and their limits
s = (largest |ξ| + largest |η|) / (αβ) over all products of the call, taken from numbers the entry computes anyway.

| Board | What is tested | Limit | Random inputs, mean / largest seen | Errors above the judge's limit start at |
|---|---|---|---|---|
| General, K ≥ 100 | largest pair sum / (αβ) | 20 | 5 to 6 / 11.8 (600,000 inputs) | between 25 and 30 |
| 256 | s over the 7 products | 200 | 44 / 67 (20,000) | 788 |
| 512 | s over the 49 products | 400 | 184 / 305 (3,600) | 443 |
| 1024 | s ≤ 1400 (check of kamenlevi #31375, kept) | 1400 | 705 / 1101 (8,000) | none found |
| 2048 | s ≤ 1500, and the mean |ξ| and mean |η| ≤ 13 αβ | 13 | 11.9 / 12.1 (100) | 15.6 |
| 8 to 128 | sizes of A and B, and at 128 kamenlevi's test of sums and entries of C | see source | | none found |

α and β are sampled first (lower bounds). A sample that is too small can only cause a false alarm, never hide a problem; 1024 and 2048 then look at every entry before giving up.

**These limits are calibrated, not proved.** They come from thousands of mixes of bias, sign and block patterns (kinds 44 and 45 of the suite). At 512 the limit sits close to where errors begin: the worst error seen below it is 7.7e-4 of 1e-3.

## 7. Overflow (December 28 evening)
FP32 holds magnitudes up to about 2^128. Below that every bound above holds; past it a fast path would turn a product into an
infinity or NaN even when the exact result is small (the 2^80 test). The entries now prove that cannot happen before they
trust a result: at 128, 512 and 2048 by the hardware's sticky overflow and invalid flags, at 8 and on the 7, 13 and 15 cubed
General tiles by an integer range check (every |a|, |b| < 2^60 keeps every partial result below 2^126); 16, 32, 64, 256 and
1024 had such checks already. Otherwise the call is computed in FP64, where products of FP32 numbers are exact and cannot
overflow. Details and costs: overflow.md.
