/* Times the 1024 leader's own 2x32 tile routines with every operand in L1: core cycles per tile of K = 128. */
#include LEAD
#include <stdio.h>
#include <x86intrin.h>
static float B_[4608] BUF, A_[8192] BUF, C_[2048] BUF, NE_[64] BUF, X_[256] BUF, Q_[8192] BUF;
int main(void) {
    unsigned x; unsigned long long best = ~0ull, q; for (int t = 0; t < 2000; t++) { unsigned long long v = 3; q = __rdtscp(&x); for (int i = 0; i < 200; i++) __asm__ volatile("imul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0" : "+r"(v)); q = __rdtscp(&x) - q; if (q < best) best = q; }
    double k = 3000.0 / best; for (int i = 0; i < 4608; i++) B_[i] = 1e-3f * (i % 77); for (int i = 0; i < 8192; i++) A_[i] = 1e-3f * (i % 71);
    unsigned long long b1 = ~0ull, b2 = ~0ull;
    for (int t = 0; t < 3000; t++) {
        q = __rdtscp(&x); p128_store(B_, NE_, C_, B_, 32, A_, X_, 8); q = __rdtscp(&x) - q; if (q < b1) b1 = q;
        q = __rdtscp(&x); p128_add(B_, NE_, C_, B_, 32, A_, X_, 8); q = __rdtscp(&x) - q; if (q < b2) b2 = q; }
    printf("leader tile, all in L1: store %.1f, add %.1f core cycles per tile (48 per 16 k would be 384); clock ratio %.3f\n", b1 * k / 8, b2 * k / 8, k); return 0; }
