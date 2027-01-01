/* addbench: cost of one block addition X = Y + Z on m x m blocks stored with row stride n (as in a recursive product),
 * single thread, AVX2, warm; prints "ADD m n ns_per_element" (median of 9 blocks of repetitions). */
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmp(const void *a, const void *b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }
static void add(float *x, const float *y, const float *z, int m, int n) { for (int i = 0; i < m; i++) for (int j = 0; j < m; j += 8) _mm256_store_ps(x + (size_t)i * n + j, _mm256_add_ps(_mm256_load_ps(y + (size_t)i * n + j), _mm256_load_ps(z + (size_t)i * n + j))); }
int main(void) {
  static const int S[][2] = {{64,256},{128,512},{256,512},{256,1024},{512,1024},{512,2048},{1024,2048}};
  for (unsigned q = 0; q < sizeof S / sizeof *S; q++) { int m = S[q][0], n = S[q][1]; size_t e = (size_t)n * n;
    float *X = aligned_alloc(64, e * 4), *Y = aligned_alloc(64, e * 4), *Z = aligned_alloc(64, e * 4); for (size_t i = 0; i < e; i++) X[i] = 0, Y[i] = i % 7, Z[i] = i % 5;
    long r = 1 + (long)(2e7 / ((double)m * m)); double t[9]; add(X, Y, Z, m, n);
    for (int b = 0; b < 9; b++) { double t0 = now(); for (long k = 0; k < r; k++) add(X + (k & 1) * m, Y, Z + (k & 1) * m * n, m, n); t[b] = (now() - t0) / r / ((double)m * m) * 1e9; }
    qsort(t, 9, sizeof *t, cmp); printf("ADD %d %d %.4f %g\n", m, n, t[4], X[1]); free(X); free(Y); free(Z); }
}
