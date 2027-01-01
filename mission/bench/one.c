/* one SO M N K : one shape, judge-like (posix_memalign 64, random heap offset, warm-up, median of 15 blocks); prints nanoseconds per call */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
typedef void (*F)(const float*, const float*, float*, int, int, int);
static double now(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static float *al(size_t n) { void *p; if (posix_memalign(&p, 64, n * 4 + 64)) exit(9); return p; }
static int cmp(const void *a, const void *b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }
int main(int c, char **v) { int M = atoi(v[2]), N = atoi(v[3]), K = atoi(v[4]); void *h = dlopen(v[1], RTLD_NOW); if (!h) { puts(dlerror()); return 1; } F f = (F)dlsym(h, "challenge_gemm"); struct timespec q; clock_gettime(CLOCK_REALTIME, &q); uint64_t st = q.tv_nsec * 1000003ull ^ getpid() * 2654435761ull; st = st * 6364136223846793005ull + 1442695040888963407ull;
  if (!malloc(64 * (st >> 40 & 63) + 40)) return 1; float *A = al((size_t)M * K), *B = al((size_t)K * N), *C = al((size_t)M * N); for (int i = 0; i < M * K; i++) { st = st * 6364136223846793005ull + 1442695040888963407ull; A[i] = (st >> 33) / 1073741824.f - 1; } for (int i = 0; i < K * N; i++) { st = st * 6364136223846793005ull + 1442695040888963407ull; B[i] = (st >> 33) / 1073741824.f - 1; }
  double t0 = now(); long k = 0; while (now() - t0 < 5e-3) for (int z = 0; z < 16; z++, k++) f(A, B, C, M, N, K); long r = 1e-3 / ((now() - t0) / k) + 1; double t[15]; for (int b = 0; b < 15; b++) { t0 = now(); for (long i = 0; i < r; i++) f(A, B, C, M, N, K); t[b] = (now() - t0) / r; } qsort(t, 15, sizeof *t, cmp); printf("%.3f\n", t[7] * 1e9); return 0; }
