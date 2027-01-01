/* gen SO [blocks] : the twelve shapes of the General board, each timed like the judge does it (posix_memalign 64, warm-up, median of blocks, one process per entry); prints nanoseconds per call. A random heap offset in front varies the page places from process to process. */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
typedef void (*F)(const float*, const float*, float*, int, int, int);
static const int G[12][3] = {{7,7,7},{13,13,13},{15,15,15},{23,23,23},{31,31,31},{45,45,45},{50,50,50},{63,63,63},{100,100,100},{48,48,100},{16,128,128},{128,16,128}};
static double now(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static float *al(size_t n) { void *p; if (posix_memalign(&p, 64, n * 4 + 64)) exit(9); return p; }
static int cmp(const void *a, const void *b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }
int main(int c, char **v) { void *h = dlopen(v[1], RTLD_NOW); if (!h) { puts(dlerror()); return 1; } F f = (F)dlsym(h, "challenge_gemm"); int blocks = c > 2 ? atoi(v[2]) : 9; uint64_t st = time(0) * 1000003ull ^ getpid() * 2654435761ull;
  for (int s = 0; s < 12; s++) { st = st * 6364136223846793005ull + 1442695040888963407ull; if (!malloc(64 * (st >> 40 & 63) + 40)) return 1; int M = G[s][0], N = G[s][1], K = G[s][2]; float *A = al((size_t)M * K), *B = al((size_t)K * N), *C = al((size_t)M * N);
    for (int i = 0; i < M * K; i++) { st = st * 6364136223846793005ull + 1442695040888963407ull; A[i] = (st >> 33) / 1073741824.f - 1; } for (int i = 0; i < K * N; i++) { st = st * 6364136223846793005ull + 1442695040888963407ull; B[i] = (st >> 33) / 1073741824.f - 1; }
    double t0 = now(); long k = 0; while (now() - t0 < 4e-3) for (int z = 0; z < 16; z++, k++) f(A, B, C, M, N, K); double per = (now() - t0) / k; long r = 1.5e-3 / per + 1; double t[64]; for (int b = 0; b < blocks; b++) { t0 = now(); for (long i = 0; i < r; i++) f(A, B, C, M, N, K); t[b] = (now() - t0) / r; } qsort(t, blocks, sizeof *t, cmp); printf("%.2f ", t[blocks / 2] * 1e9); }
  puts(""); return 0; }
