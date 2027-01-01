/* spread SO N : one process, judge-like buffers; prints speed, the places of A, B, C (address in a 2 MB block, in 64 byte lines), how much of them and of the whole process sits in huge pages, and the spread between its own blocks */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
typedef void (*F)(const float*, const float*, float*, int, int, int);
static double now(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static float *al(size_t n) { void *p; if (posix_memalign(&p, 64, n * 4 + 64)) exit(9); return p; }
static int cmp(const void *a, const void *b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }
static long huge(uintptr_t lo, uintptr_t hi) { FILE *f = fopen("/proc/self/smaps", "r"); char l[512]; uintptr_t a = 0, b = 0; long s = 0; while (fgets(l, 512, f)) { unsigned long x, y; if (sscanf(l, "%lx-%lx ", &x, &y) == 2 && strchr(l, '-') < l + 18) a = x, b = y; long k; if (sscanf(l, "AnonHugePages: %ld", &k) == 1 && a < hi && b > lo) s += k; } fclose(f); return s; }
int main(int c, char **v) { int n = atoi(v[2]); F f = (F)dlsym(dlopen(v[1], RTLD_NOW), "challenge_gemm"); struct timespec q; clock_gettime(CLOCK_REALTIME, &q); uint64_t st = q.tv_nsec * 1000003ull ^ getpid() * 2654435761ull; st = st * 6364136223846793005ull + 1442695040888963407ull;
  if (!malloc(64 * (st >> 40 & 63) + 40)) return 1; size_t N = (size_t)n * n; float *A = al(N), *B = al(N), *C = al(N); for (size_t i = 0; i < N; i++) { st = st * 6364136223846793005ull + 1442695040888963407ull; A[i] = (st >> 33) / 1073741824.f - 1; st = st * 6364136223846793005ull + 1442695040888963407ull; B[i] = (st >> 33) / 1073741824.f - 1; }
  int R = 15; double t0 = now(); f(A, B, C, n, n, n); double first = now() - t0; f(A, B, C, n, n, n); t0 = now(); f(A, B, C, n, n, n); long r = (n >= 2048 ? 0 : .004 / (now() - t0)) + 1; if (n >= 2048) R = 5; double t[15]; for (int b = 0; b < R; b++) { t0 = now(); for (long i = 0; i < r; i++) f(A, B, C, n, n, n); t[b] = (now() - t0) / r; } qsort(t, R, 8, cmp);
#define P(x) (long)((uintptr_t)(x) >> 6 & 32767)
  printf("RES S %d %.3f %.3f %.3f %.1f %ld %ld %ld %ld %ld\n", n, 2e-9 * n * n * n / t[R / 2], 2e-9 * n * n * n / t[0], 2e-9 * n * n * n / t[R - 1], first / t[R / 2], P(A), P(B), P(C), huge((uintptr_t)A, (uintptr_t)(A + N)) + huge((uintptr_t)B, (uintptr_t)(B + N)) + huge((uintptr_t)C, (uintptr_t)(C + N)), huge(0, ~0ul)); return 0; }
