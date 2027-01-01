/* timing only: runs several builds of one size in turn, prints the median GF of each and the median of its speed against the first build in the same round */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
typedef void (*F)(const float*, const float*, float*, int, int, int);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmp(const void* a, const void* b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }
int main(int c, char** v) { int n = atoi(v[1]), R = atoi(v[2]), m = c - 3; float *A = aligned_alloc(64, 4l * n * n), *B = aligned_alloc(64, 4l * n * n), *C = aligned_alloc(64, 4l * n * n); srand(1); for (long i = 0; i < (long)n * n; i++) A[i] = rand() / 1073741824.f - 1, B[i] = rand() / 1073741824.f - 1;
  F f[32]; static double t[32][2048], w[2048]; for (int i = 0; i < m; i++) { void* h = dlopen(v[3 + i], RTLD_NOW | RTLD_LOCAL); if (!h) { puts(dlerror()); return 1; } f[i] = (F)dlsym(h, "challenge_gemm"); }
  int in = (int)ceil(2e8 / (2.0 * n * n * n)); for (int r = 0; r < R; r++) for (int i = 0; i < m; i++) { int k = (i + r) % m; f[k](A, B, C, n, n, n); double q = now(); for (int z = 0; z < in; z++) f[k](A, B, C, n, n, n); t[k][r] = (now() - q) / in; }
  double q[32]; for (int i = 0; i < m; i++) { for (int r = 0; r < R; r++) w[r] = t[0][r] / t[i][r]; qsort(w, R, sizeof(double), cmp); q[i] = w[R / 2]; }
  for (int i = 0; i < m; i++) { qsort(t[i], R, sizeof(double), cmp); printf("RES %-28s median %.2f GF  best %.2f GF  against first %.4f\n", v[3 + i] + (v[3 + i][0] == '.' ? 2 : 0), 2e-9 * n * n * n / t[i][R / 2], 2e-9 * n * n * n / t[i][0], q[i]); } return 0; }
