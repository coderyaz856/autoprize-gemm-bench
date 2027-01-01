/* accuracy of General and small-cube entries: 12 shapes or one cube, 14 kinds of input, C aligned and 4 bytes off, NaN in C before, guard bytes around C; error over the largest |a| times the largest |b| */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef void (*F)(const float*, const float*, float*, int, int, int); static uint64_t s = 88172645463325252ull; static double U(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (s >> 11) * 0x1p-53; }
static const int G[12][3] = {{7,7,7},{13,13,13},{15,15,15},{23,23,23},{31,31,31},{45,45,45},{50,50,50},{63,63,63},{100,100,100},{48,48,100},{16,128,128},{128,16,128}};
int main(int c, char** v) { F f = (F)dlsym(dlopen(v[1], RTLD_NOW), "challenge_gemm"); int one = c > 2 ? atoi(v[2]) : 0, reps = c > 3 ? atoi(v[3]) : 6; double all = 0; int bad = 0; double kw[14] = {0};
  for (int g = 0; g < (one ? 1 : 12); g++) { int M = one ? one : G[g][0], N = one ? one : G[g][1], K = one ? one : G[g][2]; double w = 0; int wk = 0;
    float *A = aligned_alloc(64, 4 * M * K + 128 & ~63), *B = aligned_alloc(64, 4 * N * K + 128 & ~63), *Q = aligned_alloc(64, 4 * M * N + 512 & ~63);
    for (int kd = 0; kd < 14; kd++) for (int r = 0; r < reps; r++) { for (int i = 0; i < M * K; i++) { double x = 2 * U() - 1; int ro = i / K, co = i % K; switch (kd) { case 1: x *= 1000; break; case 2: x = fabs(x); break; case 3: x *= 1e-4; break; case 4: if (i == 5) x = 1e6; break; case 5: if (ro == 1) x *= 1e4; break; case 7: x *= pow(10, ro % 7 - 3); break; case 8: x = U() < .03 ? x : 0; break; case 9: x = 0; break; case 10: x = 1; break; case 11: x *= 1e15; break; case 12: x *= 1e-15; break; case 13: x = floor(17 * U()) - 8; } A[i] = x; (void)co; }
      for (int i = 0; i < K * N; i++) { double x = 2 * U() - 1; int ro = i / N, co = i % N; switch (kd) { case 1: x *= 1000; break; case 2: x = fabs(x); break; case 3: x *= 1e4; break; case 6: if (co == 2) x *= 1e4; break; case 7: x *= pow(10, co % 7 - 3); break; case 10: x = 1; break; case 11: x *= 1e15; break; case 12: x *= 1e-15; break; case 13: x = floor(17 * U()) - 8; } B[i] = x; (void)ro; }
      double am = 0, bm = 0; for (int i = 0; i < M * K; i++) am = fmax(am, fabs(A[i])); for (int i = 0; i < K * N; i++) bm = fmax(bm, fabs(B[i])); double sc = am * bm > 0 ? am * bm : 1;
      float* C = Q + 16 + (r & 1); for (int i = -16; i < M * N + 16; i++) C[i] = NAN; f(A, B, C, M, N, K); for (int i = 1; i <= 15; i++) if (!isnan(C[-i]) || !isnan(C[M * N + i - 1])) bad++;
      for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) { double t = 0; for (int k = 0; k < K; k++) t += (double)A[i * K + k] * B[k * N + j]; double e = fabs(t - C[i * N + j]) / sc; if (!(e < 1e30)) bad++, e = 0; if (e > kw[kd]) kw[kd] = e; if (e > w) w = e, wk = kd; } }
    printf("%dx%dx%d worst %.2e (kind %d)  ", M, N, K, w, wk); all = fmax(all, w); }
  printf("\nKINDS"); for (int i = 0; i < 14; i++) printf(" %d:%.0e", i, kw[i]); printf("\nALL worst %.2e, bad %d  %s\n", all, bad, v[1]); return bad != 0; }
