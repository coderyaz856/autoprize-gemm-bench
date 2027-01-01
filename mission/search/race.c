/* race: compares builds given on standard input, one line "MODE CAND.so INC.so": every race runs in a fresh child with its own A, B, C (posix_memalign 64), blocks of calls in turns, the first call of a block not timed.
 * The results must be bit-identical (C starts as NaN). MODE s: stops early when the candidate is not faster; MODE f: all rounds. Prints: mean of ln(time INC / time CAND), its standard error, rounds; or "bad". */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
typedef void (*F)(const float*, const float*, float*, int, int, int);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static float *al(size_t n) { void *p; if (posix_memalign(&p, 64, n)) exit(9); return p; }
static int cmp(const void *a, const void *b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }
static double block(F f, float *A, float *B, float *C, int n, int in, int k) { double t[16]; f(A, B, C, n, n, n); for (int z = 0; z < k; z++) { double q = now(); for (int i = 0; i < in; i++) f(A, B, C, n, n, n); t[z] = now() - q; } qsort(t, k, sizeof *t, cmp); return k & 1 ? t[k / 2] : .5 * (t[k / 2] + t[k / 2 - 1]); }
static int race(int n, char mode, char *cn, char *in_, int maxr, int fd) {
  size_t N = 4ul * n * n; float *A = al(N), *B = al(N), *C = al(N), *D = al(N); uint64_t st = time(0) * 7919 + getpid(); for (long i = 0; i < (long)n * n; i++) { st = st * 6364136223846793005ull + 1442695040888963407ull; A[i] = (st >> 33) / 1073741824.f - 1; st = st * 6364136223846793005ull + 1442695040888963407ull; B[i] = (st >> 33) / 1073741824.f - 1; }
  char o[200]; int first = st >> 40 & 1; void *h[2]; for (int z = 0; z < 2; z++) { int w = z ^ first; h[w] = dlopen(w ? in_ : cn, RTLD_NOW | RTLD_LOCAL); if (!h[w]) { dprintf(fd, "bad load\n"); return 0; } }
  F f[2] = {(F)dlsym(h[0], "challenge_gemm"), (F)dlsym(h[1], "challenge_gemm")}; memset(C, 0xff, N); memset(D, 0xff, N); f[1](A, B, C, n, n, n); alarm(20); f[0](A, B, D, n, n, n); alarm(0); if (memcmp(C, D, N)) { double e = 0; for (long i = 0; i < (long)n * n; i++) e = fmax(e, fabsf(C[i] - D[i])); dprintf(fd, "bad result %g\n", e); return 0; }
  int in = (int)ceil(3e-3 / (2e-9 * n * n * n / 140)), k = 3; double s = 0, q = 0, v[4096]; int r = 0;
  for (; r < maxr; r++) { double t[2]; for (int z = 0; z < 2; z++) { int w = (z + r) & 1; t[w] = block(f[w], A, B, C, n, in, k); } v[r] = log(t[1] / t[0]); int m = r + 1; if (mode == 's' && m >= 5) { double w[4096]; memcpy(w, v, m * sizeof *w); qsort(w, m, sizeof *w, cmp); int c = m / 5; s = 0; for (int i = c; i < m - c; i++) s += w[i]; s /= m - 2 * c; q = 0; for (int i = c; i < m - c; i++) q += (w[i] - s) * (w[i] - s); double se = sqrt(q / (m - 2 * c) / m) * 1.6; if (s + se < 4e-4) { r++; break; } } }
  qsort(v, r, sizeof *v, cmp); int c = r / 5; s = 0; for (int i = c; i < r - c; i++) s += v[i]; s /= r - 2 * c; q = 0; for (int i = c; i < r - c; i++) q += (v[i] - s) * (v[i] - s); snprintf(o, sizeof o, "%.6f %.6f %d\n", s, sqrt(q / (r - 2 * c) / r) * 1.6, r); if (write(fd, o, strlen(o)) < 0) return 1; return 0; }
int main(int c, char **v) { int n = atoi(v[1]), maxr = atoi(v[2]); char line[2000]; setvbuf(stdout, 0, _IONBF, 0);
  while (fgets(line, sizeof line, stdin)) { char m, a[900], b[900]; if (sscanf(line, " %c %899s %899s", &m, a, b) != 3) continue; int p[2]; if (pipe(p)) return 1; pid_t k = fork(); if (!k) { close(p[0]); _exit(race(n, m, a, b, maxr, p[1])); } close(p[1]); char o[300]; int g = 0, x; while ((x = read(p[0], o + g, sizeof o - 1 - g)) > 0) g += x; o[g] = 0; close(p[0]); int st; waitpid(k, &st, 0); fputs(g && o[g - 1] == '\n' ? o : "bad crash\n", stdout); } return 0; }
