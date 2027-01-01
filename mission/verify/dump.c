/* dump.c LIB N: writes C for 200 fixed random inputs (several ranges, C at offsets 0, 4 and 32 bytes) to stdout, for byte comparison */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
int main(int c, char **v) {
  typedef void (*F)(const float*, const float*, float*, int, int, int);
  F f = (F)dlsym(dlopen(v[1], RTLD_NOW), "challenge_gemm"); int n = atoi(v[2]); size_t z = (size_t)n * n;
  float *a = aligned_alloc(64, z * 4), *b = aligned_alloc(64, z * 4), *q = aligned_alloc(64, z * 4 + 128); uint64_t s = 88172645463325252ull;
  for (int t = 0; t < 200; t++) {
    float sc = (t % 4 == 0) ? 1 : (t % 4 == 1) ? 1000 : (t % 4 == 2) ? 1e-3f : 37.5f;
    for (size_t i = 0; i < z; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; a[i] = sc * ((double)(s >> 11) / 9007199254740992.0 * 2 - 1); s ^= s << 13; s ^= s >> 7; s ^= s << 17; b[i] = ((double)(s >> 11) / 9007199254740992.0 * 2 - 1); }
    float *C = q + (t % 3 == 0 ? 0 : t % 3 == 1 ? 1 : 8); f(a, b, C, n, n, n); fwrite(C, 4, z, stdout);
  }
  return 0;
}
