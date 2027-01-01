/* hints.c: hints ENTRY.so N : checks that every page an entry gives a hint for (madvise) holds a part of A, B or C, or belongs to the entry's own memory. madvise is replaced here and only noted. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
static uintptr_t R[4096][2]; static int nr; int madvise(void *p, size_t n, int k) { if (nr < 4096) R[nr][0] = (uintptr_t)p, R[nr][1] = (uintptr_t)p + n, nr++; return 0; }
static uintptr_t own[64][2]; static int no; static const char *me; static int cb(struct dl_phdr_info *i, size_t s, void *d) { char a[4096], b[4096]; if (!realpath(me, a) || !i->dlpi_name[0] || !realpath(i->dlpi_name, b) || strcmp(a, b)) return 0; for (int k = 0; k < i->dlpi_phnum; k++) if (i->dlpi_phdr[k].p_type == PT_LOAD) { uintptr_t x = i->dlpi_addr + i->dlpi_phdr[k].p_vaddr; own[no][0] = x & ~4095ul, own[no][1] = x + i->dlpi_phdr[k].p_memsz + 4095 & ~4095ul; no++; } return 0; }
int main(int c, char **v) { int n = atoi(v[2]), bad = 0; size_t z = 4ul * n * n; me = v[1];
  int T = c > 3 ? atoi(v[3]) : 200; for (int t = 0; t < T; t++) { fflush(stdout); pid_t q = fork(); if (q) { int s; waitpid(q, &s, 0); bad += s != 0; continue; } srand(t + 1);
    void (*f)(const float*, const float*, float*, int, int, int) = dlsym(dlopen(me, RTLD_NOW), "challenge_gemm"); dl_iterate_phdr(cb, 0); char *b = mmap(0, 3 * z + (64ul << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); if (b == MAP_FAILED) _exit(2);
    static const long gaps[] = {0, 32, 64, 4032, 4096, 4160, 8192, 12288, 65536, 2097152, 5000000}; char *p = b + 64 * (rand() % 40000), *m[3]; int o[3] = {0, 1, 2}; for (int i = 2; i; i--) { int j = rand() % (i + 1), x = o[i]; o[i] = o[j]; o[j] = x; } for (int i = 0; i < 3; i++) { m[o[i]] = p; p += z + (gaps[rand() % 11] & ~31l); }
    f((float*)m[0], (float*)m[1], (float*)m[2], n, n, n); long pages = 0, foreign = 0, inside = 0;
    for (int i = 0; i < nr; i++) for (uintptr_t a = R[i][0] & ~4095ul; a < R[i][1]; a += 4096) { int ok = 0; for (int k = 0; k < no; k++) ok |= a >= own[k][0] && a < own[k][1]; int w = 0; for (int k = 0; k < 3; k++) w |= a < (uintptr_t)m[k] + z && a + 4096 > (uintptr_t)m[k]; pages++; inside += w; foreign += !ok && !w; }
    if (foreign) printf("FAIL layout %d: %ld of %ld pages belong to someone else\n", t, foreign, pages); if (t < 3) printf("layout %d: %d hints, %ld pages, %ld in A, B, C, %ld foreign\n", t, nr, pages, inside, foreign); fflush(stdout); _exit(foreign != 0); }
  printf("size %d: %d memory layouts, %d with a hint for foreign pages\n", n, T, bad); return bad != 0; }
