/* ids1024.c: tests the buffer numbers of our 1024 entry. Build: gcc -O2 -march=znver3 -w -DENTRY='"ours_1024_late_corrections.c"' ids1024.c -o ids1024 -lm ; run: ./ids1024
 * For each of the 8 placements: every buffer finds its own record, no two share a place or overlap, all lie inside the workspace; every other pointer sets c_bad. */
#include <stdio.h>
#include ENTRY
int main(void) { long bad = 0, n = 0; for (int h = 0; h < 8; h++) { SR = SH[h]; memset(ID, 0, sizeof ID); const float *b[NC]; int m = 0; for (int k = 0; k < NW; k++) b[m++] = at(k); const float *X = at(6), *U = at(7); for (int k = 0; k < 4; k++) b[NW + k] = X + k * PBUF, b[NW + 4 + k] = U + k * PBUF, b[NW + 8 + k] = at(11) + k * PBUF; m = NW + 12;
    if (m != NC) { printf("records %d, buffers %d\n", NC, m); bad++; } for (int i = 0; i < NC; i++) c_id(i, b[i]);
    for (int i = 0; i < NC; i++) { c_bad = 0; if (co(b[i]) != CO + i || c_bad) bad++, printf("placement %d buffer %d has the wrong record\n", h, i); if (b[i] < AR.s.b || (const char*)(b[i] + PBUF) > (const char*)(&AR + 1)) bad++, printf("placement %d buffer %d outside\n", h, i); for (int j = 0; j < i; j++) { long d = labs(b[i] - b[j]); if (d < PBUF) bad++, printf("placement %d buffers %d and %d overlap\n", h, j, i); } }
    for (long o = 0; o < (long)(sizeof AR / 4) - 1; o += 8) { const float *p = AR.s.b + o; int is = 0; for (int i = 0; i < NC; i++) is |= p == b[i]; c_bad = 0; co(p); n++; if (c_bad == is) bad++; } c_bad = 0; co(AR.s.b - 64); if (!c_bad) bad++; c_bad = 0; co((float*)(&AR + 1) + 4096); if (!c_bad) bad++; }
  printf("%ld places tested, %ld problems\n", n, bad); return bad != 0; }
