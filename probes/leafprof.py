# leafprof.py in.c out.c : time every routine called inside the 256 leaf of the 1024 entry #34635 (core cycles per call, per tile)
import re, sys
s = open(sys.argv[1]).read()
i = s.index('static __attribute__((noinline, noclone, hot, aligned(256), optimize("O2"))) void packed256_x1('); j = s.index('static int hp_init;')
body = s[i:j]; names = []
def w(m):
    k = len(names); names.append(m.group(1)); return 'T_(%d,%s);' % (k, m.group(0)[:-1])
body = re.sub(r'\b(first_panel_x1|first_panel_dual_x1|p128_store_q|p128_store|p128_u3|p128_add|packed_t23_x1|sa_s312_x1|sa_tail_x1)\([^;]*\);', w, body)
head = '''#include <stdio.h>
#include <x86intrin.h>
static unsigned long long T_a[64], T_n[64], T_l, T_c;
#define T_(k, x) do { unsigned long long q_ = __rdtsc(); x; T_a[k] += __rdtsc() - q_; T_n[k]++; } while (0)
static const char *T_s[] = {%s};
__attribute__((destructor)) static void T_dump(void) { double r = RATIO, all = 0; if (!T_n[0]) return; for (int k = 0; k < %d; k++) { fprintf(stderr, "RES %%-22s %%8.0f core cycles per call, %%5.1f calls per 256 product\\n", T_s[k], r * T_a[k] / T_n[k], (double)T_n[k] / T_n[%d]); all += r * T_a[k] / T_n[%d]; } fprintf(stderr, "RES sum per 256 product %%.0f\\n", all); }
''' % (','.join('"%s"' % n for n in names), len(names), names.index('sa_s312_x1'), names.index('sa_s312_x1'))
open(sys.argv[2], 'w').write(s[:i] + head + body + s[j:])
