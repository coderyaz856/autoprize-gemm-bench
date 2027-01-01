# prof1024.py IN OUT : time every routine of the #35386 family of 1024 entries (core cycles per call and share of the whole)
import re, sys
s = open(sys.argv[1]).read(); names = []
def key(n):
    if n not in names: names.append(n)
    return names.index(n)
def wrap(text, pat):
    out, i = [], 0
    for m in re.finditer(pat, text):
        if m.start() < i: continue
        j, d = m.end(), 1
        while d: d += {'(': 1, ')': -1}.get(text[j], 0); j += 1
        if text[j] != ';': continue
        out.append(text[i:m.start()] + 'T_(%d, %s)' % (key(m.group(1)), text[m.start():j])); i = j
    return ''.join(out) + text[i:]
i = s.index('#define LEAF(K,X)'); e = s.index('\n', i); L = wrap(s[i:e], r'\b(p128_store_q|p128_store|p128_u3|p128_add|first_panel_dual|first_panel|packed_t23|sa_s312|sa_tail|KM|c_x|c_e|c_end|two_rows)(?:##K)?\(')
j = s.index('/* one 512 product'); R = wrap(s[j:], r'\b(mid_a|mid_b|top_a|top_b|out1|out2|pack_a|pack_b|leaves_a|leaves_b)\(')
head = '''#include <stdio.h>
#include <x86intrin.h>
static unsigned long long T_a[64], T_n[64];
#define T_(k, x) do { unsigned long long q_ = __rdtsc(); x; T_a[k] += __rdtsc() - q_; T_n[k]++; } while (0)
static const char *T_s[] = {%s};
__attribute__((destructor)) static void T_dump(void) { double r = RATIO, c = T_n[%d] / 4.0 / 49; for (int k = 0; k < %d; k++) fprintf(stderr, "RES %%-18s %%9.0f core cycles per call, %%8.1f calls, %%8.3f Mcycles per product\\n", T_s[k], r * T_a[k] / T_n[k], T_n[k] / c, r * T_a[k] / c * 1e-6); }
''' % (','.join('"%s"' % n for n in names), names.index('p128_store_q'), len(names))
a = s.index('#define LEAF_AT') if '#define LEAF_AT' in s else 0
open(sys.argv[2], 'w').write('#include <stdint.h>\n' + head + s[:i] + L + s[e:j] + R)
