# whole.py ENTRY.c OUTDIR : builds an entry whose tile calls go through a table, so that whole.cpp can run several versions of every tile inside real products. Knows the 1024 family of #35386, the 512 one of #37965 the 256 one of #34749 and the 2048 one of #37940.
import re, subprocess, sys
src, out = sys.argv[1], sys.argv[2]; s = open(src).read()
def wrap(L, name, new):
    o, i = '', 0
    while True:
        j = L.find(name + '(', i)
        if j < 0: return o + L[i:]
        k, d = j + len(name) + 1, 1
        while d: d += {'(': 1, ')': -1}.get(L[k], 0); k += 1
        o += L[i:j] + new % L[j + len(name):k]; i = k
if '#define LEAF(K,X)' in s:
    N = 1024; K = ['U0', 'U', '5a', '3a', '2b', '5b', '3b']; F = ['p128_store', 'p128_store_q'] + ['p128_add' + k for k in K] + ['p128_u3' + k for k in K]
    i = s.index('#define LEAF(K,X)'); e = s.index('\n', i); L = s[i:e]
    L = wrap(L, 'p128_store_q', 'TT_(1,p128_store_q,%s)'); L = re.sub(r'\bp128_store\(', 'P128S(', L); L = wrap(L, 'P128S', 'TT_(0,p128_store,%s)')
    L = wrap(L, 'p128_add##K', 'TT_(TI_##K,p128_add##K,%s)'); L = wrap(L, 'p128_u3##K', 'TT_(TI_##K+7,p128_u3##K,%s)'); s = s[:i] + L + s[e:]
    TI = 'enum { ' + ', '.join(f'TI_{k} = {n + 2}' for n, k in enumerate(K)) + ' };\n'
elif 'p128_snbq(' in s:
    N = 2048; F = ['p128_snbq_', 'p128_store', 'p128_add', 'p128_u3_']; TI = ''
    for k, f in ((0, 'p128_snbq'), (3, 'p128_u3')):
        m = re.search(r'^(#define %s\([^)]*\) )(%s_)(\(.*\))$' % (f, f), s, re.M); s = s[:m.start()] + m.group(1) + f'TT_({k},{m.group(2)},{m.group(3)})' + s[m.end():]
    i = s.index('first_panel_x1(C+CP(k)') if 'first_panel_x1(C+CP(k)' in s else s.index('p128_snbq(p,p+4096'); L = s[i:]; L = wrap(L, 'p128_store', 'TT_(1,p128_store,%s)'); L = wrap(L, 'p128_add', 'TT_(2,p128_add,%s)'); s = s[:i] + L
elif 'p128_u31' in s:
    N = 512; F = ['p128_store', 'p128_add', 'p128_u3'] + [f'p128_add{k}' for k in range(1, 8)] + [f'p128_u3{k}' for k in range(1, 8)]; TI = ''
    s = s.replace('p128_storea(B,N,C,A,X,I)', 'TT_(0,p128_storea,(B,N,C,A,X,I))').replace('p128_adda(B,N,C,A,X,I)', 'TT_(1,p128_adda,(B,N,C,A,X,I))')
    i = s.index('#define T32_LANE'); L = s[i:]; L = wrap(L, 'p128_u3a', 'TT_(2,p128_u3a,%s)'); L = wrap(L, 'p128_u3##K', 'TT_(9+K,p128_u3##K,%s)'); L = wrap(L, 'p128_add##K', 'TT_(2+K,p128_add##K,%s)'); s = s[:i] + L
else:
    N = 256; F = ['p128_store', 'p128_acc', 'p128_acc_nt', 'p128_acc_w', 'p128_p6', 'p128_p6_nt', 'p128_p6_w']; TI = ''
    for k, f in enumerate(F):
        m = re.search(r'^(#define %s\([^)]*\) )(%sa)(\(.*\))$' % (f, f), s, re.M); s = s[:m.start()] + m.group(1) + f'TT_({k},{m.group(2)},{m.group(3)})' + s[m.end():]
head = '#include <stdint.h>\n#include <x86intrin.h>\n' + TI + r"""
void *TT_code[24][8]; int TT_s[24]; unsigned TT_r[24]; uint32_t TT_t[24][8192]; uint8_t TT_c[24][8192], TT_p[24][8];
#define TT_(id, f, args) do { const int i_ = id, s_ = TT_s[i_]++, c_ = TT_p[i_][(s_ + TT_r[i_]) & 7]; __typeof__(&f) fn_ = (__typeof__(&f))TT_code[i_][c_]; const uint64_t q_ = __rdtsc(); fn_ args; TT_t[i_][s_] = __rdtsc() - q_; TT_c[i_][s_] = c_; } while (0)
"""
s = head + s; s = re.sub(r'(#define T[FG]_\(NAME,INI,LOOP,QA,QV\) static __attribute__\(\()noinline', r'\1noipa, noinline', s)
if N in (1024, 2048): s += '\nvoid *TT_keep[] = {' + ', '.join('(void *)' + f for f in F) + '};\n'
open(out + '/names.txt', 'w').write(f'{N} {len(F)} ' + ' '.join(F) + '\n')
open(out + '/whole.c', 'w').write(s)
subprocess.check_call(['gcc', '-O3', '-march=znver3', '-ffast-math', '-fno-math-errno', '-funroll-loops', '-shared', '-fPIC', '-w', out + '/whole.c', '-o', out + '/whole.so'])
subprocess.check_call([sys.executable, '-I', sys.argv[0].replace('whole.py', 'insitu.py'), out + '/whole.so', out] + F)
