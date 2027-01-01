# compact_asm.py IN.c OUT.c [HEADER.txt] : shortens any entry without changing the compiled code: header text and licence kept, other comments out (their origin notes are in the header), unused macros out, short names for long repeated text
import re, subprocess, sys, tempfile
src, out = sys.argv[1:3]; s = open(src).read()
def text(c):
    d = tempfile.mkdtemp(); open(d + '/x.c', 'w').write(c); subprocess.check_call(['gcc', '-O3', '-march=znver3', '-ffast-math', '-fno-math-errno', '-funroll-loops', '-shared', '-fPIC', '-w', d + '/x.c', '-o', d + '/x.so'])
    return subprocess.check_output(['objdump', '-d', '-s', '-j', '.text', '-j', '.rodata', d + '/x.so'], text=True).split('\n', 3)[3]
ref = text(s); STR = r'("(?:[^"\\]|\\.)*")'; lic = [c for c in re.findall(r'/\*.*?\*/', s, re.S) if 'Permission is hereby granted' in c][0]; assert 'Copyright (c)' in lic
own = re.search(r'/\* autoprize-gemm-bench:.*?\*/\n', s, re.S)
keep = own.group(0).strip() if own else None
s = re.sub(r'"(?:[^"\\\n]|\\.)*"|/\*.*?\*/|//[^\n]*', lambda m: m.group(0) if m.group(0)[0] == '"' or m.group(0) == keep else ' ', s, flags=re.S)
s = re.sub(r'[ \t]*\\\n[ \t]*', ' ', s); s = re.sub(r'\n\s*', '\n', s).lstrip()
# joined lines: strings next to each other become one string; blanks between macro calls go
def tight(l):
    q = re.split(STR, l)
    for z in range(0, len(q), 2):
        d = re.match(r'#\s*\w+ +\w+(\([^)]*\))? ?', q[z]) if z == 0 and l.startswith('#') else None; pre = d.group(0) if d else ''; u = q[z][len(pre):]
        if l.startswith(('#include', '#pragma')): continue
        u = re.sub(r' *([=*/<>?:;,{}()|^!%\[\]]) *', r'\1', u) if '##' not in u and not re.search(r'#\w', u) else u
        q[z] = re.sub(r', ', ',', pre) + re.sub(r' {2,}', ' ', u) if d else re.sub(r' {2,}', ' ', u)
    return ''.join(q).strip()
s = '\n'.join(tight(l) for l in s.split('\n') if l.strip())
for _ in range(6):
    gone = 0
    for n in set(re.findall(r'^#define (\w+)', s, re.M)):
        b = re.sub(r'^#(define|undef) %s\b.*\n' % n, '', s, flags=re.M)
        if not re.search(r'\b%s\b' % n, b) and not re.search(r'##|\b_MM_|GNU', re.search(r'^#define %s.*' % n, s, re.M).group(0)) and not any(n.startswith(p) for p in re.findall(r'(\w+)##', s)): s = b; gone += 1
    if not gone: break
rep = ['_Pragma("GCC unroll 4")', '_Pragma("GCC unroll 2")', '_Pragma("GCC unroll 3")', '_mm256_setzero_ps()', 'const float*restrict ', 'const float*', 'float*restrict ', '_mm256_castps256_ps128', '_mm256_shuffle_ps', '_mm256_fmadd_ps', '_mm256_fmsub_ps', '_mm256_fnmadd_ps', '_mm256_load_ps', '_mm256_loadu_ps', '_mm256_store_ps', '_mm256_storeu_ps', '_mm256_stream_ps', '_mm256_add_ps', '_mm256_sub_ps', '_mm256_mul_ps', '_mm256_broadcast_ss', '_mm256_set1_ps', '_mm256_max_ps', '_mm256_andnot_ps', '_mm256_unpacklo_ps', '_mm256_unpackhi_ps', '_mm256_permute2f128_ps', '_mm256_insertf128_ps', '_mm_prefetch', '__attribute__', '__asm__ __volatile__', 'unsigned long', '(const char*)', '_MM_HINT_T0', '_MM_HINT_T1', 'aligned(64)', 'noinline', 'static inline ']
i = [m.end() for m in re.finditer(r'^#include.*\n', s, re.M)][-1]; head, body = s[:i], s[i:]; add = ''; free = iter(a + b + '_' for a in 'QXYZ' for b in 'abcdefghijklmnopqrstuvwxyz')
for x in rep:
    parts = re.split(STR, body); c = sum(t.count(x) for t in parts[::2]) if '"' not in x else body.count(x)
    n = next(free)
    while n in s: n = next(free)
    if c * (len(x) - len(n)) <= len(x) + 14: continue
    w = n + (' ' if x[-1] in ' ' else '')
    if '"' in x: body = body.replace(x, n + ' ')
    else: body = ''.join(t if k % 2 else re.sub((r'(?<!\w)' if x[0].isalnum() or x[0] == '_' else '') + re.escape(x) + (r'(?!\w)' if x[-1].isalnum() or x[-1] == '_' else ''), (w if x[-1] != '*' else n + ' '), t) for k, t in enumerate(parts))
    add += f'#define {n} {x.strip()}\n'
cred = ''  # every earlier entry and every copyright line that the comments name stays
hd = open(sys.argv[3]).read() if len(sys.argv) > 3 else ''; o = open(src).read(); ids = sorted({x for c in re.findall(r'/\*.*?\*/', o, re.S) for x in re.findall(r'#(\d{3,5})\b', c)} - set(re.findall(r'#(\d{3,5})\b', hd)), key=int); cp = sorted({re.sub(r'\s+', ' ', x).strip(' */') for x in re.findall(r'Copyright \(c\)[^\n]*', o)} - set(re.sub(r'\s+', ' ', x).strip(' */') for x in re.findall(r'Copyright \(c\)[^\n]*', lic)))
if ids: cred += '/* Every other earlier entry credited in the direct source (all MIT): ' + ' '.join('#' + x for x in ids) + ' */\n'
if cp: cred += '/* ' + '; '.join(cp) + ' */\n'
s = hd + cred + lic + '\n' + head + add + body; now = text(s); open(out, 'w').write(s)
print(len(s.encode()), 'bytes, compiled code', 'identical' if now == ref else 'DIFFERENT')
