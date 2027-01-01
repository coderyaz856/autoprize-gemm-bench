# compact.py IN.c OUT.c [HEADER.txt] : makes a 1024 entry (#35386 family) written by apply.py shorter without changing the compiled code: unused tile macros out, short names inside the tile macros, long history comments replaced by the header text (licence and credit lists stay)
import re, subprocess, sys, tempfile, os
src, out = sys.argv[1:3]; s = open(src).read()
def text(c):
    d = tempfile.mkdtemp(); open(d + '/x.c', 'w').write(c); subprocess.check_call(['gcc', '-O3', '-march=znver3', '-ffast-math', '-fno-math-errno', '-funroll-loops', '-shared', '-fPIC', '-w', d + '/x.c', '-o', d + '/x.so'])
    return subprocess.check_output(['objdump', '-d', '-s', '-j', '.text', '-j', '.rodata', d + '/x.so'], text=True).split('\n', 3)[3]
ref = text(s)
# unused macros of the old tiles
for _ in range(4):
    for n in re.findall(r'^#define ((?:[GHZ]\d)|T4_|EN_|BL|BL1|BL_\d+|QS_|FS)\b', s, re.M):
        if n in ('QS_', 'FS'): continue
        body = re.sub(r'^#define %s\b.*\n' % n, '', s, flags=re.M)
        if not re.search(r'\b%s\b' % n, re.sub(r'^#undef .*$', '', body, flags=re.M)) and not (n.startswith('BL_') and 'BL_##O' in body): s = body
if 'T4_(' not in s: s = re.sub(r'^#undef (QS_|FS)\n', '', s, flags=re.M); s = re.sub(r'^#define (QS_|FS\(o,w,b,r\)) .*\n', '', s, flags=re.M) if 'T4X_' in s and not re.search(r'EN_\(', s) else s
short = {'"addq $-14336,%%rax\\n\\t"': 'j1', '"addq $128,%%rdx\\n\\t"': 'j2', '"addq $8,%%rdi\\n\\t"': 'j3', '"addq $256,%%rsi\\n\\t"': 'j4', '"leaq (%%r8,%%r11,2),%%r8\\n\\t"': 'j5', '"movl $8,%%r10d\\n\\t"': 'j6', '"addq $256,%%r12\\n\\t"': 'k2', '"addq $256,%%r13\\n\\t"': 'k3', '"addq $256,%%r15\\n\\t"': 'k5', '"addq $256,%%rbx\\n\\t"': 'k6', '"addq $512,%%rbx\\n\\t"': 'k7', '"nop\\n\\t"': 'k8', 'F(H,(%%r8,%%r11))': 'i1', 'F(H,(%%r8))': 'i0'}
fn = [(r'F\(t0,(\d+)\(%%rsi\)\)', r'e(\1)', '#define e(o) F(t0,o(%%rsi))'), (r'F\(t1,(\d+)\(%%rbx\)\)', r'f(\1)', '#define f(o) F(t1,o(%%rbx))'), (r'"prefetcht0 (\d+)\(%%r12\)\\n\\t"', r'g(\1)', '#define g(o) F(t0,o(%%r12))')]
for reg, c in (('rsi', ''), ('rbx', 'b'), ('r12', '2'), ('r13', '3'), ('r15', '5')):
    for op in 'SPR': l = op.lower() + c; fn.append((op + r'\((\d+),%%' + reg + r',(\d+)\)', l + r'(\1,\2)', f'#define {l}(o,r) {op}(o,%%{reg},r)'))
used = {}; nops = {}
def line(m):
    t = m.group(2)
    for a, b in short.items():
        if a in t: t = t.replace(a, ' ' + b + ' '); used[b] = a
    for a, b, d in fn:
        t, n = re.subn(a, b, t)
        if n: used[b] = d
    def nop(q): k = len(q.group(1).split(',')); nops[k] = q.group(0); return f' n{k} '
    t = re.sub(r'"\.byte ([0-9a-fx,]+)\\n\\t"', nop, t); t = re.sub(r'\s+', ' ', t); t = re.sub(r'\) ', ')', t); return m.group(1) + ' ' + t.strip()
s = re.sub(r'^(#define [GHZ]_\w+\([^)]*\)) (.*)$', line, s, flags=re.M)
defs = [v if v.startswith('#define') else f'#define {k} {v}' for k, v in used.items()] + [f'#define n{k} {v}' for k, v in nops.items()]
i = s.index('#define T4X_') if 'T4X_' in s else s.index('#define TF_'); s = s[:i] + '\n'.join(defs) + '\n' + s[i:]
names = [re.match(r'#define (\w+)', d).group(1) for d in defs]; j = s.index('#undef L\n'); s = s[:j] + ''.join(f'#undef {n}\n' for n in names) + s[j:]
if len(sys.argv) > 3:
    lic = re.search(r'/\* MIT License.*?\*/\n', s, re.S).group(0); spdx = re.search(r'/\* SPDX-License-Identifier: MIT.*?\*/\n', s, re.S).group(0); k = s.index(spdx) + len(spdx); inc = '#include <errno.h>\n' if '#include <errno.h>' in s[:k] else ''
    s = open(sys.argv[3]).read() + lic + spdx + inc + s[k:]
# C code after the tiles: comments out (what they say about origin is in the header), short names for long repeated text
def outside(x): return ''.join(t if t.startswith('"') else re.sub(r'/\*.*?\*/', ' ', t, flags=re.S) for t in re.split(r'("(?:[^"\\]|\\.)*")', x))
j = s.index('#undef L\n'); k = s.index('__asm__(".section .text.hot'); b = s[:k]; t = s[k:]
t = re.sub(r'/\*(?:(?!\*/).)*\*/', lambda m: m.group(0) if 'autoprize-gemm-bench' in m.group(0) else ' ', t, flags=re.S)
rep = [('_Pragma("GCC unroll 4")', 'U4_'), ('_Pragma("GCC unroll 2")', 'U2_'), ('_Pragma("GCC unroll 3")', 'U3_'), ('_mm256_setzero_ps()', 'ZV_'), ('const float *restrict ', 'CFR '), ('float *restrict ', 'FR '), ('static __attribute__((noinline, noclone, hot, aligned(64), optimize("O3")))', 'FN2'), ('_mm256_castps256_ps128', 'LO_'), ('_mm256_shuffle_ps', 'SH_'), ('_mm256_fmadd_ps', 'FM_')]
at = t.index('typedef __m256 V;'); h, r = t[:at], t[at:]; add = ''
for x, n in rep:
    if n == 'FN2': continue
    c = r.count(x)
    if c * (len(x) - len(n)) > len(x) + 20: r = r.replace(x, n); add += f'#define {n.strip()} {x.strip()}\n'
r = re.sub(r'_mm_prefetch\(\(const char \*\)\(([^()]*)\), _MM_HINT_T0\)', r'PF0(\1)', r); r = re.sub(r'_mm_prefetch\(\(const char \*\)\(([^()]*)\), _MM_HINT_T1\)', r'PF1(\1)', r)
def tight(l):
    if l.startswith('#define') and '"' in l and not l.startswith(('#define ONE_', '#define PUT', '#define ALL_')): return l
    q = re.split(r'("(?:[^"\\]|\\.)*")', l)
    for z in range(0, len(q), 2):
        d = re.match(r'#\w+ \w+(\([^)]*\))? ?', q[z]) if z == 0 and l.startswith('#') else None; pre = d.group(0) if d else ''; u = q[z][len(pre):]
        u = re.sub(r' *([=+\-*/<>?:;,{}()&|^!%\[\]]) *', r'\1', u) if not re.search(r'[+\-&] [+\-&]', u) else re.sub(r' *([=?:;,{}()\[\]]) *', r'\1', u); q[z] = pre + re.sub(r' {2,}', ' ', u)
    return ''.join(q)
r = '\n'.join(tight(l) for l in r.split('\n')); s = b + h + add + r
s = re.sub(r'[ \t]+$', '', s, flags=re.M); s = re.sub(r'\n{2,}', '\n', s); now = text(s); open(out, 'w').write(s)
print(len(s.encode()), 'bytes, compiled code', 'identical' if now == ref else 'DIFFERENT')
