# newer_first.py IN.c OUT.c : in every vfmadd231ps whose two multiplicands are registers, put the input that was written last
# first (AT&T order), the operand order Lexovian #44637 measured on Zen 3. Swapping the two factors of one FMA leaves every
# result bit-identical. Works on plain asm strings and on the one-instruction macros of entries written like #45009.
import re, sys
src = open(sys.argv[1]).read()
MAC = {'Bd','La','F','La3','Ls','U','U3','Ls3','x_uax','x_usi','x_bdi','x_m','x_f','x_s','x_wcx','x_u9','x_a','x_ucx','x_wsp','x_b8','x_wdx','x_usp'}
STORE = {'x_wcx','x_wsp','x_wdx'}; FMA = {'F','x_f'}
tok = re.compile(r'/\*.*?\*/|//[^\n]*|^[ \t]*#[^\n]*|"(?:[^"\\]|\\.)*"|\b(' + '|'.join(sorted(MAC, key=len, reverse=True)) + r')\(([^()]*)\)', re.S | re.M)
last = {}; n = [0]; swaps = [0, 0]; out = []; pos = 0
def wrote(r): n[0] += 1; last[r] = n[0]
def fma(a, b):  # True if b was written after a
    return last.get(b, -1) > last.get(a, -1)
def do_literal(lit):
    body = lit[1:-1]; parts = re.split(r'(\\n|;)', body); res = []
    for p in parts:
        s = p.strip()
        if not s or p in ('\\n', ';'): res.append(p); continue
        if s.endswith(':'): last.clear(); res.append(p); continue
        m = re.match(r'((?:\{[^}]*\}\s*)*)(\w+)\s+(.*)', s)
        if not m: res.append(p); continue
        op = m[2]; args = [a.strip() for a in re.split(r',(?![^(]*\))', m[3])]
        if op == 'vfmadd231ps' and len(args) == 3 and all(re.fullmatch(r'%ymm\d+', x) for x in args[:2]):
            swaps[1] += 1
            if fma(args[0], args[1]):
                swaps[0] += 1; p = p.replace(m[3], f'{args[1]},{args[0]},{args[2]}', 1)
        if args and re.fullmatch(r'%ymm\d+', args[-1]): wrote(args[-1])
        res.append(p)
    return '"' + ''.join(res) + '"'
for m in tok.finditer(src):
    out.append(src[pos:m.start()]); t = m.group(0); pos = m.end()
    if t.startswith(('/*', '//')) or t.lstrip().startswith('#'): out.append(t); continue
    if t.startswith('"'): out.append(do_literal(t)); continue
    name, a = m.group(1), [x.strip() for x in m.group(2).split(',')]
    if name in FMA:
        swaps[1] += 1
        if fma('%ymm' + a[0], '%ymm' + a[1]): swaps[0] += 1; t = f'{name}({a[1]},{a[0]},{a[2]})'
    if name not in STORE: wrote('%ymm' + a[-1])
    out.append(t)
out.append(src[pos:])
open(sys.argv[2], 'w').write(''.join(out)); print('FMAs', swaps[1], 'swapped', swaps[0])
