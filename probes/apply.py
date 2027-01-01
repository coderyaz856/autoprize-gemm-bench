# apply.py ENTRY.c OUT.c WHOLEDIR ORDERS.txt : writes the tile versions found by whole.cpp back into the tile macros of the 1024 entry (#35386 family) or the 2048 entry (#37940), each loop at the place in its page where it was timed.
# ORDERS.txt holds lines "FUNC H 4 ..;G 64 ..;Z n ..;P 1 p;" (a negative index: a prefetch switched off). The compiled loops are compared with the timed ones byte by byte.
import re, subprocess, sys, tempfile
src, out, wd, of = sys.argv[1:5]; s = open(src).read().replace('\\\n', ''); made = {}; TOK = re.compile(r'(?:W[34] )?[A-Z][A-Z0-9]*\((?:[^()]|\([^()]*\))*\)|"[^"]*"')
NOP = {3: '0x0f,0x1f,0', 4: '0x0f,0x1f,0x40,0', 5: '0x0f,0x1f,0x44,0,0', 6: '0x66,0x0f,0x1f,0x44,0,0', 7: '0x0f,0x1f,0x80,0,0,0,0', 8: '0x0f,0x1f,0x84,0,0,0,0,0', 9: '0x66,0x0f,0x1f,0x84,0,0,0,0,0'}
nopb = lambda n: bytes(int(x, 0) for x in NOP[n].split(','))
def macro(name, upto, par=r'\([^)]*\)'): return [x for x in re.finditer(r'^#define %s(%s) ?(.*)$' % (name, par), s[:upto], re.M)][-1].groups()
def code(so, f):
    base = int([l.split()[0] for l in subprocess.check_output(['nm', so], text=True).splitlines() if re.fullmatch(re.escape(f) + r'(\.\w+\.\d+)?', l.split()[-1])][0], 16); d = subprocess.check_output(['objdump', '-d', '--insn-width=16', f'--start-address={base}', f'--stop-address={base + 12000}', so], text=True); r = []
    for l in d.splitlines():
        m = re.match(r'\s*([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*(.*)', l)
        if m: r.append((int(m.group(1), 16), bytes.fromhex(m.group(2).replace(' ', '')), m.group(3)))
    return base, r
def loop(r):  # bytes from the H block to the closing jne, and the address of its start
    e = [k for k, x in enumerate(r) if x[2].startswith('jne')][0]; t = int(re.search(r'([0-9a-f]+) <', r[e][2]).group(1), 16); b = [k for k, x in enumerate(r) if x[0] == t][0]; return t, b, e
want = {}; first = True
for line in open(of):
    if not line.strip(): continue
    f, o = line.split(None, 1); ord_ = {x.split()[0]: [int(k) for k in x.split()[2:]] for x in o.split(';') if x.strip()}
    base, r = code(wd + '/whole.so', f); t, b, e = loop(r); L = [l.rstrip('\n') for l in open(f'{wd}/{f}.lst')]; bl = {}; i = 1; img = b''.join(x[1] for x in r[b:e + 1]); at = {x[0]: x for x in r}
    while i < len(L):
        nm, c, n = L[i].split(); c, n = int(c), int(n); bl[nm] = [[(int(x.split()[0]), int(x.split()[1])) for x in L[i + 1 + q * n:i + 1 + (q + 1) * n]] for q in range(c)]; i += 1 + c * n
        for q in bl[nm]: new = b''.join(at[base + q[abs(k) - 1][0]][1] if k > 0 else nopb(q[-k - 1][1]) for k in ord_[nm]); p = q[0][0] + base - t; img = img[:p] + new + img[p + len(new):]
    X = (t - base + 64 * (ord_['P'][0] - 1)) & 4095; want[f] = (img, X)
    m = re.search(r'^(T[FG]_)\(%s,(.*?)T4_\((\d+),(\w+),(\w+),(\w+)\)' % f, s, re.M); assert m, f; new = []; use = {}
    qs = macro('QS_', m.start(), '')[1]; qs = [f'"{x}\\n\\t"' for x in ''.join(re.findall(r'"([^"]*)"', qs)).split('\\n\\t') if x]
    tail = ['"addq $-14336,%%rax\\n\\t"', '"addq $128,%%rdx\\n\\t"', '"addq $8,%%rdi\\n\\t"', '"addq $256,%%rsi\\n\\t"'] + qs + ['"leaq (%%r8,%%r11,2),%%r8\\n\\t"', '"movl $8,%%r10d\\n\\t"']
    for key, mac in (('G', m.group(4)), ('H', m.group(5)), ('Z', m.group(6))):
        par, body = macro(mac, m.start()); tk = []
        for x in TOK.findall(body):
            pre, core = (x[:3], x[3:]) if x[:3] in ('W3 ', 'W4 ') else ('', x)
            if core.startswith('FS('):
                a = core[3:-1].split(','); fs = macro('FS', m.start(), r'\(o,w,b,r\)')[1]; parts = TOK.findall(re.sub(r'\b([owbr])\b(?=[,)])', lambda q: dict(zip('owbr', a))[q.group(1)], fs)); parts[0] = pre + parts[0]; tk += parts
            else: tk.append(x)
        if key == 'Z': tk += tail
        assert len(tk) == len(ord_[key]) == len(bl[key][0]), (f, key, len(tk), len(ord_[key])); text = f'{par} ' + ' '.join(tk[k - 1] if k > 0 else '".byte %s\\n\\t"' % NOP[bl[key][0][-k - 1][1]] for k in ord_[key]) + '\n'
        if (key, text) not in made: made[key, text] = f'{key}_{f}'; new.append(f'#define {key}_{f}' + text)  # tiles with the same block share its macro
        use[key] = made[key, text]
    if first: new.insert(0, '/* autoprize-gemm-bench: from here on every tile has its own order (G_, H_, Z_) and a fixed place in its page, found by timing eight versions of each tile against each other inside whole products, moving single instructions. Timing tiles inside whole calls follows tcb_dna and SohaibAli9. */\n#define T4X_(X,G,G0,Z) "movl $8,%%r10d\\n\\tjmp 1f\\n\\t.p2align 12\\n\\t.skip " #X ",0x90\\n\\t1:\\n\\t" G0(-512,0) "2:\\n\\t" G(-512,0,0,8) G(0,8,512,16) G(512,16,1024,24) "decl %%r10d\\n\\tjz 3f\\n\\t" G(1024,24,1536,128) "addq $128,%%rdx\\n\\taddq $2048,%%rax\\n\\tjmp 2b\\n\\t.p2align 4,0x90\\n\\t3:\\n\\t" Z(1024,24) "decl %%r9d\\n\\tjnz 1b\\n\\t"\n'); first = False
    ln = s[m.start():s.index('\n', m.start())]; l2 = ln.replace(f'T4_({m.group(3)},{m.group(4)},{m.group(5)},{m.group(6)})', f'T4X_({X},{use["G"]},{use["H"]},{use["Z"]})'); s = s[:m.start()] + ''.join(new) + l2 + s[m.start() + len(ln):]
open(out, 'w').write(s); so = tempfile.mkdtemp() + '/x.so'; subprocess.check_call(['gcc', '-O3', '-march=znver3', '-ffast-math', '-fno-math-errno', '-funroll-loops', '-shared', '-fPIC', '-w', out, '-o', so]); ok = 0
for f, (img, X) in want.items():
    base, r = code(so, f); t, b, e = loop(r); got = b''.join(x[1] for x in r[b:e + 1]); d = [k for k in range(min(len(got), len(img))) if got[k] != img[k]]
    # the fillers in front of the third label may be written as other nops of the same length
    assert len(got) == len(img) and (t & 4095) == X, (f, len(got), len(img), t & 4095, X); assert len(d) <= 15, (f, len(d), d[:4]); ok += 1
print(ok, 'tile loops written, compared with the timed ones;', len(s), 'characters')
