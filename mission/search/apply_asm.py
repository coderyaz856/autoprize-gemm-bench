# apply_asm.py ENTRY.c OUT.c WHOLEDIR ORDERS.txt : like apply.py, for tiles written as whole functions in file level assembly (#37965 at 512, #34749 at 256, p128_snbq_ of #37940 at 2048).
# Every tile named in ORDERS.txt is written anew from the timed machine code in the order that was found, as short macros; the result is assembled and compared with the timed loop byte by byte.
import re, subprocess, sys, tempfile, os
src, out, wd, of = sys.argv[1:5]; s = open(src).read(); tmp = tempfile.mkdtemp()
NOP = {3: '0x0f,0x1f,0', 4: '0x0f,0x1f,0x40,0', 5: '0x0f,0x1f,0x44,0,0', 6: '0x66,0x0f,0x1f,0x44,0,0', 7: '0x0f,0x1f,0x80,0,0,0,0', 8: '0x0f,0x1f,0x84,0,0,0,0,0', 9: '0x66,0x0f,0x1f,0x84,0,0,0,0,0'}
nopb = lambda n: bytes(int(x, 0) for x in NOP[n].split(','))
def code(so, f):
    base = [int(l.split()[0], 16) for l in subprocess.check_output(['nm', so], text=True).splitlines() if l.split()[-1] == f][0]; r = []
    for l in subprocess.check_output(['objdump', '-d', '--insn-width=16', f'--start-address={base}', f'--stop-address={base + 13000}', so], text=True).splitlines():
        m = re.match(r'\s*([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*(.*)', l)
        if m: r.append((int(m.group(1), 16) - base, bytes.fromhex(m.group(2).replace(' ', '')), re.sub(r'\s+', ' ', re.sub(r'\{\w+\}\s*', '', m.group(3)).split('#')[0]).strip().replace(', ', ',')))
        if r and r[-1][2] == 'ret': break
    return base, r
target = lambda x, base: int(re.search(r'\b([0-9a-f]+) <', x[2]).group(1), 16) - base
def asm(text):  # hexadecimal displacements as decimal ones
    return re.sub(r'(-?)0x([0-9a-f]+)', lambda m: str((lambda v: v - (1 << 64) if v >> 63 else v)(int(m.group(2), 16)) * (-1 if m.group(1) else 1)), text)
def encodings(want):  # text and bytes of every instruction -> the prefixes that give these bytes, the shortest first
    P = ['', '{vex3} ', '{disp32} ', '{vex3} {disp32} ']; todo = sorted(set(want)); res = {}
    for p in P:
        left = [w for w in todo if not p or (w[0][0] == 'v' and ('vex3' not in p or w[0][:4] != 'vxor') and ('disp32' not in p or '(%' in w[0]))]
        open(tmp + '/e.s', 'w').write(''.join(f'.p2align 5,0xcc\n{p}{t}\n' for t, b in left)); subprocess.run(['as', tmp + '/e.s', '-o', tmp + '/e.o'], check=True); subprocess.run(['objcopy', '-O', 'binary', '-j', '.text', tmp + '/e.o', tmp + '/e.bin'], check=True); img = open(tmp + '/e.bin', 'rb').read()
        for k, (t, b) in enumerate(left):
            if img[32 * k:32 * k + len(b)] == b and set(img[32 * k + len(b):32 * k + 32]) <= {0xcc}: res.setdefault((t, b), []).append(p)
    bad = [w for w in todo if w not in res]; assert not bad, bad[:5]; return res
funcs = {}; want = []
for line in open(of):
    if not line.strip(): continue
    f, o = line.split(None, 1)
    if not re.search(r'\\n%s:|"%s"' % (f, f), s): print(f, 'left alone'); continue
    ord_ = {x.split()[0]: [int(k) for k in x.split()[2:]] for x in o.split(';') if x.strip()}; base, r = code(wd + '/whole.so', f); at = {x[0]: k for k, x in enumerate(r)}
    L = [l.rstrip('\n') for l in open(f'{wd}/{f}.lst')]; bl = {}; i = 1
    while i < len(L):
        nm, c, n = L[i].split(); c, n = int(c), int(n); bl[nm] = [[at[int(x.split()[0])] for x in L[i + 1 + q * n:i + 1 + (q + 1) * n]] for q in range(c)]; i += 1 + c * n
    funcs[f] = (base, r, ord_, bl); want += [(asm(x[2]), x[1]) for x in r if not x[2].startswith('j')]
enc = encodings(want); names = {}; defs = {}
defined = set(); 
LET = [(r'vmovaps D\(%rdi\),', 'L'), (r'vmovaps D\(%rsi\),', 'N'), (r'vmovaps D\(%r10\),', 'G'), (r'vbroadcastss D\(%rcx\)', 'K'), (r'vbroadcastss D\(%r8\)', 'X'), (r'vaddps %', 'A'), (r'vsubps %', 'U'), (r'vfmadd231ps %', 'F'), (r'vmulps %', 'M'), (r'vaddps D\(%rdx\)', 'P'), (r'vaddps D\(%r10\)', 'Q'), (r'vaddps D\(%r11\)', 'Z'),
       (r'vmovaps %.*D\(%rdx\)', 'S'), (r'vmovaps %.*D\(%r10\)', 'T'), (r'vmovntps', 'W'), (r'vmovups %', 'Y'), (r'vxorps', 'O')]
def token(t, b, d=None, p=None):  # one instruction as a macro call; d: how the displacement reads inside a G macro
    p = enc[t, b][0] if p is None else p; regs = re.findall(r'%[xy]mm(\d+)', t); m = re.search(r'(-?\d+)?(?=\(%)', t); mem = '(%' in t
    if not regs or t.startswith('prefetch'): return '"%s%s\\n"' % (p, t)
    disp = m.group(1) or '' if mem else None; form = re.sub(r'(-?\d+)?\(%', 'D(%', t, count=1) if mem else t; seen = []
    def reg(q):
        if (mem or t.startswith('vxorps')) and q.group(2) in seen: k = seen.index(q.group(2))
        else: seen.append(q.group(2)); k = len(seen) - 1
        return q.group(1) + '@' + 'abc'[k]
    form = re.sub(r'(%[xy]mm)(\d+)', reg, form); key = (p, form)
    if key not in names:
        c = [n for q, n in LET if re.match(q, form)]; c = (c[0] if c else 'I') + {'': '', '{vex3} ': '3', '{disp32} ': 'd', '{vex3} {disp32} ': 'b'}[p]; k = c; z = 1
        while k in names.values(): z += 1; k = c + '_' + str(z)
        names[key] = k; defs[k] = f'#define {k}({",".join("abc"[:len(seen)])}{",o" if mem else ""}) "' + p + re.sub(r'@([abc])', r'" #\1 "', form.replace('D(%', '" #o "(%')) + '\\n"'
    return f'{names[key]}({",".join(seen)}{"," + (d if d is not None else disp) if mem else ""})'
def wrap(tk):
    o = ['']
    for t in tk:
        if len(o[-1]) + len(t) > 190: o.append('')
        o[-1] += t
    return o
body = ''; gm = {}; macros = ''; img = {}
for f, (base, r, ord_, bl) in funcs.items():
    end = [k for k, x in enumerate(r) if x[2].startswith('jne')][-1]; top = target(r[end], base); h0 = bl['H'][0][0]; l1 = h0 - 1; assert re.match(r'mov \$0x8,%eax', r[l1][2]), r[l1]; j0 = [k for k in range(l1) if r[k][2].startswith('jmp')][-1]; assert target(r[j0], base) == r[l1][0]
    ins = lambda k, d=None: token(asm(r[k][2]), r[k][1], d); nop = lambda b, k: '".byte %s\\n"' % NOP[len(r[b][1])]
    pick = lambda key, blk: [ins(blk[k - 1]) if k > 0 else nop(blk[-k - 1], 0) for k in ord_[key]]
    g = []
    for k in ord_['G']:
        i = abs(k) - 1; c = [bl['G'][q][i] for q in range(4)]; T = [asm(r[x][2]) for x in c]; ds = [re.search(r'(-?\d+)?\(%', t) for t in T];
        if ds[0]:
            v = [int(d.group(1) or 0) for d in ds]; e = [x - v[0] for x in v]; w = {(0, 512, 1024, 1536): 'V%+d' % v[0], (0, 8, 16, 24): 'W%+d' % v[0], (0, 8, 16, 120): 'Y%+d' % (v[0] - 8)}[tuple(e)]
            both = [p for p in enc[T[0], r[c[0]][1]] if all(p in enc[t, r[x][1]] for t, x in zip(T, c))]; assert both, (f, T); g.append(token(T[0], r[c[0]][1], w, both[0]))
        else: g.append(token(T[0], r[c[0]][1]))
    gt = ' \\\n'.join(wrap(g))
    if gt not in gm: gm[gt] = f'G{len(gm)}_'; macros += f'#define {gm[gt]}(V,W,Y) \\\n{gt}\n'
    G = gm[gt]; X = (r[l1][0] + 64 * (ord_['P'][0] - 1)) & 4095; first = '1:' if top == r[l1][0] else '4:'
    if first == '4:': assert top == r[bl['G'][1][0]][0], f
    je = [k for k in range(end) if r[k][2].startswith('je ')][0]; j2 = [k for k in range(je, end) if r[k][2].startswith('jmp')][0]; l3 = at3 = bl['Z'][0][0]; fill = sum(len(r[k][1]) for k in range(j2 + 1, l3)); mid = [ins(k) for k in range(bl['G'][3][-1] + 1, j2)]
    lines = [f'".p2align 7\\n{f}:\\n"'] + wrap([ins(k) for k in range(j0)]) + [f'"jmp 1f\\n.p2align 12,0xcc\\n.skip {X},0xcc\\n1:\\nmovl $8,%eax\\n"' + ''.join(pick('H', bl['H'][0])) + '"2:\\n"', f'{G}(0,0,8)' + ('"4:\\n"' if first == '4:' else '') + f'{G}(512,8,16){G}(1024,16,24)"decl %eax\\nje 3f\\n"{G}(1536,24,128)' + ''.join(mid) + f'"jmp 2b\\n.fill {fill},1,0x90\\n3:\\n"']
    lines += wrap(pick('Z', bl['Z'][0])) + ['"decl %r9d\\njne ' + first[0] + 'b\\n"' + ''.join('"%s\\n"' % asm(r[k][2]) for k in range(end + 1, len(r)))]; body += '\n'.join(lines) + '\n'
    im = b''.join(x[1] for x in r[l1:end]); o0 = r[l1][0]
    for key in 'HGZ':
        for q in bl[key]: new = b''.join(r[q[abs(k) - 1]][1] if k > 0 else nopb(len(r[q[-k - 1]][1])) for k in ord_[key]); a = r[q[0]][0] - o0; im = im[:a] + new + im[a + len(new):]
    img[f] = (im, X)
# the old text of these tiles goes, the new one comes behind the last asm block of the tiles
for f in funcs:
    n0 = len(s); m = re.search(r'"\.p2align 7\\n%s:\\n(?:(?!ret\\n").)*ret\\n"\n?' % f, s, re.S)
    if m: s = s[:m.start()] + s[m.end():]
    else: s = re.sub(r'P128(?:ADD|U3)\("%s",[^)]*\) ?' % f, '', s); s = re.sub(r'#define NM "%s"\n__asm__\(".text\\n" \w+\);\n#undef MV\n#undef NM\n' % f, '', s)
    if len(s) == n0: print('no old text removed for', f)
s = re.sub(r'__asm__\(".text\\n"\s*\);\n', '', s); anchor = re.search(r'^(?:void p128_storea?|void p128_snb_)\(', s, re.M).start()
act = set()
for l in s[:anchor].split('\n'):
    m = re.match(r'#(define|undef) (\w+)', l)
    if m: act.add(m.group(2)) if m.group(1) == 'define' else act.discard(m.group(2))
ren = {k: (k if k not in act and k not in 'VW' else 'j' + k) for k in defs}; txt = ''.join(d + '\n' for d in defs.values()) + macros + '__asm__(".text\\n"\n' + body + ');\n'
for a, b in ren.items():
    if a != b: txt = re.sub(r'(?<!\w)%s\((?=[\dabcVWY-])' % re.escape(a), b + '(', txt)
txt = '/* autoprize-gemm-bench: these tiles have their own instruction order and a fixed place in the page, found by timing eight versions of each tile against each other inside whole products. */\n' + txt + ''.join(f'#undef {n}\n' for n in list(ren.values()) + list(gm.values()))
s = s[:anchor] + txt + s[anchor:]; open(out, 'w').write(s)
subprocess.check_call(['gcc', '-O3', '-march=znver3', '-ffast-math', '-fno-math-errno', '-funroll-loops', '-shared', '-fPIC', '-w', out, '-o', tmp + '/x.so'])
for f, (im, X) in img.items():
    base, r = code(tmp + '/x.so', f); end = [k for k, x in enumerate(r) if x[2].startswith('jne')][-1]; l1 = [k for k, x in enumerate(r) if re.match(r'mov \$0x8,%eax', x[2])][0]; got = b''.join(x[1] for x in r[l1:end]); assert (base + r[l1][0]) & 4095 == X, (f, X, hex(base + r[l1][0])); d = [k for k in range(min(len(im), len(got))) if im[k] != got[k]]; assert got == im, (f, len(got), len(im), d[:5])
print(len(img), 'tiles written, identical to the timed ones;', len(s.encode()), 'bytes')
