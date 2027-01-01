# insitu.py ENTRY.c OUTDIR FUNC... : builds the entry with its tile functions kept whole and writes a listing of each tile function for insitu.cpp
import re, subprocess, sys
src, out, funcs = sys.argv[1], sys.argv[2], sys.argv[3:]  # ENTRY.c may be a built .so: then only the listings are written
so = out + '/tiles.so'
if src.endswith('.so'): so = src
else:
    s = open(src).read(); s = re.sub(r'(#define T[FG]_\(NAME,INI,LOOP,QA,QV\) static __attribute__\(\()noinline', r'\1noipa, noinline', s)
    open(out + '/tiles.c', 'w').write(s)
    subprocess.check_call(['gcc', '-O3', '-march=znver3', '-ffast-math', '-fno-math-errno', '-funroll-loops', '-shared', '-fPIC', '-w', out + '/tiles.c', '-o', out + '/tiles.so'])
sym = {l.split()[2]: int(l.split()[0], 16) for l in subprocess.check_output(['nm', so], text=True).splitlines() if len(l.split()) == 3}
for f in funcs:
    d = subprocess.check_output(['objdump', '-d', '--insn-width=16', '--disassemble=' + f, so], text=True)
    I = []
    for l in d.splitlines():
        m = re.match(r'\s*([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*(.*)', l)
        if m: I.append((int(m.group(1), 16) - sym[f], len(m.group(2).split()), re.sub(r'\{\w+\}\s*', '', m.group(3)).split('#')[0].strip()))
    # structure: the inner loop runs over four groups (three copies, dec, je, a fourth copy, jmp); the last jne closes the loop over the tiles
    jt = lambda t: int(re.search(r'\b([0-9a-f]+) <', t).group(1), 16) - sym[f]
    jne = [k for k, i in enumerate(I) if i[2].startswith('jne')][-1]; je = [k for k, i in enumerate(I[:jne]) if i[2].startswith('je')][-1]; l3 = jt(I[je][2])
    jmp = [k for k, i in enumerate(I) if i[2].startswith('jmp') and I[je][0] < i[0] < l3][-1]; l2 = jt(I[jmp][2]); at = {i[0]: k for k, i in enumerate(I)}
    dec = [k for k in range(at[l2], je) if I[k][2].startswith('dec')][-1]; n = (dec - at[l2]) // 3; assert 3 * n == dec - at[l2]
    h0 = at[l2]
    while I[h0 - 1][2].startswith('vbroadcastss'): h0 -= 1
    h = (h0, at[l2]); g = [(at[l2] + n * q, at[l2] + n * (q + 1)) for q in range(3)] + [(je + 1, je + 1 + n)]
    z0 = at[l3]; z1 = jne - 1; assert I[z1][2].startswith('dec')
    strip = lambda t: re.sub(r'-?0x[0-9a-f]+(?=\()', '', re.sub(r'\s+', ' ', t))
    for a, b in g[1:]: assert [I[k][2].split()[0] for k in range(a, b)] == [I[k][2].split()[0] for k in range(*g[0])], f
    with open(f'{out}/{f}.lst', 'w') as w:
        w.write(f'{f} {sym[f]} {sym["challenge_gemm"]} {I[-1][0] + I[-1][1]}\n')
        for name, bl in (('H', [h]), ('G', g), ('Z', [(z0, z1)])):
            w.write(f'{name} {len(bl)} {bl[0][1] - bl[0][0]}\n')
            for a, b in bl:
                for k in range(a, b):
                    t = re.sub(r'\s+', ' ', I[k][2]).replace(', ', ',')
                    w.write(f'{I[k][0]} {I[k][1]} {t}\n')
    print(f, 'instructions per block', n, 'last block', z1 - z0, 'bytes', I[-1][0] + I[-1][1])
