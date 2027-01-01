# fma_order.py: for each vfmadd231ps with two register multiplicands, which one was written last (straight-line order of the asm text)
import re, sys
def insns(src):
    nc = re.sub(r'/\*.*?\*/', '', src, flags=re.S)
    lits = re.findall(r'"((?:[^"\\]|\\.)*)"', nc)
    text = ''.join(lits).replace('\\n', '\n').replace('\\t', ' ')
    out = []
    for line in re.split(r'[\n;]', text):
        line = line.strip()
        if line: out.append(line)
    return out
def stats(src):
    last = {}; newer_first = newer_second = tie = mem = 0
    for i, ins in enumerate(insns(src)):
        if ins.endswith(':'): last.clear(); continue
        m = re.match(r'(?:\{[^}]*\}\s*)*(\w+)\s+(.*)', ins)
        if not m: continue
        op, args = m[1], [a.strip() for a in re.split(r',(?![^(]*\))', m[2])]
        if op == 'vfmadd231ps' and len(args) == 3:
            a, b = args[0], args[1]
            if re.fullmatch(r'%ymm\d+', a) and re.fullmatch(r'%ymm\d+', b):
                la, lb = last.get(a, -1), last.get(b, -1)
                if la > lb: newer_first += 1
                elif lb > la: newer_second += 1
                else: tie += 1
            else: mem += 1
        if args and re.fullmatch(r'%ymm\d+', args[-1]) and not op.startswith(('vmovups', 'vmovaps')) or (op.startswith(('vmovups','vmovaps','vbroadcast')) and re.fullmatch(r'%ymm\d+', args[-1])):
            last[args[-1]] = i
    return newer_first, newer_second, tie, mem
for f in sys.argv[1:]:
    print(f.split('/')[-1], 'newer-first %d newer-second %d tie %d mem %d' % stats(open(f).read()))
