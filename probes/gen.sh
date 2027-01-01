#!/bin/bash
# Which public entry is fastest at which shape of the General board (each run in its own process, in random order).
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/gen.c -o $T/gen -ldl; for f in lead/entries/0/lead_*.c ours/0/*.c; do [ -f $f ] && /usr/bin/cc $FL $f -o $T/$(basename ${f%.c}).so & done; wait; cd $T
for z in $(seq ${ROUNDS:-120}); do for f in $(ls *.so | shuf); do echo "$z ${f%.so} $(taskset -c 1 ./gen ./$f)"; done; done > log
python3 - <<'P'
import statistics as st, math
S = '7 13 15 23 31 45 50 63 100 48x48x100 16x128x128 128x16x128'.split(); d = {}
for l in open('log'):
    p = l.split()
    if len(p) == 14: d.setdefault(p[1], []).append([float(x) for x in p[2:]])
m = {k: [st.median(r[i] for r in v) for i in range(12)] for k, v in d.items()}; L = sorted(m)[0]; best = [min(m[k][i] for k in m) for i in range(12)]
print('RES', 'shape'.ljust(40), ' '.join(s.rjust(8)[:8] for s in S), 'geomean')
for k in sorted(m): print('RES', k.ljust(40), ' '.join(f'{m[k][i]:8.1f}' for i in range(12)))
for k in sorted(m): q = [m[L][i] / m[k][i] for i in range(12)]; print('RES', ('speed ' + k).ljust(40)[:40], ' '.join(f'{x:8.4f}' for x in q), f'{math.exp(sum(map(math.log, q)) / 12):.4f}')
q = [m[L][i] / best[i] for i in range(12)]; print('RES', 'best of all'.ljust(40), ' '.join(f'{x:8.4f}' for x in q), f'{math.exp(sum(map(math.log, q)) / 12):.4f}')
P
