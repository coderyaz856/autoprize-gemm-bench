#!/bin/bash
# cost of the result check on the 7, 13 and 15 cubed General shapes (ours_0_v4) against the input check (ours_0_v3), the unchecked base (ours_0_v2) and the board leader: paired, one process per timing, random order
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/gen.c -o $T/gen -ldl
mkdir $T/0; L=lead/entries
cp ours/0/ours_0_v2.c ours/0/ours_0_v3.c ours/0/ours_0_v4.c $L/0/lead_01_*.c $T/0/
ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + 480)); z=0
while [ $SECONDS -lt $E ]; do z=$((z+1)); for f in $(ls 0/*.so | shuf); do echo "G $z.$RANDOM $f $(taskset -c 1 ./gen ./$f 3)"; done; done > log
python3 - <<'P'
import math, statistics as st
g = {}; c = {}
for l in open('log'):
    p = l.split()
    if len(p) < 4: continue
    k = p[2].split('/')[-1][:-5]; i = c[k] = c.get(k, 0) + 1
    t = [float(x) for x in p[3:]]
    if len(t) == 12: g.setdefault(k, {})[i] = [math.log(x) for x in t]
for b in g:
    if not b.startswith('lead'): continue
    for k in g:
        if k == b: continue
        z = [i for i in g[k] if i in g[b]]; per = [100 * st.median(g[b][i][s] - g[k][i][s] for i in z) for s in range(12)]
        gm = [100 * (sum(g[b][i]) - sum(g[k][i])) / 12 for i in z]
        print('RES SHAPE', k, 'vs', b, ' '.join(f'{x:+.2f}' for x in per), f'geomean {st.median(gm):+.3f}', len(z))
P
