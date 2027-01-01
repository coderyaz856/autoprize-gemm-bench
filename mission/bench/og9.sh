#!/bin/bash
# cost of the overflow guards: paired, one process per timing, random order. 8, 128, 512, 2048 and the 12 General shapes.
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/one.c -o $T/one -ldl; gcc -O2 probes/spread.c -o $T/spread -ldl; gcc -O2 probes/gen.c -o $T/gen -ldl
mkdir $T/8 $T/128 $T/512 $T/2048 $T/0; L=lead/entries; O=ours/var/og
cp ours/8/ours_8_v2.c $O/n8_rc.c $O/n8_mx.c $L/8/lead_01_*.c $T/8/; cp ours/128/ours_128_v2.c $O/n128_mx.c $T/128/; cp ours/512/ours_512_v3.c $O/n512_mx.c $T/512/; cp ours/2048/ours_2048_v4.c $O/n2048_mx.c $T/2048/; cp ours/0/ours_0_v2.c $O/general_oc.c $O/general_mx.c $T/0/
ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + 520)); z=0
while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in 8 0 128 8 512 0 2048 8 128; do for f in $(ls $n/*.so | shuf); do
  case $n in 0) echo "G $z.$RANDOM $f $(taskset -c 1 ./gen ./$f 3)";; 2048) echo "$n $z.$RANDOM $f $(taskset -c 1 ./spread ./$f 2048 | cut -d' ' -f4)";; *) echo "$n $z.$RANDOM $f $(taskset -c 1 ./one ./$f $n $n $n)";; esac; done; done; done > log
python3 - <<'P'
import math, random, statistics as st
d = {}; g = {}; c = {}
for l in open('log'):
    p = l.split()
    if len(p) < 4: continue
    k = p[2].split('/')[-1][:-5]; key = (p[0], k); i = c[key] = c.get(key, 0) + 1
    if p[0] == 'G':
        t = [float(x) for x in p[3:]]
        if len(t) == 12: g.setdefault(k, {})[i] = [math.log(x) for x in t]
    else: d.setdefault(p[0], {}).setdefault(k, {})[i] = math.log(float(p[3])) * (-1 if p[0] != '2048' else 1)
for n in d:
    for o in d[n]:
        if o.startswith('lead'): continue
        for k in d[n]:
            if k == o: continue
            v = [100 * (d[n][o][i] - d[n][k][i]) for i in d[n][o] if i in d[n][k]]; B = sorted(st.median(random.choices(v, k=len(v))) for _ in range(300))
            print(f"RES PAIR {n} {o} {k} {st.median(v):+.3f} {(B[292] - B[7]) / 3.92:.3f} {len(v)}")
b = 'ours_0_v2'
for k in g:
    if k == b: continue
    z = [i for i in g[k] if i in g[b]]; per = [100 * st.median(g[b][i][s] - g[k][i][s] for i in z) for s in range(12)]
    gm = [100 * (sum(g[b][i]) - sum(g[k][i])) / 12 for i in z]
    print('RES SHAPE', k, 'vs', b, ' '.join(f'{x:+.2f}' for x in per), f'geomean {st.median(gm):+.3f}', len(z))
P
