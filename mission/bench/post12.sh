#!/bin/bash
# cost of checking the 64 results at 8 (n8_post) against the input check (n8_pa), the unchecked base and the leaders: paired, one process per timing, random order
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/one.c -o $T/one -ldl
mkdir $T/8; L=lead/entries; O=ours/var/og
cp ours/8/ours_8_v2.c ours/8/ours_8_v3.c ours/8/ours_8_v4.c $L/8/lead_01_*.c $T/8/
ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + 480)); z=0
while [ $SECONDS -lt $E ]; do z=$((z+1)); for f in $(ls 8/*.so | shuf); do echo "8 $z.$RANDOM $f $(taskset -c 1 ./one ./$f 8 8 8)"; done; done > log
python3 - <<'P'
import math, random, statistics as st
d = {}; c = {}
for l in open('log'):
    p = l.split()
    if len(p) < 4: continue
    k = p[2].split('/')[-1][:-5]; key = (p[0], k); i = c[key] = c.get(key, 0) + 1
    d.setdefault(k, {})[i] = -math.log(float(p[3]))
for o in d:
    if o.startswith('lead'): continue
    for k in d:
        if k == o: continue
        v = [100 * (d[o][i] - d[k][i]) for i in d[o] if i in d[k]]; B = sorted(st.median(random.choices(v, k=len(v))) for _ in range(300))
        print(f"RES PAIR 8 {o} {k} {st.median(v):+.3f} {(B[292] - B[7]) / 3.92:.3f} {len(v)}")
P
