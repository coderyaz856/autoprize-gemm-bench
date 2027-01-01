#!/bin/bash
# 32: Akemi #45009 with every register FMA in newer-input-first order (search/newer_first.py, ours_32_nf) against #45009, Lexovian #44637, their base #41131, our pass on #41131 (ctl_41131_nf) and our current 32 file; paired, one process per timing, random order
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/one.c -o $T/one -ldl
mkdir $T/32; L=lead/entries/32; cp ours/32/ours_32_v2a.c ours/32/ours_32_nf.c ours/32/ctl_41131_nf.c $L/lead_*_45009_*.c $L/lead_*_44637_*.c $L/lead_*_41131_*.c $T/32/
ls $T/32/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + ${SECS:-500})); z=0
run(){ c=$1; while [ $SECONDS -lt $E ]; do z=$((z+1)); for f in $(ls 32/*.so | shuf); do echo "$c.$z $f $(taskset -c $c ./one ./$f 32 32 32)"; done; done; }
run 1 > l1 & run 3 > l3 & wait; cat l1 l3 > log
python3 - <<'P'
import math, random, statistics as st
d = {}
for l in open('log'):
    p = l.split()
    if len(p) == 3: d.setdefault(p[1].split('/')[-1][:-5], {})[p[0]] = -math.log(float(p[2]))
for o in ('ours_32_nf', 'ctl_41131_nf', 'ours_32_v2a'):
    for k in d:
        if k == o: continue
        v = [100 * (d[o][i] - d[k][i]) for i in d[o] if i in d[k]]; B = sorted(st.median(random.choices(v, k=len(v))) for _ in range(300))
        print(f"RES PAIR 32 {o} {k} {st.median(v):+.3f} {(B[292] - B[7]) / 3.92:.3f} {len(v)}")
P
