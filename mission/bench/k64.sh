#!/bin/bash
# 64: our 64 file with every register FMA in newer-input-first order (ours_64_nf) against our 64 file, first place #34540 and #38144 that ours builds on; paired, one process per timing, random order
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/one.c -o $T/one -ldl
mkdir $T/64; L=lead/entries/64; cp ours/64/ours_64_v5.c ours/64/ours_64_nf.c $L/lead_01_*.c $L/lead_*_38144_*.c $T/64/
ls $T/64/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + ${SECS:-500})); z=0
run(){ c=$1; while [ $SECONDS -lt $E ]; do z=$((z+1)); for f in $(ls 64/*.so | shuf); do echo "$c.$z $f $(taskset -c $c ./one ./$f 64 64 64)"; done; done; }
run 1 > l1 & run 3 > l3 & wait; cat l1 l3 > log
python3 - <<'P'
import math, random, statistics as st
d = {}
for l in open('log'):
    p = l.split()
    if len(p) == 3: d.setdefault(p[1].split('/')[-1][:-5], {})[p[0]] = -math.log(float(p[2]))
for o in ('ours_64_nf', 'ours_64_v5'):
    for k in d:
        if k == o: continue
        v = [100 * (d[o][i] - d[k][i]) for i in d[o] if i in d[k]]; B = sorted(st.median(random.choices(v, k=len(v))) for _ in range(300))
        print(f"RES PAIR 64 {o} {k} {st.median(v):+.3f} {(B[292] - B[7]) / 3.92:.3f} {len(v)}")
P
