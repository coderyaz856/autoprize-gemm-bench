#!/bin/bash
# 32: reordered repeated tiles of our 32 file (Akemi's order with newer-input-first FMAs, base.c; ctl.c is the same file again, as a noise
# check); all bit-identical; paired against base, one process per timing, random order, two cores
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/one.c -o $T/one -ldl; grep -m1 "model name" /proc/cpuinfo
mkdir $T/x; cp ours/r32/*.c $T/x/; ls $T/x/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + ${SECS:-540})); z=0
run(){ c=$1; while [ $SECONDS -lt $E ]; do z=$((z+1)); for f in $(ls x/*.so | shuf); do echo "$c.$z $f $(taskset -c $c ./one ./$f 32 32 32)"; done; done; }
run 1 > l1 & run 3 > l3 & wait; cat l1 l3 > log
python3 - <<'P'
import math, random, statistics as st
d = {}
for l in open('log'):
    p = l.split()
    if len(p) == 3: d.setdefault(p[1].split('/')[-1][:-5], {})[p[0]] = -math.log(float(p[2]))
o = 'base'
for k in sorted(d):
    if k == o: continue
    v = [100 * (d[k][i] - d[o][i]) for i in d[k] if i in d[o]]; B = sorted(st.median(random.choices(v, k=len(v))) for _ in range(300))
    print(f"RES PAIR 32 {k} {o} {st.median(v):+.3f} {(B[292] - B[7]) / 3.92:.3f} {len(v)}")
P
