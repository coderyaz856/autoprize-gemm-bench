#!/bin/bash
# 2048: our file with the level-2 sums in the alternative basis (ours_2048_v7) against our current file (v6) and first place; one core only, because
# the change is in memory traffic and a second busy core would share the bandwidth; paired, one process per timing, random order
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/one.c -o $T/one -ldl; grep -m1 "model name" /proc/cpuinfo
mkdir $T/x; L=lead/entries/2048; cp ours/2048/ours_2048_v6.c ours/2048/ours_2048_v7.c ours/2048/ours_2048_v7a.c ours/2048/ours_2048_v7b.c $L/lead_01_*.c $T/x/
ls $T/x/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + ${SECS:-540})); z=0
while [ $SECONDS -lt $E ]; do z=$((z+1)); for f in $(ls x/*.so | shuf); do echo "1.$z $f $(taskset -c 1 ./one ./$f 2048 2048 2048)"; done; done > log
python3 - <<'P'
import math, random, statistics as st
d = {}
for l in open('log'):
    p = l.split()
    if len(p) == 3: d.setdefault(p[1].split('/')[-1][:-5], {})[p[0]] = -math.log(float(p[2]))
for o in ("ours_2048_v7", "ours_2048_v7a", "ours_2048_v7b", "ours_2048_v6"):
    for k in d:
        if k == o: continue
        v = [100 * (d[o][i] - d[k][i]) for i in d[o] if i in d[k]]; B = sorted(st.median(random.choices(v, k=len(v))) for _ in range(300))
        print(f"RES PAIR 2048 {o} {k} {st.median(v):+.3f} {(B[292] - B[7]) / 3.92:.3f} {len(v)}")
P
