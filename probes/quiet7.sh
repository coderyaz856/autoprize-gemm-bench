#!/bin/bash
# paired, one process per timing, nothing else running: page hint versions at 1024 and 2048, and 64 with and without the complete check
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/spread.c -o $T/spread -ldl; gcc -O2 probes/one.c -o $T/one -ldl; L=lead/entries
mkdir $T/64 $T/1024 $T/2048; cp $L/1024/lead_*_40974_*.c $L/1024/lead_*_40207_*.c $L/1024/lead_*_34635_*.c ours/1024/ours_1024_v5.c ours/1024/ours_1024_v6.c $T/1024/; cp $L/2048/lead_*_40173_*.c $L/2048/lead_*_37940_*.c ours/2048/ours_2048_hint.c ours/2048/ours_2048_v4.c ours/2048/ours_2048_v5.c $T/2048/; cp $L/64/lead_*_38144_*.c $L/64/lead_*_34540_*.c ours/64/ours_64_v4.c ours/64/ours_64_v5.c $T/64/
ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + 500)); z=0
while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in 1024 64 2048 1024 64; do for f in $(ls $n/*.so | shuf); do if [ $n = 64 ]; then echo "$n $z.$RANDOM$n $f $(taskset -c 1 ./one ./$f 64 64 64)" ; else echo "$n $z.$n $f $(taskset -c 1 ./spread ./$f $n | cut -d' ' -f4)"; fi; done; done; done > log
python3 - <<'P'
import math, random, statistics as st
d = {}; c = {}
for l in open('log'):
    p = l.split()
    if len(p) < 4: continue
    k = p[2].split('/')[-1][:-5]; i = c[(p[0], k)] = c.get((p[0], k), 0) + 1
    d.setdefault(p[0], {}).setdefault(k, {})[i] = math.log(float(p[3])) * (-1 if p[0] == '64' else 1)
for n in d:
    for o in d[n]:
        if not o.startswith('ours'): continue
        for k in d[n]:
            if k == o: continue
            v = [100 * (d[n][o][i] - d[n][k][i]) for i in d[n][o] if i in d[n][k]]; q = sorted(v); B = sorted(st.median(random.choices(v, k=len(v))) for _ in range(300))
            print(f"RES PAIR {n} {o} {k} {st.median(v):+.3f} {(B[292] - B[7]) / 3.92:.3f} {len(v)}")
P
