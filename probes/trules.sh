#!/bin/bash
# Every board: all public entries that we have, plus ours (ours/N/*.c), each in its own process with its own memory, in random order. Small shapes on one physical core, large ones on the other.
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; P=$PWD/probes; gcc -O2 $P/one.c -o $T/one -ldl; gcc -O2 $P/gen.c -o $T/gen -ldl; gcc -O2 $P/inp/tm.c -o $T/tm -ldl -lm
for n in 256 512 1024 2048; do mkdir $T/$n; done; for c in 256/ours_256_v2 256/ours_256_r2 256/ours_256_r3 512/ours_512_v4 512/ours_512_r 1024/ours_1024_v6 1024/ours_1024_v7 1024/ours_1024_r 2048/ours_2048_v6 2048/ours_2048_r; do cp ours/$c.c $T/${c%%/*}/; done; cp lead/entries/256/lead_*_62934_*.c $T/256/; ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + ${SECS:-900}))
small(){ z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in 16 32 64 128; do for f in $(ls $n/*.so | shuf); do if [ $n = 0 ]; then echo "0 $z $f $(taskset -c 3 ./gen ./$f 5)"; else echo "$n $z $f $(taskset -c 3 ./one ./$f $n $n $n)"; fi; done; done; done; }
large(){ z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in 256 512 1024 2048; do case $n in 2048) R=1;; 1024) R=5;; *) R=7;; esac; for f in $(ls $n/*.so | shuf); do echo "$n $z $f $(taskset -c 1 ./tm $n $R ./$f | sed 's/.*median \([0-9.]*\) GF.*/\1/')"; done; done; done; }
large > l.txt; touch s.txt
python3 - <<'P'
import json, math, re, statistics as st
d = {}
for l in open('s.txt'):
    p = l.split()
    try:
        if p[0] == '0':
            t = [float(x) for x in p[3:]]
            if len(t) == 12: d.setdefault(0, {}).setdefault(p[2], {})[int(p[1])] = -sum(map(math.log, t)) / 12
        else: d.setdefault(int(p[0]), {}).setdefault(p[2], {})[int(p[1])] = -math.log(float(p[3]))
    except (ValueError, IndexError): pass
for l in open('l.txt'):
    p = l.split()
    try: d.setdefault(int(p[0]), {}).setdefault(p[2], {})[int(p[1])] = math.log(float(p[3]))
    except (ValueError, IndexError): pass
for n in sorted(d):
    rounds = sorted({z for v in d[n].values() for z in v}); mid = {z: st.median(v[z] for v in d[n].values() if z in v) for z in rounds}
    for k in sorted(d[n]): v = [d[n][k][z] - mid[z] for z in d[n][k]]; s = st.median(v); se = 1.25 * st.pstdev(v) / math.sqrt(len(v)); print(f"RES {n} {k.split('/')[-1][:-5]} {100 * s:+.3f} {100 * se:.3f} {len(v)} {math.exp(st.median(d[n][k].values())):.6g}")
P
