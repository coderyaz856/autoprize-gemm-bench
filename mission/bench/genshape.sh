#!/bin/bash
# General board: every public top 12 entry and ours, each of the 12 shapes on its own (paired against ours, one process per timing)
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/gen.c -o $T/gen -ldl; cp lead/entries/0/lead_*.c ours/0/ours_0_v2.c $T/; cd $T; ls *.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; grep -m1 "model name" /proc/cpuinfo | sed 's/^/RES /'
run(){ E=$((SECONDS + ${SECS:-300})); z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for f in $(ls *.so | shuf); do echo "$1.$z $f $(taskset -c $1 ./gen ./$f 5)"; done; done; }
run 1 > a.txt & run 3 > b.txt & wait
python3 - <<'P'
import math, statistics as st
d = {}
for f in ('a.txt', 'b.txt'):
    for l in open(f):
        p = l.split(); t = [float(x) for x in p[2:]]
        if len(t) == 12: d.setdefault(p[1][:-5], {})[p[0]] = [math.log(x) for x in t]
o = 'ours_0_v2'
for k in sorted(d): print('RES SHAPE', k, ' '.join(f"{100 * st.median(d[o][z][i] - d[k][z][i] for z in d[k] if z in d[o]):+.2f}" for i in range(12)), len(d[k]))
P
