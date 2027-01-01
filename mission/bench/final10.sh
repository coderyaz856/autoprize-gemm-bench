#!/bin/bash
# Comparison after the boards of December 29 00:20 UTC, with the overflow-guarded files, all ten boards: every public top 12 entry and our file, one process per timing, random order; raw timings kept (RAW lines)
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; P=$PWD/probes; gcc -O2 $P/one.c -o $T/one -ldl; gcc -O2 $P/gen.c -o $T/gen -ldl; gcc -O2 $P/inp/tm.c -o $T/tm -ldl -lm
for x in 0:0_v3 8:8_v3 16:16_v2 32:32_v2a 64:64_v5 128:128_v3 256:256_v2 512:512_v4 1024:1024_v6 2048:2048_v6; do n=${x%:*}; mkdir $T/$n; cp lead/entries/$n/lead_*.c $T/$n/; cp ours/$n/ours_${x#*:}.c $T/$n/; done; cp ours/0/ours_0_v2.c $T/0/; cp ours/8/ours_8_v2.c $T/8/; ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + ${SECS:-560}))
small(){ z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in 0 8 16 32 64 128; do [ -d $n ] || continue; for f in $(ls $n/*.so | shuf); do if [ $n = 0 ]; then echo "0 $z $f $(taskset -c 3 ./gen ./$f 5)"; else echo "$n $z $f $(taskset -c 3 ./one ./$f $n $n $n)"; fi; done; done; done; }
large(){ z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in 256 512 1024 2048; do [ -d $n ] || continue; case $n in 2048) R=1;; 1024) R=5;; *) R=7;; esac; for f in $(ls $n/*.so | shuf); do echo "$n $z $f $(taskset -c 1 ./tm $n $R ./$f | sed 's/.*median \([0-9.]*\) GF.*/\1/')"; done; done; done; }
small > s.txt & large > l.txt & wait
python3 - <<'P'
import json, math, random, re, statistics as st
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
    ks = sorted(d[n]); O = [k for k in ks if '/ours' in k]
    for o in O:
        for k in ks:
            if k == o: continue
            v = sorted(d[n][o][z] - d[n][k][z] for z in d[n][o] if z in d[n][k]); s = st.median(v); q = (v[3 * len(v) // 4] - v[len(v) // 4]) / 1.35; lo = v[len(v) // 10]
            B = sorted(st.median(random.choices(v, k=len(v))) for _ in range(200)); print(f"RES BOOT {n} {o.split('/')[-1][:-5]} {k.split('/')[-1][:-5]} {100 * B[4]:+.3f} {100 * B[195]:+.3f}")
            print(f"RES PAIR {n} {o.split('/')[-1][:-5]} {k.split('/')[-1][:-5]} {100 * s:+.3f} {125 * q / math.sqrt(len(v)):.3f} {len(v)}")
    for k in ks: print(f"RES VAL {n} {k.split('/')[-1][:-5]} {math.exp(st.median(d[n][k].values())):.6g}")
    ref = math.exp(st.median(d[n][O[0]].values()))
    for k in ks:
        v = sorted((math.exp(x) for x in d[n][k].values()), reverse=True); print(f"RES TOP {n} {k.split('/')[-1][:-5]} " + ' '.join(f'{100 * v[min(len(v) - 1, int(len(v) * q))] / ref:.2f}' for q in (.02, .05, .1, .5)) + f' {len(v)}')
P
sed 's/^/RAW S /' $T/s.txt; sed 's/^/RAW L /' $T/l.txt
