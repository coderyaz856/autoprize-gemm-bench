#!/bin/bash
# Final comparison: each board's leader, Lexovian, SohaibAli9 and our base entry, plus ours (ours/N/*.c), each in its own process with its own memory, in random order. Small shapes on one physical core, large ones on the other.
BASES="_35540_ _29674_ _34156_ _34409_ _30594_ _33931_ _34749_ _38717_ _35386_ _33939_"; T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; P=$PWD/probes; gcc -O2 $P/one.c -o $T/one -ldl; gcc -O2 $P/gen.c -o $T/gen -ldl; gcc -O2 $P/inp/tm.c -o $T/tm -ldl -lm
for n in 0 8 16 32 64 128 256 512 1024 2048; do mkdir $T/$n; for w in lead_01_ lead_02_ _Lexovian _SohaibAli9 _coroutinely _CedarloopDataAI; do cp lead/entries/$n/*$w*.c $T/$n/ 2>/dev/null; done; ls ours/$n/*.c > /dev/null 2>&1 && cp ours/$n/*.c $T/$n/; done; ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + ${SECS:-480}))
small(){ z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in 8 16 32 64 128 0; do for f in $(ls $n/*.so | shuf); do if [ $n = 0 ]; then echo "0 $z $f $(taskset -c 3 ./gen ./$f 5)"; else echo "$n $z $f $(taskset -c 3 ./one ./$f $n $n $n)"; fi; done; done; done; }
large(){ z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in 256 512 1024 2048; do case $n in 2048) R=1;; 1024) R=5;; *) R=7;; esac; for f in $(ls $n/*.so | shuf); do echo "$n $z $f $(taskset -c 1 ./tm $n $R ./$f | sed 's/.*median \([0-9.]*\) GF.*/\1/')"; done; done; done; }
gcc -O2 -mavx2 -mfma $P/judge.c -o judge -ldl -lm; for n in 0 8 16 32 64 128 256 512 1024 2048; do for f in $n/ours*.so; do (echo "RES JUDGE $n $f $(timeout 110 ./judge ./$f $n 1)") & done; [ $n = 256 ] && wait; done; wait
small > s.txt & large > l.txt; wait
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
    ks = sorted(d[n]); O = [k for k in ks if '/ours' in k]
    for o in O:
        for k in ks:
            if k == o: continue
            v = sorted(d[n][o][z] - d[n][k][z] for z in d[n][o] if z in d[n][k]); s = st.median(v); q = (v[3 * len(v) // 4] - v[len(v) // 4]) / 1.35; lo = v[len(v) // 10]
            print(f"RES PAIR {n} {o.split('/')[-1][:-5]} {k.split('/')[-1][:-5]} {100 * s:+.3f} {125 * q / math.sqrt(len(v)):.3f} {len(v)}")
    for k in ks: print(f"RES VAL {n} {k.split('/')[-1][:-5]} {math.exp(st.median(d[n][k].values())):.6g}")
P
