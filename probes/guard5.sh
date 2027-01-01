#!/bin/bash
# Final comparison: each board's leader, Lexovian, SohaibAli9 and our base entry, plus ours (ours/N/*.c), each in its own process with its own memory, in random order. Small shapes on one physical core, large ones on the other.
BASES="_35540_ _29674_ _34156_ _34409_ _30594_ _33931_ _34749_ _38717_ _35386_ _33939_"; T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; P=$PWD/probes; gcc -O2 $P/one.c -o $T/one -ldl; gcc -O2 $P/gen.c -o $T/gen -ldl; gcc -O2 $P/inp/tm.c -o $T/tm -ldl -lm
SET="${SET:-0 256 512 1024 2048}"; for n in $SET; do mkdir $T/$n; done
for x in "0 _39009_ _35540_ ours_0_placed ours_0_v2" "256 _39087_ _34749_ ours_256_tuned ours_256_v2" "512 _38717_ ours_512_tuned ours_512_v2 512_own" "1024 _34635_ _40974_ ours_1024_v2 ours_1024_v3 1024_in" "2048 _40173_ ours_2048_hint ours_2048_v2 2048_in"; do set -- $x; n=$1; shift; [ -d $T/$n ] || continue; for y in "$@"; do case $y in _*) cp lead/entries/$n/lead_*$y*.c $T/$n/;; ours*) cp ours/$n/$y.c $T/$n/;; *) cp ours/var/$y.c $T/$n/ours_v$y.c;; esac; done; done; ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + ${SECS:-560}))
small(){ z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in 0; do [ -d $n ] || continue; for f in $(ls $n/*.so | shuf); do if [ $n = 0 ]; then echo "0 $z $f $(taskset -c 3 ./gen ./$f 5)"; else echo "$n $z $f $(taskset -c 3 ./one ./$f $n $n $n)"; fi; done; done; done; }
large(){ z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in 256 512 1024 2048; do [ -d $n ] || continue; case $n in 2048) R=1;; 1024) R=5;; *) R=7;; esac; for f in $(ls $n/*.so | shuf); do echo "$n $z $f $(taskset -c 1 ./tm $n $R ./$f | sed 's/.*median \([0-9.]*\) GF.*/\1/')"; done; done; done; }
small > s.txt & large > l.txt & wait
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
