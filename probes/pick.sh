#!/bin/bash
# Judge-style timing of chosen builds: every timing in a new process with fresh memory; probes/pick/N/*.c against the public entries named in LEADS.
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; P=$PWD/probes; gcc -O2 $P/inp/tm.c -o $T/tm -ldl -lm; gcc -O2 $P/one.c -o $T/one -ldl
NS=$(ls probes/pick); for n in $NS; do mkdir $T/$n; cp probes/pick/$n/*.c $T/$n/; for z in ${LEADS:-34749 35341 38717 37975 34635 35386 37799 33939 35547}; do cp lead/entries/$n/lead_*_${z}_*.c $T/$n/ 2>/dev/null; done; done; ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so"; cd $T; E=$((SECONDS + ${SECS:-420}))
work(){ z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for n in $NS; do [ $((n % 1024 == 0 || n == 512 ? 1 : 3)) = $1 ] || continue; case $n in 2048) R=1;; 1024) R=5;; *) R=7;; esac; for f in $(ls $n/*.so | shuf); do echo "$n $z $f $(taskset -c $1 ./tm $n $R ./$f | sed 's/.*median \([0-9.]*\) GF.*/\1/')"; done; done; done; }
work 1 > l1 & work 3 > l3; wait
python3 - <<'Q'
import math, statistics as st
d = {}
for l in open('l1').readlines() + open('l3').readlines():
    p = l.split()
    try: d.setdefault(int(p[0]), {}).setdefault(p[2], {})[int(p[1])] = math.log(float(p[3]))
    except (ValueError, IndexError): pass
for n in sorted(d):
    b = sorted(k for k in d[n] if '/lead_01' in k)[0]
    for k in sorted(d[n], key=lambda k: -st.median(d[n][k].values())): v = [d[n][k][z] - d[n][b][z] for z in d[n][k] if z in d[n][b]]; print(f"RES {n} {k.split('/')[-1][:-5]:44s} {100 * st.median(v):+.3f}% se {125 * st.pstdev(v) / math.sqrt(len(v)):.3f} n {len(v)} {math.exp(st.median(d[n][k].values())):.2f} GF")
Q
