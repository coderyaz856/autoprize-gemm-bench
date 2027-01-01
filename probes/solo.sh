#!/bin/bash
# Timing the way the judge does it: every build in a process of its own with freshly allocated A, B and C, so that one entry's page hints cannot help another. Many short processes in random order, one core.
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; P=$PWD/probes; gcc -O2 $P/inp/tm.c -o $T/tm -ldl -lm; echo "RES huge pages: $(cat /sys/kernel/mm/transparent_hugepage/enabled) defrag $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
for n in ${SIZES:-1024 256 512 2048}; do mkdir $T/$n; cp lead/entries/$n/lead_*.c $T/$n/; ls ours/$n/*.c > /dev/null 2>&1 && cp ours/$n/*.c $T/$n/; done
B=$(ls lead/entries/1024/*_35386_*.c); D=$T/1024; [ -d $D ] && { python3 $P/defer.py $B $D/ours_defer.c del; python3 $P/huge.py $D/ours_defer.c $D/ours_defer_huge.c 1024; python3 $P/huge.py $B $D/base_35386_huge.c 1024; }; D=$T/256; [ -d $D ] && python3 $P/huge.py $(ls lead/entries/256/*_34749_*.c) $D/base_34749_huge.c 256
for n in ${SIZES:-1024 256 512 2048}; do for f in $T/$n/*.c; do /usr/bin/cc $FL $f -o ${f%.c}.so & done; wait; done
cd $T; for z in $(seq ${ROUNDS:-24}); do for n in ${SIZES:-1024 256 512 2048}; do case $n in 2048) R=3;; 1024) R=9;; 512) R=9;; *) R=9;; esac; for f in $(ls $n/*.so | shuf); do echo "$n $z $(taskset -c 1 ./tm $n $R ./$f)"; done; done; done > log
python3 - <<'P'
import re, statistics as st
d = {}
for l in open('log'):
    m = re.match(r'(\d+) (\d+) RES (\S+)\s+median ([\d.]+) GF  best ([\d.]+)', l)
    if m: d.setdefault(int(m[1]), {}).setdefault(m[3].split('/')[-1][:-3], {})[int(m[2])] = float(m[4])
for n in sorted(d):
    L = sorted(k for k in d[n] if k.startswith('lead_01'))[0]
    for k in sorted(d[n], key=lambda k: -st.median(d[n][k].values())): v = d[n][k]; r = [v[z] / d[n][L][z] for z in v if z in d[n][L]]; print(f'RES {n} {k:42s} median {st.median(v.values()):7.2f} GF  best {max(v.values()):7.2f}  against the board leader {st.median(r):.4f}')
P
