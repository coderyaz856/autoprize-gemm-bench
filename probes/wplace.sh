#!/bin/bash
# General board: place of the work area relative to C for 23, 31, 45 and 50 cubed, base #35540; every timing in a new process.
T=$(mktemp -d); FL="-O3 -march=native -ffast-math -fno-math-errno -funroll-loops -shared -fPIC -w"; gcc -O2 probes/one.c -o $T/one -ldl; f=$(ls lead/entries/0/lead_*_35540_*.c); for n in 23 31 45 50; do st=128; [ $n = 23 ] && st=64; mkdir $T/$n; for x in $(seq 0 $st 4032); do python3 probes/wplace.py $f $T/$n/x$x.c $n $x; done; done
ls $T/*/*.c | xargs -P 4 -I{} sh -c "/usr/bin/cc $FL {} -o {}.so 2>/dev/null; rm {}"; cd $T
scan(){ c=$1; n=$2; E=$((SECONDS + $3)); z=0; while [ $SECONDS -lt $E ]; do z=$((z+1)); for f in $(ls $n/*.so | shuf); do echo "$z $f $(taskset -c $c ./one ./$f $n $n $n)"; done; done > $n.1
python3 - $n <<'Q'
import sys, statistics as st, math
d = {}
for l in open(sys.argv[1] + '.1'):
    p = l.split()
    if len(p) == 3: d.setdefault(int(p[1].split('/x')[1][:-5]), []).append(float(p[2]))
o = {'23': 2560, '31': 3520, '45': 2880, '50': 960}[sys.argv[1]]; o = min(d, key=lambda x: abs(x - o)); m = {k: st.median(v) for k, v in d.items()}
print('RES', sys.argv[1], 'rounds', len(d[o]), 'now', o, f'{m[o]:.1f}', '| best', ' '.join(f'{k}:{m[k]:.1f}' for k in sorted(m, key=m.get)[:10]), '| worst', ' '.join(f'{k}:{m[k]:.1f}' for k in sorted(m, key=m.get)[-4:]), '| all', ' '.join(f'{m[k]:.1f}' for k in sorted(m)))
Q
}
(scan 1 23 110; scan 1 31 70) > a1 2>&1 & (scan 3 45 90; scan 3 50 90) > a3 2>&1 & wait; cat a1 a3
